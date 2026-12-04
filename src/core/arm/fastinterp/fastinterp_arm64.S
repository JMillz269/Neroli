// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// The arm64 assembly core of the interpreter, see fastinterp_asm.h.
//
//   AsmResult fastinterp_asm_run(InterpreterState* state, const DecodedInst* inst, u32 pc,
//                                const u16* cond_lut);
//
// Registers (callee saved, so the state stays in host registers for the whole run):
//   x19 state          x20 inst (the instruction being run)     w21 guest pc
//   w22 ticks so far   x23 page pointer table                   x24 condition table
// Scratch: x9-x15. The result is x0 = inst, x1 = pc | ticks << 32.
//
// Every handler starts by checking that nothing it would have to do is out of its reach, and
// returns to the C++ handler (`bail`) before it has changed anything when it is: the C++
// interpreter does the instruction, then comes back here for the next one.

#include "fastinterp_asm_defs.h"

#ifdef __APPLE__
#define SYM(name) _##name
#define L(name) L##name
#define LP L
#else
#define SYM(name) name
#define L(name) .L##name
#define LP .L
#endif

    .text
    .p2align 2
    .globl SYM(fastinterp_asm_run)
#ifdef __ELF__
    .type SYM(fastinterp_asm_run), %function
#endif

// ---------------------------------------------------------------------------------------------
// Macros
// ---------------------------------------------------------------------------------------------

// Goes to the handler of the instruction at x20, or out when there is none.
.macro DISPATCH
    ldrh w9, [x20, #FI_DI_OPCODE]
    cmp w9, #FI_OP_MAX
    b.hi L(bail)
    adr x10, L(jtab)
    ldr w11, [x10, x9, lsl #2]
    add x10, x10, w11, sxtw
    br x10
.endm

// The instruction is done: its ticks and size are added, and on to the next.
.macro ADVANCE
    ldrb w9, [x20, #FI_DI_TICKS]
    add w22, w22, w9
    ldrb w9, [x20, #FI_DI_INST_SIZE]
    add w21, w21, w9
    add x20, x20, #FI_DI_SIZEOF
    DISPATCH
.endm

// Checks the instruction's condition: falls through when it passes, goes to `fail` when it does
// not. A condition needs the flags in their packed form: while a flag operation is still pending
// (lazy flags) the C++ handler does the instruction (and packs them).
.macro COND_CHECK fail
    ldrb w9, [x20, #FI_DI_COND]
    cmp w9, #0xE
    b.eq 90f
    ldrb w10, [x19, #FI_ST_LAZY_OP]
    cbnz w10, L(bail)
    ldr w10, [x19, #FI_ST_NZCV]
    ldrh w11, [x24, x9, lsl #1]
    lsr w10, w10, #28
    lsr w11, w11, w10
    tbz w11, #0, \fail
90:
.endm

// w12 = the second operand of a data processing instruction. A register shifted by a register,
// and RRX (ROR #0, which needs the carry flag), are left to the C++ handler.
.macro GET_OP2
    ldrb w13, [x20, #FI_DP_RM]
    cmp w13, #0xFF
    b.ne 10f
    ldr w12, [x20, #FI_DP_IMM]
    b 20f
10:
    ldrb w14, [x20, #FI_DP_RS]
    cmp w14, #0xFF
    b.ne L(bail)
    ldr w12, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
    ldrb w15, [x20, #FI_DP_SHIFT_TYPE]
    cbnz w15, 11f
    lsl w12, w12, w14           // LSL #n (n = 0 is no shift)
    b 20f
11:
    cmp w15, #1
    b.ne 12f
    cbz w14, 14f                // LSR #0 is LSR #32
    lsr w12, w12, w14
    b 20f
14:
    mov w12, #0
    b 20f
12:
    cmp w15, #2
    b.ne 13f
    cbz w14, 15f                // ASR #0 is ASR #32
    asr w12, w12, w14
    b 20f
15:
    asr w12, w12, #31
    b 20f
13:
    cbz w14, L(bail)            // ROR #0 is RRX
    ror w12, w12, w14
20:
.endm

// A data processing instruction without flags: rd = rn <op> op2.
//   form 0: op w12, rn, op2     form 1: op w12, op2, rn     form 2: Mov     form 3: Mvn
.macro ALU_HANDLER name, op, form
LP\name:
    ldrb w14, [x20, #FI_DI_RD]
    cmp w14, #15                // a write to the PC is a branch
    b.eq L(bail)
    COND_CHECK L(cond_fail)
    GET_OP2
.if \form == 0
    ldrb w13, [x20, #FI_DP_RN]
    ldr w13, [x19, x13, lsl #2]
    \op w12, w13, w12
.elseif \form == 1
    ldrb w13, [x20, #FI_DP_RN]
    ldr w13, [x19, x13, lsl #2]
    \op w12, w12, w13
.elseif \form == 3
    mvn w12, w12
.endif
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
    ADVANCE
.endm

// w13 = the address of a load/store with an immediate offset, x15 = the page it is in, x13 = the
// offset in the page. A page without a direct pointer is left to the C++ handler.
.macro MEM_ADDR
    ldrb w13, [x20, #FI_LS_RN]
    ldr w13, [x19, x13, lsl #2]
    ldr w14, [x20, #FI_LS_OFFSET]
    add w13, w13, w14
    lsr w15, w13, #12
    ldr x15, [x23, x15, lsl #3]
    cbz x15, L(bail)
    and w13, w13, #0xFFF
.endm

// ---------------------------------------------------------------------------------------------
// Entry and exit
// ---------------------------------------------------------------------------------------------

SYM(fastinterp_asm_run):
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    mov x19, x0
    mov x20, x1
    mov w21, w2
    mov w22, #0
    ldr x23, [x19, #FI_ST_PAGE_POINTERS]
    mov x24, x3
    DISPATCH

L(bail):
    mov x0, x20
    mov w1, w21
    orr x1, x1, x22, lsl #32
    ldp x19, x20, [sp, #16]
    ldp x21, x22, [sp, #32]
    ldp x23, x24, [sp, #48]
    ldp x29, x30, [sp], #96
    ret

// The condition of the instruction failed: it only takes its ticks and its place.
L(cond_fail):
    ADVANCE

// ---------------------------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------------------------

L(h_nop):
    ADVANCE

    ALU_HANDLER h_and, and, 0
    ALU_HANDLER h_eor, eor, 0
    ALU_HANDLER h_sub, sub, 0
    ALU_HANDLER h_rsb, sub, 1
    ALU_HANDLER h_add, add, 0
    ALU_HANDLER h_orr, orr, 0
    ALU_HANDLER h_mov, mov, 2
    ALU_HANDLER h_bic, bic, 0
    ALU_HANDLER h_mvn, mvn, 3

L(h_ldr_imm):
    COND_CHECK L(cond_fail)
    MEM_ADDR
    ldr w12, [x15, x13]
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_str_imm):
    COND_CHECK L(cond_fail)
    MEM_ADDR
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    str w12, [x15, x13]
    ADVANCE

L(h_ldrb_imm):
    COND_CHECK L(cond_fail)
    MEM_ADDR
    ldrb w12, [x15, x13]
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_strb_imm):
    COND_CHECK L(cond_fail)
    MEM_ADDR
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    strb w12, [x15, x13]
    ADVANCE

// ---------------------------------------------------------------------------------------------
// The jump table: the offset of each opcode's handler from the table, bail for the ones that are
// not written in assembly yet.
// ---------------------------------------------------------------------------------------------

    .p2align 2
L(jtab):
    .long L(bail) - L(jtab)                              // 0 Invalid
    .long L(h_nop) - L(jtab)                             // 1 Nop
    .long L(bail) - L(jtab)                              // 2 EndBlock
    .long L(h_and) - L(jtab)                             // 3
    .long L(h_eor) - L(jtab)                             // 4
    .long L(h_sub) - L(jtab)                             // 5
    .long L(h_rsb) - L(jtab)                             // 6
    .long L(h_add) - L(jtab)                             // 7
    .rept FI_OP_ORR - FI_OP_ADD - 1
    .long L(bail) - L(jtab)
    .endr
    .long L(h_orr) - L(jtab)                             // 15
    .long L(h_mov) - L(jtab)                             // 16
    .long L(h_bic) - L(jtab)                             // 17
    .long L(h_mvn) - L(jtab)                             // 18
    .rept FI_OP_LDR_IMM - FI_OP_MVN - 1
    .long L(bail) - L(jtab)
    .endr
    .long L(h_ldr_imm) - L(jtab)                         // 270
    .long L(h_str_imm) - L(jtab)                         // 271
    .long L(h_ldrb_imm) - L(jtab)                        // 272
    .long L(h_strb_imm) - L(jtab)                        // 273

#ifdef __ELF__
    .size SYM(fastinterp_asm_run), . - SYM(fastinterp_asm_run)
    .section .note.GNU-stack,"",%progbits
#endif
