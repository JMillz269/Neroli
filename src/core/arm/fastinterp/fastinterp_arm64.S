// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// The arm64 assembly core of the interpreter, see fastinterp_asm.h.
//
//   AsmResult fastinterp_asm_run(InterpreterState* state, AsmCtx* ctx, const DecodedInst* inst,
//                                u32 pc, const u16* cond_lut);
//
// Registers (callee saved, so the state stays in host registers for the whole run):
//   x19 state          x20 inst (the instruction being run)     w21 guest pc
//   w22 ticks so far   x23 page pointer table                   x24 condition table
//   x25 ctx            x26 the block being run                  w27 chain count
// Scratch: x9-x17. The result is x0 = inst (null: go on at the chain slow path), x1 = pc | ticks
// << 32; ctx gets the block and the chain count back.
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

// After a taken branch (w21 = the target, the mode in the state, the ticks added): go on in the
// block it chains to, as the chain code of the C++ interpreter does (a self loop, or the chain
// target when it is the right block); anything else, or a chain of MAX_CHAINS, is its to do.
.macro CHAIN
    cmp w27, #FI_MAX_CHAINS
    b.hs L(exit_chain)
    ldr w11, [x26, #FI_BB_START_PC]
    cmp w21, w11
    b.ne 81f
    ldrh w13, [x26, #FI_BB_INST_COUNT]
    cbz w13, L(exit_chain)
    add w27, w27, #1
    ldr w12, [x26, #FI_BB_EXEC_COUNT]
    add w12, w12, #1
    str w12, [x26, #FI_BB_EXEC_COUNT]
    add x20, x26, #FI_BB_INSTS
    DISPATCH
81:
    ldr x12, [x26, #FI_BB_CHAIN_TARGET]
    cbz x12, L(exit_chain)
    ldr w13, [x12, #FI_BB_START_PC]
    cmp w13, w21
    b.ne L(exit_chain)
    ldrh w13, [x12, #FI_BB_FLAGS]
    and w13, w13, #1
    ldrb w14, [x19, #FI_ST_THUMB]
    cmp w13, w14
    b.ne L(exit_chain)
    ldrh w13, [x12, #FI_BB_INST_COUNT]
    cbz w13, L(exit_chain)
    add w27, w27, #1
    ldr w13, [x26, #FI_BB_EXEC_COUNT]
    add w13, w13, #1
    str w13, [x26, #FI_BB_EXEC_COUNT]
    mov x26, x12
    add x20, x26, #FI_BB_INSTS
    DISPATCH
.endm

// The ticks of the instruction are added (a taken branch).
.macro TICKS
    ldrb w9, [x20, #FI_DI_TICKS]
    add w22, w22, w9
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

// w16 = the flags word (NZCV in bits 31-28), which must be packed: a flag operation still pending
// (lazy flags) is left to the C++ handler, which packs them.
.macro LOAD_FLAGS
    ldrb w9, [x19, #FI_ST_LAZY_OP]
    cbnz w9, L(bail)
    ldr w17, [x19, #FI_ST_NZCV]
.endm

// w12 = the second operand of a data processing instruction, and with `wantc` also w16 = the
// carry of the barrel shifter (bit 0). `wantc` needs w17 = the flags (LOAD_FLAGS first). Without
// it the flags are only read for RRX. It follows ShiftImm / ShiftReg / ShiftNoCarry of the C++
// interpreter, including the shifts of 32 and more of a register shift.
.macro OP2 wantc
.if \wantc
    ubfx w16, w17, #29, #1
.endif
    ldrb w13, [x20, #FI_DP_RM]
    cmp w13, #0xFF
    b.ne 10f
    ldr w12, [x20, #FI_DP_IMM]
.if \wantc
    ldrb w14, [x20, #FI_DP_FLAGS]
    tbz w14, #0, 99f
    lsr w15, w12, #31           // carry-out is bit 31 of the immediate, flipped for ORN
    eor w15, w15, w14, lsr #1
    and w16, w15, #1
.endif
    b 99f
10:
    ldr w12, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_RS]
    cmp w14, #0xFF
    b.ne 50f
    // ---- shift by an immediate: w14 = amount, w15 = type
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
    ldrb w15, [x20, #FI_DP_SHIFT_TYPE]
    cbnz w15, 11f
    // LSL
    cbz w14, 99f                // LSL #0: the value, the carry stays
.if \wantc
    mov w9, #32
    sub w9, w9, w14
    lsr w9, w12, w9
    and w16, w9, #1
.endif
    lsl w12, w12, w14
    b 99f
11:
    cmp w15, #1
    b.ne 12f
    // LSR (#0 is #32)
    cbz w14, 14f
.if \wantc
    sub w9, w14, #1
    lsr w9, w12, w9
    and w16, w9, #1
.endif
    lsr w12, w12, w14
    b 99f
14:
.if \wantc
    lsr w16, w12, #31
.endif
    mov w12, #0
    b 99f
12:
    cmp w15, #2
    b.ne 13f
    // ASR (#0 is #32)
    cbz w14, 15f
.if \wantc
    sub w9, w14, #1
    lsr w9, w12, w9
    and w16, w9, #1
.endif
    asr w12, w12, w14
    b 99f
15:
.if \wantc
    lsr w16, w12, #31
.endif
    asr w12, w12, #31
    b 99f
13:
    // ROR (#0 is RRX: through the carry)
    cbz w14, 16f
.if \wantc
    sub w9, w14, #1
    lsr w9, w12, w9
    and w16, w9, #1
.endif
    ror w12, w12, w14
    b 99f
16:
.if \wantc == 0
    ldrb w9, [x19, #FI_ST_LAZY_OP]
    cbnz w9, L(bail)
    ldr w17, [x19, #FI_ST_NZCV]
    ubfx w16, w17, #29, #1
.endif
    and w9, w12, #1             // the old bit 0 is the new carry
    lsr w12, w12, #1
    bfi w12, w16, #31, #1       // the old carry goes in at the top
.if \wantc
    mov w16, w9
.endif
    b 99f
50:
    // ---- shift by a register: w14 = the register, then the amount (its low byte)
    ldr w14, [x19, x14, lsl #2]
    and w14, w14, #0xFF
    cbz w14, 99f                // a shift by 0: the value, the carry stays
    ldrb w15, [x20, #FI_DP_SHIFT_TYPE]
    cbnz w15, 51f
    // LSL by 1-255
    cmp w14, #32
    b.hs 60f
.if \wantc
    mov w9, #32
    sub w9, w9, w14
    lsr w9, w12, w9
    and w16, w9, #1
.endif
    lsl w12, w12, w14
    b 99f
60:
.if \wantc
    and w9, w12, #1             // 32: the old bit 0, more: nothing
    cmp w14, #32
    csel w16, w9, wzr, eq
.endif
    mov w12, #0
    b 99f
51:
    cmp w15, #1
    b.ne 52f
    // LSR by 1-255
    cmp w14, #32
    b.hs 61f
.if \wantc
    sub w9, w14, #1
    lsr w9, w12, w9
    and w16, w9, #1
.endif
    lsr w12, w12, w14
    b 99f
61:
.if \wantc
    lsr w9, w12, #31            // 32: the old bit 31, more: nothing
    cmp w14, #32
    csel w16, w9, wzr, eq
.endif
    mov w12, #0
    b 99f
52:
    cmp w15, #2
    b.ne 53f
    // ASR by 1-255
    cmp w14, #32
    b.hs 62f
.if \wantc
    sub w9, w14, #1
    lsr w9, w12, w9
    and w16, w9, #1
.endif
    asr w12, w12, w14
    b 99f
62:
.if \wantc
    lsr w16, w12, #31
.endif
    asr w12, w12, #31
    b 99f
53:
    // ROR by 1-255 (a multiple of 32 leaves the value, the carry is its bit 31)
    ands w14, w14, #31
    b.ne 63f
.if \wantc
    lsr w16, w12, #31
.endif
    b 99f
63:
.if \wantc
    sub w9, w14, #1
    lsr w9, w12, w9
    and w16, w9, #1
.endif
    ror w12, w12, w14
99:
.endm

// A data processing instruction without flags: rd = rn <op> op2.
//   form 0: op w12, rn, op2     form 1: op w12, op2, rn     form 2: Mov     form 3: Mvn
.macro ALU_HANDLER name, op, form
LP\name:
    ldrb w14, [x20, #FI_DI_RD]
    cmp w14, #15                // a write to the PC is a branch
    b.eq L(bail)
    COND_CHECK L(cond_fail)
    OP2 0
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

// Arithmetic with a carry in and/or flags out: dst = rn <op> op2 (or reversed).
//   cin: the carry flag is an input (adc, sbc)   setflags: the flags are written (adds, subs...)
//   store: the result goes to rd (compares have none)
.macro ARITH name, dst, op, rev, cin, setflags, store
LP\name:
.if \store
    ldrb w14, [x20, #FI_DI_RD]
    cmp w14, #15
    b.eq L(bail)
.endif
    COND_CHECK L(cond_fail)
.if \cin
    LOAD_FLAGS
.endif
    OP2 0
    ldrb w13, [x20, #FI_DP_RN]
    ldr w13, [x19, x13, lsl #2]
.if \cin
    msr nzcv, x17
.endif
.if \rev
    \op \dst, w12, w13
.else
    \op \dst, w13, w12
.endif
.if \setflags
    mrs x9, nzcv
    strb wzr, [x19, #FI_ST_LAZY_OP]
    str w9, [x19, #FI_ST_NZCV]
.endif
.if \store
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
.endif
    ADVANCE
.endm

// A logical operation that sets flags: N and Z from the result, C from the barrel shifter, V as it
// was. form 0: rn <op> op2, form 1: op2 (Mov), form 2: ~op2 (Mvn).
.macro LOGICAL_S name, op, store, form
LP\name:
.if \store
    ldrb w14, [x20, #FI_DI_RD]
    cmp w14, #15
    b.eq L(bail)
.endif
    COND_CHECK L(cond_fail)
    LOAD_FLAGS
    OP2 1
.if \form == 0
    ldrb w13, [x20, #FI_DP_RN]
    ldr w13, [x19, x13, lsl #2]
    \op w15, w13, w12
.elseif \form == 1
    mov w15, w12
.else
    mvn w15, w12
.endif
    tst w15, w15
    mrs x9, nzcv
    and w9, w9, #0xC0000000
    bfi w9, w16, #29, #1
    and w10, w17, #0x10000000
    orr w9, w9, w10
    str w9, [x19, #FI_ST_NZCV]
.if \store
    ldrb w14, [x20, #FI_DI_RD]
    str w15, [x19, x14, lsl #2]
.endif
    ADVANCE
.endm

// The address of a load/store (not the immediate-offset forms): x9 = the page it is in, w11 = the
// offset in the page, and the base register written back for pre/post indexing. A page without a
// direct pointer goes to the C++ handler before anything is written. `shifted`: the register
// offset is shifted (word and byte forms; the halfword forms add it as it is). RRX is left to C++.
.macro LS_PREP shifted, wide=0
    ldrb w13, [x20, #FI_LS_RM]
    cmp w13, #0xFF
    b.ne 10f
    ldr w14, [x20, #FI_LS_OFFSET]
    b 20f
10:
    ldr w14, [x19, x13, lsl #2]
.if \shifted
    ldrb w15, [x20, #FI_LS_SHIFT_IMM]
    ldrb w16, [x20, #FI_LS_SHIFT_TYPE]
    cbnz w16, 11f
    lsl w14, w14, w15
    b 19f
11:
    cmp w16, #1
    b.ne 12f
    cbz w15, 14f
    lsr w14, w14, w15
    b 19f
14:
    mov w14, #0
    b 19f
12:
    cmp w16, #2
    b.ne 13f
    cbz w15, 15f
    asr w14, w14, w15
    b 19f
15:
    asr w14, w14, #31
    b 19f
13:
    cbz w15, L(bail)            // RRX
    ror w14, w14, w15
19:
.endif
    ldrb w15, [x20, #FI_LS_FLAGS]
    tbnz w15, #0, 20f
    neg w14, w14                // U == 0: the register offset is subtracted
20:
    ldrb w15, [x20, #FI_LS_RN]
    ldr w13, [x19, x15, lsl #2]
    ldrb w12, [x20, #FI_LS_MODE]
    add w10, w13, w14
    cmp w12, #2
    csel w11, w13, w10, eq      // post-indexed: the address is the base
    lsr w9, w11, #12
    ldr x9, [x23, x9, lsl #3]
    cbz x9, L(bail)
    and w11, w11, #0xFFF
.if \wide
    cmp w11, #0xFF8             // two words in the page
    b.hi L(bail)
.endif
    cbz w12, 21f
    str w10, [x19, x15, lsl #2]
21:
.endm

// A load or store with a register or immediate offset and any addressing mode.
.macro LOADSTORE name, insn, load, shifted
LP\name:
.if \load
    ldrb w14, [x20, #FI_DI_RD]
    cmp w14, #15                // a load into the PC is a branch
    b.eq L(bail)
.endif
    COND_CHECK L(cond_fail)
    LS_PREP \shifted
.if \load
    \insn w12, [x9, x11]
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
.else
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    \insn w12, [x9, x11]
.endif
    ADVANCE
.endm

// Multiply. kind: 0 Mul, 1 Mla, 2 Umull, 3 Smull, 4 Umlal, 5 Smlal. With `sflag` N and Z come from
// the result (the whole 64 bits of a long one), C and V stay as they were.
.macro MULOP name, kind, sflag
LP\name:
    COND_CHECK L(cond_fail)
.if \sflag
    LOAD_FLAGS
.endif
    ldrb w13, [x20, #FI_MUL_RM]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_MUL_RS]
    ldr w14, [x19, x14, lsl #2]
.if \kind == 0
    mul w12, w13, w14
.elseif \kind == 1
    ldrb w15, [x20, #FI_MUL_RN]
    ldr w15, [x19, x15, lsl #2]
    madd w12, w13, w14, w15
.elseif \kind == 2
    umull x12, w13, w14
.elseif \kind == 3
    smull x12, w13, w14
.else
    ldrb w15, [x20, #FI_DI_RD]
    ldr w16, [x19, x15, lsl #2]
    ldrb w15, [x20, #FI_MUL_RDHI]
    ldr w15, [x19, x15, lsl #2]
    orr x16, x16, x15, lsl #32
.if \kind == 4
    umaddl x12, w13, w14, x16
.else
    smaddl x12, w13, w14, x16
.endif
.endif
.if \sflag
.if \kind >= 2
    tst x12, x12
.else
    tst w12, w12
.endif
    mrs x9, nzcv
    and w9, w9, #0xC0000000
    and w10, w17, #0x30000000
    orr w9, w9, w10
    str w9, [x19, #FI_ST_NZCV]
.endif
    ldrb w15, [x20, #FI_DI_RD]
    str w12, [x19, x15, lsl #2]
.if \kind >= 2
    lsr x13, x12, #32
    ldrb w15, [x20, #FI_MUL_RDHI]
    str w13, [x19, x15, lsl #2]
.endif
    ADVANCE
.endm

// rd = op(Rm rotated by the shift field), `acc`: Rn is added.
//   kind: 0 Sxtb, 1 Sxth, 2 Uxtb, 3 Uxth
.macro EXTEND name, kind, acc
LP\name:
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RM]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
    ror w13, w13, w14
.if \kind == 0
    sxtb w12, w13
.elseif \kind == 1
    sxth w12, w13
.elseif \kind == 2
    uxtb w12, w13
.else
    uxth w12, w13
.endif
.if \acc
    ldrb w15, [x20, #FI_DP_RN]
    ldr w15, [x19, x15, lsl #2]
    add w12, w12, w15
.endif
    ldrb w15, [x20, #FI_DI_RD]
    str w12, [x19, x15, lsl #2]
    ADVANCE
.endm

// rd = op(Rm): the one-operand instructions.  kind: 0 Clz, 1 Rev, 2 Rev16, 3 Revsh, 4 Rbit
.macro UNARY name, kind
LP\name:
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RM]
    ldr w13, [x19, x13, lsl #2]
.if \kind == 0
    clz w12, w13
.elseif \kind == 1
    rev w12, w13
.elseif \kind == 2
    rev16 w12, w13
.elseif \kind == 3
    rev16 w12, w13
    sxth w12, w12
.else
    rbit w12, w13
.endif
    ldrb w15, [x20, #FI_DI_RD]
    str w12, [x19, x15, lsl #2]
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
    stp x29, x30, [sp, #-112]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    str x27, [sp, #80]
    mov x19, x0
    mov x25, x1
    mov x20, x2
    mov w21, w3
    mov x24, x4
    mov w22, #0
    ldr x26, [x25, #FI_CTX_BLOCK]
    ldr w27, [x25, #FI_CTX_CHAIN]
    ldr x23, [x19, #FI_ST_PAGE_POINTERS]
    DISPATCH

// Back to the C++ handler of the instruction at x20.
L(bail):
    mov x0, x20
L(exit):
    str x26, [x25, #FI_CTX_BLOCK]
    str w27, [x25, #FI_CTX_CHAIN]
    mov w1, w21
    orr x1, x1, x22, lsl #32
    ldp x19, x20, [sp, #16]
    ldp x21, x22, [sp, #32]
    ldp x23, x24, [sp, #48]
    ldp x25, x26, [sp, #64]
    ldr x27, [sp, #80]
    ldp x29, x30, [sp], #112
    ret

// A branch that the C++ chain code takes on (the next block is not known, or the chain is long).
L(exit_chain):
    mov x0, #0
    b L(exit)

// The condition of the instruction failed: it only takes its ticks and its place.
L(cond_fail):
    ADVANCE

// ---------------------------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------------------------

L(h_EndBlock):
    CHAIN

L(h_B):
    COND_CHECK L(cond_fail)
    ldr w21, [x20, #FI_BR_TARGET]
    TICKS
    CHAIN

L(h_Bl):
    COND_CHECK L(cond_fail)
    ldr w9, [x20, #FI_BR_LR]
    str w9, [x19, #56]          // r14
    ldr w21, [x20, #FI_BR_TARGET]
    TICKS
    CHAIN

L(h_Bx):
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_BR_RM]
    ldr w10, [x19, x9, lsl #2]
    and w11, w10, #1
    strb w11, [x19, #FI_ST_THUMB]
    bic w21, w10, #1
    TICKS
    CHAIN

L(h_Blx):
    COND_CHECK L(cond_fail)
    add w9, w21, #4             // the link: the PC of the instruction plus 4
    str w9, [x19, #56]
    ldrb w9, [x20, #FI_BR_RM]
    ldr w10, [x19, x9, lsl #2]
    and w11, w10, #1
    strb w11, [x19, #FI_ST_THUMB]
    bic w21, w10, #1
    TICKS
    CHAIN

L(h_BlxImm):
    COND_CHECK L(cond_fail)
    ldr w9, [x20, #FI_BR_LR]
    str w9, [x19, #56]
    ldrb w9, [x20, #FI_BR_RM]
    cmp w9, #0
    cset w9, ne
    strb w9, [x19, #FI_ST_THUMB]
    ldr w21, [x20, #FI_BR_TARGET]
    TICKS
    CHAIN

L(h_Nop):
    ADVANCE

    ALU_HANDLER h_And, and, 0
    ALU_HANDLER h_Eor, eor, 0
    ALU_HANDLER h_Sub, sub, 0
    ALU_HANDLER h_Rsb, sub, 1
    ALU_HANDLER h_Add, add, 0
    ALU_HANDLER h_Orr, orr, 0
    ALU_HANDLER h_Mov, mov, 2
    ALU_HANDLER h_Bic, bic, 0
    ALU_HANDLER h_Mvn, mvn, 3

    ARITH h_Adc, w12, adc, 0, 1, 0, 1
    ARITH h_Sbc, w12, sbc, 0, 1, 0, 1
    ARITH h_Rsc, w12, sbc, 1, 1, 0, 1
    ARITH h_Cmp, wzr, subs, 0, 0, 1, 0
    ARITH h_Cmn, wzr, adds, 0, 0, 1, 0
    ARITH h_SubS, w12, subs, 0, 0, 1, 1
    ARITH h_RsbS, w12, subs, 1, 0, 1, 1
    ARITH h_AddS, w12, adds, 0, 0, 1, 1
    ARITH h_AdcS, w12, adcs, 0, 1, 1, 1
    ARITH h_SbcS, w12, sbcs, 0, 1, 1, 1
    ARITH h_RscS, w12, sbcs, 1, 1, 1, 1

    LOGICAL_S h_Tst, and, 0, 0
    LOGICAL_S h_Teq, eor, 0, 0
    LOGICAL_S h_AndS, and, 1, 0
    LOGICAL_S h_EorS, eor, 1, 0
    LOGICAL_S h_OrrS, orr, 1, 0
    LOGICAL_S h_BicS, bic, 1, 0
    LOGICAL_S h_MovS, mov, 1, 1
    LOGICAL_S h_MvnS, mvn, 1, 2

    LOADSTORE h_Ldr, ldr, 1, 1
    LOADSTORE h_LdrB, ldrb, 1, 1
    LOADSTORE h_LdrH, ldrh, 1, 0
    LOADSTORE h_LdrSB, ldrsb, 1, 0
    LOADSTORE h_LdrSH, ldrsh, 1, 0
    LOADSTORE h_Str, str, 0, 1
    LOADSTORE h_StrB, strb, 0, 1
    LOADSTORE h_StrH, strh, 0, 0

L(h_LdrHImm):
    COND_CHECK L(cond_fail)
    MEM_ADDR
    ldrh w12, [x15, x13]
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_StrHImm):
    COND_CHECK L(cond_fail)
    MEM_ADDR
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    strh w12, [x15, x13]
    ADVANCE

// LDR literal: the offset field holds the absolute address of the literal.
L(h_LdrLit):
    ldrb w14, [x20, #FI_DI_RD]
    cmp w14, #15
    b.eq L(bail)
    COND_CHECK L(cond_fail)
    ldr w13, [x20, #FI_LS_OFFSET]
    lsr w15, w13, #12
    ldr x15, [x23, x15, lsl #3]
    cbz x15, L(bail)
    and w13, w13, #0xFFF
    ldr w12, [x15, x13]
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
    ADVANCE

// LDRD / STRD: two words of one page (otherwise the C++ handler).
L(h_Ldrd):
    ldrb w14, [x20, #FI_LS_RT2]
    cmp w14, #15
    b.eq L(bail)
    COND_CHECK L(cond_fail)
    LS_PREP 0, 1
    ldr w12, [x9, x11]
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
    add w11, w11, #4
    ldr w12, [x9, x11]
    ldrb w14, [x20, #FI_LS_RT2]
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_Strd):
    COND_CHECK L(cond_fail)
    LS_PREP 0, 1
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    str w12, [x9, x11]
    add w11, w11, #4
    ldrb w14, [x20, #FI_LS_RT2]
    ldr w12, [x19, x14, lsl #2]
    str w12, [x9, x11]
    ADVANCE

// LDM / STM within one page, the registers of the list in order, then the writeback. A list with
// the PC, a page without a direct pointer or a list across pages is left to the C++ handler.
.macro BLOCK_PREP
    ldrh w15, [x20, #FI_LSM_REG_LIST]
    ldrb w13, [x20, #FI_LSM_RN]
    ldr w14, [x19, x13, lsl #2]
    ldrsb w16, [x20, #FI_LSM_BASE_OFF]
    add w11, w14, w16           // the first address
    ldrb w12, [x20, #FI_LSM_COUNT]
    add w10, w11, w12, lsl #2
    sub w10, w10, #4            // the last
    lsr w16, w11, #12
    lsr w10, w10, #12
    cmp w16, w10
    b.ne L(bail)
    ldr x9, [x23, x16, lsl #3]
    cbz x9, L(bail)
    and w11, w11, #0xFFF
    add x9, x9, x11             // x9 = where the first one is in memory
.endm

.macro BLOCK_WRITEBACK
    ldrb w10, [x20, #FI_LSM_FLAGS]
    tbz w10, #0, 22f
    ldrsh w10, [x20, #FI_LSM_WB_DELTA]
    add w10, w14, w10
    str w10, [x19, x13, lsl #2]
22:
.endm

L(h_Ldm):
    ldrh w15, [x20, #FI_LSM_REG_LIST]
    tbnz w15, #15, L(bail)
    COND_CHECK L(cond_fail)
    BLOCK_PREP
30:
    cbz w15, 31f
    rbit w16, w15
    clz w16, w16                // the lowest register in the list
    ldr w17, [x9], #4
    str w17, [x19, x16, lsl #2]
    sub w10, w15, #1
    and w15, w15, w10
    b 30b
31:
    BLOCK_WRITEBACK
    ADVANCE

L(h_Stm):
    COND_CHECK L(cond_fail)
    BLOCK_PREP
32:
    cbz w15, 33f
    rbit w16, w15
    clz w16, w16
    ldr w17, [x19, x16, lsl #2]
    str w17, [x9], #4
    sub w10, w15, #1
    and w15, w15, w10
    b 32b
33:
    BLOCK_WRITEBACK
    ADVANCE

    MULOP h_Mul, 0, 0
    MULOP h_MulS, 0, 1
    MULOP h_Mla, 1, 0
    MULOP h_MlaS, 1, 1
    MULOP h_Umull, 2, 0
    MULOP h_UmullS, 2, 1
    MULOP h_Smull, 3, 0
    MULOP h_SmullS, 3, 1
    MULOP h_Umlal, 4, 0
    MULOP h_UmlalS, 4, 1
    MULOP h_Smlal, 5, 0
    MULOP h_SmlalS, 5, 1

    EXTEND h_Sxtb, 0, 0
    EXTEND h_Sxth, 1, 0
    EXTEND h_Uxtb, 2, 0
    EXTEND h_Uxth, 3, 0
    EXTEND h_Sxtab, 0, 1
    EXTEND h_Sxtah, 1, 1
    EXTEND h_Uxtab, 2, 1
    EXTEND h_Uxtah, 3, 1

    UNARY h_Clz, 0
    UNARY h_Rev, 1
    UNARY h_Rev16, 2
    UNARY h_Revsh, 3
    UNARY h_Rbit, 4

L(h_Movt):
    COND_CHECK L(cond_fail)
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    ldr w13, [x20, #FI_DP_IMM]
    bfi w12, w13, #16, #16      // the top half is replaced
    str w12, [x19, x14, lsl #2]
    ADVANCE

// Bit fields: lsb in the immediate, width (1-32) in the shift field.
.macro FIELD_MASK                 // w10 = mask of the field, in place
    ldr w13, [x20, #FI_DP_IMM]
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
    mov w10, #-1
    mov w15, #32
    sub w15, w15, w14
    lsr w10, w10, w15
    lsl w10, w10, w13
.endm

L(h_Bfc):
    COND_CHECK L(cond_fail)
    FIELD_MASK
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    bic w12, w12, w10
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_Bfi):
    COND_CHECK L(cond_fail)
    FIELD_MASK
    ldrb w15, [x20, #FI_DP_RN]
    ldr w16, [x19, x15, lsl #2]
    lsl w16, w16, w13
    and w16, w16, w10
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    bic w12, w12, w10
    orr w12, w12, w16
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_Ubfx):
    COND_CHECK L(cond_fail)
    ldr w13, [x20, #FI_DP_IMM]
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
    ldrb w15, [x20, #FI_DP_RN]
    ldr w12, [x19, x15, lsl #2]
    lsr w12, w12, w13
    mov w10, #-1
    mov w15, #32
    sub w15, w15, w14
    lsr w10, w10, w15
    and w12, w12, w10
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_Sbfx):
    COND_CHECK L(cond_fail)
    ldr w13, [x20, #FI_DP_IMM]
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
    ldrb w15, [x20, #FI_DP_RN]
    ldr w12, [x19, x15, lsl #2]
    lsr w12, w12, w13
    mov w15, #32
    sub w15, w15, w14           // 32 - width
    lsl w12, w12, w15           // the field at the top, then back with the sign
    asr w12, w12, w15
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_LdrImm):
    COND_CHECK L(cond_fail)
    MEM_ADDR
    ldr w12, [x15, x13]
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_StrImm):
    COND_CHECK L(cond_fail)
    MEM_ADDR
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    str w12, [x15, x13]
    ADVANCE

L(h_LdrBImm):
    COND_CHECK L(cond_fail)
    MEM_ADDR
    ldrb w12, [x15, x13]
    ldrb w14, [x20, #FI_DI_RD]
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_StrBImm):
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
#include "fastinterp_asm_jtab.inc"

#ifdef __ELF__
    .size SYM(fastinterp_asm_run), . - SYM(fastinterp_asm_run)
    .section .note.GNU-stack,"",%progbits
#endif
