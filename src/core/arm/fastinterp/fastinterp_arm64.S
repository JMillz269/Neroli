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
#ifdef FASTINTERP_PROFILE
    // Counts the pair (previous opcode, this one); the table is in the context
    ldr x12, [x25, #FI_CTX_PROF]
    ldr w13, [x25, #FI_CTX_PREV]
    str w9, [x25, #FI_CTX_PREV]
    mov w14, #FI_OP_COUNT
    madd w13, w13, w14, w9
    ldr w14, [x12, x13, lsl #2]
    add w14, w14, #1
    str w14, [x12, x13, lsl #2]
#endif
    ldr w11, [x28, x9, lsl #2]      // x28 = the jump table; every opcode has an entry
    add x10, x28, w11, sxtw
    br x10
.endm

// The instruction is done: its ticks and size are added, and on to the next.
.macro ADVANCE
    ldrh w9, [x20, #FI_DI_INST_SIZE]    // the size in the low byte, the ticks in the next
    add w21, w21, w9, uxtb
    add w22, w22, w9, lsr #8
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
    tbnz w11, #0, 90f
    b \fail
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
    str x28, [sp, #88]
    adr x28, L(jtab)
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
    ldr x28, [sp, #88]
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
.macro BLOCK_PREP fixed=-1
    ldrh w15, [x20, #FI_LSM_REG_LIST]
.if \fixed >= 0
    mov w13, #\fixed
.else
    ldrb w13, [x20, #FI_LSM_RN]
.endif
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

// ---------------------------------------------------------------------------------------------
// Thumb: the 16-bit forms. They have no condition (but the conditional branch) and always set
// the flags the way the C++ handlers do; the flags go back packed.
// ---------------------------------------------------------------------------------------------

// N and Z of w15, C = bit 0 of w16, V as it was in w17 (the flags LOAD_FLAGS read).
.macro TH_PACK_LOGIC
    tst w15, w15
    mrs x9, nzcv
    and w9, w9, #0xC0000000
    bfi w9, w16, #29, #1
    and w10, w17, #0x10000000
    orr w9, w9, w10
    str w9, [x19, #FI_ST_NZCV]
.endm

.macro TH_STORE_RD reg
    ldrb w14, [x20, #FI_DI_RD]
    str \reg, [x19, x14, lsl #2]
.endm

// rd = rd <op> rm, C and V kept.   form: 0 and, 1 eor, 2 orr, 3 bic, 4 mvn (rd = ~rm), 5 tst
.macro THLOG name, form
LP\name:
    LOAD_FLAGS
    ubfx w16, w17, #29, #1
    ldrb w13, [x20, #FI_DI_RD]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_RM]
    ldr w14, [x19, x14, lsl #2]
.if \form == 0
    and w15, w13, w14
.elseif \form == 1
    eor w15, w13, w14
.elseif \form == 2
    orr w15, w13, w14
.elseif \form == 3
    bic w15, w13, w14
.elseif \form == 4
    mvn w15, w14
.else
    and w15, w13, w14
.endif
    TH_PACK_LOGIC
.if \form != 5
    TH_STORE_RD w15
.endif
    ADVANCE
.endm

L(h_ThumbMovImm8):
    LOAD_FLAGS
    ubfx w16, w17, #29, #1
    ldr w15, [x20, #FI_DP_IMM]
    TH_PACK_LOGIC
    TH_STORE_RD w15
    ADVANCE

L(h_ThumbMul):
    LOAD_FLAGS
    ldrb w13, [x20, #FI_DI_RD]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_RM]
    ldr w14, [x19, x14, lsl #2]
    mul w15, w13, w14
    tst w15, w15
    mrs x9, nzcv
    and w9, w9, #0xC0000000
    and w10, w17, #0x30000000
    orr w9, w9, w10
    str w9, [x19, #FI_ST_NZCV]
    TH_STORE_RD w15
    ADVANCE

// Arithmetic that sets all the flags: dst = a <insn> b.  afield: the register field of a (-1: zero),
// bkind: 0 = Rm, 1 = the immediate.  cin: the carry flag is an input.
.macro THARITH name, insn, afield, bkind, cin, store
LP\name:
.if \cin
    LOAD_FLAGS
.endif
.if \afield >= 0
    ldrb w13, [x20, #\afield]
    ldr w13, [x19, x13, lsl #2]
.endif
.if \bkind == 0
    ldrb w14, [x20, #FI_DP_RM]
    ldr w14, [x19, x14, lsl #2]
.else
    ldr w14, [x20, #FI_DP_IMM]
.endif
.if \cin
    msr nzcv, x17
.endif
.if \afield >= 0
    \insn w12, w13, w14
.else
    \insn w12, wzr, w14
.endif
    mrs x9, nzcv
    strb wzr, [x19, #FI_ST_LAZY_OP]
    str w9, [x19, #FI_ST_NZCV]
.if \store
    TH_STORE_RD w12
.endif
    ADVANCE
.endm

// A shift by an immediate: rd = rm <kind> imm5.  kind: 0 lsl, 1 lsr, 2 asr
.macro THSHIFTI name, kind
LP\name:
    LOAD_FLAGS
    ubfx w16, w17, #29, #1
    ldrb w13, [x20, #FI_DP_RM]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
.if \kind == 0
    cbz w14, 62f
    mov w9, #32
    sub w9, w9, w14
    lsr w9, w13, w9
    and w16, w9, #1
    lsl w13, w13, w14
.elseif \kind == 1
    cbnz w14, 61f
    lsr w16, w13, #31           // #0 is #32
    mov w13, #0
    b 62f
61:
    sub w9, w14, #1
    lsr w9, w13, w9
    and w16, w9, #1
    lsr w13, w13, w14
.else
    cbnz w14, 61f
    lsr w16, w13, #31
    asr w13, w13, #31
    b 62f
61:
    sub w9, w14, #1
    lsr w9, w13, w9
    and w16, w9, #1
    asr w13, w13, w14
.endif
62:
    mov w15, w13
    TH_PACK_LOGIC
    TH_STORE_RD w15
    ADVANCE
.endm

// A shift by a register: rd = rd <kind> (Rm & 0xFF).  kind: 0 lsl, 1 lsr, 2 asr, 3 ror
.macro THSHIFTR name, kind
LP\name:
    LOAD_FLAGS
    ubfx w16, w17, #29, #1
    ldrb w13, [x20, #FI_DI_RD]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_RM]
    ldr w14, [x19, x14, lsl #2]
    and w14, w14, #0xFF
    cbz w14, 62f
.if \kind == 0
    cmp w14, #32
    b.hs 63f
    mov w9, #32
    sub w9, w9, w14
    lsr w9, w13, w9
    and w16, w9, #1
    lsl w13, w13, w14
    b 62f
63:
    and w16, w13, #1
    csel w16, w16, wzr, eq      // exactly 32: the low bit, above it nothing
    mov w13, #0
.elseif \kind == 1
    cmp w14, #32
    b.hs 63f
    sub w9, w14, #1
    lsr w9, w13, w9
    and w16, w9, #1
    lsr w13, w13, w14
    b 62f
63:
    lsr w16, w13, #31
    csel w16, w16, wzr, eq
    mov w13, #0
.elseif \kind == 2
    cmp w14, #32
    b.hs 63f
    sub w9, w14, #1
    lsr w9, w13, w9
    and w16, w9, #1
    asr w13, w13, w14
    b 62f
63:
    lsr w16, w13, #31
    asr w13, w13, #31
.else
    and w14, w14, #31
    ror w13, w13, w14
    lsr w16, w13, #31
.endif
62:
    mov w15, w13
    TH_PACK_LOGIC
    TH_STORE_RD w15
    ADVANCE
.endm

// rd = Rm, extended / reversed.  kind: 0 sxth, 1 sxtb, 2 uxth, 3 uxtb, 4 rev, 5 rev16, 6 revsh
.macro THUNARY name, kind
LP\name:
    ldrb w13, [x20, #FI_DP_RM]
    ldr w13, [x19, x13, lsl #2]
.if \kind == 0
    sxth w12, w13
.elseif \kind == 1
    sxtb w12, w13
.elseif \kind == 2
    uxth w12, w13
.elseif \kind == 3
    uxtb w12, w13
.elseif \kind == 4
    rev w12, w13
.elseif \kind == 5
    rev16 w12, w13
.else
    rev16 w12, w13
    sxth w12, w12
.endif
    TH_STORE_RD w12
    ADVANCE
.endm

// A load or store.  form: 0 Rn + Rm, 1 Rn + imm, 2 SP + imm, 3 an absolute address (a literal)
.macro THMEM name, insn, load, form
LP\name:
.if \form == 0
    ldrb w9, [x20, #FI_DP_RN]
    ldr w10, [x19, x9, lsl #2]
    ldrb w9, [x20, #FI_DP_RM]
    ldr w9, [x19, x9, lsl #2]
    add w10, w10, w9
.elseif \form == 1
    ldrb w9, [x20, #FI_DP_RN]
    ldr w10, [x19, x9, lsl #2]
    ldr w9, [x20, #FI_DP_IMM]
    add w10, w10, w9
.elseif \form == 2
    ldr w10, [x19, #52]
    ldr w9, [x20, #FI_DP_IMM]
    add w10, w10, w9
.else
    ldr w10, [x20, #FI_DP_IMM]
.endif
    lsr w9, w10, #12
    ldr x9, [x23, x9, lsl #3]
    cbz x9, L(bail)
    and w11, w10, #0xFFF
.if \load
    \insn w12, [x9, x11]
    TH_STORE_RD w12
.else
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    \insn w12, [x9, x11]
.endif
    ADVANCE
.endm

.macro TH_STORE_LOOP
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
.endm

// Writes the registers of the list loaded from x9 (ascending), as Ldm does.
.macro TH_LOAD_LOOP
30:
    cbz w15, 31f
    rbit w16, w15
    clz w16, w16
    ldr w17, [x9], #4
    str w17, [x19, x16, lsl #2]
    sub w10, w15, #1
    and w15, w15, w10
    b 30b
31:
.endm

    THLOG h_ThumbAnd, 0
    THLOG h_ThumbEor, 1
    THLOG h_ThumbOrr, 2
    THLOG h_ThumbBic, 3
    THLOG h_ThumbMvn, 4
    THLOG h_ThumbTst, 5

    THARITH h_ThumbAddReg3, adds, FI_DP_RN, 0, 0, 1
    THARITH h_ThumbSubReg3, subs, FI_DP_RN, 0, 0, 1
    THARITH h_ThumbAddImm3, adds, FI_DP_RN, 1, 0, 1
    THARITH h_ThumbSubImm3, subs, FI_DP_RN, 1, 0, 1
    THARITH h_ThumbCmpImm8, subs, FI_DI_RD, 1, 0, 0
    THARITH h_ThumbAddImm8, adds, FI_DI_RD, 1, 0, 1
    THARITH h_ThumbSubImm8, subs, FI_DI_RD, 1, 0, 1
    THARITH h_ThumbAdc, adcs, FI_DI_RD, 0, 1, 1
    THARITH h_ThumbSbc, sbcs, FI_DI_RD, 0, 1, 1
    THARITH h_ThumbNeg, subs, -1, 0, 0, 1
    THARITH h_ThumbCmpReg, subs, FI_DI_RD, 0, 0, 0
    THARITH h_ThumbCmpHi, subs, FI_DI_RD, 0, 0, 0
    THARITH h_ThumbCmn, adds, FI_DI_RD, 0, 0, 0

    THSHIFTI h_ThumbLslImm, 0
    THSHIFTI h_ThumbLsrImm, 1
    THSHIFTI h_ThumbAsrImm, 2
    THSHIFTR h_ThumbLslReg, 0
    THSHIFTR h_ThumbLsrReg, 1
    THSHIFTR h_ThumbAsrReg, 2
    THSHIFTR h_ThumbRor, 3

    THUNARY h_ThumbSxth, 0
    THUNARY h_ThumbSxtb, 1
    THUNARY h_ThumbUxth, 2
    THUNARY h_ThumbUxtb, 3
    THUNARY h_ThumbRev, 4
    THUNARY h_ThumbRev16, 5
    THUNARY h_ThumbRevsh, 6

    THMEM h_ThumbLdrReg, ldr, 1, 0
    THMEM h_ThumbStrReg, str, 0, 0
    THMEM h_ThumbLdrImm5, ldr, 1, 1
    THMEM h_ThumbStrImm5, str, 0, 1
    THMEM h_ThumbLdrbReg, ldrb, 1, 0
    THMEM h_ThumbStrbReg, strb, 0, 0
    THMEM h_ThumbLdrbImm5, ldrb, 1, 1
    THMEM h_ThumbStrbImm5, strb, 0, 1
    THMEM h_ThumbLdrhReg, ldrh, 1, 0
    THMEM h_ThumbStrhReg, strh, 0, 0
    THMEM h_ThumbLdrhImm5, ldrh, 1, 1
    THMEM h_ThumbStrhImm5, strh, 0, 1
    THMEM h_ThumbLdrsb, ldrsb, 1, 0
    THMEM h_ThumbLdrsh, ldrsh, 1, 0
    THMEM h_ThumbLdrSp, ldr, 1, 2
    THMEM h_ThumbStrSp, str, 0, 2
    THMEM h_ThumbLdrPc, ldr, 1, 3

L(h_ThumbAddPcImm):
    ldr w12, [x20, #FI_DP_IMM]
    TH_STORE_RD w12
    ADVANCE

L(h_ThumbAddSpImm):
    ldr w13, [x19, #52]
    ldr w14, [x20, #FI_DP_IMM]
    add w12, w13, w14
    TH_STORE_RD w12
    ADVANCE

L(h_ThumbAddSpImm7):
    ldr w13, [x19, #52]
    ldr w14, [x20, #FI_DP_IMM]
    add w13, w13, w14
    str w13, [x19, #52]
    ADVANCE

L(h_ThumbSubSpImm7):
    ldr w13, [x19, #52]
    ldr w14, [x20, #FI_DP_IMM]
    sub w13, w13, w14
    str w13, [x19, #52]
    ADVANCE

// Add / Mov of a high register: a write to the PC is a branch, left to C++
L(h_ThumbAddHi):
    ldrb w14, [x20, #FI_DI_RD]
    cmp w14, #15
    b.eq L(bail)
    ldr w13, [x19, x14, lsl #2]
    ldrb w15, [x20, #FI_DP_RM]
    ldr w15, [x19, x15, lsl #2]
    add w12, w13, w15
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_ThumbMovHi):
    ldrb w14, [x20, #FI_DI_RD]
    cmp w14, #15
    b.eq L(bail)
    ldrb w15, [x20, #FI_DP_RM]
    ldr w12, [x19, x15, lsl #2]
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_ThumbPush):
    BLOCK_PREP 13
    TH_STORE_LOOP
    ldrsb w10, [x20, #FI_LSM_BASE_OFF]
    add w10, w14, w10
    str w10, [x19, #52]
    ADVANCE

L(h_ThumbPop):
    BLOCK_PREP 13
    TH_LOAD_LOOP
    ldrsh w10, [x20, #FI_LSM_WB_DELTA]
    add w10, w14, w10
    str w10, [x19, #52]
    ldrh w15, [x20, #FI_LSM_REG_LIST]
    tbnz w15, #15, 34f
    ADVANCE
34:                                // a pop of the PC returns: Bx-like, no mode switch check beyond bit 0
    ldr w10, [x19, #60]
    and w11, w10, #1
    strb w11, [x19, #FI_ST_THUMB]
    bic w21, w10, #1
    TICKS
    CHAIN

L(h_ThumbLdmia):
    BLOCK_PREP
    TH_LOAD_LOOP
    ldrh w15, [x20, #FI_LSM_REG_LIST]
    lsr w15, w15, w13
    tbnz w15, #0, 35f           // the base is in the list: no writeback
    ldrsh w10, [x20, #FI_LSM_WB_DELTA]
    add w10, w14, w10
    str w10, [x19, x13, lsl #2]
35:
    ADVANCE

L(h_ThumbStmia):
    BLOCK_PREP
    TH_STORE_LOOP
    ldrsh w10, [x20, #FI_LSM_WB_DELTA]
    add w10, w14, w10
    str w10, [x19, x13, lsl #2]
    ADVANCE

L(h_ThumbBCond):
    COND_CHECK L(cond_fail)
    ldr w21, [x20, #FI_BR_TARGET]
    TICKS
    CHAIN

L(h_ThumbB):
    ldr w21, [x20, #FI_BR_TARGET]
    TICKS
    CHAIN

L(h_ThumbBx):
    ldrb w9, [x20, #FI_DP_RM]
    ldr w10, [x19, x9, lsl #2]
    and w11, w10, #1
    strb w11, [x19, #FI_ST_THUMB]
    bic w21, w10, #1
    TICKS
    CHAIN

L(h_ThumbBlxReg):
    ldrb w9, [x20, #FI_DP_RM]
    ldr w10, [x19, x9, lsl #2]
    add w9, w21, #2
    orr w9, w9, #1
    str w9, [x19, #56]
    and w11, w10, #1
    strb w11, [x19, #FI_ST_THUMB]
    bic w21, w10, #1
    TICKS
    CHAIN

L(h_ThumbBl):
    ldr w9, [x20, #FI_BR_LR]
    str w9, [x19, #56]
    ldr w21, [x20, #FI_BR_TARGET]
    TICKS
    CHAIN

L(h_ThumbBlxImm):
    ldr w9, [x20, #FI_BR_LR]
    str w9, [x19, #56]
    strb wzr, [x19, #FI_ST_THUMB]
    ldr w21, [x20, #FI_BR_TARGET]
    TICKS
    CHAIN

// ---------------------------------------------------------------------------------------------
// VFP. The registers are the u32 words at FI_ST_VFP; a double is two of them (low word first, so
// it is the same bits as the host's, at a 4 byte alignment). The results are the host's own
// arithmetic, like the C++ handlers, and a multiply-accumulate is fused the way the compiler fuses
// `a + b * c` there.
// ---------------------------------------------------------------------------------------------

// sd = sn <insn> sm.  d: 0 single, 1 double
.macro VFP3 name, insn, d
LP\name:
    COND_CHECK L(cond_fail)
    add x13, x19, #FI_ST_VFP
    ldrb w9, [x20, #FI_VFP_SD]
    ldrb w10, [x20, #FI_VFP_SN]
    ldrb w11, [x20, #FI_VFP_SM]
.if \d
    ldr d1, [x13, x10, lsl #3]
    ldr d2, [x13, x11, lsl #3]
    \insn d0, d1, d2
    str d0, [x13, x9, lsl #3]
.else
    ldr s1, [x13, x10, lsl #2]
    ldr s2, [x13, x11, lsl #2]
    \insn s0, s1, s2
    str s0, [x13, x9, lsl #2]
.endif
    ADVANCE
.endm

// sd = sd <fused> sn * sm
.macro VFPMLA name, insn, d
LP\name:
    COND_CHECK L(cond_fail)
    add x13, x19, #FI_ST_VFP
    ldrb w9, [x20, #FI_VFP_SD]
    ldrb w10, [x20, #FI_VFP_SN]
    ldrb w11, [x20, #FI_VFP_SM]
.if \d
    ldr d0, [x13, x9, lsl #3]
    ldr d1, [x13, x10, lsl #3]
    ldr d2, [x13, x11, lsl #3]
    \insn d0, d1, d2, d0
    str d0, [x13, x9, lsl #3]
.else
    ldr s0, [x13, x9, lsl #2]
    ldr s1, [x13, x10, lsl #2]
    ldr s2, [x13, x11, lsl #2]
    \insn s0, s1, s2, s0
    str s0, [x13, x9, lsl #2]
.endif
    ADVANCE
.endm

// sd = <insn> sm  (one source)
.macro VFP2 name, insn, d
LP\name:
    COND_CHECK L(cond_fail)
    add x13, x19, #FI_ST_VFP
    ldrb w9, [x20, #FI_VFP_SD]
    ldrb w11, [x20, #FI_VFP_SM]
.if \d
    ldr d1, [x13, x11, lsl #3]
    \insn d0, d1
    str d0, [x13, x9, lsl #3]
.else
    ldr s1, [x13, x11, lsl #2]
    \insn s0, s1
    str s0, [x13, x9, lsl #2]
.endif
    ADVANCE
.endm

// Compare sd with sm (or zero): the FPSCR flags are what fcmp leaves in NZCV.
.macro VCMP name, d, zero
LP\name:
    COND_CHECK L(cond_fail)
    add x13, x19, #FI_ST_VFP
    ldrb w9, [x20, #FI_VFP_SD]
    ldrb w11, [x20, #FI_VFP_SM]
.if \d
    ldr d1, [x13, x9, lsl #3]
.if \zero
    fcmp d1, #0.0
.else
    ldr d2, [x13, x11, lsl #3]
    fcmp d1, d2
.endif
.else
    ldr s1, [x13, x9, lsl #2]
.if \zero
    fcmp s1, #0.0
.else
    ldr s2, [x13, x11, lsl #2]
    fcmp s1, s2
.endif
.endif
    mrs x9, nzcv
    ldr w10, [x19, #FI_ST_FPSCR]
    and w10, w10, #0x0FFFFFFF
    and w9, w9, #0xF0000000
    orr w10, w10, w9
    str w10, [x19, #FI_ST_FPSCR]
    ADVANCE
.endm

// VCVT between a float or double and an integer in an S register.  Flags bit 0: unsigned.
//   kind: 0 float -> int, 1 int -> float, 2 double -> int, 3 int -> double
.macro VCVT name, kind
LP\name:
    COND_CHECK L(cond_fail)
    add x13, x19, #FI_ST_VFP
    ldrb w9, [x20, #FI_VFP_SD]
    ldrb w11, [x20, #FI_VFP_SM]
    ldrb w14, [x20, #FI_VFP_FLAGS]
.if \kind == 0
    ldr s1, [x13, x11, lsl #2]
    tbnz w14, #0, 71f
    fcvtzs w12, s1
    b 72f
71:
    fcvtzu w12, s1
72:
    str w12, [x13, x9, lsl #2]
.elseif \kind == 1
    ldr w12, [x13, x11, lsl #2]
    tbnz w14, #0, 71f
    scvtf s0, w12
    b 72f
71:
    ucvtf s0, w12
72:
    str s0, [x13, x9, lsl #2]
.elseif \kind == 2
    ldr d1, [x13, x11, lsl #3]
    tbnz w14, #0, 71f
    fcvtzs w12, d1
    b 72f
71:
    fcvtzu w12, d1
72:
    str w12, [x13, x9, lsl #2]
.else
    ldr w12, [x13, x11, lsl #2]
    tbnz w14, #0, 71f
    scvtf d0, w12
    b 72f
71:
    ucvtf d0, w12
72:
    str d0, [x13, x9, lsl #3]
.endif
    ADVANCE
.endm

// VLDR / VSTR.  d: 0 one word, 1 two.  The page has to be mapped (and for two words both in it).
.macro VMEM name, load, d
LP\name:
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_VFP_RN]
    ldr w10, [x19, x9, lsl #2]
    ldrsh w9, [x20, #FI_VFP_OFFSET]
    add w10, w10, w9
    lsr w9, w10, #12
    ldr x9, [x23, x9, lsl #3]
    cbz x9, L(bail)
    and w11, w10, #0xFFF
.if \d
    cmp w11, #0xFF8
    b.hi L(bail)
.endif
    add x9, x9, x11
    add x13, x19, #FI_ST_VFP
    ldrb w14, [x20, #FI_VFP_SD]
.if \d
    add x13, x13, x14, lsl #3
.if \load
    ldr x12, [x9]
    str x12, [x13]
.else
    ldr x12, [x13]
    str x12, [x9]
.endif
.else
    add x13, x13, x14, lsl #2
.if \load
    ldr w12, [x9]
    str w12, [x13]
.else
    ldr w12, [x13]
    str w12, [x9]
.endif
.endif
    ADVANCE
.endm

// VLDM / VSTM: sn registers from sd, in words (one per S register, two per D register).
.macro VBLOCK name, load, d
LP\name:
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_VFP_RN]
    ldr w14, [x19, x9, lsl #2]             // the base
    ldrb w12, [x20, #FI_VFP_SN]
    lsl w12, w12, #(2 + \d)                // the bytes
    ldrb w15, [x20, #FI_VFP_FLAGS]
    sub w10, w14, w12
    tst w15, #2
    csel w11, w10, w14, ne                 // the first address: the base, or below it for DB
    add w10, w11, w12
    sub w10, w10, #4                       // the last word
    lsr w16, w11, #12
    lsr w10, w10, #12
    cmp w16, w10
    b.ne L(bail)
    ldr x9, [x23, x16, lsl #3]
    cbz x9, L(bail)
    and w16, w11, #0xFFF
    add x9, x9, x16
    // writeback value: the first address for DB, else the base + the bytes (kept in w11 / w10)
    add w10, w14, w12
    tst w15, #2
    csel w10, w11, w10, ne
    ldrb w16, [x20, #FI_VFP_SN]
.if \d
    lsl w16, w16, #1
.endif
    ldrb w17, [x20, #FI_VFP_SD]
    add x13, x19, #FI_ST_VFP
    add x13, x13, x17, lsl #(2 + \d)
    cbz w16, 74f
73:
.if \load
    ldr w17, [x9], #4
    str w17, [x13], #4
.else
    ldr w17, [x13], #4
    str w17, [x9], #4
.endif
    subs w16, w16, #1
    b.ne 73b
74:
    tbz w15, #0, 75f
    ldrb w9, [x20, #FI_VFP_RN]
    str w10, [x19, x9, lsl #2]
75:
    ADVANCE
.endm

    VFP3 h_VaddS, fadd, 0
    VFP3 h_VsubS, fsub, 0
    VFP3 h_VmulS, fmul, 0
    VFP3 h_VdivS, fdiv, 0
    VFP3 h_VnmulS, fnmul, 0
    VFP3 h_VaddD, fadd, 1
    VFP3 h_VsubD, fsub, 1
    VFP3 h_VmulD, fmul, 1
    VFP3 h_VdivD, fdiv, 1
    VFP3 h_VnmulD, fnmul, 1
    VFPMLA h_VmlaS, fmadd, 0
    VFPMLA h_VmlsS, fmsub, 0
    VFPMLA h_VnmlaS, fnmadd, 0
    VFPMLA h_VnmlsS, fnmsub, 0
    VFPMLA h_VmlaD, fmadd, 1
    VFPMLA h_VmlsD, fmsub, 1
    VFPMLA h_VnmlaD, fnmadd, 1
    VFPMLA h_VnmlsD, fnmsub, 1
    VFP2 h_VabsS, fabs, 0
    VFP2 h_VnegS, fneg, 0
    VFP2 h_VsqrtS, fsqrt, 0
    VFP2 h_VabsD, fabs, 1
    VFP2 h_VnegD, fneg, 1
    VFP2 h_VsqrtD, fsqrt, 1
    VFP2 h_VmovS, fmov, 0
    VFP2 h_VmovD, fmov, 1
    VCMP h_VcmpS, 0, 0
    VCMP h_VcmpD, 1, 0
    VCMP h_VcmpzS, 0, 1
    VCMP h_VcmpzD, 1, 1
    VCVT h_VcvtSToInt, 0
    VCVT h_VcvtIntToS, 1
    VCVT h_VcvtDToInt, 2
    VCVT h_VcvtIntToD, 3
    VMEM h_VldrS, 1, 0
    VMEM h_VstrS, 0, 0
    VMEM h_VldrD, 1, 1
    VMEM h_VstrD, 0, 1
    VBLOCK h_VldmS, 1, 0
    VBLOCK h_VstmS, 0, 0
    VBLOCK h_VldmD, 1, 1
    VBLOCK h_VstmD, 0, 1

L(h_VcvtDToS):
    COND_CHECK L(cond_fail)
    add x13, x19, #FI_ST_VFP
    ldrb w9, [x20, #FI_VFP_SD]
    ldrb w11, [x20, #FI_VFP_SM]
    ldr d1, [x13, x11, lsl #3]
    fcvt s0, d1
    str s0, [x13, x9, lsl #2]
    ADVANCE

L(h_VcvtSToD):
    COND_CHECK L(cond_fail)
    add x13, x19, #FI_ST_VFP
    ldrb w9, [x20, #FI_VFP_SD]
    ldrb w11, [x20, #FI_VFP_SM]
    ldr s1, [x13, x11, lsl #2]
    fcvt d0, s1
    str d0, [x13, x9, lsl #3]
    ADVANCE

L(h_VmovImmS):
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_VIMM_SD]
    ldr w10, [x20, #FI_VIMM_LO]
    add x13, x19, #FI_ST_VFP
    str w10, [x13, x9, lsl #2]
    ADVANCE

L(h_VmovImmD):
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_VIMM_SD]
    ldr w10, [x20, #FI_VIMM_LO]
    ldr w11, [x20, #FI_VIMM_HI]
    add x13, x19, #FI_ST_VFP
    add x13, x13, x9, lsl #3
    str w10, [x13]
    str w11, [x13, #4]
    ADVANCE

// ARM <-> VFP register transfers. The PC as a register is left to C++.
L(h_VmovArmToS):
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_VFP_RT]
    ldr w10, [x19, x9, lsl #2]
    ldrb w9, [x20, #FI_VFP_SD]
    add x13, x19, #FI_ST_VFP
    str w10, [x13, x9, lsl #2]
    ADVANCE

L(h_VmovSToArm):
    ldrb w9, [x20, #FI_VFP_RT]
    cmp w9, #15
    b.eq L(bail)
    COND_CHECK L(cond_fail)
    ldrb w10, [x20, #FI_VFP_RT]
    ldrb w9, [x20, #FI_VFP_SD]
    add x13, x19, #FI_ST_VFP
    ldr w11, [x13, x9, lsl #2]
    str w11, [x19, x10, lsl #2]
    ADVANCE

L(h_VmovArmToD):
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_VFP_RT]
    ldr w10, [x19, x9, lsl #2]
    ldrb w9, [x20, #FI_VFP_RT2]
    ldr w11, [x19, x9, lsl #2]
    ldrb w9, [x20, #FI_VFP_SD]
    add x13, x19, #FI_ST_VFP
    add x13, x13, x9, lsl #3
    str w10, [x13]
    str w11, [x13, #4]
    ADVANCE

L(h_VmovDToArm):
    ldrb w9, [x20, #FI_VFP_RT]
    cmp w9, #15
    b.eq L(bail)
    ldrb w9, [x20, #FI_VFP_RT2]
    cmp w9, #15
    b.eq L(bail)
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_VFP_SD]
    add x13, x19, #FI_ST_VFP
    add x13, x13, x9, lsl #3
    ldr w10, [x13]
    ldr w11, [x13, #4]
    ldrb w9, [x20, #FI_VFP_RT]
    str w10, [x19, x9, lsl #2]
    ldrb w9, [x20, #FI_VFP_RT2]
    str w11, [x19, x9, lsl #2]
    ADVANCE

L(h_Vmrs):
    ldrb w9, [x20, #FI_VFP_RT]
    cmp w9, #15
    b.ne 76f
    COND_CHECK L(cond_fail)
    ldr w10, [x19, #FI_ST_FPSCR]
    and w10, w10, #0xF0000000
    strb wzr, [x19, #FI_ST_LAZY_OP]
    str w10, [x19, #FI_ST_NZCV]
    ADVANCE
76:
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_VFP_RT]
    ldr w10, [x19, #FI_ST_FPSCR]
    str w10, [x19, x9, lsl #2]
    ADVANCE

L(h_Vmsr):
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_VFP_RT]
    ldr w10, [x19, x9, lsl #2]
    str w10, [x19, #FI_ST_FPSCR]
    ADVANCE

// ---------------------------------------------------------------------------------------------
// The fused compare/test + branch instructions. The ticks are added, the flags (w9 = NZCV in
// bits 31-28) are stored packed, and the branch is taken or the next instruction runs, as the C++
// handlers do (these only exist for an instruction that is always executed).
// ---------------------------------------------------------------------------------------------

// The flags are in x9 (from `mrs x9, nzcv`, bits 31-28 only).
.macro FUSED_FINISH
    strb wzr, [x19, #FI_ST_LAZY_OP]
    str w9, [x19, #FI_ST_NZCV]
    ldrb w10, [x20, #FI_DI_TICKS]
    add w22, w22, w10
    ldrb w10, [x20, #FI_FUSED_COND]
    ldrh w11, [x24, x10, lsl #1]
    lsr w12, w9, #28
    lsr w11, w11, w12
    tbz w11, #0, 85f
    ldr w21, [x20, #FI_FUSED_TARGET]
    CHAIN
85:
    ldrb w10, [x20, #FI_FUSED_SIZE]
    add w21, w21, w10
    add x20, x20, #FI_DI_SIZEOF
    DISPATCH
.endm

// [Thumb] SUBS Rd, Rn, <imm | Rm> / CMP Rn, <imm | Rm>; B<cond>.
//   src: the register field of the first operand, bkind: 0 = Rm (fused.rm), 1 = the immediate
.macro FUSED_SUB name, src, bkind, store
LP\name:
    ldrb w13, [x20, #\src]
    ldr w13, [x19, x13, lsl #2]
.if \bkind == 0
    ldrb w14, [x20, #FI_FUSED_RM]
    ldr w14, [x19, x14, lsl #2]
.else
    ldr w14, [x20, #FI_FUSED_IMM]
.endif
    subs w12, w13, w14
    mrs x9, nzcv
.if \store
    ldrb w15, [x20, #FI_DI_RD]
    str w12, [x19, x15, lsl #2]
.endif
    FUSED_FINISH
.endm

// TST / TEQ (an immediate with the carry of the rotation, or a register), then the branch.
//   imm: 1 immediate (fused.rm 0xFE: the carry is bit 31 of it), 0 register
.macro FUSED_LOG name, op, imm
LP\name:
    LOAD_FLAGS
    ldrb w13, [x20, #FI_FUSED_RN]
    ldr w13, [x19, x13, lsl #2]
.if \imm
    ldr w14, [x20, #FI_FUSED_IMM]
.else
    ldrb w14, [x20, #FI_FUSED_RM]
    ldr w14, [x19, x14, lsl #2]
.endif
    \op w15, w13, w14
    tst w15, w15
    mrs x9, nzcv
    and w9, w9, #0xC0000000
.if \imm
    lsr w10, w14, #31
    lsl w10, w10, #29
    and w16, w17, #0x20000000
    ldrb w11, [x20, #FI_FUSED_RM]
    cmp w11, #0xFE
    csel w16, w10, w16, eq
    and w10, w17, #0x10000000
    orr w9, w9, w16
    orr w9, w9, w10
.else
    and w10, w17, #0x30000000
    orr w9, w9, w10
.endif
    FUSED_FINISH
.endm

L(h_FusedAddCmpBcc):
    ldrb w13, [x20, #FI_FUSED_RN]
    ldr w13, [x19, x13, lsl #2]
    ldr w14, [x20, #FI_FUSED_IMM]
    add w12, w13, w14
    ldrb w15, [x20, #FI_DI_RD]
    str w12, [x19, x15, lsl #2]
    ldrb w14, [x20, #FI_FUSED_RM]
    ldr w14, [x19, x14, lsl #2]
    subs wzr, w12, w14
    mrs x9, nzcv
    FUSED_FINISH

// SUBS Rd, Rn, #imm; BNE self, as 16 iterations at most: w15 = the value before the last
// subtraction, w13 = the value after, w10 = the iterations.
.macro UNROLLED_COUNT
    ldr w14, [x20, #FI_FUSED_IMM]
    cmp w14, #1
    b.ne 86f
    sub w9, w13, #1
    mov w10, #16
    cmp w9, #16
    csel w10, w13, w10, lo
    sub w15, w10, #1
    sub w15, w13, w15
    sub w13, w13, w10
    b 88f
86:
    mov w10, #0
87:
    mov w15, w13
    sub w13, w13, w14
    add w10, w10, #1
    cbz w13, 88f
    cmp w10, #16
    b.lo 87b
88:
.endm

// The result of the loop: the flags of (w15 - imm), the ticks of the iterations (w10), and either
// back to the block (the count is not zero) or on past the fused instruction.
.macro UNROLLED_FINISH
    ldr w14, [x20, #FI_FUSED_IMM]
    subs wzr, w15, w14
    mrs x9, nzcv
    strb wzr, [x19, #FI_ST_LAZY_OP]
    str w9, [x19, #FI_ST_NZCV]
    ldrb w9, [x20, #FI_DI_TICKS]
    madd w22, w9, w10, w22
    cbz w13, 89f
    CHAIN
89:
    ldrb w10, [x20, #FI_FUSED_SIZE]
    add w21, w21, w10
    add x20, x20, #FI_DI_SIZEOF
    DISPATCH
.endm

L(h_ThumbUnrolledSubsLoop):
    ldrb w16, [x20, #FI_DI_RD]
    ldr w13, [x19, x16, lsl #2]
    UNROLLED_COUNT
    str w13, [x19, x16, lsl #2]
    UNROLLED_FINISH

L(h_ArmUnrolledSubsLoop):
    ldrb w16, [x20, #FI_DI_RD]
    ldrb w11, [x20, #FI_FUSED_RN]
    ldr w13, [x19, x11, lsl #2]
    cmp w16, w11
    b.ne 91f
    UNROLLED_COUNT
    str w13, [x19, x16, lsl #2]
    UNROLLED_FINISH
91:                                 // Rd != Rn: one iteration
    ldr w14, [x20, #FI_FUSED_IMM]
    mov w15, w13
    sub w13, w13, w14
    str w13, [x19, x16, lsl #2]
    mov w10, #1
    UNROLLED_FINISH

L(h_ThumbUnrolledCmpLoop):
    ldrb w13, [x20, #FI_FUSED_RN]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_FUSED_RM]
    ldr w14, [x19, x14, lsl #2]
    subs w12, w13, w14
    mrs x9, nzcv
    strb wzr, [x19, #FI_ST_LAZY_OP]
    str w9, [x19, #FI_ST_NZCV]
    TICKS
    cbz w12, 89f
    CHAIN
89:
    ldrb w10, [x20, #FI_FUSED_SIZE]
    add w21, w21, w10
    add x20, x20, #FI_DI_SIZEOF
    DISPATCH

    FUSED_SUB h_FusedSubsBcc, FI_FUSED_RN, 1, 1
    FUSED_SUB h_FusedSubsRegBcc, FI_FUSED_RN, 0, 1
    FUSED_SUB h_FusedCmpBcc, FI_FUSED_RN, 1, 0
    FUSED_SUB h_FusedCmpRegBcc, FI_FUSED_RN, 0, 0
    FUSED_SUB h_ThumbFusedSubsBcc, FI_DI_RD, 1, 1
    FUSED_SUB h_ThumbFusedCmpBcc, FI_FUSED_RN, 1, 0
    FUSED_SUB h_ThumbFusedCmpRegBcc, FI_FUSED_RN, 0, 0
    FUSED_LOG h_FusedTstBcc, and, 1
    FUSED_LOG h_FusedTstRegBcc, and, 0
    FUSED_LOG h_FusedTeqBcc, eor, 1
    FUSED_LOG h_FusedTeqRegBcc, eor, 0
    FUSED_LOG h_ThumbFusedTstBcc, and, 0


// ---------------------------------------------------------------------------------------------
// Saturating arithmetic (the Q flag is bit 27 of cpsr_other), packing, SEL, USAD8, 16-bit
// multiplies, and the parallel add / subtract (GE flags: bits 19-16 of cpsr_other).
// ---------------------------------------------------------------------------------------------

// w16 != 0: the Q flag is set
.macro SET_Q_IF_W16
    cbz w16, 77f
    ldr w9, [x19, #FI_ST_CPSR_OTHER]
    orr w9, w9, #0x08000000
    str w9, [x19, #FI_ST_CPSR_OTHER]
77:
.endm

// QADD, QSUB, QDADD, QDSUB (Rd = Rm op Rn). kind: 0 add, 1 sub, 2 double and add, 3 double and sub
.macro QARITH name, kind
LP\name:
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RM]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_RN]
    ldr w14, [x19, x14, lsl #2]
    mov w16, #0
.if \kind >= 2
    adds w15, w14, w14
    mov w9, #0x7FFFFFFF
    eor w9, w9, w14, asr #31
    csel w14, w9, w15, vs
    cset w16, vs
.endif
.if \kind == 0 || \kind == 2
    adds w12, w13, w14
.else
    subs w12, w13, w14
.endif
    mov w9, #0x7FFFFFFF
    eor w9, w9, w13, asr #31
    csel w12, w9, w12, vs
    cset w10, vs
    orr w16, w16, w10
    ldrb w15, [x20, #FI_DI_RD]
    str w12, [x19, x15, lsl #2]
    SET_Q_IF_W16
    ADVANCE
.endm

// The shifted Rm of SSAT / USAT (LSL, or ASR where #0 is #31): w13
.macro SAT_SHIFTED
    ldrb w13, [x20, #FI_DP_RM]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
    ldrb w15, [x20, #FI_DP_SHIFT_TYPE]
    cmp w15, #2
    b.ne 78f
    cmp w14, #0
    mov w9, #31
    csel w14, w9, w14, eq
    asr w13, w13, w14
    b 79f
78:
    lsl w13, w13, w14
79:
.endm

L(h_Ssat):
    COND_CHECK L(cond_fail)
    SAT_SHIFTED
    ldr w15, [x20, #FI_DP_IMM]
    sxtw x12, w13
    sub w9, w15, #1
    mov x10, #1
    lsl x10, x10, x9
    sub x11, x10, #1            // the largest
    neg x10, x10                // the smallest
    cmp x12, x11
    csel x12, x11, x12, gt
    cset w16, gt
    cmp x12, x10
    csel x12, x10, x12, lt
    cset w9, lt
    orr w16, w16, w9
    ldrb w15, [x20, #FI_DI_RD]
    str w12, [x19, x15, lsl #2]
    SET_Q_IF_W16
    ADVANCE

L(h_Usat):
    COND_CHECK L(cond_fail)
    SAT_SHIFTED
    ldr w15, [x20, #FI_DP_IMM]
    mov w10, #1
    lsl w10, w10, w15
    sub w10, w10, #1            // the largest (0 for 0 bits)
    cmp w13, w10
    csel w12, w10, w13, hi
    cset w16, hi
    cmp w13, #0
    csel w12, wzr, w12, lt
    cset w9, lt
    orr w16, w16, w9
    ldrb w15, [x20, #FI_DI_RD]
    str w12, [x19, x15, lsl #2]
    SET_Q_IF_W16
    ADVANCE

L(h_Pkhbt):
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RM]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
    lsl w13, w13, w14
    and w13, w13, #0xFFFF0000
    ldrb w15, [x20, #FI_DP_RN]
    ldr w12, [x19, x15, lsl #2]
    and w12, w12, #0xFFFF
    orr w12, w12, w13
    TH_STORE_RD w12
    ADVANCE

L(h_Pkhtb):
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RM]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
    cmp w14, #0
    mov w9, #31
    csel w14, w9, w14, eq
    asr w13, w13, w14
    and w13, w13, #0xFFFF
    ldrb w15, [x20, #FI_DP_RN]
    ldr w12, [x19, x15, lsl #2]
    and w12, w12, #0xFFFF0000
    orr w12, w12, w13
    TH_STORE_RD w12
    ADVANCE

L(h_Sel):
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RN]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_RM]
    ldr w14, [x19, x14, lsl #2]
    ldr w9, [x19, #FI_ST_CPSR_OTHER]
    ubfx w9, w9, #16, #4        // GE: one bit per byte, spread to a byte mask
    mov w10, #0x4081
    movk w10, #0x20, lsl #16    // 0x00204081
    mul w9, w9, w10
    and w9, w9, #0x01010101
    mov w10, #0xFF
    mul w9, w9, w10
    and w12, w13, w9
    bic w11, w14, w9
    orr w12, w12, w11
    TH_STORE_RD w12
    ADVANCE

// USAD8 / USADA8
.macro USAD name, acc
LP\name:
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RN]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_RM]
    ldr w14, [x19, x14, lsl #2]
    fmov s0, w13
    fmov s1, w14
    uabdl v2.8h, v0.8b, v1.8b
    addv h2, v2.8h
    umov w12, v2.h[0]
.if \acc
    ldr w15, [x20, #FI_DP_IMM]
    ldr w15, [x19, x15, lsl #2]
    add w12, w12, w15
.endif
    TH_STORE_RD w12
    ADVANCE
.endm

// SXTAB16 / UXTAB16 (Rn == 15: no add)
.macro EXT16 name, ext
LP\name:
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RM]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_SHIFT_IMM]
    ror w13, w13, w14
    ldrb w14, [x20, #FI_DP_RN]
    ldr w15, [x19, x14, lsl #2]
    cmp w14, #15
    csel w15, wzr, w15, eq
    \ext w9, w13
    lsr w10, w13, #16
    \ext w10, w10
    and w11, w15, #0xFFFF
    add w11, w11, w9
    and w11, w11, #0xFFFF
    lsr w12, w15, #16
    add w12, w12, w10
    and w12, w12, #0xFFFF
    orr w12, w11, w12, lsl #16
    TH_STORE_RD w12
    ADVANCE
.endm

// The operand halves of a 16-bit multiply: w13 = Rm (x: top or bottom half), w14 = Rs (y)
.macro MUL_XY_OPS
    ldrb w13, [x20, #FI_MUL_RM]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_MUL_RS]
    ldr w14, [x19, x14, lsl #2]
    ldrb w15, [x20, #FI_MUL_FLAGS]
    tbz w15, #0, 76f
    asr w13, w13, #16
    b 75f
76:
    sxth w13, w13
75:
    tbz w15, #1, 76f
    asr w14, w14, #16
    b 75f
76:
    sxth w14, w14
75:
.endm

L(h_Smulxy):
    COND_CHECK L(cond_fail)
    MUL_XY_OPS
    mul w12, w13, w14
    TH_STORE_RD w12
    ADVANCE

L(h_Smlaxy):
    COND_CHECK L(cond_fail)
    MUL_XY_OPS
    mul w12, w13, w14
    ldrb w15, [x20, #FI_MUL_RN]
    ldr w15, [x19, x15, lsl #2]
    adds w12, w12, w15
    cset w16, vs
    TH_STORE_RD w12
    SET_Q_IF_W16
    ADVANCE

// SMULW / SMLAW: Rm * (the top or bottom half of Rs) >> 16
.macro MUL_WY_OPS
    ldrb w13, [x20, #FI_MUL_RM]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_MUL_RS]
    ldr w14, [x19, x14, lsl #2]
    ldrb w15, [x20, #FI_MUL_FLAGS]
    tbz w15, #1, 76f
    asr w14, w14, #16
    b 75f
76:
    sxth w14, w14
75:
    smull x12, w13, w14
    asr x12, x12, #16
.endm

L(h_Smulwy):
    COND_CHECK L(cond_fail)
    MUL_WY_OPS
    TH_STORE_RD w12
    ADVANCE

L(h_Smlawy):
    COND_CHECK L(cond_fail)
    MUL_WY_OPS
    ldrb w15, [x20, #FI_MUL_RN]
    ldr w15, [x19, x15, lsl #2]
    adds w12, w12, w15
    cset w16, vs
    TH_STORE_RD w12
    SET_Q_IF_W16
    ADVANCE

L(h_Smlalxy):
    COND_CHECK L(cond_fail)
    MUL_XY_OPS
    smull x12, w13, w14
    ldrb w15, [x20, #FI_DI_RD]
    ldr w9, [x19, x15, lsl #2]
    ldrb w10, [x20, #FI_MUL_RDHI]
    ldr w10, [x19, x10, lsl #2]
    orr x9, x9, x10, lsl #32
    add x12, x12, x9
    str w12, [x19, x15, lsl #2]
    lsr x12, x12, #32
    ldrb w10, [x20, #FI_MUL_RDHI]
    str w12, [x19, x10, lsl #2]
    ADVANCE

// The PC as a source: a constant put in r15 for the next instruction (no ticks, no PC change)
L(h_PcSetup):
    ldr w9, [x20, #FI_DI_IMM32]
    str w9, [x19, #60]
    add x20, x20, #FI_DI_SIZEOF
    DISPATCH

// Parallel add / subtract that set GE.  op: add or sub, sign: s or u, w: 16 or 8
.macro PAR_GE name, sign, op, w
LP\name:
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RN]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_RM]
    ldr w14, [x19, x14, lsl #2]
    fmov s0, w13
    fmov s1, w14
.if \w == 16
    \sign\op\()l v2.4s, v0.4h, v1.4h
    xtn v4.4h, v2.4s
.ifc \sign, s
    cmge v3.4s, v2.4s, #0
    xtn v3.4h, v3.4s
.else
.ifc \op, add
    movi v6.4s, #0xFF, msl #8
    cmhi v3.4s, v2.4s, v6.4s
    xtn v3.4h, v3.4s
.else
    cmhs v3.4h, v0.4h, v1.4h
.endif
.endif
    mov w9, #3
    movk w9, #0xC, lsl #16
    fmov s5, w9
    and v3.8b, v3.8b, v5.8b
    addv h3, v3.4h
    umov w9, v3.h[0]
.else
    \sign\op\()l v2.8h, v0.8b, v1.8b
    xtn v4.8b, v2.8h
.ifc \sign, s
    cmge v3.8h, v2.8h, #0
    xtn v3.8b, v3.8h
.else
.ifc \op, add
    movi v6.8h, #0xFF
    cmhi v3.8h, v2.8h, v6.8h
    xtn v3.8b, v3.8h
.else
    cmhs v3.8b, v0.8b, v1.8b
.endif
.endif
    mov w9, #0x0201
    movk w9, #0x0804, lsl #16
    fmov s5, w9
    and v3.8b, v3.8b, v5.8b
    addv b3, v3.8b
    umov w9, v3.b[0]
.endif
    fmov w12, s4
    ldr w10, [x19, #FI_ST_CPSR_OTHER]
    bfi w10, w9, #16, #4
    str w10, [x19, #FI_ST_CPSR_OTHER]
    TH_STORE_RD w12
    ADVANCE
.endm

// Parallel add / subtract with one NEON instruction: saturating or halving.  arr: 4h or 8b
.macro PAR_SIMPLE name, insn, arr
LP\name:
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RN]
    ldr w13, [x19, x13, lsl #2]
    ldrb w14, [x20, #FI_DP_RM]
    ldr w14, [x19, x14, lsl #2]
    fmov s0, w13
    fmov s1, w14
    \insn v2.\arr, v0.\arr, v1.\arr
    fmov w12, s2
    TH_STORE_RD w12
    ADVANCE
.endm

    QARITH h_Qadd, 0
    QARITH h_Qsub, 1
    QARITH h_Qdadd, 2
    QARITH h_Qdsub, 3
    USAD h_Usad8, 0
    USAD h_Usada8, 1
    EXT16 h_Sxtab16, sxtb
    EXT16 h_Uxtab16, uxtb

    PAR_GE h_Sadd16, s, add, 16
    PAR_GE h_Ssub16, s, sub, 16
    PAR_GE h_Uadd16, u, add, 16
    PAR_GE h_Usub16, u, sub, 16
    PAR_GE h_Sadd8, s, add, 8
    PAR_GE h_Ssub8, s, sub, 8
    PAR_GE h_Uadd8, u, add, 8
    PAR_GE h_Usub8, u, sub, 8

    PAR_SIMPLE h_Uqadd16, uqadd, 4h
    PAR_SIMPLE h_Uqsub16, uqsub, 4h
    PAR_SIMPLE h_Uqadd8, uqadd, 8b
    PAR_SIMPLE h_Uqsub8, uqsub, 8b
    PAR_SIMPLE h_Qadd16, sqadd, 4h
    PAR_SIMPLE h_Qsub16, sqsub, 4h
    PAR_SIMPLE h_Qadd8, sqadd, 8b
    PAR_SIMPLE h_Qsub8, sqsub, 8b
    PAR_SIMPLE h_Shadd16, shadd, 4h
    PAR_SIMPLE h_Shsub16, shsub, 4h
    PAR_SIMPLE h_Shadd8, shadd, 8b
    PAR_SIMPLE h_Shsub8, shsub, 8b
    PAR_SIMPLE h_Uhadd16, uhadd, 4h
    PAR_SIMPLE h_Uhsub16, uhsub, 4h
    PAR_SIMPLE h_Uhadd8, uhadd, 8b
    PAR_SIMPLE h_Uhsub8, uhsub, 8b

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
// Status registers, coprocessor, exclusives, SVC, Invalid
// ---------------------------------------------------------------------------------------------

// w12 = the CPSR (GetCPSR: flags, the other bits, the T bit from the mode). Needs LOAD_FLAGS.
.macro GET_CPSR
    ldr w12, [x19, #FI_ST_CPSR_OTHER]
    and w12, w12, #0x0FFFFFFF
    and w16, w17, #0xF0000000
    orr w12, w12, w16
    ldrb w16, [x19, #FI_ST_THUMB]
    bfi w12, w16, #5, #1
.endm

L(h_Mrs):
    ldrb w14, [x20, #FI_DI_RD]
    cmp w14, #15
    b.eq L(bail)
    COND_CHECK L(cond_fail)
    LOAD_FLAGS
    GET_CPSR
    str w12, [x19, x14, lsl #2]
    ADVANCE

L(h_Msr):
    COND_CHECK L(cond_fail)
    LOAD_FLAGS
    ldrb w13, [x20, #FI_DP_RM]
    cmp w13, #0xFF
    b.eq 1f
    ldr w13, [x19, x13, lsl #2]
    b 2f
1:
    ldr w13, [x20, #FI_DP_IMM]
2:
    ldrb w15, [x20, #FI_DP_FLAGS]
    mov w14, #0
    tbz w15, #0, 3f
    orr w14, w14, #0x000000FF
3:
    tbz w15, #1, 4f
    orr w14, w14, #0x0000FF00
4:
    tbz w15, #2, 5f
    orr w14, w14, #0x00FF0000
5:
    tbz w15, #3, 6f
    orr w14, w14, #0xFF000000
6:
    GET_CPSR
    bic w12, w12, w14
    and w13, w13, w14
    orr w12, w12, w13
    and w13, w12, #0xF0000000
    str w13, [x19, #FI_ST_NZCV]
    strb wzr, [x19, #FI_ST_LAZY_OP]
    and w12, w12, #0x0FFFFFFF
    str w12, [x19, #FI_ST_CPSR_OTHER]
    ADVANCE

// MRC p15: only the thread registers (c13, c0, opc1 0, opc2 2 and 3) read as anything but 0. A
// destination of r15 sets the flags from the top four bits (SetCPSR, as the C++ handler).
L(h_Mrc):
    COND_CHECK L(cond_fail)
    mov w12, #0
    ldrb w13, [x20, #FI_DP_RN]
    ldrb w14, [x20, #FI_DP_RM]
    ldrb w15, [x20, #FI_DP_SHIFT_IMM]
    orr w14, w14, w15
    cmp w13, #13
    ccmp w14, #0, #0, eq
    b.ne 2f
    ldr w15, [x20, #FI_DP_IMM]
    cmp w15, #2
    b.ne 1f
    ldr w12, [x19, #FI_ST_UPRW]
    b 2f
1:
    cmp w15, #3
    b.ne 2f
    ldr w12, [x19, #FI_ST_URO]
2:
    ldrb w14, [x20, #FI_DI_RD]
    cmp w14, #15
    b.eq 3f
    str w12, [x19, x14, lsl #2]
    ADVANCE
3:
    and w13, w12, #0xF0000000
    str w13, [x19, #FI_ST_NZCV]
    strb wzr, [x19, #FI_ST_LAZY_OP]
    ldr w13, [x19, #FI_ST_CPSR_OTHER]
    and w13, w13, #0x0FFFFFFF
    ldrb w16, [x19, #FI_ST_THUMB]
    bfi w13, w16, #5, #1
    str w13, [x19, #FI_ST_CPSR_OTHER]
    ADVANCE

L(h_Mcr):
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RN]
    ldrb w14, [x20, #FI_DP_RM]
    ldrb w15, [x20, #FI_DP_SHIFT_IMM]
    orr w14, w14, w15
    cmp w13, #13
    ccmp w14, #0, #0, eq
    b.ne 2f
    ldr w15, [x20, #FI_DP_IMM]
    ldrb w14, [x20, #FI_DI_RD]
    ldr w12, [x19, x14, lsl #2]
    cmp w15, #2
    b.ne 1f
    str w12, [x19, #FI_ST_UPRW]
    b 2f
1:
    cmp w15, #3
    b.ne 2f
    str w12, [x19, #FI_ST_URO]
2:
    ADVANCE

L(h_Clrex):
    ldr x9, [x25, #FI_CTX_EXCL]
    strb wzr, [x9, #FI_EX_VALID]
    ADVANCE

// LDREX{,B,H,D}: the load and the reservation (address, value, size). An unaligned address, an
// unmapped page or a destination of r15 are left to the C++ handler.
.macro LDREX name, ldinsn, size, wide
L(h_\name):
    ldrb w14, [x20, #FI_DI_RD]
.if \wide
    cmp w14, #14
    b.hs L(bail)
.else
    cmp w14, #15
    b.eq L(bail)
.endif
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RN]
    ldr w13, [x19, x13, lsl #2]
.if \size > 1
    tst w13, #(\size - 1)
    b.ne L(bail)
.endif
    lsr w15, w13, #12
    ldr x15, [x23, x15, lsl #3]
    cbz x15, L(bail)
    and w16, w13, #0xFFF
.if \wide
    ldr x12, [x15, x16]
.else
    \ldinsn w12, [x15, x16]
.endif
    ldr x9, [x25, #FI_CTX_EXCL]
    str w13, [x9, #FI_EX_ADDR]
    str x12, [x9, #FI_EX_VALUE]
    mov w10, #\size
    strb w10, [x9, #FI_EX_SIZE]
    mov w10, #1
    strb w10, [x9, #FI_EX_VALID]
    str w12, [x19, x14, lsl #2]
.if \wide
    lsr x12, x12, #32
    add w14, w14, #1
    str w12, [x19, x14, lsl #2]
.endif
    ADVANCE
.endm

LDREX Ldrex, ldr, 4, 0
LDREX Ldrexb, ldrb, 1, 0
LDREX Ldrexh, ldrh, 2, 0
LDREX Ldrexd, ldr, 8, 1

// STREX{,B,H,D}: succeeds when the reservation is valid, of this address and size, and the
// word in memory still holds the value that was loaded (a compare and swap, as the C++ handler's
// AtomicCompareAndSwap); either way the reservation ends. Rd = 0 on success, 1 on failure.
.macro STREX name, ldx, stx, ext, size, wide
L(h_\name):
    COND_CHECK L(cond_fail)
    ldrb w13, [x20, #FI_DP_RN]
    ldr w13, [x19, x13, lsl #2]
    ldr x9, [x25, #FI_CTX_EXCL]
    mov w16, #1
    ldrb w10, [x9, #FI_EX_VALID]
    cbz w10, 3f
    ldr w10, [x9, #FI_EX_ADDR]
    cmp w10, w13
    b.ne 3f
    ldrb w10, [x9, #FI_EX_SIZE]
    cmp w10, #\size
    b.ne 3f
.if \size > 1
    tst w13, #(\size - 1)
    b.ne L(bail)
.endif
    lsr w15, w13, #12
    ldr x15, [x23, x15, lsl #3]
    cbz x15, L(bail)
    and w14, w13, #0xFFF
    add x15, x15, x14
    ldrb w14, [x20, #FI_DP_RM]
    ldr w12, [x19, x14, lsl #2]
.if \wide
    add w14, w14, #1
    ldr w11, [x19, x14, lsl #2]
    orr x12, x12, x11, lsl #32
    ldr x10, [x9, #FI_EX_VALUE]
1:
    ldaxr x16, [x15]
    cmp x16, x10
    b.ne 2f
    stlxr w11, x12, [x15]
.else
    ldr x10, [x9, #FI_EX_VALUE]
    \ext w10, w10
1:
    \ldx w16, [x15]
    cmp w16, w10
    b.ne 2f
    \stx w11, w12, [x15]
.endif
    cbnz w11, 1b
    dmb ish
    mov w16, #0
    b 3f
2:
    clrex
    mov w16, #1
3:
    strb wzr, [x9, #FI_EX_VALID]
    ldrb w14, [x20, #FI_DI_RD]
    str w16, [x19, x14, lsl #2]
    ADVANCE
.endm

STREX Strex, ldaxr, stlxr, mov, 4, 0
STREX Strexb, ldaxrb, stlxrb, uxtb, 1, 0
STREX Strexh, ldaxrh, stlxrh, uxth, 2, 0
STREX Strexd, ldaxr, stlxr, mov, 8, 1

// SVC: the PC and the ticks go to the state and the timer, the kernel call is C++ (the trampoline
// of ExecuteBlock), and the block ends: the kernel may have switched the thread.
.macro SWI name
L(h_\name):
    COND_CHECK L(cond_fail)
    ldrb w9, [x20, #FI_DI_INST_SIZE]
    add w21, w21, w9
    str w21, [x19, #60]
    ldrb w9, [x20, #FI_DI_TICKS]
    add w22, w22, w9
    mov x0, x25
    ldr w1, [x20, #FI_DI_IMM32]
    and w1, w1, #0xFF
    mov w2, w22
    ldr x9, [x25, #FI_CTX_SWI]
    blr x9
    ldr w21, [x19, #60]
    mov w22, #0
    mov w9, #1
    str w9, [x25, #FI_CTX_EXIT]
    mov x0, #0
    b L(exit)
.endm

SWI Swi
SWI ThumbSwi

L(h_Invalid):
    mov w9, #1
    str w9, [x25, #FI_CTX_EXIT]
    mov x0, #0
    b L(exit)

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
