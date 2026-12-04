// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Layout constants shared by the arm64 assembly core (fastinterp_arm64.S) and its C++ side
// (fastinterp_asm.h). Only #defines, so the assembler can include it; fastinterp_asm.cpp checks
// every one against the real structures at compile time (static_assert).

#pragma once

// DecodedInst (fastinterp_types.h)
#define FI_DI_SIZEOF 20
#define FI_DI_OPCODE 0
#define FI_DI_COND 2
#define FI_DI_RD 3
#define FI_DP_RN 4
#define FI_DP_RM 5
#define FI_DP_RS 6
#define FI_DP_SHIFT_TYPE 7
#define FI_DP_SHIFT_IMM 8
#define FI_DP_IMM 12
#define FI_LS_RN 4
#define FI_LS_OFFSET 12
#define FI_DI_INST_SIZE 16
#define FI_DI_TICKS 17

// InterpreterState (fastinterp_types.h): regs are at offset 0
#define FI_ST_PAGE_POINTERS 64
#define FI_ST_LAZY_OP 72
#define FI_ST_NZCV 92

// Opcode numbers (fastinterp_types.h) of the instructions the assembly core runs
#define FI_OP_NOP 1
#define FI_OP_AND 3
#define FI_OP_EOR 4
#define FI_OP_SUB 5
#define FI_OP_RSB 6
#define FI_OP_ADD 7
#define FI_OP_ORR 15
#define FI_OP_MOV 16
#define FI_OP_BIC 17
#define FI_OP_MVN 18
#define FI_OP_LDR_IMM 270
#define FI_OP_STR_IMM 271
#define FI_OP_LDRB_IMM 272
#define FI_OP_STRB_IMM 273
/// The jump table covers opcodes 0..FI_OP_MAX; anything above leaves the assembly core.
#define FI_OP_MAX 273
