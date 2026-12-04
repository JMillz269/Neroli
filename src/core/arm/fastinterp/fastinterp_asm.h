// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include "common/common_types.h"
#include "core/arm/fastinterp/fastinterp_types.h"

// The arm64 assembly core of the interpreter (fastinterp_arm64.S).
//
// It runs the instructions it implements back to back with the interpreter's state held in host
// registers, and hands back at the first one it does not implement (a branch, the end of the
// block, an instruction of a kind not written in assembly yet) or that needs the slow path (a
// page without a direct pointer, a condition whose flags are still lazy). That instruction has
// had no effect yet: the C++ handler runs it as before. The C++ interpreter is the reference
// and the fallback for everything.

// On when the build has the assembly (CMake: FASTINTERP_USE_ASM on arm64) or a test builds it.
#if defined(__aarch64__) && defined(FASTINTERP_USE_ASM)
#define FASTINTERP_ASM 1
#endif

namespace Core::FastInterp {

// The offsets the assembly uses (fastinterp_asm_defs.h) are those of the structures
#include <cstddef>
#include "core/arm/fastinterp/fastinterp_asm_defs.h"
static_assert(offsetof(DecodedInst, vfp.sd) == FI_VFP_SD && offsetof(DecodedInst, vfp.sn) == FI_VFP_SN &&
              offsetof(DecodedInst, vfp.sm) == FI_VFP_SM && offsetof(DecodedInst, vfp.rt) == FI_VFP_RT &&
              offsetof(DecodedInst, vfp.rt2) == FI_VFP_RT2 && offsetof(DecodedInst, vfp.rn) == FI_VFP_RN &&
              offsetof(DecodedInst, vfp.offset) == FI_VFP_OFFSET &&
              offsetof(DecodedInst, vfp.flags) == FI_VFP_FLAGS);
static_assert(offsetof(DecodedInst, vimm.lo) == FI_VIMM_LO && offsetof(DecodedInst, vimm.hi) == FI_VIMM_HI);
static_assert(offsetof(DecodedInst, fused.rn) == FI_FUSED_RN && offsetof(DecodedInst, fused.rm) == FI_FUSED_RM &&
              offsetof(DecodedInst, fused.branch_cond) == FI_FUSED_COND &&
              offsetof(DecodedInst, fused.combined_size) == FI_FUSED_SIZE &&
              offsetof(DecodedInst, fused.imm) == FI_FUSED_IMM &&
              offsetof(DecodedInst, fused.branch_target) == FI_FUSED_TARGET);
static_assert(offsetof(InterpreterState, vfp_regs) == FI_ST_VFP && offsetof(InterpreterState, fpscr) == FI_ST_FPSCR);

struct AsmResult {
    const DecodedInst* inst; ///< Where the C++ handlers go on: the first one not run; null when
                             ///< the assembly ended on a branch the C++ chain code takes on
    u32 pc;                  ///< The guest PC
    u32 ticks;               ///< The ticks of the ones that ran
};

/// What the assembly needs of ExecuteBlock's locals, and gives back.
struct AsmCtx {
    BasicBlock* block; ///< The block being run (the assembly follows chains from it)
    u32 chain_count;   ///< Blocks chained so far (limited to MAX_CHAINS)
    u32 exit;          ///< Set by the assembly when the block is over (SVC, Invalid)
    u32 executed;      ///< Ticks run before the call (the SVC flushes them to the timer)
    u32 reserved;
    void* excl;        ///< The exclusive monitor (ExclusiveReservation) of the interpreter
    void (*swi)(AsmCtx* ctx, u32 svc_num, u32 ticks); ///< Calls the kernel for an SVC
    void* self;        ///< The interpreter, for the SVC trampoline
    u32* prof;         ///< FASTINTERP_PROFILE: counts of (previous opcode, opcode) pairs
    u32 prev;          ///< FASTINTERP_PROFILE: the previous opcode
};
static_assert(offsetof(AsmCtx, block) == FI_CTX_BLOCK && offsetof(AsmCtx, chain_count) == FI_CTX_CHAIN &&
              offsetof(AsmCtx, exit) == FI_CTX_EXIT && offsetof(AsmCtx, executed) == FI_CTX_EXECUTED &&
              offsetof(AsmCtx, excl) == FI_CTX_EXCL && offsetof(AsmCtx, swi) == FI_CTX_SWI &&
              offsetof(AsmCtx, self) == FI_CTX_SELF && offsetof(AsmCtx, prof) == FI_CTX_PROF &&
              offsetof(AsmCtx, prev) == FI_CTX_PREV);
static_assert(offsetof(InterpreterState, cp15_thread_uprw) == FI_ST_UPRW &&
              offsetof(InterpreterState, cp15_thread_uro) == FI_ST_URO &&
              offsetof(InterpreterState, thumb_mode) == FI_ST_THUMB &&
              offsetof(InterpreterState, cpsr_other) == FI_ST_CPSR_OTHER);

#ifdef FASTINTERP_ASM
extern "C" AsmResult fastinterp_asm_run(InterpreterState* state, AsmCtx* ctx,
                                        const DecodedInst* inst, u32 pc, const u16* cond_lut);
#endif

/// Whether the assembly core implements the opcode (it runs it, or leaves it for the C++ handler
/// for a reason that depends on its operands).
constexpr bool AsmImplements(Opcode op) {
    switch (op) {
#include "core/arm/fastinterp/fastinterp_asm_impl.inc"
        return true;
    default:
        return false;
    }
}

/// AsmImplements for every opcode, for the dispatch in the C++ interpreter.
constexpr auto MakeAsmTable() {
    std::array<bool, static_cast<size_t>(Opcode::OpcodeCount)> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        table[i] = AsmImplements(static_cast<Opcode>(i));
    }
    return table;
}
inline constexpr auto ASM_IMPLEMENTED = MakeAsmTable();

} // namespace Core::FastInterp
