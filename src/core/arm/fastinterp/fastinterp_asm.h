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
    u32 reserved;
};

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
