// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Runs random blocks through the real FastInterp::ExecuteBlock and prints one line per block with a
// hash of everything it left behind (registers, PC, flags, ticks, memory). Built twice, with and
// without the assembly core (FASTINTERP_USE_ASM), and the two outputs must be identical: that tests
// the assembly core inside the interpreter, including the hand-over to the C++ handlers for the
// instructions it does not run and for lazy flags. See tests/run_integration_test.sh.
//
// The memory system, the timer and SVC calls are stubs over a flat arena.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "core/arm/dynarmic/arm_tick_counts.h"
#include "core/arm/fastinterp/fastinterp.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/svc.h"
#include "core/memory.h"

namespace {
constexpr u32 ARENA_PAGES = 16;
constexpr u32 PAGE_BYTES = 4096;
std::vector<u8> g_arena;
u64 g_log = 14695981039346656037ull; // the timer ticks and SVC numbers, in order
void Log(u64 a, u64 b) {
    u64 v[2] = {a, b};
    const u8* p = reinterpret_cast<const u8*>(v);
    for (size_t i = 0; i < sizeof(v); ++i) {
        g_log = (g_log ^ p[i]) * 1099511628211ull;
    }
}

u8* ArenaAt(u32 addr) {
    return addr < g_arena.size() - 8 ? g_arena.data() + addr : nullptr;
}
u32 Unmapped(u32 addr) {
    return addr * 2654435761u;
}
} // namespace

// ---- Stubs ----------------------------------------------------------------------------------

namespace Core {
u64 TicksForInstruction(bool, u32) {
    return 1;
}
void Timing::Timer::AddTicks(u64 t) {
    Log(1, t);
}
s64 Timing::Timer::GetDowncount() const {
    return 0;
}
} // namespace Core

namespace Kernel {
class SVC {}; // The real one is private to svc.cpp; the stub SVCContext needs a complete type
SVCContext::SVCContext(Core::System&) {}
SVCContext::~SVCContext() = default;
void SVCContext::CallSVC(u32 n) {
    Log(2, n);
}
} // namespace Kernel

namespace Memory {
u8 MemorySystem::Read8(VAddr a) {
    u8* p = ArenaAt(a);
    return p ? *p : static_cast<u8>(Unmapped(a));
}
u16 MemorySystem::Read16(VAddr a) {
    u8* p = ArenaAt(a);
    u16 v = static_cast<u16>(Unmapped(a));
    if (p) {
        std::memcpy(&v, p, 2);
    }
    return v;
}
u32 MemorySystem::Read32(VAddr a) {
    u8* p = ArenaAt(a);
    u32 v = Unmapped(a);
    if (p) {
        std::memcpy(&v, p, 4);
    }
    return v;
}
u64 MemorySystem::Read64(VAddr a) {
    return (static_cast<u64>(Read32(a + 4)) << 32) | Read32(a);
}
void MemorySystem::Write8(VAddr a, u8 v) {
    if (u8* p = ArenaAt(a)) {
        *p = v;
    }
}
void MemorySystem::Write16(VAddr a, u16 v) {
    if (u8* p = ArenaAt(a)) {
        std::memcpy(p, &v, 2);
    }
}
void MemorySystem::Write32(VAddr a, u32 v) {
    if (u8* p = ArenaAt(a)) {
        std::memcpy(p, &v, 4);
    }
}
bool MemorySystem::WriteExclusive8(VAddr a, u8 v, u8) {
    Write8(a, v);
    return true;
}
bool MemorySystem::WriteExclusive16(VAddr a, u16 v, u16) {
    Write16(a, v);
    return true;
}
bool MemorySystem::WriteExclusive32(VAddr a, u32 v, u32) {
    Write32(a, v);
    return true;
}
bool MemorySystem::WriteExclusive64(VAddr a, u64 v, u64) {
    Write32(a, static_cast<u32>(v));
    Write32(a + 4, static_cast<u32>(v >> 32));
    return true;
}
} // namespace Memory

// ---- The test -------------------------------------------------------------------------------

namespace Core::FastInterp {

struct AsmTestAccess {
    static u64 Run(ARM_FastInterp& interp, BasicBlock* block) {
        return interp.ExecuteBlock(block);
    }
    static InterpreterState& State(ARM_FastInterp& interp) {
        return interp.state_;
    }
    static auto& Excl(ARM_FastInterp& interp) {
        return interp.exclusive_;
    }
    static BlockCache& Cache(ARM_FastInterp& interp) {
        return interp.cache_;
    }
};

namespace {

u64 Fnv(u64 h, const void* data, size_t n) {
    const u8* p = static_cast<const u8*>(data);
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}

constexpr Opcode OPS[] = {
    // In the assembly core
    Opcode::Nop, Opcode::And, Opcode::Eor, Opcode::Sub, Opcode::Rsb, Opcode::Add, Opcode::Orr,
    Opcode::Mov, Opcode::Bic, Opcode::Mvn, Opcode::LdrImm, Opcode::StrImm, Opcode::LdrBImm,
    Opcode::StrBImm,
    // Not yet: they run in the C++ handlers between the assembly runs (flags become lazy)
    Opcode::Adc, Opcode::Sbc, Opcode::Rsc, Opcode::AddS, Opcode::SubS, Opcode::AndS, Opcode::MovS,
    Opcode::Cmp, Opcode::Tst, Opcode::OrrS, Opcode::EorS, Opcode::Cmn, Opcode::Teq, Opcode::RsbS,
    Opcode::AdcS, Opcode::SbcS, Opcode::RscS, Opcode::BicS, Opcode::MvnS,
    Opcode::LdrHImm, Opcode::StrHImm,
    // Loads and stores of every form
    Opcode::Ldr, Opcode::LdrB, Opcode::LdrH, Opcode::LdrSB, Opcode::LdrSH, Opcode::Str,
    Opcode::StrB, Opcode::StrH, Opcode::LdrLit, Opcode::Ldrd, Opcode::Strd, Opcode::Ldm,
    Opcode::Stm,
    // Multiply, extension, reversal, bit fields
    Opcode::Mul, Opcode::MulS, Opcode::Mla, Opcode::MlaS, Opcode::Umull, Opcode::UmullS,
    Opcode::Smull, Opcode::SmullS, Opcode::Umlal, Opcode::UmlalS, Opcode::Smlal, Opcode::SmlalS,
    Opcode::Sxtb, Opcode::Sxth, Opcode::Uxtb, Opcode::Uxth, Opcode::Sxtab, Opcode::Sxtah,
    Opcode::Uxtab, Opcode::Uxtah, Opcode::Clz, Opcode::Rev, Opcode::Rev16, Opcode::Revsh,
    Opcode::Rbit, Opcode::Movt, Opcode::Bfc, Opcode::Bfi, Opcode::Ubfx, Opcode::Sbfx,
};

// The 16-bit Thumb instructions
constexpr Opcode THUMB_OPS[] = {
    Opcode::ThumbLslImm,
    Opcode::ThumbLsrImm,
    Opcode::ThumbAsrImm,
    Opcode::ThumbAddReg3,
    Opcode::ThumbSubReg3,
    Opcode::ThumbAddImm3,
    Opcode::ThumbSubImm3,
    Opcode::ThumbMovImm8,
    Opcode::ThumbCmpImm8,
    Opcode::ThumbAddImm8,
    Opcode::ThumbSubImm8,
    Opcode::ThumbAnd,
    Opcode::ThumbEor,
    Opcode::ThumbLslReg,
    Opcode::ThumbLsrReg,
    Opcode::ThumbAsrReg,
    Opcode::ThumbAdc,
    Opcode::ThumbSbc,
    Opcode::ThumbRor,
    Opcode::ThumbTst,
    Opcode::ThumbNeg,
    Opcode::ThumbCmpReg,
    Opcode::ThumbCmn,
    Opcode::ThumbOrr,
    Opcode::ThumbMul,
    Opcode::ThumbBic,
    Opcode::ThumbMvn,
    Opcode::ThumbAddHi,
    Opcode::ThumbCmpHi,
    Opcode::ThumbMovHi,
    Opcode::ThumbLdrReg,
    Opcode::ThumbStrReg,
    Opcode::ThumbLdrImm5,
    Opcode::ThumbStrImm5,
    Opcode::ThumbLdrbReg,
    Opcode::ThumbStrbReg,
    Opcode::ThumbLdrbImm5,
    Opcode::ThumbStrbImm5,
    Opcode::ThumbLdrhReg,
    Opcode::ThumbStrhReg,
    Opcode::ThumbLdrhImm5,
    Opcode::ThumbStrhImm5,
    Opcode::ThumbLdrsb,
    Opcode::ThumbLdrsh,
    Opcode::ThumbLdrSp,
    Opcode::ThumbStrSp,
    Opcode::ThumbLdrPc,
    Opcode::ThumbAddPcImm,
    Opcode::ThumbAddSpImm,
    Opcode::ThumbAddSpImm7,
    Opcode::ThumbSubSpImm7,
    Opcode::ThumbPush,
    Opcode::ThumbPop,
    Opcode::ThumbLdmia,
    Opcode::ThumbStmia,
    Opcode::ThumbBCond,
    Opcode::ThumbSxth,
    Opcode::ThumbSxtb,
    Opcode::ThumbUxth,
    Opcode::ThumbUxtb,
    Opcode::ThumbRev,
    Opcode::ThumbRev16,
    Opcode::ThumbRevsh,
};

constexpr Opcode VFP_OPS[] = {
    Opcode::VmovArmToS,
    Opcode::VmovSToArm,
    Opcode::VmovArmToD,
    Opcode::VmovDToArm,
    Opcode::Vmrs,
    Opcode::Vmsr,
    Opcode::VaddS,
    Opcode::VsubS,
    Opcode::VmulS,
    Opcode::VdivS,
    Opcode::VmlaS,
    Opcode::VmlsS,
    Opcode::VnmlaS,
    Opcode::VnmlsS,
    Opcode::VnmulS,
    Opcode::VabsS,
    Opcode::VnegS,
    Opcode::VsqrtS,
    Opcode::VmovS,
    Opcode::VmovImmS,
    Opcode::VaddD,
    Opcode::VsubD,
    Opcode::VmulD,
    Opcode::VdivD,
    Opcode::VmlaD,
    Opcode::VmlsD,
    Opcode::VnmlaD,
    Opcode::VnmlsD,
    Opcode::VnmulD,
    Opcode::VabsD,
    Opcode::VnegD,
    Opcode::VsqrtD,
    Opcode::VmovD,
    Opcode::VmovImmD,
    Opcode::VcmpS,
    Opcode::VcmpD,
    Opcode::VcmpzS,
    Opcode::VcmpzD,
    Opcode::VcvtSToInt,
    Opcode::VcvtIntToS,
    Opcode::VcvtDToS,
    Opcode::VcvtSToD,
    Opcode::VcvtDToInt,
    Opcode::VcvtIntToD,
    Opcode::VldrS,
    Opcode::VstrS,
    Opcode::VldrD,
    Opcode::VstrD,
    Opcode::VldmS,
    Opcode::VstmS,
    Opcode::VldmD,
    Opcode::VstmD,
};

constexpr Opcode FUSED_OPS[] = {
    Opcode::FusedSubsBcc,
    Opcode::FusedSubsRegBcc,
    Opcode::FusedCmpBcc,
    Opcode::FusedCmpRegBcc,
    Opcode::ThumbFusedSubsBcc,
    Opcode::ThumbFusedCmpBcc,
    Opcode::ThumbFusedCmpRegBcc,
    Opcode::FusedTstBcc,
    Opcode::FusedTstRegBcc,
    Opcode::FusedTeqBcc,
    Opcode::FusedTeqRegBcc,
    Opcode::ThumbFusedTstBcc,
    Opcode::FusedAddCmpBcc,
    Opcode::ThumbUnrolledSubsLoop,
    Opcode::ArmUnrolledSubsLoop,
    Opcode::ThumbUnrolledCmpLoop,
};

constexpr Opcode MISC_OPS[] = {
    Opcode::PcSetup,
    Opcode::Qadd,
    Opcode::Qsub,
    Opcode::Qdadd,
    Opcode::Qdsub,
    Opcode::Ssat,
    Opcode::Usat,
    Opcode::Sadd16,
    Opcode::Ssub16,
    Opcode::Sadd8,
    Opcode::Ssub8,
    Opcode::Uadd16,
    Opcode::Usub16,
    Opcode::Uadd8,
    Opcode::Usub8,
    Opcode::Uqadd16,
    Opcode::Uqsub16,
    Opcode::Uqadd8,
    Opcode::Uqsub8,
    Opcode::Qadd16,
    Opcode::Qsub16,
    Opcode::Qadd8,
    Opcode::Qsub8,
    Opcode::Shadd16,
    Opcode::Shsub16,
    Opcode::Shadd8,
    Opcode::Shsub8,
    Opcode::Uhadd16,
    Opcode::Uhsub16,
    Opcode::Uhadd8,
    Opcode::Uhsub8,
    Opcode::Sxtab16,
    Opcode::Uxtab16,
    Opcode::Pkhbt,
    Opcode::Pkhtb,
    Opcode::Sel,
    Opcode::Usad8,
    Opcode::Usada8,
    Opcode::Smulxy,
    Opcode::Smlaxy,
    Opcode::Smulwy,
    Opcode::Smlawy,
    Opcode::Smlalxy,
    Opcode::Invalid,
    Opcode::Swi,
    Opcode::ThumbSwi,
    Opcode::Mrs,
    Opcode::Msr,
    Opcode::Mrc,
    Opcode::Mcr,
    Opcode::Ldrex,
    Opcode::Strex,
    Opcode::Ldrexb,
    Opcode::Strexb,
    Opcode::Ldrexh,
    Opcode::Strexh,
    Opcode::Ldrexd,
    Opcode::Strexd,
    Opcode::Clrex,
};

bool IsOneOf(Opcode op, const Opcode* list, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (list[i] == op) {
            return true;
        }
    }
    return false;
}

bool IsThumbOp(Opcode op) {
    for (Opcode t : THUMB_OPS) {
        if (t == op) {
            return true;
        }
    }
    return false;
}

u32 R(std::mt19937& rng) {
    return static_cast<u32>(rng());
}
u32 Interesting(std::mt19937& rng) {
    static constexpr u32 v[] = {0, 1, 2, 31, 32, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x12345678};
    return rng() % 3 == 0 ? v[rng() % std::size(v)] : R(rng);
}

} // namespace
} // namespace Core::FastInterp

int main(int argc, char** argv) {
    using namespace Core::FastInterp;
    const u32 iterations = argc > 1 ? static_cast<u32>(std::atoi(argv[1])) : 5000;
    std::mt19937 rng(argc > 2 ? static_cast<u32>(std::atoi(argv[2])) : 1);

    alignas(16) static char dummy_system[256];
    alignas(16) static char dummy_memory[256];
    // On the heap: the block cache is a member, much larger than a stack
    auto interp_owner = std::make_unique<ARM_FastInterp>(
        reinterpret_cast<Core::System&>(dummy_system),
        reinterpret_cast<Memory::MemorySystem&>(dummy_memory), 0, nullptr);
    ARM_FastInterp& interp = *interp_owner;
    std::vector<u8*> table(1u << 20, nullptr);
    auto block = std::make_unique<BasicBlock>();

    const bool finite = std::getenv("FI_FINITE") != nullptr;
    for (u32 it = 0; it < iterations; ++it) {
        g_arena.assign(ARENA_PAGES * PAGE_BYTES + PAGE_BYTES, 0);
        for (auto& b : g_arena) {
            b = static_cast<u8>(rng());
        }
        const u32 unmapped = rng() % 4 == 0 ? R(rng) : 0;
        std::fill(table.begin(), table.begin() + ARENA_PAGES, nullptr);
        for (u32 p = 0; p < ARENA_PAGES; ++p) {
            table[p] = ((unmapped >> p) & 1) ? nullptr : g_arena.data() + p * PAGE_BYTES;
        }

        InterpreterState& st = AsmTestAccess::State(interp);
        st.regs.fill(0);
        for (u32 i = 0; i < 15; ++i) {
            st.regs[i] = rng() % 5 != 0 ? (rng() % ARENA_PAGES) * PAGE_BYTES + rng() % PAGE_BYTES
                                        : Interesting(rng);
        }
        for (u32 i = 0; i < 15; ++i) {
            if (rng() % 3 == 0) {
                st.regs[i] = rng() % 300; // shift amounts, including 32 and more
            }
        }
        if (rng() % 2) {
            st.regs[1] &= ~7u; // aligned for the exclusives
            st.regs[2] = st.regs[1] ^ (rng() % 4 == 0 ? 8u : 0u);
        }
        st.cp15_thread_uprw = R(rng);
        st.cp15_thread_uro = R(rng);
        st.regs[15] = 0;
        st.lazy_flags = LazyFlags{};
        st.lazy_flags.nzcv = R(rng) & 0xF0000000u;
        if (rng() % 3 == 0) {
            st.lazy_flags.op = FlagOp::Add;
            st.lazy_flags.result = R(rng);
            st.lazy_flags.operand1 = R(rng);
            st.lazy_flags.operand2 = R(rng);
        }
        {
            static constexpr u32 fp[] = {0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x3F800000,
                                         0xBF800000, 0x7FC00000, 0x40490FDB, 0x00000001, 0x4F000000};
            for (auto& v : st.vfp_regs) {
                v = rng() % 3 == 0 ? fp[rng() % std::size(fp)] : R(rng);
                if (finite) {
                    // Numbers only (no infinity or NaN, whose sign the compilers do differently)
                    v = (R(rng) & 0x807FFFFFu) | ((0x7Cu + rng() % 8u) << 23);
                }
            }
            st.fpscr = R(rng);
        }
        st.cpsr_other = 0x10 | (R(rng) & 0x080F0000u); // with Q and GE
        st.thumb_mode = false;
        st.page_pointers = table.data();

        // A few blocks in the cache that branch to each other (and to places with no block): the
        // chaining, the self loops, the limit on chains and the switches of mode all run.
        BlockCache& cache = AsmTestAccess::Cache(interp);
        cache.Clear();
        constexpr u32 NB = 4;
        u32 pcs[NB];
        BasicBlock* blocks[NB];
        for (u32 k = 0; k < NB; ++k) {
            pcs[k] = 0x100000 + 0x40 * k;
            bool hit;
            blocks[k] = cache.LookupOrAllocate(pcs[k], hit);
            blocks[k]->flags = static_cast<u16>(rng() % 4 == 0 ? BLOCK_FLAG_THUMB : 0);
        }
        // Registers a Bx / Blx can branch through
        for (u32 i = 10; i < 13; ++i) {
            st.regs[i] = pcs[rng() % NB] | (rng() % 5 == 0 ? 1u : 0u);
            if (rng() % 6 == 0) {
                st.regs[i] = 0x300000 + 4 * (rng() % 100);
            }
        }
        const auto target = [&]() { return rng() % 6 != 0 ? pcs[rng() % NB] : 0x400000 + 4 * (rng() % 50); };
        for (u32 k = 0; k < NB; ++k) {
            BasicBlock* blk = blocks[k];
            const u32 count = 1 + rng() % 20;
            u32 pc = blk->start_pc;
            for (u32 i = 0; i < count; ++i) {
                DecodedInst d{};
                std::memset(&d, 0, sizeof(d));
                d.opcode = (blk->flags & BLOCK_FLAG_THUMB) || rng() % 8 == 0
                               ? THUMB_OPS[rng() % std::size(THUMB_OPS)]
                               : OPS[rng() % std::size(OPS)];
                if (rng() % 5 == 0) {
                    const u32 pick = rng() % 3;
                    d.opcode = pick == 0   ? VFP_OPS[rng() % std::size(VFP_OPS)]
                               : pick == 1 ? FUSED_OPS[rng() % std::size(FUSED_OPS)]
                                           : MISC_OPS[rng() % std::size(MISC_OPS)];
                }
                if (const char* only = std::getenv("FI_VFP_ONLY")) {
                    d.opcode = VFP_OPS[std::atoi(only) % std::size(VFP_OPS)];
                }
                if (const char* only = std::getenv("FI_FUSED_ONLY")) {
                    d.opcode = FUSED_OPS[std::atoi(only) % std::size(FUSED_OPS)];
                }
                if (const char* only = std::getenv("FI_MISC_ONLY")) {
                    d.opcode = MISC_OPS[std::atoi(only) % std::size(MISC_OPS)];
                }
                if (std::getenv("FI_NEW_ONLY")) { // the last 16 of MISC_OPS
                    d.opcode = MISC_OPS[std::size(MISC_OPS) - 16 + rng() % 16];
                }
                const bool is_misc = IsOneOf(d.opcode, MISC_OPS, std::size(MISC_OPS));
                const bool is_vfp = IsOneOf(d.opcode, VFP_OPS, std::size(VFP_OPS));
                const bool is_fused = IsOneOf(d.opcode, FUSED_OPS, std::size(FUSED_OPS));
                d.cond = rng() % 3 == 0 ? static_cast<u8>(rng() % 15) : 0xE;
                d.rd = static_cast<u8>(rng() % 10); // not the registers the branches use
                d.dp.rn = static_cast<u8>(rng() % 10);
                d.dp.rm = rng() % 3 == 0 ? 0xFF : static_cast<u8>(rng() % 10);
                d.dp.rs = rng() % 4 == 0 ? static_cast<u8>(rng() % 10) : 0xFF;
                d.dp.shift_type = static_cast<ShiftType>(rng() % 4);
                d.dp.shift_imm = static_cast<u8>(rng() % 32);
                d.dp.imm = Interesting(rng);
                d.dp.flags = static_cast<u8>(rng() % 4);
                d.inst_size = 4;
                d.ticks = static_cast<u8>(1 + rng() % 4);
                if (is_misc) {
                    d.inst_size = 4;
                    d.rd = static_cast<u8>(rng() % 10);
                    d.dp.rn = static_cast<u8>(rng() % 10);
                    d.dp.rm = static_cast<u8>(rng() % 10);
                    d.dp.shift_imm = static_cast<u8>(rng() % 32);
                    d.dp.shift_type = rng() % 2 ? ShiftType::ASR : ShiftType::LSL;
                    d.mul.rn = static_cast<u8>(rng() % 10);
                    d.mul.rm = static_cast<u8>(rng() % 10);
                    d.mul.rs = static_cast<u8>(rng() % 10);
                    d.mul.rdhi = static_cast<u8>(rng() % 10);
                    d.mul.flags = static_cast<u8>(rng() % 4);
                    switch (d.opcode) {
                    case Opcode::PcSetup:
                        d.imm32 = R(rng);
                        d.ticks = 0;
                        d.inst_size = 0;
                        break;
                    case Opcode::Ssat:
                        d.dp.imm = 1 + rng() % 32;
                        break;
                    case Opcode::Usat:
                        d.dp.imm = rng() % 32;
                        break;
                    case Opcode::Usada8:
                        d.dp.imm = rng() % 10;
                        break;
                    case Opcode::Invalid:
                    case Opcode::Swi:
                    case Opcode::ThumbSwi:
                        if (rng() % 4 != 0 && !std::getenv("FI_MISC_ONLY")) {
                            d.opcode = Opcode::Mrs; // these end the block: only now and then
                        } else if (d.opcode == Opcode::ThumbSwi) {
                            d.inst_size = 2;
                            d.cond = 0xE;
                        }
                        d.imm32 = R(rng);
                        break;
                    case Opcode::Msr:
                        d.dp.flags = static_cast<u8>(rng() % 16);
                        d.dp.rm = rng() % 3 == 0 ? 0xFF : static_cast<u8>(rng() % 10);
                        d.dp.imm = R(rng);
                        break;
                    case Opcode::Mrc:
                    case Opcode::Mcr:
                        d.dp.rn = rng() % 4 ? 13 : static_cast<u8>(rng() % 16);
                        d.dp.rm = rng() % 4 ? 0 : static_cast<u8>(rng() % 3);
                        d.dp.shift_imm = rng() % 8 ? 0 : 1;
                        d.dp.imm = rng() % 5 == 0 ? rng() % 6 : 2 + rng() % 2;
                        if (d.opcode == Opcode::Mrc && rng() % 6 == 0) {
                            d.rd = 15;
                        }
                        break;
                    case Opcode::Ldrex:
                    case Opcode::Strex:
                    case Opcode::Ldrexb:
                    case Opcode::Strexb:
                    case Opcode::Ldrexh:
                    case Opcode::Strexh:
                    case Opcode::Ldrexd:
                    case Opcode::Strexd:
                        d.dp.rn = static_cast<u8>(1 + rng() % 2);
                        d.rd = static_cast<u8>(rng() % 8); // Rd and Rd + 1 below r15
                        d.dp.rm = static_cast<u8>(rng() % 8);
                        break;
                    case Opcode::Sxtab16:
                    case Opcode::Uxtab16:
                        d.dp.shift_imm = static_cast<u8>(8 * (rng() % 4));
                        if (rng() % 6 == 0) {
                            d.dp.rn = 15; // SXTB16 / UXTB16: no add
                        }
                        break;
                    default:
                        break;
                    }
                    blk->instructions[i] = d;
                    pc += d.inst_size;
                    continue;
                }
                if (is_vfp) {
                    d.inst_size = 4;
                    d.vfp.sd = static_cast<u8>(rng() % 16);
                    d.vfp.sn = static_cast<u8>(rng() % 16);
                    d.vfp.sm = static_cast<u8>(rng() % 16);
                    d.vfp.rt = static_cast<u8>(rng() % 10);
                    d.vfp.rt2 = static_cast<u8>(rng() % 10);
                    d.vfp.rn = static_cast<u8>(rng() % 10);
                    d.vfp.flags = static_cast<u8>(rng() % 2);
                    d.vfp.offset = static_cast<s16>(4 * (static_cast<int>(rng() % 500) - 250));
                    switch (d.opcode) {
                    case Opcode::Vmrs:
                        if (rng() % 3 == 0) {
                            d.vfp.rt = 15;
                        }
                        break;
                    case Opcode::VmovImmS:
                    case Opcode::VmovImmD:
                        d.vimm.sd = static_cast<u8>(rng() % 16);
                        d.vimm.lo = R(rng);
                        d.vimm.hi = R(rng);
                        break;
                    case Opcode::VldmS:
                    case Opcode::VstmS:
                    case Opcode::VldmD:
                    case Opcode::VstmD:
                        d.vfp.sd = static_cast<u8>(rng() % 8);
                        d.vfp.sn = static_cast<u8>(1 + rng() % 8);
                        d.vfp.flags = static_cast<u8>(rng() % 4);
                        break;
                    default:
                        break;
                    }
                    blk->instructions[i] = d;
                    pc += 4;
                    continue;
                }
                if (is_fused) {
                    d.inst_size = 8;
                    d.cond = 0xE;
                    d.rd = static_cast<u8>(rng() % 10);
                    d.fused.rn = static_cast<u8>(rng() % 10);
                    d.fused.rm = static_cast<u8>(rng() % 10);
                    d.fused.branch_cond = static_cast<u8>(rng() % 15);
                    d.fused.combined_size = static_cast<u8>(rng() % 2 ? 8 : 4);
                    d.fused.imm = rng() % 3 == 0 ? Interesting(rng) : rng() % 16;
                    d.fused.branch_target = target();
                    switch (d.opcode) {
                    case Opcode::FusedTstBcc:
                    case Opcode::FusedTeqBcc:
                        d.fused.rm = rng() % 2 ? 0xFE : 0xFF;
                        break;
                    case Opcode::ThumbUnrolledSubsLoop:
                    case Opcode::ArmUnrolledSubsLoop:
                        d.fused.imm = rng() % 2 ? 1 : rng() % 8;
                        if (rng() % 2) {
                            d.fused.rn = d.rd;
                        }
                        break;
                    default:
                        break;
                    }
                    blk->instructions[i] = d;
                    pc += 4;
                    continue;
                }
                if (IsThumbOp(d.opcode)) {
                    d.inst_size = 2;
                    if (d.opcode != Opcode::ThumbBCond) {
                        d.cond = 0xE;
                    } else {
                        d.cond = static_cast<u8>(rng() % 14);
                        d.branch.target = target();
                    }
                    d.dp.rm = static_cast<u8>(rng() % 10);
                    d.dp.rn = static_cast<u8>(rng() % 10);
                    d.dp.shift_imm = rng() % 5 == 0 ? 0 : static_cast<u8>(rng() % 32);
                    d.dp.imm = rng() % 3 == 0 ? Interesting(rng) : rng() % 256;
                    switch (d.opcode) {
                    case Opcode::ThumbLdrImm5:
                    case Opcode::ThumbStrImm5:
                    case Opcode::ThumbLdrbImm5:
                    case Opcode::ThumbStrbImm5:
                    case Opcode::ThumbLdrhImm5:
                    case Opcode::ThumbStrhImm5:
                    case Opcode::ThumbLdrSp:
                    case Opcode::ThumbStrSp:
                        d.dp.imm = rng() % 128;
                        break;
                    case Opcode::ThumbLdrPc:
                        d.dp.imm = rng() % (ARENA_PAGES * PAGE_BYTES);
                        break;
                    case Opcode::ThumbPush:
                    case Opcode::ThumbPop:
                    case Opcode::ThumbLdmia:
                    case Opcode::ThumbStmia: {
                        const bool low = d.opcode == Opcode::ThumbLdmia || d.opcode == Opcode::ThumbStmia;
                        u16 list = static_cast<u16>(rng() % (low ? 0x100 : 0x100));
                        if (d.opcode == Opcode::ThumbPush && rng() % 3 == 0) {
                            list |= 0x4000;
                        }
                        if (d.opcode == Opcode::ThumbPop && rng() % 6 == 0) {
                            list |= 0x8000;
                        }
                        if (list == 0) {
                            list = 1;
                        }
                        d.lsm.rn = low ? static_cast<u8>(rng() % 8) : static_cast<u8>(13);
                        d.lsm.reg_list = list;
                        d.lsm.count = static_cast<u8>(__builtin_popcount(list));
                        d.lsm.flags = 0;
                        d.lsm.base_off = d.opcode == Opcode::ThumbPush ? -4 * d.lsm.count : 0;
                        d.lsm.wb_delta = static_cast<s16>(d.opcode == Opcode::ThumbPush ? -4 * d.lsm.count
                                                                                       : 4 * d.lsm.count);
                        break;
                    }
                    default:
                        break;
                    }
                    blk->instructions[i] = d;
                    pc += 2;
                    continue;
                }
                if (d.opcode == Opcode::LdrImm || d.opcode == Opcode::StrImm ||
                    d.opcode == Opcode::LdrBImm || d.opcode == Opcode::StrBImm ||
                    d.opcode == Opcode::LdrHImm || d.opcode == Opcode::StrHImm) {
                    d.ls.rn = d.dp.rn;
                    d.ls.offset = static_cast<s32>(rng() % 12 == 0 ? Interesting(rng)
                                                                   : rng() % 2048 - 1024);
                }
                switch (d.opcode) {
                case Opcode::Ldr:
                case Opcode::LdrB:
                case Opcode::LdrH:
                case Opcode::LdrSB:
                case Opcode::LdrSH:
                case Opcode::Str:
                case Opcode::StrB:
                case Opcode::StrH:
                case Opcode::Ldrd:
                case Opcode::Strd:
                    d.ls.rn = static_cast<u8>(rng() % 10);
                    d.ls.rm = rng() % 2 ? 0xFF : static_cast<u8>(rng() % 10);
                    d.ls.mode = static_cast<AddrMode>(rng() % 3);
                    d.ls.shift_type = static_cast<ShiftType>(rng() % 4);
                    d.ls.shift_imm = static_cast<u8>(rng() % 32);
                    d.ls.flags = static_cast<u8>(rng() % 2);
                    d.ls.rt2 = static_cast<u8>(rng() % 10);
                    if (d.opcode == Opcode::Ldrd && rng() % 15 == 0) {
                        d.ls.rt2 = 15; // a load of the PC is a branch (a store would read regs[15])
                    }
                    d.ls.offset = static_cast<s32>(rng() % 3 == 0 ? static_cast<s32>(rng() % 4096) - 2048
                                                                  : static_cast<s32>(rng() % 64) - 32);
                    break;
                case Opcode::Mul:
                case Opcode::MulS:
                case Opcode::Mla:
                case Opcode::MlaS:
                case Opcode::Umull:
                case Opcode::UmullS:
                case Opcode::Smull:
                case Opcode::SmullS:
                case Opcode::Umlal:
                case Opcode::UmlalS:
                case Opcode::Smlal:
                case Opcode::SmlalS:
                    d.mul.rn = static_cast<u8>(rng() % 10);
                    d.mul.rm = static_cast<u8>(rng() % 10);
                    d.mul.rs = static_cast<u8>(rng() % 10);
                    d.mul.rdhi = static_cast<u8>(rng() % 10);
                    break;
                case Opcode::Sxtb:
                case Opcode::Sxth:
                case Opcode::Uxtb:
                case Opcode::Uxth:
                case Opcode::Sxtab:
                case Opcode::Sxtah:
                case Opcode::Uxtab:
                case Opcode::Uxtah:
                    d.dp.rm = static_cast<u8>(rng() % 10);
                    d.dp.shift_imm = static_cast<u8>(8 * (rng() % 4));
                    break;
                case Opcode::Clz:
                case Opcode::Rev:
                case Opcode::Rev16:
                case Opcode::Revsh:
                case Opcode::Rbit:
                    d.dp.rm = static_cast<u8>(rng() % 10);
                    break;
                case Opcode::Movt:
                    d.dp.imm = rng() % 0x10000;
                    break;
                case Opcode::Bfc:
                case Opcode::Bfi:
                case Opcode::Ubfx:
                case Opcode::Sbfx: {
                    const u32 lsb = rng() % 32;
                    d.dp.imm = lsb;
                    d.dp.shift_imm = static_cast<u8>(1 + rng() % (32 - lsb));
                    break;
                }
                case Opcode::LdrLit:
                    d.ls.offset = static_cast<s32>(rng() % 12 == 0
                                                       ? R(rng)
                                                       : rng() % (ARENA_PAGES * PAGE_BYTES));
                    break;
                case Opcode::Ldm:
                case Opcode::Stm: {
                    u16 list = static_cast<u16>(rng() % 0x3FF); // r0-r9
                    // A load of the PC is a branch. A store of it reads regs[15], which the decoder
                    // only allows behind a PcSetup (the PC lives in a local inside a block).
                    if (d.opcode == Opcode::Ldm && rng() % 20 == 0) {
                        list |= 0x8000;
                    }
                    d.lsm.rn = static_cast<u8>(rng() % 10);
                    d.lsm.reg_list = list;
                    d.lsm.count = static_cast<u8>(__builtin_popcount(list));
                    d.lsm.flags = static_cast<u8>(rng() % 2);
                    d.lsm.base_off = static_cast<s8>(rng() % 3 == 0 ? -4 * static_cast<int>(d.lsm.count) + 4 * (rng() % 2)
                                                                    : 4 * (rng() % 2));
                    d.lsm.wb_delta = static_cast<s16>(rng() % 2 ? 4 * d.lsm.count : -4 * d.lsm.count);
                    break;
                }
                default:
                    break;
                }
                blk->instructions[i] = d;
                pc += 4;
            }
            u32 real = count;
            const u32 kind = rng() % 8;
            const bool th = (blk->flags & BLOCK_FLAG_THUMB) && rng() % 4 != 0;
            if (kind != 0) {
                DecodedInst t{};
                t.cond = rng() % 3 == 0 ? static_cast<u8>(rng() % 15) : 0xE;
                t.inst_size = 4;
                t.ticks = 3;
                if (th) {
                    t.inst_size = 2;
                    t.cond = 0xE;
                    switch (kind) {
                    case 1:
                    case 2:
                        t.opcode = Opcode::ThumbB;
                        t.branch.target = target();
                        break;
                    case 3:
                        t.opcode = Opcode::ThumbBl;
                        t.branch.target = target();
                        t.branch.lr = (pc + 4) | 1;
                        break;
                    case 4:
                        t.opcode = Opcode::ThumbBx;
                        t.dp.rm = static_cast<u8>(10 + rng() % 3);
                        break;
                    case 5:
                        t.opcode = Opcode::ThumbBlxReg;
                        t.dp.rm = static_cast<u8>(10 + rng() % 3);
                        break;
                    default:
                        t.opcode = Opcode::ThumbBlxImm;
                        t.branch.target = target() & ~3u;
                        t.branch.lr = (pc + 4) | 1;
                        break;
                    }
                } else
                switch (kind) {
                case 1:
                case 2:
                    t.opcode = Opcode::B;
                    t.branch.target = target();
                    break;
                case 3:
                    t.opcode = Opcode::Bl;
                    t.branch.target = target();
                    t.branch.lr = pc + 4;
                    break;
                case 4:
                    t.opcode = Opcode::Bx;
                    t.branch.rm = static_cast<u8>(10 + rng() % 3);
                    break;
                case 5:
                    t.opcode = Opcode::Blx;
                    t.branch.rm = static_cast<u8>(10 + rng() % 3);
                    break;
                default:
                    t.opcode = Opcode::BlxImm;
                    t.branch.target = target();
                    t.branch.lr = pc + 4;
                    t.branch.rm = static_cast<u8>(rng() % 2);
                    break;
                }
                blk->instructions[real++] = t;
                pc += 4;
            }
            DecodedInst end{};
            end.opcode = Opcode::EndBlock;
            blk->instructions[real] = end;
            if (const char* lim = std::getenv("FI_LIMIT")) {
                const u32 l = static_cast<u32>(std::atoi(lim));
                if (k == static_cast<u32>(std::getenv("FI_LIMIT_BLOCK") ? std::atoi(std::getenv("FI_LIMIT_BLOCK")) : 0) && l < real) { // only the first l instructions of block 0 (a debugging aid)
                    real = l;
                    blk->instructions[real] = end;
                }
            }
            blk->inst_count = static_cast<u16>(real);
            blk->end_pc = pc;
        }
        const bool trace = argc > 3 && static_cast<u32>(std::atoi(argv[3])) == it;
        if (trace) {
            for (u32 k = 0; k < NB; ++k) {
                std::printf("block %u pc=%x flags=%u count=%u chain=%p\n", k, blocks[k]->start_pc,
                            blocks[k]->flags, blocks[k]->inst_count, (void*)nullptr);
                for (u32 i = 0; i <= blocks[k]->inst_count; ++i) {
                    const DecodedInst& d = blocks[k]->instructions[i];
                    const unsigned char* b = reinterpret_cast<const unsigned char*>(&d);
                    std::printf("  [%u] op=%d cond=%u rd=%u raw:", i, static_cast<int>(d.opcode),
                                d.cond, d.rd);
                    for (int j = 4; j < 18; ++j) {
                        std::printf(" %02x", b[j]);
                    }
                    std::printf("\n");
                }
            }
            std::printf("regs0:");
            for (int i = 0; i < 16; ++i) {
                std::printf(" %08x", st.regs[i]);
            }
            std::printf("\n");
        }
        st.thumb_mode = (blocks[0]->flags & BLOCK_FLAG_THUMB) != 0;
        BasicBlock* block0 = blocks[0];
        (void)block;

        u64 executed = 0;
        u64 h = 1469598103934665603ull;
        const auto vfp0 = st.vfp_regs;
        for (u32 run = 0; run < 3; ++run) {
            if (finite) {
                st.vfp_regs = vfp0; // the numbers grow with every run: start each from the same ones
            }
            executed = AsmTestAccess::Run(interp, block0);
            if (trace) {
                st.lazy_flags.Materialize();
                std::printf("run %u executed=%llu thumb=%d nzcv=%08x regs:", run,
                            static_cast<unsigned long long>(executed), st.thumb_mode,
                            st.lazy_flags.nzcv);
                for (int i = 0; i < 16; ++i) {
                    std::printf(" %08x", st.regs[i]);
                }
                std::printf("\n");
                std::printf("   arena=%016llx exec:",
                            static_cast<unsigned long long>(Fnv(1469598103934665603ull,
                                                                g_arena.data(), g_arena.size())));
                for (u32 k = 0; k < NB; ++k) {
                    std::printf(" %u", blocks[k]->exec_count);
                }
                std::printf("\n");
                for (size_t off = 0; off < g_arena.size(); off += 8) {
                    // first differing words are easier to see with the raw bytes
                    if (off < 8 * 4096 && it == 0) {
                        break;
                    }
                }
            }
        h = Fnv(h, st.regs.data(), 64);
        // The flags as the guest sees them: the C++ side may keep them lazy, the assembly packs them
        st.lazy_flags.Materialize();
        h = Fnv(h, &st.lazy_flags.nzcv, 4);
        h = Fnv(h, &st.thumb_mode, 1);
        h = Fnv(h, &st.cpsr_other, 4);
        h = Fnv(h, st.vfp_regs.data(), sizeof(st.vfp_regs));
        h = Fnv(h, &st.fpscr, 4);
        h = Fnv(h, &st.cp15_thread_uprw, 8);
        h = Fnv(h, &g_log, 8);
        {
            auto& ex = AsmTestAccess::Excl(interp);
            h = Fnv(h, &ex.addr, 4);
            h = Fnv(h, &ex.value, 8);
            h = Fnv(h, &ex.size, 1);
            h = Fnv(h, &ex.valid, 1);
        }
        if (std::getenv("FI_DUMP") && it == static_cast<u32>(std::atoi(std::getenv("FI_DUMP")))) {
            for (int i = 0; i < 32; ++i) {
                std::printf("%08x ", st.vfp_regs[i]);
            }
            std::printf("\n");
        }
        h = Fnv(h, &executed, 8);
        h = Fnv(h, g_arena.data(), g_arena.size());
        // What the chaining left in the blocks: how often each ran, and where it chains to
        for (u32 k = 0; k < NB; ++k) {
            h = Fnv(h, &blocks[k]->exec_count, 4);
            u32 target_index = 0xFF;
            for (u32 j = 0; j < NB; ++j) {
                if (blocks[k]->chain_target == blocks[j]) {
                    target_index = j;
                }
            }
            h = Fnv(h, &target_index, 4);
        }
        }
        std::printf("%u %016llx\n", it, static_cast<unsigned long long>(h));
    }
    return 0;
}
