// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Differential test of the arm64 assembly core (fastinterp_arm64.S) against a reference model of
// the same instructions, written from the semantics of the C++ handlers (handlers/*.inc). Random
// blocks of the instructions the core implements run through both from the same random state; the
// registers, the PC and ticks, the memory and where each stopped must be identical.
//
// Build and run on an arm64 host (or under qemu-aarch64), see tests/run_asm_core_test.sh.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "core/arm/fastinterp/fastinterp_asm.h"
#include "core/arm/fastinterp/fastinterp_asm_defs.h"

using namespace Core::FastInterp;

// The layout the assembly relies on.
static_assert(sizeof(DecodedInst) == FI_DI_SIZEOF);
static_assert(offsetof(DecodedInst, opcode) == FI_DI_OPCODE);
static_assert(offsetof(DecodedInst, cond) == FI_DI_COND);
static_assert(offsetof(DecodedInst, rd) == FI_DI_RD);
static_assert(offsetof(DecodedInst, dp.rn) == FI_DP_RN);
static_assert(offsetof(DecodedInst, dp.rm) == FI_DP_RM);
static_assert(offsetof(DecodedInst, dp.rs) == FI_DP_RS);
static_assert(offsetof(DecodedInst, dp.shift_type) == FI_DP_SHIFT_TYPE);
static_assert(offsetof(DecodedInst, dp.shift_imm) == FI_DP_SHIFT_IMM);
static_assert(offsetof(DecodedInst, dp.imm) == FI_DP_IMM);
static_assert(offsetof(DecodedInst, ls.rn) == FI_LS_RN);
static_assert(offsetof(DecodedInst, ls.offset) == FI_LS_OFFSET);
static_assert(offsetof(DecodedInst, inst_size) == FI_DI_INST_SIZE);
static_assert(offsetof(DecodedInst, ticks) == FI_DI_TICKS);
static_assert(offsetof(InterpreterState, regs) == 0);
static_assert(offsetof(InterpreterState, page_pointers) == FI_ST_PAGE_POINTERS);
static_assert(offsetof(InterpreterState, lazy_flags) + offsetof(LazyFlags, op) == FI_ST_LAZY_OP);
static_assert(offsetof(InterpreterState, lazy_flags) + offsetof(LazyFlags, nzcv) == FI_ST_NZCV);
static_assert(static_cast<int>(Opcode::Nop) == FI_OP_NOP);
static_assert(static_cast<int>(Opcode::And) == FI_OP_AND);
static_assert(static_cast<int>(Opcode::Eor) == FI_OP_EOR);
static_assert(static_cast<int>(Opcode::Sub) == FI_OP_SUB);
static_assert(static_cast<int>(Opcode::Rsb) == FI_OP_RSB);
static_assert(static_cast<int>(Opcode::Add) == FI_OP_ADD);
static_assert(static_cast<int>(Opcode::Orr) == FI_OP_ORR);
static_assert(static_cast<int>(Opcode::Mov) == FI_OP_MOV);
static_assert(static_cast<int>(Opcode::Bic) == FI_OP_BIC);
static_assert(static_cast<int>(Opcode::Mvn) == FI_OP_MVN);
static_assert(static_cast<int>(Opcode::LdrImm) == FI_OP_LDR_IMM);
static_assert(static_cast<int>(Opcode::StrImm) == FI_OP_STR_IMM);
static_assert(static_cast<int>(Opcode::LdrBImm) == FI_OP_LDRB_IMM);
static_assert(static_cast<int>(Opcode::StrBImm) == FI_OP_STRB_IMM);

namespace {

constexpr u32 ARENA_PAGES = 16;
constexpr u32 PAGE_BYTES = 4096;
constexpr u32 PAGE_TABLE_ENTRIES = 1u << 20;

// ---- The reference model --------------------------------------------------------------------

u32 ShiftNoCarryRef(u32 value, ShiftType type, u32 amount, bool& needs_slow_path) {
    switch (type) {
    case ShiftType::LSL:
        return amount == 0 ? value : (amount >= 32 ? 0 : value << amount);
    case ShiftType::LSR:
        if (amount == 0) {
            amount = 32;
        }
        return amount >= 32 ? 0 : value >> amount;
    case ShiftType::ASR:
        if (amount == 0) {
            amount = 32;
        }
        return amount >= 32 ? static_cast<u32>(static_cast<s32>(value) >> 31)
                            : static_cast<u32>(static_cast<s32>(value) >> amount);
    case ShiftType::ROR:
        if (amount == 0) {
            needs_slow_path = true; // RRX
            return 0;
        }
        amount &= 31;
        return amount == 0 ? value : (value >> amount) | (value << (32 - amount));
    }
    return value;
}

AsmResult RefRun(InterpreterState& st, const DecodedInst* inst, u32 pc, const u16* lut) {
    u32 ticks = 0;
    const auto out = [&]() { return AsmResult{inst, pc, ticks}; };
    const auto advance = [&]() {
        ticks += inst->ticks;
        pc += inst->inst_size;
        ++inst;
    };
    for (;;) {
        const Opcode op = inst->opcode;
        if (!AsmImplements(op)) {
            return out();
        }
        if (op == Opcode::Nop) {
            advance();
            continue;
        }
        const bool is_alu = op == Opcode::And || op == Opcode::Eor || op == Opcode::Sub ||
                            op == Opcode::Rsb || op == Opcode::Add || op == Opcode::Orr ||
                            op == Opcode::Mov || op == Opcode::Bic || op == Opcode::Mvn;
        if (is_alu && inst->rd == 15) {
            return out();
        }
        if (inst->cond != 0xE) {
            if (st.lazy_flags.op != FlagOp::None) {
                return out();
            }
            if (!((lut[inst->cond] >> (st.lazy_flags.nzcv >> 28)) & 1)) {
                advance();
                continue;
            }
        }
        if (is_alu) {
            u32 op2;
            if (inst->dp.rm == 0xFF) {
                op2 = inst->dp.imm;
            } else {
                if (inst->dp.rs != 0xFF) {
                    return out();
                }
                bool slow = false;
                op2 = ShiftNoCarryRef(st.regs[inst->dp.rm], inst->dp.shift_type,
                                      inst->dp.shift_imm, slow);
                if (slow) {
                    return out();
                }
            }
            const u32 rn = st.regs[inst->dp.rn];
            u32 result = 0;
            switch (op) {
            case Opcode::And:
                result = rn & op2;
                break;
            case Opcode::Eor:
                result = rn ^ op2;
                break;
            case Opcode::Sub:
                result = rn - op2;
                break;
            case Opcode::Rsb:
                result = op2 - rn;
                break;
            case Opcode::Add:
                result = rn + op2;
                break;
            case Opcode::Orr:
                result = rn | op2;
                break;
            case Opcode::Mov:
                result = op2;
                break;
            case Opcode::Bic:
                result = rn & ~op2;
                break;
            default: // Mvn
                result = ~op2;
                break;
            }
            st.regs[inst->rd] = result;
            advance();
            continue;
        }
        // Load/store with an immediate offset
        const u32 addr = st.regs[inst->ls.rn] + static_cast<u32>(inst->ls.offset);
        u8* page = st.page_pointers[addr >> 12];
        if (page == nullptr) {
            return out();
        }
        u8* p = page + (addr & 0xFFF);
        switch (op) {
        case Opcode::LdrImm: {
            u32 v;
            std::memcpy(&v, p, 4);
            st.regs[inst->rd] = v;
            break;
        }
        case Opcode::StrImm:
            std::memcpy(p, &st.regs[inst->rd], 4);
            break;
        case Opcode::LdrBImm:
            st.regs[inst->rd] = *p;
            break;
        default: // StrBImm
            *p = static_cast<u8>(st.regs[inst->rd]);
            break;
        }
        advance();
    }
}

// ---- Random cases ---------------------------------------------------------------------------

constexpr Opcode IMPLEMENTED[] = {
    Opcode::Nop,   Opcode::And,    Opcode::Eor,    Opcode::Sub,    Opcode::Rsb,
    Opcode::Add,   Opcode::Orr,    Opcode::Mov,    Opcode::Bic,    Opcode::Mvn,
    Opcode::LdrImm, Opcode::StrImm, Opcode::LdrBImm, Opcode::StrBImm,
};

struct Case {
    std::vector<DecodedInst> block;
    InterpreterState state{};
    std::vector<u8> arena;
    u32 pc = 0;
};

u32 Rand32(std::mt19937& rng) {
    return static_cast<u32>(rng());
}

u32 InterestingValue(std::mt19937& rng) {
    static constexpr u32 values[] = {0, 1, 2, 31, 32, 33, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF,
                                     0xFFFFFFFE, 0x0000FFFF, 0xFFFF0000, 0x12345678};
    return rng() % 3 == 0 ? values[rng() % std::size(values)] : Rand32(rng);
}

Case MakeCase(std::mt19937& rng, bool pages_mapped_mostly) {
    Case c;
    c.arena.resize(ARENA_PAGES * PAGE_BYTES + PAGE_BYTES);
    for (auto& b : c.arena) {
        b = static_cast<u8>(rng());
    }
    for (u32 i = 0; i < 16; ++i) {
        c.state.regs[i] = InterestingValue(rng);
        // Often an address inside the arena, so memory instructions reach it
        if (rng() % 5 != 0) {
            c.state.regs[i] = (rng() % ARENA_PAGES) * PAGE_BYTES + rng() % PAGE_BYTES;
        }
    }
    const u32 flag_state = rng() % 4;
    c.state.lazy_flags.op = flag_state == 0 && rng() % 4 == 0 ? FlagOp::Add : FlagOp::None;
    c.state.lazy_flags.nzcv = (Rand32(rng) & 0xF0000000u);
    c.pc = Rand32(rng) & ~1u;

    const u32 count = 1 + rng() % 31;
    for (u32 i = 0; i < count; ++i) {
        DecodedInst d{};
        std::memset(&d, 0, sizeof(d));
        d.opcode = IMPLEMENTED[rng() % std::size(IMPLEMENTED)];
        // Mostly always-execute, so more of a block runs
        d.cond = rng() % 3 == 0 ? static_cast<u8>(rng() % 16) : 0xE;
        d.rd = static_cast<u8>(rng() % 16);
        if (rng() % 8 != 0 && d.rd == 15) {
            d.rd = static_cast<u8>(rng() % 15);
        }
        d.dp.rn = static_cast<u8>(rng() % 16);
        d.dp.rm = rng() % 3 == 0 ? 0xFF : static_cast<u8>(rng() % 16);
        if (d.dp.rm != 0xFF && rng() % 30 == 0) {
            d.dp.shift_imm = 0; // RRX when ROR
        }
        d.dp.rs = rng() % 40 == 0 ? static_cast<u8>(rng() % 16) : 0xFF;
        d.dp.shift_type = static_cast<ShiftType>(rng() % 4);
        d.dp.shift_imm = static_cast<u8>(rng() % 32);
        if (d.dp.shift_type == ShiftType::ROR && d.dp.shift_imm == 0 && rng() % 4 != 0) {
            d.dp.shift_imm = static_cast<u8>(1 + rng() % 31); // RRX stops a block: not often
        }
        d.dp.imm = InterestingValue(rng);
        d.inst_size = rng() % 2 ? 4 : 2;
        d.ticks = static_cast<u8>(rng() % 6);
        if (d.opcode == Opcode::LdrImm || d.opcode == Opcode::StrImm ||
            d.opcode == Opcode::LdrBImm || d.opcode == Opcode::StrBImm) {
            d.ls.rn = d.dp.rn;
            d.ls.offset = static_cast<s32>(rng() % 12 == 0 ? InterestingValue(rng)
                                                           : rng() % 2048 - 1024);
        }
        c.block.push_back(d);
    }
    DecodedInst end{};
    end.opcode = Opcode::EndBlock;
    c.block.push_back(end);
    (void)pages_mapped_mostly;
    return c;
}

} // namespace

int main(int argc, char** argv) {
    const u32 iterations = argc > 1 ? static_cast<u32>(std::atoi(argv[1])) : 20000;
    std::mt19937 rng(argc > 2 ? static_cast<u32>(std::atoi(argv[2])) : 12345);
    const u16* lut = COND_LUT.data();

    // The page table: arena pages 0..15, with a few of them left unmapped each case
    std::vector<u8*> table_ref(PAGE_TABLE_ENTRIES), table_asm(PAGE_TABLE_ENTRIES);

    u64 compared = 0;
    u64 instructions = 0;
    for (u32 it = 0; it < iterations; ++it) {
        Case c = MakeCase(rng, true);
        Case copy = c;
        const u32 unmapped_mask = rng() % 4 == 0 ? Rand32(rng) : 0;
        for (u32 p = 0; p < ARENA_PAGES; ++p) {
            const bool mapped = ((unmapped_mask >> p) & 1) == 0;
            table_ref[p] = mapped ? c.arena.data() + p * PAGE_BYTES : nullptr;
            table_asm[p] = mapped ? copy.arena.data() + p * PAGE_BYTES : nullptr;
        }
        c.state.page_pointers = table_ref.data();
        copy.state.page_pointers = table_asm.data();

        const AsmResult expected = RefRun(c.state, c.block.data(), c.pc, lut);
        const AsmResult got = fastinterp_asm_run(&copy.state, copy.block.data(), copy.pc, lut);

        const u32 expected_index = static_cast<u32>(expected.inst - c.block.data());
        const u32 got_index = static_cast<u32>(got.inst - copy.block.data());
        bool ok = expected_index == got_index && expected.pc == got.pc &&
                  expected.ticks == got.ticks &&
                  std::memcmp(c.state.regs.data(), copy.state.regs.data(), 64) == 0 &&
                  std::memcmp(c.arena.data(), copy.arena.data(), c.arena.size()) == 0 &&
                  c.state.lazy_flags.nzcv == copy.state.lazy_flags.nzcv &&
                  c.state.lazy_flags.op == copy.state.lazy_flags.op;
        instructions += expected_index;
        ++compared;
        if (!ok) {
            std::printf("MISMATCH in case %u (seed %s)\n", it, argc > 2 ? argv[2] : "12345");
            std::printf(" stopped at index: expected %u got %u\n", expected_index, got_index);
            std::printf(" pc: expected %08x got %08x   ticks: expected %u got %u\n", expected.pc,
                        got.pc, expected.ticks, got.ticks);
            for (int r = 0; r < 16; ++r) {
                if (c.state.regs[r] != copy.state.regs[r]) {
                    std::printf(" r%d: expected %08x got %08x\n", r, c.state.regs[r],
                                copy.state.regs[r]);
                }
            }
            const u32 stop = std::min(expected_index, got_index);
            for (u32 i = 0; i <= stop && i < c.block.size(); ++i) {
                const DecodedInst& d = c.block[i];
                std::printf(" [%u] op=%d cond=%u rd=%u rn=%u rm=%u rs=%u st=%d si=%u imm=%08x "
                            "off=%d size=%u ticks=%u\n",
                            i, static_cast<int>(d.opcode), d.cond, d.rd, d.dp.rn, d.dp.rm, d.dp.rs,
                            static_cast<int>(d.dp.shift_type), d.dp.shift_imm, d.dp.imm,
                            d.ls.offset, d.inst_size, d.ticks);
            }
            return 1;
        }
    }

    // Opcodes the core does not implement leave at once and change nothing
    for (int op = 0; op <= 320; ++op) {
        const Opcode opcode = static_cast<Opcode>(op);
        if (AsmImplements(opcode)) {
            continue;
        }
        DecodedInst d{};
        d.opcode = opcode;
        d.inst_size = 4;
        d.ticks = 1;
        InterpreterState st{};
        st.page_pointers = table_asm.data();
        const AsmResult r = fastinterp_asm_run(&st, &d, 0x1000, lut);
        if (r.inst != &d || r.pc != 0x1000 || r.ticks != 0) {
            std::printf("opcode %d is not implemented but the core did something with it\n", op);
            return 1;
        }
    }

    std::printf("asm core OK: %llu blocks, %llu instructions compared\n",
                static_cast<unsigned long long>(compared),
                static_cast<unsigned long long>(instructions));
    return 0;
}
