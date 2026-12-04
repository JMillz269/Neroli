// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// ARM ALU S-variant handlers: AndS, EorS, SubS, RsbS, AddS, AdcS, SbcS,
//                             RscS, OrrS, MovS, BicS, MvnS

// Note: ALU_DISPATCH() macro defined in arm_alu.inc handles Rd=15 branch

handle_AndS: {
    CHECK_COND();
    const u32 old_nzcv = state_.lazy_flags.GetPacked();
    bool carry = (old_nzcv >> 29) & 1;
    u32 op2 = GetOp2(carry);
    u32 op1 = state_.regs[inst->dp.rn];
    u32 result, nzcv;
    ARM64_ANDS(result, op1, op2, nzcv, ARM64_CV_SHIFTER(carry, old_nzcv));
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_EorS: {
    CHECK_COND();
    const u32 old_nzcv = state_.lazy_flags.GetPacked();
    bool carry = (old_nzcv >> 29) & 1;
    u32 op2 = GetOp2(carry);
    u32 op1 = state_.regs[inst->dp.rn];
    u32 result, nzcv;
    ARM64_EORS(result, op1, op2, nzcv, ARM64_CV_SHIFTER(carry, old_nzcv));
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_SubS: {
    CHECK_COND();
    u32 op1 = state_.regs[inst->dp.rn];
    u32 op2 = GetOp2Fast();
    u32 result, nzcv;
    ARM64_SUBS(result, op1, op2, nzcv);
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_RsbS: {
    CHECK_COND();
    u32 op1 = state_.regs[inst->dp.rn];
    u32 op2 = GetOp2Fast();
    u32 result, nzcv;
    ARM64_SUBS(result, op2, op1, nzcv);
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_AddS: {
    CHECK_COND();
    u32 op1 = state_.regs[inst->dp.rn];
    u32 op2 = GetOp2Fast();
    u32 result, nzcv;
    ARM64_ADDS(result, op1, op2, nzcv);
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_AdcS: {
    CHECK_COND();
    u32 op1 = state_.regs[inst->dp.rn];
    u32 op2 = GetOp2Fast();
    u32 c = state_.lazy_flags.GetC() ? 1 : 0;
    u32 result, nzcv;
    ARM64_ADCS(result, op1, op2, c, nzcv);
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_SbcS: {
    CHECK_COND();
    u32 op1 = state_.regs[inst->dp.rn];
    u32 op2 = GetOp2Fast();
    u32 c = state_.lazy_flags.GetC() ? 1 : 0;
    u32 result, nzcv;
    ARM64_SBCS(result, op1, op2, c, nzcv);
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_RscS: {
    CHECK_COND();
    u32 op1 = state_.regs[inst->dp.rn];
    u32 op2 = GetOp2Fast();
    u32 c = state_.lazy_flags.GetC() ? 1 : 0;
    u32 result, nzcv;
    ARM64_RSCS(result, op1, op2, c, nzcv);
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_OrrS: {
    CHECK_COND();
    const u32 old_nzcv = state_.lazy_flags.GetPacked();
    bool carry = (old_nzcv >> 29) & 1;
    u32 op2 = GetOp2(carry);
    u32 op1 = state_.regs[inst->dp.rn];
    u32 result, nzcv;
    ARM64_ORRS(result, op1, op2, nzcv, ARM64_CV_SHIFTER(carry, old_nzcv));
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_MovS: {
    CHECK_COND();
    const u32 old_nzcv = state_.lazy_flags.GetPacked();
    bool carry = (old_nzcv >> 29) & 1;
    u32 op2 = GetOp2(carry);
    u32 result, nzcv;
    ARM64_MOVS(result, op2, nzcv, ARM64_CV_SHIFTER(carry, old_nzcv));
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_BicS: {
    CHECK_COND();
    const u32 old_nzcv = state_.lazy_flags.GetPacked();
    bool carry = (old_nzcv >> 29) & 1;
    u32 op2 = GetOp2(carry);
    u32 op1 = state_.regs[inst->dp.rn];
    u32 result, nzcv;
    ARM64_BICS(result, op1, op2, nzcv, ARM64_CV_SHIFTER(carry, old_nzcv));
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}

handle_MvnS: {
    CHECK_COND();
    const u32 old_nzcv = state_.lazy_flags.GetPacked();
    bool carry = (old_nzcv >> 29) & 1;
    u32 op2 = GetOp2(carry);
    u32 result, nzcv;
    ARM64_MVNS(result, op2, nzcv, ARM64_CV_SHIFTER(carry, old_nzcv));
    state_.regs[inst->rd] = result;
    state_.lazy_flags.SetPacked(nzcv);
    ALU_DISPATCH();
}
