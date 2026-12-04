# FastInterp in arm64 assembly

Goal: the interpreter's hot paths run as hand-written arm64 assembly with the guest state held in
host registers, instead of clang's output for one very large function.

## How it is built: a hybrid, one tranche at a time

`fastinterp_arm64.S` (`fastinterp_asm_run`) runs every instruction it implements, back to back,
and returns at the first one it does not (or that needs a slow path). The C++ handler for that
instruction runs as before and the C++ loop calls back into the assembly for the next one. So every
step is complete and shippable: an opcode is either in assembly or in C++, never half of each, and
the C++ interpreter stays the reference.

Two tests keep it honest (both run on an arm64 host, or on x86_64 under qemu-aarch64):

* `tests/run_asm_core_test.sh`: random blocks through the assembly and through an independent
  reference model of the semantics; registers, PC, ticks, memory and the stopping point must match.
* `tests/run_integration_test.sh`: random blocks through the real `ExecuteBlock` built with and
  without the assembly core; everything they leave behind must be identical (this covers the
  hand-over between the two, lazy flags included).

Every new handler is added to both tests (its opcode in the generators) before it is relied on.

## Stages

1. **Done:** the core, the dispatch, the hand-over, and: Nop, And/Eor/Sub/Rsb/Add/Orr/Mov/Bic/Mvn
   (immediate or immediate-shifted register), LdrImm/StrImm/LdrBImm/StrBImm.
2. Flag-setting ALU (AddS, SubS, AndS, MovS, Cmp, Cmn, Tst, Teq, ...) keeping the flags in the host
   NZCV register and a packed word instead of the lazy form, register-specified shifts, RRX.
3. Branches and block chaining in assembly (B, Bl, Bx, EndBlock, the chain cache lookup, the
   self-loop path), so whole blocks run without returning to C++.
4. Loads and stores: register and scaled offsets, pre/post index, halfword and signed, Ldrd/Strd,
   Ldm/Stm.
5. Multiply, saturating arithmetic, extension, byte reversal, parallel add/subtract.
6. Thumb: the 16-bit forms, then the 32-bit ones.
7. VFP.
8. The fused compare-and-branch opcodes.

Left in C++ on purpose: SVC, MSR/MRS, coprocessor access, exclusive monitors, exceptions: cold, and
complicated enough that assembly would add risk for no speed.

## Not measured yet

This was developed and tested without an arm64 device. Whether (and by how much) the assembly is
faster has to be measured on a phone: compare `emulation thread CPU ... ms per frame` in the log
with the interpreter running (JIT off), assembly core on and off (`-DFASTINTERP_ASM=OFF`).
