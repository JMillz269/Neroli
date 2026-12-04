# FastInterp in arm64 assembly

Goal: the interpreter's hot paths run as hand-written arm64 assembly with the guest state held in
host registers, instead of clang's output for one very large function.

## How it is built: a hybrid

`fastinterp_arm64.S` (`fastinterp_asm_run`) runs every instruction it implements, back to back,
and returns at the first one it does not (or that needs a slow path). The C++ handler for that
instruction runs as before and the C++ loop calls back into the assembly for the next one. So an
opcode is either in assembly or in C++, never half of each, and the C++ interpreter stays the
reference and the fallback.

* `asm_implemented.txt` is the one list of what is in assembly. `python3 gen_asm.py` (run it in
  this directory after editing the list) writes the opcode numbers (`fastinterp_asm_defs.h`), the
  jump table (`fastinterp_asm_jtab.inc`) and the C++ side's table and checks (`*_impl.inc`,
  `*_check.inc`).
* Registers: x19 state, x20 instruction, w21 guest PC, w22 ticks, x23 page pointers, x24 condition
  table, x25 context, x26 current block, w27 chain count; x9-x17 scratch.
* A handler checks everything it cannot do (an unmapped page, a flag operation still pending in
  the lazy form, a write to the PC, a transfer across a page) *before* it changes anything, and
  leaves for the C++ handler when it finds one. The C++ handler then does that instruction and the
  assembly takes over again at the next.
* Branches and block chaining (the self loop, the chain target, `MAX_CHAINS`) are in assembly too.

## What is in assembly

1. The core, dispatch, hand-over; data processing with immediate or register operands, every
   shift (with the carry), RRX, Adc/Sbc/Rsc; the flag-setting forms and compares, with the flags
   kept packed in the host's NZCV layout.
2. Branches (B, Bl, Bx, Blx, BlxImm) and the chain code.
3. Loads and stores of every form (word, byte, halfword, signed, register and scaled offsets, pre
   and post index, Ldrd/Strd, literal), Ldm/Stm within a page.
4. Multiply (all twelve, long ones too), extension, byte and bit reversal, Clz, Movt, bit fields.
5. The 16-bit Thumb instructions (the 32-bit ones decode to the ARM opcodes above).
6. VFP: arithmetic, multiply-accumulate (fused, as one instruction), compares, conversions,
   transfers, VLDR/VSTR, VLDM/VSTM.
7. The fused compare-and-branch opcodes and the unrolled loops.

8. Status registers (MRS, MSR), the CP15 thread registers (MRC, MCR), the exclusive monitor
   (LDREX/STREX in every size, CLREX; a compare and swap with `ldaxr`/`stlxr`), SVC (the PC and
   ticks are put away, the kernel call is made through a small C++ trampoline, the block ends) and
   Invalid.
9. Saturating, packing, parallel add/subtract, SEL, USAD8 and the 16-bit multiplies.

Every opcode has an assembly handler (279 of 279). The C++ handlers stay as the targets of the
slow paths, which the assembly leaves *before* it changes anything: a page without a direct
pointer (MMIO, unmapped), an access that crosses a page, an unaligned exclusive, a write to the PC
other than the branches above, a flag operation still pending in the lazy form, and a destination
of r15 in the cases that need it. The kernel call of an SVC is C++ (it is the kernel).

FastInterp is arm64 only: CMake builds it (with the assembly, unconditionally) only for arm64
hosts, and other hosts use DynCom as MSVC does. The C++-only build (no `FASTINTERP_USE_ASM`)
remains only as the reference the tests compare the assembly with.

## Tests

Both run on an arm64 host, or on x86_64 under qemu-aarch64 (`aarch64-linux-gnu-g++`).

`tests/run_integration_test.sh [iterations] [seed]` runs random blocks (ARM, Thumb, VFP and fused
ones, linked so that chaining, self loops, mode switches and the chain limit all run) through the
real `ExecuteBlock` built with and without the assembly, and compares everything they leave
behind: registers, flags, mode, ticks, VFP registers and FPSCR, memory, the blocks' execution
counts and chain targets. `FI_OPT=-O2` builds with optimisation. For debugging: a third argument
traces one case, `FI_LIMIT` / `FI_LIMIT_BLOCK` cut a block short, `FI_NEW_ONLY=1` picks only the status/exclusive/SVC opcodes, `FI_FINITE=1` keeps the VFP
numbers finite, and `tests/run_one_group.sh VFP|FUSED|MISC <count>` runs one opcode of a group at a
time to see which differs.

Each new handler is added to the test's generator before it is relied on, and has been checked by
changing the assembly on purpose (a wrong shift, a swapped operand, a wrong flag) and seeing the
test fail.

One thing the test taught: VFP multiply-accumulate, add and multiply are written out in the C++
handlers as the exact instruction (inline asm on arm64). Left to the compiler, `a + b * c` may or
may not be fused and the commutative operations may swap their operands, which changes the sign or
payload of a NaN, so the interpreter's results would depend on the compiler.

## Profiling

Configure with `-DFASTINTERP_PROFILE=ON` and the interpreter logs every 10 seconds (Core.ARM11):
how many guest instructions ran in assembly, how many the assembly handed to the C++ handlers
(`bail`, with the opcodes that do it most), the most frequent opcodes and the most frequent
*pairs* of consecutive opcodes. The pairs say which fusions (superinstructions) would remove the
most dispatches; the bails say which slow paths to bring into assembly. It costs speed, so it is
off by default; compare speed only between builds without it.

Dispatch is four instructions: the opcode, the table entry (x28 holds the table), the address,
`br`; ADVANCE adds the size and the ticks from one halfword load.

## Not measured yet

This was developed and tested without an arm64 device, and the iOS build of the assembly (the
`.S` in Xcode, the CMake wiring) has not been run. Whether (and by how much) the assembly is
faster has to be measured on a phone: compare `emulation thread CPU ... ms per frame` in the log
with the previous build of the interpreter (JIT off).
