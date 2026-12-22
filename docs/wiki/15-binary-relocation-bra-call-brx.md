# 15 Binary Relocation Deep Dive: `pc_map` / `branch_entry_map`, `BRA` / `BSSY`, `CALL.REL`, and `BRX` Jump Tables

> Language: **English** | [中文](15-binary-relocation-bra-call-brx.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand why splicing requires maintaining both `pc_map` and `branch_entry_map`, master the bit-level relocation formulas and fail-closed admission rules for all four SM90/SM120 control-flow families (`BRA`, `BSSY`, `CALL.REL`/`MOV`/`RET.REL`, and `BRX` + `.nv.constant2` jump tables), and walk through `.text` 128-byte alignment and ELF metadata finalization.
>
> **Source**: [aiket/isa/common.py](../../aiket/isa/common.py), [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py), [aiket/isa/elf.py](../../aiket/isa/elf.py)

---

## 15.1 Why Both `entry_map` (`branch_entry_map`) and `pc_map` Are Essential

Suppose we splice a 5-instruction (`80 B`) event probe immediately before original `0x40`, and prepend a 21-instruction (`336 B`) `INIT` probe before kernel entry `0x00`. In the rewritten instruction stream, each original instruction `old_pc` corresponds to **two distinct new addresses**:

```text
New .text layout (matching the worked example in Section 15.4: 21-insn INIT before 0x00, 5-insn RECORD before 0x40):
  new_pc = 0x000 .. 0x140 : [INIT probe (21 insns = 0x150 B)]
  new_pc = 0x150          : orig insn @0x00                     ◄── branch_entry_map[0x00] = pc_map[0x00] = 0x150 (skips INIT!)
  new_pc = 0x160 .. 0x180 : orig insns @0x10 .. @0x30
  new_pc = 0x190 .. 0x1D0 : [event probe for 0x40 (5 insns = 0x50 B)] ◄── branch_entry_map[0x40] = 0x190
  new_pc = 0x1E0          : orig insn @0x40                     ◄── pc_map[0x40]           = 0x1E0
  ...
  new_pc = 0x800          : [cold EXIT stub 0]                  ◄── cold_stub_pcs[0]
  new_pc = 0x860          : [NOP padding to .text section alignment]
```

Compare what each address map governs (see [aiket/instrumentation/relocation.py](../../aiket/instrumentation/relocation.py#L262) and [aiket/isa/elf.py](../../aiket/isa/elf.py#L406)):

| Map | Address Pointed To | Who Must Consult It? |
| :--- | :--- | :--- |
| **`pc_map[old_pc]`** | New PC of the **original instruction body** | Relocating the source instruction's own new position (`new_pc`), and ELF attributes referencing a specific original instruction (including `pc_attributes` and the source branch PC inside `EIATTR_INDIRECT_BRANCH_TARGETS 0x34`) |
| **`branch_entry_map[old_pc]`** | **Entry of the event probe before that instruction** (equals `pc_map[old_pc]` if no probe is attached); **special case: `branch_entry_map[0] = 16 * len(init_words)`** (strictly after `INIT`!) | **All control-flow jump targets** (`BRA`, `BSSY`, `CALL.REL`, return-PC `MOV`, `BRX` jump tables, ELF `EIATTR 0x34` target lists, and sub-function symbol offsets inside `.text`) |

> Note: Debug sections such as `.debug_line` and their relocation sections are cleared during `container.replace_text()` (see [Chapter 04](04-cubin-elf-and-params.md)) rather than rewritten line by line through `pc_map`.

Consider why jump targets must consult `branch_entry_map` instead of `pc_map`:
1. If a loop back-edge jumps to `0x40` and an event probe is attached at `0x40`, consulting `branch_entry_map[0x40]` ensures **every iteration jumping back to `0x40` hits the probe first before executing the original instruction**; erroneously using `pc_map[0x40]` would fire the probe only on initial fall-through and miss every subsequent iteration!
2. Conversely, if a loop back-edge jumps directly to `0x00`, `entry_map[0]` points to `0x000` (the start of `INIT`)—jumping back to `0x000` would reset `ur_cursor` on every iteration and wipe out all previously recorded events! That is why [relocation.py:285](../../aiket/instrumentation/relocation.py#L285) explicitly constructs **`branch_entry_map[0] = 16 * len(init_words)`**: back-edges cleanly skip `INIT` without resetting the cursor while still hitting any event probe attached at `0x00`!

---

## 15.2 Bit-Level Relocation Across the Four Control-Flow Families

Once the new instruction stream is laid out, [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py) scans each original instruction and relocates four control-flow families (all implemented in [aiket/isa/common.py](../../aiket/isa/common.py)):

### Family 1: Direct Branches `BRA` / `BRA.U` / `WARPSYNC.COLLECTIVE` (`0x947` / `0x1947` / `0x1547` / `0x348` / `0x948`) and Convergence `BSSY` (`0x945`)

Hardware computes every PC-relative branch from the **next instruction address `new_pc + 16`**, so the universal byte displacement is (with strict pre-checks that `old_pc`, `new_pc`, and `new_target` are all 16-byte aligned and within range):

$$\text{displacement} = \text{new\_target} - \text{new\_pc} - 16$$

The two formats differ in how they pack that displacement:
- **`BSSY` (`0x945`)**: Places the signed **32-bit byte displacement** directly in bits `32..63` (range `[-2 GiB, +2 GiB)`);
- **`BRA` (`0x947`, also used when rewriting conditional `EXIT` to a cold stub), `BRA.U` (`0x1947` / `0x1547`), `WARPSYNC.COLLECTIVE` (`0x348` / `0x948`)**: Divides the displacement by 4 to obtain a signed **56-bit word (4-byte) displacement `encoded = displacement // 4`**, then splits it across two fields:
  - Low 8 bits `encoded & 0xFF` into bits `16..23`;
  - High 48 bits `(encoded >> 8)` into bits `34..81` (straddling `lo` and `hi`!).

```text
56-bit split displacement inside a 128-bit BRA instruction:
  bit:   81 ............ 34 | 33..24 | 23 .. 16 | 15..12 | 11..0
        +-------------------+--------+----------+--------+-------+
        |  encoded[55..8]   |  ...   | enc[7..0]| guard  | 0x947 |
        +-------------------+--------+----------+--------+-------+
```

### Family 2: Coordinated Three-Way Device Call Relocation (`CALL.REL.NOINC` + `MOV imm32` + `RET.REL.NODEC`)

In large CUDA kernels that cannot be fully inlined, the compiler emits **PC-relative stackless device calls** coordinated across three instructions:

```text
  0x20: MOV R10, 0x40            (opcode 0x802: writes return PC 0x40 into R10 — an absolute byte offset!)
  0x30: CALL.REL.NOINC 0x200     (opcode 0x944: calls callee at 0x200)
  0x40: ... resumes here after return ...
  ...
  0x280: RET.REL.NODEC R10 0x0   (opcode 0x950: jumps to runtime_base(0x0) + R10, i.e., 0x40!)
```

When splicing stretches the instruction stream, all three instructions must be relocated in **strict lockstep**:
1. **`CALL.REL.NOINC` (`0x944`)**: Relocated via `relocate_call_rel(word, old_pc, new_pc, branch_entry_map[target])` (using the same 56-bit split displacement encoding as `BRA`, with built-in round-trip verification);
2. **`MOV Rd, imm32` (`0x802`)**: `plan_call_rel_returns()` ([relocation.py:116](../../aiket/instrumentation/relocation.py#L116)) currently performs **local same-block pattern matching**—scanning back up to 16 instructions before each `CALL.REL.NOINC` (stopping on non-`fallthrough` instructions or non-sequential `branch_targets`), requiring **exactly 1** unpredicated `MOV imm32` whose immediate equals `row.pc + 16` (failing closed on 0 or multiple matches), and then calling `relocate_mov_imm32()` to replace bits `32..63` with **`branch_entry_map[old_ret_pc]`** (note: this relies on `nvcc`'s standard adjacent-immediate materialization idiom rather than a full interprocedural def-use proof to `RET`'s source register);
3. **`RET.REL.NODEC` (`0x950`)**: Relocated via `relocate_ret_rel(word, old_pc, new_pc, 0)` (pre-checking that the original `RET` base is `0` with round-trip verification) so its PC-relative base still points cleanly back to kernel start **`0x0`**, making `0x0 + R10 = branch_entry_map[old_ret_pc]` land on the exact return target at runtime!

### Family 3: Indirect Branch `BRX` (`0x949`) + `.nv.constant2.<kernel>` Jump-Table Rewriting

`switch-case` statements and state machines compile in SASS to indirect branches `BRX R_off, base`: at runtime hardware computes `target = runtime_base + R_off`, where `R_off` was just loaded from the kernel's constant section `.nv.constant2.<kernel>` via `LDC R_off, c[0x2][Ridx + table_off]`!

Relocating `BRX` blindly can easily send execution off the rails, so `plan_brx_jump_tables()` ([relocation.py:45](../../aiket/instrumentation/relocation.py#L45)) enforces **6 static admission checks** before touching anything:
1. **Instruction Form Whitelist**: `brx_base()` ([common.py](../../aiket/isa/common.py)) accepts only standard `BRX` with opcode `0x949`, bits `32..33 == 0`, bits `85..86 == 0`, bits `87..90 == 7` (unpredicated), and an even index source register `< 254` (`BRXU`, `JMX`, `JMXU`, and `CAL` are all rejected);
2. **Clean `.nv.constant2.<kernel>` Section**: The section must exist and carry no ELF relocation table (`not container.constant2_has_relocations`);
3. **Declared `EIATTR_INDIRECT_BRANCH_TARGETS` (`0x34`)**: ELF metadata must explicitly enumerate every legal target PC for this `BRX`;
4. **Local `LDC c[0x2]` Provenance**: Scans back up to 16 instructions in the same basic block using `C2_TABLE_LOAD_RE` to find the `LDC R_target, c[0x2][Ridx + table_offset]` loading `R_target` (rejecting if `R_target` is clobbered in between or no match is found; note: this is a local pattern check for standard `nvcc` jump-table sequences, not a full cross-block dataflow or 64-bit upper-half sign-extension proof);
5. **Exact Set Match Against `EIATTR 0x34`**: Unpacks `len(targets)` signed 32-bit integers `raw_entries` from `c[0x2] + table_offset` and verifies **`{old_base + e for e in raw_entries} == set(declared_targets)`**;
6. **Conflict-Free Rewriting & Range Verification**: Keeps `BRX`'s runtime base fixed at `new_base = plan.old_base` (calling `relocate_brx(word, old_pc, new_pc, new_base)` to update `BRX`'s own PC-relative displacement with round-trip verification), rewrites each `.nv.constant2` entry to **`branch_entry_map[old_target] - new_base`** (checking that every new offset fits in signed `int32` and is 16-byte aligned), and writes the updated table back to the ELF via `container.rewrite_constant2_words()`!

---

## 15.3 ELF Shell Finalization: Alignment, `replace_text()`, and `EIATTR_REGCOUNT`

After relocating every instruction and appending cold `EXIT` stubs, [aiket/instrumentation/relocation.py](../../aiket/instrumentation/relocation.py#L339) executes 4 finalization steps—missing any one of them causes the CUDA driver to reject the cubin:

1. **Pad `.text` to Input Section `alignment` with `NOP`**: Computes `text_align_slots = max(1, alignment // 16)` from the input `.text.<kernel>` section's `alignment` (typically 128 bytes = `8` 16-byte instructions on SM90/SM120), appending `encode_nop(Control(stall=1, yield_flag=False))` after the cold stubs until aligned;
2. **Update Static Register Count (Only When `extra_registers > 0`)**: Locates the `EIATTR_REGCOUNT (0x2F)` record in the global `.nv.info` section matching this kernel's symbol index and updates it to `target_register_count` (with the ELF section header's `sh_info` high byte kept in sync by `container`, as covered in Chapter 04);
3. **`container.replace_text(new_text, pc_map, entry_map=branch_entry_map)`**: Remaps every PC-bearing ELF attribute discussed in [Chapter 04](04-cubin-elf-and-params.md) in one pass (`EIATTR 0x34` target lists and `.text` sub-function symbols use `branch_entry_map`; original instruction offsets and `0x34` source PCs use `pc_map`), updating the kernel symbol's `st_size` and all subsequent section offsets;
4. **Re-Parse & `nvdisasm` Disassembly Check**: Immediately invokes `Cubin.parse(output_bytes, kernel)` to validate ELF structural integrity; the outer `optimize_standalone()` also feeds the output `.cubin` to `nvdisasm --no-dataflow` to verify disassembly encoding and absence of truncation (actual loading and runtime semantics still require verification on a real GPU).

---

## 15.4 Hands-On Lab (CPU Only)

> Prerequisites: Run from the repository root with Python `>= 3.10`.

Exercise AIKET's five low-level bit-field relocation helpers directly: assuming 21 `INIT` instructions (`0x150` B) prepended before `0x00` and 5 `RECORD` instructions (`0x50` B) spliced before `0x40`, relocate `BRA`, `BSSY`, `CALL.REL.NOINC` + `MOV imm32` + `RET.REL.NODEC`, and `BRX`, then decode each back to verify round-trip accuracy:

```python
from aiket.isa.emit import encode_bra
from aiket.isa import (
    Control,
    branch_target,
    brx_base,
    call_rel_target,
    relocate_branch,
    relocate_brx,
    relocate_call_rel,
    relocate_mov_imm32,
    relocate_ret_rel,
    ret_rel_base,
)

# Synthetic pc_map & branch_entry_map (21 INIT insns = 0x150 B before 0x00; 5 RECORD insns = 0x50 B before 0x40)
pc_map           = {0x00: 0x150, 0x10: 0x160, 0x20: 0x170, 0x30: 0x180, 0x40: 0x1E0, 0x50: 0x1F0, 0x60: 0x200}
branch_entry_map = {0x00: 0x150, 0x10: 0x160, 0x20: 0x170, 0x30: 0x180, 0x40: 0x190, 0x50: 0x1F0, 0x60: 0x200}

# 1. BRA @0x10 -> 0x40 (must land at branch_entry_map[0x40] = 0x190 to hit the probe!)
old_bra = encode_bra(0, False, 0x10, 0x40, Control(stall=1, yield_flag=False))
new_bra = relocate_branch(old_bra, 0x10, pc_map[0x10], branch_entry_map[0x40])
print(f"BRA  : old_target={branch_target(old_bra, 0x10):#x} -> new_target={branch_target(new_bra, pc_map[0x10]):#x}")

# 2. BSSY @0x00 -> 0x40 (opcode 0x945, 32-bit byte displacement)
old_bssy = ((0x40 - 0x00 - 16) << 32) | 0x7945
new_bssy = relocate_branch(old_bssy, 0x00, pc_map[0x00], branch_entry_map[0x40])
print(f"BSSY : old_target={branch_target(old_bssy, 0x00):#x} -> new_target={branch_target(new_bssy, pc_map[0x00]):#x}")

# 3. CALL.REL.NOINC @0x30 -> 0x60 + MOV R10, 0x40 (@0x20) + RET.REL.NODEC @0x60 (base=0x0)
old_mov  = (0x40 << 32) | (10 << 16) | 0x7802
new_mov  = relocate_mov_imm32(old_mov, 0x40, branch_entry_map[0x40])
old_call = relocate_call_rel(0x7944, 0x30, 0x30, 0x60)  # construct valid original CALL.REL
new_call = relocate_call_rel(old_call, 0x30, pc_map[0x30], branch_entry_map[0x60])
old_ret  = relocate_ret_rel(0x7950, 0x60, 0x60, 0x0)    # original RET.REL base=0x0
new_ret  = relocate_ret_rel(old_ret, 0x60, pc_map[0x60], 0x0)
ret_imm  = (new_mov >> 32) & 0xFFFFFFFF
print(f"CALL : target={call_rel_target(new_call, pc_map[0x30]):#x} | MOV_ret={ret_imm:#x} | RET_base={ret_rel_base(new_ret, pc_map[0x60]):#x} -> return_pc={ret_rel_base(new_ret, pc_map[0x60]) + ret_imm:#x}")

# 4. BRX @0x50 (old_base=0x60, original c[0x2] table entry -0x20 targeting 0x40)
old_brx_template = (7 << 87) | (4 << 24) | 0x7949       # R4:R5 even pair, guard=PT
old_brx = relocate_brx(old_brx_template, 0x50, 0x50, 0x60)
new_brx = relocate_brx(old_brx, 0x50, pc_map[0x50], 0x60)
new_c2_entry = branch_entry_map[0x40] - 0x60
print(f"BRX  : new_base={brx_base(new_brx, pc_map[0x50]):#x} | new_c2_entry={new_c2_entry:#x} -> runtime_target={brx_base(new_brx, pc_map[0x50]) + new_c2_entry:#x}")
```

Expected output:

```text
BRA  : old_target=0x40 -> new_target=0x190
BSSY : old_target=0x40 -> new_target=0x190
CALL : target=0x200 | MOV_ret=0x190 | RET_base=0x0 -> return_pc=0x190
BRX  : new_base=0x60 | new_c2_entry=0x130 -> runtime_target=0x190
```

Look at those four lines: whether control arrives via `BRA`, `BSSY`, device-call return `RET.REL.NODEC`, or `.nv.constant2` indirect jump table `BRX`, every single path converges dead-on at **`0x190` (`branch_entry_map[0x40]`)**—hitting the probe prepended to `0x40` and flowing seamlessly into the original instruction at `0x1E0`!

---

## Summary & Next Chapter

That closes the entire Standalone backend loop: machine-word encoding (Chapter 13), probe construction (Chapter 14), and four-family control-flow plus ELF relocation (this chapter).

AIKET also maintains a second specialized backend—the **Official IKET Compatible Backend (`restore_original_compute`)**—built for pipelines already deeply integrated with the upstream IKET collector and event schema that must preserve official `iket.Context` metadata and decoding intact. The next chapter, [16 Official IKET Compatible Backend: How `restore_original_compute()` Re-Houses `U`'s Compute Stream Inside `M`'s Shell](16-official-iket-backend.md), dissects this "shell-borrowing restoration" mechanism in full.
