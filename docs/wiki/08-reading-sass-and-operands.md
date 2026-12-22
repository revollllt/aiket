# 08 Reading NVIDIA SASS: 128-bit Instruction Words, Operands, and Wide Register Decoding

> Language: **English** | [中文](08-reading-sass-and-operands.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Read SM90 / SM120 NVIDIA SASS assembly syntax and all four register files (`R` / `UR` / `P` / `UP`) from scratch, understand why AIKET splits instruction decoding into a "predicate/control-flow projection" layer and a "full register-effect" layer, master the true expansion widths of wide registers and tensor/TMA operands, and understand the trade-offs between the static decoder `parse_listing()` and the native `--print-life-ranges` table path `parse_life_listing()`.
>
> **Source**: [aiket/isa/common.py](../../aiket/isa/common.py), [aiket/isa/operands.py](../../aiket/isa/operands.py)

---

## 8.1 From PTX to SASS: Why Analysis Must Happen at Machine-Code Level

If you have written inline CUDA assembly, you have seen PTX (Parallel Thread Execution). PTX is an intermediate representation with "infinite virtual registers (`%r1`, `%r2`, ...)"—like a recipe that says "grab a pan to fry, then a bowl to serve" without specifying whether to pick up pan #3 or pan #8 on the stove.

What GPU hardware actually issues and executes is **SASS (Shader Assembly)**. On SM90 (Hopper) and SM120 (Blackwell), every SASS instruction occupies **strictly 128 bits (16 bytes)**: the low 105 bits encode the opcode, physical source/destination registers, predicates, and immediates, while 20 bits (`bits 105..124`) carry the OPEX scheduling control word (dissected bit by bit in Chapter 11).

To splice probes with **`+0 GPR`**, static analysis must run *after* `ptxas` register allocation at the **SASS layer** and answer one question with zero ambiguity: **which exact physical registers does each instruction read, and which does it write?** Miss a single implicit high-half register (for example, seeing only `R8` when `LDG.E.64` actually writes both `R8` and `R9`), and the moment a probe borrows `R9`, the kernel silently produces wrong results.

---

## 8.2 Reading an SM90 / SM120 SASS Instruction in Five Minutes

Take a classic real-world global load instruction and break down every token:

```text
/*01a0*/  @!P0  LDG.E.64  R8,  desc[UR6][R4.64.reuse] ;
   │       │       │       │     │        │      │
   │       │       │       │     │        │      └── .reuse: register-cache reuse hint (does not change logical read/write sets)
   │       │       │       │     │        └── R4.64: 64-bit address spans 2 consecutive GPRs (R4, R5)
   │       │       │       │     └── desc[UR6]: 64-bit cache-policy descriptor spans 2 consecutive URs (UR6, UR7)
   │       │       │       └── Destination operand: .64 means a 64-bit write spanning 2 consecutive GPRs (R8, R9)
   │       │       └── Opcode + modifiers (LDG = global load, .E = 64-bit addressing, .64 = 8-byte width)
   │       └── Execution predicate guard: runs only when thread predicate P0 is false; omitted means unconditional (@PT)
   └── Section-relative PC (16-byte aligned)
```

SM90 / SM120 provide four independent register files plus four hardwired zero/true symbols:

| Register File | Scope | Index Range | Hardwired Zero / True Symbol | Primary Role |
| :--- | :--- | :--- | :--- | :--- |
| **GPR (`R`)** | Per-thread private (32-bit) | `R0..R254` | `RZ` (always 0; writes discarded) | Per-thread arithmetic, addresses, accumulators, load/store data |
| **UR / UGPR (`UR`)** | Warp-uniform across 32 threads (32-bit) | SM90: `UR0..UR62`<br>SM120: `UR0..UR79` | `URZ` (SM90 encoding `63`; SM120 encoding `255`) | Block indices, loop counters, constant pointers, TMA/cache descriptors |
| **Predicate (`P`)** | Per-thread private (1-bit) | `P0..P6` | `PT` (always True) | Conditional execution guards `@P0`, conditional branches, compare results |
| **Uniform Predicate (`UP`)** | Warp-uniform (1-bit) | `UP0..UP6` | `UPT` (always True) | Uniform branches `BRA.U UP0`, `USETMAXREG.TRY_ALLOC` status |

> **Key rule**: `RZ`, `URZ`, `PT`, and `UPT` never undergo contiguous multi-register expansion—writing `R8` with `width=2` expands to `{R8, R9}`, whereas writing `RZ` always discards the value and never expands to `R256`!

---

## 8.3 Two-Layer Decode Architecture: Why Split `PredicateInstruction` and `Instruction`?

Both projections live in [common.py](../../aiket/isa/common.py). [operands.py](../../aiket/isa/operands.py) adds full register effects to the predicate and control-flow projection, using [sm90.py](../../aiket/isa/sm90.py) for WGMMA tuple widths.

```text
  Raw disassembly text + 16 B machine word
              │
              ▼  decode_predicate_instruction()  (aiket/isa/common.py)
     PredicateInstruction
     ├── Precisely extracts: predicate guard, P/UP read/write sets, flow type,
     │                       direct branch target, convergence barrier (B0..B15)
     └── Contract: MUST NEVER be used for GPR allocation (predicate + CFG projection only)
              │
              ▼  decode_register_instruction()   (aiket/isa/operands.py)
         Instruction
     └── Extends PredicateInstruction by expanding all R/UR read/write widths per opcode family
```

Why keep these two layers separate? Two architectural reasons:
1. **Shared CFG source for `parse_life_listing()`**: the native `--print-life-ranges` path reads GPR/UR reads and writes directly from `nvdisasm`'s table, yet still reuses `decode_predicate_instruction()` for all control flow (`BRA`/`BRA.U`/`BRX`/`BSSY`/`BSYNC`/`BREAK`/`CALL.REL.NOINC`/`RET.REL.NODEC`/`EXIT`), guaranteeing that both paths construct the exact same CFG;
2. **Fail-closed isolation**: an unrecognized opcode family raises the typed exception `UnsupportedStaticDecodeError` ([aiket/isa/common.py](../../aiket/isa/common.py)), while a known family with an unsupported matrix/tensor form (such as `LDSM.16.M88.8`) raises `ValueError`—never silently returning empty `reads`/`writes` sets.

---

## 8.4 How Many Physical Registers Hide Behind One Name? Complete Width Rules

Naively grepping for `R8` in disassembly text fails catastrophically on modern Hopper / Blackwell kernels. Look at how `operand_registers()` in [aiket/isa/common.py](../../aiket/isa/common.py) and [aiket/isa/operands.py](../../aiket/isa/operands.py) expand every hidden register:

### 1. Implicit Widths Carried by Addressing and Descriptors (`operand_registers`)

```python
def operand_registers(operand: str, width: int = 1) -> set[str]:
    registers: set[str] = set()
    for match in re.finditer(r"(?<![A-Za-z0-9_])(UR|UP|R|P)(\d+)(?:\.(64|128))?", operand):
        family, index_text, address_width = match.groups()
        register_width = int(address_width) // 32 if address_width else width
        if operand.startswith("desc[") and family == "UR":
            register_width = 2
        else:
            register_width = register_width if family in ("R", "UR") else 1
        registers.update(f"{family}{int(index_text) + offset}" for offset in range(register_width))
    return registers
```

- `R4.64` → `address_width = 64` → automatically expands to `{R4, R5}`;
- `desc[UR6][R4.64]` → `UR6` inside `desc[` always expands as a 64-bit descriptor `{UR6, UR7}`, while `R4.64` expands to `{R4, R5}`;
- `P0` / `UP0` → even if the caller passes `width = 4`, predicates always stay width `1`.

### 2. Eight High-Risk Opcode Families and Expansion Rules

The table below maps directly to [aiket/isa/operands.py](../../aiket/isa/operands.py), highlighting the eight real SM90 / SM120 forms most easily miscounted:

| Instruction Form | True Physical Register Expansion | What Breaks If You Only Read Literal Numbers |
| :--- | :--- | :--- |
| **`MOV.64` / `UMOV.64` / `IADD.64` / `UIADD3.64`** | Destination and all source operands expand with **width = 2** | Misses high 32-bit registers (e.g., `R9` / `UR5`) |
| **`IMAD.WIDE` / `UIMAD.WIDE`** | Destination expands with **width = 2**; 3rd source (accumulator) expands with **width = 2** | High half of 64-bit accumulator falsely treated as dead |
| **`LDG.E.128` / `STG.E.128` / `STAS.128`** | Data operand expands with **width = 4** (`.64` → `2`, unsuffixed → `1`); base `URx` in `STG.E [RZ.U32+URx]` expands with **width = 2** | Probe clobbers the upper 3 registers of a 128-bit vector load/store |
| **`CS2R` vs. `CS2R.32`** | With `.32` (`SR_CLOCKLO`), **width = 1**; without `.32` (64-bit `SR_GLOBALTIMER`), **width = 2** | Misses high half `R7` of `CS2R R6, SR_GLOBALTIMER` |
| **`LDSM.16.M88.4` / `STSM.16.M88.4`** | Explicit whitelist mapping: no suffix = `1`, `.2` = `2`, `.4` = `4` | Misinterprets `M88` as width or misses the 4 matrix-fragment GPRs of `.4` |
| **`HGMMA.64xNx16.F32[.BF16]` / `QGMMA.64xNx32.F32.E4M3.E4M3`** | Accepted shapes: F32 `HGMMA` allows `N ∈ {64, 128, 192, 256}` (both `gdesc` and 4-GPR register-A forms); FP8 `QGMMA` allows `N = 8..256` (step 8) in `gdesc` form. Accumulator destination and source width are both **`N // 2`** (`64x64x16` = **32 contiguous GPRs**, `64x256x16` = **128 contiguous GPRs**!), and `gdesc[...]` spans 4 | **Catastrophic miscount**: `HGMMA.64x256x16 R0, ...` reads and writes `R0..R127`—reading only `R0` misses 127 registers! |
| **`UTMALDG.2D/4D`, `UTMASTG.2D/4D/5D`, `UTMAPF.L2.4D`** | Dimension-indexed table expansion (e.g., `UTMALDG.4D`: `[URa]` = 6 URs, `[URb]` = 2 URs; `UTMASTG.5D`: `[URa]` = 6 URs, `[URb]` = 2 URs) | Borrowing a TMA coordinate/descriptor UR causes `ILLEGAL_ADDRESS` |
| **`P2R` / `R2P` and `VOTEU`** | `P2R`/`R2P` expand `P0..P6` bit-by-bit from mask `0x00..0x7F`; `VOTEU.ANY UR8, UPT, PT` recognizes both 1st dest `UR8` and 2nd predicate dest `UPT` (`VOTEU.ANY UP1, !P4` has a single predicate dest) | Drops predicate pack/unpack dependencies or fails on dual-dest `VOTEU` in FA3 `D=128` |

> Also note a fascinating real compiler artifact handled at [`commit_only`](../../aiket/isa/sm90.py): `HGMMA.64x8x16.F16 RZ, gdesc[URZ], RZ, !UPT, gsb0`. When a barrier separates instructions so an explicit `commit_group()` lowers on its own, CUDA 13.1 emits this all-zero "dummy HGMMA" solely to carry `gsb0` and commit the prior group. The static decoder accepts it cleanly (`accumulator_width = 2`, and because the destination is `RZ`, `writes` adds no ordinary GPRs), while Chapter 11's tensor hazard model still tracks its `gsb0` commit semantics.

---

## 8.5 Two Decode Paths: How `parse_listing()` and `parse_life_listing()` Work Together

AIKET offers two ways to parse disassembly into `list[Instruction]` (see [aiket/isa/operands.py](../../aiket/isa/operands.py)):

| Dimension | `parse_listing()` (Default Static Decoder) | `parse_life_listing()` (`nvdisasm --print-life-ranges` Fallback / Opt-in) |
| :--- | :--- | :--- |
| **Input Source** | Plain `nvdisasm -c` disassembly text + `Cubin.text` | `nvdisasm --print-life-ranges` 4-column liveness table (`GPR` / `PRED` / `UGPR` / `UPRED`) |
| **Strengths** | Very fast; **supports full `regs=255` kernels** (such as SM120 Kimi KDA Triton); immune to `nvdisasm` life-range bugs | Handles rare arithmetic/conversion ops not yet modeled individually (e.g., `DADD`, `F2IP`, `REDUX`) directly from NVIDIA's `^` (write) / `v` (read) / `x` (read-write) markers across all four files |
| **Known Limitations** | Unmodeled opcode families raise `UnsupportedStaticDecodeError`; unsupported forms of known families raise `ValueError` | 1. CUDA 13.0/13.2 `nvdisasm --print-life-ranges` crashes on `regs=255` kernels;<br>2. On SM120, `nvdisasm` hard-caps the `UGPR` column at `UR62`, so `parse_life_listing()` must conservatively mark any `UR63+` seen in instruction text above `ugpr_max_col` as both read and written ([L276-L286](../../aiket/isa/operands.py));<br>3. `nvdisasm` omits trailing alignment `NOP`s, which are restored only after verifying the low 105 bits of each missing word strictly equal `0x7918` ([L322-L330](../../aiket/isa/operands.py)) |

Accordingly, `optimize_standalone()` in `aiket/pipeline.py` runs **"static decoder first, catching `UnsupportedStaticDecodeError` to fall back automatically to `--print-life-ranges`"** in auto mode (whereas calling low-level `splice_standalone_sm_clock()` directly strictly uses the parser selected by its argument), while frequently seen instructions are distilled into `operands.py` over time (Code-as-Policy).

Both paths enforce two ironclad post-checks:
1. Indirect branch targets in `.nv.info` (`EIATTR 0x34`) must match the `BRX` instruction PCs in code one-to-one;
2. The parsed instruction PCs must cover `[0, 16, 32, ..., len(image.text) - 16]` contiguously—not a single 16-byte instruction may be missing.

---

## 8.6 Hands-On Lab (CPU Only)

> Prerequisites: run from the repository root with Python `>= 3.10`.

Feed real SM90 / SM120 instructions straight into `decode_register_instruction()` to verify wide registers, the 32-register `HGMMA` accumulator, `P2R` mask expansion, dual-destination `VOTEU`, `UTMALDG.4D` descriptor widths, and fail-closed `UnsupportedStaticDecodeError` on an unknown opcode:

```python
from aiket.isa import UnsupportedStaticDecodeError
from aiket.operands import decode_register_instruction

samples = [
    (0x00, "@!P0 LDG.E.64 R8, desc[UR6][R4.64.reuse]"),
    (0x10, "HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], R24, !UPT, gsb0"),
    (0x20, "VOTEU.ANY UR8, UP2, P3"),
    (0x30, "P2R R4, PR, RZ, 0x15"),          # 0x15 = 0b0010101 -> P0, P2, P4
    (0x40, "LDSM.16.M88.4 R12, [R2]"),
    (0x50, "UTMALDG.4D [UR8], [UR16]"),
]

for pc, text in samples:
    ins = decode_register_instruction(pc, 0, text)
    print(f"{pc:#04x} | {ins.opcode}")
    print(f"     reads ({len(ins.reads):2d}): {sorted(ins.reads)[:8]}{' ...' if len(ins.reads) > 8 else ''}")
    print(f"     writes({len(ins.writes):2d}): {sorted(ins.writes)[:8]}{' ...' if len(ins.writes) > 8 else ''}")

try:
    decode_register_instruction(0x60, 0, "MYSTERY_OP.64 R0, R1")
except UnsupportedStaticDecodeError as exc:
    print(f"Fail-closed check OK -> {type(exc).__name__}: {exc}")
```

Expected output:

```text
0x00 | LDG.E.64
     reads ( 5): ['P0', 'R4', 'R5', 'UR6', 'UR7']
     writes( 2): ['R8', 'R9']
0x10 | HGMMA.64x64x16.F32.BF16
     reads (36): ['R24', 'R25', 'R26', 'R27', 'R28', 'R29', 'R30', 'R31'] ...
     writes(32): ['R24', 'R25', 'R26', 'R27', 'R28', 'R29', 'R30', 'R31'] ...
0x20 | VOTEU.ANY
     reads ( 1): ['P3']
     writes( 2): ['UP2', 'UR8']
0x30 | P2R
     reads ( 3): ['P0', 'P2', 'P4']
     writes( 1): ['R4']
0x40 | LDSM.16.M88.4
     reads ( 1): ['R2']
     writes( 4): ['R12', 'R13', 'R14', 'R15']
0x50 | UTMALDG.4D
     reads ( 8): ['UR10', 'UR11', 'UR12', 'UR13', 'UR16', 'UR17', 'UR8', 'UR9']
     writes( 0): []
Fail-closed check OK -> UnsupportedStaticDecodeError: Unsupported predicate/control semantics at 0x60: MYSTERY_OP.64
```

---

## Summary & Next Chapter

This chapter showed how to turn any SASS line into a complete `Instruction(reads, writes, predicate, flow, target, barrier)`: covering all four register files, the `PredicateInstruction` vs. `Instruction` split, the eight wide-operand and tensor/TMA expansion rules, and how static decoding cooperates with `--print-life-ranges`.

Now that every instruction is a fully described node, the next step is connecting hundreds or thousands of nodes in true execution order into a **Control-Flow Graph (CFG)**. The next chapter, [09 SASS Control-Flow Graph (CFG): Branches, `BSSY`/`BSYNC`/`BREAK` Convergence Stacks, and `BRX`](09-sass-cfg-and-convergence.md), explains GPU divergence/reconvergence mechanics and device-subfunction call edges—the part CPU compiler engineers most easily overlook.
