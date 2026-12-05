# 21 Empirical SM90 (Hopper) vs. SM120 (Blackwell) Microarchitectural Differences & Architecture Extension Guide

> Language: **English** | [中文](21-sm90-vs-sm120-and-extending.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Systematically catalog the six encoding, ABI, microarchitectural hazard, and toolchain differences empirically discovered on real NVIDIA H100/H20 (SM90) and RTX 6000D (SM120) silicon, understand why "disassembles cleanly in `nvdisasm` ≠ runs safely on real hardware," and master the 6-step verification checklist for porting AIKET to next-generation architectures (such as SM100 / Blackwell B200).
>
> **Source & Notes**: [aiket/isa/arch.py](../../aiket/isa/arch.py), [aiket/isa/emit.py](../../aiket/isa/emit.py), [docs/isa_notes/sm90.md](../isa_notes/sm90.md), [docs/isa_notes/sm120.md](../isa_notes/sm120.md)

---

## 21.1 Both Are 128-bit SASS—What Changed from SM90 to SM120, and What Stayed the Same?

The good news: SM90 (Hopper) and SM120 (Blackwell consumer/workstation) share a deep binary lineage—**the 21-bit OPEX control-word layout (bits `105..125`), most scalar/memory/branch encodings (`CS2R`, `LEA`, `STG.E [RZ.U32+UR]`, `BRA`, `BSSY`, `WARPSYNC`), and the 2 reserved tail GPRs rule remain identical**.

The bad news: **six categories of encoding, ABI, microarchitectural, and toolchain differences between SM90 and SM120 must be handled precisely. Several microarchitectural write/read barrier hazards are completely invisible to `nvdisasm`, yet missing any one of them can trigger `CUDA_ERROR_ILLEGAL_ADDRESS` or silently corrupt records on a subset of warps.**

---

## 21.2 Six Empirically Verified SM90 vs. SM120 Differences

Cross-referencing [docs/isa_notes/sm90.md](../isa_notes/sm90.md) and [docs/isa_notes/sm120.md](../isa_notes/sm120.md), all on-silicon findings boil down to this table:

| Category | SM90 (H100 / H20) | SM120 (RTX 6000D) | Real-World Failure If Ignored |
| :--- | :--- | :--- | :--- |
| **1. Uniform constant load** | `ULDC` (`0x7AB9`), `(off >> 2) << 40` | **`LDCU`** (`0x77AC`), `(off >> 2) << 39` + `0xFF << 24` | Emitting `ULDC` on SM120 is rejected by the decoder; keeping SM90's `<< 40` misaligns the field, and omitting `off >> 2` multiplies the constant offset by 4 |
| **2. `URZ` & uniform register file** | `UR0..UR62`, **`URZ = 63` (`0x3F`)** | Encodable `UR0..UR254` (`ptxas` observed using `UR63..UR69`), **`URZ = 255` (`0xFF`)** | Writing `0x3F` in SM120 `UIADD3` decodes as **`UR63`**, adding garbage into the cursor |
| **3. `ELECT` encoding** | `lo=...3F3F782F`, `hi=0x08000100\|(Pd<<17)` | `lo=...00FF782F`, `hi=0x03800000\|(Pd<<17)` | Wrong leader-election predicate, causing duplicate or dropped writes |
| **4. `c[0x0]` grid dimension offsets** | `blockDim = 0x00..0x08`, `gridDim = 0x0C..0x14` | **`blockDim = 0x360..0x368`, `gridDim = 0x370..0x378`**, parameters start at `0x380` (note: `ArchSpec.c0_dim_offsets` stores only `blockDim.xyz` and `gridDim.xy` needed by `INIT`) | Using SM90 offsets on SM120 computes corrupt `global_warp_id` values and silently tramples slabs |
| **5. Toolchain boundaries (CUDA 13.2 `nvdisasm`)** | `UGPR` life table covers all `UR0..UR62` | (1) `nvdisasm` life table truncates at **`UR62`**;<br>(2) `--print-life-ranges` errors with `Invalid register count: 255` whenever a cubin contains a `REGCOUNT=255` kernel | (1) Persistent UR pairs stay within `UR0..UR61` (`UR62` may serve as a single-register `INIT` temporary); when an SM120 `UGPR` table is present with last column `<= 62`, `operands.py` conservatively backfills explicit `UR63+` operands into read/write sets;<br>(2) `pipeline.py` first isolates `<255` target kernels via `--cuda-function-index` (retaining one fallback retry without that flag on error), though a target kernel with `REGCOUNT=255` itself remains subject to the tool limit |
| **6. ELF metadata & instruction families** | No Mercury sections; async tensor ops use `HGMMA`/`QGMMA` (`gsb0`) | Contains `.nv.capmerc.*`/`.nv.merc.*` (driver still executes `.text`), scalar attribute `0x4A`; warp-level block-scaled FP8/FP4 uses **`QMMA`** (ordinary scoreboard, not `gsb0`); supports `BRA.U !UP0` | `elf.py` registers `0x4A` and preserves Mercury sections verbatim; `hazards.py` classifies `QMMA` under the ordinary scoreboard family |

---

## 21.3 The Three Subtlest Silicon Hazards Invisible to `nvdisasm`

All three hardware hazards below were isolated on RTX 6000D silicon (156 SMs, single stress sweeps covering **62,400 warp samples**; note that SM120 supports at most 48 simultaneously resident warps per SM, giving a chip-wide instantaneous residency cap of `7,488` warps). **Every one of them disassembles 100% cleanly in `nvdisasm`, yet fails at runtime on real silicon:**

### Hazard A: `LDCU` Write-Barrier Arming Delay (`pointer_load_stall = 6`)
- **Symptom**: On SM120 silicon, if `LDCU.64 UR10, c[0x0][0x388] (write_barrier=0)` sets only `stall = 1` and the very next instruction (1 cycle later) waits on `SB0` via `wait_mask = 1`, **the hardware has not finished arming `SB0` yet, so `wait_mask` lets the consumer pass immediately**. `UIMAD.WIDE.U32` then reads stale `UR10`, and dereferencing the pointer immediately triggers `CUDA_ERROR_ILLEGAL_ADDRESS`.
- **Empirical proof & code invariant**: Five isolated silicon runs demonstrated 5/5 passes once **`>= 6` stall cycles** separate `LDCU(wb=k)` from its first `wait_mask & (1<<k)` consumer. Accordingly, `ArchSpec(120)` sets `pointer_load_stall = 6` and `dim_load_stall = 2` (combined with `S2R`'s `stall=4`, totaling `2 + 4 = 6` cycles).

### Hazard B: `STG` Read-Barrier Arming Race Against Uniform Datapath `UIADD3.64` (`stg_wait_stall = 4`)
- **Symptom**: In SM120 `m2c_kernel` isolated runs (`62,400` warps), inside the 5-instruction minimal probe, `@P STG.E [RZ.U32+UR], Rval (read_barrier=sb)` followed immediately by the uniform-datapath `UIADD3.64 (wait_mask=1<<sb)` with `STG stall = 1` produced **`640 / 62,400` (~1%)** corrupted slots (a subsequent `CS2R` overwrote the source register before the LSU had latched it).
- **Empirical proof & code invariant**: In the same SM120 isolation sweep, both `stall = 2` and `stall = 4` achieved **`0 / 62,400`** errors. The current code conservatively configures `stg_wait_stall = 4` in both SM90 and SM120 `ArchSpec` definitions, adding zero instructions.

### Hazard C: Unbarriered Dead Load `LDC R1, c[0x0][0x37c]`
- **Symptom**: In SM120 isolated runs, `nvcc` was observed emitting an unread `LDC R1, c[0x0][0x37c]` (stack pointer `0x00fffc00`) in the kernel prologue with `write_barrier = 7`. On a constant-cache miss (~`0.25%` of warps in that sample), the asynchronously returning data clobbered `R1` after a probe borrowed it. The same mechanism applies to SM90.
- **Code invariant**: `_unbarriered_async_writes()` from [Chapter 11](11-opex-scoreboard-and-wgmma-hazards.md) forward-locks the destination register of every unbarriered async load **until an unpredicated original instruction reads that register**. Measured SM120 error rate drops to `0 / 62,400`.

> **A welcome SM120 silicon finding**: Although `nvcc -arch=sm_120` itself emits global stores as `STG.E desc[URx][R.64]`, real-hardware testing verified that SM120 silicon **still natively executes descriptor-free `@P STG.E[.64] [RZ.U32+URbase+offset], Rval`** (zero extra GPRs and `max_err = 0.0`). That preserves Standalone's static `+0 GPR` budget on SM120 as well.

---

## 21.4 Six-Step Verification Checklist for Extending to a Next-Gen Architecture (e.g., SM100 / Blackwell B200)

When porting AIKET to a brand-new GPU architecture (such as `sm_100`), **never claim support by merely adding a number to `SUPPORTED_ARCHS`**. Following the engineering protocol in [docs/isa_notes/README.md](../isa_notes/README.md), complete all six steps and document the results in `docs/isa_notes/sm<N>.md`:

1. **Compile a minimal probe kernel to inspect `c[0x0]` and ELF ABI**: Write a tiny kernel that stores `blockDim`, `gridDim`, and its first parameter into an output buffer; compile with `nvcc -arch=sm_N` and inspect via `nvdisasm -c` to confirm `e_flags`, `c0_dim_offsets`, any new `EIATTR` kinds (scalar / PC / structured), and `KPARAM_INFO` appending.
2. **Round-trip verify all 19 `emit.py` encoders and the `INIT` path**: Focus on `ULDC`/`LDCU`, `URZ` encoding, `ELECT`, and `@P STG.E [RZ.U32+UR]` under `nvdisasm -b SM<N> -c`, then validate `INIT` end to end on silicon (including a 3D grid such as `(4,3,2) × (64,2,1)` for unique slab indexing and header writes).
3. **Verify control-flow relocation, 7/7 predicate borrowing, and `ring` wraparound**: Test displacement formulas for `BRA`/`BSSY`/`BRX`/`CALL.REL`/`RET.REL`, on-silicon `SEL`/`ISETP` save/restore when all 7 predicates are live, and the 3-instruction `ring` wraparound sequence.
4. **Measure hardware tail-reserved GPRs and `nvdisasm` toolchain limits**: On `regs=240`/`255` production kernels, confirm `RESERVED_TAIL_GPRS` as well as `nvdisasm --print-life-ranges` `UGPR` column limits and high-register-count compatibility boundaries.
5. **Run high-coverage microarchitectural hazard stress tests matched to the target device**: Stress-test `LDCU` `write_barrier` arming delay, `STG` `read_barrier` arming against `UIADD3.64`, and unbarriered dead loads across all SMs to confirm zero corruption (for instance, the RTX 6000D suite covers `62,400` warps across 156 SMs with `0` corrupted slots).
6. **Consolidate into `ArchSpec`, regression unit tests, and the cross-generation matrix**: Centralize verified constants in a new `ArchSpec` instance in `aiket/isa/arch.py`, lock in machine-word round-trip unit tests in `tests/test_standalone.py`, and update the cross-generation matrix in `docs/isa_notes/README.md`—never scatter `if arch == ...` patches across analysis or splicing logic.

---

## 21.5 Hands-On Lab (CPU Only)

> Prerequisite: Run from the repository root with Python `>= 3.10`.

Let's inspect every differing field between `SM90` and `SM120` in `aiket/isa/arch.py`, and verify two SM120-specific rules: `check_ur` accepts `UR65` while `_select_unused_ur_pairs` stays conservatively within `<= 62`, and a synthetic `BRA.U !UP0` machine word decodes the negated uniform predicate branch cleanly:

```python
from dataclasses import fields
from aiket.isa.arch import SM90, SM120, arch_spec
from aiket.isa.emit import check_ur, encode_bra
from aiket.isa.sm90 import Control, decode_predicate_instruction
from aiket.standalone import _select_unused_ur_pairs

print("ArchSpec deltas (SM90 vs SM120):")
for f in fields(SM90):
    v90, v120 = getattr(SM90, f.name), getattr(SM120, f.name)
    if v90 != v120:
        print(f"  {f.name:28s}: SM90={v90!r}  |  SM120={v120!r}")

# 1. SM120 allows encoding UR65 (e.g., user payload_ur=65), whereas SM90 rejects it
check_ur(65, arch_spec(120))
try:
    check_ur(65, arch_spec(90))
    sm90_ur65 = "accepted"
except ValueError as exc:
    sm90_ur65 = f"rejected ({exc})"
print("UR65 on SM90 :", sm90_ur65)

# 2. Even on SM120, AIKET's own persistent UR pairs remain strictly within the <= 62 tracked range
used_low = {f"UR{i}" for i in range(56)}  # occupy UR0..UR55
base_p, cursor_p, tmp_u = _select_unused_ur_pairs(used_low, max_scratch_ur=SM120.max_scratch_ur)
print(f"SM120 allocated UR pairs: cursor=UR{cursor_p}:UR{cursor_p+1}, base=UR{base_p}:UR{base_p+1}, init_tmp=UR{tmp_u}")

# 3. Synthesize SM120 negated uniform predicate branch BRA.U !UP0, target (opcode 0x547) to verify decoding
bra_u_word = (encode_bra(7, False, 0x10, 0x40, Control()) & ~0xFFF) | 0x547
row = decode_predicate_instruction(0x10, bra_u_word, "BRA.U !UP0, 0x40")
print(f"BRA.U !UP0 decode: flow={row.flow} reads={sorted(row.reads)} target={hex(row.target)}")
```

Expected output:

```text
ArchSpec deltas (SM90 vs SM120):
  arch                        : SM90=90  |  SM120=120
  c0_dim_offsets              : SM90=(0, 4, 8, 12, 16)  |  SM120=(864, 868, 872, 880, 884)
  max_encodable_ur            : SM90=62  |  SM120=254
  urz_encoding                : SM90=63  |  SM120=255
  use_ldcu                    : SM90=False  |  SM120=True
  elect_uses_sm120_encoding   : SM90=False  |  SM120=True
  dim_load_stall              : SM90=1  |  SM120=2
  pointer_load_stall          : SM90=1  |  SM120=6
  nvdisasm_ugpr_life_cap      : SM90=None  |  SM120=62
UR65 on SM90 : rejected (SM90 UR index out of range: UR65)
SM120 allocated UR pairs: cursor=UR56:UR57, base=UR58:UR59, init_tmp=UR62
BRA.U !UP0 decode: flow=branch reads=['UP0'] target=0x40
```

---

## Summary & Next Chapter

This chapter compiled every hard-won, silicon-verified ISA, ABI, microarchitectural hazard, and toolchain boundary between SM90 and SM120, together with the standard porting checklist for future GPU generations.

With the full theoretical and hardware picture in place, it is time for hands-on performance diagnosis: next chapter, [22 Production Trace Walkthroughs: Reading FA3, FlashMLA & KDA Like an Expert](22-reading-production-traces.md), dissects four live H100 / RTX 6000D LLM kernel timelines—translating colored slices and gray gaps into concrete optimization hypotheses.
