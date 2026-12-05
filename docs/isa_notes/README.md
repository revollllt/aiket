# Architecture & ISA Notes

Per-generation hardware, SASS encoding, ABI, microarchitecture hazard, and
toolchain-boundary notes verified for AIKET's binary splicing backend.

Each GPU generation has its own document so architecture-specific invariants
remain isolated, auditable, and easy to extend when bringing up future targets
(e.g., SM100, SM103):

- [SM90 / SM90a (Hopper — H100, H20)](sm90.md)
- [SM120 (Blackwell — RTX 6000D)](sm120.md)

> **Scope boundary:** These files record **verified hardware and toolchain
> invariants** enforced by `aiket` code and regression tests. Raw traces and
> experiment journals remain outside this repository.

## Cross-Generation Quick Matrix

| Dimension | SM90 / SM90a (Hopper) | SM120 (Blackwell) | Code Anchor |
| --- | --- | --- | --- |
| **Control word (OPEX, bits 105..125)** | 21-bit (`stall`, `!yield`, `wb`, `rb`, `wait_mask`, `reuse`) | Identical | [aiket/isa/sm90.py](../../aiket/isa/sm90.py) (`Control`) |
| **Uniform constant load** | `ULDC` (`0x7AB9`, `(off >> 2) << 40`) | `LDCU` (`0x77AC`, `(off >> 2) << 39`, `0xFF << 24`) | [aiket/isa/emit.py](../../aiket/isa/emit.py) (`encode_uldc_u32`, `encode_uldc_u64`) |
| **Zero uniform register (`URZ`)** | `0x3F` (`UR0..UR62` addressable) | `0xFF` (`UR0..UR254` encodable; `UR63+` observed in ptxas) | [aiket/isa/emit.py](../../aiket/isa/emit.py) (`check_ur`, `encode_uiadd3_*`, `encode_elect`) |
| **`ELECT` base encoding** | `lo=...3F3F782F`, `hi=0x08000100 \| (P << 17)` | `lo=...00FF782F`, `hi=0x03800000 \| (P << 17)` | [aiket/isa/emit.py](../../aiket/isa/emit.py) (`encode_elect`) |
| **`c[0x0]` grid/block dim offsets** | `blockDim`: `0x00..0x08`, `gridDim`: `0x0C..0x14` | `blockDim`: `0x360..0x368`, `gridDim`: `0x370..0x378` | [aiket/standalone.py](../../aiket/standalone.py) (`C0_DIM_OFFSETS`) |
| **Reserved tail GPRs** | Top 2 registers (`guaranteed_cap - 2`) | Top 2 registers (`guaranteed_cap - 2`, verified on `regs=238, 255`) | [aiket/standalone.py](../../aiket/standalone.py) (`_usable_gpr_cap`) |
| **UR-addressed `STG.E [RZ.U32+UR]`** | Native, zero extra GPRs | Native on silicon (no `desc[]` required) | [aiket/isa/emit.py](../../aiket/isa/emit.py) (`encode_stg_ur`) |
| **Uniform load barrier arming hazard** | `ULDC` (`stall=1`) + immediate `wait_mask` safe | **`LDCU` (`stall=1`) + immediate `wait_mask` races (`ILLEGAL_ADDRESS`)**; require `>= 6` cycles before `wait_mask` | [aiket/standalone.py](../../aiket/standalone.py) (`_build_init_words`) |
| **Tensor MMA pipeline** | Async warpgroup `HGMMA`/`QGMMA` (`gsb0` + `WARPGROUP`) | Warp-level `QMMA.SF` / `HMMA` (ordinary scoreboards) | [aiket/hazards.py](../../aiket/hazards.py) (`pending_tensor_holds`, `pending_register_holds`) |
| **Extra ELF scalar attributes** | `0x66`, `0x6B` (CUDA 13.1) | `+0x4A` (`EIATTR_VRC_CTA_INIT_COUNT`); `.nv.capmerc.*` coexists | [aiket/elf.py](../../aiket/elf.py) (`Cubin.replace_text`) |

## Entry Standard

Every hardware or toolchain note in an `<arch>.md` file should explicitly state:

1. **Affected scope** — exact SM target(s), CUDA toolkit / driver version, and whether the issue is static (`nvdisasm`) or silicon-only (runtime fault / corruption).
2. **Symptom & minimal trigger** — what fails if the constraint is violated.
3. **Root cause & verification evidence** — distinguish `nvdisasm` round-trip verification from live GPU execution.
4. **Code invariant** — exact module and function enforcing the rule.
5. **Regression test anchor** — unit test in `tests/` that guards against regressions.

## Checklist for Adding a New SM Generation (`sm<N>.md`)

1. Verify ELF `e_flags` / ABI version decoding in [aiket/elf.py](../../aiket/elf.py) and inspect all `.nv.info.<kernel>` `EIATTR_*` kinds on real production cubins.
2. Round-trip every emitter word in [aiket/isa/emit.py](../../aiket/isa/emit.py) and branch/control relocator in [aiket/isa/sm90.py](../../aiket/isa/sm90.py) through `nvdisasm -b SM<N> -c`.
3. Compile a minimal `blockDim`/`gridDim` probe with `nvcc -arch=sm_<N>` to verify `c[0x0]` offsets.
4. Confirm hardware-reserved tail GPR count and maximum UR index on high-register production cubins, plus `nvdisasm --print-life-ranges` behavior.
5. Validate live silicon execution (isolated `INIT`, `STG`, `LDCU`/uniform-load barrier timing, 3D grid indexing, 7/7 predicate save/restore, and ring-buffer wrap) before enabling `arch` in [aiket/standalone.py](../../aiket/standalone.py).
6. Add `docs/isa_notes/sm<N>.md`, update the quick matrix above, and add unit tests in [tests/test_standalone.py](../../tests/test_standalone.py).
