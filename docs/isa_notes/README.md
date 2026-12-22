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

## Where instruction forms live

Import `Control`, `Instruction` and the relocation helpers from `aiket.isa`.
[common.py](../../aiket/isa/common.py) implements the shared 128-bit word,
predicate effects, control flow and copy waits. [opcodes.py](../../aiket/isa/opcodes.py)
combines the instruction families used for matching, automatic sites, range
counts and hazard analysis. Each consumer retains its own qualification rules.

| Scope in AIKET | Examples | Definition |
| --- | --- | --- |
| Both targets | `HMMA`, `UTMALDG`, `USETMAXREG`, `BRA`, `CS2R` | [Shared families](../../aiket/isa/opcodes.py) |
| SM90 | `ULDC`, `HGMMA`, `QGMMA`, `WARPGROUP`, including `gsb0` commit and wait semantics | [sm90.py](../../aiket/isa/sm90.py) |
| SM120 | `LDCU`, `QMMA`, `OMMA`, `MXQMMA`, additional uniform instructions | [sm120.py](../../aiket/isa/sm120.py) |

Compare the operand forms and encoding fields in the
[SM90](https://github.com/fan1997/Agentic-SASS/blob/main/third_party/denvdis/data12/sm90_1.txt)
and [SM120](https://github.com/fan1997/Agentic-SASS/blob/main/third_party/denvdis/data12/sm120_1.txt)
machine descriptions from [denvdis](https://github.com/fan1997/Agentic-SASS/blob/main/third_party/denvdis/README.md).
For example, both describe two `ELECT` forms. The [probe encoder](../../aiket/isa/emit.py)
selects `~URZ` on SM90 and `PT` on SM120. The destination predicate occupies
bits 83..81 in both. Machine descriptions help identify forms. AIKET still
qualifies register effects and probe timing separately on each target.

See [Generating SASS fields and register effects](../DENVDIS_PLAN.md)
to regenerate the shipped tables or compare inferred reads and writes
with a native life listing.

## Cross-Generation Quick Matrix

| Dimension | SM90 / SM90a (Hopper) | SM120 (Blackwell) | Code Anchor |
| --- | --- | --- | --- |
| **Control region (bits 105..127)** | 20 encoded bits including reuse/mark, 3 reserved | Same positions | [Instruction and Control](../../aiket/isa/common.py) |
| **Uniform constant load** | `ULDC` (`0x7AB9`, `(off >> 2) << 40`) | `LDCU` (`0x77AC`, `(off >> 2) << 39`, `0xFF << 24`) | [aiket/isa/emit.py](../../aiket/isa/emit.py) (`encode_uldc_u32`, `encode_uldc_u64`) |
| **Zero uniform register (`URZ`)** | `0x3F` (`UR0..UR62` addressable) | `0xFF` (AIKET accepts `UR0..UR79`) | [ArchSpec](../../aiket/isa/arch.py) and [check_ur](../../aiket/isa/emit.py) |
| **`ELECT` base encoding** | `lo=...3F3F782F`, `hi=0x08000100 \| (P << 17)` | `lo=...00FF782F`, `hi=0x03800000 \| (P << 17)` | [aiket/isa/emit.py](../../aiket/isa/emit.py) (`encode_elect`) |
| **`c[0x0]` grid/block dim offsets** | `blockDim` `0x00..0x08`, `gridDim` `0x0C..0x14` | `blockDim` `0x360..0x368`, `gridDim` `0x370..0x378` | [ArchSpec.c0_dim_offsets](../../aiket/isa/arch.py) (block XYZ and grid XY) |
| **Reserved tail GPRs** | Top 2 registers (`guaranteed_cap - 2`) | Top 2 registers (`guaranteed_cap - 2`, verified on `regs=238, 255`) | [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py) (`usable_gpr_cap`) |
| **UR-addressed `STG.E [RZ.U32+UR]`** | Native, zero extra GPRs | Native on silicon (no `desc[]` required) | [aiket/isa/emit.py](../../aiket/isa/emit.py) (`encode_stg_ur`) |
| **Uniform load barrier arming hazard** | `ULDC` (`stall=1`) + immediate `wait_mask` safe | **`LDCU` (`stall=1`) + immediate `wait_mask` races (`ILLEGAL_ADDRESS`)**; require `>= 6` cycles before `wait_mask` | [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py) (`build_init_words`) |
| **Tensor MMA pipeline** | Async warpgroup `HGMMA`/`QGMMA` (`gsb0` + `WARPGROUP`) | Warp-level `QMMA.SF` / `HMMA` (ordinary scoreboards) | [aiket/isa/hazards.py](../../aiket/isa/hazards.py) (`pending_tensor_holds`, `pending_register_holds`) |
| **Extra ELF scalar attributes** | `0x66`, `0x6B` (CUDA 13.1) | `+0x4A` (`EIATTR_VRC_CTA_INIT_COUNT`); `.nv.capmerc.*` coexists | [aiket/isa/elf.py](../../aiket/isa/elf.py) (`Cubin.replace_text`) |

## Entry Standard

Every hardware or toolchain note in an `<arch>.md` file should explicitly state:

1. **Affected scope** — exact SM target(s), CUDA toolkit / driver version, and whether the issue is static (`nvdisasm`) or silicon-only (runtime fault / corruption).
2. **Symptom & minimal trigger** — what fails if the constraint is violated.
3. **Root cause & verification evidence** — distinguish `nvdisasm` round-trip verification from live GPU execution.
4. **Code invariant** — exact module and function enforcing the rule.
5. **Regression test anchor** — unit test in `tests/` that guards against regressions.

## Checklist for Adding a New SM Generation (`sm<N>.md`)

1. Verify ELF `e_flags` / ABI version decoding in [aiket/isa/elf.py](../../aiket/isa/elf.py) and inspect all `.nv.info.<kernel>` `EIATTR_*` kinds on real production cubins.
2. Round-trip every emitter word in [aiket/isa/emit.py](../../aiket/isa/emit.py) and branch/control relocator in [aiket/isa/common.py](../../aiket/isa/common.py) through `nvdisasm -b SM<N> -c`.
3. Compile a minimal `blockDim`/`gridDim` probe with `nvcc -arch=sm_<N>` to verify `c[0x0]` offsets.
4. Confirm hardware-reserved tail GPR count and maximum UR index on high-register production cubins, plus `nvdisasm --print-life-ranges` behavior.
5. Validate live silicon execution (isolated `INIT`, `STG`, `LDCU`/uniform-load barrier timing, 3D grid indexing, 7/7 predicate save/restore, and ring-buffer wrap) before enabling `arch` in [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py).
6. Add `docs/isa_notes/sm<N>.md`, update the quick matrix above, and add unit tests in [tests/isa/test_encoding.py](../../tests/isa/test_encoding.py).
