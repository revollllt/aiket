# 12 Hopper (SM90) vs. Blackwell (SM120) & Extending AIKET

> Language: **English** | [中文](12-sm90-vs-sm120-and-extending.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand how `aiket/isa/` isolates SM90 (Hopper) and SM120 (Blackwell) hardware differences in minimal code, examine two subtle microarchitectural pitfalls discovered on real RTX 6000D and H100 silicon, and follow the minimal engineering checklist for adding future architectures (such as SM100 B200/B300).
> **Source**: [aiket/isa/arch.py](../../aiket/isa/arch.py), [aiket/isa/emit.py](../../aiket/isa/emit.py), [aiket/isa/sm90.py](../../aiket/isa/sm90.py), [docs/isa_notes/sm90.md](../isa_notes/sm90.md), [docs/isa_notes/sm120.md](../isa_notes/sm120.md)

---

## 12.1 Why Centralize Architecture Differences in `ArchSpec`?

Think of SM90 and SM120 as two consecutive engine generations from the same automaker: over 80% of the fasteners match (OPEX control-word layout, most arithmetic/memory/branch encodings), while a handful of critical interfaces shifted—such as dipstick length, fuel-port offset, and ignition timing.

Scattering `if arch >= 120:` checks across the splicer, encoder, and line parser invites subtle bugs whenever one site is missed (for instance, rejecting SM120's `UR64` as out of range in the line parser, or accidentally encoding `0x3F` as zero register `URZ` inside `UIADD3`).

AIKET consolidates every silicon-verified architecture difference into one 40-line immutable dataclass `ArchSpec` (see [aiket/isa/arch.py](../../aiket/isa/arch.py)):

```python
@dataclass(frozen=True)
class ArchSpec:
    arch: int
    c0_dim_offsets: tuple[int, int, int, int, int]  # blockDim.xyz, gridDim.xy
    max_encodable_ur: int
    urz_encoding: int
    use_ldcu: bool
    elect_uses_sm120_encoding: bool
    dim_load_stall: int
    pointer_load_stall: int
    stg_wait_stall: int
    nvdisasm_ugpr_life_cap: int | None
    max_scratch_ur: int
```

The entire codebase calls `spec = arch_spec(image.arch)` once to obtain every hardware boundary, and immediately raises `ValueError('Unsupported architecture: sm_100')` for unverified architectures rather than guessing.

---

## 12.2 SM90 vs. SM120 Core Differences

All seven differences below are verified on live H100 / H20 (SM90) and RTX 6000D (SM120) silicon (full hexadecimal bitfields and reproducers live in [docs/isa_notes/sm90.md](../isa_notes/sm90.md) and [docs/isa_notes/sm120.md](../isa_notes/sm120.md)):

| Dimension | Hopper (`SM90`) | Blackwell (`SM120`) | Consequence If Wrong |
| :--- | :--- | :--- | :--- |
| **Constant-bank grid dimension offsets (`c[0x0]`)** | `0x00, 0x04, 0x08, 0x0C, 0x10` | `0x360, 0x364, 0x368, 0x370, 0x374` | `INIT` computes corrupt `warp_index`, causing warps to collide or crash out of bounds |
| **Uniform constant load opcode** | `ULDC` (`0x7AB9`, offset `>> 2 << 40`) | `LDCU` (`0x77AC`, offset `>> 2 << 39`) | Emitting `ULDC` on SM120 fails decoding immediately (`Unrecognized operation`) |
| **Uniform zero register `URZ` encoding** | `0x3F` (63) | `0xFF` (255) | Reusing `0x3F` on SM120 decodes as `UR63`, adding garbage into buffer pointers |
| **`ELECT` instruction encoding** | SM90 encoding | `lo = 0x00FF782F`, `hi = 0x03800000 \| (pred << 17)` | Election breaks and multiple lanes overwrite the same record slot |
| **Encodable UR vs. safe scratch UR** | `max_encodable_ur = 62`, `max_scratch_ur = 62` | `max_encodable_ur = 254`, `max_scratch_ur = 62` | Must distinguish user `--payload UR100` (readable) from splicer scratch allocation (capped at `<= 62` due to `nvdisasm` UGPR liveness table cap) |
| **`LDCU` write-barrier arming latency** | `dim_load_stall = 1`, `pointer_load_stall = 1` | `dim_load_stall = 2`, `pointer_load_stall = 6` | Setting `stall = 1` after `LDCU` on SM120 lets the next `wait_mask` miss the barrier, reading a stale `trace_buf` pointer (`ILLEGAL_ADDRESS`) |
| **`STG` read-barrier vs. Uniform pipe hazard** | `stg_wait_stall = 4` | `stg_wait_stall = 4` | Putting `UIADD3.64` 1 cycle after `STG.E` silently corrupts ~1% of warps (reproduced on both SM90 and SM120; eliminated with `stall = 4`) |

---

## 12.3 Two Subtle Microarchitectural Pitfalls Found on Silicon

Neither of these shows up when reading disassembly alone—both only surface under tens of thousands of warps on live GPUs:

### Pitfall 1: Barrier Arming Latency on SM120 `LDCU` and `STG`

Intuitively, if instruction 1 sets `write_barrier = SB0` and instruction 2 immediately sets `wait_mask = (1 << 0)`, hardware should stall instruction 2 until instruction 1 finishes. On live SM120 silicon (RTX 6000D), however, when `LDCU.64` (loading the `trace_buf` base pointer) uses `stall = 1`, the immediately following `UIMAD.WIDE.U32`'s `wait_mask` misses the barrier because the barrier state has not yet finished arming at issue!

Isolated silicon experiments showed that spacing `LDCU.64` from its first `wait_mask` consumer by `>= 6` stall cycles (matching `ptxas`-generated SM120 code) drops failures from 100% to `0 / 5`. Likewise, setting `stg_wait_stall = 4` before `UIADD3.64` following `STG.E` reduced silent overwrites across 62,400 warps from `640` to `0`.

### Pitfall 2: `nvdisasm --print-life-ranges` Crashes on `regs=255`

On production Triton kernels that max out the hardware register limit at `255` GPRs (such as Kimi KDA in Chapter 13), CUDA 13.0/13.2's `nvdisasm --print-life-ranges` aborts with `Invalid register count : '255'`.

AIKET takes a pragmatic approach: its static decoder ([aiket/operands.py](../../aiket/operands.py)) parses clean disassembly directly first and only raises `UnsupportedStaticDecodeError` to fall back to `--print-life-ranges` on rare unmodeled opcodes. By adding common SM120 instructions absent from SM90 (`MOV.64`, `UMOV.64`, `IADD.64`, `I2FP`, `LDSM.16.M88`, `STSM.16.M88`) to the static decoder, **255-GPR Triton kernels splice cleanly with zero fallback**.

---

## 12.4 Minimal Checklist for Adding a New Architecture (e.g., SM100 B200/B300)

AIKET follows `AGENTS.md`: **only add a new architecture to product code once verified against real hardware and toolchains**—never commit speculative placeholder specs. When bringing up a new architecture such as SM100, follow these five steps:

1. **Collect minimal probe samples (5 minutes)**: Compile a 10-line global-store kernel with `nvcc -arch=sm_100a -cubin` and inspect `nvdisasm -b SM100 -c -hex` for four facts: `blockDim`/`gridDim` `c[0x0]` offsets, uniform constant load (`ULDC` vs. `LDCU`), `URZ` encoding, and any encoding changes in `ELECT` or `STG.E [RZ.U32+UR]`.
2. **Register a new `ArchSpec` in [aiket/isa/arch.py](../../aiket/isa/arch.py)**: Record the verified offsets, register bounds, and stall counts, and add the arch to `SUPPORTED_ARCHS`.
3. **Add incremental encoding and static decoding**: Branch strictly on `ArchSpec` fields in [aiket/isa/emit.py](../../aiket/isa/emit.py) and [aiket/operands.py](../../aiket/operands.py).
4. **Lock down offline disassembly and CPU unit tests**: Add bit-level encoding and `nvdisasm` round-trip assertions in [tests/test_isa.py](../../tests/test_isa.py) and [tests/test_standalone.py](../../tests/test_standalone.py).
5. **Run live silicon verification and document findings**: Verify `examples/mla_decode/` (`max_abs_err`, `Unmatched = 0`, `STG`/`LDCU` barrier stress tests) on hardware, then archive the verified notes in `docs/isa_notes/sm100.md`.

---

## Summary & Next Chapter

This chapter showed how 40 lines of `ArchSpec` isolate all seven SM90/SM120 differences cleanly and explained two real silicon microarchitecture pitfalls.

With all core mechanics in place, [Chapter 13: Reading Production Traces: FA3, FlashMLA & KDA](13-reading-production-traces.md) walks through real H100 and SM120 timelines so you can practice spotting bottlenecks straight off the trace.
