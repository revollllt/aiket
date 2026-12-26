# 14 Standalone Zero-Atomic, Runtime-Free Probes: `INIT`, `RECORD`, `SYNC`, Cold `EXIT`, and the Ring Buffer

> Language: **English** | [中文](14-standalone-probes-and-ring.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Master the per-warp slab binary buffer layout and `UR` global cursor allocation policy in AIKET's Standalone mode; dissect instruction-by-instruction the `INIT`, `RECORD` (standard / 64-bit coalesced / zero-payload elided / predicate-borrowed), inline 16-byte `SYNC`, unconditional and cold-stub deduplicated `EXIT` probes, and the branchless 3-instruction `ring` overflow mechanism.
>
> **Source**: [aiket/timeline/trace_format.py](../../aiket/timeline/trace_format.py), [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)

---

## 14.1 The Secret Behind Zero Atomics, Zero Persistent GPRs, and a 7-Instruction Floor

Traditional GPU kernel tracers—including early shared-buffer designs—funnel events from every warp into a single global array, forcing every probe to issue an `ATOMG.ADD` to claim a global index. When thousands of warps hammer the same cache line simultaneously, thousands of cycles of serialization pile up and completely distort the microsecond-scale kernel you set out to measure.

AIKET Standalone eliminates this bottleneck with a minimalist design:
1. **Per-warp slabs**. Each global warp (`global_tid >> 5`) receives an exclusive slice of memory. Standalone requires a positive multiple of 32 threads per CTA so warps from adjacent CTAs have distinct slab indices. [Launch-dimension validation](../../aiket/timeline/scan.py#L69)
2. **Two Resident Even Uniform-Register Pairs (`0` Persistent GPRs)**: Two even uniform-register pairs **`ur_cursor_pair`** and **`ur_base_pair`** that are **completely untouched** by the original kernel hold the current warp's write cursor and slab base address—because all 32 lanes in a warp share one UR file, zero GPRs are occupied across the kernel lifetime;
3. **Single-writer stores**. `ELECT` picks one active lane to store the packed clock and site ID. A warp advances its cursor by 8 bytes for a record or 16 bytes for a sync anchor. A payload-free `stop` probe uses seven instructions, including the bounds check.

---

## 14.2 Per-Warp Slab Memory Layout and `tag` Bit Packing

Each warp's slab has a 32-byte header, `capacity` 8-byte event slots, and any padding required by the overflow mode. The logical limit `L` is `32 + 8 * capacity`. [Trace format](../../aiket/timeline/trace_format.py)

```text
slab base for warp_id = trace_buf + warp_id * slab_bytes
  ┌─────────────────────────────────────────────────────────────────────┐
  │ +0x00 .. +0x07 : entry_globaltimer (uint64, ns)   ← written by INIT │
  │ +0x08 .. +0x0B : entry_sm_clock    (uint32, cyc)  ← written by INIT │
  │ +0x0C .. +0x0F : virtual_smid      (uint32)       ← written by INIT │
  │ +0x10 .. +0x17 : exit_globaltimer  (uint64, ns)   ← written by EXIT │
  │ +0x18 .. +0x1B : exit_sm_clock     (uint32, cyc)  ← written by EXIT │
  │ +0x1C .. +0x1F : ring_head_offset  (uint32, ring mode only; else 0) │
  ├─────────────────────────────────────────────────────────────────────┤
  │ +0x20 .. +0x27 : Record[0] = (tag: u32, payload: u32)               │
  │ +0x28 .. +0x2F : Record[1] = (tag: u32, payload: u32)               │
  │ ...                                                                 │
  │ +0x20 + 8*(C-1): Record[C-1]                                        │
  │ Trailing padding for the sink or a SYNC continuation                │
  └─────────────────────────────────────────────────────────────────────┘
```

| Overflow mode | Without `SYNC` sites | With `SYNC` sites |
| --- | ---: | ---: |
| `stop` | `L + 8` | `L + 24` |
| `ring` | `L` | `L + 8` |

The physical slab size is the `INIT` stride and must be less than `2^31` bytes. When loading a pre-spliced cubin directly, set `AIKET_SLAB_BYTES` to the report's `warp_slab_bytes`.

How does the first 32-bit word `tag` of each event slot carry both a timestamp and a site identifier? Through compact bit packing with `SITE_ID_BITS = 6`:

```text
  bit 31 ................................. 6 | bit 5 .......... 0
  +------------------------------------------+--------------------+
  |      (sm_clock32 << 6) & 0xFFFFFFFF      | site_id (1 .. 63)  |
  +------------------------------------------+--------------------+
```

- **`site_id == 0` Is Reserved as the Empty-Slot Sentinel**: The host zero-fills `trace_buf` before launch, so whenever the decoder encounters `tag == 0` it knows the slot was never written. Consequently, a single kernel supports up to `MAX_STANDALONE_SITES = 63` distinct sites (1-based `1..63`);
- **26-Bit Timestamp Wrap and Unwrapping Boundary**: `sm_clock32 << 6` retains the low **26 bits** of `SR_CLOCKLO` (`2^26 = 67,108,864` cycles, roughly **44.7 ms** per wrap at 1.5 GHz). The decoder anchors on the 32-bit `entry_sm_clock` in the header and advances monotonically using 26-bit unsigned modular differences—as long as the gap between consecutive records or anchors is strictly less than one full wrap (`< 2^26` cycles), the timeline is uniquely recoverable (if two adjacent records span a full wrap or more, the wrap count itself becomes ambiguous, in which case inline `SYNC` anchors should be inserted to re-lock the 32-bit phase; see [Chapter 19](19-sm-clock-calibration-and-wrap.md));
- **Inline `SYNC` anchor**. An anchor refreshes the `(globaltimer64, sm_clock32)` calibration and occupies 16 contiguous bytes. [Sync probe builder](../../aiket/instrumentation/probes.py#L270)
  - `+0x00`: `(sm_clock32 << 6) | site_id` (non-zero tag identifying this as a sync site)
  - `+0x04`: `globaltimer_lo` (low 32 bits)
  - `+0x08`: `sm_clock32` (full 32-bit SM cycle counter)
  - `+0x0C`: `globaltimer_hi` (high 32 bits)

---

## 14.3 Global Uniform Register Selection

Because `ur_base_pair` and `ur_cursor_pair` must survive the entire kernel without being clobbered by workload instructions, [aiket/instrumentation/scratch.py](../../aiket/instrumentation/scratch.py#L21) enforces a strict UR selection hierarchy:

1. **Two Persistent Even Pairs**: Scans `0, 2, 4, ..., max_scratch_ur - 2` (capped at `62`) for two even pairs that **never appear anywhere** in the original kernel (`not in used_registers`)—assigning the lower pair to `ur_cursor_pair` and the next-lower pair to `ur_base_pair` (failing closed if fewer than 2 pairs exist);
2. **One-Shot `INIT` Scratch `ur_init_tmp`**: Needed only during `INIT` and discarded afterward, so it searches downward from the top: first preferring a globally unused UR, and falling back to any UR that is **not live at kernel entry `PC 0x0`**;
3. **Bounds checks**. For plans with record sites, [`allocate_warp_slab()`](../../aiket/instrumentation/scratch.py#L63) reserves an unused UR and one of `UP0..UP6` in both `stop` and `ring` modes. The offset can reuse the `INIT` temporary only when neither the kernel nor a payload uses it.

---

## 14.4 Instruction-by-Instruction Dissection of the Four Probes

### 1. `INIT` Entry Probe ([`build_init_words`](../../aiket/instrumentation/probes.py#L82))

`INIT` is prepended before original `PC 0x0` and executes once when each warp enters the kernel (loop back-edges skip `INIT` via `branch_entry_map[0]`). It performs three jobs:
1. **Compute 3D `global_tid` via Horner's Scheme** (`((((ctaid.z * gridDim.y + ctaid.y) * gridDim.x + ctaid.x) * blockDim.z + tid.z) * blockDim.y + tid.y) * blockDim.x + tid.x`), then `SHF.R.U32.HI >> 5` to obtain `global_warp_id`;
   - **1D CTA Fast Path (`init_1d_cta`)**: If the cubin's `.nv.info` declares `EIATTR_REQNTID` with `blockDim.y == 1` and `blockDim.z == 1`, AIKET skips both the `tid.z` and `tid.y` multiply-add rounds, **saving 6 instructions immediately**!
2. **Compute `ur_base_pair` and `ur_cursor_pair`**: `R2UR` moves `warp_id` into `ur_tmp`, `ULDC.64`/`LDCU.64` loads the appended `trace_buf` parameter, `UIMAD.WIDE.U32` computes the 64-bit `ur_base = trace_buf + warp_id * slab_bytes` in a single instruction, and `UIADD3.64` adds `32` to produce `ur_cursor`;
3. **Write the 16-Byte Entry Anchor and Retire**: `ELECT` → `CS2R` (`globaltimer64`) → `CS2R.32` (`sm_clock`) → `S2R` (`SR_VIRTUALSMID`) → store `+0x00` (64-bit) and `+0x08..+0x0C` (if `r_acc, r_tmp` happen to form a contiguous even pair, they are coalesced into a single `STG.E.64` to save 1 instruction!) → a final `NOP` with `wait_mask = 1 << sb_stg` guarantees all `STG` source operands have been captured before handing control to the original kernel!

### 2. `RECORD` Hot-Path Event Probe

The minimal Variant A schedule applies to every `stop` probe without a payload, whatever the other sites record. [Record probe builder](../../aiket/instrumentation/probes.py#L214)

```text
  ELECT p_guard                                          2N
  CS2R.32 r_clk, SR_CLOCKLO                               6N
  LEA r_clk, r_clk, site_id, 6                            1N
  UIADD3 URtmp, URcursor_lo, -URbase_lo, URZ               5N
  @p_guard STG.E [RZ.U32 + URcursor], r_clk                4N, read_barrier = sb_slot
  UISETP.GE.U32.AND UPtmp, UPT, URtmp, L, UPT             13Y, wait_mask = 1 << sb_slot
  @!UPtmp UIADD3.64 URcursor, URcursor, 8, URZ             6N
```

The buffer starts zeroed, each retained slot is written once, and the decoder only needs the tag word in the sink. This lets `elide_zero_payload` omit the payload store of each such probe. A probe with a payload in the same plan still writes it. `ring` mode reuses slots, so every probe there writes both words. `elided_zero_payload_sites` in `patched.json` counts the probes that store once.

Other record paths handle payloads and predicate preservation.

- **Scalar GPR payload**. A separate `STG.E.32` writes the payload at `URcursor + 4`.
- **Even-Pair Coalesced Store (`coalesced = True`)**: When a site captures an odd-numbered GPR payload (e.g., `R15`) whose adjacent even partner `R14` is free (or captures a `UR` payload with a free even pair `r_clk:r_clk+1`), AIKET places `r_clk` in even register `R14` and merges the two 32-bit stores into a single **`STG.E.64 [URcursor + 0], R14`**!
- **Zero-Extra-GPR Reuse for `UR` Payloads**: On the non-coalesced path, AIKET emits `STG.E.32` for `r_clk` (`tag`), attaches `wait_mask = 1 << sb_slot` to the immediately following `MOV r_clk, URpayload` (waiting until the prior `STG` has captured `r_clk` before overwriting `r_clk` in place!), and then emits `STG.E.32 [URcursor + 4], r_clk`—still requiring only **1 free GPR** throughout!
- **Predicate Borrowing When All 7 Predicates Are Live (`r_save_pred`)**: Wraps the probe with `SEL r_save_pred, RZ, 0x1, !p_guard` at entry and `ISETP.NE.AND p_guard, PT, r_save_pred, RZ, PT` at exit (see Chapter 12).
- **Store retirement**. In `stop` mode, the unpredicated `UISETP` waits for store operand capture even after the cursor reaches the sink. The predicated increment carries no wait. In `ring` mode, the unconditional increment carries the final store wait before the wrap check.

### 3. `SYNC` Cycle Calibration Anchor Probe

An inline `phase='sync'` probe reads `globaltimer64` and `sm_clock32`, packs the tag, and issues four `STG.E.32` stores across 16 bytes. In `stop` mode it uses the same bounds check and advances by 16 bytes when the starting cursor is below `L`. The probe uses 11 instructions, or 13 when it saves and restores a predicate. [Sync probe builder](../../aiket/instrumentation/probes.py#L270)

### 4. `EXIT` Anchor and Cold-Stub Deduplication ([Exit handling](../../aiket/instrumentation/relocation.py#L175))

Real GPU kernels rarely have only a single unconditional `EXIT` at the end—they are peppered with **conditional early exits** (such as bounds checks `@!P0 EXIT`). Inlining 5–8 exit-anchor instructions right before every `@!P0 EXIT` would force active warps that **do not exit** to waste `CS2R` + `STG` every time they fall through!

AIKET's solution reads like a compiler backend textbook:
- **Unconditional `EXIT`**: Inlines `build_exit_anchor_words()` directly before `EXIT` and ORs `1 << sb_slot` into the original `EXIT` instruction's OPEX `wait_mask`;
- **Conditional `@[!]P EXIT`**: **Rewrites the instruction in place to `@[!]P BRA cold_stub`** (preserving the original `EXIT`'s control word `stall`/`wait_mask`!) and moves the exit anchor plus the real unconditional `EXIT` into a cold code region appended at the end of `.text`. Active fall-through warps therefore incur **zero extra exit-anchor overhead**!
- **Greedy Compatibility Grouping & Machine-Word Deduplication**: Multiple conditional `EXIT` sites with matching `reclaimed` flags are merged into the same group whenever taking the **minimum available GPR quota**, **union of `unavailable` sets**, and **union of occupied scoreboard slots** still admits a shared `(gt_pair, clk, pred, sb_slot)` from `try_exit_resources()`; generated cold stubs are then deduplicated by their exact machine-word sequence, and the report's `deduplicated_cold_exit_stubs` equals the number of conditional `EXIT` sites minus the number of unique cold stubs.

---

## 14.5 Bounded `stop` and Branchless `ring`

In the default `stop` mode, a probe retains an event if its starting cursor is below `L`. A `SYNC` starting in slot `capacity - 1` uses the first padding slot for its continuation and leaves the cursor at `L + 8`. In every other full-slab case the cursor reaches `L`. Later events overwrite the same sink, and the cursor stays there. The three padding slots in a plan with `SYNC` cover one retained continuation and a two-slot sink.

The decoder scans event starts within the logical capacity and reads the continuation of a retained `SYNC` when needed. A nonzero tag at the sink signals a dropped event. An exact fill, including a retained straddling `SYNC` with an empty sink, has no overflow. For legacy slabs without sink padding, reaching capacity or encountering a truncated final-slot `SYNC` still counts as overflow.

For very long or unbounded loops, enabling **`--overflow-mode ring`** turns each warp's record region into a **branchless device-side ring buffer** (guaranteed never to overrun into an adjacent warp's slab):

1. **Three branchless wrap instructions** follow the stores and increment. [Ring wrap builder](../../aiket/instrumentation/probes.py#L22)
   ```text
   1. UIADD3            ur_ring_tmp, ur_cursor_lo, -ur_base_lo, URZ   # offset = cursor - base
   2. UISETP.GE.U32.AND up_ring_tmp, UPT, ur_ring_tmp, ring_limit, UPT # offset >= 32 + 8*C ?
   3. @up_ring_tmp UIADD3.64 ur_cursor, ur_base, 32, URZ              # if full, branchlessly reset cursor to +0x20!
   ```
2. **`SYNC` guard slot**. The extra 8 bytes let a `SYNC` start in the last slot and finish within its slab. When a ring mixes both widths, a one-slot record can overwrite only the first half of an older `SYNC` after wrapping. The decoder can then read the leftover continuation as a tag. Use `ring` for one-slot records and `stop` for plans with inline anchors.
3. **`EXIT` Writes `ring_head_offset`**: The exit anchor emits 3 extra instructions (`UIADD3` to compute the offset → `MOV` into `r_clk` → `STG.E.32` into header `+0x1C`). Reading `+0x1C`, the host decoder unwinds the pure 1-slot circular array in two segments starting from the oldest slot back into chronological order (see [Chapter 20](20-compact-binary-pftrace-and-merge.md)).

---

## 14.6 Hands-On Lab (CPU Only)

> Prerequisites: Run from the repository root with Python `>= 3.10`.

Invoke the probe constructors in `aiket/instrumentation/probes.py` directly across 5 representative configurations to inspect instruction counts, `Control.wait_mask` / `read_barrier` placement, and full `INIT` / `EXIT` lengths:

```python
from aiket.isa import Control
from aiket.instrumentation.probes import (
    build_exit_anchor_words,
    build_init_words,
    build_record_words,
    build_sync_anchor_words,
)

def summarize(name: str, words: list[int]) -> None:
    ops = [f"0x{w & 0xFFF:03x}" for w in words]
    waits = [f"0x{Control.from_word(w).wait_mask:02x}" for w in words]
    rbs = [Control.from_word(w).read_barrier for w in words]
    print(f"{name:24s} | n={len(words):2d} | ops={ops}")
    print(f"{'':24s} |       wait_masks={waits} | read_barriers={rbs}")

stop_clamp = (6, 62, 6, 544)
summarize("RECORD elide_zero",   build_record_words(1, 4, 5, 255, 2, 0, elide_zero_payload=True, stop_clamp=stop_clamp))
summarize("RECORD coalesced",    build_record_words(2, 4, 6, 7,   2, 0, coalesced=True, stop_clamp=stop_clamp))
summarize("RECORD pred_borrow",  build_record_words(3, 4, 5, 255, 2, 0, elide_zero_payload=True,
                                                    r_save_pred=8, stop_clamp=stop_clamp))
summarize("RECORD ring_wrap",    build_record_words(4, 4, 5, 255, 2, 0, elide_zero_payload=False, ring_wrap=(6, 10, 3, 544)))
summarize("SYNC 16-byte",        build_sync_anchor_words(5, 4, 8, 10, 11, 2, 1, stop_clamp=stop_clamp))

init_3d = build_init_words(0x160, 568, 6, 4, 8, 0, 2, 3, 0, init_1d_cta=False)
init_1d = build_init_words(0x160, 568, 6, 4, 8, 0, 2, 3, 0, init_1d_cta=True)
exit_stop = build_exit_anchor_words(6, 0, 2, 0, 1, ring_head=None)
exit_ring = build_exit_anchor_words(6, 0, 2, 0, 1, ring_head=(4, 10))
print(f"INIT 3D={len(init_3d)} insns, INIT 1D={len(init_1d)} insns (saved {len(init_3d) - len(init_1d)})")
print(f"EXIT stop={len(exit_stop)} insns, EXIT ring={len(exit_ring)} insns")
```

Expected output:

```text
RECORD elide_zero        | n= 7 | ops=['0x82f', '0x805', '0x811', '0x290', '0x986', '0x88c', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x01', '0x00'] | read_barriers=[7, 7, 7, 7, 0, 7, 7]
RECORD coalesced         | n= 7 | ops=['0x82f', '0x805', '0x811', '0x290', '0x986', '0x88c', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x01', '0x00'] | read_barriers=[7, 7, 7, 7, 0, 7, 7]
RECORD pred_borrow       | n= 9 | ops=['0x807', '0x82f', '0x805', '0x811', '0x290', '0x986', '0x88c', '0x897', '0x20c']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x01', '0x00', '0x00'] | read_barriers=[7, 7, 7, 7, 7, 0, 7, 7, 7]
RECORD ring_wrap         | n= 9 | ops=['0x82f', '0x805', '0x811', '0x986', '0x986', '0x897', '0x290', '0x88c', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x01', '0x00', '0x00', '0x00'] | read_barriers=[7, 7, 7, 0, 0, 7, 7, 7, 7]
SYNC 16-byte             | n=11 | ops=['0x82f', '0x805', '0x805', '0x811', '0x290', '0x986', '0x986', '0x986', '0x986', '0x88c', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x02', '0x00'] | read_barriers=[7, 7, 7, 7, 7, 1, 1, 1, 1, 7, 7]
INIT 3D=28 insns, INIT 1D=22 insns (saved 6)
EXIT stop=5 insns, EXIT ring=8 insns
```

The elided and coalesced `stop` probes each use seven instructions. The `UISETP` (`0x88c`) carries the final store wait. Predicate borrowing adds `SEL` and `ISETP` for nine instructions. The `INIT` examples use a 568-byte stride for a `stop` plan with `SYNC` and `L = 544`.

---

## Summary & Next Chapter

This chapter covered Standalone mode end to end—from per-warp slab layout and the four probe types to branchless `ring` wraparound and cold `EXIT` stub deduplication.

Once these probes are spliced into `.text`, however, nearly every original instruction's PC shifts forward! Any `BRA`, `BSSY`, relative device call `CALL.REL`/`RET.REL`, or indirect jump `BRX` consulting a `.nv.constant2` jump table that originally targeted `0x120` would now jump into the wrong place. The next chapter, [15 Binary Relocation Deep Dive: `pc_map` / `branch_entry_map`, `BRA` / `BSSY`, `CALL.REL`, and `BRX` Jump Tables](15-binary-relocation-bra-call-brx.md), explains how AIKET re-welds every control-flow edge and ELF metadata entry down to the last bit.
