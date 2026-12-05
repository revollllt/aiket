# 14 Standalone Zero-Atomic, Runtime-Free Probes: `INIT`, `RECORD`, `SYNC`, Cold `EXIT`, and the Ring Buffer

> Language: **English** | [中文](14-standalone-probes-and-ring.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Master the per-warp slab binary buffer layout and `UR` global cursor allocation policy in AIKET's Standalone mode; dissect instruction-by-instruction the `INIT`, `RECORD` (standard / 64-bit coalesced / zero-payload elided / predicate-borrowed), inline 16-byte `SYNC`, unconditional and cold-stub deduplicated `EXIT` probes, and the branchless 3-instruction `ring` overflow mechanism.
>
> **Source**: [aiket/trace_format.py](../../aiket/trace_format.py), [aiket/standalone.py](../../aiket/standalone.py)

---

## 14.1 The Secret Behind Zero Atomics, Zero Persistent GPRs, and a 5-Instruction Floor

Traditional GPU kernel tracers—including early shared-buffer designs—funnel events from every warp into a single global array, forcing every probe to issue an `ATOMG.ADD` to claim a global index. When thousands of warps hammer the same cache line simultaneously, thousands of cycles of serialization pile up and completely distort the microsecond-scale kernel you set out to measure.

AIKET Standalone eliminates this bottleneck with a minimalist design:
1. **Per-Warp Exclusive Slabs**: Under the precondition that each CTA has a positive integer multiple of `32` threads, every global warp (`global_tid >> 5`) receives a non-overlapping, fixed-size contiguous slice of memory, **eliminating global atomic operations completely** (if a launch's threads-per-CTA is not a multiple of `32`, trailing warps of adjacent CTAs would collide on the same `global_tid >> 5`; accordingly, the Standalone protocol requires a positive multiple of `32` threads per CTA, and the decoder at [decode.py:91](../../aiket/decode.py#L91) explicitly rejects non-full-warp CTAs);
2. **Two Resident Even Uniform-Register Pairs (`0` Persistent GPRs)**: Two even uniform-register pairs **`ur_cursor_pair`** and **`ur_base_pair`** that are **completely untouched** by the original kernel hold the current warp's write cursor and slab base address—because all 32 lanes in a warp share one UR file, zero GPRs are occupied across the kernel lifetime;
3. **Single-Writer Direct Stores on the Hot Path**: Each event site only needs `ELECT` to pick one active lane, read the 32-bit `SR_CLOCKLO`, pack `site_id` into the low 6 bits with a single `LEA`, write directly to global memory via `@P STG.E [RZ.U32 + URcursor]`, and advance the cursor by `+8` with `UIADD3.64`—**as few as 5 instructions total**!

---

## 14.2 Per-Warp Slab Memory Layout and `tag` Bit Packing

Open [aiket/trace_format.py](../../aiket/trace_format.py). Each warp's slab consists of a **32-byte fixed header** followed by **`capacity` 8-byte event slots**:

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
  │ [if overflow_mode=='ring' with SYNC sites: +1 trailing 8B guard]    │
  └─────────────────────────────────────────────────────────────────────┘
```

How does the first 32-bit word `tag` of each event slot carry both a timestamp and a site identifier? Through compact bit packing with `SITE_ID_BITS = 6`:

```text
  bit 31 ................................. 6 | bit 5 .......... 0
  +------------------------------------------+--------------------+
  |      (sm_clock32 << 6) & 0xFFFFFFFF      | site_id (1 .. 63)  |
  +------------------------------------------+--------------------+
```

- **`site_id == 0` Is Reserved as the Empty-Slot Sentinel**: The host zero-fills `trace_buf` before launch, so whenever the decoder encounters `tag == 0` it knows the slot was never written. Consequently, a single kernel supports up to `MAX_STANDALONE_SITES = 63` distinct sites (1-based `1..63`);
- **26-Bit Timestamp Wrap and Unwrapping Boundary**: `sm_clock32 << 6` retains the low **26 bits** of `SR_CLOCKLO` (`2^26 = 67,108,864` cycles, roughly **44.7 ms** per wrap at 1.5 GHz). The decoder anchors on the 32-bit `entry_sm_clock` in the header and advances monotonically using 26-bit unsigned modular differences—as long as the gap between consecutive records or anchors is strictly less than one full wrap (`< 2^26` cycles), the timeline is uniquely recoverable (if two adjacent records span a full wrap or more, the wrap count itself becomes ambiguous, in which case inline `SYNC` anchors should be inserted to re-lock the 32-bit phase; see [Chapter 19](19-sm-clock-calibration-and-wrap.md));
- **How Is an Inline `SYNC` Anchor (16 Bytes = 2 Slots) Packed?** `SYNC` refreshes the `(globaltimer64, sm_clock32)` anchor mid-flight during long kernels and occupies 16 contiguous bytes (see [standalone.py:446-453](../../aiket/standalone.py#L446-L453)):
  - `+0x00`: `(sm_clock32 << 6) | site_id` (non-zero tag identifying this as a sync site)
  - `+0x04`: `globaltimer_lo` (low 32 bits)
  - `+0x08`: `sm_clock32` (full 32-bit SM cycle counter)
  - `+0x0C`: `globaltimer_hi` (high 32 bits)

---

## 14.3 Global Uniform Register Selection (`_select_unused_ur_pairs` & `_select_ring_temps`)

Because `ur_base_pair` and `ur_cursor_pair` must survive the entire kernel without being clobbered by workload instructions, [aiket/standalone.py](../../aiket/standalone.py#L106-L158) enforces a strict UR selection hierarchy:

1. **Two Persistent Even Pairs**: Scans `0, 2, 4, ..., max_scratch_ur - 2` (capped at `62`) for two even pairs that **never appear anywhere** in the original kernel (`not in used_registers`)—assigning the lower pair to `ur_cursor_pair` and the next-lower pair to `ur_base_pair` (failing closed if fewer than 2 pairs exist);
2. **One-Shot `INIT` Scratch `ur_init_tmp`**: Needed only during `INIT` and discarded afterward, so it searches downward from the top: first preferring a globally unused UR, and falling back to any UR that is **not live at kernel entry `PC 0x0`**;
3. **`ring`-Mode Dedicated Temporaries**: `_select_ring_temps()` additionally requires one globally unused **`ur_ring_tmp`** and one globally unused uniform predicate **`up_ring_tmp` (`UP0..UP6`)**; if the kernel already uses all of `UP0..UP6`, AIKET rejects `ring` mode and advises switching to `--overflow-mode stop`.

---

## 14.4 Instruction-by-Instruction Dissection of the Four Probes

### 1. `INIT` Entry Probe (`_build_init_words`, [standalone.py:255-325](../../aiket/standalone.py#L255-L325))

`INIT` is prepended before original `PC 0x0` and executes once when each warp enters the kernel (loop back-edges skip `INIT` via `branch_entry_map[0]`). It performs three jobs:
1. **Compute 3D `global_tid` via Horner's Scheme** (`((((ctaid.z * gridDim.y + ctaid.y) * gridDim.x + ctaid.x) * blockDim.z + tid.z) * blockDim.y + tid.y) * blockDim.x + tid.x`), then `SHF.R.U32.HI >> 5` to obtain `global_warp_id`;
   - **1D CTA Fast Path (`init_1d_cta`)**: If the cubin's `.nv.info` declares `EIATTR_REQNTID` with `blockDim.y == 1` and `blockDim.z == 1`, AIKET skips both the `tid.z` and `tid.y` multiply-add rounds, **saving 6 instructions immediately**!
2. **Compute `ur_base_pair` and `ur_cursor_pair`**: `R2UR` moves `warp_id` into `ur_tmp`, `ULDC.64`/`LDCU.64` loads the appended `trace_buf` parameter, `UIMAD.WIDE.U32` computes the 64-bit `ur_base = trace_buf + warp_id * slab_bytes` in a single instruction, and `UIADD3.64` adds `32` to produce `ur_cursor`;
3. **Write the 16-Byte Entry Anchor and Retire**: `ELECT` → `CS2R` (`globaltimer64`) → `CS2R.32` (`sm_clock`) → `S2R` (`SR_VIRTUALSMID`) → store `+0x00` (64-bit) and `+0x08..+0x0C` (if `r_acc, r_tmp` happen to form a contiguous even pair, they are coalesced into a single `STG.E.64` to save 1 instruction!) → a final `NOP` with `wait_mask = 1 << sb_stg` guarantees all `STG` source operands have been captured before handing control to the original kernel!

### 2. `RECORD` Hot-Path Event Probe (`_build_record_words`, [standalone.py:361-429](../../aiket/standalone.py#L361-L429))

This is the critical path governing instrumentation overhead, with **4 streamlined forms** depending on payload shape:

```text
[Minimal form: elide_zero_payload=True (stop mode, no sync, all sites payload-free) — just 5 instructions!]
  1. ELECT p_guard
  2. CS2R.32 r_clk, SR_CLOCKLO
  3. LEA r_clk, r_clk, site_id, 6
  4. @p_guard STG.E [RZ.U32 + URcursor + 0], r_clk       (read_barrier = sb_slot, stall = 4)
  5. UIADD3.64 URcursor, URcursor, 8, URZ                (wait_mask = 1 << sb_slot)
```

> Why can `elide_zero_payload` drop the second `STG.E` to `+4`? Because the entire `trace_buf` is zeroed before launch, and in `stop` mode with no ring wraparound overwrites and no 16-byte `SYNC` misalignment overwrites, the upper 32 bits of every slot are guaranteed to remain `0`!

The other 3 forms feature equally tight encodings:
- **Even-Pair Coalesced Store (`coalesced = True`)**: When a site captures an odd-numbered GPR payload (e.g., `R15`) whose adjacent even partner `R14` is free (or captures a `UR` payload with a free even pair `r_clk:r_clk+1`), AIKET places `r_clk` in even register `R14` and merges the two 32-bit stores into a single **`STG.E.64 [URcursor + 0], R14`**!
- **Zero-Extra-GPR Reuse for `UR` Payloads**: On the non-coalesced path, AIKET emits `STG.E.32` for `r_clk` (`tag`), attaches `wait_mask = 1 << sb_slot` to the immediately following `MOV r_clk, URpayload` (waiting until the prior `STG` has captured `r_clk` before overwriting `r_clk` in place!), and then emits `STG.E.32 [URcursor + 4], r_clk`—still requiring only **1 free GPR** throughout!
- **Predicate Borrowing When All 7 Predicates Are Live (`r_save_pred`)**: Wraps the probe with `SEL r_save_pred, RZ, 0x1, !p_guard` at entry and `ISETP.NE.AND p_guard, PT, r_save_pred, RZ, PT` at exit (see Chapter 12).
- **Self-Contained Retirement**: Notice that `wait_mask = 1 << sb_slot` is always attached to the probe's own `UIADD3.64`, **never modifying a single downstream instruction of the original kernel**!

### 3. `SYNC` Cycle Calibration Anchor Probe (`_build_sync_anchor_words`, [standalone.py:432-483](../../aiket/standalone.py#L432-L483))

When a long-running kernel executes for tens of milliseconds and SM clocks may drift dynamically (DVFS), inline `phase='sync'` anchors can be inserted inside loops in addition to entry/exit anchors: the probe reads `globaltimer64` (even pair `r_gt_pair`) and `sm_clock32` (`r_clk`) back-to-back, issues four `STG.E.32` stores across 16 bytes, and advances `ur_cursor += 16` via `UIADD3.64`.

### 4. `EXIT` Anchor and Cold-Stub Deduplication ([standalone.py:1105-1199](../../aiket/standalone.py#L1105-L1199))

Real GPU kernels rarely have only a single unconditional `EXIT` at the end—they are peppered with **conditional early exits** (such as bounds checks `@!P0 EXIT`). Inlining 5–8 exit-anchor instructions right before every `@!P0 EXIT` would force active warps that **do not exit** to waste `CS2R` + `STG` every time they fall through!

AIKET's solution reads like a compiler backend textbook:
- **Unconditional `EXIT`**: Inlines `_build_exit_anchor_words()` directly before `EXIT` and ORs `1 << sb_slot` into the original `EXIT` instruction's OPEX `wait_mask`;
- **Conditional `@[!]P EXIT`**: **Rewrites the instruction in place to `@[!]P BRA cold_stub`** (preserving the original `EXIT`'s control word `stall`/`wait_mask`!) and moves the exit anchor plus the real unconditional `EXIT` into a cold code region appended at the end of `.text`. Active fall-through warps therefore incur **zero extra exit-anchor overhead**!
- **Greedy Compatibility Grouping & Machine-Word Deduplication**: Multiple conditional `EXIT` sites with matching `reclaimed` flags are merged into the same group whenever taking the **minimum available GPR quota**, **union of `unavailable` sets**, and **union of occupied scoreboard slots** still admits a shared `(gt_pair, clk, pred, sb_slot)` from `_try_exit_resources()`; generated cold stubs are then deduplicated by their exact machine-word sequence, and the report's `deduplicated_cold_exit_stubs` equals the number of conditional `EXIT` sites minus the number of unique cold stubs.

---

## 14.5 Linear `stop` Capacity Precondition vs. Branchless `ring` Buffer Mode

First, be crystal clear about the exact semantics of the default **`--overflow-mode stop`**:
- **The device does NOT stop writing when `capacity` is reached!** In `stop` mode, probes simply advance linearly via `ur_cursor += 8` (a normal `RECORD` consumes **1 slot**, an inline `SYNC` consumes **2 slots**). If a warp writes more than `--capacity` slots at runtime, its cursor walks past the end of its slab and clobbers the adjacent warp's slab (or even writes past the end of `trace_buf`). Therefore `stop` mode requires provisioning a sufficiently large `--capacity` upfront;
- On the host side, the decoder scans at most the first `capacity` slots in `stop` mode, marking any warp with `used >= capacity` (including an exact fill) as `overflow` and recommending a larger `--capacity` or switching to `ring` mode.

For very long or unbounded loops, enabling **`--overflow-mode ring`** turns each warp's record region into a **branchless device-side ring buffer** (guaranteed never to overrun into an adjacent warp's slab):

1. **Three Branchless Wrap Instructions Appended to Every `RECORD` / `SYNC`** (`_build_ring_wrap_words`, [standalone.py:161-182](../../aiket/standalone.py#L161-L182)):
   ```text
   1. UIADD3            ur_ring_tmp, ur_cursor_lo, -ur_base_lo, URZ   # offset = cursor - base
   2. UISETP.GE.U32.AND up_ring_tmp, UPT, ur_ring_tmp, ring_limit, UPT # offset >= 32 + 8*C ?
   3. @up_ring_tmp UIADD3.64 ur_cursor, ur_base, 32, URZ              # if full, branchlessly reset cursor to +0x20!
   ```
2. **1-Slot Guard and the `ring` + `SYNC` Mixing Boundary**: When `overflow_mode == 'ring'` and `SYNC` sites are present, [standalone.py:910-912](../../aiket/standalone.py#L910-L912) sets `slab_bytes = ring_limit_bytes + WARP_RECORD_BYTES` (adding one trailing 8-byte guard slot) so a 16-byte `SYNC` starting at the final slot `capacity - 1` cannot overrun the end of the slab. **However, note an important format boundary**: because a 1-slot `RECORD` and a 2-slot `SYNC` have different widths, mixing both in the same ring buffer across a wraparound overwrite allows a new 1-slot `RECORD` to overwrite only the first half of an old `SYNC`, leaving behind an orphaned second half that the decoder can misinterpret as a normal tag (producing spurious events or `Unknown site_id`). Accordingly, **`ring` mode is recommended for all-1-slot `RECORD` tracing only; when inline `SYNC` anchors are needed, use `stop` mode with an ample `--capacity`**!
3. **`EXIT` Writes `ring_head_offset`**: The exit anchor emits 3 extra instructions (`UIADD3` to compute the offset → `MOV` into `r_clk` → `STG.E.32` into header `+0x1C`). Reading `+0x1C`, the host decoder unwinds the pure 1-slot circular array in two segments starting from the oldest slot back into chronological order (see [Chapter 20](20-compact-binary-pftrace-and-merge.md)).

---

## 14.6 Hands-On Lab (CPU Only)

> Prerequisites: Run from the repository root with Python `>= 3.10`.

Invoke the probe constructors in `aiket/standalone.py` directly across 5 representative configurations to inspect instruction counts, `Control.wait_mask` / `read_barrier` placement, and full `INIT` / `EXIT` lengths:

```python
from aiket.isa import Control
from aiket.standalone import (
    _build_exit_anchor_words,
    _build_init_words,
    _build_record_words,
    _build_sync_anchor_words,
)

def summarize(name: str, words: list[int]) -> None:
    ops = [f"0x{w & 0xFFF:03x}" for w in words]
    waits = [f"0x{Control.from_word(w).wait_mask:02x}" for w in words]
    rbs = [Control.from_word(w).read_barrier for w in words]
    print(f"{name:24s} | n={len(words):2d} | ops={ops}")
    print(f"{'':24s} |       wait_masks={waits} | read_barriers={rbs}")

summarize("RECORD elide_zero",   _build_record_words(1, 4, 5, 255, 2, 0, elide_zero_payload=True))
summarize("RECORD coalesced",    _build_record_words(2, 4, 6, 7,   2, 0, coalesced=True))
summarize("RECORD pred_borrow",  _build_record_words(3, 4, 5, 255, 2, 0, elide_zero_payload=True, r_save_pred=8))
summarize("RECORD ring_wrap",    _build_record_words(4, 4, 5, 255, 2, 0, elide_zero_payload=False, ring_wrap=(6, 10, 3, 544)))
summarize("SYNC 16-byte",        _build_sync_anchor_words(5, 4, 8, 10, 11, 2, 1))

init_3d = _build_init_words(0x160, 544, 6, 4, 8, 0, 2, 3, 0, init_1d_cta=False)
init_1d = _build_init_words(0x160, 544, 6, 4, 8, 0, 2, 3, 0, init_1d_cta=True)
exit_stop = _build_exit_anchor_words(6, 0, 2, 0, 1, ring_head=None)
exit_ring = _build_exit_anchor_words(6, 0, 2, 0, 1, ring_head=(4, 10))
print(f"INIT 3D={len(init_3d)} insns, INIT 1D={len(init_1d)} insns (saved {len(init_3d) - len(init_1d)})")
print(f"EXIT stop={len(exit_stop)} insns, EXIT ring={len(exit_ring)} insns")
```

Expected output:

```text
RECORD elide_zero        | n= 5 | ops=['0x82f', '0x805', '0x811', '0x986', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x01'] | read_barriers=[7, 7, 7, 0, 7]
RECORD coalesced         | n= 5 | ops=['0x82f', '0x805', '0x811', '0x986', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x01'] | read_barriers=[7, 7, 7, 0, 7]
RECORD pred_borrow       | n= 7 | ops=['0x807', '0x82f', '0x805', '0x811', '0x986', '0x897', '0x20c']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x01', '0x00'] | read_barriers=[7, 7, 7, 7, 0, 7, 7]
RECORD ring_wrap         | n= 9 | ops=['0x82f', '0x805', '0x811', '0x986', '0x986', '0x897', '0x290', '0x88c', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x01', '0x00', '0x00', '0x00'] | read_barriers=[7, 7, 7, 0, 0, 7, 7, 7, 7]
SYNC 16-byte             | n= 9 | ops=['0x82f', '0x805', '0x805', '0x811', '0x986', '0x986', '0x986', '0x986', '0x897']
                         |       wait_masks=['0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x00', '0x02'] | read_barriers=[7, 7, 7, 7, 1, 1, 1, 1, 7]
INIT 3D=28 insns, INIT 1D=22 insns (saved 6)
EXIT stop=5 insns, EXIT ring=8 insns
```

Every key number stands out at a glance:
- Both `elide_zero` and `coalesced` take just **5 instructions**, with `STG` (`0x986`) setting `rb=0` and the trailing `UIADD3.64` (`0x897`) self-retiring it via `wm=0x01`;
- `pred_borrow` wraps the sequence with `SEL` (`0x807`) at entry and `ISETP` (`0x20c`) at exit, totaling 7 instructions;
- `ring_wrap` appends `UIADD3` (`0x290`) → `UISETP` (`0x88c`) → `@UP UIADD3.64` (`0x897`) with zero branches;
- `INIT 1D` trims 6 instructions compared to `INIT 3D`, and because `r_acc=2, r_tmp=3` form a contiguous even pair, the header stores coalesce automatically into a 64-bit write (22 instructions total)!

---

## Summary & Next Chapter

This chapter covered Standalone mode end to end—from per-warp slab layout and the four probe types to branchless `ring` wraparound and cold `EXIT` stub deduplication.

Once these probes are spliced into `.text`, however, nearly every original instruction's PC shifts forward! Any `BRA`, `BSSY`, relative device call `CALL.REL`/`RET.REL`, or indirect jump `BRX` consulting a `.nv.constant2` jump table that originally targeted `0x120` would now jump into the wrong place. The next chapter, [15 Binary Relocation Deep Dive: `pc_map` / `branch_entry_map`, `BRA` / `BSSY`, `CALL.REL`, and `BRX` Jump Tables](15-binary-relocation-bra-call-brx.md), explains how AIKET re-welds every control-flow edge and ELF metadata entry down to the last bit.
