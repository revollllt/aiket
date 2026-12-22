# 20 Compact Binary Storage, Zero-Dependency Protobuf `.pftrace` Rendering & Multi-GPU Merge

> Language: **English** | [中文](20-compact-binary-pftrace-and-merge.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand why AIKET replaces bloated full-event JSON dumps with compact binary `trace.bin` + lightweight `summary.json`, walk through `StandaloneScan`'s two-pass `mmap` scanner and `ring` unwrap logic, examine how 18 lines of pure Python standard library encode native Perfetto `.pftrace` protobufs with automatic LIFO sub-lane splitting for overlapping intervals, and see how `aiket.load_trace()`, `aiket show`, and `aiket merge` fit together.
>
> **Source**: [aiket/analysis/decode.py](../../aiket/analysis/decode.py), [aiket/views/pftrace.py](../../aiket/views/pftrace.py), [aiket/views/show.py](../../aiket/views/show.py)

---

## 20.1 Why Replace 100+ MB Full-Event JSON with `trace.bin` + `summary.json` + `.pftrace`?

A single production FlashAttention or MoE inference kernel can launch thousands of warps, each emitting a hundred or more events—easily hundreds of thousands of records per launch. Serializing every event into verbose text JSON (~150–200 bytes per record) inflates a single capture to **100+ MB** on disk, making `json.load()` stall for seconds and consume gigabytes of RAM.

AIKET's compact binary architecture ([aiket/analysis/decode.py](../../aiket/analysis/decode.py) + [aiket/views/pftrace.py](../../aiket/views/pftrace.py)) eliminates that bottleneck:
- **Raw `trace.bin` on disk**: Stores the compact per-warp slabs copied straight from GPU memory (ordinary events are **8 bytes**; inline `SYNC` anchors are **16 bytes**; requires threads per CTA to be a positive multiple of `32`, and `stop` mode requires provisioning `--capacity` ahead of time at 1 slot per ordinary event and 2 slots per `SYNC`). Uncompressed `trace.bin` is opened via read-only `mmap(ACCESS_READ)` (while `.bin.gz` is decompressed into memory as a whole).
- **Terminal & scripts read `summary.json` by default**: Typically just a few KB, containing per-phase `min/p50/p95/max`, `top_slowest`, CTA latency summaries, and overflow/wrap counters.
- **On-demand event materialization and `.pftrace` streaming**: Calling `aiket.load_trace(dir, cta=(0,0,0))` materializes detailed event/range lists only for the filtered warps; when you want a visual timeline, **`aiket export`** / **`aiket merge`** streams native Perfetto binary `.pftrace` (including `.pftrace.gz`) directly from `trace.bin`.

---

## 20.2 `StandaloneScan`: Two-Pass Scanning, Ring Unwrapping, and Dual-Mode Interval Pairing

In [aiket/timeline/scan.py](../../aiket/timeline/scan.py#L48), `StandaloneScan` operates in two passes:

### Pass 1: Whole-Device Calibration Scan (`__init__`, `L118-L153`)
Using the precompiled 32-byte `HEADER = struct.Struct('<QIIQII')`, unpack `(entry, clock, sm, exit_ns, exit_clock, head)` for **every warp across the device** and collect all non-zero `entry` / `exit_ns` timestamps into `anchors[sm]`. If the configuration includes `sync` sites, this pass also scans the records of all warps with a non-zero `entry` to harvest inline 16-byte `SYNC` anchors (so anchors from other CTAs on the same SM also contribute to that SM's `AnchorCalibrator`, refining timestamp calibration for the selected CTA).

### Pass 2: Filtered Traversal of Selected Warps (`warps()`, `L191-L260`)
Filtering by `cta_filter`, `sm_filter`, and `warp_filter` happens in Pass 2. When `cta_filter = (x, y, z)` is specified, the scanner slices directly to `start = ((z * gy + y) * gx + x) * warps_per_cta`, skipping all other CTAs' record regions. For each active warp it performs three steps:
1. **`ring` mode unwrapping (`slot_spans()`, `L155-L164`)**:
   Read the `head` byte offset from header `+0x1C` and convert to `head_slot = (head - 32) // 8` (`head_slot == 0` is valid). The decisive check is whether the first word (tag) of **`Record[head_slot]` is non-zero**:
   - If non-zero, the cursor has wrapped at least once (filling the buffer exactly once also sets `wrapped = True`): the oldest surviving record sits at `head_slot`, so traverse two contiguous spans **`(range(head_slot, capacity), range(0, head_slot))`**.
   - If zero, the buffer has not wrapped (`wrapped = False`): traverse only `range(0, head_slot)`.
   > As noted in [Chapter 14](14-standalone-probes-and-ring.md), `ring` overwrite mode targets all-1-slot `RECORD` traces; mixing 2-slot `SYNC` records with wraparound overwrite can leave an orphaned second slot that decodes as an ordinary tag.
2. **Inline 16-byte `SYNC` layout and slot skipping (`records()`, `L166-L189`)**:
   A `SYNC` occupies two consecutive 8-byte slots: **`(tag, global_lo, sm_clock32, global_hi)`**. Upon seeing `word & 0x3F in sync_ids`, the decoder reads the immediately following slot `(clock, high)` to reconstruct the 64-bit `global_ns` and sets `skip_next = (slot != capacity - 1)` (when `SYNC` lands in the final slot `capacity - 1`, its second half occupies the trailing 1-slot guard region rather than consuming `Record[0]`).
3. **Dual pairing state machines (`L245-L257`)**:
   - **`start` / `end`**: Maintains a per-`range_name` FIFO queue **`named[name]` (`deque`)**, supporting interleaved overlapping ranges of distinct names.
   - **`push` / `pop`**: Maintains a global LIFO **`stack`**, supporting nested or same-name call stacks.
   - Any stray `end`/`pop` or unclosed entry remaining at warp exit is faithfully counted in **`unmatched`**—never silently dropped.

---

## 20.3 Zero-Dependency Perfetto Protobuf Encoder ([aiket/views/pftrace.py](../../aiket/views/pftrace.py))

Generating native `.pftrace` files (Perfetto's protobuf wire format) often intimidates developers who expect to install `protoc`, compile `.proto` schemas, and juggle conflicting `protobuf` Python packages.

AIKET shows none of that is needed. In [aiket/views/pftrace.py](../../aiket/views/pftrace.py#L21), **just 3 functions (18 lines of pure Python)** implement all protobuf wire encoding needed for Perfetto `Trace.packet (field 1)`:

```python
def varint(value: int) -> bytes: ...                      # Base-128 unsigned varint
def uint(field: int, value: int) -> bytes:                # wire_type = 0 (varint)
    return varint(field << 3) + varint(value)
def message(field: int, contents: bytes) -> bytes:        # wire_type = 2 (length-delimited)
    return varint(field << 3 | 2) + varint(len(contents)) + contents
```

Matching Perfetto's `TracePacket` / `TrackEvent` schema, `TrackWriter` ([pftrace.py:63](../../aiket/views/pftrace.py#L63)) emits outer `Trace.packet(1)` wrappers containing `timestamp(8)` (writing `ts + offset`, without emitting an explicit `ClockSnapshot`), `trusted_packet_sequence_id(10)`, `track_event(11)`, `interned_data(12)`, `sequence_flags(13)`, and `track_descriptor(60)`. Two techniques keep output compact and track-valid:

1. **Per-sequence Interned String Table (`begin_rank()`)**:
   Each rank gets a dedicated sequence ID, opens with `sequence_flags = 1` (`SEQ_INCREMENTAL_STATE_CLEARED`) plus `InternedData` mapping `'aiket'`, `payload`, `cycles`, `warp_lifetime`, and all phase/site names to tiny integer `iid`s. Subsequent event packets use `sequence_flags = 2` (`SEQ_NEEDS_INCREMENTAL_STATE`) referencing only those `iid`s, while `SLICE_END (2)` omits name/category and zero `payload` omits the debug annotation.
2. **Track Hierarchy & Automatic LIFO Sub-Lane Splitting (`warp()`, `L93-L140`)**:
   - Top-level Process track: `SM <id>` (or `Rank <r> SM <id>` during multi-GPU merge).
   - Second-level Thread track: `CTA (x,y,z) W<local>`.
   - **On-demand third-level sub-lanes**: Perfetto requires `SLICE_BEGIN (1)` / `SLICE_END (2)` events on a single track to nest strictly in LIFO order—yet in real async pipelines, TMA and WGMMA routinely overlap without strict nesting. `TrackWriter.warp()` sorts `warp_lifetime`, `ranges`, and instant `marks` (`TYPE_INSTANT = 3`) by `(start, -end)` and maintains `lanes = [(tid, ends_stack), ...]`. After popping finished intervals (`ends[-1] <= start`), it reuses the first lane where `not ends or end <= ends[-1]` (allowing `end == ends[-1]`), and **only when every existing lane has a true crossing (`end > ends[-1]`)** does it allocate a child lane `CTA (x,y,z) W<local> ranges <k>`.

---

## 20.4 How the Python API and CLI Suite Work Together

These low-level building blocks surface through four minimal user interfaces:
- **`aiket.load_trace(trace_dir, cta=..., sm=..., warps=..., include_events=...)`** ([decode.py:177](../../aiket/analysis/decode.py#L177)): Loads calibrated details on demand from the first capture, where `warps` specifies **CTA-local warp indices**.
- **`aiket show <trace_dir | file>`** ([show.py:218](../../aiket/views/show.py#L218)): When given a directory, reads `summary.json` first, then checks `ranks/`, and finally falls back to `trace.bin` (also accepts raw `.bin` / `.bin.gz` paired with metadata), printing terminal quantile tables, `Top K Slowest Instances`, and a power-of-two `--capacity` recommendation.
- **`aiket export <trace_dir> -o out.pftrace[.gz]`** ([__main__.py:91](../../aiket/__main__.py#L91)): Exports a full or `--cta` / `--sm` / `--warps`-filtered Perfetto timeline on demand.
- **`aiket merge <dir0> <dir1> ... -o merged.pftrace [--summary FILE]`** ([pftrace.py:346](../../aiket/views/pftrace.py#L346) & [__main__.py:81](../../aiket/__main__.py#L81)): Combines multi-GPU directories via `align_trace_clocks()`, writes a single unified timeline, and prints the cross-rank `straggler_ratio` report (writing the merged summary JSON to disk when `--summary FILE` is passed).

---

## 20.5 Hands-On Lab (CPU Only)

> Prerequisite: Run from the repository root with Python `>= 3.10`.

Let's hand-pack a **wrapped `ring`-mode** 1-warp binary `trace.bin` containing **two mutually crossing asynchronous phases** (`tma: [1000, 1400]` and `mma: [1200, 1600]`, which overlap out of LIFO order). Running `StandaloneScan`, `collect_trace()`, `format_trace_summary()`, and `write_pftrace_from_buffer()` verifies two things directly:
1. Ring wraparound is unwrapped cleanly (`ring_wrapped_warps = 1`, `unmatched = 0`).
2. `TrackWriter` automatically detects the crossing between `tma` and `mma` and opens a second sub-lane for that warp (`tracks = 3`: 1 Process `SM 5` + 1 primary Thread track + 1 auto-split child lane).

```python
import struct
import tempfile
from pathlib import Path

from aiket.decode import collect_trace
from aiket.timeline.scan import HEADER, RECORD, StandaloneScan
from aiket.pftrace import write_pftrace_from_buffer
from aiket.show import format_trace_summary

# 1 warp, capacity=4, ring mode, 1.0 ns/cycle (1000 MHz -> 1 cycle = 1 ns)
# Place head at slot 2 (newest 2 records wrapped into slots 0..1; oldest 2 sit at slots 2..3)
# Chronological order: slot2=tma_start(1000), slot3=mma_start(1200), slot0=tma_end(1400), slot1=mma_end(1600)
def tag(clk: int, site_id: int) -> int:
    return ((clk << 6) & 0xFFFFFFFF) | site_id

buf = bytearray(HEADER.size + 4 * RECORD.size)
# Header: entry_ns=900, entry_clk=900, sm=5, exit_ns=1700, exit_clk=1700, ring_head=32+2*8=48
HEADER.pack_into(buf, 0, 900, 900, 5, 1700, 1700, 32 + 2 * 8)
slots = [
    (tag(1400, 2), 0),  # slot 0: tma end   @1400
    (tag(1600, 4), 0),  # slot 1: mma end   @1600
    (tag(1000, 1), 7),  # slot 2: tma start @1000 (head_slot -> oldest!)
    (tag(1200, 3), 9),  # slot 3: mma start @1200
]
for i, (w, p) in enumerate(slots):
    RECORD.pack_into(buf, HEADER.size + i * RECORD.size, w, p)

report = {
    "kernel": "async_overlap_demo",
    "warp_header_bytes": 32,
    "warp_record_bytes": 8,
    "capacity_per_warp": 4,
    "warp_slab_bytes": 64,
    "overflow_mode": "ring",
    "sites": [
        {"site_id": 1, "name": "tma", "phase": "start", "payload_register": 4},
        {"site_id": 2, "name": "tma", "phase": "end"},
        {"site_id": 3, "name": "mma", "phase": "start", "payload_register": 5},
        {"site_id": 4, "name": "mma", "phase": "end"},
    ],
}

scan = StandaloneScan(bytes(buf), report, grid=(1, 1, 1), block=(32, 1, 1))
summary = collect_trace(scan)
with tempfile.TemporaryDirectory() as tmp:
    pf = Path(tmp) / "overlap.pftrace"
    counts = write_pftrace_from_buffer(bytes(buf), report, pf, grid=(1, 1, 1), block=(32, 1, 1))
    print(f"wrapped={summary['ring_wrapped_warps']} unmatched={summary['unmatched_events']} ranges={summary['total_ranges']} mhz={summary['effective_sm_clock_mhz']}")
    print(f"pftrace: bytes={pf.stat().st_size} tracks={counts['tracks']} track_events={counts['track_events']} packets={counts['packets']}")
print(format_trace_summary(summary, top_slowest=2))
```

Expected output:

```text
wrapped=1 unmatched=0 ranges=2 mhz=1000.0
pftrace: bytes=319 tracks=3 track_events=6 packets=10
AIKET Standalone Trace Summary
==============================================================================
Kernel         : async_overlap_demo
Active warps   : 1   Anchored SMs : 1   Effective SM clock : 1000.00 MHz
Events / Ranges: 4 / 2   Unmatched : 0   Overflow warps : 0
NOTE: ring buffer wrapped on 1 warp(s); showing latest 4 slots per warp.

Phase Latencies (calibrated SM clock -> ns)
Phase                      Count        Min        p50        p95        Max   p50 cyc
--------------------------------------------------------------------------------------
mma                            1     400 ns     400 ns     400 ns     400 ns       400
tma                            1     400 ns     400 ns     400 ns     400 ns       400

Top 2 Slowest Instances
Phase                    Duration   Cycles   SM CTA          Warp  Payload
--------------------------------------------------------------------------
tma                        400 ns      400    5 0,0,0           0        7
mma                        400 ns      400    5 0,0,0           0        9

Payload summary: 2 unique values (min=7, max=9, total=2)
```

In just **319 bytes**, the `.pftrace` file accurately unwraps the 4 wrapped ring slots into two 400 ns overlapping intervals (`unmatched = 0`), and `tracks = 3` confirms that `TrackWriter` automatically spawned a dedicated child lane for the crossing `mma` range.

---

## Summary & Preview of Part 6

That wraps up **Part 5 (Runtime Interception, Calibration & Visualization, Chapters `17`–`20`)**. We have traced AIKET all the way from millisecond-zero CUPTI launch interception through opening a multi-GPU timeline in Perfetto.

Only **Part 6 (Architecture Extension, Production Trace Analysis & Agent Loops, Chapters `21`–`23` + Glossary `99`)** remains:
- Chapter 21 compares empirically verified SM90 (Hopper) vs. SM120 (Blackwell) ISA traps and lays out a 6-step validation checklist for extending to new architectures (such as SM100).
- Chapter 22 walks through real H100 and RTX 6000D production traces (FlashAttention-3, FlashMLA, Triton KDA), showing how to diagnose bottlenecks directly from the timeline.
- Chapter 23 explains AIKET's core "Code-as-Policy" agent optimization loop—when agents should explore and when validated rules must harden into deterministic code.
