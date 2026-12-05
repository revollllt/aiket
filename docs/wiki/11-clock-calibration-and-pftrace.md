# 11 From Local Clock Readings to a Perfetto Timeline

> Language: **English** | [中文](11-clock-calibration-and-pftrace.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Unwrap an SM clock wraparound by hand, synthesize a decodable 64-byte capture, and distinguish cross-SM calibration from cross-GPU time alignment.
>
> **Source Code**: [calibration.py](../../aiket/calibration.py), [decode.py](../../aiket/decode.py), [pftrace.py](../../aiket/pftrace.py), [show.py](../../aiket/show.py)

Two referees each carry their own stopwatch. Even if both accurately measure the duration of a lap, comparing their raw dials cannot tell you who crossed the finish line first. If each referee logs both their own watch and the trackside master clock at the start and finish, every intermediate reading can be projected onto one shared timeline.

## Three Coordinate Systems

| Coordinate | Source | Purpose |
| --- | --- | --- |
| SM cycle | Each SM's local clock | Measuring cycle deltas within a single warp |
| GPU global ns | Shared globaltimer on one GPU | Ordering events across different SMs |
| host ns | Host clock sampled near launch and sync | Estimating how separate captures sit on a common timeline |

Ordinary sites record truncated cycles. Entry, exit, and optional inline sync points supply paired readings. Because each pair executes as consecutive sampling instructions, the sampling interval itself forms part of the measurement boundary.

```text
SM 0:  cycle c0 ---- event a ---- cycle c1
             |                       |
GPU ns:      g0 -------------------- g1 --------- g2
                         |                         |
SM 1:                  cycle d0 --- event b --- cycle d1
```

Map `a` between SM 0's anchors, and map `b` between SM 1's anchors. The two events can now be compared in GPU nanoseconds; comparing the raw cycles of `a` and `b` directly has no shared origin.

## Turning Two Anchors into a Ruler

`ClockAnchor` stores `sm_clock` and `global_ns`. `AnchorCalibrator` sorts anchors by globaltimer, unwraps adjacent 32-bit local readings modulo `2^32`, and fits a linear segment between each adjacent pair.

```text
anchor 0       (1000 cycles, 10_000 ns)
anchor 1       (1400 cycles, 10_200 ns)
segment slope  (10200 - 10000) / (1400 - 1000) = 0.5 ns/cycle
event          1100 cycles
mapped result  10000 + (1100 - 1000) * 0.5 = 10050 ns
```

If `(1600, 10400)` is added next, the second segment has slope `1 ns/cycle`. An identical 100-cycle span maps to different nanosecond durations in different segments, allowing piecewise linear fitting to track observed rate changes between anchors.

```python
from aiket import AnchorCalibrator, ClockAnchor

cal = AnchorCalibrator([
    ClockAnchor(1000, 10000),
    ClockAnchor(1400, 10200),
    ClockAnchor(1600, 10400),
])
print(cal.to_global_ns(1100), cal.to_global_ns(1500))
print(cal.calibrate_interval(1300, 1500))
```

```text
10050 10300
(10150, 10300)
```

The interval crosses the middle anchor and spans 150 ns. Mapping each endpoint individually handles cross-segment ranges accurately.

Accepted slopes range from 0.1 to 5.0 ns/cycle inclusive. When no valid delta exists, the calibrator uses a fallback rate. A single anchor still pins the origin while relying on the fallback slope. Samples outside the anchor span extrapolate using the first or last segment's slope.

`StandaloneScan` builds a calibrator per SM from all available device anchors and uses the median of per-SM median valid slopes as its fallback. If no valid rate exists anywhere, it defaults to 1800 MHz. The reported `effective_sm_clock_mhz` is this estimate and cannot be cited as proof that device clocks were locked.

## Two Wraparounds Handled Separately

Anchors keep full 32-bit cycles. If entry is `0xfffffff0` and exit is `0x00000010`, their difference modulo `2^32` is 32 cycles.

```python
from aiket.calibration import u32_delta
print(u32_delta(0xfffffff0, 0x10))
```

```text
32
```

Ordinary records yield the low 6 bits to the site ID, leaving 26 bits of cycle counter. Decoding walks a warp's records in order, referencing the previous unwrapped value.

```text
tag          = ((clock32 << 6) | site_id) & 0xffffffff
site_id      = tag & 63
sample26     = tag >> 6
next_clock   = previous_clock + ((sample26 - previous_clock) & ((1 << 26) - 1))
```

For example, if the previous unwrapped value is `2^26 - 3` and the next truncated sample is 2, the delta is 5, producing `2^26 + 2`. If two observations are separated by a full modulus period or longer, two low-bit samples alone cannot reveal how many full wraps occurred in between.

An inline sync record stores the full 32-bit SM clock and the high 32 bits of globaltimer in its trailing slot, providing a fresh reference. It counts toward `inline_sync_anchors`, occupies two slots, and is excluded from ordinary `total_events`.

## Reconstructing a Range Pair from Raw Bytes

Below we construct a single-warp capture by hand. No GPU is required—any Python environment with AIKET installed can run it. The script writes into a fresh temporary directory; subsequent commands use the printed path.

```text
32 B header                4 × 8 B record slots
+-------------------------+---------+-------+-------+-------+
| entry / SM / exit / ... | start   | end   | empty | empty |
+-------------------------+---------+-------+-------+-------+
Total 64 B
```

```python
import json
import struct
import tempfile
from pathlib import Path

root = Path(tempfile.mkdtemp(prefix="aiket-clock-"))
report = {
    "kernel": "demo", "capacity_per_warp": 4, "warp_slab_bytes": 64,
    "warp_header_bytes": 32, "warp_record_bytes": 8, "overflow_mode": "stop",
    "sites": [
        {"site_id": 1, "name": "body", "phase": "start",
         "payload_register": 3, "payload_addend": -1},
        {"site_id": 2, "name": "body", "phase": "end"},
    ],
}
launch = {"grid": [1, 1, 1], "block": [32, 1, 1]}
header = struct.pack("<QIIQII", 10000, 1000, 2, 10200, 1400, 0)
records = struct.pack("<IIII", (1100 << 6) | 1, 8, (1300 << 6) | 2, 0)
(root / "trace.bin").write_bytes(header + records + bytes(16))
(root / "launch.json").write_text(json.dumps(launch))
(root / "patched.json").write_text(json.dumps(report))
print(root)
```

In header order, this example records `entry=10000`, `entry_clock=1000`, `sm_id=2`, `exit=10200`, `exit_clock=1400`, and an unused ring head. This synthesizes the input in device-readback format; a normal capture also produces `summary.json`.

Continue in the same Python session:

```python
import aiket

decoded = aiket.load_trace(root, cta=(0, 0, 0), sm=2, warps=[0])
span = decoded["ranges"][0]
print(decoded["total_events"], decoded["total_ranges"], decoded["unmatched_events"])
print(span["start_ns"], span["end_ns"], span["duration_ns"], span["duration_sm_cycles"])
print(decoded["events"][0]["raw_payload"], span["payload"])
```

```text
2 1 0
10050 10150 100 200
8 7
```

Payload recovery computes `(raw_payload + addend) & 0xffffffff`, using 0 as the base when there is no register payload. A range inherits the payload of its start event. `warps=[0]` selects the local warp index within each CTA.

`load_trace` returns event details by default; pass `include_events=False` if you only need ranges. Uncompressed raw files are opened via read-only `mmap` so you can filter by CTA, SM, or warp while calibration still gathers all available anchors across the device.

## Recovering Record Order and Pairing

In `stop` mode, a zero tag ends the scan for the current warp. In `ring` mode, the decoder inspects the next-write position stored in the header: if that slot holds a non-zero tag, it scans from that slot to the end and then from the start up to that slot.

```text
Physical slots    [new C][new D][old A][old B]
                                   ^
                            next write slot
Read order        old A -> old B -> new C -> new D
```

Each warp pairs its own events independently. Named `start`/`end` events maintain a FIFO queue per name, matching the earliest unclosed start. `push`/`pop` events maintain a stack, matching the most recent unclosed push.

| Input sequence | Resulting ranges |
| --- | --- |
| Same-name start A, start B, end C, end D | A to C, B to D |
| push A, push B, pop C, pop D | B to C, A to D |
| Only end survives because original start was overwritten | `unmatched` increments by 1 |

In `stop` mode, `overflow_warps` counts warps whose used slots reached capacity. Filling a slab to exact capacity also triggers this counter, so it signals that the capacity boundary was reached rather than quantifying how many events were dropped. `ring_wrapped_warps` reports how many warps showed wraparound.

## What You See in the Terminal and in Perfetto

Assume the temporary directory printed above is stored in shell variable `CAPTURE`.

```bash
aiket show "$CAPTURE"
aiket export "$CAPTURE" -o trace.pftrace
aiket export "$CAPTURE" --cta 0,0,0 --sm 2 --json body.json --include-events
```

For this example, the summary should display `Events / Ranges: 2 / 1`, with `body` p50 at 100 ns and 200 cycles. Range `body` occupies 100 ns inside the warp's lifetime. When reading a capture directory, `show` prefers an existing `summary.json`.

`collect_trace` aggregates raw durations per phase, taking sorted index `n // 2` as p50 and `int(n * .95)` as p95 (both 0-based). With an even number of samples, p50 chooses the larger of the two middle elements.

`TrackWriter` streams Perfetto `TrackEvent` protobuf packets directly to `.pftrace`. Each SM gets a track group, and each warp within a CTA gets its own track. When an exit anchor is present, the full warp lifetime is drawn as well.

```text
SM 2
  CTA (0,0,0) W0
  warp_lifetime   [10000 ------------------------------------ 10200]
  body                       [10050 ----------- 10150]
```

Properly nested intervals share one track via a start/end stack. If A starts, then B starts, and they finish in the order A then B (`A start < B start < A end < B end`), the intervals cross; the writer opens an additional track for crossing spans so true endpoints are preserved. Point markers are emitted as instant events.

When the output path ends with `.gz`, the writer emits a gzip-compressed stream. Raw `trace.bin` preserves the original records while `.pftrace` serves visualization, so you can re-export repeatedly with different filters from the same capture.

## Two GPUs' globaltimers Need a Different Origin

All SMs on a single GPU share one globaltimer as a common reference. Merging captures from two GPUs also requires deciding how their timelines are positioned relative to each other. `align_trace_clocks` chooses per-rank offsets based on `--align` and launch metadata.

```bash
aiket merge capture_rank0 capture_rank1 -o merged.pftrace --summary merged.json
```

| Requested mode | Actual behavior |
| --- | --- |
| `none` | All offsets are zero; raw device timestamps are preserved |
| `global_timer` | All ranks subtract the single earliest device timestamp |
| `auto`, host sync anchors available and within bounds | Uses host sync timestamps to approximately align the ends of each GPU window |
| `auto`, host anchors unusable | Each rank's start time is independently shifted to zero |

Captures on the same host compare monotonic host clocks; captures on different hosts use realtime clocks. The implementation estimates `slack = (host_sync - host_launch) - (gpu_end - gpu_start)`. All captures must have sync anchors present, and whenever slack is computable, its maximum across captures must not exceed 50 ms for host alignment to be adopted.

```text
One rank's GPU window     [1000, 1200] ns
host sync timestamp       5000 ns
raw shift                 5000 - 1200 = 3800 ns
shifted window            [4800, 5000] ns
then subtract the earliest start across all ranks
```

This placement is an approximation inferred from the host bracket, and its accuracy depends on synchronization latency and host clock alignment. If alignment falls back to zeroing each rank independently, the lined-up starts are purely a display convention and do not mean the two kernels launched simultaneously.

The merged summary records `align_requested`, `align_resolved`, `align_reason`, and per-rank `offset_applied_ns` and `host_bracket_slack_ns`. Always check which alignment actually resolved before interpreting cross-GPU overlap.

## Summary and Next Chapter

From a binary header to a readable timeline, you can now verify warp identity, event pairing, cycle deltas, nanosecond deltas, and cross-rank offsets step by step. The next chapter returns to the machine-instruction layer to compare SM90 and SM120 and explain what evidence is needed to support a new architecture.

[Previous · 10](10-cupti-injection-and-cache.md) · [Next · 12](12-sm90-vs-sm120-and-extending.md)
