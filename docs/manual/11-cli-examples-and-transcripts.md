# 11. CLI Examples and Command Transcripts

The commands below use `python3 -m aiket` from a checkout. Blocks with a `$` prompt preserve the full text returned by the indicated command. The inputs come from two sources.

- **Archived GPU captures.** `COARSE`, `FINE` and `FA3` stand for the `coarse`, `fine` and `detail-pm-5000` directories from H100 run 1193907. `MOE` denotes the eight-rank `peer-1/trace` capture from run 346756. The commands read those files offline. The raw captures are not distributed with the manual.
- **CPU fixtures.** `DEMO` and `REG` are synthetic inputs from the repository tests. They illustrate schemas and arithmetic. They carry no hardware performance claim.

The capture recipes need a suitable GPU host, a workload and matching binaries. They are labeled separately from the offline transcripts. Use a fresh output directory for each run.

## 11.1. Choose the right launch

```bash
aiket trace --overview --agent -o inventory -- ./workload
aiket trace --kernel NAME --auto pcsamp --pm -o detail -- ./workload
```

The first recipe ranks kernels. Replace `NAME` with one of the symbols. The second invokes the program twice, first for uninstrumented PC Sampling and then for a trace with PM enabled. To let AIKET choose the highest cumulative duration, use `--kernel auto` in the second recipe and omit the separate overview. That still requires three program invocations in total.

The following JSON comes from the [overview test input](../../tests/analysis/test_postmortem_and_overview.py) passed through `summarize_overview` and `format_overview_agent`. It is a formatter example. Two launches of `k_hot` account for 600 of 800 µs of cumulative kernel duration, or 75%. The gap occupies 20% of the 1,000 µs window.

```json
{
  "version":1,
  "mode":"overview",
  "device":0,
  "rank":0,
  "activity_kind":"concurrent_kernel",
  "total_kernels":2,
  "total_launches":5,
  "window_span_us":1000.0,
  "busy_us":800.0,
  "total_kernel_us":800.0,
  "inter_kernel_gap_us":200.0,
  "inter_kernel_gap_pct":20.0,
  "dropped_records":0,
  "top_kernel":"k_hot",
  "kernels":[{"name":"k_hot","launches":2,"total_us":600.0,"avg_us":300.0,"min_us":290.0,"max_us":310.0,"share_pct":75.0,"grid":[132,1,1],"block":[256,1,1],"regs_per_thread":128,"static_smem_bytes":16384,"dynamic_smem_bytes":0},{"name":"k_small","launches":3,"total_us":200.0,"avg_us":66.67,"min_us":60.0,"max_us":75.0,"share_pct":25.0,"grid":[4,1,1],"block":[128,1,1],"regs_per_thread":40,"static_smem_bytes":0,"dynamic_smem_bytes":0}]
}
```

The PC collector needs a running target. A request to sample an offline image stops before opening the CUBIN.

```console
$ python3 -m aiket trace --cubin U.cubin --auto pcsamp --pm --dry-run -o preview
--pcsamp / --auto pcsamp requires runtime mode (omit --cubin)
```

## 11.2. Inspect stalled PCs without a GPU

From the repository root, create the demo capture once in a fresh directory with the [test fixture](../../tests/analysis/test_postmortem_and_overview.py).

```bash
python3 - <<'PY'
from pathlib import Path
from tests.analysis.test_postmortem_and_overview import _write_minimal_capture

directory = Path("DEMO")
directory.mkdir()
_write_minimal_capture(directory)
PY
```

```console
$ python3 -m aiket show DEMO --stalls --top 2
PC Stalls: demo_kernel (stalled=200 / total=500, dropped=3, period=128 cycles)
Reason Histogram:
  wait                              100   50.00%
  math_pipe_throttle                 80   40.00%
  long_scoreboard                    20   10.00%

Top 2 Stalled PCs:
PC          Stalled   Share Reason                 Location                     SASS
------------------------------------------------------------------------------------------------------------
0x140           120  60.00% wait                   demo.cu:12                   WARPGROUP.DEPBAR.LE gsb0, 0x0
0x120            80  40.00% math_pipe_throttle     demo.cu:11                   MUFU.EX2 R4, R4
```

The first PC accounts for 120 of 200 stalled samples. Its share is 60% of stalled samples, not 60% of kernel time. Three dropped samples are reported separately.

```console
$ python3 -m aiket inspect DEMO --pc 0x100-0x140
AIKET SASS Window: demo_kernel (0x100-0x140, 3 insns)
PC         Kind       Stalls Location                 SASS                                       Sites
------------------------------------------------------------------------------------------------------------
0x100      wgmma           - demo.cu:10               HGMMA.64x128x16.BF16 R0, desc              mma_loop
0x120      sfu            80 demo.cu:11               MUFU.EX2 R4, R4                            mma_loop
0x140      sync          120 demo.cu:12               WARPGROUP.DEPBAR.LE gsb0, 0x0              -
```

```console
$ python3 -m aiket inspect DEMO --around 0x120 --window 1
AIKET SASS Window: demo_kernel (0x100-0x140, 3 insns)
PC         Kind       Stalls Location                 SASS                                       Sites
------------------------------------------------------------------------------------------------------------
0x100      wgmma           - demo.cu:10               HGMMA.64x128x16.BF16 R0, desc              mma_loop
0x120      sfu            80 demo.cu:11               MUFU.EX2 R4, R4                            mma_loop
0x140      sync          120 demo.cu:12               WARPGROUP.DEPBAR.LE gsb0, 0x0              -
```

The two windows happen to return the same rows. The inspection includes 0x140, but the named range ends **before** the instruction at that PC. The uncovered query proposes a point on line 12.

```console
$ python3 -m aiket inspect DEMO --uncovered --top 2
AIKET Source-SASS Inspect: demo_kernel
Instructions: 3 total, 1 with lineinfo (wgmma=1, sfu=1, sync=1)
Showing 1 / 1 source blocks:
Location                     Kind      Insns Copies  Stalls Covered          Suggested Flag
----------------------------------------------------------------------------------------------------------------
demo.cu:12-12                sync          1      1     120 -                --mark sync_L12=demo.cu:12
```

To request that point on an actual compatible kernel, run `aiket trace --kernel NAME --sites BASE --mark sync_L12=demo.cu:12 -o extended -- ./workload`. A point named `sync_L12` is an ordinary mark. For a clock anchor choose `--sync`. This synthetic directory is for offline queries only.

## 11.3. Compare two probe layouts

![Run 1193907. Two wave_ex2 captures share the same endpoints. The fine capture adds a mark at 0x430. The observed median increases by 43 cycles.](figures/fig11-marker-comparison.svg)

*Figure 11. Positions along both strips are original instruction addresses. The timing observations are printed to the right. The two strips have the same PC extent.*

```console
$ python3 -m aiket show COARSE --agent
{
  "version":1,
  "kernel":"wave_ex2",
  "grid":[528,1,1],
  "block":[256,1,1],
  "kernel_span_us":22.75,
  "drain_tail_us":19.62,
  "effective_sm_clock_mhz":1983.369,
  "clock_drift_pct":0.13,
  "anchored_sms":132,
  "gpr_delta":0,
  "fidelity_status":"ok",
  "issues":[],
  "findings":{"items":[],"unchecked":{"long_wait":"Not checked: no two adjacent probes hold only a wait. Capture with --auto async or --sync."}},
  "device":{"name":"NVIDIA H100 80GB HBM3","sm_count":132,"hw_peak_bw_gbs":3352.3},
  "warp_roles":[{"warps":"0-7","warp_count":8,"recorded_pct":75.5,"top_phases":[{"phase":"Exp and FMA","pct":75.5}]}],
  "top_bottlenecks":[{"phase":"Exp and FMA","count":50640,"total_ms":14.608,"p50_ns":289,"p50_cycles":575,"p95_ns":291,"max_ns":294,"context":{"file":"waves.cu","line":21,"pc":"0x1b0"}}],
  "bubbles":{"warps_with_ranges":4224,"bubble_ratio_pct":24.5,"top_gaps":[{"gap_ns":75,"from_phase":"Exp and FMA","to_phase":"Exp and FMA","sm_id":124,"cta_id":[0,0,0],"warp_in_cta":5}],"uncovered_source_hints":[{"loc":"waves.cu:8-27","kind":"int_addr","flag":"--range int_addr_L8=waves.cu:8-27"}]}
}
```

The empty items list alone is insufficient. The unchecked entry explains why the agent could not isolate a long wait. The aggregate phase total is in warp-milliseconds. Warps ran concurrently during the 22.75 µs span.

<details>
<summary>Full terminal summary and two warp rows from CTA (0, 0, 0)</summary>

```console
$ python3 -m aiket show COARSE --pipeline --cta 0,0,0 --warps 0,1 --width 45 --top 1
AIKET Standalone Trace Summary [standalone_sm_clock]
==============================================================================
Fidelity & Health  ok  ·  standalone_sm_clock  ·  GPR Δ +0  ·  shifted sites 0
Kernel         : wave_ex2
Active warps   : 4224   Anchored SMs : 132   Effective SM clock : 1983.37 MHz
Events / Ranges: 101280 / 50640   Unmatched : 0   Overflow warps : 0

Phase Latencies (calibrated SM clock -> ns)
Phase                      Count        Min        p50        p95        Max   p50 cyc
--------------------------------------------------------------------------------------
Exp and FMA                50640     283 ns     289 ns     291 ns     294 ns       575
Clock coverage (launch): 132 fitted, 0 fallback SMs, 1978.6–1983.2 MHz (93 short-span excluded), median early-to-late change +0.13% (11 SMs)
Placement: manual

CTA & SM Work Distribution
CTAs  528 launched · 528 observed · 528 with activity markers · 0 without · 132 marked SMs
Active CTAs / SM  min 3  p50 4  max 5
Ranges / active CTA  min 64  p50 96  p95 128  max 128
Peak resident CTAs → SMs  1 → 132
Observed site counts by local warp (2/2 sites hit, useful work unknown): 528 complete hits, 0 unseen, 0 partial hits, 0 unknown
CTAs at last exit: 1 · at last complete hit: 1 · hit groups (size: count): {'105': 2, '106': 3}
CTA [524, 0, 0] · 256 hits · 6016 ns · 104 peers · duration Δ +0 ns · entry lag +10096 ns · typical [349, 0, 0]

Launch Tail & SM Balance
Observed warp lifetimes: 4224/4224, Peak active SMs: 132, time-weighted mean: 106.64 (80.8% of observed peak)
CTA exits — first-to-last: 19.62 us, median-to-last: 11.09 us, p90-to-last: 3008 ns · widest spacing: 544 ns (4 equal gaps, no unique split)
Last-exiting warp counts: {'tied': 528}
CTA [524, 0, 0] SM 32, W0/W1/W2/W3/W4/W5/W6/W7 tied, last recorded phase: Exp and FMA

Repeated-Visit Cycles (First vs Steady vs Last)
Phase | warps | med first | med interior | med last | med paired first Δ | med paired last Δ
Exp and FMA | 4224 | 573.5 | 572.5 | 572.5 | +2 | +0

Top 1 Slowest Instances
Phase                    Duration   Cycles   SM CTA          Warp  Payload
--------------------------------------------------------------------------
Exp and FMA                294 ns      577  121 175,0,0         5        0

Payload summary: 1 unique values (min=0, max=0, total=50640)

Kernel wave_ex2
SM 124 / CTA (0, 0, 0) / +200 SM cycles per col / [7, 5596)
     7      1407   2807   4207
     ┬──────┬──────┬──────┬──────┐
W0   EEE EE EEE EEEEEE EEEEEE EEE│
W1   EEE EE EEE EEEEEE EEEEEE EEE│
E Exp and FMA
Midpoint samples of instrumented SM-cycle intervals. Blank = unmarked.
```

</details>

```console
$ python3 -m aiket inspect COARSE --around 0x430 --window 1
AIKET SASS Window: wave_ex2 (0x420-0x440, 3 insns)
PC         Kind       Stalls Location                 SASS                                       Sites
------------------------------------------------------------------------------------------------------------
0x420      fp_math         - waves.cu:21              FFMA.FTZ R6, R7, -0.125, R6                Exp and FMA
0x430      sfu             - waves.cu:21              MUFU.EX2 R6, R6                            Exp and FMA
0x440      fp_math         - waves.cu:22              FMUL.FTZ R8, R6, 0.25                      Exp and FMA
```

The compiled instruction at 0x430 is `MUFU.EX2`. The fine capture's original placement plan contains an additional mark at that instruction. JSON represents the offsets as decimal integers.

```json
{
  "kernel": "wave_ex2",
  "sites": [
    {
      "site_id": 1,
      "original_pc": 432,
      "name": "Exp and FMA",
      "meaning": "Exp and FMA",
      "phase": "start"
    },
    {
      "site_id": 2,
      "original_pc": 1648,
      "name": "Exp and FMA",
      "meaning": "Exp and FMA",
      "phase": "end"
    },
    {
      "site_id": 3,
      "original_pc": 1072,
      "name": "Second half",
      "meaning": "Second half",
      "phase": "mark"
    }
  ],
  "resolution_mode": "manual"
}
```

For this image, an equivalent request for the extra point is `aiket trace --kernel wave_ex2 --sites COARSE --mark 'Second half=0x430' -o extra -- ./workload`. The archived comparison below uses the two existing captures.

```console
$ python3 -m aiket compare COARSE FINE
AIKET compare   A = baseline   B = candidate   Δ = B − A
NOTE  Both captures ran the same code with different probes. A delta can be probe cost, run-to-run variation or a different input.

Overview                                  A            B            Δ        Δ %
kernel_span_ns                        22752        23968        +1216     +5.34%
launched_ctas                           528          528           +0     +0.00%
active_ctas                             528          528           +0     +0.00%
idle_ctas                                 0            0           +0          —
active_sms                              132          132           +0     +0.00%
time_weighted_active_sm_pct            80.8         80.9         +0.1     +0.12%
drain_tail_ns                         19616        20640        +1024     +5.22%
median_to_last_exit_ns                11088        11680         +592     +5.34%
effective_sm_clock_mhz             1983.369     1983.902       +0.533     +0.03%
candidate_register_count                 11           11           +0     +0.00%

Latest active CTA                         A            B            Δ        Δ %
duration_ns                            6016         6336         +320     +5.32%
duration_vs_peer_p50_ns                   0          -32          -32          —

Matched phases by absolute change in p50 cycles
Phase                        Count A/B     p50 cyc A/B     Δ cyc        Δ %    p50 ns A/B    p95 ns A/B  Code       Attribution A/B
Exp and FMA                50640/50640         575/618       +43     +7.48%       289/310       291/313  same       measured/measured
Only in A  —
Only in B  —
```

Both captures recorded 50,640 visits. The median rose from 575 to 618 cycles and the observed launch span increased by 1,216 ns. The program text was identical, the observation plan changed and the runs were separate. This pair cannot distinguish probe cost from run-to-run variation. A performance comparison needs [matched uninstrumented runs](04-timing-telemetry-and-overhead-model.md).

## 11.4. Follow a phase into the tail

The FA3 capture has 132 CTAs of 384 threads. Its compact summary reports `caution` for a possible deferred barrier at probe code. Treat the times as observations of this instrumented launch.

```console
$ python3 -m aiket show FA3 --phases --top 2
Phases: _ZN7cutlass13device_kernelIN5flash11enable_sm90INS1_16FlashAttnFwdSm90INS1_25CollectiveMainloopFwdSm90ILi2EN4cute5tupleIJNS5_1CILi1EEES8_S8_EEENS6_IJNS7_ILi128EEESA_SA_EEELi128ENS_10bfloat16_tEfNS_4arch4Sm90ELb1ELb0ELb0ELb0ELb0ELb0ELb0ELb1ELb1ELb0ELb0ELb0EEENS1_21CollectiveEpilogueFwdISB_S9_SC_SE_Li256ELb0ELb0ELb0ELb0EEENS1_30DynamicPersistentTileSchedulerILi256ELi32ELb0ELb0ELb1EEEEEEEEEvNT_6ParamsE (2 / 8)
Phase                           Count   Total ms     p50 ns     p95 ns     max ns   p50 cyc
--------------------------------------------------------------------------------------------
wgmma_wait_3                   253952    10.0800         35         54        228        60
tma_wait_0                      16384     7.5293         59       5702       7065       101
```

`wgmma_wait_3` leads in aggregate time. `tma_wait_0` has a much longer p95 despite fewer observations. To check whether the last CTA ended there, inspect its final recorded phase.

```console
$ python3 -m aiket show FA3 --tail --top 2
Launch Tail: _ZN7cutlass13device_kernelIN5flash11enable_sm90INS1_16FlashAttnFwdSm90INS1_25CollectiveMainloopFwdSm90ILi2EN4cute5tupleIJNS5_1CILi1EEES8_S8_EEENS6_IJNS7_ILi128EEESA_SA_EEELi128ENS_10bfloat16_tEfNS_4arch4Sm90ELb1ELb0ELb0ELb0ELb0ELb0ELb0ELb1ELb1ELb0ELb0ELb0EEENS1_21CollectiveEpilogueFwdISB_S9_SC_SE_Li256ELb0ELb0ELb0ELb0EEENS1_30DynamicPersistentTileSchedulerILi256ELi32ELb0ELb0ELb1EEEEEEEEEvNT_6ParamsE span=457.98 us, drain_tail=5.92 us, observed_ctas=132/132, exit_ctas=132
Largest exit gap: {"ns": 704, "ties": 1, "later_ctas": 116}

Tail CTAs (2):
  {"cta_id": [11, 0, 0], "sm_id": 25, "entry_ns": 1798097021322881184, "exit_ns": 1798097021323338976, "duration_ns": 457792, "exit_lag_from_p50_ns": 1952.0, "last_warp_in_cta": 0, "last_phase": "tma_wait_3", "last_warp_evidence": [{"warp_in_cta": 0, "last_phase": "tma_wait_3", "status": "recorded"}], "last_warps_in_cta": [0]}
  {"cta_id": [106, 0, 0], "sm_id": 52, "entry_ns": 1798097021322881184, "exit_ns": 1798097021323338784, "duration_ns": 457600, "exit_lag_from_p50_ns": 1760.0, "last_warp_in_cta": 0, "last_phase": "tma_wait_3", "last_warp_evidence": [{"warp_in_cta": 0, "last_phase": "tma_wait_3", "status": "recorded"}], "last_warps_in_cta": [0]}

Work Groups Coverage: {"launched": 132, "hit": 132, "unseen": 0, "partial_hit": 0, "unknown": 0}
Last Exit CTAs:
  [11, 0, 0]
```

CTA (11, 0, 0) exits last. Its last recorded phase on warp 0 is `tma_wait_3`. A large aggregate or p95 elsewhere does not identify the phase on the last warp.

## 11.5. Check a PM window against the launch

The demo fixture has two samples overlapping the chosen tail.

```console
$ python3 -m aiket show DEMO --pm-window tail
PM Window: demo_kernel [80.00, 100.00] us (2 samples, alignment=anchored)
Means: dram_throughput_pct=10.0, sm_active_pct=20.0, tensor_active_pct=5.0

Offset us          sm_active_pc tensor_activ dram_through
----------------------------------------------------------
  80.00-90.00            20.00         5.00        10.00
  90.00-100.00           20.00         5.00        10.00
```

**An archived counterexample.** In the older FA3 summary, `hardware_utilization.window_ns` is absent. The current [window query](../../aiket/analysis/agent_summary.py) can estimate the origin from the first sample reaching 5% SM or tensor activity. The first sample in this file spans several seconds and ends about 135 µs before the first CTA entry. Its activity is high enough to select it. The following output is a reason to reject the window for attribution.

```console
$ python3 -m aiket show FA3 --pm-window tail
PM Window: _ZN7cutlass13device_kernelIN5flash11enable_sm90INS1_16FlashAttnFwdSm90INS1_25CollectiveMainloopFwdSm90ILi2EN4cute5tupleIJNS5_1CILi1EEES8_S8_EEENS6_IJNS7_ILi128EEESA_SA_EEELi128ENS_10bfloat16_tEfNS_4arch4Sm90ELb1ELb0ELb0ELb0ELb0ELb0ELb0ELb1ELb1ELb0ELb0ELb0EEENS1_21CollectiveEpilogueFwdISB_S9_SC_SE_Li256ELb0ELb0ELb0ELb0EEENS1_30DynamicPersistentTileSchedulerILi256ELi32ELb0ELb0ELb1EEEEEEEEEvNT_6ParamsE [437.98, 457.98] us (1 samples, alignment=anchored)
Means: dram_throughput_pct=0.01, l2_throughput_pct=0.02, sm_active_pct=7.27, tensor_active_pct=5.87

Offset us          sm_active_pc tensor_activ l2_throughpu dram_through
-----------------------------------------------------------------------
   0.00-4603184.94           7.27         5.87         0.02         0.01
```

The 4,603,184.94 µs sample span is incompatible with a localized reading of the last 20 µs. `alignment=anchored` means the clock mapping exists. It does not validate the window origin. For this capture, use the first measured CTA entry and the recorded launch span to select overlapping samples independently.

```python
import json
from pathlib import Path
from aiket.analysis.pm import fit_pm_clock, sample_windows

capture = Path("FA3")
tail = json.loads((capture / "summary.json").read_text())["launch_tail"]
pm = json.loads((capture / "pm.json").read_text())
clock = fit_pm_clock(pm)
if clock is None:
    raise ValueError("This comparison requires clock anchors")
origin = tail["first_cta_entry_ns"]
end = origin + tail["kernel_span_ns"]
for window in sample_windows(pm, clock, end - 20_000, end):
    print(round((window.start_ns - origin) / 1000, 2),
          round((window.end_ns - origin) / 1000, 2))
```

The five resulting sample intervals are in µs relative to the first CTA entry. Full bins can extend beyond the window edges.

```text
434.87 439.9
439.9 444.89
444.89 449.88
449.88 454.87
454.87 459.9
```

## 11.6. Read a register sum

For a narrow range whose original PCs and execution paths have been verified, the GPU recipe is

```bash
aiket trace --kernel NAME --range wait_k=0x0-0x10 --record-mode reg-sum -o totals -- ./workload
```

The following CPU example reproduces the [register-only decoder test](../../tests/instrumentation/test_reg_only.py). The fixture label `wait_k` is arbitrary. Its synthetic instruction sequence supplies no physical wait measurement.

<details>
<summary>Build REG from a synthetic two-warp buffer</summary>

```python
import json
from pathlib import Path
from aiket.isa import Control
from aiket.isa.emit import encode_exit
from aiket.placement.sites import StandaloneSite
from aiket.timeline.scan import HEADER, RECORD
from tests.fixtures.cubin import SpliceTestCase

control = Control(stall=2)
body = [
    ("FADD R0, R1, R2", control.apply(0)),
    ("FFMA R4, R0, R1, R2", control.apply(1)),
    ("EXIT", encode_exit(7, False, control)),
]
sites = [
    StandaloneSite(0, "wait_k start", name="wait_k", phase="start"),
    StandaloneSite(16, "wait_k end", name="wait_k", phase="end"),
]
words, report = SpliceTestCase().splice_kernel(
    90, body, sites, register_count=20, extra_registers="auto", record_mode="reg-sum"
)
slab = report["warp_slab_bytes"]
buffer = bytearray(2 * slab)
HEADER.pack_into(buffer, 0, 1000, 100, 0, 11000, 10100, 0)
HEADER.pack_into(buffer, slab, 1000, 0xFFFFFE00, 1, 11000, 0x2510, 0)
RECORD.pack_into(buffer, 32, 6000, 10)
RECORD.pack_into(buffer, slab + 32, 8000, 10)
root = Path("REG")
root.mkdir()
(root / "trace.bin").write_bytes(buffer)
(root / "launch.json").write_text(json.dumps({"grid":[2,1,1], "block":[32,1,1]}))
(root / "patched.json").write_text(json.dumps(report))
```

</details>

```console
$ python3 -m aiket show REG --agent
{
  "version":1,
  "kernel":"k",
  "grid":[2,1,1],
  "block":[32,1,1],
  "kernel_span_us":10.0,
  "drain_tail_us":0.0,
  "effective_sm_clock_mhz":1000.0,
  "clock_drift_pct":null,
  "anchored_sms":2,
  "gpr_delta":0,
  "fidelity_status":"ok",
  "issues":[],
  "findings":{"items":[],"unchecked":{"late_cta":"Not checked: 2 CTAs with a complete lifetime, and a comparison needs 4.","uneven_sm":"Not checked: 2 SMs ran CTAs, and a comparison needs 4."}},
  "record_mode":"reg-sum",
  "warp_roles":[{"warps":"0","warp_count":1,"recorded_pct":0.0,"top_phases":[{"phase":"wait_k","pct":70.0}]}],
  "top_bottlenecks":[{"phase":"wait_k","count":20,"total_ms":0.014,"p50_ns":800,"p50_cycles":800,"p95_ns":800,"max_ns":800,"context":{"pc":"0x0","sass":["> 0x0000: FADD R0, R1, R2","  0x0010: FFMA R4, R0, R1, R2"]}}],
  "reg_summary":{"wait_k":{"active_warps":2,"active_local_warps":[0],"total_count":20,"total_cycles":14000,"total_ns":14000,"pct_of_active_warp_cycles":70.0,"mean_cycles_per_visit":700.0,"mean_ns_per_visit":700,"p50_warp_sum_cycles":8000,"p95_warp_sum_cycles":8000,"max_warp_sum_cycles":8000,"p50_warp_sum_ns":8000,"p50_warp_count":10,"p50_warp_mean_cycles":800.0,"wrap_warning":false}}
}
```

The two sums are 6,000 and 8,000 cycles for ten visits each. `mean_cycles_per_visit` is 14,000 / 20 = 700. The per-warp means are 600 and 800. The decoder takes sorted index `n // 2`, so `p50_warp_mean_cycles` is 800. It has no distribution of the original twenty individual durations.

## 11.7. Inspect one rank

For a multi-process workload, run the launcher under a single tracing command. This example assumes eight participating processes, each with a warmup and a subsequent matching launch.

```bash
aiket trace --kernel NAME --auto cta --skip-launches 1 -o ranks-out -- torchrun --nproc-per-node 8 workload.py
```

The following query reads the archived MegaMoE capture. Selecting rank 2 keeps the question independent of which rank happened to run longest.

```console
$ python3 -m aiket show MOE --tail --rank 2 --top 2
Launch Tail: _ZN9deep_gemm22sm90_fp8_mega_moe_implILj128ELj7168ELj3072ELj64ELj6ELj8ELj128ELj256ELj128ELj7168ELj14336ELj7168ELj4ELj64ELj64ELj256ELj78ELj8ELf41200000ELb1ELj0ELb1ELb1ELb0ELb1ELj2ELb1ELj0ELj4ELb0ELb0ELj4ELb1ELj1ELj1ELb1ELj6144ELj7168ELj7168ELj3072ELj2ELj2ELj8ELj2ELj384ELj5ELj8EEEvPvPijNS_6layout9SymBufferIXT16_EEE14CUtensorMap_stS6_S6_PKfS6_S6_S6_S6_S8_Pm span=552.38 us, drain_tail=5.76 us, observed_ctas=78/78, exit_ctas=None
Largest exit gap: {"ns": 4992, "ties": 1, "later_ctas": 16}

Tail CTAs (2):
  {"cta_id": [13, 0, 0], "sm_id": 69, "entry_ns": 1797944676430330624, "exit_ns": 1797944676430882912, "duration_ns": 552288, "exit_lag_from_p50_ns": 5632.0, "last_warp_in_cta": 4, "last_phase": null, "last_warp_evidence": [{"warp_in_cta": 4, "last_phase": null, "status": "no_recorded_range"}], "last_warps_in_cta": [4]}
  {"cta_id": [0, 0, 0], "sm_id": 70, "entry_ns": 1797944676430330592, "exit_ns": 1797944676430882816, "duration_ns": 552224, "exit_lag_from_p50_ns": 5536.0, "last_warp_in_cta": 4, "last_phase": null, "last_warp_evidence": [{"warp_in_cta": 4, "last_phase": null, "status": "no_recorded_range"}], "last_warps_in_cta": [4]}

Work Groups Coverage: {"launched": 78, "hit": 0, "unseen": 0, "partial_hit": 0, "unknown": 78}
Last Exit CTAs:
  [13, 0, 0]
```

All 78 CTA lifetimes are observed. The last warp has no recorded range, and the work groups are unknown. You can report the last exit for this rank. You cannot identify the instruction that delayed it. The older summary prints `exit_ctas=None` for a missing field.

---

[Manual](index.md)  ·  [Previous](10-cli-reference.md)  ·  [Next](12-environment-and-troubleshooting.md)
