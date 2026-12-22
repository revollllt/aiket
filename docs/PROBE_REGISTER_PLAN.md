# Choosing a register budget for probe writeback

**SM90 SASS recorder.** The default remains immediate stores at `+0` GPR.
Both experimental schedules now check the two clock lifetimes separately.
An optional Python policy can raise the **register count per thread** for
the whole kernel when doing so enables additional pairs at the same
theoretical occupancy. The [H100 results](#h100-results) show why equal
occupancy alone gives too little information to predict timing error.

## Direct launch API

Run this in the owning CUDA context before an ordinary, non-clustered
launch. Supply the actual block thread count and dynamic shared memory in
bytes. This example uses 128 threads, zero dynamic shared memory and the
default function attributes.

```python
from pathlib import Path

from aiket.instrumentation.occupancy import cuda_occupancy
from aiket.standalone import optimize_standalone

report = optimize_standalone(
    Path("U.cubin"), Path("sites.json"), Path("patched.cubin"),
    probe_schedule="deferred", extra_registers="auto",
    occupancy=cuda_occupancy(128, 0),
)
print(report["extra_registers"], report["register_selection"])
```

Pass `optin_shared_bytes` and `carveout` to [`cuda_occupancy`](../aiket/instrumentation/occupancy.py)
when the launcher overrides those function attributes. Prepare a new image
when the device, context, function settings or launch configuration changes.
Use the original register count for graph replay, cooperative launches and
clusters. The caller knows whether a runtime launch uses those modes.

The selected `extra_registers` remains an integer. The optional
`register_selection` object (version 1) records the reason and, when
queried, the tested increase and original and candidate blocks per SM.
When the candidate loses capacity, these numbers describe the **rejected**
image. `probe_schedule` always describes the emitted one. Without an
occupancy query, automatic selection stays at +0.

The CLI accepts a numeric `--extra-registers N` for explicit experiments.
An integer fixes the budget before site placement. It performs no residency
check and allows testing a new pair across a scoreboard wait, even at +0.
Automatic selection is limited to the Python path above.
[CUPTI restricts CUDA calls inside callbacks](https://docs.nvidia.com/cupti/13.5.1/main/main.html).
Keep module loading and occupancy queries out of the injector.

## 1. Reuse registers at +0

A and B are resolved sample boundaries in the original instruction stream.
W is the boundary where the stores begin. The original scheduler required
two free GPRs and two free predicates throughout A to W. Only the first
clock and guard need to survive the instructions before B.

```text
                 A                 B                   W
original code    |-----------------|-------------------| continues
clock A, guard A [=====================================] store A, retire
clock B, guard B                   [===================] store B, retire
```

[The scheduler](../aiket/instrumentation/schedule.py) preserves existing
pairs and their assignments. On a GPR or predicate shortage, it computes
the unavailable sets for [A, B) and [B, W) separately. B also excludes
[`Scratch.unavailable_at(W)`](../aiket/instrumentation/scratch.py).
A excludes everything B does. Choose A first, then a distinct register
and predicate for B. This works when B equals W too.

The [CFG and liveness](../aiket/isa/flow.py), [physical holds](../aiket/isa/hazards.py)
and [per-PC register caps](../aiket/isa/roles.py) are shared across trials.
Include source and destination tuples, predicate guards, pending reads and
writes with or without a scoreboard slot, tensor operands and future fences.
Keep the two-register tail reservation. Both samples stay live through
their respective store source reads. Recheck the full span if W follows a
blocking NOP or the final HGMMA. An extra GPR cannot free a predicate,
a store barrier or an accumulator held by an asynchronous instruction.

### Example from the H100 arithmetic kernels

The archived kernels from job 1172209 have 40 consecutive FFMAs and
128 threads per CTA. The following sets show usable GPR indices at +0 with
zero window shift. The last column measures feasibility before the timing
and residency checks. No code depends on these PCs.

| Kernel and original GPR count | A → B | Free for A at +0 | Free for B at +0 | Smallest predicted increase |
| --- | --- | --- | --- | --- |
| Short, 22 | `0x1f0 → 0x470` | {18, 19} | {18, 19} | 0, existing pair |
| Short, 22 | `0x1e0 → 0x470` | {18} | {18, 19} | 0 with separate lifetimes |
| Short, 22 | `0x180 → 0x470` | ∅ | {18, 19} | Ineligible at any d due to `LDC.64` |
| Persistent, 28 | `0x220 → 0x4a0` | {16, 21} | {16, 21} | 0, existing pair |
| Persistent, 28 | `0x210 → 0x4a0` | {21} | {16, 21} | 0 with separate lifetimes |
| Persistent, 28 | `0x1c0 → 0x4a0` | ∅ | {16, 21} | +1 makes R26 available to A |

## 2. Select the smallest increase for the most eligible pairs

1. [Place the probes](../aiket/instrumentation/standalone.py) once at +0. Keep the resolved
   PCs, event order, capacity, payloads and overflow mode fixed. An unsafe
   original site still fails explicitly. Only ordinary stop-mode records
   without stored payloads can pair.
2. Start from the tighter +0 plan. Try +1 through +4 only for outstanding
   GPR shortages. Require static allocation and a known
   `MAXREG_COUNT`. Stay within that limit and 255. Kernels using
   [`USETMAXREG`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-setmaxnreg)
   can reassign registers within a CTA, so the entry count cannot grant
   additional registers to a particular warp.
3. Preserve the earlier pairs, their registers and all sample boundaries.
   Keep the existing straight-line, predicate and writeback-slot checks.
   For **new pairs, including those recovered at +0**, automatic selection
   skips any interval where an instruction in [A, W) has a wait mask
   intersecting `Scratch.occupied_slots(pc)`. Moving a store past such a
   wait may lose overlap. The static test cannot tell if the wait actually
   stalled. Growth also excludes pending CTA barriers.
4. Retain distinct improvements only. [Encode and relocate](../aiket/instrumentation/relocation.py)
   a fresh image for the plan with the most pairs, breaking ties by smaller
   growth. Reparse its register count and check residency. On rejection try
   the next plan, ending at +0. Encoding and relocation errors propagate.
   This is a stable greedy pairing in PC order. It never trades an existing
   pair for another one.

## 3. Check residency for the actual launch

Outside timed rounds, load the original and candidate images in the same
context. Check the [loaded function attributes](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html)
against the expected register counts and require unchanged static shared
and local memory. Call
[`cuOccupancyMaxActiveBlocksPerMultiprocessor`](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__OCCUPANCY.html)
with the launch's thread count and **dynamic shared bytes**. Accept an
increase only if both results are positive and equal. A failed query
or missing evidence keeps +0.

[Allocation granularity](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#calculating-occupancy)
depends on the target. At 128 threads, changing 32 to 33 GPRs on the
tested H100 changed the limit from 16 to 12 CTAs/SM at zero dynamic shared
memory. Both images admitted 6 CTAs/SM at 32 KiB. A register count alone
cannot make this decision. [Achieved occupancy](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
also depends on work distribution and timing.

## 4. Evaluate measurement error

Compare the [writeback schedules](LOW_PERTURBATION_PLAN.md#3-evaluate-local-perturbation)
at fixed sites and inputs. Check outputs, event order, per-warp visits and
original SASS. Separate kernel timing with A/B from local diagnostics with
P/A/B/Q. Compare both to their own controls.

* **Local behavior.** Record P before the last input load and Q after the
  output store. Compare with P/Q alone. Check `PA + AB + BQ = PQ` on each
  visit and measure p50 and p95 cycles, iteration spacing, warp spread and
  CTA duration. The P/Q probes also perturb the kernel.
* **Allocation.** Change just the declared count on native and instrumented
  images with identical kernel text. Compare immediate, deferred and
  interleaved stores at the same count separately.
* **Ranking.** Use [paired timings](../aiket/analysis/fidelity.py).
  Each round executes a shuffled order followed by its reverse. With
  `gap = test latency − reference latency`, compute
  `bias = instrumented gap − native gap` **within each round**. Bootstrap
  whole rounds for 95% intervals on the medians. The noise band is the
  95th percentile of the absolute difference between duplicate native gaps.
  Count a reversal only if both intervals clear the band in opposite
  directions. Intervals overlapping the band are unknown. Compare biases
  even if the ranking agrees. Use native timings for optimization decisions.

## H100 results

**Coverage.** Enumerating 2,209 overlapping intervals in two arithmetic
kernels preserved all 1,640 existing pairs and recovered 82 of 168
scratch-limited intervals at +0. The remaining 86 could pair at +1.
Job 1182499 verified all 168 new pairs with identical outputs and complete
events at 16 CTAs/SM. All 86 positive cases crossed a potential scoreboard
wait and the final policy leaves them at +0. Another 317 windows lacked a
placeable endpoint and 84 crossed an unsupported instruction. These counts
describe these two cubins. Across 27 pressure variants, separate lifetimes
recovered 1,301 of 4,330 scratch-limited intervals. Of those, 798 crossed
a potential wait. Only 503 passed the automatic wait check.

**Local cost.** At the last FADD in the persistent kernel, separate
lifetimes at +0 shortened A–B by 34 cycles and lengthened B–Q by 34.
The enclosing P–Q median changed by 1 and 0 cycles on the two devices
(jobs 1182384 and 1182387, 16 visits). At the first FADD, moving the
store past a pending load wait instead increased P–Q by about 34 cycles.

**Policy check.** Across 30 register-pressure windows at two dynamic
shared-memory sizes, capacity alone allowed 39 increases. Of these, 26
crossed a potential wait. In 21 of the 26 cases the instrumented kernel
took longer on both devices (jobs 1182436 and 1182507). The count-only
control showed no resolved increase on either device for any of the 39.
This observation motivated the conservative wait check. In two fresh runs
(1182540 and 1182546), each device selected +1 for 13 cases, kept +0 for
40 potential waits and rejected 7 remaining capacity drops. The 13 selected
cases had median A–B and B–Q changes of −34 and +34 cycles respectively.
The median change in P–Q was zero on both devices. Four of the 13 windows
had a higher P–Q p95 on both devices.

**Does the wait check matter at +0?** For each pressure kernel and wait
position we chose the longest newly available pair, breaking ties by
earliest start. At 132 CTAs, 17 of 18 windows with a potential wait were
slower with deferred stores on both devices (1182640 and 1182692).
The median P–Q increase was 34 cycles. The 11 windows without such a wait
had zero median change in P–Q. This motivated applying the same wait
check to both kinds of automatic retries.

**Ranking.** At 16 visits per persistent CTA and the first FADD, capacity
alone biased the persistent-minus-short gap by +0.5280 and +0.5275 µs.
Automatic selection kept immediate +0 in that interval. The bias fell to
+0.271 and +0.256 µs, with a paired decrease in absolute error of about
0.272 µs on each device. Native medians on both cards were 2.688 µs for
the short kernel (8.75 TFLOP/s, 13.06% MFU) and 5.728 µs for the persistent
kernel (4.11 TFLOP/s, 6.13% MFU). Each task uses 87 FP32 operations and
MFU uses the [67 TFLOP/s H100 SXM peak](https://www.nvidia.com/en-us/data-center/h100/).
Across five workload and site combinations and six sizes per device,
50 comparisons agreed in direction and 10 were unresolved. None met the
reversal criterion. On a separate FFMA-only interval that actually used
+1, the paired change in absolute ranking error relative to fixed +0 had
a median of zero on each card. These results support keeping automatic
growth experimental.

**Grid size.** With 270,336 tasks held fixed, that FFMA-only +1 choice at
528 persistent CTAs increased P–Q by 10.5 and 16.75 cycles relative to
fixed +0 (1182569 and 1182692). At 1,056 CTAs the changes were +26 and
+1 cycles with both intervals including zero. A potential wait is only
one source of perturbation. The selector does not model contention.

**Independent controls.** Repeating the [72 warpgroup conditions](HGMMA_PROBE_PLAN.md#5-h100-results)
on two devices gave 42/72 pre/post disagreements with immediate stores
and 0/72 with deferred stores. Changing only 154 to 155 declared GPRs
preserved 1 CTA/SM and changed no deferred majority winners. Deferred
samples still disagreed with post-drain registration in 8/72 conditions
on each device (1182334 and 1182362). This experiment observes completion
order. Tensor Core arbitration remains unresolved.

**FA3.** Offline replay of 16 FA3 configurations retained identical
binaries and sites. The kernel uses `USETMAXREG` and already declares
168 of 168 registers. In eight deferred configurations, 94 fallbacks hit
a span restriction, 20 lacked a qualifying commit and eight lacked a
following site. None would benefit from increasing the entry count.

A separate scan of 55,836 straight-line register-arithmetic intervals per
FA3 version found four new +0 pairs. All start at the same `IMAD.X`, which
waits on the source-read slot of an earlier `STSM`. The other 27 shortages
in each version required predicates. On H100 (1182657 and 1182692), both FA3 versions
at sequence lengths 3,072, 3,712 and 4,096 gave the same local result for
the longest new pair. Using the same registers and 14 probe words, moving
the stores shrank A–B from 53 to 13 cycles but increased P–Q from 198 to
208 cycles. P/Q alone measured 118 cycles. Automatic mode retains immediate
stores for all four new windows. Of 24 version comparisons at those four
sites, 20 preserved the native ordering and four were unresolved.
