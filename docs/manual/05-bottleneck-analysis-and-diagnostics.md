# 5. Bottleneck Analysis and Diagnostics

A diagnostic narrows the next question. For example, a late exit identifies a CTA to inspect. To explain the exit, check whether that CTA started late, received more work or spent longer on comparable work. A warp wait measured during the same period is a lead to investigate.

## 5.1. Workload time and inter-kernel gaps

`aiket trace --overview --agent -o inventory -- ./workload` aggregates CUPTI kernel activities without patching the binary. [The overview](../../aiket/analysis/overview.py) sorts by cumulative duration and reports launch counts, average and extreme durations, geometry, resources and `dropped_records`.

Consider three recorded intervals in µs, [0, 8), [5, 12) and [15, 20).

| Field | Value | Calculation |
| --- | ---: | --- |
| `window_span_us` | 20 | Last end minus first start |
| `total_kernel_us` | 20 | Sum of durations, 8 + 7 + 5 |
| `busy_us` | 17 | Union of recorded kernel intervals, 12 + 5 |
| `inter_kernel_gap_us` | 3 | Window minus union |
| `inter_kernel_gap_pct` | 15 | 100 × 3 / 20 |

The sum happens to equal the span because overlap and the gap each last 3 µs. Per-kernel `share_pct` uses the sum. A window without recorded kernels might contain a copy, host work, synchronization or missing records. Check the activity drops and a system timeline before attributing it to launch overhead.

## 5.2. Device utilization and headroom

![Five 5 µs windows illustrate device headroom. Two waits with different issue times illustrate the split between hidden and exposed cycles.](figures/fig5-bottleneck-models.svg)

*Figure 5. Independent worked examples. The device windows on the left and the CTA cycle counts on the right cannot be added together.*

[PM analysis](../../aiket/analysis/pm.py) clips sample durations to the observation window. For `hw_sol`, the utilization `u` of a sample is the maximum of the available primary-pass tensor activity, L2 throughput and DRAM throughput percentages, clamped to [0, 100]. If none apply, the selected primary metric supplies the value. The contribution to headroom is `duration × (1 − u/100)`.

The active threshold is 70% of the largest relevant pipe p95, clamped between 20% and 50%. The first and last samples reaching that threshold bound the active window.

| `timeline_us` | `loss_breakdown_us` | Samples assigned |
| --- | --- | --- |
| `prologue_ramp` | `ramp` | Before the first active sample |
| `steady_active` | `steady_underutil` | Interior samples outside qualifying dips |
| `mid_dips` | `mid_dips` | Contiguous interior runs below threshold lasting at least 5 µs by default |
| `epilogue_drain` | `drain` | After the last active sample |

A gap longer than the larger of 5 µs and three requested sampling intervals splits a run. If no sample reaches the threshold, the implementation puts the sampled time in the steady bucket and reports no interior dips. That convention does not establish steady execution. `steady_means` weights the available values of each metric by time. The separate `dips` list uses the selected primary metric and its own threshold. Its phase overlaps identify concurrent work, with no proof of cause.

In Figure 5A, the five bins contribute 4, 1, 4, 1 and 4 µs. The result is 14 µs of headroom in 25 µs. This integral measures distance from a utilization ceiling. A different pipe may be limiting, so it cannot predict 14 µs of recoverable latency.

## 5.3. Asynchronous waits

A wait interval has two observations on one consumer warp. Linking it to an operation requires additional evidence. TMA matching uses barrier addresses and generations. WGMMA matching uses collective groups. A producer can be on another warp. Matching names or overlapping times alone are insufficient.

[`summarize_async_waits`](../../aiket/analysis/async_trace.py) uses the latest marker in the last confirmed group. Let `m` be that issue or commit cycle, `b` the wait entry and `e` the successful return. When `m ≤ e`, the per-visit split is

```text
hidden          = max(0, b − m)
pre_issue_wait  = max(0, m − b)
post_issue_wait = e − max(b, m)
exposed         = pre_issue_wait + post_issue_wait = e − b
total_span      = hidden + exposed
```

In Figure 5B, issue at 100, wait at 160 and return at 200 give 60 hidden and 40 exposed cycles. In the second case the consumer waits at 100 and the producer issues at 130. The 100 exposed cycles split into 30 before issue and 70 after it.

A long pre-issue interval suggests checking when the producer became ready. A long post-issue interval suggests checking overlap, dependencies and consumer scheduling. The latter includes all time up to the observed return. It cannot isolate hardware service, queueing or result visibility. Likewise, `hidden` does not establish that every intervening cycle did useful work. Unconfirmed waits can still have measured durations but lack a supported split. The per-visit identities need not hold after taking separate medians.

## 5.4. Unusual intervals, tails and coverage

- **Findings.** [The findings analysis](../../aiket/analysis/findings.py) compares an occurrence with comparable peers. Inspect its CTA, warp, event, measured time, typical value, attribution grade and proposed check. A peer comparison cannot flag uniformly slow CTAs. Also inspect where most recorded warp time went. Overlapping findings must not be summed.
- **Work distribution.** `work_groups` compares observed site counts by local warp. `warp_roles` groups observed activity descriptively. Compare like work before treating an unusually long interval as an imbalance. Zero hits at a site do not establish an idle CTA.
- **Tail.** `launch_tail.drain_tail_ns` spans first to last observed CTA exit. `median_to_last_exit_ns` starts at the median exit. `largest_exit_gap` locates a gap in the exit sequence. None alone measures wasted time. A stream of successive CTAs can produce a long first-to-last spread with high SM activity.
- **Uncovered time.** `bubble_stats` describes time outside the union of recorded ranges for included warps. A high `bubble_ratio_pct` can reflect useful unmarked work. With sufficient metadata, the compact summary can offer `uncovered_source_hints` at 20% or above. Respect `recorded_window_only` on partial data. Use `inspect --uncovered` for static candidates, then confirm dynamic behavior with a new capture.

## 5.5. Stalls and comparisons

Use `show --stalls` to read the sample counts and dropped samples. Then use `inspect --around` to look at the stalled instruction and its potential producers. Common starting points follow the [Nsight Compute stall categories](https://docs.nvidia.com/nsight-compute/ProfilingGuide/).

| Reason | Next check |
| --- | --- |
| `long_scoreboard` | Outstanding dependency on a memory operation through L1TEX |
| `short_scoreboard` | Dependencies on MIO operations, often shared memory |
| `wait` or `barrier` | Fixed-latency dependencies or synchronization with other warps, respectively |
| `mio_throttle` or `math_pipe_throttle` | Queue pressure and the surrounding instruction mix |
| `not_selected` | Another eligible warp may have issued. Check scheduler utilization first. |

`aiket compare A B` matches phases by name and reports B minus A where comparable. Read the comparability notes before the deltas. Check membership, count, instruction changes and attribution. Device headroom and stall comparisons require the corresponding evidence on both sides. For multi-rank inputs, default selections may refer to different slowest ranks. Pass `--rank N` to hold the rank fixed. [Chapter 11](11-cli-examples-and-transcripts.md) shows a comparison in which only the probes changed.

---

[Manual](index.md)  ·  [Previous](04-timing-telemetry-and-overhead-model.md)  ·  [Next](06-probe-sites-and-plan-contract.md)
