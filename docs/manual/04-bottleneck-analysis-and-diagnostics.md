# 4. Bottleneck Analysis and Diagnostics

## 4.1. Multi-Kernel Breakdown and Launch Overhead

Before profiling inside a single kernel, multi-kernel workloads should separate kernel execution time from Launch Overhead and Inter-Kernel Gap. Running `aiket trace --overview --agent -o OUT -- ./workload` collects CUPTI Activity records (`CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL`, falling back to `KERNEL` when unavailable) in one pass and reports:

- `window_span_us`: Elapsed time from the first kernel start to the last kernel end.
- `busy_us`: Union of active kernel execution intervals (overlapping streams counted once).
- `inter_kernel_gap_us` and `inter_kernel_gap_pct`: Idle GPU time between consecutive non-overlapping kernels.
- Per-kernel `launches`, `total_us`, `avg_us`, `min_ns`/`max_ns`, `share_pct`, `grid`, `block`, `regs_per_thread`, `static_smem_bytes`, and `dynamic_smem_bytes`.

If `inter_kernel_gap_pct` dominates, optimizing a single kernel's inner loop will yield limited end-to-end gain; focus on host launch batching, CUDA Graphs, or kernel fusion instead.

## 4.2. Four-Segment SOL and Dip Attribution

When `--pm` is enabled and anchored to the warp timeline, AIKET divides the kernel execution window into four segments inside `hardware_utilization.hw_sol`:

1. `prologue_ramp`: Initial ramp-up before steady-state SM/pipe activity is reached.
2. `steady_active`: Sustained interior execution window. `steady_means` summarizes key pipes (Tensor Active, L2 throughput, DRAM throughput, long scoreboard stalls, and NVLink TX/RX when active) so ramp and tail do not dilute steady-state efficiency.
3. `mid_dips`: Transient drops inside the active window where the primary utilization metric falls significantly below steady state. Each dip lists its offset window, metric snapshot, and `top_active_phases` from the overlapping warp timeline.
4. `epilogue_drain`: Final drain tail after steady execution ceases.

By contrasting `l2_throughput_pct` against `dram_throughput_pct` and `tensor_active_pct`, agents distinguish L2-bound, HBM-bound, compute-bound, and stall-dominated phases without guesswork. AIKET reports the measured numbers directly rather than prescribing a single rigid label.

## 4.3. Async Pipeline and Hidden vs Exposed Latency

On SM90 kernels with TMA and WGMMA instructions, `async_trace` links producer operations, barrier checks, and successful wait returns on the same warp into structured visits. For each wait visit, `wait_decomposition` breaks down wall time into:

$$
\text{total\_span} = \text{hidden} + \text{exposed}
$$

$$
\text{exposed} = \text{pre\_issue\_wait} + \text{post\_issue\_wait}
$$

- **Hidden Latency (`hidden`)**: Cycles during which asynchronous work progressed while the warp executed useful instructions or overlapped other operations.
- **Exposed Latency (`exposed`)**: Cycles during which the warp stalled waiting for completion—split into waiting before the producer/consumer issue (`pre_issue_wait`) and waiting after issue until return (`post_issue_wait`).

A large `exposed` ratio points toward prefetching earlier, deepening pipeline stages, or overlapping independent work; a large `hidden` ratio indicates the pipeline is already effectively overlapped and attention should shift elsewhere. Unproven dependencies and ambiguous slot reuse remain explicitly marked as unknown.

## 4.4. Warp Specialization, Load Imbalance, and Uncovered Regions

- **Warp roles (`warp_roles`)**: Groups local warps that share similar observed phase footprints (for example, TMA producer warps vs WGMMA consumer warps vs epilogue warps), reporting warp count and activity shares. Note that descriptive role labels never constrain dependency matching.
- **Tail Latency and Load Imbalance (`launch_tail`, `work_groups`)**: Reports `kernel_span_us`, `drain_tail_us`, `observed_ctas` vs `expected_ctas`, `exit_ctas`, `peak_active_sms`, `time_weighted_active_sms`, and `largest_exit_gap`. In multi-GPU captures, `multi_gpu` reports per-rank spans and `max_straggler_ratio`.
- **Uncovered regions (`bubbles`)**: Computes `bubble_ratio_pct`—the fraction of warp active time outside instrumented intervals. When `bubble_ratio_pct >= 20.0` and embedded SASS metadata is present, `show --agent` automatically appends `uncovered_source_hints` with dominant instruction kind and ready-to-use `--range` flags. When warps overflowed or truncated, `bubbles` sets `scope: recorded_window_only` so partial timelines are not misread as complete kernel coverage.

## 4.5. PC Stall Taxonomy and Differential Profiling

When `--pcsamp` is collected, `pcsamp.json` records hardware warp-scheduler stall counts per PC across standard reasons including `long_scoreboard` (global/TMA latency), `short_scoreboard` (shared-memory/local dependency), `wait` (fixed-latency/DEPBAR wait), `barrier` (CTA/named barrier sync), `mio_throttle` (SMEM/LSU/SFU queue pressure), `math_pipe_throttle`, `drain`, `no_instruction`, and `not_selected`.

To compare two versions of a kernel side by side, run `aiket compare BASELINE CANDIDATE [--rank N] [--json]`. It aligns named phase latencies (signed cycle and nanosecond deltas), overview span and tail deltas, `hw_sol_delta` when PM data exists, and shifts in top PC stalls. On multi-GPU captures, both `show --agent` and `compare` default to the slowest rank unless `--rank N` is specified.
