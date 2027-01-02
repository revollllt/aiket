---
name: optimize-kernel
description: Use AIKET to collect or inspect NVIDIA kernel traces, including Attention stages, MegaMoE tails, per-warp waits and version comparisons. Reuse a capture, profile declared events or start with automatic probes.
---

# Optimize GPU Kernels with AIKET

## 1. Choose the Right Tool First

| Question | Tool |
| :--- | :--- |
| Roofline, occupancy, register spills, L2/HBM bandwidth, coalescing, bank conflicts | **NCU / benchmark** (start here for macro bottlenecks) |
| CTA coverage, SM balance, co-residency, tail skew, warp roles, async overlap, cross-warp waits, diff vs. reference | **AIKET** |

Keep the uninstrumented production binary (`U.cubin`). Check correctness and benchmark it first. Pick one hypothesis and the cheapest measurement that could disprove it. For a simple kernel, start with throughput against the roofline. Use the default capture for a first look or `--auto cta` if only launch balance matters.

## 2. Choose a capture path

### When the caller owns the kernel launch

For [MLA decode](../../../examples/mla_decode/README.md), run `python3 examples/mla_decode/run.py mla_decode.cubin` after building the matching image. Add only `--use-profiler` to record the last run. Use a fresh `--out-dir OUT` if `mla_trace_out` already exists. Open `OUT/trace.pftrace` in [Perfetto UI](https://ui.perfetto.dev) and check `aiket show OUT --agent`. The default shape should yield 64 warps, eight static sites, 1,600 ranges and zero instants. Verify `qk_scores`, `softmax_weights` and `pv_reduce` for each KV index starting at zero, then one `normalize_output` range without a payload per warp. Check unmatched boundaries, overflow and numerical error.

In the [Python wrapper](../../../examples/mla_decode/wrapper.py), set `wrapper.plan(blocks=16, num_kv=8, use_profiler=True)`. Keep the same `wrapper.run(q, k, v, pages)` for warmup and the checked run. Each profiled launch clears its buffer. Call `wrapper.export_trace("trace.pftrace")` after the checked run. `wrapper.reset_profiler()` invalidates it. Benchmark with the default `use_profiler=False`. Keep external injection separate from direct profiling.

### When an external application launches the kernel

For [FlashAttention-3](../../../examples/flashattention3/README.md) and [Llama 1B](../../../examples/llama1b/README.md), run the same workload with and without `--use-profiler`. The wrapper skips warmups and checks one captured launch. Keep the same library, weights, inputs and optional site plan in both calls. The defaults use scoped events in each example’s `events.cuh` and checked compiled occurrences in `occurrences.json`. Verify paired range boundaries and zero instants. For the reviewed builds expect 11 labels across 17 static FA3 ranges and six labels across 16 static Llama ranges. Review `--range NAME=file:line@OCC/TOTAL-line@OCC/TOTAL` against the exact build if line counts change. Use `--auto-ranges` only when generic SASS ranges are wanted. For separate task-level Llama analysis, compare consumer entries to the worker queues and inspect loader index payloads. A loader can visit the same slot more than once.

Choose event scopes with a result or a dependency to observe. In the example defaults, never bracket only an issue or commit instruction. Follow both FA3 GEMMs through their own waits. Inspect crossing ranges on the additional tracks of the same warp. For Llama, distinguish the QKV store completion from the logits source buffer release. Include interleaved work in elapsed times and avoid summing overlapping or nested intervals.

If a matching capture exists, start with `aiket show OUT --agent` (or `--brief`). For a new capture, use the target symbol and the existing workload command, preserving its arguments, launch geometry, routing and working directory. Pass `--pm` when you also want in-process 1 MHz CUPTI PM Sampling (`--pm-preset default` packs up to 20–25 hardware curves in 1 single pass via `TriageCompute`: `SM Active`, `Tensor`, `Inst Exec`, `FMA/ALU/SFU(XU)/Uniform` pipes, `L1TEX`, `SMEM Wavefronts`, `L1→XBAR/TMA`, `L2 Throughput & Hit Rate`, `DRAM Total/Read/Write`, `Active Warps`, `Regs/SMEM Allocated`, `NVLink TX/RX`, plus `L1 Hit Rate / Active CTAs / DSMEM / Long & Short Scoreboard Stalls` on CUDA 13.3+; `--pm-preset minimal` keeps the legacy 4 pipes; `--pm-preset full` rotates additional 1-pass configs across consecutive synced launches without NCU replay) aligned to the warp timeline with 4-segment hardware SOL breakdown (`prologue_ramp` / `steady_active` / `mid_dips` / `epilogue_drain`) and dominant-pipe dip attribution. Choose a fresh output directory. Do not ask the user to select PCs, site IDs, warps, roles, capacity or register counts. Respect explicit markers or a requested plan. A capture needs an authorized GPU environment. A JIT launch cannot be previewed without a cubin.

```bash
out=$(mktemp -d "${TMPDIR:-/tmp}/aiket.XXXXXXXX") &&
  python3 -m aiket trace --overview --agent -o "$out" -- "${workload[@]}"
python3 -m aiket trace --agent --kernel "$kernel" --pcsamp --pm -o "$out" -- "${workload[@]}"
# Or let --kernel auto pick the top kernel from a zero-patching overview pass:
python3 -m aiket trace --agent --kernel auto --pcsamp --pm -o "$out" -- "${workload[@]}"
```

For multi-kernel workloads (such as Triton attention or linear attention pipelines), start with `aiket trace --overview --agent -o OUT -- ./workload` (single-pass CUPTI Activity API, zero cubin patching, zero replay) to list per-kernel duration shares, launch counts, register/SMEM usage, and inter-kernel launch gaps, or pass `--kernel auto` to auto-select the highest-duration kernel for in-kernel instrumentation.

Here `kernel` is the target symbol and `workload` is the original Bash argument array, including the executable. Use the workload's Python environment with the intended AIKET checkout importable. The examples below abbreviate `python3 -m aiket` as `aiket`. Pass `--agent` on `aiket trace` (or `aiket show OUT --agent`) to emit a compact `< 4 KB` single-JSON diagnostic brief directly without verbose ASCII tables. Pass `--pcsamp` (or `--auto pcsamp`) to run a single uninstrumented CUPTI PC Sampling pre-pass (`pcsamp.json`) that weights automatic site selection by real hardware stall counts (including out-of-line mbarrier retry loops) and surfaces Top-5 PC stall reasons (`long_scoreboard`, `wait`, `barrier`, `mio_throttle`, etc.) in `--agent`; omit `--pcsamp` (or add `--pcsamp-continuous`) for concurrent multi-stream/multi-GPU launches where kernel serialization is undesirable. For multi-GPU persistent kernels (such as MegaMoE) whose workload launches more than once, pass `--skip-launches 1` so one-time CUPTI/splicer initialization finishes on the warmup launch instead of skewing cross-rank arrival times (and tune `--pcsamp-period` or `AIKET_PCSAMP_HW_MB` / `AIKET_PCSAMP_SCRATCH_MB` for multi-millisecond kernels). Return the capture path. Check the actual symbol, rank, grid and coverage. If the caller wants a plan only, use the offline preview when a cubin is available. Do not launch a workload for that request.

### When to add detail

1. Check `placement`, `fidelity`, `work_groups.coverage` and `launch_tail` for each rank. The default honors discoverable AIKET macros, then uses a SASS skeleton if none exist. The implicit skeleton and `--auto ranges` may drop whole ranges and dependent observations on scratch allocation conflicts. Check `patched.json` for final IDs, PCs, reasons and missing evidence. Omitted `--capacity` auto-fits `1019` slots (`8,192 B/warp`) or `123` slots (`1,024 B/warp`) across both standard and compact slabs. High-UR / 7-UP saturated kernels (such as MegaMoE) automatically use the compact 2-UR / 0-UP slab (`slab_mode: compact`). When `+0` GPR reuse is exhausted on a non-`USETMAXREG` kernel, AIKET automatically uses occupancy-neutral SM register-file headroom (`--extra-registers auto`, zero occupancy loss).
2. Use `work_groups.tail` and `work_groups.last_exit_ctas` separately. Check the number of CTAs used for exits (`launch_tail.exit_ctas`) against those observed. Compare entry lag and duration against other CTAs with the same observed site counts per local warp. Matching counts do not prove equal tasks. If retry visits obscure a useful grouping, rerun only the analysis with `aiket show OUT --brief --work-sites IDS` on one raw capture. Pass comma-separated IDs from that capture.
3. For Attention, inspect `aiket show OUT --async --brief` and repeat with `--cta X,Y,Z` for a peer and a late CTA. Check the actual same-visit boundaries in the existing events before adding clocks. WGMMA waits and EX2 windows alone cannot identify a full Softmax. If the budget omitted TMA or first MMA boundaries and they would decide the next edit, use a separate `--auto async` capture. A missing role or iteration may need a targeted source range or payload.
4. For MegaMoE, report late exits, ties and participation independently per rank. Obtain the routing and task counts for this input before attributing a tail to expert imbalance. If a final barrier could hide the cause, measure arrivals or task IDs with a safe targeted layout. For a templated C++ kernel, check for an opt-in recorder in the library. AIKET's `--backend source` requires a C-linkage kernel. Treat recompiled instrumentation as a separate experiment.

For a multi-rank capture, `aiket show OUT --agent`, `--pipeline`, and `--async` automatically focus on the slowest rank (override with `--rank N`). For `--work-sites`, select a single `OUT/ranks/trace_TAG.bin` or `.bin.gz` by its paired `launch_TAG.json`. Do not pool clocks or combine evidence from different binaries.

Stop if the required evidence cannot be obtained safely. Do not silently replay a workload, escalate register budgets, infer performance from the instrumented span, or copy/patch AIKET's own source files to bypass a safety refusal.

- **Level 0 — Automatic discovery** (supported SM90 and SM120 binaries)
  ```bash
  aiket trace --kernel NAME -o OUT -- ./workload             # runtime splice (skeleton)
  aiket trace --kernel NAME --pcsamp --pm -o OUT -- ./workload  # PC-stall guided sites + PM + timeline
  aiket trace --cubin U.cubin -o OUT -- ./workload           # offline splice
  aiket trace --kernel NAME --auto ranges -o OUT -- ./workload  # Paired SASS boundaries only
  aiket trace --kernel NAME --auto cta -o OUT -- ./workload  # CTA lifetimes only (0 interior probes)
  ```
  Explicit `--auto` forces `skeleton` even when macros exist. It considers contiguous arithmetic runs in kernels without reachable MMA, TMA, LDGSTS or LDSM. Check `auto_resolution.opcode_counts` in `patched.json` for address arithmetic.
  Use `--auto ranges` for intervals without instant events. Set the budget with `--max-auto-ranges N` (default 8). The default skeleton, ranges and async capacity is 1024 records per warp. CTA mode records only lifetimes. For an offline preview, run `aiket trace --cubin U.cubin --dry-run -o OUT`. Compare `sites.json` with `patched.json`, including actual PCs, omissions and warnings. A successful splice does not establish dynamic coverage. Only test extra GPRs as a separate experiment on eligible kernels.
- **Level 1 — Declare events in CUDA**. Include `aiket_markers.cuh`. Use a direct [scoped enum](../../../docs/manual/06-probe-sites-and-plan-contract.md#64-source-declarations-and-marked-images) before the calls in the same file.
  ```cpp
  enum class Event { score, epilogue };
  // Inside the kernel
  AIKET_BEGIN(Event::score, iter);
  compute_score(iter);
  AIKET_END(Event::score);
  AIKET_BEGIN(Event::epilogue);
  normalize_and_store_output();
  AIKET_END(Event::epilogue);
  ```
  Use unique member names up to 128 bytes. Omit explicit values, underlying types, macro wrappers and conditional compilation. Close a range before reusing its member. Each call takes at most one payload. Count two static sites per range against the 63-site limit. Repeated visits reuse those IDs. The lower-level `AIKET_INSTANT` accepts a distinct enum member and uses one site. Existing `AIKET_START("phase", iter)`, `AIKET_END("phase")`, `AIKET_POINT("pt")`, bare names, sync anchors and numbered markers still work.

  For an external launch, compile the original image with `-lineinfo` and check requested lines, resolved PCs and payload bindings before recording.
  ```bash
  aiket trace --cubin U.cubin --source kernel.cu --out-dir OUT --dry-run
  aiket trace --cubin U.cubin --source kernel.cu --out-dir OUT -- ./workload
  ```
  Default `--backend sass` works from the original `U.cubin` and skips compiler-hoisted pre-barrier setup on proven straight-line paths. Check the actual register delta in `patched.json`. For complex C++ payloads, opt into `--backend source` with `--nvcc-command` or `--compile-commands` and note the effects of recompilation. For template-heavy builds needing deterministic anchoring on clean `U.cubin`, use numbered markers, compile a companion `M.cubin` with `-DAIKET_ENABLE=1 -lineinfo` and pass `--marked M.cubin`.
- **Level 2 — Explicit sites, `aiket inspect`, incremental multi-round probing, and SASS payloads** (surgical inspection):
  Run `aiket inspect OUT_OR_CUBIN --uncovered [--kind sfu,fp_math,sys_mem,memory,sync] [--by-sass] [--json]` to map source lines (or contiguous SASS semantic blocks automatically when a binary lacks `-lineinfo`) to instruction categories (`wgmma`, `tma`, `sfu`/`MUFU.EX2`, `fp_math`, `reduce`, `sys_mem`, `memory`, `sync`, `control`), template/unroll copy counts (`hot_copies` lists the top PC islands by stall count), and optional `pcsamp.json` stall hotspots with ready-to-use `--range` flags. Use `--range NAME=[FILE:]START[@OCC]-END[@OCC]`, `--range NAME=0xSTART-0xEND` (half-open hex PC range), `--mark NAME=[FILE:]LINE[@OCC][@addr|@reg=EXPR]`, `--mark NAME=0xPC[@addr|@reg=EXPR]`, `--sync`, or `--payload NAME=R<n>|UR<n>|R<e>:R<o>|UR<e>:UR<o>|mem_addr`. Keep `--range`, `--mark` and `--sync` separate from `--source`. A SASS capture can supply `OUT/sites.json` for reuse with the same build. A source recording has no reusable binary placement plan. To incrementally add non-MMA/TMA stages (such as `exp`, `rescale`, or `epilogue`) onto an existing skeleton without recompilation, pass `--sites ROUND1` (or `--sites ROUND1/sites.json`) together with `--range`/`--mark`/`--sync` (incremental runs inherit `auto_*` capacity `>= 1024` by default, or pass `--capacity N` from `suggested_capacity` when Round 1 overflowed, with `--probe-schedule packed` available for compatible payload-free stop plans). Offline, omit `--kernel` or match its symbol exactly. JIT checks the full intercepted symbol. With `--marked`, put payload bindings in the reviewed plan and omit `--payload`.

## 3. Read, Visualize, and Compare

```bash
aiket show OUT --agent                           # Compact ~1.5-2.5 KB Agent summary (PM dips, bubbles, Top-5 bottlenecks + source snippets)
aiket show OUT --stalls [--top 15] [--json]      # Full pcsamp.json stall-reason histogram and Top-N stalled PCs
aiket show OUT --phases [--top N] [--json]       # Full phase_stats table sorted by total_ns
aiket show OUT --tail [--top 10] [--json]        # Full launch_tail, work_groups tail/last_exit_ctas, straggler details
aiket show OUT --pm-window 0:200|tail [--json]   # Aligned pm.json samples over START_US:END_US or tail
aiket show OUT                                   # Fidelity banner + phase latencies + PM utilization + CTA work + tail
aiket show OUT --pipeline                        # Measured SM-cycle ASCII pipeline (--cta X,Y,Z|tail, --rank N)
aiket compare BASELINE_OUT CANDIDATE_OUT         # Side-by-side diff, same kernel symbol only unless --same-kernel (multi-GPU slowest rank or --rank N, hw_sol_delta, Top PC Stalls, --json)
aiket inspect OUT --uncovered                    # Map source lines ↔ SFU/ALU/WGMMA/TMA + PC stalls + ready --range flags
aiket inspect OUT --pc 0x21500-0x21910 [--json]  # SASS window with lineinfo, covering sites, and PC stalls
aiket inspect OUT --around 0x21600 --window 20   # SASS window centered on a single PC
aiket ui                                         # Open once and drop capture directories into the local viewer
aiket ui sparse fine --combine --task-key tile   # Compare different layouts of the same work
aiket report OUT -o run.aiket.jsonl.gz           # Predecode to share or keep. aiket ui also caches its own decodes (--no-cache bypasses that)
aiket report OUT -o OUT/report.html              # GPU → SM → CTA → warp → original SASS
aiket export OUT --ui-json OUT/ui_trace.json     # Hierarchical Rank→SM(lanes)→CTA→Warp + CS2R/STG SASS + grouped PM JSON
aiket export OUT -o OUT/trace.pftrace            # Perfetto binary timeline
```

Prefer these built-in offline post-mortem queries over writing ad-hoc Python scripts to parse `summary.json`, `pcsamp.json`, `patched.json`, or `pm.json`.

In the [local viewer](../../../GETTING_STARTED.md#local-timeline-viewer), use **Reconstruct passes** only for the same input, original binary and launch geometry. Select a unique payload marker per rank and local warp for dynamic queues. Follow stripes to the measured source pass before interpreting the cycles. **Tensor active** is device-wide. **WGMMA / µs** bins confirmed groups by their earliest first probe. Inspect clock sensitivity before inferring overlap.

Start with the **Findings** rows: each is one recorded interval, CTA or SM furthest above the median of this launch, with its excess and share. `show --agent` carries the top two in `findings.items`, and `findings.unchecked` says what to capture before reading an absence as good news. A kind that the recorded code can never show, such as a WGMMA gap without WGMMA, is left out. An excess is not a cause or a saving, and a cost that every CTA pays is never an item, so also read `top_bottlenecks`. The viewer shows the code with the most warp time in the same rows, and `findings.largest` in `summary.json` holds it. Color is the kind of work from the SASS. A collapsed SM or CTA row stacks the share of warp time of each kind. Only solid intervals are measured. Before using a delta from `compare --json`, check `comparability.comparable`.

Use the tree for successive or overlapping CTAs. Add marks around unresolved work and export [warp tasks](../../../GETTING_STARTED.md#warp-tasks-across-profiling-passes) with `aiket report FINE --pass COARSE --task NAME=0xPC-0xPC -o tasks.html`. Use each layout’s resolved original PCs. For dynamic queues, add `--task-key MARK` only for a verified, unique work-ID payload at task entry. Repeat it for different roles. When CTA completion runs after the last task, stop before its observed entry with `--task-end PC`. Use `--task-names FILE` for display labels only. Compare the ordered shared boundaries within each task. Striped refinements use estimated positions. Inspect both patched SM clock reads, stores and any fallback with **Expand SASS**. Report mixed instruction windows as inclusive elapsed time.

The offline report accepts an optional `--title`. Its SM map links to the selected CTA and its warp intervals. With `--pm` captures, check the device sample window and anchor uncertainty before comparing the curves to a wait. **All ranks** uses a separate time origin for each rank. **Export figure** draws a selection, finding or time window as SVG or PNG.

1. **Check record coverage.** Inspect `fidelity`, the backend, GPR delta, shifted sites, truncated histories, ambiguous clocks, mixed-SM CTAs and calibration fallbacks. For overflow or wrap, `--brief` supplies a trial `suggested_capacity`. If complete histories would change the decision, use that capacity in a separate run with the same layout, then verify coverage again.
2. **Read exit times separately from work.** Start with `launch_tail`, `work_groups` and `visit_dynamics`. A unique `largest_exit_gap` gives the number of CTAs after that gap. Check their IDs with `--brief --top N`. This can reflect waves or late entry. Check rank-local clocks and host alignment slack before comparing devices. Legacy `equal_work_tail` groups by range count. SM activity uses the observed peak as denominator.
3. **SM90 asynchronous waits.** On a single capture with bindings, use `aiket show OUT --async --brief` or inspect `async_summary` in `summary.json` / `show --agent` (including per-visit `wait_decomposition`: `total_span = hidden + exposed`, with `exposed = pre_issue_wait + post_issue_wait`, to distinguish hidden overlap from exposed pipeline stalls). Check the selected CTA, `inference` and `findings`. Inspect `representative_visit` or `max_wait_visit` with `--async --cta X,Y,Z --visit K` and the same bindings. The default example may differ from the tail. Keep unconfirmed dependencies and slot reuse unknown. See [explicit bindings](../../../GETTING_STARTED.md#async-waits-and-slot-reuse) for expert overrides.
4. **Inspect individual intervals.** Click an instruction or its Control comment to inspect the original word, register sources and possible waits (`patched.json` → `sass.encoding` v1). If fidelity flags a deferred CTA barrier, compare the sampled and written sites in `probe_barriers` v1. A probe store can move the wait. Stall counts and inferred warp priority cannot establish elapsed time. Match event ordinals in `aiket show OUT --select "$TOKEN"`. Add `--peers W` for a unique named interval. Use `report --cubin U.cubin` for older captures with a matching cubin identity.
5. **Measure perturbation & zero-STG precision mode.** For long loops where you already narrowed down 1–5 hot ranges and need near-zero perturbation with $O(1)$ memory (`32 + 8*K` B/warp, 0 in-loop `STG`), use `--record-mode reg-sum` (accumulates `sum_cycles`, `count`, and `pct_of_active_warp_cycles`, written once at EXIT) or `--record-mode reg-last` (keeps last iteration `(t_start, t_end)`). Pass the narrowed ranges directly via `--range NAME=0xSTART-0xEND` (or line ranges) without hand-writing JSON. On `USETMAXREG` warpgroup-specialized kernels (such as FA3 and MegaMoE), AIKET automatically discovers allocated-but-unused GPRs inside the active role's post-`TRY_ALLOC` dominator scope at `+0` static GPRs (and flushes only on that role's EXITs). For SASS timelines in stop mode, the recorder shares adjacent 32-bit END and START sites of different ranges at the same unshifted PC when END has no payload. Keep `patched.json` with the trace. Its `record_encoding.kind = shared_end_start` maps one physical START to both logical endpoints in order and keeps the payload on START. Count physical slots for capacity and logical events for coverage. On SM90 and SM120, try `--probe-schedule sink` for eligible tag-only and 32-bit UR or GPR payload sites. Verify the raw register bits and decoded addend. For an overwritten GPR check that the snapshot follows the clock before the original update. Inspect `probe_schedule.sunk` and `fallback`. Follow `elect_pc`, optional `prepare_before_pc`, `writeback_pc` and any separate `wait_before_pc` and `advance_before_pc` through `probe_layout.insertions`. Check `elect_stall` and any `offset_stall` together with the intervening original instructions. Check the unconditional store-read wait, guarded advance and overflow sentinel. Encoded stalls alone do not measure savings. The direct Python wrapper accepts `probe_schedule="sink"`. Check [per-probe overhead](../../../tools/probe_bench/README.md) independently of matched kernel timings. For timeline captures on SM90, compare `--probe-schedule immediate` (default) vs `sink` (keeps `CS2R` and any GPR snapshot at the sample PC and sinks `STG` downstream while hiding `ELECT` latency) vs opt-in `packed` (deduplicates shared boundaries and compacts isolated SM90 `WARPGROUP.DEPBAR.LE` pairs into uniform 8-byte `STG.E.64` slots). Supply [paired device timings](../../../GETTING_STARTED.md#measurement-perturbation) with `aiket report OUT --timings pairs.csv -o OUT/report.html`. Check latency deltas and candidate ranking reversals. Without matched runs, overhead stays unknown.

## 4. Interpret the requested workload

- **Attention**. Report MMA boundaries separately from the reduction and exponentiation windows. Check the flow from scores to row maxima, shifted exponentials, row sums and the subsequent MMA. A lone `MUFU.EX2` or a gap between two waits does not establish a complete softmax. Interleaved iterations can overlap.
- **MegaMoE**. Show per-rank exit spread, latest CTA entry lag and duration, then compare arrivals at the same synchronization point when recorded. A common exit can hide earlier stragglers. Without a verified task mapping, do not assign an expert to a CTA. A single launch cannot establish request p99.
- **Report** the measured scope, the most relevant observation, its limitations and one experiment that distinguishes competing explanations. If the existing trace answers the question, stop collecting.

## 5. Validate & Harden

- Change one variable at a time. Verify numerical equivalence and warmed, order-swapped timing on **uninstrumented `U`**; report **latency (µs), TFLOPS, and MFU** with measurement scope.
- Record one result per change, e.g. `{"result":"unknown"}`. Use `good` for a correct improvement beyond noise, `bad` for incorrect output or a clear slowdown, and `unknown` for inconclusive evidence.
- If AIKET refuses a site, consult [docs/isa_notes/](../../../docs/isa_notes/README.md), isolate a minimal CPU reproducer, generalize by ISA/CFG invariant (never by kernel name, PC, register, or shape), and add CPU regression tests before GPU verification.
