# 8. Agent Interface and Schemas

## 8.1. The Compact Structured Summary (`show --agent`)

Coding Agents operate under tight context budgets. Running `aiket trace --agent` or `aiket show OUT --agent` prints a single compact JSON document (typically 1.5–2.5 KB, strictly targeting under 4 KB) formatted with one line per top-level section.

Key top-level sections:

| Key | Purpose |
| :--- | :--- |
| `version` | Schema version (currently 1). |
| `kernel`, `grid`, `block` | Target kernel symbol and launch geometry. |
| `kernel_span_us`, `drain_tail_us` | Total observed span and epilogue drain tail. |
| `effective_sm_clock_mhz`, `clock_drift_pct`, `anchored_sms` | Clock calibration health. |
| `gpr_delta`, `fidelity_status`, `issues` | Measurement trustworthiness summary. |
| `suggested_capacity`, `overflow_guidance` | Emitted when overflow or ring wrap occurs; steers toward `reg-sum` or `ring`. |
| `device` | GPU name, SM count, and peak memory bandwidth (GB/s). |
| `multi_gpu` | Present on multi-rank captures: per-rank spans, overflow counts, DRAM pct, `focus_rank`, `max_straggler_ratio`. |
| `hardware_utilization` | Anchored PM summary, `hw_sol` four-segment breakdown, and top dip attribution. |
| `pc_stalls` | Top stalled PCs with short reason, SASS snippet, leaf line, and nearest user caller. |
| `warp_roles` | Descriptive grouping of local warps by observed phase activity. |
| `top_bottlenecks` | Top 2–3 phases by total time with `p50`/`p95`/`max`, hardware means, and source snippet + caller. |
| `reg_summary` | Present for `reg-sum` / `reg-last` captures: accumulated cycles, counts, and active-time share. |
| `async_in_flight` | Async wait summary including `wait_decomposition` (`total = hidden + exposed`). |
| `bubbles` | `bubble_ratio_pct`, top gap, truncation scope, and `uncovered_source_hints` when >= 20% uncovered. |

## 8.2. Offline Post-Mortem Query Interfaces

When an agent needs deeper detail from an existing capture, prefer AIKET's built-in read-only Post-Mortem Queries over writing ad-hoc Python parsing scripts:

| Command | Output |
| :--- | :--- |
| `aiket show OUT --stalls [--top 15] [--json]` | Full `pcsamp.json` stall-reason histogram and Top-N stalled PCs with SASS, leaf line, and caller frame. |
| `aiket show OUT --phases [--top N] [--json]` | Full `phase_stats` table sorted by `total_ns` descending (`count`, `total_ms`, `p50`/`p95`/`max`/`min` ns, `p50_cycles`). |
| `aiket show OUT --tail [--top 10] [--json]` | Full `launch_tail`, `largest_exit_gap`, `tail_ctas`, and `work_groups` coverage/last-exit records. |
| `aiket show OUT --pm-window START_US:END_US\|tail [--json]` | Aligned `pm.json` samples sliced over a relative microsecond window or the final drain tail, plus window mean metrics. |
| `aiket inspect OUT --pc 0xSTART-0xEND [--json]` | SASS instructions inside a PC range with instruction category, lineinfo, covering sites, and PC stall counts. |
| `aiket inspect OUT --around 0xPC [--window 20] [--json]` | SASS context centered on a single PC (`N` instructions before and after). |

## 8.3. Capture Directory Layout and File Schemas

A completed capture directory (`OUT/`) contains:

| File | Required | Contents |
| :--- | :--- | :--- |
| `trace.bin` (or `.bin.gz`) | Yes (timeline/reg) | Raw per-warp binary slabs (32 B header + 8 B records). |
| `launch.json` | Yes (timeline/reg) | Kernel symbol, grid/block/cluster, device name/UUID/SM count, rank, host monotonic/realtime launch and sync timestamps. |
| `patched.json` | Yes (timeline/reg) | Splice report: backend, register counts, slab bytes, sites, warnings, optional `async_bindings`, `sass`, `sass.encoding` v1, `probe_layout` v1, `probe_barriers` v1. |
| `summary.json` | Written by `trace`/`decode` | Full decoded summary (single-rank or `merged_multi_gpu_trace`). |
| `sites.json` | Written by `trace` | Reusable site plan contract for Multi-Pass Refinement (`--sites`). |
| `pm.json` | Optional (`--pm`) | Periodic PM Sampling records, metric definitions, clock anchors, and optional `pass_captures`. |
| `pcsamp.json` | Optional (`--pcsamp`) | Uninstrumented PC Sampling stall histogram and per-PC reason counts. |
| `overview.json`, `overview_summary.json` | Optional (`--overview` / `--kernel auto`) | Raw and normalized CUPTI Activity multi-kernel breakdown and inter-kernel gap totals. |
| `ranks/` | Multi-GPU / runtime | Per-rank `trace_*.bin`, `launch_*.json`, `pm_*.json`, `pcsamp_*.json`, and `overview_*.json`. |
| `patched.cubin` | Runtime / offline splice | Patched executable image generated for the capture. |

## 8.4. Additive Versioning and Degradation Rules

All capture and summary schemas evolve additively with explicit `version` fields:

- New diagnostic sections (such as `hw_sol`, `probe_barriers`, `reg_summary`, or `uncovered_source_hints`) are added alongside existing fields without breaking older keys.
- Readers check optional sections explicitly and degrade cleanly by reporting `unknown` or issuing a warning instead of failing or guessing.
- When `summary.json` predates newer diagnostic fields (for example, `bubble_stats`, `warp_roles`, or `hw_sol`), `show --agent` transparently recomputes from the raw trace without overwriting the legacy saved summary.
