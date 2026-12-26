# 9. Agent Interface and Schemas

Use the capture directory as the unit of analysis. For a small first response run `aiket show OUT --agent`. Keep the directory available for targeted queries. The compact response deliberately omits much of the record.

![The trace buffer, launch metadata and probe report form one capture. Optional telemetry augments the agent summary, offline queries and visual report.](figures/fig9-saved-capture.svg)

*Figure 9. A saved binary capture supports several consumers. A summary alone cannot supply an arbitrary SASS window or reconstruct every visit.*

## 9.1. What to retain

| File | Producer and contents | Why keep it |
| --- | --- | --- |
| `trace.bin` | Runtime, per-warp headers and records | Reconstruct visits and intervals. The reader also accepts `trace.bin.gz`. |
| `launch.json` | Runtime, grid, block, device, rank and time brackets | Recover dimensions, placement context and cross-rank alignment. |
| `patched.json` | Instrumentation backend, site map and physical layout | Interpret IDs and byte offsets. Newer binary reports may also contain the original SASS, async bindings, register decisions and probe layout. |
| `summary.json` | Decoder, derived statistics | Consult phase distributions, diagnostics and fidelity without expanding every event. |
| `sites.json` | Binary placement or plan extraction, when produced | Inspect or extend a plan. Check the emitted sites in `patched.json` before interpreting a capture. |
| `patched.cubin` | Prepared or runtime-generated image | Inspect the actual instrumented binary when available. |
| `pm.json` | Optional PM collector | Align metric windows and examine sample provenance. |
| `pcsamp.json` | Optional uninstrumented prepass | Inspect sampled PC counts, reasons and dropped samples. |
| `overview.json`, `overview_summary.json` | Separate Activity collection and its summary | Identify the selected kernel. An overview-only directory has no warp trace. |
| `ranks/` | Per-process buffers, launch metadata and available telemetry | Retain every participating rank. A top-level buffer may represent only the first rank. |

Use a fresh directory for each experiment. Do not mix a buffer with a report from another splice. The [capture loader](../../aiket/timeline/capture.py) uses the physical stride and site table from the report.

## 9.2. Read the compact response

`show --agent` emits one JSON object, formatted across multiple lines. Parse the entire object. Its size depends on symbol length, selected phases, available telemetry and findings. Never truncate it at a fixed byte count. `trace --overview --agent` produces an overview object instead.

| Field or group | Interpretation and next action |
| --- | --- |
| `version`, `kernel`, `grid`, `block` | Confirm the response type and target. The agent response version is 1. |
| `fidelity_status`, `issues`, `gpr_delta` | Check data loss, attribution risks and register changes before using durations. |
| `kernel_span_us`, `drain_tail_us` | Recorded launch span and first-to-last CTA exit spread. Check `show --tail`. |
| `effective_sm_clock_mhz`, `anchored_sms`, `clock_drift_pct` | Inspect conversion quality. A null drift does not establish a constant frequency. |
| `findings.items`, `findings.unchecked` | Investigate unusual occurrences. The unchecked map gives reasons a comparison could not be made. |
| `top_bottlenecks`, `warp_roles` | Look for stages with substantial aggregate warp time, including uniform costs that do not appear as outliers. |
| `bubbles` | Check coverage, partial windows and possible `uncovered_source_hints` before adding probes. |
| `async_in_flight` | Read the CTA selection, inference method and matched tracks when available. Inspect a single visit for producer context. |
| `hardware_utilization`, `pc_stalls` | Inspect PM alignment, metrics, dips and sampled PCs separately. These are different observations. |
| `reg_summary` | Register sums and counts for supported aggregate recordings. No individual visit distribution can be recovered from a sum. |
| `device`, `multi_gpu` | Device capabilities, per-rank spans and the selected `focus_rank` when applicable |
| `suggested_capacity`, `overflow_guidance` | Hints on loss. Check the memory budget and whether fewer sites or aggregation would suffice. |

For example, a consumer can request the tail only after checking the response type and status.

```bash
aiket show OUT --agent > agent.json
python3 -c 'import json, sys; r = json.load(sys.stdin); print(r["fidelity_status"], r["issues"])' < agent.json
aiket show OUT --tail --top 3 --json
```

A finding in the compact output may include `kind`, `range_us`, `excess_us`, `grade`, `detail` and `cta_exit_vs_median_us`. The full [findings record](../../aiket/analysis/findings.py) can also retain the CTA, SM, warp list, event reference, observed cycles and reason for the grade. `excess_us` is a peer difference. It cannot be added across overlapping occurrences.

## 9.3. Select a rank deliberately

For a merged capture the [agent response and offline queries](../../aiket/analysis/agent_summary.py) default to the rank with the largest recorded span. `compare` chooses independently on each side unless given `--rank N`. Check rank identity before explaining a change.

```bash
aiket show OUT --agent --rank 2
aiket show OUT --tail --rank 2 --json
aiket compare BASE CANDIDATE --rank 2 --json
```

The merged summary and merged Perfetto output include all ranks. Detailed debug JSON from a multi-rank directory describes the first sorted capture. To decode a specific buffer, pass that buffer and its corresponding `--meta` and `--launch` files to `decode`. The [CLI dispatcher](../../aiket/__main__.py) also supports CTA and SM filters. A filtered observation cannot establish a launch-wide tail.

## 9.4. Versioning and missing evidence

A single-launch `summary.json` currently uses `schema_version: 2`. The compact agent response and several nested sections have separate versions. A multi-rank summary uses `kind: merged_multi_gpu_trace` and a `ranks` collection. Dispatch on shape and version before reading fields. Ignore unfamiliar additions and distinguish absent information from measured zero.

Where raw records survive, `show --agent` can recompute older summaries that lack role, coverage or PM information and derive missing findings. The saved summary stays unchanged. A missing original listing, unresolved dependency or absent PM sample cannot be reconstructed from aggregate times. Keep that limitation visible to the next reader.

---

[Manual](index.md)  ·  [Previous](08-binary-patching-and-runtime-injection.md)  ·  [Next](10-cli-reference.md)
