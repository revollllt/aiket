# 12. Environment and Troubleshooting

## 12.1. Which machine do you need?

| Operation | Requirements |
| --- | --- |
| Read an existing capture | Python 3.10 or newer with AIKET. The core uses the standard library. A saved listing enables offline SASS inspection. |
| Resolve or splice an offline binary | A compatible CUBIN and CUDA binary tools such as `nvdisasm` and `cuobjdump`. A source recorder build also needs the original compilation inputs and `nvcc`. |
| Collect a native trace | Linux, a supported NVIDIA device and driver, a CUDA toolkit with CUPTI headers and `libcupti.so`, a C++17 compiler and the target workload |
| Collect hardware samples | The profiling facilities and counters requested must be accessible on the selected device. Check the collector output and errors separately from the warp trace. |

From a source checkout, install with `python3 -m pip install -e .` in the intended environment, or run `python3 -m aiket` from the repository root. Check `python3 -m aiket --version` and `python3 -m aiket trace --help` before debugging injection. These commands check the Python entry point only.

[The runtime builder](../../aiket/runtime/profile.py) looks for a toolkit using `CUDA_HOME` or `CUDA_PATH`, then the location of `nvcc` on `PATH`. It looks for `cupti.h` and `libcupti.so` under `extras/CUPTI` or the toolkit's own include and library directories. It needs `g++` or `c++`. When a framework bundles another CUPTI version, check the toolkit chosen for the injector and the library selected at load time. The launcher can prepend the toolkit's CUPTI library to the child environment.

## 12.2. The program ran, but where is the trace?

1. **Check the mode.** An overview produces `overview.json` and `overview_summary.json`. A dry run never executes the target. A successful PC prepass followed by a failed splice may leave `pcsamp.json` without a binary trace. Keep that file, but do not assume a complete capture exists for `show`.
2. **Check the actual symbol.** Use `--overview` to discover names. A substring can select an unintended specialization. Compare grid, block, launch count and device with your workload. A target launched only once cannot be captured after `--skip-launches 1`.
3. **Read the injector diagnostics.** An unknown owning module, unsupported graph, identity mismatch or overlapping submission can prevent substitution. Run with `AIKET_INJECT_DEBUG=1` for additional stderr diagnostics. Verify that every worker receives the injection environment.
4. **Check the directory.** Look for matched launch and trace files in `ranks/`, along with the correct report. A root-level file alone does not demonstrate that every participating rank was captured. Look for repeated attempts sharing an output directory.

## 12.3. The splicer refused a site

| Symptom | Interpretation and next action |
| --- | --- |
| No source mapping or multiple copies | Inspect `--by-sass` and `--around PC`. Use an occurrence suffix or a verified original PC. Build with `-lineinfo` when source correspondence matters. |
| `needs_review` in marked matching | Inspect the mapped instruction and adjacent control flow. Correct the plan or explicitly accept the reviewed mapping. |
| Unreachable or unsafe boundary | Inspect the containing block and role-specific register budget. Reduce the region or choose another boundary whose meaning is still valid. |
| Uniform register or predicate pressure | Compact addressing can help when an even UR pair remains available. Without a free pair, register recording also cannot supply a base address. |
| Too many live GPRs or pending accesses | Remove unnecessary payloads, narrow the selection or try an occupancy-neutral allocation. A nominally unused register may still be held by a pending operation. |
| Unmodeled indirect branch or external device call | The unresolved transfer can affect the whole control-flow graph. Reducing the number of probes may not help. Use a supported build or keep the uninstrumented observations. |
| No valid register range pair | Remove points and payloads. Check for unmatched endpoints, repeated entries or an exit path that bypasses the end. |

## 12.4. A trace exists. Can you use it?

![A structural defect yields incomplete. With no structural loss, another recorded issue yields caution. Otherwise the status is ok. All three states remain separate from measured perturbation.](figures/fig12-fidelity.svg)

*Figure 12. Status precedence in [the fidelity analysis](../../aiket/analysis/fidelity.py). Read every issue. A structural defect and a warning can coexist.*

| Status | Examples | Consequence |
| --- | --- | --- |
| `incomplete` | Missing or inverted lifetimes, overflow, ring loss, unmatched endpoints, truncated sync, ambiguous clocks or a CTA assigned to multiple SMs | Restrict conclusions to retained evidence. Do not treat a partial distribution as a complete launch. |
| `caution` | Recompiled or unknown backend, fallback calibration, shifted site, potential deferred barrier at a probe, register change without occupancy-neutral evidence | Check the affected endpoints and the original instruction stream. Repeat with a smaller or different plan if the result depends on that placement. |
| `ok` | No issue raised by these checks | Check the observation scope and measure perturbation separately. No issue reported does not prove every relevant region was observed. |

For a full timeline buffer, inspect the actual stride before increasing capacity. Choose `ring` for late events, `reg-sum` for totals or fewer ranges for a longer prefix. See [Figure 7](07-buffering-aggregation-and-registers.md). If SM clocks are ambiguous, add a sync between ambiguous observations. Increasing capacity alone cannot disambiguate a wrap.

For missing PC samples, check the prepass, target identity, collection mode and dropped counts. A larger `--pcsamp-period` exponent reduces sample frequency. For truncated PM data, try a longer requested interval or an appropriate hardware buffer. If a metric is unavailable, check the returned metric list before interpreting a missing value as zero.

**A PM slice can have the wrong origin even with valid anchors.** If `hardware_utilization.window_ns` is absent, the current query estimates the origin from available PM samples. Compare their durations with the recorded launch and verify overlap against the first CTA entry. See the [reproduced counterexample](11-cli-examples-and-transcripts.md).

## 12.5. Runtime variables

Prefer CLI flags for normal use. The launcher sets many of these values in the target environment. A shell setting may therefore be replaced. These names are useful when diagnosing a child process. See [the injector](../../aiket/runtime/aiket_inject.cpp) for parsing and [the launcher](../../aiket/runtime/profile.py) for defaults.

| Variable | Purpose |
| --- | --- |
| `CUDA_INJECTION64_PATH` | Path to the injection library loaded by CUDA |
| `AIKET_INJECT_DEBUG` | Set to `1` for injector diagnostics |
| `AIKET_TARGET_KERNEL`, `AIKET_KERNEL_MATCH_SUBSTR` | Target symbol and matching policy |
| `AIKET_AUTO_SPLICE`, `AIKET_CACHE_DIR`, `AIKET_SPLICE_CONFIG` | Runtime splice mode, cache and configuration file |
| `AIKET_PATCHED_CUBIN`, `AIKET_SLAB_BYTES` | Prepared image and its actual warp stride |
| `AIKET_TRACE_DIR`, `AIKET_TRACE_OUT`, `AIKET_LAUNCH_META_OUT` | Per-rank directory and shared outputs |
| `AIKET_OVERVIEW_ONLY`, `AIKET_OVERVIEW_OUT` | Uninstrumented Activity mode and destination |
| `AIKET_SKIP_LAUNCHES` | Number of initial matching launches to skip |
| `AIKET_PCSAMP_ONLY`, `AIKET_PCSAMP_OUT` | Uninstrumented PC collector and destination |
| `AIKET_PCSAMP_PERIOD`, `AIKET_PCSAMP_CONTINUOUS` | Cycle exponent (5–31, default 7) and continuous collection switch |
| `AIKET_PCSAMP_MAX_LAUNCHES` | Prepass launch budget, normally four |
| `AIKET_PCSAMP_SCRATCH_MB`, `AIKET_PCSAMP_HW_MB` | Scratch and hardware buffers in MiB, defaults 32 and 64 respectively. Accepted range 1–1,024. |
| `AIKET_PM_ENABLE`, `AIKET_PM_OUT`, `AIKET_PM_INTERVAL_NS` | Enable PM, choose output and request a period in ns |
| `AIKET_PM_PRESET`, `AIKET_PM_METRICS`, `AIKET_PM_MAX_PASSES` | Selected preset, metric candidates and configuration budget |
| `AIKET_PM_HW_MB` | Positive hardware buffer override in MiB |

If an experiment still fails, retain the command, tool versions, stderr, target symbol, launch geometry and generated metadata with the run. Keep raw captures outside the product repository.

---

[Manual](index.md)  ·  [Previous](11-cli-examples-and-transcripts.md)  ·  [Next](13-release-notes-and-benchmarks.md)
