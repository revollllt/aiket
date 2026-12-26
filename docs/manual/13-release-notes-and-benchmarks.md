# 13. Release Notes and Benchmarks

## 13.1. Release scope

The [package metadata](../../pyproject.toml) identifies AIKET 0.0.1. The [changelog](../../CHANGELOG.md) records the release history. This manual describes the current CLI and capture readers in this checkout. An older build with the same package version can expose fewer options or different optional fields.

- The binary path supports NVIDIA Hopper SM90 and Blackwell SM120. Automatic placement, source-line selection, marker matching and explicit plans feed the SASS splicer. The CUDA source recorder is opt-in.
- Runtime tools include an uninstrumented Activity overview, an optional PC Sampling prepass, per-warp tracing and periodic PM collection. The [CLI reference](10-cli-reference.md) distinguishes workload invocations from kernel launches.
- Offline tools include coverage and tail inspection, async analysis, ranked findings, agent JSON, timeline comparison, the local viewer, HTML and Perfetto export.
- The [module overview](../ARCHITECTURE.md) separates ISA and binary operations (L1), placement (L2), instrumentation and runtime (L3), timeline reconstruction and analysis (L4), and commands and views (L5). This dependency structure differs from the order of steps in Figure 1.

## 13.2. What the comparison measures

These historical results compare **uninstrumented candidates selected during optimization**. The guidance column identifies the profiler available to the optimization agent. It does not identify a profiler running during the reported timing. A different candidate, search path or budget can change the outcome.

The source is the 2026-12-25 experiment ledger `rsi-profiler/knowledge/lineage/waves.jsonl`, a 33-row snapshot maintained separately from this repository. Row numbers below are one-based. The snapshot includes qualification, timeout and single-arm entries. It is not a set of 33 paired comparisons. The tables transcribe logged ABBA timings and correctness outcomes. They do not constitute a new GPU evaluation. The raw benchmark logs and inputs are external to the manual.

### Repeated H100 searches

Wave 2 used Codex at high effort. Each row below groups three search outcomes in replication order. Time is in µs. TFLOPS and MFU belong to the run with the middle target latency. The last column is the independently computed median at the second shape. No throughput or MFU is inferred for shapes where the ledger gives only latency.

| Workload | Target | Original µs | Second shape | Original µs | Timing log |
| --- | --- | ---: | --- | ---: | --- |
| FlashMLA | `s_k=8192` | 144.50 | `s_k=4096` | 89.98 | `abba_mla_w2.log` |
| FlashKDA | `T=8192` | 1,023.78 | `T=4096` | 623.70 | `abba_kda_w2.log` |
| FlashAttention-4 | `S=8192` | 1,126.07 | `S=4096` | 368.15 | `abba_fa4_w2.log` |

| Workload | Guidance | Rows | Target runs (µs) | Median µs | TFLOPS | MFU | Second median µs |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| FlashMLA | AIKET | 13–15 | 143.26 / 141.79 / 143.20 | 143.20 | 509.88 | 51.55% | 85.95 |
| FlashMLA | NCU | 16–18 | 139.26 / 142.27 / 141.79 | 141.79 | 514.94 | 52.07% | 86.69 |
| FlashKDA | AIKET | 20–22 | 671.84 / 584.26 / 573.47 | 584.26 | 33.08 | 3.34% | 339.17 |
| FlashKDA | NCU | 23–25 | 583.65 / 544.06 / 467.04 | 544.06 | 35.52 | 3.59% | 328.03 |
| FlashAttention-4 | AIKET | 26–28 | 1107.30 / 1103.23 / 1095.90 | 1103.23 | 747.47 | 75.58% | 353.44 |
| FlashAttention-4 | NCU | 29–31 | 1089.95 / 1106.34 / 1103.90 | 1103.90 | 747.02 | 75.53% | 351.46 |

![The FlashAttention-4 candidate ranges overlap. AIKET-guided latencies span 1095.90 to 1107.30 microseconds and NCU-guided latencies span 1089.95 to 1106.34.](figures/fig13-candidate-latency.svg)

*Figure 13. All six target latencies from rows 26–31. Each line joins the smallest and largest observed outcome. It is not a confidence interval. The original latency is shown separately.*

**Read the diamonds and the left endpoints separately.** Each FlashAttention-4 point is the selected candidate from one eight-candidate search. All six searches used the same base revision (`40c0309`) and passed their logged numerical checks. The leftmost point is NCU replication 1 at 1,089.95 µs, 5.95 µs faster than the fastest AIKET result. The median is 0.67 µs lower with AIKET guidance, a difference of about 0.06%. The means are 1,102.14 µs for AIKET and 1,100.06 µs for NCU.

The reported target baseline drift was 0.95%. That gives useful scale but is not an error bar for the difference between medians. The two ranges of 11.40 and 16.39 µs include differences between the edits found. They do not measure timing noise for a fixed binary. Three searches per arm cannot establish a consistent ranking.

At `S=4096` the AIKET candidates took 356.22, 353.44 and 353.31 µs in replication order. The NCU candidates took 351.46, 351.17 and 381.70 µs. The NCU median was lower and its third candidate regressed against the original 368.15 µs. All three AIKET candidates improved on the original at that shape. These checks concern the selected kernels. They do not measure profiling cost or the quality of a stall diagnosis.

The direction also changes across workloads. FlashKDA has a lower target median with NCU guidance in this group. FlashMLA has a lower target median with NCU guidance and a lower second-shape median with AIKET guidance. The ledger marks the included searches as passing their respective checks. Row 16 records BF16 partials with maximum absolute errors of 0.001016 and 0.001003. Preserve the applicable accuracy criterion when comparing candidates.

## 13.3. Individual comparisons

Each target entry below gives **µs / TFLOPS / MFU**. These are individual candidate comparisons, with no replication-based estimate of uncertainty.

| Workload and search | Rows | Original µs | AIKET guidance | NCU guidance | Second shape µs, original / AIKET / NCU |
| --- | ---: | ---: | --- | --- | --- |
| H100 FlashMLA, Claude high | 12 | 144.50 | 139.39 / 523.81 / 52.96% | 143.81 / 507.72 / 51.34% | `s_k=4096`, 89.98 / 83.33 / 85.73 |
| H100 FlashKDA, Claude high | 19 | 1,023.78 | 390.43 / 49.50 / 5.01% | 417.09 / 46.34 / 4.69% | `T=4096`, 623.70 / 229.92 / 234.46 |
| H100 K09 Llama megakernel, Codex high | 32–33 | 966.51 | 953.63 / 2.59 / 0.26% | 959.46 / 2.58 / 0.26% | `pos_id=63`, 985.31 / 971.74 / 980.54 |

Rows 12 and 19 retime earlier AIKET candidates in the comparison run. For K09 at position 19, the logged bandwidths are 2,592.5 and 2,576.8 GB/s respectively. The two arms selected candidates at iterations 3 and 8 of eight. The earlier qualification in row 11 has a different original latency and is excluded from the comparison.

Wave 0a (row 1) was a separate medium-effort FlashMLA exploration with a 145.22 µs original and latencies of 141.92 and 143.09 µs. That entry lacks throughput and MFU. It is excluded from the high-effort groups.

## 13.4. A multi-GPU case without a paired NCU result

These 4×H20 MegaMoE records use `M=256` as the target and `M=128` as a second shape. The original timings changed between machines. Compare each candidate with its own original. The node-038 entries in this snapshot are replications 2 and 3 only.

| Wave, row and job | Node | Search | Original µs | Candidate µs | TFLOPS | MFU | Second shape µs, original / candidate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 · 3 · 349697 | 020 | Codex high | 2,051.52 | 1,468.38 | 184.27 | 62.25% | 2,034.79 / 2,032.63 |
| 1 · 5 · 349697 | 020 | Claude high | 2,051.52 | 1,466.86 | 184.47 | 62.32% | 2,034.79 / 1,380.38 |
| 2 · 9 · 349840 | 038 | Codex high | 2,235.36 | 1,477.17 | 183.18 | 61.88% | 2,215.02 / 1,396.32 |
| 2 · 10 · 349841 | 038 | Codex high | 2,235.36 | 1,485.65 | 182.13 | 61.53% | 2,215.02 / 1,391.87 |

Row 9 records a timeout (exit 124) for the NCU attempt. There is no matched candidate timing for that arm. A timeout alone cannot establish the cause or a numerical advantage. The earlier Wave 1 searches in rows 4 and 6 also timed out and lack completed AIKET ABBA results. They are excluded from the timing tables.

## 13.5. Limits on interpretation

A single capture cannot establish a request-latency percentile. Missing register or control-flow proofs can prevent instrumentation. Some schedules and async bindings require specific instruction forms. PM coverage depends on available counters and delivered samples. Rank ordering depends on clock alignment. Reproduce a result with the relevant build, inputs, numerical checks and paired timings before using it as a deployment expectation.

---

[Manual](index.md)  ·  [Previous](12-environment-and-troubleshooting.md)  ·  [Getting started](../../GETTING_STARTED.md)
