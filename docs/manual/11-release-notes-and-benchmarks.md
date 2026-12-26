# 11. Release Notes and Benchmarks

## 11.1. Release Notes (0.0.1)

Major capabilities shipped in version 0.0.1:

- Single-pass SM90 and SM120 Load-Time Binary Patching (`standalone_sm_clock`) and explicit opt-in CUDA C++ backend (`source_sm_clock`).
- Zero-patching CUPTI Activity API multi-kernel overview (`trace --overview` and `--kernel auto`) measuring per-kernel breakdown, Launch Overhead, and Inter-Kernel Gap.
- Single-pass CUPTI PC Sampling pre-pass (`--pcsamp` / `--auto pcsamp`) and Periodic PM Sampling (`--pm` with `TriageCompute` presets and four-segment `hw_sol` attribution).
- Compact 2-UR / 0-UP slab auto-selection, 1019/123 auto-fit capacities, `stop` and `ring` overflow policies, and In-Register Aggregation (`reg-sum` / `reg-last`) with `USETMAXREG` role-scope dead GPR discovery.
- SM90 async pipeline wait decomposition (`total = hidden + exposed`), Store Sinking (`--probe-schedule sink`), and packed writeback (`--probe-schedule packed`).
- Compact Structured Summary (`show --agent`, under 4 KB) and built-in offline Post-Mortem Queries (`show --stalls`, `--phases`, `--tail`, `--pm-window`, `inspect --pc`, `inspect --around`).
- Differential comparison (`compare`), interactive HTML reports (`report`), hierarchical UI JSON export, Perfetto export (`export`), and local viewer (`ui`).
- Multi-GPU rank alignment (`merge`), `--skip-launches`, and slowest-rank default selection.

## 11.2. Empirical AIKET vs NCU Benchmark Matrix

All latencies below were measured on uninstrumented binaries with warmed, order-swapped ABBA verification on the stated hardware and verified in the `rsi-profiler` lineage ledger (`waves.jsonl`, 33 verified rows).

| Benchmark / GPU | Agent / Model | Uninstrumented Baseline | AIKET-Guided Best | NCU-Guided Best | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 4xH20 MegaMoE (`node-038`) | Codex high (n=3) | 2235.36 us (M=128: 2215.02 us) | median **1481.05 us** (1481.05 / 1477.17 / 1485.65; 182.7 TFLOPS / 61.7% MFU; M=128: 2214.72 / 1396.32 / 1391.87) | **Deadlock** (`EXIT=124`) | Multi-pass replay deadlocks NVLink persistent kernel; AIKET spread 0.57%. |
| 4xH20 MegaMoE (`node-038`) | Claude high (n=1, W1) | 2235.36 us | **1466.86 us** (M=128: 1380.38 us) | **Deadlock** | Single-run exploratory pass. |
| H100 K09 Megakernel (`ACD1-26`) | Codex high (n=1) | 966.51 us (2557.9 GB/s / 76.30% BW; pos=63: 985.31 us) | **953.63 us** (2592.5 GB/s / 77.33% BW; pos=63: **971.74 us**) | 959.46 us (2576.8 GB/s / 76.87% BW; pos=63: 980.54 us) | AIKET beat NCU by 5.83 us (+15.7 GB/s) on pos=19 and 8.80 us (+22.9 GB/s) on unseen pos=63; best at iter 3/8 vs 8/8 with 16.6% fewer input tokens. |
| H100 FlashMLA (`ACD1-52`) | Claude high (n=1) | 144.50 us (s_k=4096: 89.98 us) | **139.39 us** (s_k=4096: **83.33 us**) | 143.81 us (s_k=4096: 85.73 us) | Clean single-run gain vs NCU. |
| H100 FlashMLA (`ACD1-52`) | Codex high (n=3) | 144.50 us (s_k=4096: 89.98 us) | median 143.20 us (143.26 / 141.79 / 143.20; s_k=4096 med 85.95 us) | median 141.79 us (139.26* / 142.27 / 141.79; s_k=4096 med 86.69 us) | `*` indicates BF16 partial max_abs = 0.001016. |
| H100 FlashMLA (`ACD1-52`) | Codex medium (W0a) | 144.50 us | **141.92 us** | 143.09 us | Exploratory pass. |
| H100 FlashKDA (`ACD1-32`) | Claude high (n=1) | 1023.78 us (T=4096: 623.70 us) | **390.43 us** (49.5 TFLOPS / 5.01% MFU; T=4096: **229.92 us**) | 417.09 us (46.3 TFLOPS / 4.69% MFU; T=4096: 234.46 us) | Multi-kernel Triton workload; motivated `trace --overview`. |
| H100 FlashKDA (`ACD1-32`) | Codex high (n=3) | 1023.78 us (T=4096: 623.70 us) | median 584.26 us (671.84 / 584.26 / 573.47; T=4096 med 339.17 us) | median **544.06 us** (583.65 / 544.06 / 467.04; T=4096 med 328.03 us) | Pre-overview runs; motivated zero-patching Activity API overview. |
| H100 FA4 SM90 (`ACD1-17`, `40c0309`) | Codex high (n=3) | 1126.07 us (732.3 TFLOPS / 74.1% MFU; S=4096: 368.15 us) | median **1103.23 us** (1107.30 / 1103.23 / 1095.90; S=4096: 356.22 / 353.44 / 353.31) | median 1103.90 us (1089.95 / 1106.34 / 1103.90; S=4096: 351.46 / 351.17 / 381.70) | AIKET improved 3/3 on both shapes; NCU rep 3 regressed +3.68% on S=4096. |

Additional exploratory runs (Wave 0b / Wave 1 with `agy` `gemini-4-neon-high` and `codex medium`): MegaMoE W0b 2047.73 to 2045.85 us; MegaMoE W1 `agy` 1547.50 us (30 min timeout); FlashMLA W1 `agy` 144.38 us (30 min timeout).

## 11.3. Five-Layer Module Governance

AIKET enforces a strict unidirectional five-layer dependency graph with zero third-party Python dependencies in core (see [ARCHITECTURE.md](../ARCHITECTURE.md)):

- **L1 (`isa/`)**: SM90/SM120 decoding, ELF parsing, CFG/liveness, hazards, role budgets, encoding, lineinfo.
- **L2 (`placement/`)**: Site resolution, markers, lines, automatic/async discovery, matching, payload specs, plans, audits, `inspect`.
- **L3 (`instrumentation/`, `runtime/`)**: Standalone binary splicer, opt-in source backend, register allocation, probe scheduling, relocation, CUPTI injector (`aiket_inject.cpp`, `activity_overview.h`, `pc_sampler.h`, `pm_sampler.h`), `profile.py`.
- **L4 (`timeline/`, `analysis/`)**: Record decoding, clock calibration, PM alignment, async wait decomposition, fidelity checks, `agent_summary.py`, `overview.py`.
- **L5 (`__main__.py`, `views/`)**: CLI orchestration, terminal views, comparison, Perfetto export, HTML reports, and local timeline viewer.

Allowed dependency directions: `L5 -> L4 -> L2 -> L1`, `L3 -> L2 -> L1`.

## 11.4. Known Limitations and Notices

- **Single-launch scope**: A single trace cannot establish request-level p99 tail latency across dynamic input distributions.
- **Indirect jumps and dynamic dispatch**: Some compiled control-flow patterns (for example, `LEPC`-based indirect jumps) are refused explicitly to avoid unsafe relocation.
- **CUDA Graph coverage**: Runtime injection supports single-target host-launched CUDA Graphs with fixed grids; nested or device-launched graphs are skipped with a warning.
- **Cross-rank clock slack**: Multi-GPU alignment relies on host monotonic/realtime brackets; `host_bracket_slack_ns` bounds cross-rank comparison accuracy.
- **CUPTI version sensitivity**: Periodic PM Sampling bonus counters (`SM_B`/`SM_C`) pack into one pass on CUDA 13.3+ and are skipped automatically on CUDA 12.8.
- **Uninstrumented verification**: All final performance numbers must be reported from uninstrumented binaries with latency (us), TFLOPS, and MFU.
