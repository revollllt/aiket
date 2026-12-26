# 2. Profiling and Optimization Workflow

## 2.1. Closed-Loop Optimization Workflow

AIKET supports a repeatable Top-Down / Coarse-to-Fine Profiling loop designed for both human kernel engineers and autonomous Coding Agents:

1. **Baseline and correctness check**: Measure the uninstrumented workload and lock a strict numerical verification gate. Never optimize against an instrumented run time.
2. **Multi-kernel overview (optional)**: For workloads that launch multiple kernels (such as Triton linear attention or full attention pipelines), run a single-pass CUPTI Activity API overview (`aiket trace --overview --agent`) to rank kernels by total duration, quantify Inter-Kernel Gap and Launch Overhead, and select the dominant kernel. Passing `--kernel auto` chains overview selection directly into in-kernel profiling.
3. **Coarse in-kernel capture**: Capture the target kernel with automatic site placement, optional single-pass PC Sampling (`--pcsamp`), and single-pass Periodic PM Sampling (`--pm`). For multi-launch persistent kernels, pass `--skip-launches 1` so one-time initialization finishes during warmup.
4. **Read Structured Summary**: Consume `show --agent` (under 4 KB) to read fidelity status, four-segment hardware utilization, top bottlenecks with source context, async wait decomposition, uncovered work ratio, and top PC stalls.
5. **Post-Mortem Query (offline)**: When additional detail is needed from the existing capture, run built-in read-only queries (`show --stalls`, `show --phases`, `show --tail`, `show --pm-window`, `inspect --pc`, `inspect --around`) instead of collecting another GPU trace or writing ad-hoc scripts.
6. **Multi-Pass Refinement (Selective / Targeted Instrumentation)**: If critical stages fall into uncovered regions (for example, SFU exponentiation, online softmax rescale, or epilogue reductions), run `inspect --uncovered` to obtain ready-to-use `--range` or `--mark` flags, then extend `sites.json` from the previous capture without recompiling the kernel.
7. **In-Register Aggregation for precision checks**: Once 1–5 hot loops are isolated and long loop counts threaten buffer overflow or store overhead, switch to `--record-mode reg-sum` or `reg-last` (zero in-loop global stores; accumulated totals flushed once at kernel exit).
8. **Single-variable edit and uninstrumented verification**: Change one hypothesis at a time, re-verify numerical correctness, and measure warmed, order-swapped latency (us), TFLOPS, and MFU on the uninstrumented binary.
9. **Differential verification**: Run `aiket compare` between baseline and candidate captures to confirm the targeted phase shrank and check whether the bottleneck shifted to another pipe or warp role.

## 2.2. Execution and Attribution Hierarchy

AIKET organizes execution observations across six explicit levels so that rank, SM, CTA, and warp evidence are never conflated:

1. **Workload / Launch**: A sequence of kernel launches on one or more GPUs, captured by the CUPTI Activity API overview or targeted single-launch captures.
2. **Rank / Device**: In multi-GPU jobs, each process and device keeps its own clock domain, launch metadata, trace buffer, and optional PM/PC Sampling files under `ranks/`. Cross-rank views explicitly report host alignment slack.
3. **SM**: Hardware multiprocessor running one or more concurrent or sequential CTAs. SM-local cycle counters are calibrated per SM into nanoseconds relative to launch start.
4. **CTA**: Thread block identified by `(cta_x, cta_y, cta_z)`. In non-persistent kernels, successive CTAs may occupy the same SM at different times.
5. **Warp**: CTA-local warp index (`0..N-1`). Warp roles are inferred from observed site activity and labeled descriptively; AIKET does not assume fixed modulo mappings to SM subpartitions.
6. **Event / Interval / PC**: Individual timestamped probe events, matched start/end or push/pop ranges, async wait visits, and sampled SASS PCs with source line attribution (`-lineinfo`).

## 2.3. Instrumentation Granularity and Profiling Modes

| Mode | CLI Flag | Scope | Memory / Stores per Warp | Typical Use |
| :--- | :--- | :--- | :--- | :--- |
| Multi-kernel overview | `--overview` | Whole workload | Zero cubin patching | Find hot kernels, Launch Overhead, Inter-Kernel Gap |
| PC Sampling only / pre-pass | `--pcsamp` | Target kernel instructions | Zero cubin patching | Identify stalled PCs and weight automatic site selection |
| CTA lifetime only | `--auto cta` | Entry and exit per warp | 32 B header | Near-zero perturbation launch balance and Tail Latency |
| Automatic skeleton | default / `--auto skeleton` | Loops and async waits | 1019 slots (8,192 B) | First-look timeline across unknown kernels |
| PC-Sampling-guided | `--auto pcsamp` | Stall-weighted loops/waits | 1019 slots (8,192 B) | Catch out-of-line retry loops and hot barriers |
| Async focused | `--auto async` | Full budget on async ops | 1019 slots (8,192 B) | Detailed WGMMA and TMA overlap analysis |
| Targeted refinement | `--sites DIR --range/--mark` | Previous plan + new regions | Inherits `auto_*` capacity or `--capacity N` | Add SFU, rescale, epilogue, or sync probes without recompiling |
| In-Register Aggregation | `--record-mode reg-sum` / `reg-last` | 1–5 narrowed hot loops | 32 + 8*K B, zero in-loop stores | High-iteration loops requiring minimal perturbation |
| Explicit source backend | `--backend source` | Temporary CUDA C++ copy | Stop-on-Full Buffer | Arbitrary 32-bit C++ payload expressions during exploration |

## 2.4. Code-as-Policy Boundaries

AIKET enforces a strict separation between policy (what to investigate and how to optimize) and mechanism (safety proofs, binary patching, decoding, and diagnostics):

- **Agents own policy**: Choosing the kernel, deciding when to add `--pcsamp` or `--pm`, picking uncovered regions from `inspect`, deciding whether to refine with `reg-sum`, formulating optimization hypotheses, and editing kernel source.
- **Deterministic code owns mechanism**: Proving CFG, basic block, dominator, and liveness invariants; discovering unused registers; encoding 128-bit SASS probes; verifying relocated branch targets; calibrating clocks; computing SOL segments and wait decompositions; and emitting Structured Summaries.
- **No heuristic dispatching**: AIKET never branches behavior by kernel name, fixed PC, input shape, or hardcoded register number.
- **Explicit refusal over approximation**: If a probe site, register allocation, or instruction relocation cannot be proven safe (for example, an unsupported indirect branch or `LEPC` interaction), AIKET refuses explicitly and explains the reason instead of emitting a silently broken or approximate trace.
