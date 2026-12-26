# Working on AIKET

AIKET is an **Agent-native in-kernel GPU timeline profiler** for NVIDIA SM90
(Hopper) and SM120 (Blackwell). Its goal is to help Coding Agents and kernel
engineers analyze and optimize GPU kernels accurately, safely, and in fewer
iterations—combining single-pass per-warp SM-cycle timelines, CUPTI Activity
overviews, Periodic PM Sampling, PC Sampling, and compact verifiable diagnostics
without multi-pass kernel replay. It splices probes into unmodified compiled
binaries by default (preserving Occupancy and avoiding Register Spill) and also
offers an explicit opt-in `nvcc` source recorder when arbitrary C++ payloads are
needed.

See [docs/manual/index.md](docs/manual/index.md) for the Reference Manual,
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the 5-layer module boundaries,
and [docs/ROADMAP.md](docs/ROADMAP.md) for current milestones.

## Product Scope & Non-Goals

- **Core mission**: Provide trustworthy in-kernel execution visibility (CTA/SM
  work distribution, warp roles, measured-cycle async pipelines, cross-warp
  waits, version/reference comparisons, and measurement fidelity checks) that
  coarse hardware counters (NCU) cannot observe.
- **Explicit non-goals**: Do not re-add microarchitecture simulation,
  hardware-unit FIFO replay (`aiket/hw/`), SASS rewriting / Lean verification,
  legacy official IKET compatibility (`run-iket` / `U + M -> A`), or multi-pass
  CUPTI range-profiler replacements for NCU. Keep exploratory prototypes, raw
  traces, and experiment journals outside this repository.
- **Code-as-Policy**: Agents choose what to observe and make optimization edits;
  deterministic, CPU-tested code proves safety, resolves sites, splices probes,
  and computes diagnostics. Never dispatch logic by kernel name, fixed PC,
  input shape, or hardcoded register number. When a transformation or site
  mapping cannot be proven safe, refuse explicitly instead of emitting an
  approximation.

## Contracts

- AIKET owns the site interface (`sites.json`, `--auto`, `--source`, `--range`,
  `--mark`, `--sync`, `--marked`), the CUPTI injector (`aiket/runtime/`), the
  capture record (`trace.bin`, `launch.json`, `patched.json`, optional `pm.json`,
  `pcsamp.json`, and `overview.json`), the compact agent summary (`summary.json`,
  `show --agent`), offline post-mortem queries (`show --stalls/--phases/--tail/--pm-window`,
  `inspect --pc/--around`), and exported views (`show`, `compare`, `report`,
  `.pftrace`). Treat them as product contracts and change them deliberately.
- Capture record schema changes are additive and versioned; readers degrade
  explicitly (reporting `unknown` or a warning) rather than failing or guessing.
- `sites.json` is the single contract between every frontend and the splicer.
- Respect the 5-layer unidirectional dependency graph (`L5 -> L4 -> L2 -> L1`,
  `L3 -> L2 -> L1`). No circular imports.

## Code

- Use concrete parameter/return annotations, meaningful names, and ordinary
  module names. Zero third-party Python dependencies in core.
- No `Any`, runtime attribute probing, swallowed errors, one-use abstractions,
  or speculative frameworks.
- **No unnecessary defensive programming**: do not add speculative fallback
  branches, redundant guards, or silent recovery paths for impossible states or
  conditions that cannot occur under verified invariants. Fail clearly at
  explicit boundaries instead.
- Define constants where used. Keep control flow crisp and idiomatic; avoid
  empty `else` blocks added purely for style. Preserve meaningful compiler
  special names.

## Verification

- Check changed behavior and relevant links. Distinguish source inspection, CPU
  unit tests (`python3 -m unittest discover -s tests`), native GPU collection,
  binary fidelity, and measured perturbation.
- Report GPU performance as latency (µs), TFLOPS, and MFU—not speedup alone—and
  always evaluate final kernel performance on uninstrumented binaries.
- Example fixtures retain upstream provenance, meaningful AIKET markers, and the
  smallest reproducible launcher.

## Workflow

- Maintain English product documentation. Keep
  `.agents/skills/optimize-kernel/SKILL.md` in step with the shipped CLI and
  capture record.
- Use conventional task branch names (`feat/`, `fix/`, `refactor/`, `docs/`) and
  preserve existing Git history.
- Remote GPU access, Slurm, and resource limits come from the authorized current
  task.
