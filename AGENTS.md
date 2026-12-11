# Working on AIKET

AIKET is a toolkit for GPU kernel optimization agents, built on zero-intrusion
in-kernel event tracing. It has three pillars:

1. **Trace profiler** (`aiket/` core, `aiket/runtime/`): splices SM-cycle probes
   into the unmodified compiled binary (`+0` GPR, no compiler intrusion) and
   owns its collector, record format, decoder and Perfetto output.
2. **Hardware model** (`aiket/hw/`, `tools/calibrate_sm90/`, `tools/cupti/`):
   a static per-instruction work model and a replay of the observed launch.
   Parameters come from silicon microbenchmarks; CUPTI PM and Range profiling
   calibrate and validate the model, at microsecond rather than nanosecond
   resolution. A nanosecond counter-reconstruction simulator is being prototyped
   outside this repository.
3. **SASS rewriting with formal verification**: controlled SASS transformations
   checked by a small Lean kernel. Prototyped outside this repository; nothing
   from it ships yet.

The split is code-as-policy: agents resolve source/SASS semantics, explore
optimization strategies and handle edge cases; validated general strategies are
distilled into deterministic, tested code rather than having an agent emit
placeholder or optimized SASS per kernel. When a transformation cannot be
proven safe, refuse it explicitly instead of emitting an approximation. Keep
the SASS layer small and deterministic, keep agent workflow policy (including
which optimization layer to try next) in skills rather than product code, and
stay independent of any agent vendor.

## Contracts

- AIKET owns the event interface (markers, `--range` / `--mark` / `--sync`,
  `sites.json`), the collector (CUPTI injector), the capture record
  (`trace.bin`, `launch.json`, `patched.json`), the agent summary
  (`summary.json`) and the exported trace (`.pftrace`). Treat them as product
  contracts and change them only deliberately, with matched before/after
  evidence.
- The capture record changes additively and only with explicit approval. New
  fields are versioned, and readers degrade explicitly (report `unknown` or a
  bound) instead of failing or assuming a value.
- `sites.json` is the single contract between every front-end and the splicer.
  Deterministic commands generate it; an agent refines it only when the static
  audit or the capture reports a problem.
- The official IKET backend (`restore.py`, `pipeline.py`,
  `aiket_iket_compat.cuh`) is a compatibility track slated for gradual removal.
  While it exists, keep its event meaning, payloads, participating warps and
  buffer guarantees matched in every comparison.
- New core tracing code must not depend on `aiket/hw/`; shared record types
  belong in the core. The existing dependency is to be removed.

## Product boundary

Only demonstrated useful generic rules belong in the product. Keep exploratory,
failed and no-benefit implementations, raw traces and experiment journals
outside this repository. A research prototype (counter-reconstruction engine,
Lean verifier, SASS rewrite primitives) enters the product only after its
evaluation gates pass. Do not dispatch optimizations by kernel name, fixed PC,
shape or known register number.

Example fixtures retain upstream provenance, meaningful AIKET markers and the
smallest reproducible launcher.

## Code

Use concrete parameter/return annotations, meaningful names and ordinary module
names. No Any, runtime attribute probing, swallowed errors, one-use abstractions
or speculative frameworks. Define constants where used. Every if needs an else
or an explicit early return/raise; an empty else added only to satisfy this
rule is noise. Preserve meaningful compiler special names.

## Verification

Check changed behavior and relevant links. Distinguish source inspection, CPU
tests, native collection, binary fidelity and measured perturbation. Preserve
event meaning, payloads, participating warps and buffer guarantees in matched
comparisons. Report performance as latency (µs), TFLOPS and MFU, not speedup
alone. No full audits or unchanged-file hashes.

## Workflow

Maintain English product documentation. Keep the agent skill in step with the
shipped CLI and record. Use codex/ task branches and preserve existing Git
history. Remote access, Slurm and resource limits come from the authorized
current task.
