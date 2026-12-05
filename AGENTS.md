# Working on AIKET

AIKET optimizes kernels that already use ordinary IKET using a code-as-policy
split: agents discover optimization strategies, resolve source/SASS semantics
and handle edge cases, while validated general strategies are distilled into
deterministic reusable code rather than having an agent emit placeholder SASS
per kernel. Preserve the official event interface, collector, record format,
decoder and output. Keep one small SASS optimization layer and one agent skill,
independent of an agent vendor.

Only demonstrated useful generic rules belong in the product. Keep exploratory,
failed and no-benefit implementations, raw traces and experiment journals outside
this repository. Example fixtures retain upstream provenance, meaningful IKET
markers and the smallest reproducible launcher. Do not dispatch optimizations by
kernel name, fixed PC, shape or known register number.

Use concrete parameter/return annotations, meaningful names and ordinary module
names. No Any, runtime attribute probing, swallowed errors, one-use abstractions
or speculative frameworks. Define constants where used. Every if needs an else
or an explicit early return/raise. Preserve meaningful compiler special names.

Check changed behavior and relevant links. Distinguish source inspection, CPU
tests, native collection, binary fidelity and measured perturbation. Preserve
event meaning, payloads, participating warps and buffer guarantees in matched
comparisons. No full audits or unchanged-file hashes. Maintain English product
documentation. Use codex/ task branches and preserve existing Git history.

Remote access, Slurm and resource limits come from the authorized current task.
