---
name: optimize-kernel
description: Use AIKET's zero-intrusion in-kernel tracing to diagnose and optimize GPU kernels, and harden AIKET's own rules when it refuses a kernel.
---

# Optimize GPU kernels with AIKET

AIKET gives an agent a trustworthy view inside a production kernel: it splices
SM-cycle probes into the unmodified compiled binary (`+0` GPR) and records
per-warp timelines. The split is code-as-policy: the agent resolves source/SASS
semantics, chooses what to observe, explores optimization hypotheses and handles
edge cases; deterministic code proves and emits every transformation. Never
hand-author timing or optimized SASS per kernel.

For verified per-architecture SASS encodings, constant-bank ABIs, microarchitecture hazards and `nvdisasm` limits, consult [docs/isa_notes/](../../../docs/isa_notes/README.md).

## Use the shipped workflow

One command covers the standalone path: resolve sites, audit on CPU, splice,
capture, summarize.

1. **Choose sites.** `--range NAME=[FILE:]START[@OCC]-END[@OCC]`, `--mark` and
   `--sync` need no source edits, only `-lineinfo`. `--source kernel.cu` reads
   `AIKET_*` / `IKET_*` macros that expand to no-ops before `nvcc`. `--marked
   M.cubin` matches an existing IKET-marked image back onto U. `--sites
   sites.json` gives explicit SASS PCs. Routine kernels need no agent-authored
   plan.
2. **Audit on CPU.** `aiket trace --cubin U.cubin <site source> --dry-run`
   prints the Source<->SASS preview, the static splice register declarations,
   the `Static SASS ranges [start_pc, end_pc)` opcode counts, async-without-wait
   warnings and the CFG `path_work` preview. See the two-stage check below for
   what must hold before a capture.
3. **Capture.** `aiket trace --cubin U.cubin <site source> --capacity N --out-dir
   OUT -- <app>`; omit `--cubin` and pass `--kernel NAME` to intercept and
   auto-splice JIT or dynamically loaded cubins. Confirm `Unmatched = 0` and
   `Overflow = 0`.
4. **Read the result.** Start from `summary.json`; drill down with
   `aiket.load_trace(OUT, cta=..., sm=..., include_events=False)`, `aiket show
   OUT`, `aiket export OUT -o OUT/trace.pftrace` or `aiket report OUT -o
   OUT/report.html`.
5. **Change one thing and regress.** Check numerical output against uninjected
   Stock U, measure latency on uninjected Stock U with warmed-up CUDA events or
   CUPTI Activity, and report latency (µs), TFLOPS and MFU. Revert a change that
   does not clear measurement noise and keep the negative result outside the
   repository.

## Establish what actually runs

- **U** is the kernel without AIKET probes. Existing upstream timing calls remain part of U unless the task explicitly changes them in every arm.
- Confirm the selected implementation, compiler/flags, launch geometry, role register allocation and input layout. An API alias or source-package path does not establish the selected kernel symbol. Native CuTe DSL can regenerate/load an emitted module; an edited standalone cubin can be bypassed.
- Associate native dumps with the full selected symbol and module. Truncated dump filenames can collide across functions.

## Resolve source meaning before selecting PCs

- **State what each endpoint observes**: existing register fence, first async issue, original wait, producer readiness or cohort arrival. Issue is not completion. A wait leaving one group outstanding differs from wait0; post-wait0 scalar work cannot overlap this caller's already drained groups.
- **Source lines and range names do not establish instruction membership.** Follow the real max/exp/reduction/scale/convert data producers and consumers: compilers can hoist or interleave them across source markers. Preserve the intended phase work rather than choosing an attractive short span.
- **Verify site accuracy with a two-stage Code-as-Policy check before attributing performance**:
  1. **Pre-capture deterministic check (Code)**: run `aiket trace --cubin U.cubin <site source> --dry-run` (supported across `--range`, `--source`, `--marked`, and `--sites`) and inspect both `Static SASS ranges [start_pc, end_pc)` (total instruction counts, key SASS opcodes such as `HGMMA`/`QGMMA`/`QMMA`/`HMMA`, `MUFU.*`, `UTMALDG`/`UTMASTG`/`LDGSTS`, `WARPGROUP.DEPBAR*`/`BAR`/`SYNCS`, and async-without-wait warnings) and the CFG `path_work` preview (`corridor_once` vs `lexical_unresolved`, branch count, optional PCs, per-unit optional work, cycles, and out-of-line/escaping paths). When per-unit accounting matters across mask arms, warp-specific reductions, or multi-branch epilogues, split into disjoint subranges sharing a reporting label rather than nesting inside a still-billed mega-span (replay deduplicates overlaps); see [docs/isa_notes/sm90.md](../../../docs/isa_notes/sm90.md).
  2. **Post-capture hardware cycle-floor cross-check (Semantic / Agent)**: inspect each unit's `work_basis` (`path_accounted` vs `path_estimate`) independently of `launch_elapsed_pressure_status`, and compare measured `p50_cycles` (decoded SM-counter deltas) against the physical throughput floor of the dynamically executed instructions on the target SM after verifying active lane masks, sampled warp cohort, and completion boundaries (for example, on SM90/H100 with 4 SFU pipelines per SMSP, each full-active-warp `MUFU.EX2` has a pure throughput demand of `>= 8 cycles`). Whenever `measured_cycles < theoretical_floor` or a unit is labeled `path_estimate` with large optional work affecting the conclusion, first verify floor and path assumptions, then diagnose site-placement or counter defects (missed/hoisted instructions, wrong `@OCC`, unsplit branch arms, async issue measured without completion wait, or 26-bit SM-counter wrap; note `effective_sm_clock_mhz` affects `ns` conversion rather than raw cycle deltas) and repair `sites.json` before making any performance attribution.
- **When intended phases cross**, establish an ordinary named START/END view that can represent crossing intervals. Do not truncate work merely to force LIFO nesting.
- **Local K indices, expert IDs and iteration counters can repeat across persistent tasks.** Join existing scheduler metadata, recorded context and role-local occurrence. The scheduler's queue coordinate can differ from CTA-x; actual warp-header SM identity may supply the missing join. Add device payload only when the intended task cannot otherwise be identified.
- **Allocation capacity, aligned token limits, actual route populations, residency and grid size are distinct.** Derive record bounds from the selected source schedule and view, then retain actual task metadata. Size bytes from actual record widths and module payload width, not the numerical magnitude of a payload or a count of endpoints. Never drop overflow, unmatched endpoints or duplicate source visits to make a trace fit.

A source `__syncwarp()` does not by itself prove one later recorder execution group. Payload emission elects within its current active mask, while payload-free POP can be unguarded. If the source provides only a fixed-leader timing policy, select that defined lane consistently at both endpoints and context marks, and label leader progress/cohort arrival honestly. This is an observation choice, not an optimization result or earliest-all-lanes timing.

## What the splicer proves (do not weaken)

The agent resolves semantic sites, payload expressions and any explicit predicate-preservation or source-readiness witnesses for this binary. Justify newly introduced reads, including a saved predicate read before its original first consumer. Code checks supplied witnesses, definitions, holds and issue ages for supported forms; it does not infer complete RF timing for arbitrary new sites. Exact PCs belong in that per-binary input; reusable code must not choose optimizations through kernel-name, shape, PC or known-register switches.

The splicer proves and emits the supported transformation. These invariants hold across `standalone.py`, `operands.py`, `hazards.py`, `flow.py` and `roles.py`:

- Compute reaching definitions and liveness over real branches and reconvergence, including reused BSSY/BSYNC bindings. Preserve original instruction order, and relocate branches, calls and jump tables coherently when inserted probes shift PCs.
- Include declared current and future observation inputs in liveness. Treat logical deadness and physical availability separately. Pending scoreboard reads/writes, open or committed tensor groups and future register-fence operands can retain a register after its apparent last scalar use. Preserve those holds and the original application parallelism.
- Use proved per-role register ownership after `setmaxnreg`; the cubin REGCOUNT is not every role's operand cap. The examined CUDA 13.1 SM90 allocator excludes the last two indices of each nominal quota, using H20 static-allocation and H100 dynamic-allocation evidence. Default scratch is untouched anywhere in decoded U. With explicit all-warp branch facts and complete native register effects, it may instead be untouched over every possible executing role's whole lifetime. Retain unspecified loops/cold paths, initialize scratch before reads, and retire stores before deallocation. Locally dead application GPRs remain outside this allocator.
- When static allocation lacks scratch, a small explicit `extra_registers` increment can preserve U's original operand allocation. Check the compiler maximum, actual loaded resources and launch residency first; the code rejects growth across `USETMAXREG`. Isolate this choice with an image having the same declaration, and keep true U visible. Retain growth only with matched numerical, record, fidelity and timing evidence; do not sweep arbitrary register limits, relabel the baseline or hide a residency loss.
- Include predicate-bank effects: P2R mask bits and FSEL/guards are real reads. Use the checked preservation/readiness path when a predicate must be saved. Insufficient scratch rejects the transformation. Do not treat logical deadness or a ready consumer as proof that every older register access has retired.
- Preserve actual producer-to-reader readiness and recorder operand retirement. A payload dependency does not justify moving the clock across the intended fence/wait or draining unrelated TMA/WGMMA work. Retire the added dependency that needs retirement.
- A familiar mnemonic is not proof for another encoding, predicate form, architecture or helper revision. Unsupported control flow, operand semantics or readiness remains an explicit uncertainty; the splicer refuses instead of emitting an approximation.

## When AIKET refuses, harden a rule

1. **Isolate a minimal reproduction.** From the failing kernel and sites, use `nvdisasm -c` to pinpoint the exact instruction or control-flow pattern triggering the refusal, verifying register read/write and hardware hazard semantics.
2. **Generalize into a reusable rule, never a special case.** Implement by instruction family or structural invariant inside `aiket/isa/`, `aiket/operands.py`, `aiket/hazards.py`, `aiket/standalone.py` or `aiket/lines.py`. Never dispatch by kernel name, fixed PC, input shape or known register number.
3. **Lock in CPU regression tests** under `tests/`, covering positive variants and negative edge cases so the fix cannot regress.
4. **Accept on GPU with matched evidence**: numerical equivalence against uninjected Stock U, complete records (`Unmatched = 0`, `Overflow = 0`) and matched latency measurements.

## Official IKET compatibility track (slated for gradual removal)

Keep ordinary IKET when a supported transformation cannot establish a useful improvement.

- **M** is the compiled image with ordinary IKET placeholders and metadata. **F(M)** is the actual official collector-patched executable, including recording paths and helpers. Analyze and measure this representation when claiming collected behavior. A valid edit to M does not prove the executed F(M) changed.
- Use one unchanged workload to compare U, ordinary collected IKET, and the collected candidate. Keep event meaning, participating warps/lanes, payloads, logical visits and buffer guarantees the same. Repair or refine the ordinary observation first when its meaning is ambiguous; apply that same view to both collected arms.
- For literal GPR-addressed IKET points, preserve the actual LEA/store template and original rank readiness witness. A paired address needs unchanged ownership and value across its entire PUSH→POP region; owned endpoints do not justify release/reacquire. Keep its register out of timestamp/payload allocation and in store-retirement holds. `full_warp_election` is an independently justified source fact, not a result inferred from ELECT or `__syncwarp()`.
- Start from actual native IKET recording templates. Preserve IDs, payload widths, participation, cursor/buffer behavior and clock interpretation. Replacing the recorder or silently changing its time domain breaks the comparison.
- Run the implemented single transformation with original U, ordinary marked M, and the ordered source-site plan (which contains `kernel`):

```bash
python -m aiket U.cubin M.cubin sites.json -o A.cubin
```

  The tool resolves `nvdisasm` on PATH and uses official `iket.Context`; it writes A and `A.json`. Its native ELECT rule is limited to the observed SM90 PT-input form and a conservative first-guard issue age 13. Successful metadata/decoding checks do not prove that an application loaded A. C++ can use its existing driver/cache input or replace one unique top-level captured kernel with `include/aiket/graph.hpp`; instantiate a new graph executable and retain the capture buffers/module. Default native CuTe DSL can use `aiket.cute.bind_transformed_cute` before first launch. Keep the official collector and verify the actual final executable.
- Current native evidence covers the retained SM90/Hopper U32/POP and native CuTe START/END paths, with the examined register, predicate and direct/reconvergent control forms.
- Timing benchmarks must retain all three groups — U, ordinary IKET (`F(M)`) and candidate (`F(A)`) — on an unchanged workload using paired order-swapped runs plus an A/A noise baseline, and state whether measurements cover the target kernel alone or the full call.

## Decide whether to retain a rule

Screen the smallest source-supported hypothesis before a wider kernel panel. Distinguish original-computation fidelity, added instructions/resources, record bytes and event populations from runtime perturbation. A smaller static body is not automatically a cheaper dynamic recording path.

Use actual final bodies, numerical outputs and complete raw/decoded records to check the changed behavior. Measure matching U / ordinary IKET / candidate workloads with paired/reversed order and A/A noise; identify whether timing covers the target kernel or the full call. Trace durations alone do not establish hardware busy time or improved accuracy.

Use separate module copies and loading permutations that exchange candidate and baseline positions. A full reversal can keep both candidate copies in the middle. Verify the actual module orders and report each copy contrast from the same timing windows.

Promote a reusable rule only for repeatable positive value in its demonstrated scope, beyond measurement noise, with preserved observations and correctness. Keep neutral, regressing and unresolved candidates and their evidence outside product code/skills. A tested lack of improvement means the unchanged path remains a valid choice in that scope; it does not establish a global optimum.
