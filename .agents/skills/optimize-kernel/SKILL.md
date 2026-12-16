---
name: optimize-kernel
description: Use AIKET to investigate per-warp GPU kernel timing, verify site placement and evaluate optimization changes.
---

# Optimize GPU kernels with AIKET

Use benchmarks and NCU for throughput, occupancy, spills and bandwidth.
Use AIKET for warp lifetimes, phase durations, CTA tails, peer timing and
producer/consumer waits. Start with one question and identify the exact
kernel symbol, loaded module, build flags, input shape and launch geometry.
Keep the original production binary (`U.cubin`) for correctness and timing.

## Choose an observation

- With line information, select `--range NAME=[FILE:]START[@OCC]-END[@OCC]`,
  `--mark` or `--sync`. For JIT capture, omit `--cubin` and supply
  `--kernel NAME` and the target command.
- For CUDA C++, use `--source kernel.cu` with `AIKET_START("gemm", tile)`,
  `AIKET_END("gemm")` and `AIKET_POINT("ready")`. The default SASS backend
  inserts probes after compilation. Check the inferred payload and register.
- With explicit numbered markers, compile a companion image using
  `-DAIKET_ENABLE=1 -lineinfo`. Use `--marked M.cubin` to locate sentinels
  in the original image. Only the patched copy of U runs. Review ambiguous
  matches in `sites.json`. Use `--sites sites.json` for explicit SASS PCs.
- For CUDA expressions, use the [nvcc source recorder](../../../GETTING_STARTED.md#nvcc-source-recorder)
  with `--backend source --source kernel.cu --cubin U.cubin` and
  `--nvcc-command` or `--compile-commands`. Inspect the temporary build with
  `--dry-run`. Verify lane 0 participation, register use, scheduling, FFMA
  contraction and output accuracy. Adjacent END and START calls can share
  one clock reading while consuming two records. A zero gap at that boundary
  gives no evidence of async completion.

## Audit, capture and inspect

```bash
aiket trace --cubin U.cubin --source kernel.cu --out-dir OUT --dry-run
aiket trace --cubin U.cubin --source kernel.cu --out-dir OUT -- ./workload
aiket show OUT
aiket show OUT --pipeline
aiket compare BASELINE_OUT CANDIDATE_OUT
aiket report OUT -o OUT/report.html
aiket export OUT -o OUT/trace.pftrace
```

1. Check the instructions around each PC and the static SASS opcode counts in
   `[start_pc, end_pc)`. Verify the intended issue, barrier and wait boundaries.
   Inspect ambiguous occurrences, branch arms, shifted probes and warnings for
   async work without a wait. Static opcode counts cannot tell which path ran.
2. Preserve `trace.bin`, `launch.json`, `patched.json` and `summary.json`.
   Read the `fidelity` banner first (backend, GPR delta, shifted sites, missing
   lifetimes, unmatched events, overflow, ring wrap, ambiguous 26-bit clocks,
   mixed-SM CTAs and fallback calibration segments). Increase `--capacity` for
   a complete history. Sync records use two slots each.
3. Read `cta_work` for active vs. idle CTAs, SM distribution, co-residency and
   equal-work tail peers; use `launch_tail` for CTA drain, `visit_dynamics` for
   first/interior/last visits, `show --pipeline` for measured SM-cycle overlap,
   and `aiket compare` to diff two versions or a reference. Confirm task
   identity before pairing repeated tile IDs.
4. Click an interval in the report and run `aiket show OUT --select "$TOKEN" --peers 4`
   for a selection on warp 4. Check site pairs, payload or temporal alignment,
   and partial histories. Use `aiket.load_trace("OUT", cta=(0, 0, 0))` for raw rows.
5. For [async waits and slot reuse](../../../GETTING_STARTED.md#async-waits-and-slot-reuse),
   bind audited sites in a separate plan. Run `aiket show OUT --async-plan plan.json --visit 0`.
   Pass the same plan and optional `--cta X,Y,Z` to report or export. Check
   commits, wait returns, participant sets, generation and slot payloads.
   Unconfirmed groups can already have completed. Summed waits across warps
   cannot establish recoverable kernel time.

## Validate the change

Change one variable. Check numerical output, resource use, record completeness
and perturbation separately. Compare warmed, paired uninstrumented runs in
both orders against run-to-run noise. Report latency in µs, TFLOPS and MFU
with the measurement scope. Retain negative and inconclusive results outside
the product tree.

If AIKET refuses a site, inspect the [ISA notes](../../../docs/isa_notes/README.md)
and isolate the smallest reproducer. Preserve CFG liveness, per-role
`USETMAXREG` limits, predicate and scoreboard dependencies, outstanding tensor
operands and relocations. Generalize by instruction semantics. Avoid rules
keyed by kernel, PC, register or shape. Test the supported and rejected forms
on CPU before checking loaded binaries, outputs, records and timing on GPU.
