# 8. Binary Patching and Runtime Injection

A request such as `--range math=0x80-0xc0` names boundaries in the unmodified kernel. The runtime must execute a different image while keeping its arguments, launch parameters and records associated with the right original kernel. This chapter follows that transition.

## 8.1. Check the original image

The [binary splicer](../../aiket/instrumentation/standalone.py) reads the target symbol and its ELF metadata, decodes SASS, builds the control-flow graph and computes register effects. It accounts for branch and convergence targets, entry paths, conditional exits and supported internal calls. During static decoding, an unsupported instruction form can trigger a new analysis using `nvdisasm --print-life-ranges`. `--native-effects` requests this explicitly. A malformed life table stops the splice.

Several checks address distinct hazards.

| Check | Example of what could go wrong |
| --- | --- |
| Control flow and dominance | A branch enters a range after its start, or bypasses a deferred store. |
| Liveness and register quota | A scratch GPR overwrites a value used on a successor path, or exceeds the active role's register budget. |
| Pending accesses | An asynchronous operation may still read an operand even when a later instruction has no explicit use of it. |
| Scoreboard slot | A fence can hold a slot without naming a register. Reusing that slot can add a wait to the probe. |
| Relocation | Inserting instructions changes branch distances and the locations represented by a jump table. |

The splicer updates supported control transfers, metadata, parameter layout and exits as it emits the patched copy. It can relocate modeled `BRX` jump tables. An unmodeled indirect transfer, external device call or ambiguous mapping can make a safe splice impossible. Native life ranges do not resolve unknown control flow.

## 8.2. Distinguish the sample from the store

![The immediate schedule reads a clock and stores it before operation A. The sink schedule leaves the sample fixed and writes after C. The injector runs the patched CUBIN and saves the records.](figures/fig8-probe-writeback.svg)

*Figure 8. A schematic straight-line example. Moving the store extends the lifetime of the sampled value. The boxes omit predicate, tag, cursor and scoreboard instructions.*

The [writeback scheduler](../../aiket/instrumentation/schedule.py) considers the following choices for timeline recording.

| `--probe-schedule` | What changes | What to verify |
| --- | --- | --- |
| `immediate` | Default. Emit the recording sequence at the observation boundary. | Inspect the actual boundary and register count. |
| `sink` | On eligible SM90 sites, keep the clock read in place and move the writeback later in the same straight-line region. | Requires stop mode, an ordinary zero-payload record and safe temporary storage. The search is bounded to 16 instructions. |
| `deferred` | For qualifying pairs, retain both clock reads and write both events at a common boundary. | Check both sampled values, predicates and the intervening control flow. The paired path needs SM90 and the standard slab. |
| `interleaved` | Use the paired schedule but prepare the second tag before waiting on the first store. | The second offset must still use the advanced cursor. |
| `packed` | Combine eligible shared boundaries. Selected SM90 `WARPGROUP.DEPBAR.LE` pairs can occupy one 64-bit slot. | Requires a compatible payload-free stop plan. Inspect physical and logical IDs and the actual pairs. |

A requested schedule can contain immediate fallbacks. In `patched.json` look for `probe_schedule.requested`, `pairs`, `sunk`, `shared_boundaries` and `fallback` as applicable. The ordinary immediate path need not emit a schedule section. Packed files with `record_encoding.kind = tag32_pairs` rely on that metadata to expand logical events.

**Keep the PC spaces separate.** For an emitted site, `requested_pc` and `original_pc` are both in the original image. The latter is the selected boundary after any permitted local shift. `window_shift_insns` is their byte difference divided by 16. For a sunk site, `sample_pc` and `writeback_pc` describe boundaries in the original instruction stream, while `clock_pc` and `store_pc` locate actual instructions in the patched one. The optional `probe_layout` retains relocated spans and a patched listing. The original CUBIN alone cannot reconstruct this placement.

## 8.3. Resolve and substitute the target

The [Python launcher](../../aiket/runtime/profile.py) arranges for CUDA to load `libaiket_inject.so` through `CUDA_INJECTION64_PATH`. The [injector](../../aiket/runtime/aiket_inject.cpp) supports two routes into a traced launch.

- **Runtime interception.** With `--kernel NAME` and no `--cubin`, the injector captures module images at load, resolves the owning image and full launch symbol, and looks up a compatible splice. On a miss it invokes the internal splice helper. The default cache lives under `~/.cache/aiket`. Implicit marker discovery uses a private cache for the run because the source paths can become known only when the image is loaded.
- **Prepared image.** `trace --cubin` builds an image before invoking the workload. `profile` accepts a previously patched image and its matching metadata. The injector needs the original parameter layout, appended argument offset and warp stride to attach trace storage.

Direct launches may pass a `kernelParams` pointer array or packed `extra` argument buffer. The injector also handles supported host-launched graph executions with one target. A graph with multiple matching nodes, an unresolved owning module or conflicting submissions can be skipped or refused. Check stderr and the saved launch metadata. A workload that finished normally may still have produced no trace.

Activity overview and PC Sampling use separate collector modes. They do not substitute a probed launch. PM Sampling can run with the substituted kernel. The [invocation diagram](10-cli-reference.md) shows how those choices compose.

## 8.4. Multi-rank launches

Use one workload invocation that starts the participating ranks and passes the injection environment to them. The runtime distinguishes rank, device and process in file names such as `ranks/trace_r2_d2_p1234.bin`. Pair it with the matching launch metadata. Never pair an arbitrary rank buffer with the shared launch file.

Warmup skipping counts matching launches. On synchronized kernels, make sure the same target executes enough times on every rank. Check `ranks/`, the merged summary and the target geometry before comparing ranks. The root trace may be a link to a single complete rank. The other ranks remain separate.

---

[Manual](index.md)  ·  [Previous](07-buffering-aggregation-and-registers.md)  ·  [Next](09-agent-interface-and-schemas.md)
