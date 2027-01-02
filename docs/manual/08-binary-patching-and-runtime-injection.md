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
| `immediate` | Default. Record at the observation boundary. Eligible adjacent range endpoints share one clock and store in stop mode. | Inspect the actual boundary and register count. |
| `sink` | On eligible SM90 and SM120 sites, keep the clock read in place and move the writeback later in the same straight-line region. | Requires stop mode, a tag-only or 32-bit register record (UR or GPR) and safe temporary storage. Store placement and cursor scheduling each look ahead at most 16 original instructions. |
| `deferred` | For qualifying pairs, retain both clock reads and write both events at a common boundary. | Check both sampled values, predicates and the intervening control flow. The paired path needs SM90 and the standard slab. |
| `interleaved` | Use the paired schedule but prepare the second tag before waiting on the first store. | The second offset must still use the advanced cursor. |
| `packed` | Combine eligible shared boundaries. Selected SM90 `WARPGROUP.DEPBAR.LE` pairs can occupy one 64-bit slot. | Requires a compatible payload-free stop plan. Inspect physical and logical IDs and the actual pairs. |

A requested schedule can contain immediate fallbacks. In `patched.json` look for `probe_schedule.requested`, `pairs`, `sunk`, `shared_boundaries` and `fallback` as applicable. An immediate capture emits this section only when sharing a boundary.

**Shared END and START.** The SASS recorder checks consecutive sites after placement and before scheduling writeback. A fallback retains the shared clock. Payload-free packed plans retain their first-ID tag encoding. Two different named ranges can share when the first ends exactly where the second starts. Both requested PCs and both resolved PCs must be identical. Both sites must be 32-bit, and the END must have no payload binding, including no literal zero. A mark between the sites, a shifted probe, a wider endpoint or ring mode keeps them separate. Other SYNC or wide sites in the same plan keep their own records.

For `shared_end_start`, the START probe supplies the physical site ID, register allocation and clock. Its payload can come from a register, a uniform register or a constant. Both logical IDs refer to the same emitted span in `probe_layout.spans`. A zero `probe_instruction_count` for the END means it shares the START code. The reader uses [the recorded encoding](07-buffering-aggregation-and-registers.md) to restore both endpoints. Packed files with `record_encoding.kind = tag32_pairs` rely on that metadata to expand logical events.

**Single-site sink.** The scheduler can cross eligible unpredicated instructions within one basic block. It keeps the read at the sample PC and proves register availability through writeback. It stops at pending waits, control flow, side entries and other probes. The election may move ahead of the store when a predicate stays available. The store retains its operand wait before cursor advancement. Inspect `sample_pc`, `elect_pc` and `writeback_pc` in the original image and `clock_pc` and `store_pc` in the patched image. A later write can change where a warp waits.

**Preparing a sunk store.** In standard stop mode the scheduler can move the tag LEA and uniform offset calculation ahead of the store. A late payload copy moves with them only if its destination remains available through the store. An overwritten GPR still needs a snapshot at the sample. The scheduler jointly places ELECT and preparation within the proven window, keeping the predicate free and counting only encoded stalls. It preserves at least 14 cycles from ELECT to the guarded store, six from the clock read to the tag, and six from the tag to the store. It keeps the previous schedule unless the combined stall decreases.

For each sunk record, `elect_stall` gives the encoded ELECT spacing. If preparation moves, `prepare_before_pc` identifies its original instruction boundary and `offset_stall` gives the new spacing after the offset calculation. Older captures may lack these fields. Use the insertion map to locate these instructions in the patched image. A shorter encoded stall does not guarantee lower kernel latency.

**Cursor scheduling.** For a sunk standard stop-mode store, AIKET keeps the unconditional scoreboard wait on the bounds comparison. It can place independent original work before that comparison, between the comparison and guarded increment, and after the increment. The store sources, election predicate and read-barrier slot must remain untouched until the wait. A wait on an unrelated slot can occur in that interval. The cursor, offset and uniform predicate are reserved throughout the kernel. Only encoded minimum issue spacing counts toward the two original dependencies. The scheduler shortens each stall by the spacing it can prove, retaining at least one cycle. It stays inside the straight-line region and stops before another probe or side entry. Compact buffers keep their existing sequence.

When this optimization applies, each affected entry in `probe_schedule.sunk` also reports `wait_before_pc` and `advance_before_pc` in the original image. Either can equal `writeback_pc`. The `compare_stall` and `advance_stall` values are encoded spacing, not measured duration. Inspect the relocated instructions through `probe_layout.insertions`. Older captures without these fields do not describe separate cursor placements.

**Uniform payloads.** The scheduler uses the same proof on supported targets. It can cross selected register operations and ordinary constant or shared loads. It stops before any write to the payload UR, including the high half of a paired destination. Only the clock register must stay free throughout the window. An even GPR pair must be available at writeback. A MOV reads the unchanged UR into the upper register before the tag calculation, allowing one 64-bit store. The decoder still applies the original payload addend.

**Lane payloads.** A stable 32-bit GPR can directly supply the upper half of a 64-bit store when the adjacent lower register is even and free for the clock throughout the window. Otherwise, an identity LEA copies the stable value into a free upper half at writeback. If an intervening instruction writes the source, the recorder copies all lanes immediately after the clock read and keeps both scratch registers free through the store. When the first instruction already reads that register, the snapshot can consume it immediately. Otherwise it keeps the eight-cycle delay of the immediate probe. The active lanes must stay unchanged through election. The store still records one elected lane per warp. The reader applies the same payload addend. Unsafe windows and wide records retain immediate stores. Check the [probe benchmark](../../tools/probe_bench/README.md) for separate timing controls.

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
