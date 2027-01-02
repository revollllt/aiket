# 7. Buffering, Aggregation and Registers

Choose what to keep before choosing a buffer size. A timeline preserves visit order up to its capacity. A register sum preserves totals across repeated visits. A final pair preserves the last visit. Each choice changes what the decoder can recover.

![Six observations at cycles 10, 30, 40, 70, 90 and 100. A four-slot stop buffer retains A through D. A ring retains C through F. Register modes keep the sum and count or the final pair.](figures/fig7-warp-buffer.svg)

*Figure 7. Three visits to one range. Each endpoint uses one ordinary slot. The ring row shows chronological readout after wrapping. The register modes are alternative captures.*

## 7.1. Physical layout

A **slab** is the contiguous slice of the trace buffer assigned to one warp. The [record format](../../aiket/site_format.py) and [decoder](../../aiket/timeline/scan.py) use the following layout for a standard timeline.

| Region | Size | Contents |
| --- | ---: | --- |
| Header | 32 B | Entry and exit global timers and SM clocks, placement and cursor metadata. `--hw-warpid` can also pack an entry hardware warp ID on SM90. |
| Ordinary slot | 8 B | A 32-bit word with the low six bits for site ID and the remaining 26 for cycles, plus a 32-bit payload word |
| Sync or wide payload | 16 B | Two slots. A sync supplies a full clock anchor. A wide value carries both halves of the payload. |
| Overflow space and padding | Mode-dependent | Allows the recorder to handle boundary stores without entering the next warp's slab |

**Slot size and bytes stored are different.** In `stop` mode the buffer starts cleared. An ordinary probe without a payload can write only the tag word and leave its zero payload word alone, even when another site records a value. The cursor still advances by eight bytes. Ring mode reuses slots, so an ordinary record must also replace the old payload. Check `elided_zero_payload_sites` in the report. See the [record probe sequence](../wiki/14-standalone-probes-and-ring.md).

**Shared boundaries.** With `record_encoding.version = 1` and `kind = shared_end_start`, one ordinary slot represents two logical events. Each entry in `record_encoding.shared_boundaries` maps a physical START ID to ordered `logical_site_ids` of the form `[end_id, start_id]`. The decoder emits END first with no payload, then START with the original raw payload and its own addend. Both use the same SM clock and calibrated timestamp. Capacity and overflow count physical slots. Event counts, range pairing and Perfetto slices use the expanded sequence.

Site ID zero denotes an empty ordinary slot. Packed writeback can use a different encoding. Always read `record_encoding` and the actual `warp_slab_bytes` in `patched.json`. The full trace allocation scales with the number of launched warps, including warps that never visit an interior site.

For example, a grid of 132 CTAs with 384 threads each contains 132 × 12 = 1,584 warps. Headers alone occupy 50,688 B. A stride of 8,192 B reserves 12,976,128 B for the same grid, or 12.375 MiB. This is a sizing example, independent of the number of events ultimately recorded.

## 7.2. Capacity and addressing

With ordinary one-slot records and `stop` mode, the raw allocation includes a 32-byte header **and an 8-byte overflow slot**. Automatic fitting makes room for both. The [slab allocator](../../aiket/instrumentation/scratch.py) applies the fit before choosing standard or compact addressing.

| Request on `trace` | Nominal slots | Usable slots | Bytes per warp in this case |
| --- | ---: | ---: | ---: |
| `--auto cta` | No interior events | 0 | 32 |
| Skeleton, async or PC-guided timeline with ordinary sites | 1,024 | 1,019 | 32 + 1,019 × 8 + 8 = 8,192 |
| Ordinary explicit ranges or marks | 128 | 123 | 32 + 123 × 8 + 8 = 1,024 |
| Explicit `--capacity 128`, standard addressing | 128 | 128 | 1,064 |
| Explicit `--capacity 128 --compact-slab` | 128 | 128 | 2,048 |

The final two rows explain why an explicit capacity can increase memory consumption. Standard addressing uses the raw stride. Compact addressing rounds up to a power of two. A compact ring also needs the advanced cursor offset strictly inside the slab. Wide records change the space calculation. Check `capacity_per_warp` and `slab_mode` instead of applying the table to all records.

For `--sites`, [capacity inference](../../aiket/placement/plan.py) starts automatic plans at a nominal minimum of 1,024 slots, retaining a larger saved capacity when available. Other saved plans with a capacity of at least 512 can preserve it. Smaller ordinary plans start from 128. Explicit `--capacity` overrides inference. The low-level `splice` command has its own default of 64.

## 7.3. What to do when a timeline fills

| Policy | Retained evidence | Next question |
| --- | --- | --- |
| `--overflow-mode stop`, the default | Earliest records. The cursor clamps at the limit. | How did the pipeline fill? |
| `--overflow-mode ring` | Most recent records, reconstructed from the cursor | What happened near exit? |

In Figure 7 the visits last 20, 30 and 10 cycles. Four slots retain the first two or the last two visits. A wrap can split a pair, leaving a start or end without its counterpart. For ring mode with 64-bit payloads, the splicer requires uniform two-slot records and an even capacity.

Inspect `overflow_warps`, `ring_wrapped_warps` and unmatched endpoints. A lost prefix or suffix makes full-launch event statistics incomplete. Two separate stop and ring captures show different executions. They cannot reconstruct an exact missing middle. Periodic counters can provide context but may miss short events.

## 7.4. Register aggregation

For `K` supported ranges, each warp reserves `32 + 8 × K` bytes. The probes keep state in registers and flush it at exit. This removes the recorder's per-visit global stores while increasing the number of live registers.

| Mode | Persistent GPRs per range | Result for Figure 7 |
| --- | ---: | --- |
| `reg-sum` | 3, for start, sum and count | 60 cycles across 3 visits, mean 20. Individual durations and order are unavailable. |
| `reg-last` | 2, for start and end | The pair (90, 100). Earlier visits are unavailable. |

Use matched, distinct start and end PCs with a unique name per range and no payload. The [register recorder](../../aiket/instrumentation/standalone.py) checks paths through the endpoints and allocation at the exits. An explicit point or sync is not a valid range pair. Automatic plans can filter out points. Register availability limits how many ranges fit. The 32-bit sums and counters are finite. Check wrap warnings on long launches.

## 7.5. Register budgets

The standard timeline cursor and bounds check normally use five uniform registers (URs) and one uniform predicate (UP). If these are unavailable, compact addressing needs one untouched even UR pair and no persistent UP. Initialization and individual probes can still need temporary registers. Header-only recording has different needs.

At each candidate site AIKET excludes live values, outstanding reads and writes, and registers beyond the guaranteed quota. On kernels that redistribute registers with `USETMAXREG`, static growth is disabled. A budget established after a successful allocation applies only on paths where it is guaranteed.

`--extra-registers auto` first attempts reuse. Where allowed, it can use the [register allocation plateau](../../aiket/instrumentation/occupancy.py) to preserve theoretical residency. For example, 65 and 72 GPRs per thread both round to nine allocation quanta of eight. The kernel's own limit can still rule out growth. Use `--extra-registers 0` to forbid growth. An explicit positive request must meet metadata constraints. Compare the reported register counts and residency evidence. Equal theoretical residency alone cannot establish equal runtime.

---

[Manual](index.md)  ·  [Previous](06-probe-sites-and-plan-contract.md)  ·  [Next](08-binary-patching-and-runtime-injection.md)
