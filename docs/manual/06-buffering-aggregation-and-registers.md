# 6. Buffering, Aggregation, and Registers

## 6.1. Per-Warp Trace Buffer Layouts and 1019/123 Auto-Fit

Every warp writes into its own contiguous slab in global memory consisting of a fixed 32-byte warp header (entry/exit global timer, entry/exit SM clock, optional packed hardware warp ID, and flags) followed by a sequence of 8-byte event records (site ID and SM cycle timestamp).

AIKET supports two slab addressing modes:

| Mode | Uniform Register Footprint | Header + Slots | Auto-Fit Default Capacity | When Used |
| :--- | :--- | :--- | :--- | :--- |
| Standard | 5 UR + 1 UP | 32 B header + 8 B per record | 1019 records (8,192 B) or 123 records (1,024 B) | Default when sufficient UR and UP are free |
| Compact (`--compact-slab`) | 2 UR + 0 UP | Power-of-2 aligned slab with cursor | 1019 records (8,192 B) or 123 records (1,024 B) | Automatic on UR/UP-saturated kernels (for example, 7-UP saturated MegaMoE) |

Default capacities of 1019 and 123 records are sized specifically so that `32 + 8*1019 = 8,184 B <= 8,192 B` and `32 + 8*123 = 1,016 B <= 1,024 B`. Avoiding an extra 40 bytes prevents crossing a power-of-2 stride boundary and doubling total trace memory footprint on large grids.

- `--auto skeleton`, `--auto pcsamp`, and `--auto async` default to 1019 records per warp.
- `--auto cta` allocates only the 32-byte header (zero interior records).
- Explicit `--range`/`--mark` plans without an `auto_*` base default to 123 records per warp unless `--capacity N` is specified.
- Incremental refinement via `--sites` inherits `auto_*` capacity (>= 1019) automatically when `--capacity` is omitted.

## 6.2. Overflow Policies: Stop-on-Full Buffer and Ring Buffer

For kernels whose loop iterations exceed a compact slab, AIKET provides two safe, bounded-memory overflow policies:

- **Stop-on-Full Buffer (`--overflow-mode stop`, default)**: Records the prologue and initial steady-state iterations until the warp slab fills, then stops writing without corrupting adjacent slabs.
- **Ring Buffer (`--overflow-mode ring`)**: Wraps modulo slab capacity to retain the most recent steady-state iterations and the epilogue drain.

Combining one `stop` capture (prologue + early steady state) with one `ring` capture (late steady state + epilogue) covers both ends of arbitrarily long persistent loops inside an 8 KB/warp memory budget. Periodic PM Sampling (`--pm`) runs independently of sequence length and provides 100% temporal coverage across the middle of the launch so mid-kernel dips are never missed.

When `overflow_warps > 0` or `ring_wrapped_warps > 0`, `show --agent` always emits `overflow_guidance` steering the user or agent toward `--record-mode reg-sum` (constant-space totals) or `--overflow-mode ring` (tail capture), alongside `suggested_capacity`.

## 6.3. In-Register Aggregation: `reg-sum` and `reg-last`

When profiling 1–5 narrowed hot ranges inside a long loop (thousands to millions of iterations), per-event global memory stores add unnecessary L2 traffic and risk buffer overflow. AIKET provides two **In-Register Aggregation** modes that execute zero global stores inside the loop body and flush a fixed `32 + 8*K` bytes per warp once at kernel exit:

- `--record-mode reg-sum`: Accumulates `(sum_cycles, count)` in registers across every iteration of each selected range. At decoding time, AIKET reports total cycles, iteration count, mean cycles per visit, and `pct_of_active_warp_cycles`.
- `--record-mode reg-last`: Retains only the final iteration's `(t_start, t_end)` timestamp pair per range.

Both modes work with `--range NAME=0xSTART-0xEND` or source line ranges and automatically reuse idle GPRs inside the active warpgroup role's scope (including on `USETMAXREG` kernels where static register count cannot grow).

## 6.4. Register Allocation and Occupancy Preservation

AIKET's register allocator follows a strict priority order designed to preserve Occupancy and avoid Register Spill:

1. **Free uniform registers and predicates**: Search live-out and never-used UR/UP pairs for slab base/cursor state. If UP slots are saturated while a UR pair remains free, fall back automatically to the 2-UR / 0-UP compact slab.
2. **Unused GPRs within existing allocation**: On fixed-allocation `USETMAXREG` warpgroup-specialized kernels (such as FA3 and MegaMoE), static `REGCOUNT` cannot be raised. AIKET analyzes post-`TRY_ALLOC` dominator scopes to find allocated-but-unused GPRs belonging strictly to the active role and flushes only on that role's exit paths.
3. **Occupancy-neutral register headroom (`--extra-registers auto`)**: On non-`USETMAXREG` kernels where in-place dead registers are exhausted, AIKET consults the SM register-file allocation granularity plateau and grows static allocation only up to the maximum count that keeps theoretical resident CTAs per SM unchanged.
4. **Explicit override (`--extra-registers N`)**: Allows controlled experiments with an explicit integer register bump; AIKET records the resulting `register_delta` in `patched.json` and `fidelity`.

If no safe register assignment can be proven for a site under the current policy, AIKET refuses explicitly rather than clobbering live state.
