# 07 Hardware Hazards, Warp Roles, and Zero Extra GPRs

> Language: **English** | [中文](07-hazards-roles-and-zero-gpr.zh.md) | [Handbook Home](README.md)
>
> **Chapter goal**: Decide whether a logically dead register is actually safe to borrow, distinguishing site liveness, hardware occupancy, and warp register budgets.
>
> **Source files**: [hazards.py](../../aiket/hazards.py), [roles.py](../../aiket/roles.py)

Once a restaurant sends a ticket into the kitchen, the server may already have flipped to the next page of the order pad, yet the chef might still be reading the old ticket. On a GPU, the fact that the program will never read a value again does not guarantee that an earlier instruction has already fetched it. A probe may overwrite a register only when both conditions hold.

## Three Timing Questions

| Question | Direction of analysis | Corresponding output |
| --- | --- | --- |
| Will anyone read the old value later? | Look forward from the current PC along possible paths | `register_liveness` |
| Do already-issued operations still occupy the register? | Propagate forward from entry to the current PC | `pending_register_holds`, `pending_tensor_holds` |
| Would touching this register violate the order of upcoming tensor ops? | Propagate backward across control flow to the original fence | `tensor_fence_uses` |

You also need to know how many registers the warp executing this PC actually owns at that moment. Even if `R100` is completely idle, a warp with a quota of 40 cannot put a timestamp there.

## Reading a Scoreboard Ticket

Here, each scoreboard slot tracks an in-flight read or write. `Control.from_word` unpacks the control fields embedded in an instruction word. Ordinary slots are numbered 0 through 5, and bit `i` of the wait mask corresponds to slot `i`.

```text
Original program issues STG   read_barrier = 2
                                     |
                                     v
                              (2, data register)
                              (2, address register)
                                     |
Next ordinary instruction            |    probe wants to borrow one of these
                                     |
Unconditional wait_mask = 0b100      +--> releases slot 2 holds for successors
```

If the store address uses `R4.64`, both halves `R4` and `R5` can appear in the hold set. Logically, `STG` reads both address and data, and its read barrier governs when those **inputs** may be reused.

`scoreboard_holds` returns the state **before** each instruction executes. Thus, a waiting instruction still sees the old holds at its entry and clears them in its output state. A probe spliced right before that wait instruction must respect those old holds too.

## Recomputing a Release on the CPU

The example below supplies already-decoded register sets so the machine words carry only the control fields being illustrated.

```python
from aiket.flow import scoreboard_holds
from aiket.isa import Control, Instruction

empty = frozenset()
store = Instruction(
    0, Control(read_barrier=2).apply(0), "STG", frozenset({"R4", "R5", "R8"}),
    empty, None, None, "fallthrough", "STG",
)
wait = Instruction(
    16, Control(wait_mask=4).apply(0), "NOP", empty, empty,
    None, None, "fallthrough", "NOP",
)
end = Instruction(
    32, Control().apply(0), "EXIT", empty, empty, None, None, "exit", "EXIT",
)
held = scoreboard_holds([store, wait, end])
for pc in (0, 16, 32):
    print(pc, sorted(held[pc].reads))
```

Expected output:

```text
0 []
16 [(2, 'R4'), (2, 'R5'), (2, 'R8')]
32 []
```

Now change a single condition—guard the wait with a predicate—and recompute:

```python
from dataclasses import replace

guarded = replace(wait, predicate="P0", reads=frozenset({"P0"}))
print(sorted(scoreboard_holds([store, guarded, end])[32].reads))
```

```text
[(2, 'R4'), (2, 'R5'), (2, 'R8')]
```

When `P0` is false, the wait may be skipped. Likewise, control-flow join points take the union of incoming paths. Merely overwriting a register of the same name or reusing the same slot ID in another instruction never causes the model to drop an existing hold.

Read and write slots track register-file dependencies. Even after a TMA store's inputs become reusable, determining when the memory it wrote is visible to other threads still depends on the synchronization protocol used by that kernel.

## Tensor Instructions Have Their Own Lifecycle

SM90 `HGMMA` and `QGMMA` instructions execute asynchronously. `TensorHolds` stores the operands of the uncommitted group in `open` and those of still-potentially-in-flight committed groups in `committed`. Both sets include full read and write operands.

```text
Uncommitted MMA A     open = A                 committed = {}
MMA B with gsb0       open = {}                committed = A ∪ B
Partial wait          open = {}                committed = A ∪ B
Unconditional wait 0  open = {}                committed = {}
```

The diagram assumes the committing instruction is unpredicated. If the commit can be skipped, the model preserves the existing `open` set. `WARPGROUP.DEPBAR.LE gsb0, 0` clears `committed` only when unpredicated; positive wait thresholds do not selectively retire groups by age in this model.

```text
ARRIVE
   |
   |       temporarily write a future accumulator here?
   v
HGMMA ... R24, ...
   |
   v
DEPBAR
```

Even if the upcoming MMA writes `R24` for the first time and its old value is dead, writing `R24` in a probe inserts a register access between the original `WARPGROUP.ARRIVE` and the MMA. `tensor_fence_uses` propagates backward to collect upcoming MMA GPRs across this region so the allocator avoids the entire accumulator group.

| Operation | Effect on forward in-flight groups | Effect on backward future set |
| --- | --- | --- |
| MMA | Adds to current group or commits | Adds accessed GPRs |
| Unconditional `WARPGROUP.ARRIVE` | Does not clear committed groups | Stops backward propagation of future accesses |
| Unconditional wait 0 | Clears committed groups | Does not act as an operand fence |

So whenever ordinary scoreboard slots look clear, you still must consult both tensor sets separately.

## Loads Without a Write Scoreboard Slot

The original compiler sometimes leaves behind a load whose logical result is never read. If that load has no ordinary write slot, a slow memory response can still arrive after the probe and overwrite the probe's timestamp.

```text
Original LDC R1  ----- issued ---------------------------> writes back R1
Probe                         writes clock to R1 ... reads R1
                                                        ^
                                              may already be overwritten
```

For designated unbarriered load classes, standalone performs an extra forward pass that holds their destination registers until the original program performs an unconditional read. Near exits, it also checks source registers of unbarriered memory operations. See [standalone.py](../../aiket/standalone.py) for the exact scope and implementation.

## Warp Roles Explain Reachability

In producer/consumer kernels, different groups of warps follow different paths. `warp_lifetime_accesses` accepts caller-supplied `RoleFacts`, traverses each warp's branch choices to find which warps can reach a given PC, and takes the union of registers read or written across those warps' entire reachable lifetimes.

```text
             branch 0
             /      \
warp 0 -> 16          32 <- warp 1
           |           |
         EXIT        EXIT
```

Suppose a block has 64 threads and source plus binary inspection independently confirm the branch choices above. The corresponding facts JSON uses decimal PCs as keys:

```json
{
  "block_threads": 64,
  "branch_choices_by_warp": {
    "0": {"0": [16]},
    "1": {"0": [32]}
  }
}
```

If only warp 1's path touches `R20`, then the role-lifetime set at PC 16 does not include `R20` merely because the other path uses it. If the two paths later reconverge, the shared PC sees the potential accesses of both warp groups.

Blocks must consist of full warps and supply an entry for every warp. Unconstrained branches keep all successors; constrained sets must be non-empty and must contain only genuine successors of that branch. Role facts describe the concrete kernel—the function never guesses branch outcomes from names like `"producer"`.

The official backend uses role lifetimes in `restore.py` to filter candidates. Standalone site selection works directly from liveness, hardware holds, and related sets. When reading either path, check where those facts are actually consumed. See [restore.py](../../aiket/restore.py).

## Dynamic Quotas Follow the Success Predicate

`register_budgets` starts from the established entry quota. `USETMAXREG.TRY_ALLOC.CTAPOOL` requests an absolute cap and may succeed or fail. Even if its immediate operand says 160, the failure path retains the previous quota.

```text
entry cap = 40
       |
       v
TRY_ALLOC ..., 160
       |
       +-- success: cap = 160, result predicate is true
       |
       +-- failure: cap =  40, result predicate is false
```

Across recognized predicate copies and conditional branches, the analysis routes the success and failure caps onto their respective edges. If an intervening instruction overwrites the result predicate, that correlation is lost and subsequent code must account for both possibilities.

| Field | Meaning |
| --- | --- |
| `possible_caps[pc]` | Set of quotas possible along reachable paths |
| `guaranteed_caps[pc]` | Minimum of that set |
| `cap_pairs[pc]` | Pairs of `(original_cap, current_cap)` correlated on the same path |

At a point where allocation success is unknown, `{40, 160}` yields a guaranteed cap of 40. A quota is only a count; picking an index also enforces the backend's usable-prefix rule. `roles.py` documents the empirical SM90 basis for avoiding the final two register indices.

## Hand-Working One Register Selection

`unused_gprs` selects globally unused, currently owned GPRs from the usable prefix and excludes `R1`. The example below shrinks the quota so the boundary is easy to see.

```python
from aiket.roles import unused_gprs

print(unused_gprs({"R0", "R2"}, {"R4"}, owned_count=8))
```

```text
[3, 5]
```

In this function, `8 - 2` leaves indices 0 through 5 eligible. Removing 0, 2, 4, and `R1` leaves two non-adjacent registers. If you need an even-aligned 64-bit register pair, two registers are still not enough to form one.

Ordinary standalone timestamp sites can borrow locally dead GPRs temporarily. Its two long-lived addresses, however, require two even-aligned UR pairs untouched anywhere in `U`. Entry-only temporary URs can fall back to indices that are dead at kernel entry.

If `P0` through `P6` are all logically live, an ordinary recording probe can borrow a predicate with no pending hardware holds, save its old boolean into a free GPR via `SEL`, and restore it afterward via `ISETP`. If all seven predicates have unretired hardware holds, saving the old boolean does not solve the conflict.

```text
Enter probe         Pk = original program predicate
SEL                 Rsave = 0 or 1
ELECT               Pk = lane writing this record
Record & wait       complete fetches of scratch operands
ISETP               Pk = (Rsave != 0)
Return to kernel
```

When every ordinary scoreboard slot is occupied, standalone is allowed to emit a wait first to reclaim a chosen slot, which can add stall cycles. "Zero extra GPRs" refers specifically to zero increase in static register count; scratch usage, instruction count, and runtime still have their own costs.

Explicit `--extra-registers` is accepted only for supported static-quota cases. Whenever the original kernel contains `USETMAXREG`, standalone refuses to bump the static register count. The site report fields `scratch_gpr`, `preserved_predicate`, and `reclaimed_scoreboard` explain each concrete choice.

## Summary and Next Chapter

Deciding whether a register can be borrowed requires checking future reads, previously issued work, tensor fences, and the active quota together. The next chapter uses these resources to assemble a probe that actually writes a record into the buffer.

[Previous · 06](06-sass-cfg-and-liveness.md) · [Next · 08](08-standalone-splicing.md)
