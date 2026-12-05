# 06 Deriving Register Liveness from SASS Read/Write Sets

> Language: **English** | [中文](06-sass-cfg-and-liveness.zh.md) | [Handbook Home](README.md)
>
> **Chapter goal**: Work through a branching SASS snippet by hand to identify every value that must stay intact at a probe entry, and explain how predicated writes and loops change the answer.
>
> **Source files**: [operands.py](../../aiket/operands.py), [flow.py](../../aiket/flow.py)

Can you wipe a signpost at an intersection today? That depends on whether anyone heading down any possible route still needs to read the old notice. Checking only the stretch of road straight ahead misses drivers who turn off. Replace road segments with instructions and the notice with a register's old value, and you have the exact problem liveness analysis solves.

## Taking One Instruction Apart

SASS is the machine instruction set executed by the GPU together with its assembly notation. A single PTX variable can live in different registers over its lifetime, and a single assembly operand can secretly span an entire group of physical registers.

```text
@P0 LDG.E.64 R8, desc[UR6][R4.64]
 |            |        |     |
 |            |        |     +-- address R4:R5
 |            |        +-------- descriptor UR6:UR7
 |            +----------------- result R8:R9
 +------------------------------ execution predicate
```

`R` denotes a per-thread general-purpose register (GPR), and `UR` denotes a uniform register. Predicates `P` and `UP` hold execution conditions. `RZ` represents the zero register; multi-register widths never expand out from `RZ`.

`Instruction` stores all of the following per line. Linking these records along PC edges turns local instruction facts into whole-function analysis.

| Field | Role |
| --- | --- |
| `pc`, `word`, `text` | Ties semantics back to the original PC, machine word, and disassembly |
| `reads`, `writes` | Logical register accesses of this instruction |
| `predicate` | Condition under which the instruction may be skipped |
| `flow`, `target` | Control-transfer category and direct target |
| `barrier`, `indirect_targets` | Convergence barrier ID or declared indirect jump targets |

`decode_register_instruction` extracts predicate and control-flow fields first, then interprets operand widths according to the specific instruction form. `PredicateInstruction` exposes only the predicate and control-flow projection; that projection is enough for predicate liveness, whereas GPR allocation needs the complete access sets.

## How Many Physical Registers One Name Covers

```python
from aiket.isa import operand_registers

print(sorted(operand_registers("desc[UR6][R4.64]")))
print(sorted(operand_registers("R8", width=4)))
print(sorted(operand_registers("RZ")))
```

Expected output:

```text
['R4', 'R5', 'UR6', 'UR7']
['R10', 'R11', 'R8', 'R9']
[]
```

The second line is sorted lexicographically; the actual contiguous indices are 8 through 11. The caller passes the width based on the opcode and operand position.

| Form | Decoding detail | Failure mode if you inspect only the first register |
| --- | --- | --- |
| `MOV.64` | Both source and destination expand | Misses the upper 32-bit half |
| `STG.E.128` | Reads four data registers | Misclassifies the trailing three as overwritable |
| `CS2R.32` | Destination width is 1 | `CS2R` without `.32` can take a two-register destination |
| `LDSM.16.M88.4` | Width 4 comes from explicitly enumerated variants | Easy to mistake `M88` for the register width |
| `HGMMA.64x64x16.F32.BF16` | Accumulator width is `N/2`, i.e., 32 | Underestimates the entire result register group |

Whether a tensor instruction's operands are still in flight inside the hardware is a separate question handled in the next chapter. Here, the first prerequisite is enumerating every register it touches.

## From a Listing to a Control-Flow Graph

`parse_listing` pairs each PC's disassembly line with its 16-byte word from the original text section. It checks that the PC sequence runs contiguously from 0 to the end of the section in 16-byte steps.

```text
Disassembly text    Machine words    Indirect targets from .nv.info
       \                 |                    /
        +----------------+-------------------+
                         |
                   Instruction[]
                         |
                   control_flow
                         |
                pc -> set of successor PCs
```

An ordinary instruction falls through to the next PC. A conditional branch has both taken and fallthrough successors. An unconditional exit has no successors, whereas a predicated exit can still fall through. `.DIV` branches also retain their fallthrough edge.

A `BRX` machine word alone is usually insufficient to enumerate its destinations. The parser requires its PC to match the metadata declaration, and any edge jumping outside the selected text section raises an error—otherwise an unanalyzed external path could read a value a probe just overwrote.

## Hand-Working a Diamond CFG

Consider this small teaching control-flow graph. `BRA` splits execution into two paths, and both eventually read `R2`. The left branch overwrites `R2` first; the right branch uses the incoming value directly.

```text
0x00  @P0 BRA 0x30
       |          \
       v           \
0x10  MOV R2, R3    |
       |            |
       v            v
0x20  BRA 0x30 --> 0x30 MOV R4, R2
                      |
                      v
                    0x40 EXIT
```

`register_liveness` returns the set of registers live **before** each instruction executes. A register belongs to that set if its old value can be read along any subsequent path before being overwritten.

```text
OUT(pc) = union of IN(succ) over all successors
KILL    = writes if unpredicated, empty set if predicated
IN(pc)  = reads ∪ (OUT(pc) - KILL)
```

Work backward from the exit. `EXIT` has no explicit reads, so its live-in set is empty in this example.

| PC | Successors | `OUT` | `IN` | Reasoning |
| --- | --- | --- | --- | --- |
| `0x40` | none | ∅ | ∅ | Exit reached |
| `0x30` | `0x40` | ∅ | `R2` | Reads `R2` |
| `0x20` | `0x30` | `R2` | `R2` | Branch does not modify registers |
| `0x10` | `0x20` | `R2` | `R3` | Unconditionally writes `R2`, reads `R3` |
| `0x00` | `0x10, 0x30` | `R2, R3` | `P0, R2, R3` | Also reads its own predicate |

If you insert a probe before `0x10`, logical liveness alone allows considering `R2` as a scratch candidate. Move that exact same probe before `0x00`, and the right-hand branch can read a corrupted value.

## Verifying the Table in Python

To exercise only the graph algorithm, construct decoded records directly. `word=0` is a placeholder here; `control_flow` and `register_liveness` consume the explicit semantic fields.

```python
from aiket.isa import Instruction
from aiket.flow import control_flow, register_liveness

r = frozenset
rows = [
    Instruction(0, 0, "@P0 BRA", r(["P0"]), r(), "P0", 48, "branch", "BRA"),
    Instruction(16, 0, "MOV R2, R3", r(["R3"]), r(["R2"]),
                None, None, "fallthrough", "MOV"),
    Instruction(32, 0, "BRA", r(), r(), None, 48, "branch", "BRA"),
    Instruction(48, 0, "MOV R4, R2", r(["R2"]), r(["R4"]),
                None, None, "fallthrough", "MOV"),
    Instruction(64, 0, "EXIT", r(), r(), None, None, "exit", "EXIT"),
]
edges = control_flow(rows)
live = register_liveness(rows)
for row in rows:
    print(hex(row.pc), sorted(edges[row.pc]), sorted(live[row.pc]))
```

Successors are printed in decimal:

```text
0x0 [16, 48] ['P0', 'R2', 'R3']
0x10 [32] ['R3']
0x20 [48] ['R2']
0x30 [64] ['R2']
0x40 [] []
```

Now change `0x10` to `@P1 MOV R2, R3`. If `P1` is false, `R2` keeps its old value and gets read at `0x30`. The new `IN(0x10)` becomes `{P1, R2, R3}`. A predicated write cannot kill an old value across all paths.

## Why Loops Require Iterative Backward Passes

On straight-line code, a single reverse pass already sees every successor's final set. At a back-edge, however, the successor is a smaller PC that has not yet been updated on the current pass.

```text
H:  uses R6                 <--+
    computes other values      |
T:  conditional branch to H ---+
    EXIT
```

All sets start empty. The first pass sees `R6` read at `H`; the second pass propagates `R6` from `H` back across the back-edge into `T`. Iteration stops once no set changes.

Consequently, even when the tail of a loop contains no subsequent straight-line read of `R6`, it may still have to preserve `R6` for the next iteration. Scanning only a few lines around a site in a long loop easily misses that dependency.

## Reconvergence and Function Calls

GPUs reconverge threads after divergent branches. `BSSY` establishes a barrier binding with a target PC, and `BSYNC` resolves its target from the bindings that can reach it. The same barrier ID `B0` can be reused at different places in one function.

```text
BSSY B0, A    ...    BSYNC B0
      |                    |
      +---- reaching ------+--> A

BSSY B0, B    ...    BSYNC B0
      |                    |
      +---- reaching ------+--> B
```

The graph builder propagates bindings along paths. An unconditional rebind replaces earlier bindings for the same barrier ID, while a predicated rebind preserves the skipped-path possibility. If any path reaches `BSYNC` without a binding, the builder can report `Unresolved BSYNC`. Merging every target ever assigned to `B0` would invent nonexistent edges.

For recognized relative calls, the algorithm searches from the callee entry for reachable relative returns and wires each return back to the instruction after the call site. Multiple call sites yield multiple return successors. A relative return that cannot be linked to any call site raises an error.

## An Alternative Source of Read/Write Sets

For complex instructions, you can also use `parse_life_listing`, which consumes the register-access table printed by `nvdisasm --print-life-ranges`. Supported column headers are `GPR`, `PRED`, `UGPR`, and `UPRED`. Machine words are still read from the original cubin.

| Table symbol | Logical effect of the instruction |
| --- | --- |
| `v` | Read |
| `^` | Write |
| `x` | Read and write |
| Space or `:` | Adds no access to this line's read/write sets |

The implementation reads symbols at the exact column positions defined by the header while cross-checking registers explicitly named in the instruction text. When the table truncates high-numbered URs in an architecture-consistent way, any explicitly referenced untracked high UR is conservatively recorded as both read and written.

The disassembler may omit trailing alignment NOPs. The parser checks those trailing machine words one by one and fills in no-op effects only when they match the NOP encoding. Missing lines in the middle or real computation at the end are never silently filled in.

## Counting Probe Reads as Real Uses

Suppose `R9` is never read again by the original kernel, yet the user asks to record `R9` at a site. Running liveness on the unmodified program would let an earlier probe treat `R9` as scratch space.

```text
Original:     define R9 ---- (kernel has no later read)
With probe:   define R9 ---- probe reads R9 ---- original instruction
                                ^
                                adds a logical read
```

The standalone splicer merges every site's payload registers into the corresponding instruction's `reads` set and recomputes liveness. That single step protects the entire span between a value's definition and its observation site. See [standalone.py](../../aiket/standalone.py).

Logical death only proves that the original program will not read the old value later. An asynchronous instruction may still be fetching its operands, or the executing warp may not even hold a quota covering that register index. Those are the two extra layers needed to move from this chapter's `live` sets to physical allocation.

## Summary and Next Chapter

Given any insertion boundary, you can now list every old value that future paths may still read. The next chapter traces in-flight operations in the opposite direction and combines them with each warp's available register budget.

[Previous · 05](05-line-mapping-and-payloads.md) · [Next · 07](07-hazards-roles-and-zero-gpr.md)
