# 10 Register Liveness Analysis: Predicate Semantics, Loop Back-Edges, and Multi-Pass Fixed-Point Walkthrough

> Language: **English** | [中文](10-liveness-and-fixed-point.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Build crisp intuition for register liveness analysis, master the backward fixed-point equations, understand why predicated writes (`@P0 MOV R2, R3`) **must never** kill `R2`, hand-trace a multi-pass convergence table over a real loop back-edge, and examine two critical engineering details around AIKET's liveness pass (`payload_reads` injection and the `PC 0x0` loop-back-edge special case).
>
> **Source**: [aiket/isa/flow.py](../../aiket/isa/flow.py), [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)

---

## 10.1 What Is "Liveness"? A Shared-Whiteboard Analogy

Picture a shared whiteboard mounted at every hallway corner in a building (representing register `R2`). Standing at corner `0x20`, you want to temporarily borrow `R2` to jot down a timestamp—**is it safe to erase the old number currently on the board?**

The test reduces to one plain-English question:
**Starting from here, along every possible future route, could even one person come read the old number before the board is completely overwritten?**

- If **yes** → the register is **Live** just *before* this instruction executes; a probe must not touch it.
- If **every future path** either never reads it again or unconditionally overwrites it before any read → the register is **Logically Dead** here, making it a first-stage candidate for zero-extra-GPR borrowing.

Keep this rule front and center: **liveness always looks into the future, so information propagates backward through the CFG from exits toward entry.**

---

## 10.2 Backward Dataflow Equations and the Predicate Pitfall

[`register_liveness()`](../../aiket/isa/flow.py#L199-L216) can reuse an existing control-flow graph. This example omits the optional argument.

```python
def register_liveness(instructions: Sequence[Instruction | PredicateInstruction]) -> dict[int, frozenset[str]]:
    """Backward fixed point over exactly the operand domain of the decoder."""
    successors = control_flow(instructions)
    live: dict[int, frozenset[str]] = {instruction.pc: frozenset() for instruction in instructions}
    changed = True
    while changed:
        changed = False
        for instruction in reversed(instructions):
            outgoing = frozenset().union(*(live[pc] for pc in successors[instruction.pc]))
            killed = instruction.writes if instruction.predicate is None else frozenset()
            incoming = instruction.reads | (outgoing - killed)
            changed |= incoming != live[instruction.pc]
            live[instruction.pc] = incoming
    return live
```

Written in standard dataflow notation, `live[pc]` denotes `IN(pc)`—the set of registers live **immediately before `pc` executes**:

```text
OUT(pc)  = ⋃_{s ∈ succ(pc)} IN(s)                     (union: live if ANY successor path reads it)
KILL(pc) = writes(pc)   if predicate(pc) is None      (only unconditional writes kill the old value!)
         = ∅            if predicate(pc) is not None  (predicated writes NEVER kill the old value!)
IN(pc)   = reads(pc) ∪ (OUT(pc) - KILL(pc))           (read here, plus needed later and not killed here)
```

### Why Must a Predicated Write (`@P0 MOV R2, R3`) Set `KILL = ∅`?

This is one of the sharpest differences between GPU SASS analysis and standard unpredicated CPU IR. Look at two adjacent instructions:

```text
  0x10: @P0 MOV R2, R3     # only threads with P0 == True overwrite R2!
  0x20: FADD R4, R2, R5    # ALL threads read R2!
```

- For lanes where `P0 == True`, `0x10` genuinely overwrites `R2` with `R3`.
- For lanes where **`P0 == False`**, hardware turns `0x10` into a no-op, so when those lanes reach `0x20`, they still read the **old value of `R2` from before `0x10`**!

If a probe inserted before `0x10` treated `R2` as dead and clobbered it, every `P0 == False` lane would compute garbage. `R2` may enter `KILL` only when **`instruction.predicate is None`** (an unconditional write guaranteeing that all active lanes overwrite `R2`).

---

## 10.3 Hand-Tracing Multi-Pass Convergence: Why Loops Need Multiple Passes

If every successor edge in the CFG points to a strictly higher PC (no backward edges to lower addresses), a single reverse pass over `reversed(instructions)` converges immediately. **As soon as the graph contains an edge targeting a lower PC—most commonly a loop back-edge or compiler-reordered basic block—one reverse pass is not enough.**

Let us hand-trace a realistic 7-instruction loop (`0x10..0x40`, with `0x40` branching back to `0x10`):

```text
  0x00: MOV R1, R0          # initialize R1 at entry (loop accumulator)
  ┌──► 0x10: FADD R1, R1, R2    # reads R1, R2; unconditionally writes R1
  │    0x20: @P0 MOV R2, R3     # predicated write to R2 (reads P0, R3; KILL = ∅!)
  │    0x30: IADD3 R5, R5, -1, RZ  # decrement loop counter R5
  └─── 0x40: @P1 BRA 0x10       # back-edge to 0x10, or fall through to 0x50
  0x50: STG.E [R6.64], R1   # store final R1 before exit (reads R6, R7, R1)
  0x60: EXIT
```

Start with `IN(pc) = ∅` everywhere and iterate backward (`0x60 → 0x00`):

### Pass 1 (at `0x40`, the back-edge sees `IN(0x10) = ∅`!)

| PC | Successors | `OUT` | `KILL` | `IN = reads ∪ (OUT - KILL)` | What Happened in Pass 1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0x60` | `∅` | `∅` | `∅` | `∅` | Kernel exit |
| `0x50` | `0x60` | `∅` | `∅` | `{R1, R6, R7}` | `STG` reads 64-bit address pair and value |
| `0x40` | `0x10, 0x50` | `{R1, R6, R7}` | `∅` | `{P1, R1, R6, R7}` | `IN(0x10)` is still `∅`; loop demand has not wrapped back yet |
| `0x30` | `0x40` | `{P1, R1, R6, R7}` | `{R5}` | `{P1, R1, R5, R6, R7}` | `IADD3` both reads and writes `R5` |
| `0x20` | `0x30` | `{P1, R1, R5, R6, R7}` | **`∅` (predicated!)** | `{P0, P1, R1, R3, R5, R6, R7}` | Notice `R2` has not arrived across the back-edge yet |
| `0x10` | `0x20` | `{P0, P1, R1, R3, R5, R6, R7}` | `{R1}` | `{P0, P1, R1, R2, R3, R5, R6, R7}` | `0x10` reads `R2`; now `IN(0x10)` contains `R2`, `P0`, `R3` |
| `0x00` | `0x10` | `{P0, P1, R1, R2, R3, R5, R6, R7}` | `{R1}` | `{P0, P1, R0, R2, R3, R5, R6, R7}` | `MOV R1, R0` kills `R1` and introduces `R0` |

**After Pass 1, `changed = True`!** Notice that during Pass 1, PCs `0x20`, `0x30`, and `0x40` did not yet know that the next loop iteration starting at `0x10` needs `R2`, `P0`, `R3`, and `R5`.

### Pass 2 (the back-edge feeds `IN(0x10)` back into `0x40 → 0x30 → 0x20`)

| PC | Newly Added to `OUT` in Pass 2 | Updated `IN` |
| :--- | :--- | :--- |
| `0x40` | Unions in `IN(0x10)`, adding **`{P0, R2, R3, R5}`** | `{P0, P1, R1, R2, R3, R5, R6, R7}` |
| `0x30` | Inherits `{P0, R2, R3}` | `{P0, P1, R1, R2, R3, R5, R6, R7}` |
| `0x20` | Inherits `{R2}`; because **`KILL = ∅`**, `R2` survives! | **`{P0, P1, R1, R2, R3, R5, R6, R7}`** |
| `0x10` | Unchanged | Unchanged |
| `0x00` | Unchanged | Unchanged |

### Pass 3 (Convergence Check)

Every `IN(pc)` across all 7 PCs matches Pass 2 identically, so `changed = False` and the loop terminates (guaranteed in finite steps because the register universe is finite and each pass grows monotonically).

Now contrast the key outcome:
- Before `0x20: @P0 MOV R2, R3`: **`R2` remains in `IN(0x20)`** (cannot be borrowed).
- If `0x20` were changed to an **unpredicated** `MOV R2, R3`, then `KILL(0x20) = {R2}` kills `R2` at `0x20`—so `R2` is **absent from `IN(0x20)`** (logically dead), while remaining live in `IN(0x10)` because `0x10` reads `R2`.

---

## 10.4 Two Real-World Engineering Details in AIKET

Beyond the textbook fixed point, [aiket/instrumentation/scratch.py](../../aiket/instrumentation/scratch.py#L244) handles two production details that directly determine correctness on real GPUs:

### Detail 1: Inject Site `payload_reads` *Before* Running Liveness

Suppose you place a probe at `0x30` recording `payload_register = R14`, and the kernel itself never reads `R14` after `0x30`. Running `register_liveness()` on the raw kernel would omit `R14` from `live[0x30]`—and the probe's scratch allocator could then pick `R14` as `r_clk`, clobbering the payload with the timestamp before recording it!

Accordingly, [aiket/instrumentation/scratch.py](../../aiket/instrumentation/scratch.py#L244) unions each site's `payload_register` / `payload_ur` into `row.reads` before calling `register_liveness()`:

```python
live = register_liveness([
    replace(row, reads=row.reads | payload_reads.get(row.pc, frozenset()))
    for row in rows
])
```

Paired with `standalone.py:984` (`unavailable.add(payload_name)`), this provides defense in depth: even if a site is shifted locally to an adjacent PC, its payload register can never be overwritten as probe scratch.

### Detail 2: Why `INIT` Does *Not* Need to Avoid `live[0x0]` When a Loop Branches Back to `PC 0x0`

This shows up in real tight-loop Triton and CUDA kernels: the compiler occasionally places the loop header at `PC 0x0` itself, with `@P0 BRA 0x0` jumping directly back to `0x0`.

When that happens, `live[0x0]` absorbs every register live across the entire loop body—making it look as if zero registers are free at kernel entry. Think through the actual hardware execution order:
- The `INIT` probe is placed **ahead of the original kernel entry**, whereas the relocated back-edge `@P0 BRA 0x0` lands at `branch_entry_map[0]`—that is, **after `INIT` and before original `PC 0x0`** (if the user also placed an event probe at `PC 0x0`, the back-edge runs that event probe before executing the original instruction at `pc_map[0]`).
- Therefore, **`INIT` executes exactly once at kernel launch**, before any kernel instruction has run, when no live kernel values exist in GPRs or predicates yet.

[aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py#L203) and [standalone.py:226](../../aiket/instrumentation/standalone.py#L226) explicitly check `entry_is_branch_target = any(0 in targets for targets in successors.values())`: when true, `entry_unavailable` for `INIT` is set to empty (while `ur_base_pair` and `ur_cursor_pair` remain strictly kernel-wide unused so later loop iterations can never collide with them).

---

## 10.5 Hands-On Lab (CPU Only)

> Prerequisites: run from the repository root with Python `>= 3.10`.

Run the real `decode_register_instruction()` and `register_liveness()` on the 7-instruction loop from Section 10.3, comparing `@P0 MOV R2, R3` (predicated) against `MOV R2, R3` (unpredicated) at `0x20`:

```python
from aiket.flow import register_liveness
from aiket.isa.emit import Control, encode_bra
from aiket.operands import decode_register_instruction

def build_loop(*, predicated_mov: bool):
    bra_word = encode_bra(1, False, 0x40, 0x10, Control())
    mov_text = "@P0 MOV R2, R3" if predicated_mov else "MOV R2, R3"
    rows = [
        (0x00, 0, "MOV R1, R0"),
        (0x10, 0, "FADD R1, R1, R2"),
        (0x20, 0, mov_text),
        (0x30, 0, "IADD3 R5, R5, -1, RZ"),
        (0x40, bra_word, "@P1 BRA 0x10"),
        (0x50, 0, "STG.E [R6.64], R1"),
        (0x60, 0, "EXIT"),
    ]
    return [decode_register_instruction(pc, word, text) for pc, word, text in rows]

live_pred = register_liveness(build_loop(predicated_mov=True))
live_unpred = register_liveness(build_loop(predicated_mov=False))

print("=== With predicated '@P0 MOV R2, R3' at 0x20 ===")
for pc in sorted(live_pred):
    print(f"  {pc:#04x}: {sorted(live_pred[pc])}")

print("\n=== Compare R2 liveness at 0x20 ===")
print("  predicated   '@P0 MOV R2, R3' -> R2 in live[0x20]:", "R2" in live_pred[0x20])
print("  unpredicated 'MOV R2, R3'     -> R2 in live[0x20]:", "R2" in live_unpred[0x20])
```

Expected output:

```text
=== With predicated '@P0 MOV R2, R3' at 0x20 ===
  0x00: ['P0', 'P1', 'R0', 'R2', 'R3', 'R5', 'R6', 'R7']
  0x10: ['P0', 'P1', 'R1', 'R2', 'R3', 'R5', 'R6', 'R7']
  0x20: ['P0', 'P1', 'R1', 'R2', 'R3', 'R5', 'R6', 'R7']
  0x30: ['P0', 'P1', 'R1', 'R2', 'R3', 'R5', 'R6', 'R7']
  0x40: ['P0', 'P1', 'R1', 'R2', 'R3', 'R5', 'R6', 'R7']
  0x50: ['R1', 'R6', 'R7']
  0x60: []

=== Compare R2 liveness at 0x20 ===
  predicated   '@P0 MOV R2, R3' -> R2 in live[0x20]: True
  unpredicated 'MOV R2, R3'     -> R2 in live[0x20]: False
```

---

## Summary & Next Chapter

In this chapter we worked through backward fixed-point liveness analysis: why predicated writes must set `KILL = ∅`, how loop back-edges converge across multiple passes, and why AIKET injects `payload_reads` and handles the `PC 0x0` back-edge case explicitly.

Stay on guard, though: **on a GPU, "logically dead (`R8 not in live[pc]`)" is nowhere near enough to mean "physically safe to overwrite `R8`."** If an asynchronous `LDG` or `HGMMA` is still in flight reading or writing `R8`, touching `R8` in a probe will still cause silent corruption. [11 Why "Logically Dead ≠ Physically Available": OPEX Control Words, Scoreboard Slots, and Async WGMMA Hazards](11-opex-scoreboard-and-wgmma-hazards.md) dissects the full GPU asynchronous in-flight hazard model.
