# 09 SASS Control-Flow Graph (CFG): Branches, `BSSY`/`BSYNC`/`BREAK` Convergence Stack, and `BRX`

> Language: **English** | [中文](09-sass-cfg-and-convergence.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand how linearly laid-out SASS instructions are linked into a conservatively complete control-flow graph (CFG); master the edge-construction rules for conditional/unconditional `BRA`, `BRA.U` (uniform-predicate branches), `.DIV` divergent branches, `EXIT`, `BRX` indirect jump tables, and intra-section `CALL.REL.NOINC`/`RET.REL.NODEC` calls; and grasp why the GPU-specific explicit convergence stack (`BSSY`/`BSYNC`/`BREAK`) must be tracked with a **forward reaching-bindings dataflow analysis** (and how a naive whole-function textual merge creates phantom infinite loops).
>
> **Source**: [aiket/flow.py](../../aiket/flow.py), [aiket/isa/common.py](../../aiket/isa/common.py)

---

## 9.1 Why You Cannot Read Control Flow by Just Stepping `pc + 16`

Picture a GPU kernel as a multi-level highway interchange:
- Ordinary arithmetic instructions are one-way straight lanes: leaving `pc` can only lead to `pc + 16`.
- A conditional branch `@P0 BRA target` is a fork where 18 of 32 lanes may turn left while 14 continue straight.
- `BSSY` / `BSYNC` are mandatory reconvergence checkpoints after divergence.
- `BRX` is a multi-exit table-driven roundabout (`switch-case`).
- `CALL.REL.NOINC` / `RET.REL.NODEC` are entrance/exit ramps to an internal subroutine that returns to the original junction.

If the control-flow graph (CFG) **omits even a single legal successor edge**, every downstream analysis breaks: liveness analysis will assume a register is never read again along the missing branch, the probe will borrow and overwrite it, and any thread taking that branch will silently corrupt its data. Conversely, if the CFG **fabricates spurious back-edges**, registers that are already dead get kept artificially live forever, starving the splicer of free scratch registers.

`control_flow(instructions)` ([aiket/flow.py](../../aiket/flow.py#L14-L133)) exists to produce a `successors: dict[int, set[int]]` mapping that is both **conservatively complete (never misses a real edge)** and **free of fabricated cycles**.

---

## 9.2 Successor-Edge Rules for the Seven SASS Instruction Classes

Let `next_pc = instruction.pc + 16` and `fallthrough = {next_pc}` (when `next_pc` lies inside the current code section; otherwise the empty set). Reading [aiket/flow.py](../../aiket/flow.py#L21-L60) directly, the edge rules for every control-flow class are straightforward:

| Instruction Class | `flow` Field | Successor Set `targets` | Key Details & Subtle Pitfalls |
| :--- | :--- | :--- | :--- |
| **Ordinary / `BREAK` / `BSSY`** | `fallthrough` / `reconverge` | `fallthrough` | `BSSY` only registers a reconvergence target and falls through to the next instruction |
| **Direct branch `BRA` / `BRA.U`** | `branch` | `{target}` (unioned with `fallthrough` if predicated or `.DIV`) | `BRA.U UP0, target` (opcode `0x1547`) has no `@P0` prefix; `decode_predicate_instruction()` promotes its explicit operand `UP0` into `predicate` so `fallthrough` is preserved. **`BRA.DIV`** can still diverge and fall through on a subset of lanes even with no explicit predicate, so `fallthrough` must be kept |
| **Indirect jump table `BRX`** | `branch` | `set(indirect_targets)` (unioned with `fallthrough` if predicated or `.DIV`) | Target list comes from ELF `.nv.info` `EIATTR 0x34`; missing `indirect_targets` raises immediately (fail-closed) |
| **Internal call `CALL.REL.NOINC`** | `call_rel` | `{target}` (unioned with `fallthrough` if predicated) | Also records `call_sites_by_callee[target].add(next_pc)` for wiring subroutine return edges |
| **Internal return `RET.REL.NODEC`** | `ret_rel` | Initially `fallthrough` (if predicated) or `∅`; caller return addresses are added by BFS | After verifying `ret_rel_base == 0`, connects every `call_pc + 16` whose callee reaches this `RET` via prior static edges (see Section 9.3 boundaries) |
| **Collective sync `WARPSYNC.COLLECTIVE`** | `warpsync` | `fallthrough \| {target}` | Opcodes `0x348` and `0x948` carry a direct target while retaining the sequential fallthrough edge |
| **Exit `EXIT`** | `exit` | `∅` if unpredicated; **`fallthrough` if predicated `@P0 EXIT`** | On a conditional exit, lanes whose predicate is false continue executing the next instruction |
| **Reconvergence `BSYNC B<n>`** | `reconverge` | Initially `fallthrough`; all legal reconvergence targets are added by the **reaching-`BSSY` bindings dataflow** | Detailed in Section 9.4 below |

Every instruction is also bounds-checked: `if not targets.issubset(known_pcs): raise ValueError(...)`. Any edge attempting to jump outside the current `.text.<kernel>` section is rejected on the spot.

---

## 9.3 Wiring Internal Subroutines: `CALL.REL.NOINC` and `RET.REL.NODEC`

In large production kernels (such as FlashAttention or FlashMLA), the compiler sometimes leaves a bulky helper out-of-line at the tail of the same `.text.<kernel>` section, invoking it via `CALL.REL.NOINC` (opcode `0x944`) and returning via `RET.REL.NODEC` (opcode `0x950`).

The subtlety is that **the same subroutine may be called from three different call sites (`0x100`, `0x300`, `0x500`) in the main body**. Where can the `RET.REL.NODEC` at the end of the subroutine return?

[aiket/flow.py](../../aiket/flow.py#L61-L88) resolves this with a clean BFS:

```text
  Caller site A (0x100: CALL.REL 0x800) ──► return PC 0x110 ──┐
  Caller site B (0x300: CALL.REL 0x800) ──► return PC 0x310 ──┼──► BFS from callee_pc=0x800
                                                              │    reaches 0x860: RET.REL.NODEC
                                                              ▼
                                              successors[0x860] |= {0x110, 0x310}
```

If any `RET.REL.NODEC` in the kernel remains unresolved (`unresolved = ret_pcs - resolved_rets` is non-empty), `control_flow()` immediately raises `ValueError: Unresolved RET.REL` and refuses to analyze further. Note two deliberate boundaries in the current implementation (see [aiket/flow.py](../../aiket/flow.py#L61-L86)): first, this BFS runs *before* `BSYNC` edges are added; second, along any path the BFS stops exploring past the first `RET.REL.NODEC` it encounters (even if that `RET` is predicated with `@P0` and followed by a second `RET`—such chained conditional returns are rejected explicitly with `Unresolved RET.REL` rather than silently dropping edges).

---

## 9.4 The GPU-Specific Hard Case: Explicit `BSSY` / `BSYNC` / `BREAK` Convergence Stack

This is the single biggest surprise for engineers coming from CPU compilers when reading NVIDIA Volta, Hopper, or Blackwell SASS for the first time.

### Why Do Modern GPUs Have `BSSY` and `BSYNC`?

Older NVIDIA architectures maintained an implicit hardware reconvergence stack: on an `if`/`else` split, the hardware pushed a stack entry and automatically resynchronized all 32 lanes at the join point. Starting with Volta (SM70), NVIDIA introduced **Independent Thread Scheduling**, allowing threads in the `if` and `else` arms of the same warp to interleave freely—and even synchronize with one another through fine-grained locks in shared memory.

The trade-off is that the compiler must **explicitly declare reconvergence points in machine code** using three paired instructions over hardware convergence-barrier registers `B0..B15`:
- **`BSSY B0, 0x40`** (Branch Synchronize Set Yield): before diverging, announces "register on barrier slot `B0`: whichever path each lane takes, everybody reconverges at **`0x40`**."
- **`BREAK B0`**: exits a loop or leaves the current `B0` convergence domain early (adds no extra jump edge; preserves `fallthrough`).
- **`BSYNC B0`**: at the end of a divergent arm, pauses the lane until all active peers carrying `B0` arrive, then transfers control to the target `0x40` stored in `B0`.

### Why You Must Never "Merge All `BSSY B0` Targets into Every `BSYNC B0` Textually"

Because the hardware only provides 16 barrier slots (`B0..B15`), the compiler **reuses `B0` repeatedly** across a single kernel. Consider two completely ordinary sequential `if` blocks:

```text
  ── First if block (uses B0) ──
  0x00: BSSY B0, 0x30        # binds B0 -> 0x30
  0x10: @P0 BRA 0x30
  0x20: BSYNC B0             # only legal reconvergence target is 0x30!
  0x30: ...                  # end of first if

  ── Second if block (reuses the same B0!) ──
  0x40: BSSY B0, 0x70        # overwrites binding B0 -> 0x70
  0x50: @P1 BRA 0x70
  0x60: BSYNC B0             # only legal reconvergence target is 0x70!
  0x70: EXIT
```

If you lazily collect every `BSSY B0` target in the function (`{0x30, 0x70}`) and attach them all to `0x60: BSYNC B0`, you fabricate a **bogus backward edge `0x60 → 0x30`**! That invents a non-existent infinite loop, causing liveness and hazard analyses to treat every dead register between `0x30` and `0x60` as permanently loop-live.

### Code Walkthrough: Forward Reaching-Bindings Dataflow in `flow.py`

Open [aiket/flow.py](../../aiket/flow.py#L89-L133) to see how AIKET tracks the exact active target(s) of `B0..B15` at every PC in roughly 40 lines of forward fixed-point iteration:

```python
bindings: dict[int, frozenset[tuple[int, int]]] = {pc: frozenset() for pc in by_pc}
barriers = {instruction.barrier for instruction in instructions if instruction.barrier is not None}
# 1. Seed entry with sentinel (barrier, -1) for every barrier ID seen, meaning "not yet bound by BSSY"!
bindings[instructions[0].pc] = frozenset((barrier, -1) for barrier in barriers)

queue = deque([instructions[0].pc])
while queue:
    pc = queue.popleft()
    instruction = by_pc[pc]
    outgoing = bindings[pc]
    if instruction.opcode.split('.')[0] == 'BSSY':
        # 2. Unpredicated BSSY kills old B_k bindings; predicated @P0 BSSY must retain them (may be skipped!)
        retained = outgoing if instruction.predicate is not None else frozenset(
            binding for binding in outgoing if binding[0] != instruction.barrier)
        outgoing = retained | {(instruction.barrier, instruction.target)}
    elif instruction.opcode.split('.')[0] == 'BSYNC':
        # 3. Only add reaching bindings with target >= 0 to successors[pc]!
        successors[pc].update(target for barrier, target in outgoing
                              if barrier == instruction.barrier and target >= 0)
    # ... propagate and union bindings[target] |= outgoing along successors[pc], requeueing on change ...

# 4. Final audit: if any BSYNC still sees sentinel (B_k, -1) or has no binding at all, fail closed!
for instruction in instructions:
    if instruction.opcode.split('.')[0] == 'BSYNC' and (
        not any(barrier == instruction.barrier for barrier, target in bindings[instruction.pc])
        or (instruction.barrier, -1) in bindings[instruction.pc]
    ):
        raise ValueError(f'Unresolved BSYNC at {instruction.pc:#x}')
```

Notice the four design subtleties of this algorithm:
1. **Unpredicated kills, predicated retains**: Unpredicated `0x40: BSSY B0, 0x70` kills the stale `(0, 0x30)` binding and installs `(0, 0x70)`, so `0x60: BSYNC B0` sees only `0x70` with zero spurious `0x60 → 0x30` back-edge. If `BSSY` is predicated (`@P0 BSSY`), the skipped path retains prior bindings conservatively.
2. **Sentinel `(barrier, -1)` catches uninitialized paths**: If any control-flow path bypasses `BSSY B0` and reaches `BSYNC B0`, the `(0, -1)` sentinel seeded at entry flows straight into `BSYNC B0` and triggers `ValueError: Unresolved BSYNC`.
3. **Joint CFG + binding fixed point**: As soon as a `BSYNC` learns a new target and adds it to `successors[pc]`, the worklist immediately propagates `outgoing` across the newly discovered edge until both the CFG and the binding sets converge together.
4. **Counterintuitive but sound fallthrough**: At `0x20: BSYNC B0`, `successors[0x20]` always includes `fallthrough` (`0x30`) alongside its convergence target(s) (which happens to be `0x30` here; if `BSYNC` sits at the end of a `then` arm immediately before an `else` block at `0x30` while reconverging at `0x50`, keeping `fallthrough` remains conservative).

---

## 9.5 Hands-On Lab (CPU Only)

> Prerequisites: run from the repository root with Python `>= 3.10`.

Feed two tiny synthetic instruction streams directly into `control_flow()`:
- **Experiment A (`B0` reuse + internal `CALL.REL.NOINC`)**: confirms that the second `BSYNC B0` never links back to `0x30`, and that `RET.REL.NODEC` automatically wires back to caller return address `0x40`.
- **Experiment B (path bypassing `BSSY B0` into `BSYNC B0`)**: confirms that the `(0, -1)` sentinel immediately triggers `Unresolved BSYNC`.

```python
from aiket.flow import control_flow
from aiket.isa import Instruction

def insn(pc: int, opcode: str, *, flow: str = "fallthrough", target: int | None = None,
         pred: str | None = None, barrier: int | None = None) -> Instruction:
    return Instruction(pc, 0, opcode, frozenset(), frozenset(), pred, target, flow, opcode, barrier)

# Experiment A: Two B0 BSSY/BSYNC regions + internal subroutine call from 0x30 to 0x80
prog_a = [
    insn(0x00, "BSSY", flow="reconverge", target=0x30, barrier=0),
    insn(0x10, "BRA", flow="branch", target=0x30, pred="P0"),
    insn(0x20, "BSYNC", flow="reconverge", barrier=0),
    insn(0x30, "CALL.REL.NOINC", flow="call_rel", target=0x80),
    insn(0x40, "BSSY", flow="reconverge", target=0x70, barrier=0),   # reuses the same B0!
    insn(0x50, "BRA", flow="branch", target=0x70, pred="P1"),
    insn(0x60, "BSYNC", flow="reconverge", barrier=0),
    insn(0x70, "EXIT", flow="exit"),
    # Internal subroutine (within the same .text section)
    insn(0x80, "FADD"),
    insn(0x90, "RET.REL.NODEC", flow="ret_rel"),
]
cfg_a = control_flow(prog_a)
print("=== Experiment A: B0 reuse + CALL.REL/RET.REL ===")
for pc in sorted(cfg_a):
    print(f"  {pc:#04x} ({prog_a[pc // 16].opcode:14s}) -> {[hex(t) for t in sorted(cfg_a[pc])]}")

# Experiment B: @P0 BRA at 0x00 jumps over BSSY B0 at 0x10 straight into BSYNC B0 at 0x20
prog_b = [
    insn(0x00, "BRA", flow="branch", target=0x20, pred="P0"),
    insn(0x10, "BSSY", flow="reconverge", target=0x30, barrier=0),
    insn(0x20, "BSYNC", flow="reconverge", barrier=0),
    insn(0x30, "EXIT", flow="exit"),
]
print("\n=== Experiment B: Path bypassing BSSY triggers guard ===")
try:
    control_flow(prog_b)
except ValueError as exc:
    print(f"  Caught expected error: {exc}")
```

Expected output:

```text
=== Experiment A: B0 reuse + CALL.REL/RET.REL ===
  0x00 (BSSY          ) -> ['0x10']
  0x10 (BRA           ) -> ['0x20', '0x30']
  0x20 (BSYNC         ) -> ['0x30']
  0x30 (CALL.REL.NOINC) -> ['0x80']
  0x40 (BSSY          ) -> ['0x50']
  0x50 (BRA           ) -> ['0x60', '0x70']
  0x60 (BSYNC         ) -> ['0x70']
  0x70 (EXIT          ) -> []
  0x80 (FADD          ) -> ['0x90']
  0x90 (RET.REL.NODEC ) -> ['0x40']

=== Experiment B: Path bypassing BSSY triggers guard ===
  Caught expected error: Unresolved BSYNC at 0x20
```

Look closely at the two decisive edges in Experiment A: `0x60 (BSYNC) -> ['0x70']` (completely unpolluted by the earlier `0x30` binding), and `0x90 (RET.REL.NODEC) -> ['0x40']` automatically returning to the instruction after `0x30`. Meanwhile, in Experiment B, as soon as any path reaches `BSYNC B0` without passing through `BSSY B0`, the guard rejects it with `Unresolved BSYNC at 0x20`.

---

## Summary & Next Chapter

In this chapter we turned a linear SASS instruction stream into a conservative, precise GPU control-flow graph: covering successor rules across all seven instruction classes, BFS return-edge resolution for `CALL.REL`/`RET.REL`, and the forward reaching-bindings dataflow that handles `B0..B15` reuse and catches unbound `BSYNC` paths.

With the CFG built, [10 Register Liveness Analysis: Predicate Semantics, Loop Back-Edges, and Multi-Pass Fixed-Point Walkthrough](10-liveness-and-fixed-point.md) runs the backward dataflow equations over this graph to compute which registers are logically live—and which are logically dead—at every PC.
