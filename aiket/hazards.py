"""SM90 ordinary scoreboard and asynchronous tensor operand holds.

Inputs are complete Instruction effects from decode_register_instruction. This
projection covers the six ordinary read/write slots, including register tuples,
instruction predicates, addresses and descriptors. Separate tensor projections
retain pending operands and protect future accesses after the original fence.
TMA memory completion, memory aliasing and fixed-latency instruction ages remain
outside these projections. Callers must retain isolated trace memory, derived
register budgets and qualified fixed-latency boundary padding.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass

from .isa import Control, Instruction, UnsupportedStaticDecodeError
from .isa.opcodes import ASYNC_TENSOR_FAMILIES, ORDINARY_HAZARD_FAMILIES, QUALIFIED_ASYNC_OPCODES
from .isa.sm90 import DISABLED_GUARDS, WGMMA_COMMIT, wgmma_keep
from .flow import ScoreboardHolds, control_flow, scoreboard_holds


@dataclass(frozen=True)
class TensorHolds:
    """May-held operands in the open group and all committed groups.

    Partial waits retain all committed operands. A zero wait releases only
    committed groups; neither ordinary scoreboards nor ARRIVE release them.
    """

    open: frozenset[str] = frozenset()
    committed: frozenset[str] = frozenset()


def pending_tensor_holds(
    instructions: Sequence[Instruction],
    *,
    successors: Mapping[int, Set[int]] | None = None,
) -> dict[int, TensorHolds]:
    """Propagate native SM90 WGMMA lifetimes over reachable control flow.

    The decoder supplies full operand tuples. A trailing gsb0 commits the
    current group, including that MMA. Joins retain may-pending operands;
    predicated commits/waits also retain their skipped-path state. This is a
    conservative full-completion model, not an age model for partial waits.
    """
    cfg = control_flow(instructions) if successors is None else successors
    by_pc = {instruction.pc: instruction for instruction in instructions}
    pending = {pc: TensorHolds() for pc in cfg}
    queue = deque([instructions[0].pc])
    queued = {instructions[0].pc}
    visited: set[int] = set()
    while queue:
        pc = queue.popleft()
        queued.remove(pc)
        instruction = by_pc[pc]
        state = pending[pc]
        open_operands, committed = state.open, state.committed
        if instruction.predicate in DISABLED_GUARDS:
            pass
        elif instruction.opcode.split('.')[0] in ASYNC_TENSOR_FAMILIES:
            operands = instruction.reads | instruction.writes
            if WGMMA_COMMIT.search(instruction.text):
                committed |= open_operands | operands
                open_operands = open_operands if instruction.predicate is not None else frozenset()
            else:
                open_operands |= operands
        elif instruction.opcode == 'WARPGROUP.DEPBAR.LE':
            keep = wgmma_keep(instruction.text)
            if keep is None:
                raise ValueError(f'Unqualified tensor completion at {pc:#x}: {instruction.text}')
            if keep == 0 and instruction.predicate is None:
                committed = frozenset()
            else:
                pass
        else:
            pass
        visited.add(pc)
        for target in cfg[pc]:
            merged = TensorHolds(pending[target].open | open_operands,
                                 pending[target].committed | committed)
            if target not in visited or merged != pending[target]:
                pending[target] = merged
                if target not in queued:
                    queue.append(target)
                    queued.add(target)
                else:
                    pass
            else:
                pass
    return pending


def tensor_fence_uses(
    instructions: Sequence[Instruction],
    *,
    successors: Mapping[int, Set[int]] | None = None,
) -> dict[int, frozenset[str]]:
    """GPRs a future MMA accesses before an original unguarded register fence.

    An initializing MMA still writes its accumulator tuple. Ordinary liveness
    may consider those registers dead, but a probe access after WARPGROUP.ARRIVE
    would require another fence before the MMA. Preserve the original fences
    by excluding these tuples instead. Partial and complete tensor waits do
    not establish this ordering; guarded fences retain the skipped path.
    """
    cfg = control_flow(instructions) if successors is None else successors
    future = {instruction.pc: frozenset() for instruction in instructions}
    changed = True
    while changed:
        changed = False
        for instruction in reversed(instructions):
            incoming = frozenset().union(*(future[pc] for pc in cfg[instruction.pc]))
            if instruction.predicate in DISABLED_GUARDS:
                pass
            elif instruction.opcode == 'WARPGROUP.ARRIVE' and instruction.predicate is None:
                incoming = frozenset()
            elif instruction.opcode.split('.')[0] in ASYNC_TENSOR_FAMILIES:
                incoming |= frozenset(register for register in instruction.reads | instruction.writes
                                      if register.startswith('R'))
            else:
                pass
            changed |= incoming != future[instruction.pc]
            future[instruction.pc] = incoming
    return future


def pending_register_holds(
    instructions: Sequence[Instruction],
    *,
    successors: Mapping[int, Set[int]] | None = None,
) -> dict[int, ScoreboardHolds]:
    """Return may-pending register reads/writes immediately before each PC.

    Joins union paths, including loop backedges. Only unguarded control-field
    waits release holds; DEPBAR/BAR effects are conservatively not inferred.
    A new producer using an occupied slot retains earlier holds;
    a logical register redefinition does not prove hardware completion either.
    Tensor operands outside these slots need the separate tensor projections.
    A future async form needs its own projection qualification.
    """
    for instruction in instructions:
        if instruction.predicate in DISABLED_GUARDS:
            continue
        opcode = instruction.opcode.split('.')[0]
        # Tensor shapes and operand tuples are validated by the register decoder.
        # Their asynchronous lifetimes belong to the separate tensor projection.
        if (opcode not in ORDINARY_HAZARD_FAMILIES
                and opcode not in ASYNC_TENSOR_FAMILIES
                and instruction.opcode not in QUALIFIED_ASYNC_OPCODES):
            raise UnsupportedStaticDecodeError(f'Unqualified scoreboard projection at {instruction.pc:#x}: {instruction.opcode}')
        control = Control.from_word(instruction.word)
        if opcode in ASYNC_TENSOR_FAMILIES and (control.read_barrier < 6 or control.write_barrier < 6):
            raise ValueError('Tensor operands in ordinary scoreboard slots need separate qualification')
        else:
            continue
    return scoreboard_holds(instructions, successors=successors)
