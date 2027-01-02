"""Shared scoreboard analysis and SM90 asynchronous tensor operand holds.

Inputs are complete Instruction effects from decode_register_instruction. This
projection covers the six ordinary read/write slots, including register tuples,
instruction predicates, addresses and descriptors. Separate tensor projections
retain pending operands and protect future accesses after the original fence.
TMA memory completion, memory aliasing and fixed-latency instruction ages remain
outside these projections. Callers must retain isolated trace memory, derived
register budgets and qualified fixed-latency boundary padding.
"""
from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import TypeVar

from .flow import ScoreboardHolds, control_flow, scoreboard_holds
from . import Instruction, UnsupportedStaticDecodeError
from .common import DISABLED_GUARDS, PredicateInstruction
from .opcodes import (
    ASYNC_TENSOR_FAMILIES,
    ORDINARY_HAZARD_FAMILIES,
    QUALIFIED_ASYNC_OPCODES,
    UNBARRIERED_ASYNC_LOAD_FAMILIES,
    UNBARRIERED_MEM_FAMILIES,
)
from .sm90 import WARPGROUP_ARRIVE, WARPGROUP_WAIT, WGMMA_COMMIT

Hold = TypeVar('Hold')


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
    pending = dict.fromkeys(cfg, TensorHolds())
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
        elif instruction.family in ASYNC_TENSOR_FAMILIES:
            operands = instruction.reads | instruction.writes
            if WGMMA_COMMIT.search(instruction.text):
                committed |= open_operands | operands
                open_operands = open_operands if instruction.predicate is not None else frozenset()
            else:
                open_operands |= operands
        elif instruction.opcode == WARPGROUP_WAIT:
            keep = instruction.wgmma_keep
            if keep is None:
                raise ValueError(f'Unqualified tensor completion at {pc:#x}: {instruction.text}')
            if keep == 0 and instruction.predicate is None:
                committed = frozenset()
        visited.add(pc)
        for target in cfg[pc]:
            prior = pending[target]
            if not (open_operands <= prior.open and committed <= prior.committed):
                pending[target] = TensorHolds(prior.open | open_operands, prior.committed | committed)
            elif target in visited:
                continue
            if target not in queued:
                queue.append(target)
                queued.add(target)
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
    future: dict[int, frozenset[str]] = {instruction.pc: frozenset() for instruction in instructions}
    changed = True
    while changed:
        changed = False
        for instruction in reversed(instructions):
            incoming = frozenset().union(*(future[pc] for pc in cfg[instruction.pc]))
            if instruction.predicate in DISABLED_GUARDS:
                pass
            elif instruction.opcode == WARPGROUP_ARRIVE and instruction.predicate is None:
                incoming = frozenset()
            elif instruction.family in ASYNC_TENSOR_FAMILIES:
                incoming |= frozenset(register for register in instruction.reads | instruction.writes
                                      if register.startswith('R'))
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
        opcode = instruction.family
        # Tensor shapes and operand tuples are validated by the register decoder.
        # Their asynchronous lifetimes belong to the separate tensor projection.
        if (opcode not in ORDINARY_HAZARD_FAMILIES
                and opcode not in ASYNC_TENSOR_FAMILIES
                and instruction.opcode not in QUALIFIED_ASYNC_OPCODES):
            raise UnsupportedStaticDecodeError(f'Unqualified scoreboard projection at {instruction.pc:#x}: {instruction.opcode}')
        control = instruction.control
        if opcode in ASYNC_TENSOR_FAMILIES and (control.read_barrier < 6 or control.write_barrier < 6):
            raise ValueError('Tensor operands in ordinary scoreboard slots need separate qualification')
    return scoreboard_holds(instructions, successors=successors)


def started_slots(instruction: PredicateInstruction) -> frozenset[int]:
    """Scoreboard slots that the instruction starts to hold, whether or not it names a register."""
    control = instruction.control
    return frozenset(slot for slot in (control.read_barrier, control.write_barrier) if slot < 6)


def awaited_slots(instruction: PredicateInstruction) -> frozenset[int]:
    """Scoreboard slots that the instruction waits to be empty. DEPBAR names its slot outside the wait mask."""
    depbar = re.search(r'\bDEPBAR\.LE SB([0-5]), 0x0\b', instruction.text)
    return frozenset(instruction.control.wait_slots) | ({int(depbar[1])} if depbar else frozenset())


def released_slots(instruction: PredicateInstruction) -> frozenset[int]:
    """A guarded instruction can be skipped, so only an unguarded wait proves that a slot is empty."""
    return awaited_slots(instruction) if instruction.predicate is None else frozenset()


def held_slots(
    instructions: Sequence[PredicateInstruction], successors: Mapping[int, Set[int]],
) -> dict[int, frozenset[tuple[int, int]]]:
    """Slots that may still be held immediately before each PC, each with the PC of an instruction that holds it.

    Fences and flushes hold a slot without a register, so pending_register_holds cannot see them.
    That projection also keeps its registers after a DEPBAR. An empty slot does not make them free.
    """
    starts = {row.pc: frozenset((slot, row.pc) for slot in started_slots(row)) for row in instructions}
    holders = {slot: frozenset(hold for holds in starts.values() for hold in holds if hold[0] == slot)
               for slot in range(6)}
    transfers = {row.pc: (frozenset[tuple[int, int]]().union(*(holders[slot] for slot in released_slots(row))),
                          starts[row.pc]) for row in instructions}
    return propagate_holds(instructions[0].pc, successors, transfers)


def propagate_holds(
    entry: int, successors: Mapping[int, Set[int]],
    transfers: Mapping[int, tuple[frozenset[Hold], frozenset[Hold]]],
) -> dict[int, frozenset[Hold]]:
    """Return the holds that may be pending on entry to each original instruction."""
    pending: dict[int, frozenset[Hold]] = {pc: frozenset() for pc in successors}
    reached = {entry}
    queue = deque([entry])
    queued = {entry}
    while queue:
        pc = queue.popleft()
        queued.remove(pc)
        kill, gen = transfers[pc]
        outgoing = (pending[pc] - kill) | gen
        for target in successors[pc]:
            if target in reached and outgoing <= pending[target]:
                continue
            reached.add(target)
            pending[target] |= outgoing
            if target in queued:
                continue
            queue.append(target)
            queued.add(target)
    return pending


def unbarriered_async_writes(
    rows: Sequence[Instruction], successors: Mapping[int, set[int]],
) -> dict[int, frozenset[str]]:
    """Keep slotless load destinations unavailable until an unguarded original read."""
    transfers = {}
    for row in rows:
        family = row.family
        slotless = family in UNBARRIERED_ASYNC_LOAD_FAMILIES and row.control.write_barrier >= 6
        transfers[row.pc] = (row.reads if row.predicate is None else frozenset(),
                             row.writes if slotless and row.predicate not in DISABLED_GUARDS else frozenset())
    return propagate_holds(rows[0].pc, successors, transfers)


def unbarriered_async_reads(
    rows: Sequence[Instruction], successors: Mapping[int, set[int]],
) -> dict[int, frozenset[str]]:
    """Protect late-captured memory operands, including through branches and CTA barriers."""
    fixed_writers = {
        'MOV', 'UMOV', 'SEL', 'USEL', 'FSEL', 'PRMT', 'UPRMT', 'IADD', 'IADD3', 'UIADD3',
        'IMAD', 'UIMAD', 'LEA', 'ULEA', 'SHF', 'USHF', 'LOP3', 'ULOP3', 'FFMA', 'FADD',
        'FMUL', 'FMNMX', 'FMNMX3', 'FADD2', 'FMUL2', 'FFMA2', 'QADD4', 'QMUL4', 'QFMA4', 'CREDUX',
        'ISETP', 'FSETP', 'UISETP', 'UFSETP', 'PLOP3', 'UPLOP3',
    }
    transfers = {}
    for row in rows:
        kill: frozenset[str] = frozenset()
        gen: frozenset[str] = frozenset()
        if row.predicate in DISABLED_GUARDS:
            transfers[row.pc] = kill, gen
            continue
        family = row.family
        ctrl = row.control
        if family in UNBARRIERED_MEM_FAMILIES and ctrl.read_barrier >= 6:
            gen = row.reads - {'RZ', 'URZ', 'PT', 'UPT'}
        # Retire explicit whole destinations only. The native SM120 life reader
        # can mark a high UR source as both read and written. A masked MOV or a
        # subregister destination also isn't evidence of a full overwrite.
        # For delayed writes, the slot, slotless-load or tensor pass continues
        # to protect the destination. Keep unqualified slotless writers held.
        ordered = (family in fixed_writers or ctrl.write_barrier < 6
                   or family in UNBARRIERED_ASYNC_LOAD_FAMILIES or family in ASYNC_TENSOR_FAMILIES)
        if row.predicate is not None or not row.writes or not ordered:
            transfers[row.pc] = kill, gen
            continue
        operands = row.operands
        if (family in {'MOV', 'UMOV'}
                and (row.opcode not in {'MOV', 'UMOV', 'MOV.64', 'UMOV.64'} or len(operands) != 2)):
            transfers[row.pc] = kill, gen
            continue
        destinations: set[str] = set()
        for register in operands:
            if register in {'PT', 'UPT'}:
                continue
            if register not in row.writes or not re.fullmatch(r'U?[RP][0-9]+', register):
                break
            destinations.add(register)
            if register.startswith(('R', 'UR')):
                break
            else:
                continue
        kill = frozenset(destinations)
        transfers[row.pc] = kill, gen
    return propagate_holds(rows[0].pc, successors, transfers)
