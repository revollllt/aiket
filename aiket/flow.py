"""External research CFG/liveness mechanics copied from cda17e0; no emitter."""

from __future__ import annotations

from collections import deque

from collections.abc import Mapping, Sequence, Set

from dataclasses import dataclass

from .isa.sm90 import DISABLED_GUARDS
from .isa import Control, Instruction, PredicateInstruction


def control_flow(instructions: Sequence[Instruction | PredicateInstruction]) -> dict[int, set[int]]:
    """Shared conservative successors, including divergence and reconvergence."""
    by_pc = {instruction.pc: instruction for instruction in instructions}
    known_pcs = set(by_pc)
    successors: dict[int, set[int]] = {}
    call_sites_by_callee: dict[int, set[int]] = {}
    ret_pcs: set[int] = set()
    for instruction in instructions:
        next_pc = instruction.pc + 16
        fallthrough = {next_pc} if next_pc in by_pc else set()
        opcode = instruction.opcode.split('.')[0]
        if instruction.predicate in DISABLED_GUARDS:
            targets = fallthrough
        elif opcode == 'BSYNC':
            targets = fallthrough
        elif instruction.flow == 'branch':
            if instruction.indirect_targets:
                targets = set(instruction.indirect_targets)
            elif instruction.target is not None:
                targets = {instruction.target}
            else:
                raise ValueError(f'Indirect branch at {instruction.pc:#x} is unsupported')
            if instruction.predicate is not None or '.DIV' in instruction.opcode:
                targets |= fallthrough
            else:
                pass
        elif instruction.flow == 'call_rel':
            if instruction.target is None or next_pc not in by_pc:
                raise ValueError(f'Unsupported CALL.REL at {instruction.pc:#x}')
            targets = {instruction.target}
            if instruction.predicate is not None:
                targets |= fallthrough
            else:
                pass
            call_sites_by_callee.setdefault(instruction.target, set()).add(next_pc)
        elif instruction.flow == 'ret_rel':
            targets = fallthrough if instruction.predicate is not None else set()
            ret_pcs.add(instruction.pc)
        elif instruction.flow == 'warpsync':
            if instruction.target is None:
                raise ValueError(f'Indirect WARPSYNC at {instruction.pc:#x} is unsupported')
            targets = fallthrough | {instruction.target}
        elif instruction.flow == 'exit':
            targets = fallthrough if instruction.predicate is not None else set()
        else:
            targets = fallthrough
        if not targets.issubset(known_pcs):
            raise ValueError(f'Control flow leaves selected text at {instruction.pc:#x}')
        successors[instruction.pc] = targets
    if call_sites_by_callee or ret_pcs:
        resolved_rets: set[int] = set()
        for callee_pc, return_pcs in call_sites_by_callee.items():
            seen: set[int] = set()
            work = deque([callee_pc])
            while work:
                cur = work.popleft()
                if cur in seen:
                    continue
                seen.add(cur)
                if cur in ret_pcs:
                    successors[cur].update(return_pcs)
                    resolved_rets.add(cur)
                    continue
                else:
                    pass
                for nxt in successors[cur]:
                    if nxt not in seen:
                        work.append(nxt)
                    else:
                        pass
        unresolved = sorted(ret_pcs - resolved_rets)
        if unresolved:
            raise ValueError(f'Unresolved RET.REL at {[hex(pc) for pc in unresolved]}')
        else:
            pass
    else:
        pass
    # B0..B15 are reused throughout a function. Only reaching BSSY bindings
    # can supply a BSYNC target; joining all textual uses creates false loops.
    bindings: dict[int, frozenset[tuple[int, int]]] = {pc: frozenset() for pc in by_pc}
    barriers = {instruction.barrier for instruction in instructions if instruction.barrier is not None}
    bindings[instructions[0].pc] = frozenset((barrier, -1) for barrier in barriers)
    visited: set[int] = set()
    queue = deque([instructions[0].pc])
    queued = {instructions[0].pc}
    while queue:
        pc = queue.popleft()
        queued.remove(pc)
        instruction = by_pc[pc]
        outgoing = bindings[pc]
        if instruction.predicate in DISABLED_GUARDS:
            pass
        elif instruction.opcode.split('.')[0] == 'BSSY':
            if instruction.barrier is None or instruction.target is None:
                raise ValueError('BSSY requires an explicit barrier and direct target')
            retained = outgoing if instruction.predicate is not None else frozenset(
                binding for binding in outgoing if binding[0] != instruction.barrier)
            outgoing = retained | {(instruction.barrier, instruction.target)}
        elif instruction.opcode.split('.')[0] == 'BSYNC':
            successors[pc].update(target for barrier, target in outgoing if barrier == instruction.barrier and target >= 0)
        else:
            pass
        visited.add(pc)
        if not successors[pc].issubset(known_pcs):
            raise ValueError(f'Control flow leaves selected text at {pc:#x}')
        for target in successors[pc]:
            merged = bindings[target] | outgoing
            if target not in visited or merged != bindings[target]:
                bindings[target] = merged
                if target not in queued:
                    queue.append(target)
                    queued.add(target)
                else:
                    pass
            else:
                pass
    for instruction in instructions:
        if instruction.predicate in DISABLED_GUARDS:
            continue
        if instruction.opcode.split('.')[0] == 'BSYNC' and (not any(
                barrier == instruction.barrier for barrier, target in bindings[instruction.pc])
                or (instruction.barrier, -1) in bindings[instruction.pc]):
            raise ValueError(f'Unresolved BSYNC at {instruction.pc:#x}')
        else:
            continue
    return successors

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


def store_retirement_frontier(by_pc: Mapping[int, Instruction], successors: Mapping[int, Set[int]],
                              pc: int, held: Set[str], slot: int,
                              site_pcs: Set[int]) -> tuple[set[int], set[int]]:
    """Retire before clobber, slot reuse, register release or the next probe."""
    pending = [pc]
    visited: set[int] = set()
    frontier: set[int] = set()
    probe_frontier: set[int] = set()
    while pending:
        current = pending.pop()
        if current in visited:
            if current == pc:
                frontier.add(current)
                probe_frontier.add(current)
            else:
                pass
            continue
        else:
            visited.add(current)
        row = by_pc[current]
        control = Control.from_word(row.word)
        if current != pc and current in site_pcs:
            frontier.add(current)
            probe_frontier.add(current)
            continue
        elif control.wait_mask & (1 << slot) and row.predicate is None:
            frontier.add(current)
            continue
        elif (row.opcode == 'USETMAXREG.DEALLOC.CTAPOOL' or row.writes & held
              or slot in (control.read_barrier, control.write_barrier) or not successors[current]):
            frontier.add(current)
        else:
            pending.extend(successors[current])
    return frontier, probe_frontier


@dataclass(frozen=True)
class ScoreboardHolds:
    reads: frozenset[tuple[int, str]] = frozenset()
    writes: frozenset[tuple[int, str]] = frozenset()

def scoreboard_holds(instructions: Sequence[Instruction | PredicateInstruction]) -> dict[int, ScoreboardHolds]:
    """Propagate decoded operand holds; only unguarded waits release them.

    The operand domain belongs to the caller: full registers or predicates only.
    Full-register callers separately qualify asynchronous instruction forms.
    Logical redefinition never releases a hardware hold. Unreachable code
    contributes no holds; joins and loop backedges retain every possible hold.
    """
    successors = control_flow(instructions)
    by_pc = {instruction.pc: instruction for instruction in instructions}
    pending = {pc: ScoreboardHolds() for pc in successors}
    queue = deque([instructions[0].pc])
    queued = {instructions[0].pc}
    visited: set[int] = set()
    while queue:
        pc = queue.popleft()
        queued.remove(pc)
        instruction = by_pc[pc]
        control = Control.from_word(instruction.word)
        released = control.wait_mask if instruction.predicate is None else 0
        reads = {hold for hold in pending[pc].reads if not released & (1 << hold[0])}
        writes = {hold for hold in pending[pc].writes if not released & (1 << hold[0])}
        if control.read_barrier < 6:
            reads.update((control.read_barrier, register) for register in instruction.reads)
        else:
            pass
        if control.write_barrier < 6:
            writes.update((control.write_barrier, register) for register in instruction.writes)
        else:
            pass
        visited.add(pc)
        for target in successors[pc]:
            merged = ScoreboardHolds(pending[target].reads | reads, pending[target].writes | writes)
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


def reaching_scoreboard_producers(rows: Sequence[Instruction], successors: dict[int, set[int]]) -> dict[int, frozenset[tuple[int, int]]]:
    """Keep producer identity so renaming one store cannot rename other holds."""
    by_pc = {row.pc: row for row in rows}
    incoming: dict[int, frozenset[tuple[int, int]]] = {row.pc: frozenset() for row in rows}
    queue = deque([rows[0].pc])
    queued = {rows[0].pc}
    visited: set[int] = set()
    while queue:
        pc = queue.popleft()
        queued.remove(pc)
        row = by_pc[pc]
        control = Control.from_word(row.word)
        released = control.wait_mask if row.predicate is None else 0
        outgoing = frozenset((slot, producer) for slot, producer in incoming[pc] if not released & (1 << slot))
        outgoing |= {(slot, pc) for slot in (control.read_barrier, control.write_barrier)
                     if slot < 6 and row.predicate not in DISABLED_GUARDS}
        visited.add(pc)
        for target in successors[pc]:
            merged = incoming[target] | outgoing
            if target not in visited or merged != incoming[target]:
                incoming[target] = merged
                if target not in queued:
                    queue.append(target)
                    queued.add(target)
                else:
                    pass
            else:
                pass
    return incoming
