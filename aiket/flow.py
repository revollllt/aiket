"""External research CFG/liveness mechanics copied from cda17e0; no emitter."""

from __future__ import annotations

from collections import Counter, deque

from collections.abc import Mapping, Sequence, Set

from dataclasses import dataclass

from .isa.sm90 import DISABLED_GUARDS
from .isa import Control, Instruction, PredicateInstruction


def callee_effects(
    successors: dict[int, set[int]], calls: dict[int, int], ret_pcs: set[int], barriers: dict[int, int],
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """Find each helper's own returns and the barriers touched anywhere below it."""
    returns: dict[int, set[int]] = {target: set() for target in calls.values()}
    touched: dict[int, set[int]] = {target: set() for target in returns}
    parents: dict[int, set[int]] = {target: set() for target in returns}
    pending = set(returns)
    while pending:
        entry = pending.pop()
        seen: set[int] = set()
        work = [entry]
        while work:
            pc = work.pop()
            if pc in seen:
                continue
            seen.add(pc)
            work.extend(successors[pc])
            if pc not in calls:
                continue
            nested = calls[pc]
            parents[nested].add(entry)
            if not returns[nested]:
                continue
            work.append(pc + 16)

        # Revisit callers only when they can reach new code or inherit a barrier.
        previous = bool(returns[entry]), len(touched[entry])
        returns[entry] = seen & ret_pcs
        touched[entry].update(barriers[pc] for pc in seen & barriers.keys())
        for pc in seen & calls.keys():
            touched[entry].update(touched[calls[pc]])
        if previous == (bool(returns[entry]), len(touched[entry])):
            continue
        pending.update(parents[entry])
    return returns, touched


def control_flow(instructions: Sequence[Instruction | PredicateInstruction]) -> dict[int, set[int]]:
    """Shared conservative successors, including divergence and reconvergence."""
    by_pc = {instruction.pc: instruction for instruction in instructions}
    known_pcs = set(by_pc)
    successors: dict[int, set[int]] = {}
    # Keep CALL/RET transfers separate until reconvergence edges are resolved.
    calls: dict[int, int] = {}
    ret_pcs: set[int] = set()
    barriers: dict[int, int] = {}
    for instruction in instructions:
        next_pc = instruction.pc + 16
        fallthrough = {next_pc} if next_pc in by_pc else set()
        opcode = instruction.opcode.split('.')[0]
        if instruction.predicate in DISABLED_GUARDS:
            targets = fallthrough
        elif opcode in {'BSSY', 'BSYNC'}:
            if instruction.barrier is None:
                raise ValueError(f'Unresolved {opcode} at {instruction.pc:#x}')
            barriers[instruction.pc] = instruction.barrier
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
            if instruction.target not in by_pc:
                raise ValueError(f'Control flow leaves selected text at {instruction.pc:#x}')
            calls[instruction.pc] = instruction.target
            targets = fallthrough if instruction.predicate is not None else set()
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

    initial = frozenset((barrier, -1) for barrier in barriers.values())
    bsync_fallthroughs = {pc: successors[pc] for pc in barriers if by_pc[pc].opcode.partition('.')[0] == 'BSYNC'}
    returns, callee_barriers = callee_effects(successors, calls, ret_pcs, barriers)
    while True:
        # A newly reachable RET can change which bindings cross a call.
        # Rebuild BSYNC targets from fallthrough alone under the new summaries.
        successors.update(bsync_fallthroughs)
        # Helpers sharing a RET can touch different barriers on each return edge.
        continuations: dict[int, dict[int, set[int]]] = {pc: {} for pc in ret_pcs}
        for call, target in calls.items():
            for pc in returns[target]:
                continuations[pc][call + 16] = callee_barriers[target]

        bindings: dict[int, frozenset[tuple[int, int]]] = {}
        queue = deque([(instructions[0].pc, initial)])
        while queue:
            pc, incoming = queue.popleft()
            if pc in bindings and incoming <= bindings[pc]:
                continue
            outgoing = bindings.get(pc, frozenset()) | incoming
            bindings[pc] = outgoing
            instruction = by_pc[pc]
            if pc in barriers and instruction.opcode.partition('.')[0] == 'BSSY':
                if instruction.target is None:
                    raise ValueError('BSSY requires an explicit barrier and direct target')
                retained = outgoing if instruction.predicate is not None else frozenset(
                    pair for pair in outgoing if pair[0] != barriers[pc])
                outgoing = retained | {(barriers[pc], instruction.target)}
                queue.extend((target, outgoing) for target in successors[pc])
                continue
            # Ordinary edges include predicated CALL/RET fallthrough.
            queue.extend((target, outgoing) for target in successors[pc])
            if pc in calls:
                target = calls[pc]
                if returns[target]:
                    # Untouched bindings stay with this call's continuation.
                    preserved = frozenset(pair for pair in outgoing if pair[0] not in callee_barriers[target])
                    queue.append((pc + 16, preserved))
                    queue.append((target, outgoing - preserved))
                else:
                    queue.append((target, outgoing))
            elif pc in ret_pcs:
                for target, touched in continuations[pc].items():
                    queue.append((target, frozenset(pair for pair in outgoing if pair[0] in touched)))
            elif pc in bsync_fallthroughs:
                new_targets = {target for barrier, target in outgoing
                               if barrier == barriers[pc] and target >= 0} - successors[pc]
                if not new_targets.issubset(known_pcs):
                    raise ValueError(f'Control flow leaves selected text at {pc:#x}')
                successors[pc] = successors[pc] | new_targets
                queue.extend((target, outgoing) for target in new_targets)
        if not calls or not bsync_fallthroughs:
            break
        resolved = callee_effects(successors, calls, ret_pcs, barriers)
        if resolved == (returns, callee_barriers):
            break
        returns, callee_barriers = resolved

    unresolved = sorted(pc for pc in ret_pcs if not continuations[pc])
    if unresolved:
        raise ValueError(f'Unresolved RET.REL at {[hex(pc) for pc in unresolved]}')
    for pc in bsync_fallthroughs:
        barrier = barriers[pc]
        incoming = bindings.get(pc, frozenset())
        if (barrier, -1) in incoming or not any(bound == barrier for bound, target in incoming):
            raise ValueError(f'Unresolved BSYNC at {pc:#x}')
    for pc, target in calls.items():
        successors[pc].add(target)
    for pc, return_edges in continuations.items():
        successors[pc].update(return_edges.keys())
    return successors


def register_definitions(instructions: Sequence[Instruction], successors: Mapping[int, Set[int]]) -> dict[int, dict[str, int]]:
    """Map uses to unconditional definitions along unique fallthrough edges within a basic block."""
    incoming = Counter(target for targets in successors.values() for target in targets)
    definitions: dict[str, int] = {}
    uses: dict[int, dict[str, int]] = {}
    for row in instructions:
        # Native life listings can conservatively mark untracked uniform
        # registers as both read and written. Neither direction is proven.
        uncertain = {reg for reg in row.reads & row.writes if reg.startswith('UR')}
        uses[row.pc] = {reg: definitions[reg] for reg in sorted(row.reads - uncertain) if reg in definitions}
        next_pc = row.pc + 16
        if row.flow != 'fallthrough' or successors[row.pc] != {next_pc} or incoming[next_pc] != 1:
            definitions.clear()
            continue
        for reg in row.writes:
            if row.predicate is None and reg not in uncertain:
                definitions[reg] = row.pc
            else:
                definitions.pop(reg, None)
    return {pc: sources for pc, sources in uses.items() if sources}


def register_liveness(
    instructions: Sequence[Instruction | PredicateInstruction],
    *,
    successors: Mapping[int, Set[int]] | None = None,
) -> dict[int, frozenset[str]]:
    """Backward fixed point over exactly the operand domain of the decoder."""
    cfg = control_flow(instructions) if successors is None else successors
    live: dict[int, frozenset[str]] = {instruction.pc: frozenset() for instruction in instructions}
    changed = True
    while changed:
        changed = False
        for instruction in reversed(instructions):
            outgoing = frozenset().union(*(live[pc] for pc in cfg[instruction.pc]))
            killed = instruction.writes if instruction.predicate is None else frozenset()
            incoming = instruction.reads | (outgoing - killed)
            changed |= incoming != live[instruction.pc]
            live[instruction.pc] = incoming
    return live


@dataclass(frozen=True)
class ScoreboardHolds:
    reads: frozenset[tuple[int, str]] = frozenset()
    writes: frozenset[tuple[int, str]] = frozenset()

def scoreboard_holds(
    instructions: Sequence[Instruction | PredicateInstruction],
    *,
    successors: Mapping[int, Set[int]] | None = None,
) -> dict[int, ScoreboardHolds]:
    """Propagate decoded operand holds; only unguarded waits release them.

    The operand domain belongs to the caller: full registers or predicates only.
    Full-register callers separately qualify asynchronous instruction forms.
    Logical redefinition never releases a hardware hold. Unreachable code
    contributes no holds; joins and loop backedges retain every possible hold.
    """
    cfg = control_flow(instructions) if successors is None else successors
    by_pc = {instruction.pc: instruction for instruction in instructions}
    pending = {pc: ScoreboardHolds() for pc in cfg}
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
        for target in cfg[pc]:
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
