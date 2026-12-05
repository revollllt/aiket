"""Observed SM90 native PT-input election form and first-guard issue spacing."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence, Set
from dataclasses import replace
import re

from .elf import Cubin
from .isa import Control, Instruction
from .flow import control_flow


def reaching_register_definitions(rows: Sequence[Instruction], register: str) -> dict[int, frozenset[int | None]]:
    """Logical may-writers, including entry and skipped guarded definitions.

    This establishes value lineage, not physical register retirement.
    """
    successors = control_flow(rows)
    by_pc = {row.pc: row for row in rows}
    definitions: dict[int, frozenset[int | None]] = {row.pc: frozenset() for row in rows}
    definitions[rows[0].pc] = frozenset({None})
    pending = deque([rows[0].pc])
    queued = {rows[0].pc}
    visited: set[int] = set()
    while pending:
        pc = pending.popleft()
        queued.remove(pc)
        row = by_pc[pc]
        incoming = definitions[pc]
        if register in row.writes:
            outgoing = incoming | {pc} if row.predicate is not None else frozenset({pc})
        else:
            outgoing = incoming
        visited.add(pc)
        for target in successors[pc]:
            merged = definitions[target] | outgoing
            if target not in visited or merged != definitions[target]:
                definitions[target] = merged
                if target not in queued:
                    pending.append(target)
                    queued.add(target)
                else:
                    pass
            else:
                pass
    return definitions


def carried_address_lifetime(by_pc: Mapping[int, Instruction], successors: Mapping[int, Set[int]],
                             guaranteed_caps: Mapping[int, int], source_pc: int, pop_pc: int,
                             address_register: int, site_pcs: Set[int]) -> frozenset[int]:
    """Keep a paired address's value through its entire source-to-POP region.

    Endpoint ownership alone cannot preserve a value through release/reacquire.
    This narrow form admits no intervening quota transition or other marker.
    Original polling cycles remain possible; no loop termination is inferred.
    """
    pending, visited = [next(iter(by_pc))], set()
    while pending:
        pc = pending.pop()
        if pc == source_pc or pc in visited:
            continue
        elif pc == pop_pc:
            raise ValueError('An original path reaches POP without its address PUSH')
        else:
            visited.add(pc)
            pending.extend(successors[pc])
    pending, visited = [source_pc], set()
    reached_pop = False
    while pending:
        pc = pending.pop()
        if pc == pop_pc:
            reached_pop = True
            continue
        elif pc in visited:
            continue
        else:
            visited.add(pc)
            row = by_pc[pc]
        if row.opcode.split('.')[0] == 'USETMAXREG':
            raise ValueError('A carried native address cannot cross a quota transition')
        elif (pc != source_pc and pc in site_pcs
              or f'R{address_register}' in row.reads | row.writes
              or address_register >= guaranteed_caps[pc] - 2
              or source_pc in successors[pc]):
            raise ValueError('A carried native address loses its unchanged owned lifetime before POP')
        else:
            pending.extend(successors[pc])
    if not reached_pop or address_register >= guaranteed_caps[pop_pc] - 2:
        raise ValueError('The paired POP has no reachable owned native address')
    else:
        return frozenset(visited | {pop_pc})


def native_election_form(marked: Cubin, rows: Sequence[Instruction]) -> int:
    """Copy the current M form; recognize only the qualified SM90 PT encoding."""
    if marked.arch != 90:
        raise ValueError('Native election readiness is qualified only for the observed SM90 form')
    forms = {row.word & ((1 << 105) - 1) & ~(7 << 81) for row in rows
             if re.fullmatch(r'ELECT P[0-6], URZ, PT', row.text)}
    observed_pt_form = 0x380000000000000003f782f
    if forms != {observed_pt_form}:
        raise ValueError('Marked image must contain the observed unguarded SM90 PT-input ELECT form')
    return forms.pop()


def preserve_guard_readiness(words: list[int], election_index: int) -> dict[str, int]:
    """Keep the witnessed SM90 first-guard age without a calibration kernel.

    Thirteen is the conservative qualified issue-age rule for this exact native
    form. It is not a universal ELECT latency or support for another architecture.
    The caller's original-predicate/data holds remain separate obligations.
    """
    election = words[election_index]
    predicate = (election >> 81) & 7
    if predicate >= 7:
        raise ValueError('Native ELECT requires a real predicate destination')
    old_control = Control.from_word(election)
    elapsed = old_control.stall
    first_guard: int | None = None
    for index in range(election_index + 1, len(words)):
        if (words[index] >> 12) & 7 == predicate:
            first_guard = index
            break
        else:
            elapsed += Control.from_word(words[index]).stall
    if first_guard is None:
        raise ValueError('An elected native point must have a guarded recorder consumer')
    minimum_age = 13
    required_stall = old_control.stall + max(minimum_age - elapsed, 0)
    if required_stall > 15:
        raise ValueError('Native election readiness cannot fit its SM90 control word')
    new_control = replace(old_control, stall=required_stall,
                          yield_flag=old_control.yield_flag or required_stall > 11)
    words[election_index] = new_control.apply(election)
    return {'predicate': predicate, 'election_word_offset': election_index,
            'first_guard_word_offset': first_guard, 'old_guard_age_cycles': elapsed,
            'minimum_guard_age_cycles': minimum_age,
            'final_guard_age_cycles': elapsed + required_stall - old_control.stall,
            'election_stall_before': old_control.stall, 'election_stall_after': required_stall}
