"""Path-sensitive SM90 register budgets before each reachable instruction.

NVIDIA PTX setmaxnreg specifies absolute per-thread limits and CTA-pool transfer:
https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-setmaxnreg
The supported SASS protocol is the observed CUDA lowering: TRY_ALLOC writes a
success predicate, optionally copied by PLOP3, and a failed attempt retries.
Failure never grants the requested registers. DEALLOC releases the tail.

This assumes the original kernel's warpgroup protocol and launch allocation are
valid. The usable GPR prefix is two registers shorter than its allocation count
in the examined CUDA13.1 SM90 images: clean H20 static-count240 and H100
dynamic-quota160 witnesses reject the last two indices. This is an empirical
backend model, not a universal reservation or register-file accounting theorem.
It does not establish the original protocol's agreement/synchronization or
initialize newly allocated register values.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence, Set
from dataclasses import dataclass, replace
import re
from typing import TypedDict

from .flow import control_flow
from .isa import Instruction, PredicateInstruction
from .isa.sm90 import DISABLED_GUARDS, split_instruction_guard


@dataclass(frozen=True)
class RegisterBudgets:
    possible_caps: dict[int, frozenset[int]]
    guaranteed_caps: dict[int, int]
    cap_pairs: dict[int, frozenset[tuple[int, int]]]


class RoleFacts(TypedDict):
    block_threads: int
    branch_choices_by_warp: dict[str, dict[str, list[int]]]


class QuotaEdit(TypedDict):
    pc: int
    original_count: int
    register_count: int


@dataclass(frozen=True)
class WarpLifetimes:
    possible_warps_by_pc: dict[int, frozenset[int]]
    lifetime_accesses_by_pc: dict[int, frozenset[str]]


def warp_lifetime_accesses(rows: Sequence[Instruction], facts: RoleFacts) -> WarpLifetimes:
    """Retain complete role lifetimes under independently justified branch facts.

    Unspecified branches, loops and cold paths remain possible. These supplied
    facts describe the binary's source roles; this function does not infer them.
    """
    block_threads = facts['block_threads']
    choices_by_warp = {int(warp): {int(pc): frozenset(targets) for pc, targets in choices.items()}
                       for warp, choices in facts['branch_choices_by_warp'].items()}
    if (block_threads < 32 or block_threads % 32
            or set(choices_by_warp) != set(range(block_threads // 32))):
        raise ValueError('Provide every complete source-qualified warp and its branch facts')
    else:
        successors = control_flow(rows)
        by_pc = {row.pc: row for row in rows}
    reachable: dict[int, frozenset[int]] = {}
    for warp, choices in choices_by_warp.items():
        if any(pc not in by_pc or by_pc[pc].flow != 'branch' or not targets
               or not targets <= successors[pc] for pc, targets in choices.items()):
            raise ValueError('A role fact must select actual nonempty branch successors')
        else:
            pending, visited = [rows[0].pc], set()
        while pending:
            pc = pending.pop()
            if pc in visited:
                continue
            else:
                visited.add(pc)
                pending.extend(choices.get(pc, successors[pc]) - visited)
        reachable[warp] = frozenset(visited)
    accesses = {warp: frozenset(register for pc in reached
                                for register in by_pc[pc].reads | by_pc[pc].writes)
                for warp, reached in reachable.items()}
    possible = {row.pc: frozenset(warp for warp, reached in reachable.items() if row.pc in reached)
                for row in rows}
    return WarpLifetimes(possible, {pc: frozenset().union(*(accesses[warp] for warp in warps))
                                    for pc, warps in possible.items()})


def apply_quota_edits(rows: Sequence[Instruction], edits: Sequence[QuotaEdit]) -> list[Instruction]:
    """Change explicit observed USETMAXREG immediates, including their row text.

    RF effects and controls are unchanged. This is not a quota search or proof
    that the caller's changed CTA-pool protocol is valid on hardware.
    """
    by_pc = {row.pc: row for row in rows}
    for edit in edits:
        row = by_pc[edit['pc']]
        quota = re.fullmatch(r'(USETMAXREG\.(?:TRY_ALLOC\.CTAPOOL UP[0-6], |DEALLOC\.CTAPOOL ))'
                             r'(0x[0-9a-f]+|[0-9]+)', row.text)
        requested = edit['register_count']
        if (quota is None or row.word & 0xfff != 0x9c8
                or int(quota[2], 0) != edit['original_count']
                or (row.word >> 32) & 255 != edit['original_count']
                or not 24 <= requested <= 248 or requested % 8):
            raise ValueError('Quota edits require the observed unguarded eight-bit USETMAXREG form and matching original count')
        else:
            by_pc[row.pc] = replace(row, word=(row.word & ~(255 << 32)) | (requested << 32),
                                    text=quota[1] + hex(requested))
    return [by_pc[row.pc] for row in rows]


def unused_gprs(used: Set[str], unavailable: Set[str], owned_count: int) -> list[int]:
    """Globally untouched GPRs inside the examined SM90 addressable prefix."""
    return [register for register in range(max(0, min(owned_count - 2, 255)))
            if register != 1 and f'R{register}' not in used and f'R{register}' not in unavailable]


def register_budgets(instructions: Sequence[Instruction | PredicateInstruction],
                     entry_cap: int, *,
                     reference_instructions: Sequence[Instruction] | None = None) -> RegisterBudgets:
    """Keep allocation outcomes correlated with their surviving predicate facts.

    ``entry_cap`` is the caller's established initial allocation, not the largest
    requested limit or highest textual register. Unreachable PCs are omitted.
    Unknown predicate definitions lose precision; they cannot manufacture a
    successful allocation. Ordinary guarded branches filter known outcomes;
    other shared-CFG edges conservatively retain every possible outcome.
    Optional quota-reference rows retain both caps on the same logical paths;
    cap_pairs never combines independent minima from different branches.
    """
    if not instructions or not 1 <= entry_cap <= 256:
        raise ValueError('Provide decoded instructions and an established initial register cap')
    successors = control_flow(instructions)
    by_pc = {instruction.pc: instruction for instruction in instructions}
    reference = ({instruction.pc: instruction for instruction in reference_instructions}
                 if reference_instructions is not None else by_pc)
    transitions: dict[int, tuple[str, str, int]] = {}
    copies: dict[int, tuple[str, str]] = {}
    for instruction in instructions:
        assembly = re.sub(r'/\*.*?\*/', '', instruction.text).strip().rstrip(';').strip()
        _, assembly = split_instruction_guard(assembly)
        mnemonic, _, operand_text = assembly.partition(' ')
        operands = [operand.strip() for operand in operand_text.split(',')]
        if mnemonic == 'USETMAXREG.TRY_ALLOC.CTAPOOL':
            if len(operands) != 2 or not re.fullmatch(r'UP[0-6]', operands[0]):
                raise ValueError(f'Unsupported allocation result at {instruction.pc:#x}')
            transitions[instruction.pc] = ('allocate', operands[0], int(operands[1], 0))
        elif mnemonic == 'USETMAXREG.DEALLOC.CTAPOOL':
            if len(operands) != 1:
                raise ValueError(f'Unsupported deallocation at {instruction.pc:#x}')
            transitions[instruction.pc] = ('deallocate', '', int(operands[0], 0))
        elif mnemonic.split('.')[0] == 'USETMAXREG':
            raise ValueError(f'Unsupported register-budget transition at {instruction.pc:#x}: {mnemonic}')
        elif (mnemonic == 'PLOP3.LUT' and len(operands) == 7
              and re.fullmatch(r'P[0-6]', operands[0])
              and operands[1:4] == ['PT', 'PT', 'PT']
              and re.fullmatch(r'!?(?:UP|P)[0-6]', operands[4])
              and int(operands[5], 0) == 0x80 and int(operands[6], 0) == 0):
            # AND(true, true, predicate); the second destination is discarded.
            copies[instruction.pc] = (operands[0], operands[4])
        else:
            continue
    for pc, (_, _, cap) in transitions.items():
        if cap < 24 or cap > 256 or cap % 8:
            raise ValueError(f'Register-budget immediate at {pc:#x} must be 24..256 in multiples of eight')
        else:
            continue

    # The state space is finite: entry/requested caps and surviving Boolean
    # allocation facts. Union at joins preserves failure/success correlations.
    states: dict[int, set[tuple[int, int, frozenset[tuple[str, bool]]]]] = {
        pc: set() for pc in by_pc}
    initial = (entry_cap, entry_cap, frozenset())
    states[instructions[0].pc].add(initial)
    pending = deque([(instructions[0].pc, initial)])
    while pending:
        pc, (cap, original_cap, facts) = pending.popleft()
        instruction = by_pc[pc]
        known = dict(facts)
        guard = instruction.predicate
        guard_value = known.get(guard.lstrip('!')) if guard is not None else True
        if guard in DISABLED_GUARDS:
            guard_value = False
        elif guard is not None and guard.startswith('!') and guard_value is not None:
            guard_value = not guard_value
        else:
            pass
        targets = successors[pc]
        if instruction.opcode in {'BRA', 'BRA.U'} and guard is not None and guard_value is not None:
            targets = ({target for target in targets if target == instruction.target}
                       if guard_value else ({pc + 16} & targets))
        elif instruction.flow == 'exit' and guard_value is True:
            targets = set()
        else:
            pass
        executed = (False, True) if guard_value is None else (guard_value,)
        outgoing: set[tuple[int, int, frozenset[tuple[str, bool]]]] = set()
        for active in executed:
            if not active:
                outgoing.add((cap, original_cap, facts))
                continue
            retained = {predicate: value for predicate, value in facts if predicate not in instruction.writes}
            if pc in transitions:
                mode, result_predicate, requested = transitions[pc]
                original_requested = (int(reference[pc].text.rsplit(' ', 1)[1], 0)
                                      if reference_instructions is not None else requested)
                if mode == 'allocate':
                    if requested < cap:
                        raise ValueError(f'Allocation at {pc:#x} requests {requested} below reachable cap {cap}')
                    outgoing.add((cap, original_cap, frozenset((retained | {result_predicate: False}).items())))
                    outgoing.add((requested, original_requested, frozenset((retained | {result_predicate: True}).items())))
                else:
                    if requested > cap:
                        raise ValueError(f'Deallocation at {pc:#x} requests {requested} above reachable cap {cap}')
                    outgoing.add((requested, original_requested, frozenset(retained.items())))
            else:
                if pc in copies:
                    destination, source = copies[pc]
                    source_value = known.get(source.lstrip('!'))
                    if source_value is not None:
                        retained[destination] = not source_value if source.startswith('!') else source_value
                    else:
                        pass
                else:
                    pass
                outgoing.add((cap, original_cap, frozenset(retained.items())))
        for target in targets:
            for state in outgoing - states[target]:
                states[target].add(state)
                pending.append((target, state))
    possible_caps = {pc: frozenset(cap for cap, original_cap, facts in incoming)
                     for pc, incoming in states.items() if incoming}
    cap_pairs = {pc: frozenset((original_cap, cap) for cap, original_cap, facts in incoming)
                 for pc, incoming in states.items() if incoming}
    return RegisterBudgets(possible_caps, {pc: min(caps) for pc, caps in possible_caps.items()}, cap_pairs)
