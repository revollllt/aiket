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
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
import re

from .flow import control_flow
from .isa import Instruction, PredicateInstruction
from .isa.sm90 import DISABLED_GUARDS, split_instruction_guard


@dataclass(frozen=True)
class RegisterBudgets:
    possible_caps: dict[int, frozenset[int]]
    guaranteed_caps: dict[int, int]


def register_budgets(instructions: Sequence[Instruction | PredicateInstruction],
                     entry_cap: int, *,
                     successors: Mapping[int, Set[int]] | None = None) -> RegisterBudgets:
    """Keep allocation outcomes correlated with their surviving predicate facts.

    ``entry_cap`` is the caller's established initial allocation, not the largest
    requested limit or highest textual register. Unreachable PCs are omitted.
    Unknown predicate definitions lose precision; they cannot manufacture a
    successful allocation. Ordinary guarded branches filter known outcomes;
    other shared-CFG edges conservatively retain every possible outcome.
    """
    if not instructions or not 1 <= entry_cap <= 256:
        raise ValueError('Provide decoded instructions and an established initial register cap')
    cfg = control_flow(instructions) if successors is None else successors
    by_pc = {instruction.pc: instruction for instruction in instructions}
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
    for pc, (_, _, cap) in transitions.items():
        if cap < 24 or cap > 256 or cap % 8:
            raise ValueError(f'Register-budget immediate at {pc:#x} must be 24..256 in multiples of eight')

    # The state space is finite: entry/requested caps and surviving Boolean
    # allocation facts. Union at joins preserves failure/success correlations.
    states: dict[int, set[tuple[int, frozenset[tuple[str, bool]]]]] = {
        pc: set() for pc in by_pc}
    initial = (entry_cap, frozenset())
    states[instructions[0].pc].add(initial)
    pending = deque([(instructions[0].pc, initial)])
    while pending:
        pc, (cap, facts) = pending.popleft()
        instruction = by_pc[pc]
        known = dict(facts)
        guard = instruction.predicate
        guard_value = known.get(guard.lstrip('!')) if guard is not None else True
        if guard in DISABLED_GUARDS:
            guard_value = False
        elif guard is not None and guard.startswith('!') and guard_value is not None:
            guard_value = not guard_value
        targets = cfg[pc]
        if instruction.opcode in {'BRA', 'BRA.U'} and guard is not None and guard_value is not None:
            targets = ({target for target in targets if target == instruction.target}
                       if guard_value else ({pc + 16} & targets))
        elif instruction.flow == 'exit' and guard_value is True:
            targets = set()
        executed = (False, True) if guard_value is None else (guard_value,)
        outgoing: set[tuple[int, frozenset[tuple[str, bool]]]] = set()
        for active in executed:
            if not active:
                outgoing.add((cap, facts))
                continue
            retained = {predicate: value for predicate, value in facts if predicate not in instruction.writes}
            if pc in transitions:
                mode, result_predicate, requested = transitions[pc]
                if mode == 'allocate':
                    if requested < cap:
                        raise ValueError(f'Allocation at {pc:#x} requests {requested} below reachable cap {cap}')
                    outgoing.add((cap, frozenset((retained | {result_predicate: False}).items())))
                    outgoing.add((requested, frozenset((retained | {result_predicate: True}).items())))
                else:
                    if requested > cap:
                        raise ValueError(f'Deallocation at {pc:#x} requests {requested} above reachable cap {cap}')
                    outgoing.add((requested, frozenset(retained.items())))
            else:
                if pc in copies:
                    destination, source = copies[pc]
                    source_value = known.get(source.lstrip('!'))
                    if source_value is not None:
                        retained[destination] = not source_value if source.startswith('!') else source_value
                outgoing.add((cap, frozenset(retained.items())))
        for target in targets:
            for state in outgoing - states[target]:
                states[target].add(state)
                pending.append((target, state))
    possible_caps = {pc: frozenset(cap for cap, _ in incoming)
                     for pc, incoming in states.items() if incoming}
    return RegisterBudgets(possible_caps, {pc: min(caps) for pc, caps in possible_caps.items()})
