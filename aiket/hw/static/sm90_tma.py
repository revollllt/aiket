"""Static SM90 TMA byte, guard and multicast facts in original PC space."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
import re
from typing import NamedTuple

from ...flow import control_flow
from ...isa import Instruction
from ...isa.sm90 import DISABLED_GUARDS
from ..profiles import TmaByteSource, TmaDirection, TmaGuard, TmaKind, TmaOpRecord, TmaReadSummary


TMA_FAMILIES = frozenset({'UTMALDG', 'UTMASTG', 'UTMAREDG', 'UBLKCP', 'UBLKRED'})


def parse_int_literal(token: str) -> int | None:
    if re.fullmatch(r'-?(?:0x[\da-fA-F]+|\d+)', token):
        return int(token, 16 if '0x' in token.lower() else 10) & 0xffffffff
    else:
        return None


class TmaFacts(NamedTuple):
    guards: dict[str, tuple[str, int, int]]
    constants: dict[str, tuple[int, str | None]]


def propagate_tma_facts(
    instructions: Sequence[Instruction], successors: Mapping[int, Set[int]],
) -> dict[int, TmaFacts]:
    """Compute must-facts at instruction entry, meeting only reachable predecessors."""
    if not instructions:
        return {}
    else:
        by_pc = {row.pc: row for row in instructions}
    entry = instructions[0].pc
    state = {entry: TmaFacts({}, {})}
    queue = deque([entry])
    in_queue = {entry}
    while queue:
        pc = queue.popleft()
        in_queue.remove(pc)
        incoming = state[pc]
        row = by_pc[pc]
        opcode = row.opcode
        guard = row.predicate
        ops = [op.strip() for op in row.text.partition(opcode)[2].strip(' ;').split(',')]
        copy = ((opcode in ('MOV', 'UMOV') and len(ops) == 2)
                or (opcode == 'IMAD.MOV.U32' and len(ops) == 4 and ops[1:3] == ['RZ', 'RZ']))

        guards = {reg: fact for reg, fact in incoming.guards.items() if reg not in row.writes}
        constants = {reg: (value, condition) for reg, (value, condition) in incoming.constants.items()
                     if reg not in row.writes and (condition is None or condition.lstrip('!') not in row.writes)}
        if copy and guard not in DISABLED_GUARDS and ops[0] not in ('RZ', 'URZ'):
            value, writer_guard = incoming.constants.get(ops[-1], (None, None))
            if ops[-1] in ('RZ', 'URZ'):
                value = 0
            elif value is None:
                value = parse_int_literal(ops[-1])
            else:
                pass
            if value is not None and (guard is None or writer_guard in (None, guard)):
                constants[ops[0]] = (value, guard or writer_guard)
            else:
                pass
        else:
            pass

        if guard is None:
            if opcode == 'S2R' and len(ops) == 2:
                if ops[1] == 'SR_TID.X':
                    guards[ops[0]] = ('tid_mask', 0xffffffff, 0)
                elif ops[1] == 'SR_LANEID':
                    guards[ops[0]] = ('tid_mask', 0x1f, 0)
                else:
                    pass
            elif opcode == 'LOP3.LUT' and len(ops) >= 5 and ops[4] == '0xc0' and ops[3] == 'RZ':
                src_fact = incoming.guards.get(ops[1])
                mask_lit = parse_int_literal(ops[2])
                if src_fact is not None and src_fact[0] == 'tid_mask' and mask_lit is not None and (mask_lit & 0x1f) == 0x1f:
                    guards[ops[0]] = ('tid_mask', src_fact[1] & mask_lit, 0)
                else:
                    pass
            elif copy:
                src_fact = incoming.guards.get(ops[-1])
                if src_fact is not None and src_fact[0] == 'tid_mask':
                    guards[ops[0]] = src_fact
                else:
                    pass
            elif opcode.startswith('ISETP.') and '.AND' in opcode and len(ops) >= 5 and ops[1] == 'PT' and ops[4] == 'PT':
                src_fact = incoming.guards.get(ops[2])
                rhs = 0 if ops[3] == 'RZ' else parse_int_literal(ops[3])
                if src_fact is not None and src_fact[0] == 'tid_mask' and rhs is not None and 0 <= rhs <= src_fact[1]:
                    if '.NE.' in opcode:
                        guards[ops[0]] = ('tid_ne', src_fact[1], rhs)
                    elif '.EQ.' in opcode:
                        guards[ops[0]] = ('tid_eq', src_fact[1], rhs)
                    else:
                        pass
                else:
                    pass
            elif opcode == 'ELECT' and ops[1:] == ['URZ', 'PT']:
                guards[ops[0]] = ('elected', 0, 0)
            else:
                pass
        else:
            pass
        outgoing = TmaFacts(guards, constants)
        for target in successors.get(pc, ()):
            if target == entry or target not in by_pc:
                continue  # The implicit predecessor of kernel entry has no facts.
            elif target not in state:
                merged = outgoing
            else:
                prior = state[target]
                common_guards = {reg: fact for reg, fact in prior.guards.items() if guards.get(reg) == fact}
                common_constants: dict[str, tuple[int, str | None]] = {}
                for reg, (prior_value, prior_guard) in prior.constants.items():
                    fact = constants.get(reg)
                    if fact is None or fact[0] != prior_value:
                        continue
                    elif prior_guard is None or fact[1] in (None, prior_guard):
                        common_constants[reg] = (prior_value, prior_guard or fact[1])
                    else:
                        continue
                merged = TmaFacts(common_guards, common_constants)
                if merged == prior:
                    continue
                else:
                    pass
            state[target] = merged
            if target not in in_queue:
                queue.append(target)
                in_queue.add(target)
            else:
                continue
    return state


@dataclass(frozen=True)
class TmaKernelAnalysis:
    """Per-PC byte and guard facts in the original kernel's instruction space."""

    ops: Mapping[int, TmaOpRecord]
    successors: Mapping[int, Set[int]]
    read_summary: TmaReadSummary

    @classmethod
    def build(cls, instructions: Sequence[Instruction], tma_bytes_by_pc: Mapping[int, int] | None = None,
              *, tma_tile_bytes: int = 0, successors: Mapping[int, Set[int]] | None = None) -> TmaKernelAnalysis:
        overrides = dict(tma_bytes_by_pc or {})
        summary = TmaReadSummary(budget_pcs=[], unicast=False, multicast_masks=[], unresolved_multicast=False,
                                 cluster_opcodes=any(row.opcode.startswith(('UCGABAR', 'CGAERRBAR'))
                                                     or 'CLUSTER' in row.opcode or 'MULTICAST' in row.opcode
                                                     for row in instructions if row.predicate not in DISABLED_GUARDS))
        for pc, count in overrides.items():
            if type(count) is not int or count < 0:
                raise ValueError(f'Expected a nonnegative TMA byte override at {pc:#x}')
            else:
                continue
        if not any(row.opcode.partition('.')[0] in TMA_FAMILIES or row.opcode.startswith('SYNCS.ARRIVE.TRANS64')
                   for row in instructions):
            if overrides:
                raise ValueError('TMA byte overrides require an instruction at each specified PC')
            else:
                return cls({}, {}, summary)
        elif successors is None:
            successors = control_flow(instructions)
        else:
            pass
        facts_by_pc = propagate_tma_facts(instructions, successors)
        empty_facts = TmaFacts({}, {})
        ops: dict[int, TmaOpRecord] = {}
        for row in instructions:
            if row.predicate in DISABLED_GUARDS:
                continue
            facts = facts_by_pc.get(row.pc, empty_facts)
            opcode = row.opcode
            family = opcode.partition('.')[0]
            guard = row.predicate
            operands = [operand.strip() for operand in row.text.partition(opcode)[2].strip(' ;').split(',')]
            kind: TmaKind
            direction: TmaDirection
            source: TmaByteSource = 'unknown'
            amount: int | None = None
            release = opcode in ('SYNCS.ARRIVE.TRANS64.A1T0', 'SYNCS.ARRIVE.TRANS64.RED.A1T0')
            if release and operands[0] == 'RZ' and (len(operands) == 2 or operands[2:] == ['RZ']):
                kind, amount, direction, source = 'release', 0, 'none', 'static_zero'
            elif opcode == 'SYNCS.ARRIVE.TRANS64' and operands[0] == 'RZ':
                if (len(operands) != 3 or not re.fullmatch(r'\[[^\]]+\]', operands[1])
                        or not re.fullmatch(r'R(?:Z|\d+)', operands[2])):
                    continue
                else:
                    value, writer_guard = facts.constants.get(operands[2], (None, None))
                    amount = value if writer_guard in (None, guard) else None
                    kind = 'expect_tx'
                if operands[2] == 'RZ' or amount == 0:
                    amount, direction, source = 0, 'none', 'static_zero'
                elif amount is None:
                    direction = 'read'
                else:
                    direction, source = 'read', 'static_expect_tx'
                if row.pc in overrides and direction == 'read':
                    supplied = overrides.pop(row.pc)
                    if amount is not None and amount != supplied:
                        raise ValueError(f'TMA byte override conflicts with expect_tx at {row.pc:#x}')
                    elif amount is None:
                        amount, source = supplied, 'override'
                    else:
                        pass
                else:
                    pass
            elif family in TMA_FAMILIES:
                if family == 'UTMALDG':
                    kind, direction = 'load', 'read'
                elif family == 'UTMASTG':
                    kind, direction = 'store', 'write'
                elif family in ('UTMAREDG', 'UBLKRED'):
                    kind, direction = 'reduce', 'write' if family == 'UTMAREDG' or '.G.S' in opcode else 'none'
                else:
                    kind = 'bulk_copy'
                    direction = 'read' if opcode in ('UBLKCP.S.G', 'UBLKCP.S.G.MULTICAST') else 'write' if opcode == 'UBLKCP.G.S' else 'none'
                amount = overrides.pop(row.pc, tma_tile_bytes or None)
                if amount is not None and (amount < 0 or direction == 'none'):
                    raise ValueError(f'Invalid TMA byte override for {opcode} at {row.pc:#x}: {amount!r}')
                else:
                    source = 'override' if amount is not None else 'unknown'
            else:
                continue

            tid_match: tuple[int, int] | None = None
            if guard is None:
                status: TmaGuard = 'unconditional'
            else:
                negated = guard.startswith('!')
                base_pred = guard[1:] if negated else guard
                fact = facts.guards.get(base_pred)
                if not negated and fact is not None and fact[0] == 'elected':
                    status = 'elected_single_lane'
                elif fact is not None and ((not negated and fact[0] == 'tid_eq') or (negated and fact[0] == 'tid_ne')):
                    status = 'tid_single_lane'
                    tid_match = (fact[1], fact[2])
                else:
                    status = 'predicated_unknown'
            mask = None
            if direction == 'read' and kind != 'expect_tx':
                if 'MULTICAST' not in opcode.split('.'):
                    summary['unicast'] = True
                else:
                    if ((re.fullmatch(r'UTMALDG\.[1-5]D\.MULTICAST', opcode) or opcode == 'UBLKCP.S.G.MULTICAST')
                            and len(operands) in (3, 4)
                            and all(re.fullmatch(r'\[UR\d+\]', operand) for operand in operands[:2])
                            and re.fullmatch(r'UR\d+', operands[2])
                            and (len(operands) == 3 or re.fullmatch(r'desc\[UR\d+\]', operands[3]))):
                        mask_fact = facts.constants.get(operands[2])
                        if mask_fact and mask_fact[1] in (None, guard):
                            mask = (mask_fact[0] >> 16) & 0xffff or None
                        else:
                            pass
                    else:
                        pass
                    if mask is None:
                        summary['unresolved_multicast'] = True
                    elif mask not in summary['multicast_masks']:
                        summary['multicast_masks'].append(mask)
                    else:
                        pass
            else:
                pass
            ops[row.pc] = TmaOpRecord(row.pc, kind, opcode, amount, source, guard, status, direction,
                                      tid_mask_match=tid_match, multicast_mask=mask)

        if overrides:
            raise ValueError(f'TMA byte overrides must identify transfer instructions: {sorted(overrides)}')
        elif any(op.kind == 'expect_tx' and op.logical_bytes for op in ops.values()):
            # Without phase/address linkage, adding issue overrides to declared read
            # budgets can bill one transfer twice, even across distinct traced ranges.
            ops = {pc: replace(op, supplemental_read=True)
                   if op.direction == 'read' and op.kind != 'expect_tx' and op.byte_source == 'override' else op for pc, op in ops.items()}
        else:
            pass
        summary['budget_pcs'] = [pc for pc, op in ops.items() if op.kind == 'expect_tx' and op.direction == 'read']
        return cls(ops, successors, summary)
