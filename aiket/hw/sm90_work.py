"""Map decoded SM90 SASS instructions inside traced ranges to SpanWorkProfile."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
import re
from typing import NamedTuple, TypeVar, cast

from ..flow import control_flow
from ..isa import Control, Instruction
from ..pipeline import infer_phase_and_name
from .spec import (DEFAULT_SM90_SPEC, CollectiveCompletion, MachineSpec, SpanWorkProfile,
                   TmaByteSource, TmaDirection, TmaGuard, TmaKind, TmaOpRecord, TmaReadSummary, TransitionProfile)

SYNC_FAMILIES = frozenset({
    'BAR', 'BSYNC', 'WARPSYNC', 'SYNCS', 'DEPBAR', 'LDGDEPBAR',
    'MEMBAR', 'FENCE', 'UCGABAR_WAIT', 'UCGABAR_ARV', 'ACQBULK',
})
MEM_WAIT_FAMILIES = frozenset({
    'BAR', 'BSYNC', 'WARPSYNC', 'SYNCS', 'DEPBAR', 'LDGDEPBAR',
    'MEMBAR', 'FENCE', 'UCGABAR_WAIT', 'ACQBULK',
})
FMA_FAMILIES = frozenset({
    'FFMA', 'FADD', 'FMUL', 'HFMA2', 'HADD2', 'HMUL2', 'IMAD', 'VIADD', 'IDP',
})
ALU_FAMILIES = frozenset({
    # H100 probes cover F2FP.{BF16,F16}.F32.PACK_AB and I2FP.F32.{U32,S32}.
    # Other modifiers inherit the family estimate.
    'F2FP', 'I2FP', 'FMNMX', 'FSEL', 'FSETP', 'HSETP2', 'IADD', 'IADD3', 'LEA', 'LOP3',
    'SHF', 'PRMT', 'SEL', 'ISETP', 'PLOP3', 'MOV', 'RPCMOV', 'VOTE', 'REDUX', 'MATCH',
    # H100 probe4 places CS2R.32 on ALU; S2R uses LSU.
    'CS2R', 'BREV', 'FLO', 'BFE', 'BFI', 'SGXT', 'VIADDMNMX', 'VIMNMX', 'IABS', 'P2R', 'R2P',
})
SFU_ALU_LATENCY_FAMILIES = frozenset({'F2I', 'POPC'})
LSU_NONMEM_FAMILIES = frozenset({'SHFL', 'S2R'})
SCALAR_FAMILIES = frozenset({
    'UIADD3', 'UIMAD', 'ULEA', 'ULOP3', 'USHF', 'UPRMT', 'USEL', 'UISETP', 'UPLOP3',
    'UFSEL', 'UFSETP', 'UFMUL', 'UFLO', 'UPOPC', 'UBREV', 'USGXT', 'UVIMNMX',
})
UNBILLED_DATA_FAMILIES = frozenset({
    # H100 probe4 observed zero uniform-pipe work for UMOV.
    'UMOV', 'LDC', 'LDCU', 'R2UR', 'DADD', 'DMUL', 'DFMA', 'DSETP', 'F2F', 'I2F',
    'UF2I', 'F2IP', 'UI2F', 'UI2FP', 'ULDC', 'S2UR', 'CS2UR', 'ELECT', 'VOTEU', 'REDUXU',
    'UP2UR', 'UR2P', 'UGETNEXTWORKID',
})
CONTROL_OR_MISC_FAMILIES = frozenset({
    'BRA', 'BREAK', 'BRX', 'BSSY', 'CALL', 'RET', 'EXIT', 'PREEXIT', 'NOP', 'YIELD',
    'PMTRIG', 'ENDCOLLECTIVE', 'NANOSLEEP', 'BPT', 'USETMAXREG',
    'CCTL', 'UTMACCTL', 'UTMACMDFLUSH', 'UTMAPF', 'UCGABAR_ARV', 'ARRIVES', 'ERRBAR', 'CGAERRBAR',
})
TMA_FAMILIES = frozenset({'UTMALDG', 'UTMASTG', 'UTMAREDG', 'UBLKCP', 'UBLKRED'})
SMEM_FAMILIES = frozenset({'LDS', 'STS', 'LDSM', 'STSM', 'ATOMS', 'STAS'})
GLOBAL_MEM_FAMILIES = frozenset({'LDG', 'STG', 'LD', 'ST', 'LDL', 'STL', 'LDGSTS', 'ATOM', 'ATOMG', 'RED', 'REDG'})

HGMMA_BF16_RE = re.compile(r'^HGMMA\.64x([0-9]+)x16\b')
HGMMA_TF32_RE = re.compile(r'^HGMMA\.64x([0-9]+)x8\b')
QGMMA_SHAPE_RE = re.compile(r'^QGMMA\.64x([0-9]+)x32\b')
HMMA_SHAPE_RE = re.compile(r'^HMMA\.168(8|16)\b')
QMMA_SHAPE_RE = re.compile(r'^QMMA\.16832\b')
DEPBAR_WAIT_RE = re.compile(r'WARPGROUP\.DEPBAR\.LE\s+gsb0,\s*(0x[0-9a-fA-F]+|[0-9]+)')
ZERO_REGISTERS = frozenset({'RZ', 'URZ', 'PT', 'UPT'})
RANGE_NAME_SUFFIXES = (' named start', ' named end', ' start', ' end', ' push', ' pop', '_start', '_end')


@dataclass(frozen=True)
class InstructionEffect:
    unit: str | None
    work: float
    raw_latency: float
    collective_size: int
    memory_transfers: tuple[tuple[str, int], ...]
    is_sync: bool
    async_kind: str | None  # 'wgmma', 'mem', or None
    summary_key: str | None
    unmodeled_opcode: str | None = None
    unbilled_data: bool = False


def _parse_int_literal(token: str) -> int | None:
    if re.fullmatch(r'-?(?:0x[\da-fA-F]+|\d+)', token):
        return int(token, 16 if '0x' in token.lower() else 10) & 0xffffffff
    else:
        return None


class TmaFacts(NamedTuple):
    guards: dict[str, tuple[str, int, int]]
    constants: dict[str, tuple[int, str | None]]


def propagate_tma_facts(
    instructions: Sequence[Instruction], successors: Mapping[int, set[int]],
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
        if copy and ops[0] not in ('RZ', 'URZ'):
            value, writer_guard = incoming.constants.get(ops[-1], (None, None))
            if ops[-1] in ('RZ', 'URZ'):
                value = 0
            elif value is None:
                value = _parse_int_literal(ops[-1])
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
                mask_lit = _parse_int_literal(ops[2])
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
                rhs = 0 if ops[3] == 'RZ' else _parse_int_literal(ops[3])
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


def _is_cold_mbarrier_retry(
    target_pc: int,
    start_pc: int,
    end_pc: int,
    by_pc: Mapping[int, Instruction],
    successors: Mapping[int, set[int]],
) -> bool:
    """Return True when an out-of-line branch target is a bounded PHASECHK/NANOSLEEP loop returning to end_pc."""
    if start_pc <= target_pc < end_pc or target_pc not in by_pc:
        return False
    else:
        visited: set[int] = set()
    queue: deque[int] = deque([target_pc])
    has_wait_op = False
    has_backedge = False
    reaches_end = False
    allowed_cold = frozenset({'BRA', 'NOP', 'YIELD', 'NANOSLEEP', 'IMAD', 'MOV', 'IADD3', 'SHF'})
    while queue:
        if len(visited) >= 16:
            return False
        else:
            pc = queue.popleft()
        if pc in visited:
            continue
        else:
            visited.add(pc)
        row = by_pc[pc]
        family = row.opcode.partition('.')[0]
        if row.opcode.startswith('SYNCS.PHASECHK.') or family == 'NANOSLEEP':
            has_wait_op = True
        elif family not in allowed_cold:
            return False
        else:
            pass
        for nxt in successors.get(pc, ()):
            if nxt == end_pc:
                reaches_end = True
            elif nxt in visited or nxt == target_pc:
                has_backedge = True
            elif start_pc <= nxt < end_pc or nxt not in by_pc:
                return False
            else:
                queue.append(nxt)
    return has_wait_op and has_backedge and reaches_end


@dataclass(frozen=True)
class TmaKernelAnalysis:
    """Per-PC byte and guard facts in the original kernel's instruction space."""

    ops: Mapping[int, TmaOpRecord]
    successors: Mapping[int, set[int]]
    read_summary: TmaReadSummary

    @classmethod
    def build(cls, instructions: Sequence[Instruction], tma_bytes_by_pc: Mapping[int, int] | None = None,
              *, tma_tile_bytes: int = 0, successors: Mapping[int, set[int]] | None = None) -> TmaKernelAnalysis:
        overrides = dict(tma_bytes_by_pc or {})
        summary = TmaReadSummary(budget_pcs=[], unicast=False, multicast_masks=[], unresolved_multicast=False,
                                 cluster_opcodes=any(row.opcode.startswith(('UCGABAR', 'CGAERRBAR'))
                                                     or 'CLUSTER' in row.opcode or 'MULTICAST' in row.opcode
                                                     for row in instructions))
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


def normalize_range_name(raw_name: str) -> str:
    """Normalize a site name identically to StandaloneScan in decode.py."""
    base = raw_name.strip()
    lower = base.lower()
    for suffix in RANGE_NAME_SUFFIXES:
        if lower.endswith(suffix):
            return base[:-len(suffix)].strip()
        else:
            continue
    return base


def width_bytes_per_thread(opcode: str) -> int:
    tokens = set(opcode.split('.'))
    if '128' in tokens:
        return 16
    elif '64' in tokens:
        return 8
    elif tokens & {'16', 'U16', 'S16'}:
        return 2
    elif tokens & {'8', 'U8', 'S8'}:
        return 1
    else:
        return 4


def matrix_ldst_bytes_per_warp(opcode: str) -> int:
    # Each LDSM/STSM 8x8 16-bit matrix transfers 64 * 2 = 128 bytes per warp.
    tokens = opcode.split('.')
    if tokens[-1] == '4':
        return 512
    elif tokens[-1] == '2':
        return 256
    else:
        return 128


def is_disabled_wgmma_commit(instruction: Instruction) -> bool:
    return instruction.opcode == 'HGMMA.64x8x16.F16' and '!UPT' in instruction.text and 'gdesc[URZ]' in instruction.text


def classify_sm90_instruction(instruction: Instruction, spec: MachineSpec) -> InstructionEffect:
    opcode = instruction.opcode
    family, _, modifiers = opcode.partition('.')

    if family == 'WARPGROUP':
        sub = modifiers.partition('.')[0]
        is_sync = sub == 'DEPBAR'
        return InstructionEffect(None, 0.0, 1.0, 1, (), is_sync, None, opcode if is_sync else None)
    elif family in SYNC_FAMILIES:
        summary_key = opcode if opcode == 'MEMBAR.ALL.CLUSTER' else family
        return InstructionEffect(None, 0.0, 1.0, 1, (), True, None, summary_key)
    elif family == 'HGMMA':
        if is_disabled_wgmma_commit(instruction):
            return InstructionEffect(None, 0.0, 1.0, 1, (), False, None, 'HGMMA.COMMIT_ONLY')
        else:
            bf16_match = HGMMA_BF16_RE.match(opcode)
            tf32_match = HGMMA_TF32_RE.match(opcode)
            lat = spec.units['tensor_core'].latency_cycles
            if bf16_match is not None:
                n_dim = int(bf16_match.group(1))
                flops = float(2 * 64 * n_dim * 16)
                return InstructionEffect('tensor_core', flops, lat, 4, (), False, 'wgmma', f'HGMMA.64x{n_dim}x16')
            elif tf32_match is not None:
                # SM90 TF32 Tensor Core peak is 0.5x BF16 -> 2x BF16-equivalent FLOPs per TF32 FLOP.
                n_dim = int(tf32_match.group(1))
                bf16_equiv_flops = float(2 * 64 * n_dim * 8 * 2)
                return InstructionEffect(
                    'tensor_core', bf16_equiv_flops, lat, 4, (), False, 'wgmma', f'HGMMA.64x{n_dim}x8'
                )
            else:
                return InstructionEffect(None, 0.0, 1.0, 1, (), False, 'wgmma', None, unmodeled_opcode=opcode)
    elif family == 'QGMMA':
        match = QGMMA_SHAPE_RE.match(opcode)
        if match is None:
            return InstructionEffect(None, 0.0, 1.0, 1, (), False, 'wgmma', None, unmodeled_opcode=opcode)
        else:
            n_dim = int(match.group(1))
            # SM90 FP8 tensor rate is 2x BF16; normalize to BF16-equivalent FLOPs.
            bf16_equiv_flops = float(64 * n_dim * 32)
            lat = spec.units['tensor_core'].latency_cycles
            return InstructionEffect('tensor_core', bf16_equiv_flops, lat, 4, (), False, 'wgmma', f'QGMMA.64x{n_dim}x32')
    elif family == 'HMMA':
        match = HMMA_SHAPE_RE.match(opcode)
        if match is None:
            return InstructionEffect(None, 0.0, 1.0, 1, (), False, None, None, unmodeled_opcode=opcode)
        else:
            k_dim = int(match.group(1))
            flops = float(2 * 16 * 8 * k_dim)
            return InstructionEffect('tensor_core', flops, 24.0, 1, (), False, None, f'HMMA.168{k_dim}')
    elif family == 'QMMA':
        if QMMA_SHAPE_RE.match(opcode) is None:
            return InstructionEffect(None, 0.0, 1.0, 1, (), False, None, None, unmodeled_opcode=opcode)
        else:
            bf16_equiv_flops = float(16 * 8 * 32)
            return InstructionEffect('tensor_core', bf16_equiv_flops, 24.0, 1, (), False, None, 'QMMA.16832')
    elif family == 'MUFU':
        key = '.'.join(opcode.split('.')[:2])
        return InstructionEffect('sfu', 1.0, spec.units['sfu'].latency_cycles, 1, (), False, None, key)
    elif family in SFU_ALU_LATENCY_FAMILIES:
        return InstructionEffect('sfu', 1.0, spec.units['vec.alu'].latency_cycles, 1, (), False, None, family)
    elif family in LSU_NONMEM_FAMILIES:
        return InstructionEffect('lsu', 1.0, spec.units['vec.alu'].latency_cycles, 1, (), False, None, family)
    elif family in TMA_FAMILIES:
        return InstructionEffect('tma', 1.0, spec.units['tma'].latency_cycles, 1, (), False, 'mem', family)
    elif family in SMEM_FAMILIES:
        num_bytes = (
            matrix_ldst_bytes_per_warp(opcode)
            if family in ('LDSM', 'STSM')
            else 32 * width_bytes_per_thread(opcode)
        )
        return InstructionEffect(
            'lsu', 1.0, spec.memory_tiers['smem'].latency_cycles, 1, (('smem', num_bytes),), False, None, family
        )
    elif family in GLOBAL_MEM_FAMILIES:
        num_bytes = 32 * width_bytes_per_thread(opcode)
        transfers: tuple[tuple[str, int], ...] = (
            (('l2', num_bytes), ('smem', num_bytes)) if family == 'LDGSTS' else (('l2', num_bytes),)
        )
        return InstructionEffect(
            'lsu', 1.0, spec.memory_tiers['l2'].latency_cycles, 1,
            transfers, False, 'mem' if family == 'LDGSTS' else None, family,
        )
    elif family == 'HFMA2' and modifiers.partition('.')[0] == 'MMA':
        # H100 NCU observes pipe_tensor; BF16-equivalent FLOPs for this form are unknown.
        return InstructionEffect(None, 0.0, spec.units['vec.fma'].latency_cycles, 1, (), False, None, opcode,
                                 unbilled_data=True)
    elif family in FMA_FAMILIES:
        # Pipe counters establish throughput attribution. Retain the prior dependency latency proxies.
        latency_unit = 'vec.alu' if family in ('IMAD', 'VIADD', 'IDP') else 'vec.fma'
        return InstructionEffect('vec.fma', 1.0, spec.units[latency_unit].latency_cycles, 1, (), False, None, family)
    elif family in ALU_FAMILIES:
        latency_unit = 'vec.fma' if family in ('F2FP', 'I2FP') else 'vec.alu'
        return InstructionEffect('vec.alu', 1.0, spec.units[latency_unit].latency_cycles, 1, (), False, None, family)
    elif family in SCALAR_FAMILIES:
        return InstructionEffect('scalar.udp', 1.0, spec.units['scalar.udp'].latency_cycles, 1, (), False, None, None)
    elif family in UNBILLED_DATA_FAMILIES:
        latency_unit = 'scalar.udp' if family == 'UMOV' else 'vec.alu'
        return InstructionEffect(None, 0.0, spec.units[latency_unit].latency_cycles, 1, (), False, None, family,
                                 unbilled_data=True)
    elif family in CONTROL_OR_MISC_FAMILIES:
        return InstructionEffect(None, 0.0, 1.0, 1, (), False, None, family)
    else:
        # Fail closed on unrecognized opcodes (e.g., IMMA/BMMA/custom forms) instead of billing vec.alu.
        return InstructionEffect(None, 0.0, 1.0, 1, (), False, None, None, unmodeled_opcode=opcode)


GraphNode = TypeVar('GraphNode', bound=int | str)


def reaches_node(
    sources: Collection[GraphNode], target: GraphNode, graph: Mapping[GraphNode, Collection[GraphNode]],
    allowed: Collection[GraphNode],
) -> bool:
    pending = list(sources)
    seen: set[GraphNode] = set()
    while pending:
        node = pending.pop()
        if node not in allowed or node in seen:
            continue
        elif node == target:
            return True
        else:
            seen.add(node)
            pending.extend(graph[node])
    return False


def can_revisit(
    pc: GraphNode, graph: Mapping[GraphNode, Collection[GraphNode]], allowed: Collection[GraphNode],
) -> bool:
    return reaches_node(graph[pc], pc, graph, allowed)


def span_tma_path_facts(
    instructions: Sequence[Instruction], successors: Mapping[int, set[int]],
    start_pc: int, end_pc: int, candidates: Collection[int], other_budgets: set[int],
) -> tuple[set[int], bool]:
    """Prove visit counts on completed paths, stopping before the first end instruction."""
    if not (candidates or other_budgets) or start_pc not in successors or start_pc == end_pc:
        return set(), bool(other_budgets)
    else:
        last = instructions[-1]
    falls_through = (last.flow in ('fallthrough', 'reconverge', 'warpsync') or last.predicate is not None
                     or (last.flow == 'branch' and '.DIV' in last.opcode))
    virtual_end = end_pc not in successors and end_pc == last.pc + 16 and falls_through
    graph: dict[int, Collection[int]] = {}
    parents: dict[int, list[int]] = defaultdict(list)
    pending = [start_pc]
    while pending:
        pc = pending.pop()
        if pc in graph:
            continue
        elif pc == end_pc:
            graph[pc] = ()
        elif pc == last.pc and virtual_end:
            graph[pc] = (*successors[pc], end_pc)
        else:
            graph[pc] = successors[pc]
        for child in graph[pc]:
            parents[child].append(pc)
            pending.append(child)
    if end_pc not in graph:
        return set(), bool(other_budgets)
    else:
        corridor = {end_pc}
        pending = [end_pc]
    while pending:
        for parent in parents[pending.pop()]:
            if parent in corridor:
                continue
            else:
                corridor.add(parent)
                pending.append(parent)
    untracked = not other_budgets.isdisjoint(corridor - {end_pc})
    if can_revisit(start_pc, graph, corridor):
        return set(), untracked
    else:
        return {pc for pc in candidates if pc in corridor and not can_revisit(pc, graph, corridor)
                and not reaches_node((start_pc,), end_pc, graph, corridor - {pc})}, untracked


def exactly_once_span_pcs(
    instructions: Sequence[Instruction], successors: Mapping[int, set[int]],
    start_pc: int, end_pc: int, candidates: Collection[int],
) -> set[int]:
    mandatory, _ = span_tma_path_facts(instructions, successors, start_pc, end_pc, candidates, set())
    return mandatory


def profile_sm90_span(
    name: str,
    instructions: Sequence[Instruction],
    start_pc: int,
    end_pc: int,
    *,
    spec: MachineSpec = DEFAULT_SM90_SPEC,
    tma_tile_bytes: int = 0,
    tma_bytes_by_pc: Mapping[int, int] | None = None,
    tma_analysis: TmaKernelAnalysis | None = None,
) -> SpanWorkProfile:
    """Build a static SpanWorkProfile for SM90 SASS instructions in [start_pc, end_pc)."""
    if tma_analysis is None:
        tma_analysis = TmaKernelAnalysis.build(instructions, tma_bytes_by_pc, tma_tile_bytes=tma_tile_bytes)
    elif tma_bytes_by_pc or tma_tile_bytes:
        raise ValueError('Supply byte overrides when building the shared TMA analysis')
    else:
        pass
    lat_sig = spec.latency_signature()
    if end_pc <= start_pc:
        return SpanWorkProfile(
            name=name, start_pc=start_pc, end_pc=end_pc, confidence='empty',
            instruction_count=0, unit_work={}, collective_work={}, collective_size=1,
            memory_bytes={}, critical_path_cycles=0.0, opex_stall_sum=0,
            sync_opcodes={}, opcode_summary={}, notes=('non-increasing or empty PC range',),
            latency_basis=lat_sig,
        )
    else:
        span_rows = [row for row in instructions if start_pc <= row.pc < end_pc]
    if not span_rows:
        return SpanWorkProfile(
            name=name, start_pc=start_pc, end_pc=end_pc, confidence='empty',
            instruction_count=0, unit_work={}, collective_work={}, collective_size=1,
            memory_bytes={}, critical_path_cycles=0.0, opex_stall_sum=0,
            sync_opcodes={}, opcode_summary={}, notes=('no instructions inside PC range',),
            latency_basis=lat_sig,
        )
    else:
        pass

    unit_work: dict[str, float] = defaultdict(float)
    collective_work: dict[str, float] = defaultdict(float)
    memory_bytes: dict[str, int] = defaultdict(int)
    sync_opcodes: Counter[str] = Counter()
    opcode_summary: Counter[str] = Counter()
    unmodeled_opcodes: Counter[str] = Counter()
    collective_size = 1
    pending_async_wgmma = False
    has_wgmma_drain = False
    pending_async_mem = False
    pending_tma = False
    has_internal_cf = False
    predicated_compute_or_mem = 0
    opex_stall_sum = 0

    # Forward dependency DAG over scalar registers, scoreboards (0..5), and pipelined WGMMA groups.
    reg_ready: dict[str, float] = {}
    sb_ready: dict[int, float] = {}
    wgmma_open_done = 0.0
    wgmma_open_regs: set[str] = set()
    wgmma_committed: deque[tuple[float, frozenset[str]]] = deque()
    wgmma_pipe_next_issue = 0.0
    current_issue = -1.0

    for row in span_rows:
        control = Control.from_word(row.word)
        opex_stall_sum += control.stall
        effect = classify_sm90_instruction(row, spec)
        family = row.opcode.split('.')[0]

        if row.flow in ('branch', 'call_rel', 'ret_rel', 'exit'):
            has_internal_cf = True
        else:
            pass

        if row.predicate is not None and (
            effect.unit is not None or effect.unbilled_data or effect.unmodeled_opcode is not None
            or row.pc in tma_analysis.ops
        ):
            predicated_compute_or_mem += 1
        else:
            pass

        if effect.unmodeled_opcode is not None:
            unmodeled_opcodes[effect.unmodeled_opcode] += 1
        else:
            pass

        if effect.is_sync:
            sync_opcodes[row.opcode if row.opcode.startswith(('WARPGROUP.', 'SYNCS.PHASECHK', 'MEMBAR.ALL.CLUSTER')) else family] += 1
        else:
            pass

        if effect.summary_key is not None:
            opcode_summary[effect.summary_key] += 1
        else:
            pass

        if effect.unit is not None and effect.work > 0.0:
            if effect.collective_size > 1:
                collective_work[effect.unit] += effect.work
                collective_size = max(collective_size, effect.collective_size)
            else:
                unit_work[effect.unit] += effect.work
        else:
            pass

        for tier_name, num_bytes in effect.memory_transfers:
            memory_bytes[tier_name] += num_bytes

        # Advance critical-path issue cycle. Same-shape WGMMA accumulations are hardware-pipelined
        # across the accumulator tuple; scalar consumers wait via WARPGROUP.DEPBAR.LE.
        earliest = current_issue + 1.0
        is_wgmma_op = effect.async_kind == 'wgmma'
        if not is_wgmma_op:
            for reg in row.reads:
                if reg not in ZERO_REGISTERS and reg in reg_ready:
                    earliest = max(earliest, reg_ready[reg])
                else:
                    continue
        else:
            # WGMMA still respects descriptor/scalar reads produced prior to launch, excluding its own accumulator.
            earliest = max(earliest, wgmma_pipe_next_issue)
            for reg in row.reads - row.writes:
                if reg not in ZERO_REGISTERS and reg in reg_ready:
                    earliest = max(earliest, reg_ready[reg])
                else:
                    continue

        if control.wait_mask:
            for slot in range(6):
                if (control.wait_mask & (1 << slot)) and slot in sb_ready:
                    earliest = max(earliest, sb_ready[slot])
                else:
                    continue
        else:
            pass

        if row.opcode.startswith('WARPGROUP.DEPBAR.LE'):
            wait_match = DEPBAR_WAIT_RE.search(row.text)
            keep_groups = int(wait_match.group(1), 0) if wait_match is not None else None
            while row.predicate is None and keep_groups is not None and len(wgmma_committed) > keep_groups:
                done_grp, grp_regs = wgmma_committed.popleft()
                earliest = max(earliest, done_grp)
                for reg in grp_regs:
                    reg_ready[reg] = max(reg_ready.get(reg, 0.0), done_grp)
            if keep_groups == 0 and wgmma_open_done == 0.0 and row.predicate is None:
                pending_async_wgmma = False
                has_wgmma_drain = True
            else:
                pass
        elif (family in MEM_WAIT_FAMILIES and row.predicate is None
              and row.opcode not in ('MEMBAR.ALL.CLUSTER', 'UCGABAR_WAIT')):
            pending_async_mem = False
        else:
            pass

        current_issue = earliest
        done_t = current_issue + effect.raw_latency
        if is_wgmma_op:
            pending_async_wgmma = True
            # Next pipelined WGMMA can issue after the collective service interval (or 1 cycle if unmodeled).
            pipe_step = (
                spec.service_cycles('tensor_core', effect.work, collective_subcores=effect.collective_size)
                if effect.unit == 'tensor_core' and effect.work > 0.0
                else 1.0
            )
            wgmma_pipe_next_issue = current_issue + pipe_step
            wgmma_open_done = max(wgmma_open_done, done_t)
            wgmma_open_regs.update(r for r in row.writes if r not in ZERO_REGISTERS)
            if row.predicate is None and re.search(r',\s*gsb0(?:,|$)', row.text):
                wgmma_committed.append((wgmma_open_done, frozenset(wgmma_open_regs)))
                wgmma_open_done = 0.0
                wgmma_open_regs.clear()
            else:
                pass
        else:
            if family in TMA_FAMILIES:
                pending_tma = True
            elif effect.async_kind == 'mem':
                pending_async_mem = True
            elif effect.summary_key == 'HGMMA.COMMIT_ONLY' and row.predicate is None and wgmma_open_done > 0.0:
                wgmma_committed.append((wgmma_open_done, frozenset(wgmma_open_regs)))
                wgmma_open_done = 0.0
                wgmma_open_regs.clear()
            else:
                pass
            for reg in row.writes:
                if reg not in ZERO_REGISTERS:
                    reg_ready[reg] = max(reg_ready.get(reg, 0.0), done_t)
                else:
                    continue

        if control.write_barrier < 6:
            sb_ready[control.write_barrier] = max(sb_ready.get(control.write_barrier, 0.0), done_t)
        else:
            pass
        if control.read_barrier < 6:
            sb_ready[control.read_barrier] = max(sb_ready.get(control.read_barrier, 0.0), current_issue + 4.0)
        else:
            pass

    tma_pcs = [row.pc for row in span_rows if row.pc in tma_analysis.ops]
    # A cold path may declare receiver bytes outside the lexical range.
    other_budgets = (set(tma_analysis.read_summary['budget_pcs']) - set(tma_pcs)
                     if tma_analysis.read_summary['multicast_masks'] else set())
    exactly_once, untracked = span_tma_path_facts(instructions, tma_analysis.successors, start_pc, end_pc,
                                                  tma_pcs, other_budgets)
    tma_ops = tuple(tma_analysis.ops[pc] if pc in exactly_once else replace(tma_analysis.ops[pc], path_required=False)
                    for pc in tma_pcs)
    checks = [row for row in span_rows if row.opcode.startswith('SYNCS.PHASECHK.')]
    mbarrier_phase = None
    if checks and all(row.opcode.startswith('SYNCS.PHASECHK.')
                      or row.opcode.partition('.')[0] in ('BRA', 'NOP', 'YIELD', 'NANOSLEEP', 'ISETP')
                      for row in span_rows):
        # A retry takes an in-span backedge OR jumps to a bounded out-of-line cold retry loop returning to end_pc.
        by_pc_all = {row.pc: row for row in instructions}
        succ_all = tma_analysis.successors if tma_analysis.successors else control_flow(instructions)
        retry = False
        for row in span_rows:
            if row.flow != 'branch' or row.target is None or row.predicate is None or not row.predicate.startswith('!'):
                continue
            else:
                pred_reg = row.predicate[1:]
            matched_check = any(
                check.pc < row.pc and pred_reg in check.writes
                and not any(pred_reg in between.writes for between in checks if check.pc < between.pc < row.pc)
                for check in checks
            )
            if not matched_check:
                continue
            elif any(row.target <= check.pc < row.pc and pred_reg in check.writes for check in checks):
                retry = True
                break
            elif _is_cold_mbarrier_retry(row.target, start_pc, end_pc, by_pc_all, succ_all):
                retry = True
                break
            else:
                continue
        if retry or any(not check.opcode.endswith('.TRYWAIT') for check in checks):
            mbarrier_phase = 'sync_wait:mbarrier'
        elif not has_internal_cf:
            mbarrier_phase = 'mbarrier_check'
        else:
            pass
    else:
        pass
    if ('UCGABAR_WAIT' in sync_opcodes and any(row.opcode == 'UCGABAR_WAIT' and row.predicate is None for row in span_rows)
            and all(row.opcode in ('UCGABAR_WAIT', 'UCGABAR_ARV', 'NOP', 'CGAERRBAR', 'MEMBAR.ALL.CLUSTER')
                    for row in span_rows)):
        mbarrier_phase = 'sync_wait:cluster'
    else:
        pass
    transfer_bytes = sum(op.logical_bytes or 0 for op in tma_ops if op.projects_local_smem)
    if transfer_bytes:
        memory_bytes['smem'] += transfer_bytes
    else:
        pass

    notes: list[str] = []
    if unmodeled_opcodes:
        confidence = 'unmodeled_op'
        notes.append(f'unmodeled opcode(s): {", ".join(sorted(unmodeled_opcodes))}')
    elif pending_async_wgmma or pending_async_mem or pending_tma:
        confidence = 'async_unbounded'
        notes.append('trailing async issue instruction lacks a subsequent completion wait inside [start_pc, end_pc)')
    elif has_internal_cf:
        confidence = 'cfg_branch'
        notes.append('contains internal branch/call/exit; static counts reflect one textual pass')
    elif predicated_compute_or_mem > 0:
        confidence = 'predicated'
        notes.append(f'{predicated_compute_or_mem} predicated compute/memory instruction(s); dynamic execution mask unknown')
    else:
        confidence = 'exact_bb'

    if any(op.logical_bytes is None or op.guard_status == 'predicated_unknown' or not op.path_required for op in tma_ops):
        notes.append('TMA table retains unknown byte counts and conditional execution separately')
    else:
        pass

    collective_completion: dict[str, CollectiveCompletion] = {}
    if has_wgmma_drain and not pending_async_wgmma and not has_internal_cf:
        collective_completion['tensor_core'] = 'drained'
    elif wgmma_committed and wgmma_open_done == 0.0:
        collective_completion['tensor_core'] = 'committed'
    else:
        pass

    return SpanWorkProfile(
        name=name,
        start_pc=start_pc,
        end_pc=end_pc,
        confidence=confidence,
        instruction_count=len(span_rows),
        unit_work=dict(unit_work),
        collective_work=dict(collective_work),
        collective_size=collective_size,
        memory_bytes=dict(memory_bytes),
        critical_path_cycles=current_issue + 1.0,
        opex_stall_sum=opex_stall_sum,
        sync_opcodes=dict(sync_opcodes),
        opcode_summary=dict(opcode_summary),
        predicated_instructions=predicated_compute_or_mem,
        unmodeled_opcodes=dict(unmodeled_opcodes),
        latency_basis=lat_sig,
        collective_completion=collective_completion,
        tma_ops=tma_ops,
        mbarrier_phase=mbarrier_phase, untracked_receiver_budget=untracked,
        notes=tuple(notes),
    )


def select_profiled_read_basis(
    profiles: dict[str, SpanWorkProfile], *, has_budget: bool | None = None,
) -> dict[str, SpanWorkProfile]:
    """Attribute overlapping read evidence once across the selected observations."""
    if has_budget is None:
        if any(p.confidence == 'ambiguous_duplicate_name' or any(op.kind == 'expect_tx' and op.logical_bytes
                                                                for op in p.tma_ops) for p in profiles.values()):
            return profiles
        else:
            has_budget = False
    else:
        pass
    for key, profile in profiles.items():
        ops = tuple(op.with_read_basis(has_budget) for op in profile.tma_ops)
        if ops == profile.tma_ops:
            continue
        else:
            delta = sum((int(old.supplemental_read) - int(new.supplemental_read)) * (old.logical_bytes or 0)
                        for old, new in zip(profile.tma_ops, ops) if not old.is_multicast)
            memory = dict(profile.memory_bytes)
            if delta:
                memory['smem'] = memory.get('smem', 0) + delta
            else:
                pass
            profiles[key] = replace(profile, tma_ops=ops, memory_bytes=memory)
    return profiles


def profile_site_pairs(
    instructions: Sequence[Instruction],
    sites: Sequence[Mapping[str, object]],
    *,
    spec: MachineSpec = DEFAULT_SM90_SPEC,
    tma_analysis: TmaKernelAnalysis | None = None,
    tma_bytes_by_pc: Mapping[int, int] | None = None,
) -> dict[str, SpanWorkProfile]:
    """Pair start/end and push/pop sites by site_id so duplicate names stay unambiguous.

    Keys are formatted as `'<start_site_id>:<end_site_id>'`. Declaration-order
    FIFO (start/end) and LIFO (push/pop) pairing runs first; any leftover
    unpaired end/start with the same normalized name (e.g., early-exit or
    multi-entry branches) is paired against the nearest compatible partner.
    """
    if tma_analysis is None:
        tma_analysis = TmaKernelAnalysis.build(instructions, tma_bytes_by_pc)
    elif tma_bytes_by_pc:
        raise ValueError('Supply byte overrides when building the shared TMA analysis')
    else:
        pass
    named_starts: defaultdict[str, deque[tuple[int, int]]] = defaultdict(deque)
    all_starts: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
    all_ends: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
    unpaired_ends: list[tuple[str, int, int]] = []
    push_stack: list[tuple[str, int, int]] = []
    profiles: dict[str, SpanWorkProfile] = {}

    for index, site in enumerate(sites):
        raw_sid = site.get('site_id')
        site_id = int(cast(int | str, raw_sid)) if raw_sid is not None else index + 1
        raw_name, phase = infer_phase_and_name(site)
        name = normalize_range_name(raw_name)
        pc = int(cast(int | str, site['original_pc']))
        if phase == 'start':
            named_starts[name].append((site_id, pc))
            all_starts[name].append((site_id, pc))
            continue
        elif phase == 'push':
            push_stack.append((name, site_id, pc))
            continue
        elif phase == 'end':
            all_ends[name].append((site_id, pc))
            if named_starts[name]:
                start_sid, start_pc = named_starts[name].popleft()
                profiles[f'{start_sid}:{site_id}'] = profile_sm90_span(name, instructions, start_pc, pc, spec=spec, tma_analysis=tma_analysis)
            else:
                unpaired_ends.append((name, site_id, pc))
            continue
        elif phase == 'pop' and push_stack:
            pop_name, start_sid, start_pc = push_stack.pop()
            profiles[f'{start_sid}:{site_id}'] = profile_sm90_span(pop_name, instructions, start_pc, pc, spec=spec, tma_analysis=tma_analysis)
            continue
        else:
            continue

    for name, end_sid, end_pc in unpaired_ends:
        preceding = [(sid, pc) for sid, pc in all_starts[name] if pc < end_pc]
        if preceding:
            start_sid, start_pc = max(preceding, key=lambda item: item[1])
            key = f'{start_sid}:{end_sid}'
            if key not in profiles:
                profiles[key] = profile_sm90_span(name, instructions, start_pc, end_pc, spec=spec, tma_analysis=tma_analysis)
            else:
                continue
        else:
            continue

    for name, leftover in named_starts.items():
        while leftover:
            start_sid, start_pc = leftover.popleft()
            following = [(sid, pc) for sid, pc in all_ends[name] if pc > start_pc]
            if following:
                end_sid, end_pc = min(following, key=lambda item: item[1])
                key = f'{start_sid}:{end_sid}'
                if key not in profiles:
                    profiles[key] = profile_sm90_span(name, instructions, start_pc, end_pc, spec=spec, tma_analysis=tma_analysis)
                else:
                    continue
            else:
                continue

    return select_profiled_read_basis(profiles)


def profile_site_ranges(
    instructions: Sequence[Instruction],
    sites: Sequence[Mapping[str, object]],
    *,
    spec: MachineSpec = DEFAULT_SM90_SPEC,
    tma_analysis: TmaKernelAnalysis | None = None,
    tma_bytes_by_pc: Mapping[int, int] | None = None,
) -> dict[str, SpanWorkProfile]:
    """Pair start/end and push/pop sites in declaration order and profile each span."""
    if tma_analysis is None:
        tma_analysis = TmaKernelAnalysis.build(instructions, tma_bytes_by_pc)
    elif tma_bytes_by_pc:
        raise ValueError('Supply byte overrides when building the shared TMA analysis')
    else:
        pass
    named_starts: defaultdict[str, deque[int]] = defaultdict(deque)
    push_stack: list[tuple[str, int]] = []
    profiles: dict[str, SpanWorkProfile] = {}

    for site in sites:
        raw_name, phase = infer_phase_and_name(site)
        name = normalize_range_name(raw_name)
        pc = int(cast(int | str, site['original_pc']))
        if phase == 'start':
            named_starts[name].append(pc)
            continue
        elif phase == 'push':
            push_stack.append((name, pc))
            continue
        elif phase == 'end' and named_starts[name]:
            start_pc = named_starts[name].popleft()
        elif phase == 'pop' and push_stack:
            name, start_pc = push_stack.pop()
        else:
            continue
        prof = profile_sm90_span(name, instructions, start_pc, pc, spec=spec, tma_analysis=tma_analysis)
        if name in profiles and (profiles[name].start_pc, profiles[name].end_pc) != (prof.start_pc, prof.end_pc):
            prev = profiles[name]
            profiles[name] = SpanWorkProfile(
                name=name,
                start_pc=min(prev.start_pc, prof.start_pc),
                end_pc=max(prev.end_pc, prof.end_pc),
                confidence='ambiguous_duplicate_name',
                instruction_count=0,
                unit_work={},
                collective_work={},
                collective_size=1,
                memory_bytes={},
                critical_path_cycles=0.0,
                opex_stall_sum=0,
                sync_opcodes={},
                opcode_summary={},
                notes=(
                    f'multiple distinct PC ranges share normalized name {name!r}: '
                    f'[{prev.start_pc:#x}, {prev.end_pc:#x}) and [{prof.start_pc:#x}, {prof.end_pc:#x})',
                ),
                latency_basis=spec.latency_signature(),
            )
        else:
            profiles[name] = prof
    return select_profiled_read_basis(profiles)


def direct_transition_regions(
    instructions: Sequence[Instruction], sites: Sequence[Mapping[str, object]], successors: Mapping[int, set[int]],
) -> Iterator[tuple[str, tuple[int, ...], int, bool]]:
    """Yield direct boundary pairs, their dominating original PCs, optional PC count and cycle flag."""
    for key, mandatory, optional, cyclic, _, _ in transition_region_facts(instructions, sites, successors, ()):
        yield key, mandatory, optional, cyclic


def transition_region_facts(
    instructions: Sequence[Instruction], sites: Sequence[Mapping[str, object]], successors: Mapping[int, set[int]],
    revisit_candidates: Collection[int], budget_pcs: Collection[int] = (),
) -> Iterator[tuple[str, tuple[int, ...], int, bool, set[int], bool]]:
    """Include revisitable candidate PCs in the same boundary-cut graph as the dominance proof."""
    if not instructions:
        return
    else:
        by_pc_sites: dict[int, list[str]] = defaultdict(list)
    for site in sites:
        by_pc_sites[int(cast(int, site['original_pc']))].append(str(site['site_id']))

    # PC nodes execute U instructions. Boundary and conditional-exit selector nodes execute no U work.
    graph: dict[int | str, tuple[int | str, ...]] = {}
    targets: dict[int, int | str] = {}
    boundaries = {'exit'}
    for row in instructions:
        first: int | str = row.pc
        if row.flow == 'exit':
            first = f'exit@{row.pc}'
            graph[first] = ('exit', row.pc) if row.predicate is not None else ('exit',)
        else:
            pass
        for site_id in reversed(by_pc_sites[row.pc]):
            graph[site_id] = (first,)
            boundaries.add(site_id)
            first = site_id
        targets[row.pc] = first
    for row in instructions:
        graph[row.pc] = tuple(targets[pc] for pc in sorted(successors[row.pc]))
    graph['entry'] = (targets[instructions[0].pc],)
    sources = deque(['entry'])
    discovered = {'entry'}
    while sources:
        source = sources.popleft()
        # Separate the source occurrence from a later visit to the same site.
        local: dict[int | str, tuple[int | str, ...]] = {'after': graph[source]}
        parents: dict[int | str, list[int | str]] = defaultdict(list)
        stack: list[tuple[int | str, Iterator[int | str]]] = [('after', iter(graph[source]))]
        postorder: list[int | str] = []
        sinks: list[str] = []
        while stack:
            node, children = stack[-1]
            child = next(children, None)
            if child is None:
                stack.pop()
                postorder.append(node)
                continue
            else:
                parents[child].append(node)
            if child in local:
                continue
            elif isinstance(child, str) and child in boundaries:
                sinks.append(child)
                local[child] = ()
            else:
                local[child] = graph[child]
            stack.append((child, iter(local[child])))

        # Immediate dominators in reverse postorder, shared by every destination.
        order = list(reversed(postorder))
        rank = {node: i for i, node in enumerate(order)}
        idom: dict[int | str, int | str] = {'after': 'after'}
        changed = True
        while changed:
            changed = False
            for node in order[1:]:
                known = (pred for pred in parents[node] if pred in idom)
                common = next(known)
                for pred in known:
                    while pred != common:
                        if rank[pred] > rank[common]:
                            pred = idom[pred]
                        else:
                            common = idom[common]
                if idom.get(node) == common:
                    continue
                else:
                    idom[node] = common
                    changed = True

        # Nodes left by topological peeling are on, or downstream of, a reachable cycle.
        indegree = {node: len(parents[node]) for node in local}
        ready: deque[int | str] = deque(['after'])
        while ready:
            for child in local[ready.popleft()]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
                else:
                    continue
        for sink in sinks:
            ancestors: set[int | str] = {sink}
            work: list[int | str] = [sink]
            while work:
                for pred in parents[work.pop()]:
                    if pred in ancestors:
                        continue
                    else:
                        ancestors.add(pred)
                        work.append(pred)
            mandatory: list[int] = []
            node = idom[sink]
            while node != 'after':
                if isinstance(node, int):
                    mandatory.append(node)
                else:
                    pass
                node = idom[node]
            optional = sum(isinstance(pc, int) for pc in ancestors) - len(mandatory)
            cyclic = indegree[sink] > 0
            repeated = {pc for pc in mandatory if cyclic and pc in revisit_candidates
                        and can_revisit(pc, local, ancestors)}
            untracked = bool(ancestors.intersection(budget_pcs).difference(mandatory))
            yield f'{source}:{sink}', tuple(sorted(mandatory)), optional, cyclic, repeated, untracked
            if sink != 'exit' and sink not in discovered:
                sources.append(sink)
                discovered.add(sink)
            else:
                continue


def profile_site_transitions(
    instructions: Sequence[Instruction], sites: Sequence[Mapping[str, object]], *,
    successors: Mapping[int, set[int]] | None = None, tma_analysis: TmaKernelAnalysis | None = None,
    spec: MachineSpec = DEFAULT_SM90_SPEC,
) -> dict[str, TransitionProfile]:
    """Count mandatory original instructions once per direct transition, including cyclic regions."""
    if not instructions:
        return {}
    else:
        cfg = control_flow(instructions) if successors is None else successors
        analysis = TmaKernelAnalysis.build(instructions, successors=cfg) if tma_analysis is None else tma_analysis
    by_pc = {row.pc: row for row in instructions}
    profiles: dict[str, TransitionProfile] = {}
    regions = transition_region_facts(instructions, sites, cfg, analysis.ops, analysis.read_summary['budget_pcs'])
    for key, mandatory, optional, cyclic, repeated, untracked in regions:
        unit_work: dict[str, float] = defaultdict(float)
        predicated: dict[str, float] = defaultdict(float)
        memory_bytes: Counter[str] = Counter()
        collectives: list[int] = []
        for pc in mandatory:
            row = by_pc[pc]
            effect = classify_sm90_instruction(row, spec)
            if effect.collective_size > 1:
                collectives.append(pc)
            elif effect.unit is not None and effect.work > 0:
                billed = unit_work if row.predicate is None else predicated
                billed[effect.unit] += effect.work
            else:
                pass
            if row.predicate is None:
                for tier, count in effect.memory_transfers:
                    memory_bytes[tier] += count
            else:
                continue
        profiles[key] = TransitionProfile(
            key, len(mandatory), optional, cyclic, dict(unit_work), dict(predicated), dict(memory_bytes),
            tuple(replace(analysis.ops[pc], path_required=False) if pc in repeated else analysis.ops[pc]
                  for pc in mandatory if pc in analysis.ops), tuple(collectives), untracked,
        )
    return profiles
