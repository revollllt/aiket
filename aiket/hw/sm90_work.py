"""Map decoded SM90 SASS instructions inside traced ranges to SpanWorkProfile."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import cast

from ..isa import Control, Instruction
from ..pipeline import infer_phase_and_name
from .spec import DEFAULT_SM90_SPEC, CollectiveCompletion, MachineSpec, SpanWorkProfile

SYNC_FAMILIES = frozenset({
    'BAR', 'BSYNC', 'WARPSYNC', 'SYNCS', 'DEPBAR', 'LDGDEPBAR',
    'MEMBAR', 'FENCE', 'UCGABAR_WAIT', 'ACQBULK',
})
MEM_WAIT_FAMILIES = frozenset({
    'BAR', 'BSYNC', 'WARPSYNC', 'SYNCS', 'DEPBAR', 'LDGDEPBAR',
    'MEMBAR', 'FENCE', 'UCGABAR_WAIT', 'ACQBULK',
})
FMA_FAMILIES = frozenset({
    'FFMA', 'FADD', 'FMUL', 'HFMA2', 'HADD2', 'HMUL2',
    'F2FP', 'F2F', 'F2I', 'UF2I', 'F2IP', 'I2F', 'UI2F', 'I2FP', 'UI2FP',
    'DADD', 'DMUL', 'DFMA', 'DSETP',
})
ALU_FAMILIES = frozenset({
    # On SM90 (NCU-verified on H100 FA3), FP compare/min-max/select (FMNMX/FSEL/FSETP/HSETP2)
    # execute on the 16-wide ALU pipe (2 cyc/warp), not the 32-wide FMA pipe.
    'IADD', 'IADD3', 'IMAD', 'IDP', 'LEA', 'LOP3', 'SHF', 'PRMT', 'SEL', 'ISETP', 'PLOP3',
    'FMNMX', 'FSEL', 'FSETP', 'HSETP2',
    'MOV', 'RPCMOV', 'SHFL', 'VOTE', 'REDUX', 'MATCH', 'POPC', 'BREV', 'FLO', 'BFE', 'BFI',
    'SGXT', 'VIADD', 'VIADDMNMX', 'VIMNMX', 'IABS', 'P2R', 'R2P', 'S2R', 'CS2R', 'R2UR',
    'BPT', 'LDC', 'LDCU',
})
SCALAR_FAMILIES = frozenset({
    'UIADD3', 'UIMAD', 'ULEA', 'ULOP3', 'USHF', 'UPRMT', 'USEL', 'UISETP', 'UPLOP3',
    'UMOV', 'ULDC', 'S2UR', 'CS2UR', 'ELECT', 'VOTEU', 'REDUXU', 'UFSEL', 'UFSETP',
    'UFMUL', 'UFLO', 'UPOPC', 'UBREV', 'USGXT', 'UVIMNMX', 'UP2UR', 'UR2P',
    'UGETNEXTWORKID', 'USETMAXREG', 'BRA', 'BREAK', 'BRX', 'BSSY', 'CALL', 'RET',
    'EXIT', 'PREEXIT', 'NOP', 'YIELD', 'PMTRIG', 'ENDCOLLECTIVE', 'NANOSLEEP',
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
        return InstructionEffect(None, 0.0, 1.0, 1, (), True, None, family)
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
    elif family in FMA_FAMILIES:
        return InstructionEffect('vec.fma', 1.0, spec.units['vec.fma'].latency_cycles, 1, (), False, None, family)
    elif family in ALU_FAMILIES:
        return InstructionEffect('vec.alu', 1.0, spec.units['vec.alu'].latency_cycles, 1, (), False, None, family)
    elif family in SCALAR_FAMILIES:
        return InstructionEffect('scalar.udp', 1.0, spec.units['scalar.udp'].latency_cycles, 1, (), False, None, None)
    else:
        # Fail closed on unrecognized opcodes (e.g., IMMA/BMMA/custom forms) instead of billing vec.alu.
        return InstructionEffect(None, 0.0, 1.0, 1, (), False, None, None, unmodeled_opcode=opcode)


def profile_sm90_span(
    name: str,
    instructions: Sequence[Instruction],
    start_pc: int,
    end_pc: int,
    *,
    spec: MachineSpec = DEFAULT_SM90_SPEC,
    tma_tile_bytes: int = 0,
) -> SpanWorkProfile:
    """Build a static SpanWorkProfile for SM90 SASS instructions in [start_pc, end_pc)."""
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

        if row.predicate is not None and (effect.unit is not None or effect.unmodeled_opcode is not None):
            predicated_compute_or_mem += 1
        else:
            pass

        if effect.unmodeled_opcode is not None:
            unmodeled_opcodes[effect.unmodeled_opcode] += 1
        else:
            pass

        if effect.is_sync:
            sync_opcodes[row.opcode if row.opcode.startswith('WARPGROUP.') else family] += 1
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
        elif family in MEM_WAIT_FAMILIES and row.predicate is None:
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
            if effect.async_kind == 'mem':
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

    tma_issues = int(round(unit_work.get('tma', 0.0)))
    if tma_tile_bytes > 0 and tma_issues > 0:
        total_tma_bytes = tma_tile_bytes * tma_issues
        memory_bytes['smem'] += total_tma_bytes
        memory_bytes['l2'] += total_tma_bytes
    else:
        pass

    notes: list[str] = []
    if unmodeled_opcodes:
        confidence = 'unmodeled_op'
        notes.append(f'unmodeled opcode(s): {", ".join(sorted(unmodeled_opcodes))}')
    elif pending_async_wgmma or pending_async_mem:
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

    if tma_issues > 0 and tma_tile_bytes <= 0:
        notes.append('TMA descriptor byte size is runtime-defined; static memory_bytes excludes TMA payload')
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
        notes=tuple(notes),
    )


def profile_site_pairs(
    instructions: Sequence[Instruction],
    sites: Sequence[Mapping[str, object]],
    *,
    spec: MachineSpec = DEFAULT_SM90_SPEC,
) -> dict[str, SpanWorkProfile]:
    """Pair start/end and push/pop sites by site_id so duplicate names stay unambiguous.

    Keys are formatted as `'<start_site_id>:<end_site_id>'`. Declaration-order
    FIFO (start/end) and LIFO (push/pop) pairing runs first; any leftover
    unpaired end/start with the same normalized name (e.g., early-exit or
    multi-entry branches) is paired against the nearest compatible partner.
    """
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
                profiles[f'{start_sid}:{site_id}'] = profile_sm90_span(name, instructions, start_pc, pc, spec=spec)
            else:
                unpaired_ends.append((name, site_id, pc))
            continue
        elif phase == 'pop' and push_stack:
            pop_name, start_sid, start_pc = push_stack.pop()
            profiles[f'{start_sid}:{site_id}'] = profile_sm90_span(pop_name, instructions, start_pc, pc, spec=spec)
            continue
        else:
            continue

    for name, end_sid, end_pc in unpaired_ends:
        preceding = [(sid, pc) for sid, pc in all_starts[name] if pc < end_pc]
        if preceding:
            start_sid, start_pc = max(preceding, key=lambda item: item[1])
            key = f'{start_sid}:{end_sid}'
            if key not in profiles:
                profiles[key] = profile_sm90_span(name, instructions, start_pc, end_pc, spec=spec)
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
                    profiles[key] = profile_sm90_span(name, instructions, start_pc, end_pc, spec=spec)
                else:
                    continue
            else:
                continue

    return profiles


def profile_site_ranges(
    instructions: Sequence[Instruction],
    sites: Sequence[Mapping[str, object]],
    *,
    spec: MachineSpec = DEFAULT_SM90_SPEC,
) -> dict[str, SpanWorkProfile]:
    """Pair start/end and push/pop sites in declaration order and profile each span."""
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
        prof = profile_sm90_span(name, instructions, start_pc, pc, spec=spec)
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
    return profiles
