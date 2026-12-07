"""SM90 dependency bounds and per-span TMA completion proofs."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence, Set
from dataclasses import replace
from typing import NamedTuple

from ...flow import control_flow
from ...isa import Instruction
from ...isa.sm90 import DISABLED_GUARDS, breaks_copy_sequence
from ..machine import MachineSpec
from ..profiles import (CollectiveCompletion, CriticalEdge, DependencyEdgeKind, DependencyWitness,
                        LatencyKind, ProfileConfidence, SpanWorkProfile)
from .cfg import span_tma_path_facts
from .pc import CompiledKernel, InstructionEffect, PcOp
from .sm90 import profile_kernel
from .sm90_tma import TmaKernelAnalysis

ZERO_REGISTERS = frozenset({'RZ', 'URZ', 'PT', 'UPT'})


def is_cold_mbarrier_retry(
    target_pc: int,
    start_pc: int,
    end_pc: int,
    by_pc: Mapping[int, PcOp],
    successors: Mapping[int, Set[int]],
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
        row = by_pc[pc].instruction
        family = row.opcode.partition('.')[0]
        if row.predicate in DISABLED_GUARDS:
            pass
        elif row.opcode.startswith('SYNCS.PHASECHK.') or family == 'NANOSLEEP':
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


def profile_sm90_span(
    name: str,
    instructions: Sequence[Instruction],
    start_pc: int,
    end_pc: int,
    *,
    spec: MachineSpec | None = None,
    tma_tile_bytes: int = 0,
    tma_bytes_by_pc: Mapping[int, int] | None = None,
    tma_analysis: TmaKernelAnalysis | None = None,
    compiled: CompiledKernel | None = None,
) -> SpanWorkProfile:
    """Build a static SpanWorkProfile for SM90 SASS instructions in [start_pc, end_pc)."""
    kernel = profile_kernel(instructions, spec, compiled, tma_analysis, tma_bytes_by_pc, tma_tile_bytes=tma_tile_bytes)
    return profile_compiled_span(name, kernel, start_pc, end_pc)


class Ready(NamedTuple):
    cycle: float
    producer: int
    kind: LatencyKind
    source: str


TIE_TOLERANCE = 1e-6


def latest_ready(previous: tuple[Ready, ...], arrivals: tuple[Ready, ...]) -> tuple[Ready, ...]:
    """Preserve the numeric max and all producers indistinguishable at that boundary."""
    if not previous:
        return arrivals
    if not arrivals:
        return previous
    choices = previous + arrivals
    latest = max(r.cycle for r in choices)
    return tuple(dict.fromkeys(r for r in choices if latest - r.cycle <= TIE_TOLERANCE))


def producer_latency_kind(effect: InstructionEffect) -> LatencyKind:
    if effect.unmodeled_opcode is not None:
        return 'unmodeled'
    if effect.async_kind == 'wgmma':
        return 'wgmma_completion_proxy'
    if effect.unit in ('vec.fma', 'vec.alu', 'scalar.udp'):
        return 'modeled_fixed'
    if effect.unit is not None or effect.unbilled_data:
        return 'variable_proxy'
    return 'issue_spacing'


class Predecessor(NamedTuple):
    readiness: Ready
    edge_kind: DependencyEdgeKind
    alternatives: int


def dependency_witness(rows: Sequence[Instruction], issues: Sequence[float],
                       predecessors: Sequence[Predecessor]) -> DependencyWitness:
    index = len(rows) - 1
    endpoint = rows[index]
    variable = unmodeled = 0.0
    fixed = 1.0  # Final issue slot, regardless of any outstanding result latency.
    issue_spacing = 1.0
    material: list[CriticalEdge] = []
    shares: Counter[LatencyKind] = Counter()
    ambiguous = False
    count = 0
    while index > 0:
        ready, edge_kind, ties = predecessors[index]
        producer = rows[ready.producer]
        consumer = rows[index]
        cycles = issues[index] - issues[ready.producer]
        if ready.kind in ('variable_proxy', 'wgmma_completion_proxy'):
            variable += cycles
        elif ready.kind == 'unmodeled':
            unmodeled += cycles
        else:
            fixed += cycles
            issue_spacing += cycles if edge_kind == 'issue_order' else 0.0
        ambiguous |= ties > 0
        count += 1
        index = ready.producer
        if cycles <= 1.0:
            continue
        shares[ready.kind] += cycles
        material.append(CriticalEdge(producer.pc, producer.opcode, consumer.pc, consumer.opcode,
                                     edge_kind, ready.kind, ready.source, cycles, ties))
    material.sort(key=lambda e: (-e.cycles, e.producer_pc, e.consumer_pc))
    total = round(issues[-1] + 1.0, 2)
    # Round cumulative boundaries so fractional calibration costs conserve the serialized total.
    fixed_end = round(fixed, 2)
    proxy_end = round(fixed + variable, 2) if unmodeled else total
    dominant = max(shares, key=shares.__getitem__) if shares else 'issue_spacing'
    return DependencyWitness(endpoint.pc, endpoint.opcode, total, fixed_end, issue_spacing, round(proxy_end - fixed_end, 2),
                             round(total - proxy_end, 2), dominant, ambiguous, count, tuple(material[:3]))


def profile_compiled_span(name: str, kernel: CompiledKernel, start_pc: int, end_pc: int) -> SpanWorkProfile:
    spec = kernel.spec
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
        span_rows: list[Instruction] = []
    unit_work: dict[str, float] = defaultdict(float)
    opcode_summary: Counter[str] = Counter()
    disabled_issues = 0
    for op in kernel.by_pc.values():
        row = op.instruction
        if not start_pc <= row.pc < end_pc:
            continue
        if op.disabled_issue_unit is not None:
            unit_work[op.disabled_issue_unit] += 1.0
            opcode_summary[row.opcode] += 1
            disabled_issues += 1
        elif row.predicate not in DISABLED_GUARDS:
            span_rows.append(row)
        else:
            continue
    if not span_rows:
        return SpanWorkProfile(
            name=name, start_pc=start_pc, end_pc=end_pc, confidence='exact_bb' if disabled_issues else 'empty',
            instruction_count=disabled_issues, unit_work=dict(unit_work), collective_work={}, collective_size=1,
            memory_bytes={}, critical_path_cycles=0.0, opex_stall_sum=0,
            sync_opcodes={}, opcode_summary=dict(opcode_summary),
            notes=() if disabled_issues else ('no enabled instructions inside PC range',), latency_basis=lat_sig,
        )
    else:
        pass

    collective_work: dict[str, float] = defaultdict(float)
    memory_bytes: dict[str, int] = defaultdict(int)
    sync_opcodes: Counter[str] = Counter()
    unmodeled_opcodes: Counter[str] = Counter()
    collective_size = 1
    pending_async_wgmma = False
    has_wgmma_drain = False
    open_copies = committed_copies = copies_crossed_control_flow = False
    pending_tma = False
    has_internal_cf = False
    predicated_compute_or_mem = 0
    opex_stall_sum = 0

    # Forward dependency DAG over scalar registers, scoreboards (0..5), and pipelined WGMMA groups.
    reg_ready: dict[str, tuple[Ready, ...]] = {}
    sb_ready: dict[int, tuple[Ready, ...]] = {}
    wgmma_open_done: tuple[Ready, ...] = ()
    wgmma_open_regs: set[str] = set()
    wgmma_committed: deque[tuple[tuple[Ready, ...], frozenset[str]]] = deque()
    wgmma_pipe_next_issue: Ready | None = None
    issues: list[float] = []
    predecessors: list[Predecessor] = []
    current_issue = -1.0

    for index, row in enumerate(span_rows):
        op = kernel.by_pc[row.pc]
        control = op.control
        opex_stall_sum += control.stall
        effect = op.effect
        family = row.opcode.split('.')[0]
        copies_crossed_control_flow |= (open_copies or committed_copies) and breaks_copy_sequence(row.opcode)

        if row.flow in ('branch', 'call_rel', 'ret_rel', 'exit'):
            has_internal_cf = True
        else:
            pass

        if row.predicate is not None and (
            effect.unit is not None or effect.unbilled_data or effect.unmodeled_opcode is not None
            or op.tma is not None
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
        candidates: list[tuple[Ready, DependencyEdgeKind]] = [
            (Ready(current_issue + 1.0, index - 1, 'issue_spacing', 'issue_spacing'), 'issue_order')
        ]
        is_wgmma_op = effect.async_kind == 'wgmma'
        reads = row.reads - row.writes if is_wgmma_op else row.reads
        candidates.extend((ready, 'reg_ready') for reg in reads - ZERO_REGISTERS for ready in reg_ready.get(reg, ()))
        if is_wgmma_op and wgmma_pipe_next_issue is not None:
            candidates.append((wgmma_pipe_next_issue, 'wgmma_pipe'))
        else:
            pass
        for slot in range(6):
            if control.wait_mask & (1 << slot):
                candidates.extend((ready, 'scoreboard_wait') for ready in sb_ready.get(slot, ()))
            else:
                continue

        action = op.sync_actions[0] if op.sync_actions else None
        commits_wgmma = (action is not None and action.scope == 'warpgroup'
                         and action.kind == 'commit' and row.predicate is None)
        if action is not None and action.kind == 'wait_group' and action.scope == 'warpgroup':
            keep_groups = action.keep_groups
            while row.predicate is None and keep_groups is not None and len(wgmma_committed) > keep_groups:
                done_grp, grp_regs = wgmma_committed.popleft()
                candidates.extend((ready, 'wgmma_wait_group') for ready in done_grp)
                for reg in grp_regs:
                    reg_ready[reg] = latest_ready(reg_ready.get(reg, ()), done_grp)
            if keep_groups == 0 and not any(r.cycle > 0 for r in wgmma_open_done) and row.predicate is None:
                pending_async_wgmma = False
                has_wgmma_drain = True
            else:
                pass
        elif action is not None and action.scope == 'warp' and row.predicate is None:
            if action.kind == 'commit':
                committed_copies |= open_copies
                open_copies = False
            elif action.kind == 'wait_group' and action.keep_groups == 0:
                committed_copies = False
            else:
                pass
        else:
            pass

        current_issue = max(ready.cycle for ready, _ in candidates)
        tied = [(ready, kind) for ready, kind in candidates if current_issue - ready.cycle <= TIE_TOLERANCE]
        # At a common issue time, the earlier producer gives the longer edge.
        # For the same producer prefer an explicit wait over an inferred RAW.
        primary, edge_kind = min(tied, key=lambda pair: (
            pair[1] == 'issue_order', pair[0].producer, pair[1] != 'scoreboard_wait', pair[1], pair[0].source
        ))
        predecessors.append(Predecessor(primary, edge_kind, len({r.producer for r, _ in tied}) - 1))
        issues.append(current_issue)
        done = Ready(current_issue + effect.raw_latency, index, producer_latency_kind(effect), effect.latency_source)
        if is_wgmma_op:
            pending_async_wgmma = True
            # Next pipelined WGMMA can issue after the collective service interval (or 1 cycle if unmodeled).
            if effect.unit == 'tensor_core' and effect.work > 0.0:
                tc = spec.units['tensor_core']
                width = effect.collective_size if tc.scope == 'subcore' else 1
                lat_sig['rate:tensor_core_effective'] = round(tc.rate_per_cycle * width, 3)
                pipe_step = spec.service_cycles('tensor_core', effect.work, collective_subcores=effect.collective_size)
                wgmma_pipe_next_issue = Ready(current_issue + pipe_step, index, 'wgmma_service', 'unit:tensor_core:service')
            else:
                wgmma_pipe_next_issue = Ready(current_issue + 1.0, index, 'unmodeled', 'unmodeled')
            wgmma_open_done = latest_ready(wgmma_open_done, (done,))
            wgmma_open_regs.update(r for r in row.writes if r not in ZERO_REGISTERS)
            if commits_wgmma:
                wgmma_committed.append((wgmma_open_done, frozenset(wgmma_open_regs)))
                wgmma_open_done = ()
                wgmma_open_regs.clear()
            else:
                pass
        else:
            if effect.unit == 'tma':
                pending_tma = True
            elif effect.async_kind == 'mem':
                open_copies = True
            elif commits_wgmma and any(r.cycle > 0 for r in wgmma_open_done):
                wgmma_committed.append((wgmma_open_done, frozenset(wgmma_open_regs)))
                wgmma_open_done = ()
                wgmma_open_regs.clear()
            else:
                pass
            for reg in row.writes:
                if reg not in ZERO_REGISTERS:
                    reg_ready[reg] = latest_ready(reg_ready.get(reg, ()), (done,))
                else:
                    continue

        if control.write_barrier < 6:
            sb_ready[control.write_barrier] = latest_ready(sb_ready.get(control.write_barrier, ()), (done,))
        else:
            pass
        if control.read_barrier < 6:
            # The existing read-hold estimate models source capture, independently of result latency.
            capture = Ready(current_issue + 4.0, index, 'variable_proxy', 'scoreboard:read_hold')
            sb_ready[control.read_barrier] = latest_ready(sb_ready.get(control.read_barrier, ()), (capture,))
        else:
            pass

    transfers = [transfer for row in span_rows if (transfer := kernel.by_pc[row.pc].tma) is not None]
    tma_pcs = {transfer.pc for transfer in transfers}
    # A cold path may declare receiver bytes outside the lexical range.
    other_budgets = set(kernel.budget_pcs) - tma_pcs if kernel.multicast_masks else set()
    exactly_once, untracked = span_tma_path_facts(kernel.instructions, kernel.successors, start_pc, end_pc,
                                                  tma_pcs, other_budgets)
    tma_ops = tuple(replace(transfer, path_required=transfer.path_required and transfer.pc in exactly_once)
                    for transfer in transfers)
    checks = [row for row in span_rows if row.opcode.startswith('SYNCS.PHASECHK.')]
    mbarrier_phase = None
    if checks and all(row.opcode.startswith('SYNCS.PHASECHK.')
                      or row.opcode.partition('.')[0] in ('BRA', 'NOP', 'YIELD', 'NANOSLEEP', 'ISETP')
                      for row in span_rows):
        # A retry takes an in-span backedge OR jumps to a bounded out-of-line cold retry loop returning to end_pc.
        succ_all = kernel.successors or control_flow(kernel.instructions)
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
            elif is_cold_mbarrier_retry(row.target, start_pc, end_pc, kernel.by_pc, succ_all):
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
    confidence: ProfileConfidence
    if unmodeled_opcodes:
        confidence = 'unmodeled_op'
        notes.append(f'unmodeled opcode(s): {", ".join(sorted(unmodeled_opcodes))}')
    elif copies_crossed_control_flow:
        confidence = 'async_unbounded'
        notes.append('outstanding async copies cross control flow; a straight-line drain cannot be established')
    elif pending_async_wgmma or open_copies or committed_copies or pending_tma:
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
    elif wgmma_committed and not any(r.cycle > 0 for r in wgmma_open_done):
        collective_completion['tensor_core'] = 'committed'
    else:
        pass

    return SpanWorkProfile(
        name=name,
        start_pc=start_pc,
        end_pc=end_pc,
        confidence=confidence,
        instruction_count=len(span_rows) + disabled_issues,
        unit_work=dict(unit_work),
        collective_work=dict(collective_work),
        collective_size=collective_size,
        memory_bytes=dict(memory_bytes),
        critical_path_cycles=current_issue + 1.0,
        dependency_witness=dependency_witness(span_rows, issues, predecessors),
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
