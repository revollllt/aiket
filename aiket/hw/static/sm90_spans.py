"""SM90 dependency bounds and per-span TMA completion proofs."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence, Set
from dataclasses import replace

from ...flow import control_flow
from ...isa import Instruction
from ..machine import MachineSpec
from ..profiles import CollectiveCompletion, ProfileConfidence, SpanWorkProfile
from .cfg import span_tma_path_facts
from .pc import CompiledKernel, PcOp
from .sm90 import profile_kernel
from .sm90_tma import TmaKernelAnalysis

# These families clear the ordinary asynchronous-memory estimate. TMA is tracked independently.
MEM_WAIT_FAMILIES = frozenset({
    'BAR', 'BSYNC', 'WARPSYNC', 'SYNCS', 'DEPBAR', 'LDGDEPBAR',
    'MEMBAR', 'FENCE', 'UCGABAR_WAIT', 'ACQBULK',
})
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
        span_rows = [row for row in kernel.instructions if start_pc <= row.pc < end_pc]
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
        op = kernel.by_pc[row.pc]
        control = op.control
        opex_stall_sum += control.stall
        effect = op.effect
        family = row.opcode.split('.')[0]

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

        action = op.sync_actions[0] if op.sync_actions else None
        if action is not None and action.kind == 'wait_group':
            keep_groups = action.keep_groups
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
            if row.predicate is None and action is not None and action.kind == 'commit':
                wgmma_committed.append((wgmma_open_done, frozenset(wgmma_open_regs)))
                wgmma_open_done = 0.0
                wgmma_open_regs.clear()
            else:
                pass
        else:
            if effect.unit == 'tma':
                pending_tma = True
            elif effect.async_kind == 'mem':
                pending_async_mem = True
            elif action is not None and action.kind == 'commit' and row.predicate is None and wgmma_open_done > 0.0:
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
