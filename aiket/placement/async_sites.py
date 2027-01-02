"""Resolve SM90 asynchronous instruction boundaries on the original SASS CFG."""
from __future__ import annotations

import re

from ..isa import PredicateInstruction
from ..isa.arch import SM90
from ..isa.common import DISABLED_GUARDS
from ..isa.opcodes import ASYNC_TENSOR_FAMILIES, PHASE_CHECK_OPCODES
from ..isa.sm90 import WARPGROUP_WAIT, WGMMA_COMMIT, wgmma_keep
from ..isa.wgmma import wgmma_wait as wgmma_wait, wgmma_work as wgmma_work
from ..isa.lineinfo import SourceRow, pick_caller_frame
from ..isa.operands import decode_register_instruction


def successful_wait_with_retry_pcs(
    check: SourceRow, rows: list[SourceRow], instructions: list[PredicateInstruction],
    predecessors: dict[int, set[int]], convergence: set[int],
) -> tuple[int, int, int, int, frozenset[int]] | None:
    """Prove the success edge, closed retry path, and all retry PCs for a uniform barrier wait."""
    match = re.fullmatch(r'(P[0-6]),\s*\[UR(\d+)([+-]0x[\da-fA-F]+)?\],\s*(R\d+|RZ)', check.operands)
    if not match or check.predicate or check.pc in convergence or int(match[2]) > SM90.max_encodable_ur:
        return None
    pred, base, displacement, phase = match.groups()
    offset = int(displacement or '0', 0)
    # A failed check must retry the same address and phase. Track the common
    # out-of-line form that copies the uniform address to a lane register.
    protected = {pred, f'UR{base}', phase}
    pc = check.pc + 16
    while pc in predecessors and predecessors[pc] == {pc - 16} and pc not in convergence:
        op = instructions[pc // 16]
        if op.opcode == 'BRA' and op.predicate in (pred, '!' + pred) and op.target is not None:
            success, retry = (op.target, pc + 16) if op.predicate == pred else (pc + 16, op.target)
            break
        if op.flow != 'fallthrough' or op.opcode.partition('.')[0] not in {
                'NOP', 'UIADD3', 'ULEA', 'R2UR', 'ULOP3', 'USHF', 'UMOV', 'MOV', 'IADD3', 'IMAD'}:
            return None
        if protected & decode_register_instruction(pc, op.word, op.text).writes:
            return None
        pc += 16
    else:
        return None
    if (success in convergence or success == retry or success not in predecessors
            or retry not in predecessors or success == 0):
        return None
    back = instructions[retry // 16]
    if (back.opcode == 'BRA' and back.predicate is None and back.target == check.pc
            and predecessors[retry] == {pc} and retry not in convergence):
        latch: int | None = retry
    else:
        latch = pc if retry == check.pc else None
    if latch is not None:
        # Instrument the unique preheader instead of recording every poll.
        start = check.pc - 16
        if (start < 0 or predecessors[check.pc] != {start, latch} or predecessors[success] != {pc}
                or start in convergence or instructions[start // 16].flow != 'fallthrough'
                or rows[start // 16].opcode not in ('NOP', 'MOV', 'IMAD', 'IADD3', 'SHF.L.U32')):
            return None
        return start, success, int(base), offset, frozenset({latch})

    # Hot success jumps over an optional second check to the same return.
    entering = {pc}
    retry_pcs: set[int] = set()
    if (retry not in convergence and rows[retry // 16].opcode in PHASE_CHECK_OPCODES
            and rows[retry // 16].operands == check.operands):
        branch = instructions[retry // 16 + 1] if retry + 16 in predecessors else None
        if (branch and branch.opcode == 'BRA' and branch.predicate == '!' + pred and
                branch.pc + 16 == success and predecessors[retry] == {pc} and
                predecessors[branch.pc] == {retry} and not rows[retry // 16].predicate and
                branch.target is not None and branch.target != retry):
            entering.add(branch.pc)
            retry_pcs.update((retry, branch.pc))
            pc, retry = branch.pc, branch.target
    cursor = retry
    alias = ''
    retry_poll: int | None = None
    polled = False
    while cursor in predecessors and cursor not in convergence:
        retry_pcs.add(cursor)
        row = rows[cursor // 16]
        op = instructions[cursor // 16]
        if cursor != retry and predecessors[cursor] != {cursor - 16}:
            # When the compiler hoists `MOV/IMAD alias, URbase` out of the spin
            # loop, the back-edge targets `retry + 16` instead of `retry`.
            if not (alias and retry_poll is None and cursor == retry + 16 and (cursor - 16) in predecessors[cursor] and len(predecessors[cursor]) == 2):
                return None
            retry_poll = cursor
        if cursor == retry and not op.predicate and row.opcode in ('IMAD.U32', 'MOV'):
            pattern = rf'(R\d+), RZ, RZ, UR{base}' if row.opcode == 'IMAD.U32' else rf'(R\d+), UR{base}'
            copy = re.fullmatch(pattern, row.operands)
            if not copy or copy[1] == phase:
                return None
            alias = copy[1]
        elif row.opcode in PHASE_CHECK_OPCODES and op.predicate in ((None, '!' + pred) if polled else (None,)):
            address = check.operands.replace(f'[UR{base}', f'[{alias}+URZ') if alias else check.operands
            if row.operands != address:
                return None
            polled = True
        elif row.opcode == 'NANOSLEEP.SYNCS' and op.predicate in (None, '!' + pred):
            cursor += 16
            continue
        elif (polled and row.opcode == 'BRA' and op.predicate == '!' + pred
              and op.target is not None and op.target in (retry, retry_poll)):
            if op.target == retry:
                if retry_poll is not None or predecessors[retry] != {pc, cursor}:
                    return None
            elif predecessors[retry] != {pc} or predecessors[op.target] != {retry, cursor}:
                return None
            exit_pc = cursor + 16
            if exit_pc == success:
                entering.add(cursor)
            elif (exit_pc in predecessors and predecessors[exit_pc] == {cursor}
                  and instructions[exit_pc // 16].opcode == 'BRA' and not instructions[exit_pc // 16].predicate
                  and instructions[exit_pc // 16].target == success):
                entering.add(exit_pc)
                retry_pcs.add(exit_pc)
            else:
                return None
            if predecessors[success] != entering:
                return None
            return check.pc, success, int(base), offset, frozenset(retry_pcs)
        else:
            return None
        cursor += 16
    return None


def successful_wait(check: SourceRow, rows: list[SourceRow], instructions: list[PredicateInstruction],
                    predecessors: dict[int, set[int]], convergence: set[int]) -> tuple[int, int, int, int] | None:
    """Prove the success edge and the closed retry path for a uniform barrier address."""
    proven = successful_wait_with_retry_pcs(check, rows, instructions, predecessors, convergence)
    return None if proven is None else proven[:4]


def discover_async_sites(rows: list[SourceRow], instructions: list[PredicateInstruction],
                         predecessors: dict[int, set[int]], convergence: set[int],
                         sites: list[dict[str, object]], budget: int, *, ranges_only: bool = False) -> dict[str, object]:
    """Emit complete sets of boundaries. Never infer participants from static warp numbers."""
    unknown: list[str] = []
    bindings: dict[str, object] = dict(version=1, unknown=unknown)

    def emit(pc: int, name: str, phase: str = 'mark', ur: int | None = None, offset: int = 0) -> int:
        sid = len(sites) + 1
        row = rows[pc // 16]
        chosen = (pick_caller_frame(row.frames) or row.frames[0]) if row.frames else None
        hint = '%s:%d' % chosen if chosen is not None else None
        sites.append(dict(site_id=sid, original_pc=pc, name=name, phase=phase, meaning=f'{name} {phase}',
                          has_payload=ur is not None, payload_ur=ur, payload_addend=offset,
                          auto_resolution=dict(family=name.split('_')[0], source_hint=hint,
                                               target_sass=row.text)))
        return sid

    first_mmas: list[int] = []
    open_group = False
    contiguous = True
    commits: list[int] = []
    waits: dict[int, int] = {}
    loads: list[tuple[int, int]] = []
    polls: list[tuple[int, int, int, int]] = []
    tensor_error = load_error = False
    # A copied barrier address can feed multiple loads in one straight-line
    # fill. Invalidate aliases at joins, writes and synchronization boundaries.
    aliases: dict[int, int] = {}
    issued: set[int] = set()
    has_load = any(op.opcode.startswith('UTMALDG.') for op in instructions)
    for op in instructions:
        pc = op.pc
        if pc not in predecessors or op.predicate in DISABLED_GUARDS:
            continue
        row = rows[pc // 16]
        family = row.opcode.partition('.')[0]
        tensor = family in ASYNC_TENSOR_FAMILIES
        boundary = predecessors[pc] != {pc - 16} or op.flow != 'fallthrough' or pc in convergence
        contiguous &= not (open_group and boundary)
        if tensor or row.opcode == WARPGROUP_WAIT:
            if (op.predicate or pc in convergence or pc + 16 in convergence
                    or predecessors.get(pc + 16) != {pc}):
                tensor_error = True
            elif family == 'WARPGROUP':
                keep = wgmma_keep(row.text)
                if keep is None:
                    tensor_error = True
                else:
                    waits[pc] = keep
            else:
                if not open_group:
                    first_mmas.append(pc)
                open_group = not WGMMA_COMMIT.search(row.text)
                contiguous &= 'gdesc[URZ]' not in row.text
                if not open_group:
                    commits.append(pc + 16)
            aliases.clear()
            issued.clear()
            continue
        if not has_load:
            continue
        if row.opcode in PHASE_CHECK_OPCODES:
            span = successful_wait(row, rows, instructions, predecessors, convergence)
            if span is not None:
                polls.append(span)
        if boundary:
            aliases.clear()
            issued.clear()
        if family == 'UTMALDG':
            operand = re.match(r'\[UR(\d+)\],', row.operands)
            if (not operand or op.predicate or pc in convergence or row.opcode not in ('UTMALDG.2D', 'UTMALDG.4D')
                    or int(operand[1]) + 1 > SM90.max_encodable_ur):
                load_error = True
                continue
            # SM90 UTMALDG operand 0 packs destination, mbarrier, then coordinates.
            barrier = int(operand[1]) + 1
            source = aliases.get(barrier, barrier)
            if source in issued:
                continue
            if ranges_only and (op.flow != 'fallthrough' or pc + 16 in convergence
                                or predecessors.get(pc + 16) != {pc}):
                load_error = True
                continue
            loads.append((pc, barrier))
            issued.add(source)
        elif row.opcode == 'UMOV' and not op.predicate and (copy := re.fullmatch(r'UR(\d+), UR(\d+)', row.operands)):
            dest, src = map(int, copy.groups())
            aliases[dest] = aliases.get(src, src)
        elif family not in ('NOP', 'SHF', 'IMAD', 'IADD3', 'MOV', 'FADD', 'FFMA'):
            aliases.clear()
            issued.clear()

    # Reserve complete histories. A post-commit mark can share a wait start,
    # but a measured commit interval always needs both of its own endpoints.
    remaining = budget - len(sites)
    if tensor_error or open_group or (bool(commits) != bool(waits)):
        unknown.append('WGMMA: incomplete or conditional commit/wait boundaries')
        commits.clear()
    elif commits:
        cost = 2 * len(commits) if ranges_only else len(commits) - len(set(commits) & waits.keys())
        cost += 2 * len(waits)
        if cost > remaining:
            unknown.append('WGMMA: probe budget exceeded')
            commits.clear()
        else:
            remaining -= cost
    if load_error or (loads and not polls):
        unknown.append('TMA: unsupported load or no proven successful wait')
        loads.clear()
    elif loads and (2 if ranges_only else 1) * len(loads) + 2 * len(polls) > remaining:
        unknown.append('TMA: probe budget exceeded')
        loads.clear()

    if ranges_only:
        # Bracket only the committing MMA or issuing TMA instruction. Its
        # fallthrough says nothing about hardware completion. Emit in PC order
        # so the previous end precedes the next start at a shared boundary.
        spans: list[tuple[int, int, str, int | None, int]] = []
        if commits:
            spans.extend((pc - 16, pc, f'wgmma_commit_issue_{i}', None, 0) for i, pc in enumerate(commits))
            spans.extend((pc, pc + 16, f'wgmma_wait_{i}', None, 0) for i, pc in enumerate(waits))
        if loads:
            spans.extend((pc, pc + 16, f'tma_issue_{i}', ur, 0) for i, (pc, ur) in enumerate(loads))
            spans.extend((start, end, f'tma_wait_{i}', ur, offset)
                         for i, (start, end, ur, offset) in enumerate(polls))
        starts: dict[int, int] = {}
        ends: dict[int, int] = {}
        for start, end, name, ur, offset in sorted(spans):
            starts[start] = emit(start, name, 'start', ur, offset)
            ends[start] = emit(end, name, 'end')
        if commits:
            bindings['wgmma'] = {
                'commits': [ends[pc - 16] for pc in commits],
                'waits': [{'begin': starts[pc], 'end': ends[pc], 'keep': keep} for pc, keep in waits.items()],
            }
        if loads:
            bindings['tma'] = {
                'issues': [starts[pc] for pc, _ in loads],
                'waits': [[starts[start], ends[start]] for start, _, _, _ in polls],
            }
        return bindings

    group: dict[str, object] = {}
    if commits:
        # Emit in execution order at shared PCs, including back-to-back
        # waits. A commit immediately before a wait uses its start site.
        entries: dict[int, int] = {}
        returns = []
        for i, (pc, keep) in enumerate(waits.items()):
            entries[pc] = emit(pc, f'wgmma_wait_{i}', 'start')
            end = emit(pc + 16, f'wgmma_wait_{i}', 'end')
            returns.append(dict(begin=entries[pc], end=end, keep=keep))
        commit_ids = [entries[pc] if pc in entries else emit(pc, f'wgmma_commit_{i}')
                      for i, pc in enumerate(commits)]
        group.update(commits=commit_ids, waits=returns)
        bindings['wgmma'] = group
    if loads:
        bindings['tma'] = dict(
            issues=[emit(pc, f'tma_issue_{i}', ur=ur) for i, (pc, ur) in enumerate(loads)],
            waits=[[emit(start, f'tma_wait_{i}', 'start', ur, offset), emit(end, f'tma_wait_{i}', 'end')]
                   for i, (start, end, ur, offset) in enumerate(polls)])
    if not group or not contiguous or len(sites) + len(first_mmas) > budget:
        return bindings
    group['starts'] = [emit(pc, f'wgmma_first_{i}') for i, pc in enumerate(first_mmas)]
    return bindings
