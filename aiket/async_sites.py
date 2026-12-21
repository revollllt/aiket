"""Resolve SM90 asynchronous instruction boundaries on the original SASS CFG."""
from __future__ import annotations

from collections.abc import Mapping
import re

from .isa import PredicateInstruction
from .isa.arch import SM90
from .isa.common import DISABLED_GUARDS, split_instruction_guard
from .isa.opcodes import ASYNC_TENSOR_FAMILIES, FALLTHROUGH_FAMILIES
from .isa.sm90 import HGMMA_F32, WARPGROUP_WAIT, WGMMA_COMMIT, commit_only, wgmma_keep
from .lineinfo import SourceRow
from .operands import decode_register_instruction

CHECKS = {'SYNCS.PHASECHK.TRANS64', 'SYNCS.PHASECHK.TRANS64.TRYWAIT'}


def wgmma_wait(instructions: Mapping[int, str], begin: int, end: int) -> int | None:
    """A confirming pair must bracket a single unconditional wait."""
    guard, text = split_instruction_guard(instructions.get(begin, ''))
    return wgmma_keep(text) if not guard and end == begin + 16 else None


def wgmma_work(instructions: Mapping[int, str], start: int, commit: int) -> dict[int, int]:
    """Dense BF16 FLOPs by original PC between the first MMA and post-commit markers."""
    work = {}
    for pc in range(start, commit, 16):
        guard, text = split_instruction_guard(instructions.get(pc, ''))
        opcode, _, args = text.partition(' ')
        family = opcode.partition('.')[0]
        if family not in FALLTHROUGH_FAMILIES or family in ('WARPSYNC', 'WARPGROUP'):
            return {}
        if family not in ASYNC_TENSOR_FAMILIES:
            if pc == start or pc + 16 == commit:
                return {}
            continue
        if guard or bool(WGMMA_COMMIT.search(text)) != (pc + 16 == commit):
            return {}
        if commit_only(opcode, [operand.strip() for operand in args.split(',')]):
            continue
        shape = HGMMA_F32.fullmatch(opcode)
        if not shape or not opcode.endswith('.BF16') or 'gdesc[URZ]' in args:
            return {}
        work[pc] = 2 * 64 * int(shape[1]) * 16
    return work


def successful_wait(check: SourceRow, rows: list[SourceRow], instructions: list[PredicateInstruction],
                    predecessors: dict[int, set[int]], convergence: set[int]) -> tuple[int, int, int, int] | None:
    """Prove the success edge and the closed retry path for a uniform barrier address."""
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
        latch = retry
    else:
        latch = pc if retry == check.pc else None
    if latch is not None:
        # Instrument the unique preheader instead of recording every poll.
        start = check.pc - 16
        if (start < 0 or predecessors[check.pc] != {start, latch} or predecessors[success] != {pc}
                or start in convergence or instructions[start // 16].flow != 'fallthrough'
                or rows[start // 16].opcode not in ('NOP', 'MOV', 'IMAD', 'IADD3', 'SHF.L.U32')):
            return None
        return start, success, int(base), offset

    # Hot success jumps over an optional second check to the same return.
    entering = {pc}
    if (retry not in convergence and rows[retry // 16].opcode in CHECKS
            and rows[retry // 16].operands == check.operands):
        branch = instructions[retry // 16 + 1] if retry + 16 in predecessors else None
        if (branch and branch.opcode == 'BRA' and branch.predicate == '!' + pred and
                branch.pc + 16 == success and predecessors[retry] == {pc} and
                predecessors[branch.pc] == {retry} and not rows[retry // 16].predicate and
                branch.target is not None and branch.target != retry):
            entering.add(branch.pc)
            pc, retry = branch.pc, branch.target
    cursor = retry
    alias = ''
    polled = False
    while cursor in predecessors and cursor not in convergence:
        row = rows[cursor // 16]
        op = instructions[cursor // 16]
        if cursor != retry and predecessors[cursor] != {cursor - 16}:
            return None
        if row.opcode == 'IMAD.U32' and cursor == retry and not op.predicate:
            copy = re.fullmatch(rf'(R\d+), RZ, RZ, UR{base}', row.operands)
            if not copy or copy[1] == phase:
                return None
            alias = copy[1]
        elif row.opcode in CHECKS and op.predicate in ((None, '!' + pred) if polled else (None,)):
            address = check.operands.replace(f'[UR{base}', f'[{alias}+URZ') if alias else check.operands
            if row.operands != address:
                return None
            polled = True
        elif row.opcode == 'NANOSLEEP.SYNCS' and op.predicate in (None, '!' + pred):
            cursor += 16
            continue
        elif polled and row.opcode == 'BRA' and op.predicate == '!' + pred and op.target == retry:
            if predecessors[retry] != {pc, cursor}:
                return None
            exit_pc = cursor + 16
            if exit_pc == success:
                entering.add(cursor)
            elif (exit_pc in predecessors and predecessors[exit_pc] == {cursor}
                  and instructions[exit_pc // 16].opcode == 'BRA' and not instructions[exit_pc // 16].predicate
                  and instructions[exit_pc // 16].target == success):
                entering.add(exit_pc)
            else:
                return None
            if predecessors[success] != entering:
                return None
            return check.pc, success, int(base), offset
        else:
            return None
        cursor += 16
    return None


def discover_async_sites(rows: list[SourceRow], instructions: list[PredicateInstruction],
                         predecessors: dict[int, set[int]], convergence: set[int],
                         sites: list[dict[str, object]], budget: int) -> dict[str, object]:
    """Emit complete sets of boundaries. Never infer participants from static warp numbers."""
    unknown: list[str] = []
    bindings: dict[str, object] = dict(version=1, unknown=unknown)

    def emit(pc: int, name: str, phase: str = 'mark', ur: int | None = None, offset: int = 0) -> int:
        sid = len(sites) + 1
        row = rows[pc // 16]
        hint = '%s:%d' % row.frames[-1] if row.frames else None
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
        if row.opcode in CHECKS:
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
            loads.append((pc, barrier))
            issued.add(source)
        elif row.opcode == 'UMOV' and not op.predicate and (copy := re.fullmatch(r'UR(\d+), UR(\d+)', row.operands)):
            dest, src = map(int, copy.groups())
            aliases[dest] = aliases.get(src, src)
        elif family not in ('NOP', 'SHF', 'IMAD', 'IADD3', 'MOV', 'FADD', 'FFMA'):
            aliases.clear()
            issued.clear()

    group: dict[str, object] = {}
    if tensor_error or open_group or (bool(commits) != bool(waits)):
        unknown.append('WGMMA: incomplete or conditional commit/wait boundaries')
    elif commits:
        if len(commits) + 2 * len(waits) - len(set(commits) & waits.keys()) > budget:
            unknown.append('WGMMA: probe budget exceeded')
        else:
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
    if load_error or (loads and not polls):
        unknown.append('TMA: unsupported load or no proven successful wait')
    elif loads:
        if len(sites) + len(loads) + 2 * len(polls) > budget:
            unknown.append('TMA: probe budget exceeded')
        else:
            bindings['tma'] = dict(
                issues=[emit(pc, f'tma_issue_{i}', ur=ur) for i, (pc, ur) in enumerate(loads)],
                waits=[[emit(start, f'tma_wait_{i}', 'start', ur, offset), emit(end, f'tma_wait_{i}', 'end')]
                       for i, (start, end, ur, offset) in enumerate(polls)])
    if not group or not contiguous or len(sites) + len(first_mmas) > budget:
        return bindings
    group['starts'] = [emit(pc, f'wgmma_first_{i}') for i, pc in enumerate(first_mmas)]
    return bindings
