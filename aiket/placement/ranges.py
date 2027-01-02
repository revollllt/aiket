"""Audit half-open PC ranges against the original instructions, including asynchronous waits."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict, cast

from ..isa.common import breaks_copy_sequence, copy_wait_groups
from ..isa.opcodes import ASYNC_OBSERVATION_FAMILIES, MMA_FAMILIES
from ..isa.lineinfo import SourceRow
from ..site_format import infer_phase_and_name

DISABLED_PREDICATES = ('@!PT', '@!UPT')


def sync_family(opcode: str, predicate: str | None = None) -> str | None:
    """Classify structural synchronization cuts, excluding async group commits."""
    if predicate in DISABLED_PREDICATES:
        return None
    if opcode.startswith(('DEPBAR', 'WARPGROUP.DEPBAR', 'ACQBULK', 'UCGABAR_WAIT')):
        return 'wait'
    if opcode.startswith(('BAR', 'SYNCS', 'MEMBAR', 'WARPSYNC', 'BSYNC', 'FENCE')):
        return 'bar'
    return None


class RangeAudit(TypedDict):
    name: str
    start_pc: int
    end_pc: int
    non_increasing: bool
    instruction_count: int
    opcode_counts: dict[str, int]
    warnings: list[str]


def audit_site_ranges(plan: dict[str, object], rows: Sequence[SourceRow]) -> None:
    """Pair sites in declaration order and audit the original SASS in [start_pc, end_pc)."""
    async_families = ASYNC_OBSERVATION_FAMILIES
    named_starts: defaultdict[str, deque[Mapping[str, object]]] = defaultdict(deque)
    push_stack: list[tuple[str, Mapping[str, object]]] = []
    audits: list[RangeAudit] = []
    warning_count = len(cast(Sequence[str], plan.get('warnings', ())))
    for site in cast(Sequence[Mapping[str, object]], plan['sites']):
        resolution = site.get('source_resolution')
        site_warnings = resolution.get('warnings', ()) if isinstance(resolution, Mapping) else ()
        warning_count += len(site_warnings)
        name, phase = infer_phase_and_name(site)
        pc = int(cast(int | str, site['original_pc']))
        if phase == 'start':
            named_starts[name].append(site)
            continue
        elif phase == 'push':
            push_stack.append((name, site))
            continue
        elif phase == 'end' and named_starts[name]:
            start_site = named_starts[name].popleft()
        elif phase == 'pop' and push_stack:
            name, start_site = push_stack.pop()
        else:
            continue

        start_pc = int(cast(int | str, start_site['original_pc']))
        requested_start = cast(int, start_site.get('requested_pc', start_pc))
        requested_end = cast(int, site.get('requested_pc', pc))
        if requested_start < requested_end and pc <= start_pc:
            raise ValueError(f'Window shift collapsed or inverted range {name}: '
                             f'[{requested_start:#x}, {requested_end:#x}) -> [{start_pc:#x}, {pc:#x})')
        start = start_site.get('source_resolution')
        warnings: list[str] = []
        if isinstance(start, Mapping) and isinstance(resolution, Mapping):
            path = start.get('resolved_file')
            lo, hi = start.get('matched_line'), resolution.get('matched_line')
            if path and path == resolution.get('resolved_file') and isinstance(lo, int) and isinstance(hi, int) and lo <= hi:
                for row in rows:
                    if not start_pc <= row.pc < pc or not sync_family(row.opcode, row.predicate):
                        continue
                    lines = [line for file, line in row.frames if file == path]
                    if not row.frames or any(lo <= line <= hi for line in lines):
                        continue
                    if not lines:
                        warnings.append(f'barrier_line_unresolved: {row.pc:#x} {row.opcode} attributed to '
                                        f'{row.frames[0][0]}, no frame in {path}')
                    else:
                        warnings.extend(
                            f'barrier_line_leak: {row.pc:#x} {row.opcode} at {Path(path).name}:L{line} outside L{lo}–L{hi}'
                            for line in lines
                        )
        opcodes: Counter[str] = Counter()
        last_opcode: str | None = None
        open_copies = committed_copies = copies_crossed_control_flow = False
        for row in rows:
            if not start_pc <= row.pc < pc or row.predicate in DISABLED_PREDICATES:
                continue
            last_opcode = row.opcode
            opcodes[row.opcode] += 1
            if row.opcode.partition('.')[0] == 'LDGSTS':
                open_copies = True
            elif breaks_copy_sequence(row.opcode):
                copies_crossed_control_flow |= open_copies or committed_copies
            elif row.predicate not in (None, '@PT', '@UPT'):
                continue
            elif row.opcode == 'LDGDEPBAR':
                committed_copies |= open_copies
                open_copies = False
            elif row.opcode == 'DEPBAR.LE' and copy_wait_groups(row.operands) == 0:
                committed_copies = False
        counts: Counter[str] = Counter()
        has_wait = False
        auto = start_site.get('auto_resolution')
        arithmetic_run = isinstance(auto, Mapping) and auto.get('family') == 'arith'
        for opcode, count in opcodes.items():
            family = opcode.partition('.')[0]
            if family == 'LDGDEPBAR':
                counts[family] += count
            elif sync_family(opcode):
                has_wait = True
                counts[opcode if family == 'WARPGROUP' else family] += count
            elif family == 'MUFU':
                counts['.'.join(opcode.split('.')[:2])] += count
            elif family in async_families or family in MMA_FAMILIES or family in ('LDSM', 'LDG', 'STG', 'LDS', 'STS'):
                counts[family] += count
            elif arithmetic_run:
                counts[opcode] += count
        if open_copies or committed_copies or copies_crossed_control_flow:
            warnings.append('Static range contains async copies without a proven group drain. '
                            'Timing may capture only issue latency, before the copies complete.')
        elif (async_families - {'LDGSTS'}).intersection(counts) and not has_wait:
            warnings.append('Static range contains async issue instructions with no synchronization or wait. '
                            'Timing may capture only issue latency, before the operations complete.')
        warnings += [
            'Static range ends on BAR.SYNC.DEFER_BLOCKING; actual barrier wait may occur at the next '
            'dependent instruction outside this range.'
        ] if last_opcode == 'BAR.SYNC.DEFER_BLOCKING' else []
        audits.append(RangeAudit(name=name, start_pc=start_pc, end_pc=pc, non_increasing=pc <= start_pc,
                                 instruction_count=opcodes.total(), opcode_counts=dict(counts), warnings=warnings))
        warning_count += len(warnings)
    plan['range_audits'] = audits
    plan['warning_count'] = warning_count


def format_loop_nest(loops: Sequence[Sequence[int]], *, limit: int = 2) -> str:
    """Format innermost enclosing loops concisely in hex so deeply nested unrolled kernels stay readable."""
    if not loops:
        return 'outside loop'
    tail = loops[-limit:] if len(loops) > limit else loops
    rendered = ', '.join(f'{int(h):#x}..{int(t):#x}' for h, t in tail)
    omitted = len(loops) - len(tail)
    return f'{rendered} (+{omitted} outer)' if omitted > 0 else rendered


def format_line_site_preview(plan: Mapping[str, object]) -> str:
    """Render a clear Source<->SASS placement preview for every resolved site."""
    kernel = str(plan.get('kernel', '<unknown>'))
    short_kernel = kernel if len(kernel) <= 74 else f'{kernel[:71]}...'
    sites_obj = plan.get('sites', [])
    if not isinstance(sites_obj, list):
        raise ValueError('Expected sites list in plan')
    lines: list[str] = [
        'AIKET Site Placement Preview (Source <-> SASS)',
        '=' * 78,
        f'Kernel : {short_kernel}   Sites : {len(sites_obj)}',
    ]
    if plan.get('resolution_mode') in ('auto_cta', 'auto_skeleton', 'auto_ranges', 'auto_async', 'auto_pcsamp'):
        detail = 'CTA lifetimes only (INIT + EXIT)' if not sites_obj else 'CTA lifetimes + SASS ranges'
        lines.append(f"Mode   : {plan['resolution_mode']} — {detail}")
    lines.extend(f'WARNING : {warning}' for warning in cast(Sequence[str], plan.get('warnings', ())))
    bindings = plan.get('async_bindings')
    if isinstance(bindings, Mapping):
        lines.extend(f'Async   : unknown — {reason}' for reason in bindings['unknown'])
    for index, site in enumerate(sites_obj, start=1):
        if not isinstance(site, Mapping):
            continue
        sid = site.get('site_id', index)
        name, phase = infer_phase_and_name(site)
        pc = int(cast(int | str, site['original_pc']))
        res = site.get('source_resolution')
        lines.append('')
        auto = site.get('auto_resolution')
        if isinstance(auto, Mapping):
            hint = Path(auto['source_hint']).name if auto['source_hint'] else 'no line info'
            bounds = auto.get('loop_bounds')
            if bounds is None:
                loop = 'async boundary'
            else:
                loop = f'{bounds[0]:#x}..{bounds[1]:#x}' if bounds else 'outside loop'
            lines.append(f'[{sid}] {name} {phase}  PC {pc:#06x}  ({loop}, {hint})')
            lines.append(f'    Before  : {auto["target_sass"]}')
        elif isinstance(res, Mapping):
            fname = str(res.get('file_name', '<unknown>'))
            req_line = res.get('requested_line')
            mat_line = res.get('matched_line')
            origin = str(res.get('origin', 'cli_line'))
            occ = res.get('occurrence', 1)
            tot = res.get('total_occurrences', 1)
            occ_note = f' (@{occ}/{tot})' if isinstance(tot, int) and tot > 1 else ''
            if req_line == mat_line:
                line_note = f'{fname}:{mat_line}'
            elif origin == 'source_macro':
                line_note = f'{fname}:macro L{req_line} -> L{mat_line}'
            else:
                line_note = f'{fname}:{req_line} -> {mat_line}'
            lines.append(f'[{sid}] {name} {phase}  ({line_note}{occ_note})')
            enc = res.get('enclosing_loops', [])
            loop_str = format_loop_nest(enc) if isinstance(enc, list) and enc else 'outside loop'
            lines.append(f'    PC      : {pc:#06x}  (loop: {loop_str})')
            prev_pc = res.get('prev_pc')
            prev_sass = res.get('prev_sass')
            prev_stack = res.get('prev_call_stack', [])
            if prev_pc is not None and isinstance(prev_sass, str):
                pstack_str = f'  [{" -> ".join(prev_stack)}]' if isinstance(prev_stack, list) and prev_stack else ''
                lines.append(f'    Prev    : /*{int(prev_pc):04x}*/ {prev_sass}{pstack_str}')
            tgt_sass = str(res.get('target_sass', ''))
            tgt_stack = res.get('target_call_stack', [])
            tstack_str = f'  [{" -> ".join(tgt_stack)}]' if isinstance(tgt_stack, list) and tgt_stack else ''
            lines.append(f'    At PC   : /*{pc:04x}*/ {tgt_sass}{tstack_str}  <-- probe inserted BEFORE this')
            snippet = res.get('source_snippet')
            if isinstance(snippet, str) and snippet:
                lines.append(f'    Source  : {mat_line} | {snippet}')
            payload_res = res.get('payload_resolution')
            if isinstance(payload_res, str) and payload_res:
                lines.append(f'    Payload : {payload_res}')
            lines.extend(f'    NOTE    : {note}' for note in res.get('notes', ()))
            warnings = res.get('warnings', [])
            if isinstance(warnings, list):
                for warn in warnings:
                    lines.append(f'    WARNING : {warn}')
        else:
            lines.append(f'[{sid}] {name} {phase}  ->  PC {pc:#06x}')
    audits = cast(Sequence[RangeAudit], plan.get('range_audits', ()))
    if audits:
        lines.extend(('', 'Static SASS ranges [start_pc, end_pc)'))
    else:
        return '\n'.join(lines)
    for audit in audits:
        counts = ' '.join(f'{opcode}={count}' for opcode, count in sorted(audit['opcode_counts'].items()))
        status = ' (non-increasing, empty)' if audit['non_increasing'] else ''
        lines.append(f"  {audit['name']} [{audit['start_pc']:#x}, {audit['end_pc']:#x}){status}  "
                     f"instructions={audit['instruction_count']}  {counts}".rstrip())
        lines.extend(f'    WARNING : {warning}' for warning in audit['warnings'])
    return '\n'.join(lines)
