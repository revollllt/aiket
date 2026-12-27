"""Read-only source-line to SASS semantic mapper (`aiket inspect`) for targeted probing."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set
import json
from operator import itemgetter
from pathlib import Path
import re
from typing import cast

from ..isa.common import split_instruction_guard
from ..isa.lineinfo import KernelImage, SourceRow, parse_source_rows, pc_pairs, pc_strings, pick_caller_frame
from ..isa.opcodes import (
    ASYNC_TENSOR_FAMILIES, ORDINARY_ATOMIC_FAMILIES, ORDINARY_CONTROL_FAMILIES,
    ORDINARY_MEM_LOAD_FAMILIES, ORDINARY_RED_FAMILIES, ORDINARY_STORE_FAMILIES,
    SYNC_TENSOR_FAMILIES, TMA_TRANSFER_FAMILIES,
)
from .sites import infer_phase_and_name

INSPECT_KINDS = ('wgmma', 'mma', 'tma', 'sfu', 'fp_math', 'reduce', 'sys_mem', 'memory', 'sync', 'control', 'int_addr')

_FP_MATH_FAMILIES = frozenset({
    'FFMA', 'FMUL', 'FADD', 'FMNMX', 'F2FP', 'F2F', 'F2I', 'I2F', 'I2FP', 'FRND',
    'HFMA2', 'HMUL2', 'HADD2', 'HMNMX2', 'DFMA', 'DMUL', 'DADD',
})
_REDUCE_FAMILIES = frozenset({'SHFL', 'REDUX', 'REDUXU', 'VOTE', 'VOTEU', 'MATCH'})
_SYNC_FAMILIES = frozenset({
    'BAR', 'SYNCS', 'DEPBAR', 'WARPGROUP', 'MEMBAR', 'WARPSYNC', 'FENCE',
    'ACQBULK', 'ARRIVES', 'LDGDEPBAR', 'UCGABAR_ARV', 'UCGABAR_WAIT',
})
_MEM_FAMILIES = (
    ORDINARY_MEM_LOAD_FAMILIES | ORDINARY_STORE_FAMILIES | ORDINARY_ATOMIC_FAMILIES
    | ORDINARY_RED_FAMILIES | {'LDGSTS', 'STAS'}
)
_SYNC_MMA_FAMILIES = SYNC_TENSOR_FAMILIES | {'DMMA', 'IMMA'}
_CONTROL_FAMILIES = ORDINARY_CONTROL_FAMILIES | {'CALL', 'RET', 'JMP', 'UBRA', 'BRXU', 'JMX', 'JMXU'}
_LINE_SPEC_RE = re.compile(r'^(.*):(\d+)$')


def classify_instruction_kind(opcode: str) -> str:
    """Classify a SASS mnemonic into one coarse semantic hardware bucket."""
    family = opcode.partition('.')[0]
    if family in ASYNC_TENSOR_FAMILIES:
        return 'wgmma'
    if family in _SYNC_MMA_FAMILIES:
        return 'mma'
    if family in TMA_TRANSFER_FAMILIES:
        return 'tma'
    if family == 'MUFU':
        return 'sfu'
    if family in _REDUCE_FAMILIES:
        return 'reduce'
    if family in _FP_MATH_FAMILIES:
        return 'fp_math'
    if family in _MEM_FAMILIES:
        if '.SYS' in opcode.upper():
            return 'sys_mem'
        return 'memory'
    if family in _SYNC_FAMILIES:
        return 'sync'
    if family in _CONTROL_FAMILIES:
        return 'control'
    return 'int_addr'


def _dominant_kind(counts: Mapping[str, int]) -> str:
    # Prefer semantic compute/memory/sync buckets over generic int/address plumbing.
    priority = ('wgmma', 'mma', 'tma', 'sfu', 'sys_mem', 'reduce', 'fp_math', 'memory', 'sync', 'control', 'int_addr')
    best_kind = 'int_addr'
    best_score = -1
    for kind in priority:
        c = counts.get(kind, 0)
        if c <= 0:
            continue
        weight = 3 if kind in ('wgmma', 'mma', 'tma', 'sfu', 'sys_mem') else 2 if kind in ('reduce', 'fp_math', 'memory', 'sync') else 1
        score = c * weight
        if score > best_score:
            best_score = score
            best_kind = kind
    return best_kind


def _load_pcsamp_by_pc(pcsamp_path: Path | None, expected_kernel: str | None) -> dict[int, tuple[int, str]]:
    if pcsamp_path is None or not pcsamp_path.is_file():
        return {}
    try:
        data = json.loads(pcsamp_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    recorded = data.get('kernel')
    if expected_kernel and recorded and recorded != expected_kernel:
        return {}
    out: dict[int, tuple[int, str]] = {}
    for entry in data.get('pcs', ()):
        if not isinstance(entry, Mapping):
            continue
        pc = entry.get('pc')
        stalled = entry.get('stalled_samples', 0)
        if not (isinstance(pc, int) and isinstance(stalled, int) and stalled > 0):
            continue
        dom = entry.get('dominant_reason')
        top_reason = str(dom) if isinstance(dom, str) and dom else ''
        if not top_reason:
            reasons = entry.get('reasons')
            if isinstance(reasons, Mapping) and reasons:
                top_reason = str(max(reasons.items(), key=lambda kv: int(kv[1]) if isinstance(kv[1], int) else 0)[0])
        prev_s, prev_r = out.get(pc, (0, ''))
        out[pc] = (prev_s + stalled, top_reason or prev_r)
    return out


def _rows_from_patched_report(report: Mapping[str, object]) -> list[SourceRow]:
    sass_tbl = report.get('sass')
    if not isinstance(sass_tbl, Mapping) or not isinstance(sass_tbl.get('instructions'), Mapping):
        return []
    lines_map: dict[int, tuple[str, int]] = {}
    callers_map: dict[int, tuple[str, int]] = {}
    # Prefer full paths so identical basenames never collide.
    files = sass_tbl.get('files')
    if (isinstance(files, Sequence) and not isinstance(files, (str, bytes))
            and isinstance(sass_tbl.get('file_lines'), Mapping)):
        for field, locations in (('file_lines', lines_map), ('caller_lines', callers_map)):
            for pc, (index, line) in pc_pairs(sass_tbl.get(field)):
                if 0 <= index < len(files):
                    locations[pc] = (str(files[index]), line)
    if not lines_map:
        for pc, location in pc_strings(sass_tbl.get('lines')):
            match = _LINE_SPEC_RE.match(location)
            if match:
                lines_map[pc] = (match[1], int(match[2]))
    rows: list[SourceRow] = []
    parsed_insns = sorted(pc_strings(sass_tbl.get('instructions')), key=itemgetter(0))
    for pc, text in parsed_insns:
        guard, body = split_instruction_guard(text)
        parts = body.split(None, 1)
        opcode = parts[0] if parts else ''
        operands = parts[1] if len(parts) > 1 else ''
        frame = lines_map.get(pc)
        caller = callers_map.get(pc)
        frames = () if frame is None else (frame,) if caller is None else (frame, caller)
        rows.append(SourceRow(pc, opcode, guard, operands, frames))
    return rows


def _site_coverage(report: Mapping[str, object] | None) -> Callable[[int], Set[str]]:
    """Pair sites in declaration order, then index half-open PC spans by their boundaries."""
    named_starts: defaultdict[str, deque[int]] = defaultdict(deque)
    push_stack: list[tuple[str, int]] = []
    changes: dict[int, Counter[str]] = defaultdict(Counter)
    points: dict[int, set[str]] = defaultdict(set)
    sites = report.get('sites', ()) if isinstance(report, Mapping) else ()
    for entry in cast(Sequence[Mapping[str, object]], sites):
        pc = entry.get('original_pc')
        if not isinstance(pc, int):
            continue
        name, phase = infer_phase_and_name(entry)
        if phase == 'end' and named_starts[name]:
            start = named_starts[name].popleft()
        elif phase == 'pop' and push_stack:
            name, start = push_stack.pop()
        else:
            if phase == 'start':
                named_starts[name].append(pc)
            elif phase == 'push':
                push_stack.append((name, pc))
            elif phase in ('mark', 'point', 'sync'):
                points[pc].add(name)
            continue
        if pc > start:
            changes[start][name] += 1
            changes[pc][name] -= 1

    # Overlapping instances of the same name stay active until the last one ends.
    boundaries = sorted(changes)
    active: Counter[str] = Counter()
    regions: list[frozenset[str]] = [frozenset()]
    for pc in boundaries:
        active += changes[pc]
        regions.append(frozenset(active))

    def spanning(pc: int) -> frozenset[str]:
        return regions[bisect_right(boundaries, pc)]

    if not points:
        return spanning
    for pc, names in points.items():
        names.update(spanning(pc))
    return lambda pc: points.get(pc) or spanning(pc)


_Instruction = tuple[SourceRow, str, Set[str]]
_PLUMBING = {'int_addr', 'control'}


def _sass_islands(rows: Iterable[_Instruction], uncovered_only: bool) -> Iterator[list[_Instruction]]:
    """Join like operations across at most two nearby address/control instructions."""
    arithmetic = {'sfu', 'fp_math', 'reduce'}
    island: list[_Instruction] = []
    gap: list[_Instruction] = []
    for item in sorted(rows, key=lambda entry: entry[0].pc):
        row, kind, coverage = item
        excluded = uncovered_only and coverage
        if island and not excluded:
            if kind in _PLUMBING:
                if len(gap) < 2 and row.pc - island[-1][0].pc <= 64:
                    gap.append(item)
                    continue
            else:
                first = island[0][1]
                previous = (gap or island)[-1][0].pc
                if row.pc - previous <= 64 and (kind == first or kind in arithmetic and first in arithmetic):
                    island.extend(gap)
                    gap.clear()
                    island.append(item)
                    continue
        if island:
            yield island
            island = []
            gap.clear()
        if not excluded and kind not in _PLUMBING:
            island.append(item)
    if island:
        yield island


def _source_blocks(lines: Mapping[tuple[str, int], list[_Instruction]], gap: int) -> Iterator[list[_Instruction]]:
    block: list[_Instruction] = []
    for (path, line), items in sorted(lines.items()):
        if block:
            previous_path, previous_line = block[-1][0].frames[0]
            if path != previous_path or line - previous_line > gap:
                yield block
                block = []
        block.extend(items)
    if block:
        yield block


def _caller(row: SourceRow) -> str | None:
    caller = pick_caller_frame(row.frames)
    if caller and Path(caller[0]).name != Path(row.frames[0][0]).name:
        return f'{Path(caller[0]).name}:{caller[1]}'
    return None


def inspect_rows(
    rows: Sequence[SourceRow],
    kernel: str,
    *,
    report: Mapping[str, object] | None = None,
    pcsamp_by_pc: Mapping[int, tuple[int, str]] | None = None,
    file_filter: str | None = None,
    kind_filter: set[str] | None = None,
    uncovered_only: bool = False,
    gap_lines: int = 3,
    top: int = 20,
    by_sass: bool = False,
) -> dict[str, object]:
    """Group SASS instructions by source file and contiguous line blocks with semantic summaries."""
    covering = _site_coverage(report)
    stalls_map = pcsamp_by_pc or {}

    lines: dict[tuple[str, int], list[_Instruction]] = defaultdict(list)
    kinds = [classify_instruction_kind(row.opcode) for row in rows]
    mapped_insns = 0
    for row, kind in zip(rows, kinds):
        if not row.frames or (file_filter and file_filter not in row.frames[0][0]):
            continue
        coverage = covering(row.pc)
        if uncovered_only and coverage:
            continue
        mapped_insns += 1
        if not by_sass:
            lines[row.frames[0]].append((row, kind, coverage))

    by_sass = by_sass or (mapped_insns == 0 and not file_filter)
    if by_sass:
        instructions = ((row, kind, covering(row.pc)) for row, kind in zip(rows, kinds))
        groups = _sass_islands(instructions, uncovered_only)
    else:
        groups = _source_blocks(lines, gap_lines)
    all_pcs = sorted(row.pc for row in rows)

    def next_pc(pc: int) -> int:
        index = bisect_right(all_pcs, pc)
        return all_pcs[index] if index < len(all_pcs) else pc

    blocks: list[dict[str, object]] = []
    for group in groups:
        counts: Counter[str] = Counter()
        sfu_ops: Counter[str] = Counter()
        op_counts: Counter[str] = Counter()
        reasons: Counter[str] = Counter()
        callers: Counter[str] = Counter()
        cov_set: set[str] = set()
        cov_count = stalls = 0
        pcs = []
        for row, kind, coverage in group:
            pcs.append(row.pc)
            counts[kind] += 1
            if kind == 'sfu':
                sfu_ops[row.opcode] += 1
            if by_sass:
                if kind not in _PLUMBING:
                    op_counts[row.opcode] += 1
            elif len(row.frames) > 1 and (caller := _caller(row)):
                callers[caller] += 1
            if coverage:
                cov_count += 1
                cov_set.update(coverage)
            if row.pc in stalls_map:
                samples, reason = stalls_map[row.pc]
                stalls += samples
                if reason:
                    reasons[reason] += samples
        dom = _dominant_kind(counts)
        if kind_filter and dom not in kind_filter and kind_filter.isdisjoint(counts):
            continue
        pcs.sort()
        lo_pc, hi_pc = pcs[0], pcs[-1]
        end_excl = next_pc(hi_pc)
        islands = 1
        if by_sass:
            file_path, short_file = None, '<sass>'
            lo_line = hi_line = 0
            slug = f'{dom}_{lo_pc:x}'
            flag = f'--range {slug}={lo_pc:#x}-{end_excl:#x}' if end_excl > lo_pc else f'--mark {slug}={lo_pc:#x}'
        else:
            file_path, lo_line = group[0][0].frames[0]
            hi_line = group[-1][0].frames[0][1]
            short_file = Path(file_path).name
            slug = f'{dom}_L{lo_line}'
            # Separate unrolled/inlined copies at gaps larger than four instructions.
            copies: list[list[int]] = []
            for pc in pcs:
                if not copies or pc - copies[-1][-1] > 64:
                    copies.append([])
                copies[-1].append(pc)
            islands = len(copies)
            if islands > 1:
                ranked = sorted(
                    ((sum(stalls_map.get(pc, (0, ''))[0] for pc in copy), len(copy),
                      copy[0], next_pc(copy[-1])) for copy in copies),
                    key=itemgetter(0, 1), reverse=True,
                )
            if lo_line != hi_line:
                flag = f'--range {slug}={short_file}:{lo_line}-{hi_line}'
            elif islands > 1 and ranked[0][3] > ranked[0][2]:
                flag = f'--range {slug}={ranked[0][2]:#x}-{ranked[0][3]:#x}'
            else:
                flag = f'--mark {slug}={short_file}:{lo_line}'
        block: dict[str, object] = dict(
            file=file_path, short_file=short_file, start_line=lo_line, end_line=hi_line,
            dominant_kind=dom, instruction_count=len(pcs), covered_instructions=cov_count,
            counts=dict(counts.most_common()), inlined_copies=islands, pc_span=[hex(lo_pc), hex(hi_pc)],
        )
        if by_sass:
            block.update(end_pc_exclusive=hex(end_excl), sample_opcodes=[op for op, _ in op_counts.most_common(3)])
        block.update(covered_by_sites=sorted(cov_set), pc_stalls=stalls,
                     top_stall_reason=reasons.most_common(1)[0][0] if reasons else None, suggested_flag=flag)
        if islands > 1:
            block['hot_copies'] = [dict(start_pc=hex(lo), end_pc=hex(hi), insns=size, stalls=count)
                                   for count, size, lo, hi in ranked[:3]]
        if callers:
            block['top_callers'] = [loc for loc, _ in callers.most_common(2)]
        if sfu_ops:
            block['sfu_opcodes'] = dict(sfu_ops.most_common())
        blocks.append(block)

    def _rank_key(b: Mapping[str, object]) -> tuple[int, int, int, int]:
        stalls_val = int(cast(int, b['pc_stalls']))
        uncovered = 0 if b['covered_by_sites'] else 1
        dom = str(b['dominant_kind'])
        priority = 2 if dom in ('sfu', 'wgmma', 'mma', 'tma', 'sys_mem', 'fp_math', 'reduce') else 1 if dom in ('memory', 'sync') else 0
        insns = int(cast(int, b['instruction_count']))
        return (stalls_val, uncovered, priority, insns)

    blocks.sort(key=_rank_key, reverse=True)
    return dict(
        version=1,
        kernel=kernel,
        grouping='sass_blocks' if by_sass else 'source_lines',
        total_instructions=len(rows),
        mapped_instructions=mapped_insns,
        instruction_mix=dict(Counter(kinds).most_common()),
        total_blocks=len(blocks),
        blocks=blocks[:top] if top > 0 else blocks,
    )


def inspect_target(
    target: Path,
    *,
    kernel: str | None = None,
    file_filter: str | None = None,
    kind_filter: set[str] | None = None,
    uncovered_only: bool = False,
    gap_lines: int = 3,
    top: int = 20,
    pcsamp_path: Path | None = None,
    by_sass: bool = False,
) -> dict[str, object]:
    """Inspect either a compiled .cubin or an AIKET capture directory."""
    rows, symbol, report, stalls = _inspect_input(target, kernel, pcsamp_path, hint=' to `aiket inspect U.cubin`')
    return inspect_rows(rows, symbol, report=report, pcsamp_by_pc=stalls, file_filter=file_filter,
                        kind_filter=kind_filter, uncovered_only=uncovered_only, gap_lines=gap_lines,
                        top=top, by_sass=by_sass)


def _inspect_input(
    target: Path, kernel: str | None, pcsamp_path: Path | None, *, hint: str = '',
) -> tuple[list[SourceRow], str, Mapping[str, object] | None, dict[int, tuple[int, str]]]:
    if target.is_dir():
        meta_path = target / 'patched.json'
        if not meta_path.is_file():
            raise ValueError(f'Capture directory missing patched.json: {target}')
        report = json.loads(meta_path.read_text())
        symbol = kernel or str(report.get('kernel', ''))
        rows = _rows_from_patched_report(report)
        pcsamp_path = pcsamp_path or target / 'pcsamp.json'
        if rows:
            return rows, symbol, report, _load_pcsamp_by_pc(pcsamp_path, symbol)
        cubin = target / 'original.cubin'
        if not cubin.is_file():
            raise ValueError(f'No embedded original SASS table or original.cubin found in {target}; '
                             f'pass the uninstrumented cubin directly{hint}')
        image = KernelImage(cubin, symbol or None)
    else:
        report = None
        image = KernelImage(target, kernel)
    rows = parse_source_rows(image.listing, image.symbol)
    return rows, image.symbol, report, _load_pcsamp_by_pc(pcsamp_path, image.symbol)


def format_inspect_table(result: Mapping[str, object]) -> str:
    """Render a compact, readable terminal table of source or SASS semantic blocks and suggested flags."""
    mix = cast(Mapping[str, int], result.get('instruction_mix', {}))
    mix_text = ', '.join(f'{k}={v}' for k, v in mix.items())
    grouping = str(result.get('grouping', 'source_lines'))
    block_label = 'SASS semantic blocks (no lineinfo / --by-sass)' if grouping == 'sass_blocks' else 'source blocks'
    lines = [
        f"AIKET Source-SASS Inspect: {result['kernel']}",
        f"Instructions: {result['total_instructions']} total, {result['mapped_instructions']} with lineinfo ({mix_text})",
        f"Showing {len(cast(Sequence[object], result['blocks']))} / {result['total_blocks']} {block_label}:",
        f"{'Location':<28} {'Kind':<9} {'Insns':>5} {'Copies':>6} {'Stalls':>7} {'Covered':<16} Suggested Flag",
        '-' * 112,
    ]
    for blk in cast(Sequence[Mapping[str, object]], result.get('blocks', ())):
        if blk.get('short_file') == '<sass>' and int(cast(int, blk.get('start_line', 0))) == 0:
            span = cast(Sequence[str], blk.get('pc_span', ('0x0', '0x0')))
            ops = cast(Sequence[str], blk.get('sample_opcodes', ()))
            op_hint = f' {ops[0]}' if ops else ''
            loc = f'{span[0]}-{span[1]}{op_hint}'
            if len(loc) > 27:
                loc = loc[:24] + '...'
        else:
            loc = f"{blk['short_file']}:{blk['start_line']}-{blk['end_line']}"
            if len(loc) > 27:
                loc = '...' + loc[-24:]
        cov = ','.join(cast(Sequence[str], blk.get('covered_by_sites', ()))) or '-'
        if len(cov) > 15:
            cov = cov[:12] + '...'
        stalls = int(cast(int, blk.get('pc_stalls', 0)))
        stall_txt = str(stalls) if stalls > 0 else '-'
        lines.append(
            f"{loc:<28} {str(blk['dominant_kind']):<9} {int(cast(int, blk['instruction_count'])):>5} "
            f"{int(cast(int, blk['inlined_copies'])):>6} {stall_txt:>7} {cov:<16} {blk['suggested_flag']}"
        )
    return '\n'.join(lines)


def parse_pc_range_spec(spec: str) -> tuple[int, int]:
    """Parse START-END hex/int PC range into (start_pc, end_pc)."""
    parts = spec.split('-', 1)
    if len(parts) != 2:
        raise ValueError(f'Expected START-END PC range, got {spec!r}')
    try:
        start_pc = int(parts[0].strip(), 0)
        end_pc = int(parts[1].strip(), 0)
    except ValueError as error:
        raise ValueError(f'Expected hex or decimal PCs in {spec!r}') from error
    if start_pc < 0 or end_pc < start_pc:
        raise ValueError(f'Invalid PC range {spec!r}: require 0 <= START <= END')
    return start_pc, end_pc


def inspect_pc_window(
    target: Path,
    *,
    pc_range: tuple[int, int] | None = None,
    around_pc: int | None = None,
    window: int = 20,
    kernel: str | None = None,
    pcsamp_path: Path | None = None,
) -> dict[str, object]:
    """Return SASS instructions, source lines, site coverage, and PC stalls for a PC window."""
    if (pc_range is None) == (around_pc is None):
        raise ValueError('Provide exactly one of --pc START-END or --around PC')
    if window < 0:
        raise ValueError('--window cannot be negative')
    rows, symbol, report, stalls_map = _inspect_input(target, kernel, pcsamp_path)
    covering = _site_coverage(report)
    ordered = sorted(rows, key=lambda r: r.pc)
    if pc_range is not None:
        lo_pc, hi_pc = pc_range
        selected = [r for r in ordered if lo_pc <= r.pc <= hi_pc]
    else:
        assert around_pc is not None
        pcs = [r.pc for r in ordered]
        if not pcs:
            selected = []
        else:
            nearest_idx = min(range(len(pcs)), key=lambda i: abs(pcs[i] - around_pc))
            lo_idx = max(0, nearest_idx - window)
            hi_idx = min(len(ordered), nearest_idx + window + 1)
            selected = ordered[lo_idx:hi_idx]
    insn_rows: list[dict[str, object]] = []
    for row in selected:
        cov = sorted(covering(row.pc))
        item: dict[str, object] = dict(
            pc=hex(row.pc),
            kind=classify_instruction_kind(row.opcode),
            sass=row.text,
        )
        if row.frames:
            leaf_file, leaf_line = row.frames[0]
            item['line'] = f'{Path(leaf_file).name}:{leaf_line}'
            if caller := _caller(row):
                item['caller'] = caller
        if cov:
            item['sites'] = cov
        if row.pc in stalls_map:
            s_cnt, s_reason = stalls_map[row.pc]
            item['pc_stalls'] = s_cnt
            item['stall_reason'] = s_reason
        insn_rows.append(item)
    return dict(
        version=1,
        kernel=symbol,
        count=len(insn_rows),
        pc_span=[insn_rows[0]['pc'], insn_rows[-1]['pc']] if insn_rows else [],
        instructions=insn_rows,
    )


def format_pc_window(result: Mapping[str, object]) -> str:
    rows = cast(Sequence[Mapping[str, object]], result.get('instructions', ()))
    span = cast(Sequence[str], result.get('pc_span', ()))
    span_txt = f'{span[0]}-{span[1]}' if len(span) == 2 else 'empty'
    lines = [
        f"AIKET SASS Window: {result.get('kernel')} ({span_txt}, {len(rows)} insns)",
        f"{'PC':<10} {'Kind':<9} {'Stalls':>7} {'Location':<24} {'SASS':<42} Sites",
        '-' * 108,
    ]
    for r in rows:
        loc = str(r.get('line', '-'))
        if len(loc) > 23:
            loc = loc[:20] + '...'
        stalls = r.get('pc_stalls')
        stall_txt = f"{stalls}" if isinstance(stalls, int) and stalls > 0 else '-'
        sites = ','.join(cast(Sequence[str], r.get('sites', ()))) or '-'
        lines.append(
            f"{str(r['pc']):<10} {str(r['kind']):<9} {stall_txt:>7} {loc:<24} {str(r['sass']):<42} {sites}"
        )
    return '\n'.join(lines)
