"""Read-only source-line to SASS semantic mapper (`aiket inspect`) for targeted probing."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import re
from typing import cast

from ..isa.common import split_instruction_guard
from ..isa.lineinfo import KernelImage, SourceRow, parse_source_rows, pick_caller_frame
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
    if not isinstance(sass_tbl, Mapping):
        return []
    raw_insns = sass_tbl.get('instructions')
    if not isinstance(raw_insns, Mapping):
        return []
    lines_map: dict[int, tuple[str, int]] = {}
    callers_map: dict[int, tuple[str, int]] = {}
    # Prefer full-path sass.files + sass.file_lines when available so identical basenames never collide.
    raw_files = sass_tbl.get('files')
    raw_file_lines = sass_tbl.get('file_lines')
    raw_caller_lines = sass_tbl.get('caller_lines')
    if (isinstance(raw_files, Sequence) and not isinstance(raw_files, (str, bytes))
            and isinstance(raw_file_lines, Mapping)):
        files = [str(p) for p in raw_files]
        for k, v in raw_file_lines.items():
            if not (isinstance(v, Sequence) and not isinstance(v, (str, bytes)) and len(v) == 2):
                continue
            try:
                pc = int(k, 0) if isinstance(k, str) else int(k)
                f_idx, line_no = int(v[0]), int(v[1])
            except (TypeError, ValueError):
                continue
            if 0 <= f_idx < len(files):
                lines_map[pc] = (files[f_idx], line_no)
        if isinstance(raw_caller_lines, Mapping):
            for k, v in raw_caller_lines.items():
                if not (isinstance(v, Sequence) and not isinstance(v, (str, bytes)) and len(v) == 2):
                    continue
                try:
                    pc = int(k, 0) if isinstance(k, str) else int(k)
                    c_idx, c_line = int(v[0]), int(v[1])
                except (TypeError, ValueError):
                    continue
                if 0 <= c_idx < len(files):
                    callers_map[pc] = (files[c_idx], c_line)
    if not lines_map:
        raw_lines = sass_tbl.get('lines')
        if isinstance(raw_lines, Mapping):
            for k, v in raw_lines.items():
                if not isinstance(v, str):
                    continue
                m = _LINE_SPEC_RE.match(v)
                if not m:
                    continue
                try:
                    pc = int(k, 0) if isinstance(k, str) else int(k)
                except (TypeError, ValueError):
                    continue
                lines_map[pc] = (m.group(1), int(m.group(2)))
    rows: list[SourceRow] = []
    parsed_insns: list[tuple[int, str]] = []
    for k, v in raw_insns.items():
        if not isinstance(v, str):
            continue
        try:
            pc = int(k, 0) if isinstance(k, str) else int(k)
        except (TypeError, ValueError):
            continue
        parsed_insns.append((pc, v))
    parsed_insns.sort(key=lambda item: item[0])
    for pc, text in parsed_insns:
        guard, body = split_instruction_guard(text)
        parts = body.split(None, 1)
        opcode = parts[0] if parts else ''
        operands = parts[1] if len(parts) > 1 else ''
        frame = lines_map.get(pc)
        caller = callers_map.get(pc)
        if frame is not None and caller is not None:
            frames_tuple: tuple[tuple[str, int], ...] = (frame, caller)
        elif frame is not None:
            frames_tuple = (frame,)
        else:
            frames_tuple = ()
        rows.append(SourceRow(pc, opcode, guard, operands, frames_tuple))
    return rows


def _site_coverage_spans(report: Mapping[str, object] | None) -> tuple[list[tuple[int, int, str]], dict[int, set[str]]]:
    """Pair start/end and push/pop sites in declaration order with half-open [start_pc, end_pc) spans."""
    if not isinstance(report, Mapping):
        return [], {}
    named_starts: defaultdict[str, deque[int]] = defaultdict(deque)
    push_stack: list[tuple[str, int]] = []
    half_open_spans: list[tuple[int, int, str]] = []
    point_marks: dict[int, set[str]] = defaultdict(set)
    for entry in cast(Sequence[Mapping[str, object]], report.get('sites', ())):
        pc = entry.get('original_pc')
        if not isinstance(pc, int):
            continue
        name, phase = infer_phase_and_name(entry)
        if phase == 'start':
            named_starts[name].append(pc)
        elif phase == 'push':
            push_stack.append((name, pc))
        elif phase == 'end' and named_starts[name]:
            start_pc = named_starts[name].popleft()
            if pc > start_pc:
                half_open_spans.append((start_pc, pc, name))
        elif phase == 'pop' and push_stack:
            push_name, start_pc = push_stack.pop()
            if pc > start_pc:
                half_open_spans.append((start_pc, pc, push_name))
        elif phase in ('mark', 'point', 'sync'):
            point_marks[pc].add(name)
    return half_open_spans, point_marks


def _pc_covering_sites(pc: int, half_open_spans: Sequence[tuple[int, int, str]],
                       point_marks: Mapping[int, set[str]]) -> set[str]:
    names = set(point_marks.get(pc, ()))
    for s_pc, e_pc, name in half_open_spans:
        if s_pc <= pc < e_pc:
            names.add(name)
    return names


def _inspect_sass_blocks(
    rows: Sequence[SourceRow],
    half_open_spans: Sequence[tuple[int, int, str]],
    point_marks: Mapping[int, set[str]],
    stalls_map: Mapping[int, tuple[int, str]],
    pc_next: Mapping[int, int],
    *,
    kind_filter: set[str] | None,
    uncovered_only: bool,
) -> list[dict[str, object]]:
    """Fallback grouping for stripped/no-lineinfo cubins: cluster contiguous semantic SASS islands."""
    ordered = sorted(rows, key=lambda r: r.pc)
    plumbing = frozenset({'int_addr', 'control'})
    raw_islands: list[list[tuple[SourceRow, str, set[str]]]] = []
    cur: list[tuple[SourceRow, str, set[str]]] = []
    plumbing_gap: list[tuple[SourceRow, str, set[str]]] = []

    def _flush() -> None:
        nonlocal cur, plumbing_gap
        if cur:
            raw_islands.append(cur)
        cur = []
        plumbing_gap = []

    for row in ordered:
        kind = classify_instruction_kind(row.opcode)
        cov = _pc_covering_sites(row.pc, half_open_spans, point_marks)
        if uncovered_only and cov:
            _flush()
            continue
        if kind in plumbing:
            if cur and len(plumbing_gap) < 2 and row.pc - cur[-1][0].pc <= 64:
                plumbing_gap.append((row, kind, cov))
            else:
                _flush()
            continue
        if cur:
            prev_pc = plumbing_gap[-1][0].pc if plumbing_gap else cur[-1][0].pc
            cur_kinds = {k for _, k, _ in cur if k not in plumbing}
            if row.pc - prev_pc <= 64 and (kind in cur_kinds or (kind in ('sfu', 'fp_math', 'reduce') and cur_kinds <= {'sfu', 'fp_math', 'reduce'})):
                cur.extend(plumbing_gap)
                plumbing_gap = []
                cur.append((row, kind, cov))
            else:
                _flush()
                cur = [(row, kind, cov)]
        else:
            cur = [(row, kind, cov)]
    _flush()

    blocks: list[dict[str, object]] = []
    for island in raw_islands:
        counts: Counter[str] = Counter()
        sfu_ops: Counter[str] = Counter()
        op_counts: Counter[str] = Counter()
        cov_count = 0
        cov_set: set[str] = set()
        stalls = 0
        reasons: Counter[str] = Counter()
        for row, kind, cov in island:
            counts[kind] += 1
            if kind not in plumbing:
                op_counts[row.opcode] += 1
            if kind == 'sfu':
                sfu_ops[row.opcode] += 1
            if cov:
                cov_count += 1
                cov_set.update(cov)
            if row.pc in stalls_map:
                s_cnt, s_reason = stalls_map[row.pc]
                stalls += s_cnt
                if s_reason:
                    reasons[s_reason] += s_cnt
        dom = _dominant_kind(counts)
        if kind_filter and dom not in kind_filter and not (kind_filter & set(counts)):
            continue
        lo_pc = island[0][0].pc
        hi_pc = island[-1][0].pc
        end_excl = pc_next.get(hi_pc, hi_pc)
        slug = f'{dom}_{lo_pc:x}'
        flag = f'--range {slug}={lo_pc:#x}-{end_excl:#x}' if end_excl > lo_pc else f'--mark {slug}={lo_pc:#x}'
        blk: dict[str, object] = dict(
            file=None,
            short_file='<sass>',
            start_line=0,
            end_line=0,
            dominant_kind=dom,
            instruction_count=len(island),
            covered_instructions=cov_count,
            counts=dict(counts.most_common()),
            inlined_copies=1,
            pc_span=[hex(lo_pc), hex(hi_pc)],
            end_pc_exclusive=hex(end_excl),
            sample_opcodes=[op for op, _ in op_counts.most_common(3)],
            covered_by_sites=sorted(cov_set),
            pc_stalls=stalls,
            top_stall_reason=reasons.most_common(1)[0][0] if reasons else None,
            suggested_flag=flag,
        )
        if sfu_ops:
            blk['sfu_opcodes'] = dict(sfu_ops.most_common())
        blocks.append(blk)
    return blocks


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
    half_open_spans, point_marks = _site_coverage_spans(report)
    stalls_map = pcsamp_by_pc or {}

    # Aggregate instructions per (file, line) and evaluate coverage per individual PC before grouping.
    line_pcs: dict[tuple[str, int], list[int]] = defaultdict(list)
    line_covered_pcs: dict[tuple[str, int], int] = defaultdict(int)
    line_cov_names: dict[tuple[str, int], set[str]] = defaultdict(set)
    line_kinds: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    line_sfu_ops: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    line_stalls: dict[tuple[str, int], int] = defaultdict(int)
    line_stall_reasons: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    line_callers: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    total_kinds: Counter[str] = Counter()
    mapped_insns = 0

    for row in rows:
        kind = classify_instruction_kind(row.opcode)
        total_kinds[kind] += 1
        if not row.frames:
            continue
        # Use the leaf frame (actual inlined operation like softmax.h:85 rather than top-level device_kernel.h wrapper).
        file_path, line_no = row.frames[0]
        if file_filter and file_filter not in file_path:
            continue
        cov = _pc_covering_sites(row.pc, half_open_spans, point_marks)
        if uncovered_only and cov:
            continue
        mapped_insns += 1
        key = (file_path, line_no)
        line_pcs[key].append(row.pc)
        if cov:
            line_covered_pcs[key] += 1
            line_cov_names[key].update(cov)
        line_kinds[key][kind] += 1
        if len(row.frames) > 1:
            c_frame = pick_caller_frame(row.frames)
            if c_frame is not None and Path(c_frame[0]).name != Path(file_path).name:
                line_callers[key][f'{Path(c_frame[0]).name}:{c_frame[1]}'] += 1
        if kind == 'sfu':
            line_sfu_ops[key][row.opcode] += 1
        if row.pc in stalls_map:
            s_cnt, s_reason = stalls_map[row.pc]
            line_stalls[key] += s_cnt
            if s_reason:
                line_stall_reasons[key][s_reason] += s_cnt

    # Merge nearby lines (within gap_lines) inside the same file into semantic blocks.
    by_file: dict[str, list[int]] = defaultdict(list)
    for file_path, line_no in line_pcs:
        by_file[file_path].append(line_no)

    all_kernel_pcs = sorted({row.pc for row in rows})
    pc_next: dict[int, int] = {
        all_kernel_pcs[i]: all_kernel_pcs[i + 1]
        for i in range(len(all_kernel_pcs) - 1)
    }

    blocks: list[dict[str, object]] = []
    for file_path, lines in sorted(by_file.items()):
        lines.sort()
        clusters: list[list[int]] = []
        for ln in lines:
            if not clusters or ln - clusters[-1][-1] > gap_lines:
                clusters.append([ln])
            else:
                clusters[-1].append(ln)
        short_file = Path(file_path).name
        for cluster in clusters:
            lo_line, hi_line = cluster[0], cluster[-1]
            counts: Counter[str] = Counter()
            sfu_ops: Counter[str] = Counter()
            pcs: list[int] = []
            cov_count = 0
            cov_set: set[str] = set()
            stalls = 0
            reasons: Counter[str] = Counter()
            callers: Counter[str] = Counter()
            for ln in cluster:
                k = (file_path, ln)
                counts.update(line_kinds[k])
                sfu_ops.update(line_sfu_ops[k])
                pcs.extend(line_pcs[k])
                cov_count += line_covered_pcs[k]
                cov_set.update(line_cov_names[k])
                stalls += line_stalls[k]
                reasons.update(line_stall_reasons[k])
                callers.update(line_callers[k])
            pcs.sort()
            # Group into contiguous PC islands (gap <= 64 B) so unrolled/inlined copies and their stall share are visible.
            island_groups: list[list[int]] = [[pcs[0]]]
            for cur_pc in pcs[1:]:
                if cur_pc - island_groups[-1][-1] > 64:
                    island_groups.append([cur_pc])
                else:
                    island_groups[-1].append(cur_pc)
            islands = len(island_groups)
            dom = _dominant_kind(counts)
            if kind_filter and dom not in kind_filter and not (kind_filter & set(counts)):
                continue
            cov_names = sorted(cov_set)
            slug = f'{dom}_L{lo_line}'
            ranked_islands = sorted(
                (
                    (
                        sum(stalls_map.get(pc, (0, ''))[0] for pc in grp),
                        len(grp),
                        grp[0],
                        pc_next.get(grp[-1], grp[-1]),
                    )
                    for grp in island_groups
                ),
                key=lambda item: (item[0], item[1]),
                reverse=True,
            )
            hot_copies = [
                dict(start_pc=hex(lo_p), end_pc=hex(hi_p), insns=cnt_p, stalls=st_p)
                for st_p, cnt_p, lo_p, hi_p in ranked_islands[:3]
            ]
            if lo_line != hi_line:
                range_arg = f'--range {slug}={short_file}:{lo_line}-{hi_line}'
            elif islands > 1 and ranked_islands[0][3] > ranked_islands[0][2]:
                range_arg = f'--range {slug}={ranked_islands[0][2]:#x}-{ranked_islands[0][3]:#x}'
            else:
                range_arg = f'--mark {slug}={short_file}:{lo_line}'
            block: dict[str, object] = dict(
                file=file_path,
                short_file=short_file,
                start_line=lo_line,
                end_line=hi_line,
                dominant_kind=dom,
                instruction_count=len(pcs),
                covered_instructions=cov_count,
                counts=dict(counts.most_common()),
                inlined_copies=islands,
                pc_span=[hex(pcs[0]), hex(pcs[-1])],
                covered_by_sites=cov_names,
                pc_stalls=stalls,
                top_stall_reason=reasons.most_common(1)[0][0] if reasons else None,
                suggested_flag=range_arg,
            )
            if islands > 1:
                block['hot_copies'] = hot_copies
            if callers:
                block['top_callers'] = [loc for loc, _ in callers.most_common(2)]
            if sfu_ops:
                block['sfu_opcodes'] = dict(sfu_ops.most_common())
            blocks.append(block)

    # Sort: highest PC stalls first, then uncovered high-value compute/sfu/tma/wgmma/sys_mem blocks by instruction count.
    grouping = 'source_lines'
    if by_sass or (mapped_insns == 0 and not file_filter):
        blocks = _inspect_sass_blocks(
            rows, half_open_spans, point_marks, stalls_map, pc_next,
            kind_filter=kind_filter, uncovered_only=uncovered_only,
        )
        grouping = 'sass_blocks'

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
        grouping=grouping,
        total_instructions=len(rows),
        mapped_instructions=mapped_insns,
        instruction_mix=dict(total_kinds.most_common()),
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
    if target.is_dir():
        meta_path = target / 'patched.json'
        if not meta_path.is_file():
            raise ValueError(f'Capture directory missing patched.json: {target}')
        report = json.loads(meta_path.read_text())
        symbol = kernel or str(report.get('kernel', ''))
        rows = _rows_from_patched_report(report)
        if not rows:
            orig_cubin = target / 'original.cubin'
            if not orig_cubin.is_file():
                raise ValueError(
                    f'No embedded original SASS table or original.cubin found in {target}; '
                    'pass the uninstrumented cubin directly to `aiket inspect U.cubin`'
                )
            image = KernelImage(orig_cubin, symbol or None)
            rows = parse_source_rows(image.listing, image.symbol)
            symbol = image.symbol
        effective_pcsamp = pcsamp_path if pcsamp_path is not None else (target / 'pcsamp.json')
        pcsamp_by_pc = _load_pcsamp_by_pc(effective_pcsamp, symbol)
        return inspect_rows(
            rows, symbol, report=report, pcsamp_by_pc=pcsamp_by_pc,
            file_filter=file_filter, kind_filter=kind_filter,
            uncovered_only=uncovered_only, gap_lines=gap_lines, top=top, by_sass=by_sass,
        )
    image = KernelImage(target, kernel)
    rows = parse_source_rows(image.listing, image.symbol)
    pcsamp_by_pc = _load_pcsamp_by_pc(pcsamp_path, image.symbol) if pcsamp_path is not None else None
    return inspect_rows(
        rows, image.symbol, pcsamp_by_pc=pcsamp_by_pc, file_filter=file_filter, kind_filter=kind_filter,
        uncovered_only=uncovered_only, gap_lines=gap_lines, top=top, by_sass=by_sass,
    )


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
    report: Mapping[str, object] | None = None
    if target.is_dir():
        meta_path = target / 'patched.json'
        if not meta_path.is_file():
            raise ValueError(f'Capture directory missing patched.json: {target}')
        report = json.loads(meta_path.read_text())
        symbol = kernel or str(report.get('kernel', ''))
        rows = _rows_from_patched_report(report)
        if not rows:
            orig_cubin = target / 'original.cubin'
            if not orig_cubin.is_file():
                raise ValueError(
                    f'No embedded original SASS table or original.cubin found in {target}; '
                    'pass the uninstrumented cubin directly'
                )
            image = KernelImage(orig_cubin, symbol or None)
            rows = parse_source_rows(image.listing, image.symbol)
            symbol = image.symbol
        effective_pcsamp = pcsamp_path if pcsamp_path is not None else (target / 'pcsamp.json')
    else:
        image = KernelImage(target, kernel)
        rows = parse_source_rows(image.listing, image.symbol)
        symbol = image.symbol
        effective_pcsamp = pcsamp_path
    stalls_map = _load_pcsamp_by_pc(effective_pcsamp, symbol)
    half_open_spans, point_marks = _site_coverage_spans(report)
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
        cov = sorted(_pc_covering_sites(row.pc, half_open_spans, point_marks))
        item: dict[str, object] = dict(
            pc=hex(row.pc),
            kind=classify_instruction_kind(row.opcode),
            sass=row.text,
        )
        if row.frames:
            leaf_file, leaf_line = row.frames[0]
            item['line'] = f'{Path(leaf_file).name}:{leaf_line}'
            if len(row.frames) > 1:
                caller = pick_caller_frame(row.frames)
                if caller is not None and Path(caller[0]).name != Path(leaf_file).name:
                    item['caller'] = f'{Path(caller[0]).name}:{caller[1]}'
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
