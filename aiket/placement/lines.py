"""Resolve explicit source lines and AIKET macro locations to original SASS boundaries."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import cast

from ..isa import branch_target, call_rel_target
from ..isa.common import breaks_copy_sequence
from ..isa.opcodes import (
    BRA_OPCODE, BRA_UNIFORM_PRED_OPCODE, CALL_REL_OPCODE, DIRECT_CONTROL_OPCODES, UNSUPPORTED_LINE_CONTROL_FAMILIES,
    opcode13,
)
from ..isa.lineinfo import KernelImage, SourceRow, parse_source_rows
from .markers import cuda_text, named_markers
from .payload import PayloadOverride, apply_payload_binding, parse_payload_override
from .ranges import (
    DISABLED_PREDICATES, RangeAudit as RangeAudit, audit_site_ranges,
    format_line_site_preview as format_line_site_preview, format_loop_nest, sync_family,
)

RANGE_SPEC_RE = re.compile(
    r'^([^=]+)=(?:(0x[0-9a-fA-F]+)-(0x[0-9a-fA-F]+)|(?:([^:]+):)?(\d+)(?:@(\d+))?-(\d+)(?:@(\d+))?)$'
)
POINT_SPEC_RE = re.compile(
    r'^([^=]+)=(?:(0x[0-9a-fA-F]+)|(?:([^:]+):)?(\d+)(?:@(\d+))?)(?:@(addr|reg=[^@\s]+))?$'
)
RUN_MERGE_GAP = 3  # Tolerate up to 3 interleaved instructions under -O3


@dataclass(frozen=True)
class LineRangeSpec:
    name: str
    file_hint: str | None
    start_line: int
    end_line: int
    start_occ: int = 1
    end_occ: int = 1
    origin: str = 'cli_line'  # 'cli_line' | 'source_macro'
    start_payload_expr: str | None = None
    end_payload_expr: str | None = None
    start_explicit_occ: bool = False
    end_explicit_occ: bool = False
    start_pc: int | None = None
    end_pc: int | None = None


@dataclass(frozen=True)
class LinePointSpec:
    name: str
    phase: str  # 'mark' | 'sync'
    file_hint: str | None
    line: int
    occ: int = 1
    origin: str = 'cli_line'  # 'cli_line' | 'source_macro'
    payload_expr: str | None = None
    explicit_occ: bool = False
    pc: int | None = None


def parse_range_spec(spec: str) -> LineRangeSpec:
    """Parse `name=[file.cu:]start[@occ]-end[@occ]` or `name=0xSTART-0xEND` into a LineRangeSpec."""
    match = RANGE_SPEC_RE.fullmatch(spec.strip())
    if match is None:
        raise ValueError(
            f'Invalid --range spec {spec!r}; expected NAME=[FILE:]START[-END] or NAME=0xSTART-0xEND '
            f'(e.g. softmax=kernel.cu:24-31, softmax=24-31, or softmax=0x6f80-0x7520)'
        )
    name = match.group(1).strip()
    start_hex, end_hex = match.group(2), match.group(3)
    if start_hex is not None and end_hex is not None:
        start_pc = int(start_hex, 16)
        end_pc = int(end_hex, 16)
        if not name or start_pc < 0 or end_pc <= start_pc or start_pc % 16 != 0 or end_pc % 16 != 0:
            raise ValueError(
                f'Invalid --range PC values in {spec!r}: require 16-byte aligned 0 <= start_pc < end_pc'
            )
        return LineRangeSpec(name, None, 0, 0, origin='cli_pc', start_pc=start_pc, end_pc=end_pc)
    file_hint = match.group(4).strip() if match.group(4) is not None else None
    start_line = int(match.group(5))
    start_occ = int(match.group(6)) if match.group(6) is not None else 1
    end_line = int(match.group(7))
    end_occ = int(match.group(8)) if match.group(8) is not None else 1
    if not name or start_line < 1 or end_line < start_line or start_occ < 1 or end_occ < 1:
        raise ValueError(f'Invalid --range values in {spec!r}: require 1 <= start <= end and occ >= 1')
    return LineRangeSpec(name, file_hint, start_line, end_line, start_occ, end_occ,
                         start_explicit_occ=match[6] is not None, end_explicit_occ=match[8] is not None)


def parse_point_spec(spec: str, phase: str) -> LinePointSpec:
    """Parse `name=[file.cu:]line[@occ][@addr|@reg=EXPR]` or `name=0xPC[@addr|@reg=EXPR]`."""
    if phase not in ('mark', 'sync'):
        raise ValueError(f'Unsupported point phase: {phase}')
    match = POINT_SPEC_RE.fullmatch(spec.strip())
    if match is None:
        raise ValueError(
            f'Invalid --{phase} spec {spec!r}; expected NAME=[FILE:]LINE[@OCC][@addr|@reg=EXPR] '
            f'or NAME=0xPC[@addr|@reg=EXPR] (e.g. iter_{phase}=kernel.cu:40 or ptr=0x2230@addr)'
        )
    name = match.group(1).strip()
    pc_hex = match.group(2)
    file_hint = match.group(3).strip() if match.group(3) is not None else None
    line_no = int(match.group(4)) if match.group(4) is not None else 0
    occ = int(match.group(5)) if match.group(5) is not None else 1
    payload_tag = match.group(6)
    payload_expr: str | None = None
    if payload_tag == 'addr':
        payload_expr = 'mem_addr'
    elif payload_tag is not None and payload_tag.startswith('reg='):
        payload_expr = payload_tag[4:]
    if payload_expr is not None and phase == 'sync':
        raise ValueError(f'--sync does not accept @addr/@reg payload suffix in {spec!r}')
    if pc_hex is not None:
        pc = int(pc_hex, 16)
        if not name or pc < 0 or pc % 16 != 0:
            raise ValueError(f'Invalid --{phase} PC in {spec!r}: require non-negative 16-byte aligned hex PC')
        return LinePointSpec(name, phase, None, 0, 1, origin='cli_pc', payload_expr=payload_expr, pc=pc)
    if not name or line_no < 1 or occ < 1:
        raise ValueError(f'Invalid --{phase} values in {spec!r}: require line >= 1 and occ >= 1')
    return LinePointSpec(name, phase, file_hint, line_no, occ, payload_expr=payload_expr,
                         explicit_occ=match[5] is not None)


def detect_natural_loops(rows: Sequence[SourceRow], text_bytes: bytes) -> list[tuple[int, int]]:
    """Detect simple backward-branch loops `(header_pc, backedge_pc)` from SASS words."""
    loops: list[tuple[int, int]] = []
    for row in rows:
        if row.predicate in DISABLED_PREDICATES or row.opcode.split('.')[0] != 'BRA':
            continue
        if row.pc + 16 > len(text_bytes):
            continue
        word = int.from_bytes(text_bytes[row.pc:row.pc + 16], 'little')
        # Filter by primary opcode. branch_target also validates the extension bit.
        if (word & 0xFFF) not in (BRA_OPCODE, BRA_UNIFORM_PRED_OPCODE & 0xFFF):
            continue
        target = branch_target(word, row.pc)
        if target <= row.pc:
            loops.append((target, row.pc))
    loops.sort()
    return loops


def frame_matches_file(full_path: str, file_hint: str) -> bool:
    norm_full = full_path.replace('\\', '/')
    norm_hint = file_hint.replace('\\', '/')
    if '/' in norm_hint:
        return norm_full == norm_hint or norm_full.endswith('/' + norm_hint)
    else:
        return Path(norm_full).name == norm_hint


def matching_indices(rows: Sequence[SourceRow], file_hint: str | None, line_no: int) -> tuple[list[int], str | None]:
    """Return row indices referencing `(file_hint, line_no)` and the resolved full file path."""
    matched: list[int] = []
    paths: set[str] = set()
    for index, row in enumerate(rows):
        for path, line in row.frames:
            if file_hint is not None and not frame_matches_file(path, file_hint):
                continue
            if line != line_no and file_hint is None:
                continue
            paths.add(path)
            if line == line_no and (not matched or matched[-1] != index):
                matched.append(index)
    if len(paths) > 1:
        raise ValueError(f'Line {line_no} matches multiple source files ({", ".join(sorted(paths))}). '
                         f'Qualify with the full path as FILE:{line_no}')
    resolved_file = next(iter(paths)) if matched else None
    return matched, resolved_file


def group_runs(indices: Sequence[int], rows: Sequence[SourceRow]) -> list[tuple[int, int]]:
    """Tolerate short interleavings, never a wait on a nonmatching line."""
    if not indices:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx - prev > RUN_MERGE_GAP + 1 or any(
                sync_family(row.opcode, row.predicate) for row in rows[prev + 1:idx]):
            runs.append((start, prev))
            start = idx
        prev = idx
    runs.append((start, prev))
    return runs


def nearby_line_hints(rows: Sequence[SourceRow], file_hint: str | None, requested: int) -> str:
    locations: defaultdict[tuple[str, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        for path, line in dict.fromkeys(row.frames):
            if file_hint is None or frame_matches_file(path, file_hint):
                locations[path, line].append(index)
    hints = []
    for path, line in sorted(locations, key=lambda key: (abs(key[1] - requested), key))[:8]:
        indices = locations[path, line]
        opcode = Counter(rows[i].opcode for i in indices).most_common(1)[0][0]
        regions = len(group_runs(indices, rows))
        insn_label = 'insn' if len(indices) == 1 else 'insns'
        region_label = 'region' if regions == 1 else 'regions'
        hints.append(f'{Path(path).name}:L{line}: {opcode} ({len(indices)} {insn_label}, {regions} {region_label})')
    return ', '.join(hints) or 'none'


def read_source_snippet(full_path: str | None, line_no: int) -> str | None:
    if full_path is None:
        return None
    path = Path(full_path)
    if not path.is_file():
        return None
    try:
        file_lines = path.read_text(errors='replace').splitlines()
    except OSError:
        return None
    if 1 <= line_no <= len(file_lines):
        return file_lines[line_no - 1].strip()
    else:
        return None


def enclosing_loops(pc: int, loops: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    return [(head, tail) for head, tail in loops if head <= pc <= tail]


def format_frames(frames: Sequence[tuple[str, int]]) -> list[str]:
    return [f'{Path(path).name}:{line_no}' for path, line_no in frames]


def control_targets(rows: Sequence[SourceRow], text_bytes: bytes) -> set[int] | None:
    """Collect possible side entries. Unknown targets preclude straight-line relocation."""
    targets: set[int] = set()
    for row in rows:
        if row.predicate in DISABLED_PREDICATES:
            continue
        family = row.opcode.partition('.')[0]
        if family in UNSUPPORTED_LINE_CONTROL_FAMILIES:
            return None
        if family not in {'BRA', 'BSSY', 'CALL'} and row.opcode != 'WARPSYNC.COLLECTIVE':
            continue
        word = int.from_bytes(text_bytes[row.pc:row.pc + 16], 'little')
        op = opcode13(word)
        if family == 'CALL' and op == CALL_REL_OPCODE:
            targets.add(call_rel_target(word, row.pc))
            targets.add(row.pc + 16)
        elif op in DIRECT_CONTROL_OPCODES:
            targets.add(branch_target(word, row.pc))
        else:
            return None
    return targets


def resolve_single_anchor(
    rows: Sequence[SourceRow],
    loops: Sequence[tuple[int, int]],
    *,
    name: str,
    phase: str,
    file_hint: str | None,
    requested_line: int,
    occ: int,
    explicit_occ: bool,
    targets: set[int] | None,
    start_pc: int | None = None,
    snap_bounds: tuple[int, int] | None = None,
    snap_direction: int = 1,
    origin: str = 'cli_line',
) -> dict[str, object]:
    """Resolve one source line anchor to a concrete SASS PC plus full diagnostic metadata."""
    matched_line = requested_line
    indices, resolved_file = matching_indices(rows, file_hint, requested_line)
    warnings: list[str] = []
    if not indices and snap_bounds is not None:
        lo, hi = snap_bounds
        if snap_direction > 0:
            candidates = list(range(requested_line + 1, hi + 1))
        elif snap_direction < 0:
            candidates = list(range(requested_line - 1, lo - 1, -1))
        else:
            # Bidirectional snap (for stripped point/sync macros): prefer next line, then previous.
            candidates = list(range(requested_line + 1, hi + 1)) + list(range(requested_line - 1, lo - 1, -1))
        fallback: tuple[list[int], str | None, int] | None = None
        for cand_line in candidates:
            cand_indices, cand_file = matching_indices(rows, file_hint, cand_line)
            if not cand_indices:
                continue
            if start_pc is not None and not explicit_occ:
                cand_runs = group_runs(cand_indices, rows)
                has_after = any(
                    rows[last if (rows[last].opcode.partition('.')[0] == 'EXIT' or last + 1 == len(rows)) else last + 1].pc > start_pc
                    for _, last in cand_runs
                )
                if not has_after:
                    if fallback is None:
                        fallback = (cand_indices, cand_file, cand_line)
                    continue
            indices = cand_indices
            resolved_file = cand_file
            matched_line = cand_line
            if origin != 'source_macro':
                warnings.append(
                    f'requested line {requested_line} has no SASS instructions; snapped to line {matched_line}'
                )
            break
        if not indices and fallback is not None:
            indices, resolved_file, matched_line = fallback
            if origin != 'source_macro':
                warnings.append(
                    f'requested line {requested_line} has no SASS instructions; snapped to line {matched_line}'
                )
    if not indices:
        nearby = nearby_line_hints(rows, file_hint, requested_line)
        hint_str = f'{file_hint}:' if file_hint is not None else ''
        raise ValueError(
            f'No SASS instructions found for {name} {phase} at {hint_str}{requested_line} '
            f'(nearby lines with -lineinfo: {nearby}; verify cubin was compiled with -lineinfo)'
        )
    runs = group_runs(indices, rows)
    if occ > len(runs):
        run_pcs = [f'{rows[r[0]].pc:#x}' for r in runs]
        raise ValueError(
            f'Requested occurrence @{occ} for {name} {phase} at line {matched_line}, '
            f'but only {len(runs)} region(s) exist ({run_pcs})'
        )
    notes: list[str] = []
    skipped: list[tuple[SourceRow, int]] = []
    first_pc = rows[runs[occ - 1][0]].pc
    if start_pc is None:
        target_idx = runs[occ - 1][0]
    else:
        for index, (_, last) in enumerate(runs, 1):
            at_exit = rows[last].opcode.partition('.')[0] == 'EXIT' or last + 1 == len(rows)
            target_idx = last if at_exit else last + 1
            selected = index == occ if explicit_occ else rows[target_idx].pc > start_pc
            if selected:
                occ = index
                if at_exit:
                    warnings.append('end line ends at kernel EXIT; probe placed immediately before EXIT')
                break
        else:
            raise ValueError(f'{name} end at line {matched_line} has no target after start PC {start_pc:#x}. '
                             'Check SASS placement or specify @OCC explicitly.')
    if len(runs) > 1:
        # A gap can contain more than one wait, including inline frames.
        gaps: dict[int, list[tuple[SourceRow, int]]] = {}
        for index, ((_, left), (right, _)) in enumerate(zip(runs, runs[1:]), 1):
            enclosing = enclosing_loops(rows[left].pc, loops)
            if enclosing != enclosing_loops(rows[right].pc, loops):
                continue
            gaps[index] = [
                (row, line) for row in rows[left + 1:right] if sync_family(row.opcode, row.predicate)
                and enclosing_loops(row.pc, loops) == enclosing
                for path, line in row.frames if path == resolved_file
            ]
        if explicit_occ:
            for barrier, line in gaps.get(occ, ()):
                if line < matched_line:
                    warnings.append(f'explicit @{occ} keeps a pre-barrier fragment before '
                                    f'{barrier.pc:#x} {barrier.opcode} (L{line})')
                    break
        elif start_pc is not None:
            skipped = [(row, line) for row, line in gaps.get(occ, ()) if line > matched_line]
            if skipped:
                barrier, line = skipped[0]
                notes.append(f'Kept end before later-line barrier {barrier.pc:#x} {barrier.opcode} (L{line})')
        else:
            while occ in gaps:
                earlier = [(row, line) for row, line in gaps[occ] if line < matched_line]
                if not earlier:
                    break
                left, right = runs[occ - 1][0], runs[occ][0]
                transfer = any((breaks_copy_sequence(row.opcode) or row.opcode.partition('.')[0] == 'UBRA')
                               and row.predicate not in DISABLED_PREDICATES for row in rows[left:right])
                if transfer or targets is None or any(rows[left].pc < pc <= rows[right].pc for pc in targets):
                    warnings.append(f'ambiguous control flow or side entry between {rows[left].pc:#x} and '
                                    f'{rows[right].pc:#x}. Kept @{occ}, specify @OCC to select a region.')
                    break
                skipped.extend(earlier)
                occ += 1
                target_idx = right
            if skipped:
                cuts = ', '.join(f'{row.pc:#x} {row.opcode} (L{line})' for row, line in skipped)
                notes.append(f'Skipped hoisted pre-barrier setup at {first_pc:#x} before {cuts}; '
                             f'anchored post-barrier at {rows[runs[occ - 1][0]].pc:#x}')
        all_pcs = ', '.join(f'@{i + 1}={rows[r[0]].pc:#x}..{rows[r[1]].pc:#x}' for i, r in enumerate(runs))
        warnings += [] if explicit_occ else [
            f'line {matched_line} appears in {len(runs)} code regions (using @{occ}; candidates: {all_pcs}). '
            'Use @OCC to pin a region.'
        ]
    target_row = rows[target_idx]
    prev_row = rows[target_idx - 1] if target_idx > 0 else None
    enc = enclosing_loops(target_row.pc, loops)
    snippet = read_source_snippet(resolved_file, matched_line)
    file_display = Path(resolved_file).name if resolved_file is not None else (file_hint or '<unknown>')
    return {
        'original_pc': target_row.pc,
        'name': name,
        'phase': phase,
        'meaning': f'{name} {phase} ({file_display}:{matched_line})',
        'payload_register': None,
        'has_payload': False,
        'source_resolution': {
            'origin': origin,
            'requested_file': file_hint,
            'resolved_file': resolved_file,
            'file_name': file_display,
            'requested_line': requested_line,
            'matched_line': matched_line,
            'occurrence': occ,
            'explicit_occ': explicit_occ,
            'notes': notes,
            'skipped_barriers': [dict(pc=row.pc, opcode=row.opcode, line=line) for row, line in skipped],
            **({'barrier_hoisted_from_pc': first_pc} if skipped and start_pc is None else {}),
            'total_occurrences': len(runs),
            'candidate_regions': [
                {'occurrence': i + 1, 'start_pc': rows[r[0]].pc, 'end_pc': rows[r[1]].pc}
                for i, r in enumerate(runs)
            ],
            'target_sass': target_row.text,
            'target_call_stack': format_frames(target_row.frames),
            'prev_pc': prev_row.pc if prev_row is not None else None,
            'prev_sass': prev_row.text if prev_row is not None else None,
            'prev_call_stack': format_frames(prev_row.frames) if prev_row is not None else [],
            'enclosing_loops': [[h, t] for h, t in enc],
            'source_snippet': snippet,
            'warnings': warnings,
        },
    }


def resolve_line_sites_from_listing(
    listing: str,
    kernel: str,
    text_bytes: bytes,
    *,
    ranges: Sequence[LineRangeSpec] = (),
    points: Sequence[LinePointSpec] = (),
    payload_overrides: Sequence[PayloadOverride | str] = (),
    arch: int = 90,
) -> dict[str, object]:
    """Resolve line ranges and point/sync specs against a parsed `-lineinfo` listing."""
    if not ranges and not points:
        raise ValueError('Provide at least one --range, --mark, or --sync line specification')
    rows = parse_source_rows(listing, kernel)
    loops = detect_natural_loops(rows, text_bytes)
    targets = control_targets(rows, text_bytes)
    overrides_by_name: dict[str, PayloadOverride] = {}
    for value in payload_overrides:
        if isinstance(value, str):
            override = parse_payload_override(value, arch=arch)
        else:
            override = value
            override.validate_register(arch)
        overrides_by_name[override.name] = override
    by_pc = {row.pc: row for row in rows}
    sites: list[dict[str, object]] = []
    for rspec in ranges:
        if rspec.start_pc is not None and rspec.end_pc is not None:
            for bound_label, bound_pc in (('start', rspec.start_pc), ('end', rspec.end_pc)):
                if bound_pc not in by_pc:
                    raise ValueError(f'Requested --range {bound_label} PC {bound_pc:#x} does not exist in {kernel}')
            pc_pair: list[dict[str, object]] = []
            for phase_name, bound_pc, pexpr in (
                ('start', rspec.start_pc, rspec.start_payload_expr),
                ('end', rspec.end_pc, rspec.end_payload_expr),
            ):
                row = by_pc[bound_pc]
                file_name = Path(row.frames[0][0]).name if row.frames else '<pc>'
                line_no = row.frames[0][1] if row.frames else 0
                site_obj: dict[str, object] = {
                    'original_pc': bound_pc,
                    'name': rspec.name,
                    'phase': phase_name,
                    'meaning': f'{rspec.name} {phase_name}; PC {bound_pc:#x}',
                    'payload_register': None,
                    'payload_ur': None,
                    'payload_addend': 0,
                    'has_payload': False,
                    'source_resolution': {
                        'origin': 'cli_pc',
                        'requested_file': None,
                        'resolved_file': row.frames[0][0] if row.frames else None,
                        'file_name': file_name,
                        'requested_line': line_no,
                        'matched_line': line_no,
                        'occurrence': 1,
                        'explicit_occ': True,
                        'notes': [],
                        'skipped_barriers': [],
                        'total_occurrences': 1,
                        'candidate_regions': [{'occurrence': 1, 'start_pc': bound_pc, 'end_pc': bound_pc}],
                        'target_sass': row.text,
                        'target_call_stack': format_frames(row.frames),
                        'prev_pc': None,
                        'prev_sass': None,
                        'prev_call_stack': [],
                        'enclosing_loops': [[h, t] for h, t in enclosing_loops(bound_pc, loops)],
                        'source_snippet': [],
                        'warnings': [],
                    },
                }
                apply_payload_binding(
                    site_obj, rows, text_bytes,
                    payload_expr=pexpr,
                    override=overrides_by_name.get(rspec.name),
                )
                pc_pair.append(site_obj)
            start_res_pc = cast(dict[str, object], pc_pair[0]['source_resolution'])
            end_res_pc = cast(dict[str, object], pc_pair[1]['source_resolution'])
            if start_res_pc['enclosing_loops'] != end_res_pc['enclosing_loops']:
                cast(list[str], end_res_pc['warnings']).append(
                    f'loop_mismatch: start={format_loop_nest(cast(list[list[int]], start_res_pc["enclosing_loops"]))} '
                    f'!= end={format_loop_nest(cast(list[list[int]], end_res_pc["enclosing_loops"]))}'
                )
            sites.extend(pc_pair)
            continue
        start_explicit = rspec.start_explicit_occ or rspec.start_occ != 1
        end_explicit = rspec.end_explicit_occ or rspec.end_occ != 1
        start_site = resolve_single_anchor(
            rows,
            loops,
            name=rspec.name,
            phase='start',
            file_hint=rspec.file_hint,
            requested_line=rspec.start_line,
            occ=rspec.start_occ,
            explicit_occ=start_explicit,
            snap_bounds=(rspec.start_line, rspec.end_line),
            snap_direction=1,
            targets=targets,
            origin=rspec.origin,
        )
        start_res_init = cast(dict[str, object], start_site['source_resolution'])
        end_file_hint = rspec.file_hint or cast(str | None, start_res_init.get('resolved_file'))
        try:
            end_site = resolve_single_anchor(
                rows,
                loops,
                name=rspec.name,
                phase='end',
                file_hint=end_file_hint,
                requested_line=rspec.end_line,
                occ=rspec.end_occ,
                explicit_occ=end_explicit,
                start_pc=cast(int, start_site['original_pc']),
                snap_bounds=(rspec.start_line, rspec.end_line),
                snap_direction=-1,
                targets=targets,
                origin=rspec.origin,
            )
        except ValueError:
            start_meta = start_res_init
            total_starts = cast(int, start_meta['total_occurrences'])
            if start_explicit or end_explicit or 'barrier_hoisted_from_pc' in start_meta or total_starts <= 1:
                raise
            paired: tuple[dict[str, object], dict[str, object]] | None = None
            for alt_occ in range(cast(int, start_meta['occurrence']) + 1, total_starts + 1):
                alt_start = resolve_single_anchor(
                    rows, loops, name=rspec.name, phase='start', file_hint=rspec.file_hint,
                    requested_line=rspec.start_line, occ=alt_occ, explicit_occ=False,
                    snap_bounds=(rspec.start_line, rspec.end_line), snap_direction=1,
                    targets=targets, origin=rspec.origin,
                )
                alt_start_res = cast(dict[str, object], alt_start['source_resolution'])
                alt_end_hint = rspec.file_hint or cast(str | None, alt_start_res.get('resolved_file'))
                try:
                    alt_end = resolve_single_anchor(
                        rows, loops, name=rspec.name, phase='end', file_hint=alt_end_hint,
                        requested_line=rspec.end_line, occ=rspec.end_occ, explicit_occ=False,
                        start_pc=cast(int, alt_start['original_pc']),
                        snap_bounds=(rspec.start_line, rspec.end_line), snap_direction=-1,
                        targets=targets, origin=rspec.origin,
                    )
                except ValueError:
                    continue
                paired = (alt_start, alt_end)
                alt_end_res = cast(dict[str, object], alt_end['source_resolution'])
                if alt_start_res['enclosing_loops'] == alt_end_res['enclosing_loops']:
                    break
            if paired is None:
                raise
            start_site, end_site = paired
        apply_payload_binding(
            start_site, rows, text_bytes,
            payload_expr=rspec.start_payload_expr,
            override=overrides_by_name.get(rspec.name),
        )
        apply_payload_binding(
            end_site, rows, text_bytes,
            payload_expr=rspec.end_payload_expr,
            override=overrides_by_name.get(rspec.name),
        )
        start_pc = int(cast(int | str, start_site['original_pc']))
        end_pc = int(cast(int | str, end_site['original_pc']))
        start_res = start_site['source_resolution']
        end_res = end_site['source_resolution']
        assert isinstance(start_res, dict) and isinstance(end_res, dict)
        end_warnings = end_res['warnings']
        assert isinstance(end_warnings, list)
        if end_pc <= start_pc:
            end_warnings.append(
                f'reordered under -O3: end PC ({end_pc:#x}) <= start PC ({start_pc:#x}); '
                f'check SASS placement or pick @occ'
            )
        if start_res['enclosing_loops'] != end_res['enclosing_loops']:
            end_warnings.append(
                f'loop_mismatch: start={format_loop_nest(cast(list[list[int]], start_res["enclosing_loops"]))} '
                f'!= end={format_loop_nest(cast(list[list[int]], end_res["enclosing_loops"]))}'
            )
        sites.append(start_site)
        sites.append(end_site)
    for pspec in points:
        if pspec.pc is not None:
            if pspec.pc not in by_pc:
                raise ValueError(f'Requested --{pspec.phase} PC {pspec.pc:#x} does not exist in {kernel}')
            row = by_pc[pspec.pc]
            file_name = Path(row.frames[0][0]).name if row.frames else '<pc>'
            line_no = row.frames[0][1] if row.frames else 0
            psite: dict[str, object] = {
                'original_pc': pspec.pc,
                'name': pspec.name,
                'phase': pspec.phase,
                'meaning': f'{pspec.name} {pspec.phase}; PC {pspec.pc:#x}',
                'payload_register': None,
                'payload_ur': None,
                'payload_addend': 0,
                'source_resolution': {
                    'origin': 'cli_pc',
                    'file': row.frames[0][0] if row.frames else None,
                    'file_name': file_name,
                    'requested_line': line_no,
                    'resolved_line': line_no,
                    'occurrence': 1,
                    'occurrence_count': 1,
                    'instruction': row.text,
                    'enclosing_loops': [[h, t] for h, t in loops if h <= pspec.pc <= t],
                    'warnings': [],
                },
            }
        else:
            point_snap = (max(1, pspec.line - 6), pspec.line + 6) if pspec.origin == 'source_macro' else None
            psite = resolve_single_anchor(
                rows,
                loops,
                name=pspec.name,
                phase=pspec.phase,
                file_hint=pspec.file_hint,
                requested_line=pspec.line,
                occ=pspec.occ,
                explicit_occ=pspec.explicit_occ or pspec.occ != 1,
                snap_bounds=point_snap,
                snap_direction=0,
                targets=targets,
                origin=pspec.origin,
            )
        if pspec.phase != 'sync':
            apply_payload_binding(
                psite, rows, text_bytes,
                payload_expr=pspec.payload_expr,
                override=overrides_by_name.get(pspec.name),
            )
        sites.append(psite)
    for idx, site in enumerate(sites, start=1):
        site['site_id'] = idx
    plan: dict[str, object] = {
        'kernel': kernel,
        'extra_registers': 0,
        'resolution_mode': 'lineinfo',
        'sites': sites,
    }
    audit_site_ranges(plan, rows)
    return plan


def resolve_line_sites(
    cubin_path: Path,
    *,
    ranges: Sequence[LineRangeSpec] = (),
    points: Sequence[LinePointSpec] = (),
    payload_overrides: Sequence[PayloadOverride | str] = (),
    kernel: str | None = None,
) -> dict[str, object]:
    """Disassemble cubin with `-lineinfo` and resolve source lines to kernel PCs."""
    image = KernelImage(cubin_path, kernel)
    return resolve_line_sites_from_listing(
        image.listing, image.symbol, image.cubin.text, ranges=ranges, points=points,
        payload_overrides=payload_overrides, arch=image.cubin.arch,
    )


DECL_AIKET_RANGE_RE = re.compile(r'\bAIKET_DECLARE_(?:RANGE|PUSH_POP)\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*"([^"]+)"\s*\)')
DECL_AIKET_SINGLE_RE = re.compile(r'\bAIKET_DECLARE_(POINT|SYNC)\s*\(\s*(\d+)\s*,\s*"([^"]+)"\s*\)')
CALL_AIKET_ID_RE = re.compile(
    r'\b(AIKET_RANGE_START(?:_PAYLOAD)?|AIKET_RANGE_END(?:_PAYLOAD)?|'
    r'AIKET_EVENT_POINT(?:_PAYLOAD)?|AIKET_MARK(?:_PAYLOAD)?|AIKET_SYNC_ANCHOR)\s*\(\s*(\d+)(?:\s*,\s*([^)]+?))?\s*\)'
)


def clean_payload_expr(raw: str | None) -> str | None:
    if raw is None:
        return None
    expr = raw.strip()
    if re.fullmatch(r'0[uUlL]*', expr):
        return '0'
    return expr


class NoSourceMarkers(ValueError):
    """Implicit discovery found no source markers. Invalid declarations still fail."""


def scan_source_markers(source_paths: Sequence[Path]) -> tuple[list[LineRangeSpec], list[LinePointSpec]]:
    """Scan CUDA source files for stripped AIKET_* macros without invoking nvcc."""
    if not source_paths:
        raise ValueError('At least one CUDA source file is required for macro scanning')
    stripped_files: list[tuple[Path, str, str]] = []
    for path in source_paths:
        if not path.is_file():
            raise FileNotFoundError(f'Source file not found: {path}')
        stripped_files.append((path, *cuda_text(path.read_text(errors='replace'))))

    # Pass 1: Collect ID -> human-readable name declarations across all files.
    id_to_range_name: dict[int, tuple[str, str]] = {}  # id -> (name, 'start'|'end')
    id_to_point_name: dict[int, tuple[str, str]] = {}  # id -> (name, 'mark'|'sync')
    for _, text, code in stripped_files:
        for m in DECL_AIKET_RANGE_RE.finditer(text):
            if code[m.start()] != 'A':
                continue
            sid, eid, name = int(m.group(1)), int(m.group(2)), m.group(3)
            id_to_range_name[sid] = (name, 'start')
            id_to_range_name[eid] = (name, 'end')
        for m in DECL_AIKET_SINGLE_RE.finditer(text):
            if code[m.start()] != 'A':
                continue
            kind = 'sync' if m.group(1) == 'SYNC' else 'mark'
            id_to_point_name[int(m.group(2))] = (m.group(3), kind)

    # Pass 2: Collect call-site line numbers per file and pair start/end ranges.
    ranges: list[LineRangeSpec] = []
    points: list[LinePointSpec] = []
    for path, text, code in stripped_files:
        file_hint = path.name
        open_named: dict[str, list[tuple[int, str | None]]] = {}
        calls: dict[int, list[tuple[int, str, str, str | None]]] = defaultdict(list)
        for marker in named_markers(text, code, path):
            column = marker.start - text.rfind('\n', 0, marker.start) - 1
            calls[marker.line].append((column, marker.phase, marker.name, clean_payload_expr(marker.payload)))
        for line_no, (raw_line, code_line) in enumerate(zip(text.split("\n"), code.split("\n")), start=1):
            hits = calls.get(line_no, [])
            for m in CALL_AIKET_ID_RE.finditer(raw_line):
                if code_line[m.start()] != 'A':
                    continue
                macro = m.group(1)
                site_id = int(m.group(2))
                pexpr = clean_payload_expr(m.group(3))
                if macro.startswith('AIKET_RANGE_START'):
                    name = id_to_range_name[site_id][0] if site_id in id_to_range_name else f'range_{site_id}'
                    hits.append((m.start(), 'start', name, pexpr))
                elif macro.startswith('AIKET_RANGE_END'):
                    name = id_to_range_name[site_id][0] if site_id in id_to_range_name else f'range_{site_id}'
                    hits.append((m.start(), 'end', name, pexpr))
                elif macro == 'AIKET_SYNC_ANCHOR':
                    name = id_to_point_name[site_id][0] if site_id in id_to_point_name else f'sync_{site_id}'
                    hits.append((m.start(), 'sync', name, None))
                else:
                    if site_id in id_to_range_name:
                        rname, rphase = id_to_range_name[site_id]
                        hits.append((m.start(), rphase, rname, pexpr))
                    elif site_id in id_to_point_name:
                        pname, pphase = id_to_point_name[site_id]
                        hits.append((m.start(), pphase, pname, pexpr))
                    else:
                        hits.append((m.start(), 'mark', f'site_{site_id}', pexpr))
            hits.sort(key=lambda item: item[0])
            for _, action, name, pexpr in hits:
                if action == 'start':
                    open_named.setdefault(name, []).append((line_no, pexpr))
                elif action == 'end':
                    stack = open_named.get(name)
                    if not stack:
                        raise ValueError(f'Unmatched end macro for {name!r} at {file_hint}:{line_no}')
                    start_line, start_pexpr = stack.pop(0)
                    ranges.append(LineRangeSpec(
                        name, file_hint, start_line, line_no,
                        origin='source_macro',
                        start_payload_expr=start_pexpr,
                        end_payload_expr=pexpr,
                    ))
                elif action in ('mark', 'sync'):
                    points.append(LinePointSpec(
                        name, action, file_hint, line_no,
                        origin='source_macro',
                        payload_expr=pexpr,
                    ))
        unclosed = [name for name, q in open_named.items() if q]
        if unclosed:
            raise ValueError(f'Unclosed start macro(s) in {file_hint}: {unclosed}')
    if not ranges and not points:
        names = ', '.join(p.name for p in source_paths)
        raise NoSourceMarkers(
            f'No AIKET_* macros found in {names}; add AIKET_START/AIKET_END markers '
            f'or pass explicit --range NAME=FILE:L1-L2'
        )
    return ranges, points


def discover_source_files_from_listing(listing: str, kernel: str) -> list[Path]:
    """Discover existing user CUDA source files referenced in a cubin's `-lineinfo`."""
    rows = parse_source_rows(listing, kernel)
    discovered: list[Path] = []
    seen: set[str] = set()
    for row in rows:
        for full_path, _ in row.frames:
            if full_path in seen:
                continue
            seen.add(full_path)
            norm = full_path.replace('\\', '/')
            base = Path(norm).name
            if (
                '/cuda/' in norm
                or norm.startswith('/usr/')
                or base == 'aiket_markers.cuh'
            ):
                continue
            path = Path(full_path)
            if path.is_file():
                discovered.append(path)
    return discovered


def resolve_source_marker_sites(
    cubin_path: Path,
    *,
    sources: Sequence[Path] = (),
    payload_overrides: Sequence[PayloadOverride | str] = (),
    kernel: str | None = None,
) -> dict[str, object]:
    """Scan stripped AIKET macros from source and map them onto clean U.cubin via -lineinfo."""
    return resolve_markers(KernelImage(cubin_path, kernel), sources, payload_overrides)


def resolve_markers(
    image: KernelImage, sources: Sequence[Path], payloads: Sequence[PayloadOverride | str],
) -> dict[str, object]:
    paths = sources or discover_source_files_from_listing(image.listing, image.symbol)
    if not paths:
        raise NoSourceMarkers(
            f'Could not auto-discover readable CUDA source files from {image.path} -lineinfo; '
            'pass --source path/to/kernel.cu or explicit --range NAME=FILE:L1-L2'
        )
    ranges, points = scan_source_markers(paths)
    plan = resolve_line_sites_from_listing(
        image.listing, image.symbol, image.cubin.text, ranges=ranges, points=points,
        payload_overrides=payloads, arch=image.cubin.arch,
    )
    plan['resolution_mode'] = 'source_macro_lineinfo'
    plan['scanned_sources'] = [str(path) for path in paths]
    return plan
