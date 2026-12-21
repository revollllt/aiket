"""Zero-source-edit DWARF `-lineinfo` site resolver and Source<->SASS preview.

Maps user-specified source line ranges (`name=file.cu:L1-L2`) and point/sync
markers (`name=file.cu:L`) directly onto clean SM90 or SM120 cubin PCs using embedded
`nvdisasm --print-line-info-inline` annotations, and renders a transparent
Source<->SASS placement preview with explicit reordering/loop/ambiguity checks.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import TypedDict, cast

from .elf import Cubin, discover_single_kernel
from .isa import arch_spec, branch_target, call_rel_target
from .isa.common import breaks_copy_sequence, copy_wait_groups
from .isa.opcodes import (
    ASYNC_OBSERVATION_FAMILIES,
    BRA_OPCODE,
    BRA_UNIFORM_PRED_OPCODE,
    CALL_REL_OPCODE,
    DIRECT_CONTROL_OPCODES,
    MMA_FAMILIES,
    UNSUPPORTED_LINE_CONTROL_FAMILIES,
    opcode13,
)
from .lineinfo import SourceRow, line_info_listing, parse_source_rows
from .markers import cuda_text, named_markers
from .operands import decode_register_instruction
from .sites import infer_phase_and_name

RANGE_SPEC_RE = re.compile(
    r'^([^=]+)=(?:([^:]+):)?(\d+)(?:@(\d+))?-(\d+)(?:@(\d+))?$'
)
POINT_SPEC_RE = re.compile(
    r'^([^=]+)=(?:([^:]+):)?(\d+)(?:@(\d+))?$'
)
PAYLOAD_OVERRIDE_RE = re.compile(
    r'^([^=]+)=(U?R)(\d+)(?:([+-](?:0x[0-9a-fA-F]+|\d+)))?$'
)
DISABLED_PREDICATES = ('@!PT', '@!UPT')
RUN_MERGE_GAP = 3  # Tolerate up to 3 interleaved instructions under -O3


@dataclass(frozen=True)
class PayloadOverride:
    name: str
    reg_kind: str  # 'R' | 'UR'
    reg_num: int
    addend: int = 0

    def validate_register(self, arch: int) -> None:
        limit = arch_spec(arch).max_encodable_ur if self.reg_kind == 'UR' else 254
        if not 0 <= self.reg_num <= limit:
            raise ValueError(f'Invalid --payload register for SM{arch}: {self.reg_kind}{self.reg_num} out of range')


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


def parse_range_spec(spec: str) -> LineRangeSpec:
    """Parse `name=[file.cu:]start[@occ]-end[@occ]` into a LineRangeSpec."""
    match = RANGE_SPEC_RE.fullmatch(spec.strip())
    if match is None:
        raise ValueError(
            f'Invalid --range spec {spec!r}; expected NAME=[FILE:]START[-END] '
            f'(e.g. softmax=kernel.cu:24-31 or softmax=24-31)'
        )
    name = match.group(1).strip()
    file_hint = match.group(2).strip() if match.group(2) is not None else None
    start_line = int(match.group(3))
    start_occ = int(match.group(4)) if match.group(4) is not None else 1
    end_line = int(match.group(5))
    end_occ = int(match.group(6)) if match.group(6) is not None else 1
    if not name or start_line < 1 or end_line < start_line or start_occ < 1 or end_occ < 1:
        raise ValueError(f'Invalid --range values in {spec!r}: require 1 <= start <= end and occ >= 1')
    return LineRangeSpec(name, file_hint, start_line, end_line, start_occ, end_occ,
                         start_explicit_occ=match[4] is not None, end_explicit_occ=match[6] is not None)


def parse_point_spec(spec: str, phase: str) -> LinePointSpec:
    """Parse `name=[file.cu:]line[@occ]` into a LinePointSpec."""
    if phase not in ('mark', 'sync'):
        raise ValueError(f'Unsupported point phase: {phase}')
    match = POINT_SPEC_RE.fullmatch(spec.strip())
    if match is None:
        raise ValueError(
            f'Invalid --{phase} spec {spec!r}; expected NAME=[FILE:]LINE[@OCC] '
            f'(e.g. iter_{phase}=kernel.cu:40)'
        )
    name = match.group(1).strip()
    file_hint = match.group(2).strip() if match.group(2) is not None else None
    line_no = int(match.group(3))
    occ = int(match.group(4)) if match.group(4) is not None else 1
    if not name or line_no < 1 or occ < 1:
        raise ValueError(f'Invalid --{phase} values in {spec!r}: require line >= 1 and occ >= 1')
    return LinePointSpec(name, phase, file_hint, line_no, occ, explicit_occ=match[4] is not None)


def parse_payload_override(spec: str, *, arch: int = 90) -> PayloadOverride:
    """Parse `NAME=R<n>[±addend]` or `NAME=UR<n>[±addend]` into a PayloadOverride."""
    match = PAYLOAD_OVERRIDE_RE.fullmatch(spec.strip())
    if match is None:
        raise ValueError(
            f'Invalid --payload spec {spec!r}; expected NAME=R<n>[±A] or NAME=UR<n>[±A] '
            f'(e.g. smem_load=UR4 or tile=R12-1)'
        )
    name = match.group(1).strip()
    reg_kind = match.group(2)
    reg_num = int(match.group(3))
    addend = int(match.group(4), 0) if match.group(4) is not None else 0
    if not name:
        raise ValueError(f'Empty --payload name in {spec!r}')
    override = PayloadOverride(name, reg_kind, reg_num, addend)
    override.validate_register(arch)
    return override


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


def _frame_matches_file(full_path: str, file_hint: str) -> bool:
    norm_full = full_path.replace('\\', '/')
    norm_hint = file_hint.replace('\\', '/')
    if '/' in norm_hint:
        return norm_full == norm_hint or norm_full.endswith('/' + norm_hint)
    else:
        return Path(norm_full).name == norm_hint


def _matching_indices(rows: Sequence[SourceRow], file_hint: str | None, line_no: int) -> tuple[list[int], str | None]:
    """Return row indices referencing `(file_hint, line_no)` and the resolved full file path."""
    matched: list[int] = []
    paths: set[str] = set()
    for index, row in enumerate(rows):
        for path, line in row.frames:
            if file_hint is not None and not _frame_matches_file(path, file_hint):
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


def sync_family(opcode: str, predicate: str | None = None) -> str | None:
    """Classify structural synchronization cuts, excluding async group commits."""
    if predicate in DISABLED_PREDICATES:
        return None
    if opcode.startswith(('DEPBAR', 'WARPGROUP.DEPBAR', 'ACQBULK', 'UCGABAR_WAIT')):
        return 'wait'
    if opcode.startswith(('BAR', 'SYNCS', 'MEMBAR', 'WARPSYNC', 'BSYNC', 'FENCE')):
        return 'bar'
    return None


def _group_runs(indices: Sequence[int], rows: Sequence[SourceRow]) -> list[tuple[int, int]]:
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
            if file_hint is None or _frame_matches_file(path, file_hint):
                locations[path, line].append(index)
    hints = []
    for path, line in sorted(locations, key=lambda key: (abs(key[1] - requested), key))[:8]:
        indices = locations[path, line]
        opcode = Counter(rows[i].opcode for i in indices).most_common(1)[0][0]
        regions = len(_group_runs(indices, rows))
        insn_label = 'insn' if len(indices) == 1 else 'insns'
        region_label = 'region' if regions == 1 else 'regions'
        hints.append(f'{Path(path).name}:L{line}: {opcode} ({len(indices)} {insn_label}, {regions} {region_label})')
    return ', '.join(hints) or 'none'


def _read_source_snippet(full_path: str | None, line_no: int) -> str | None:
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


def _enclosing_loops(pc: int, loops: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    return [(head, tail) for head, tail in loops if head <= pc <= tail]


def _format_frames(frames: Sequence[tuple[str, int]]) -> list[str]:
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


def _resolve_single_anchor(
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
    indices, resolved_file = _matching_indices(rows, file_hint, requested_line)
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
        for cand_line in candidates:
            cand_indices, cand_file = _matching_indices(rows, file_hint, cand_line)
            if cand_indices:
                indices = cand_indices
                resolved_file = cand_file
                matched_line = cand_line
                if origin != 'source_macro':
                    warnings.append(
                        f'requested line {requested_line} has no SASS instructions; snapped to line {matched_line}'
                    )
                break
    if not indices:
        nearby = nearby_line_hints(rows, file_hint, requested_line)
        hint_str = f'{file_hint}:' if file_hint is not None else ''
        raise ValueError(
            f'No SASS instructions found for {name} {phase} at {hint_str}{requested_line} '
            f'(nearby lines with -lineinfo: {nearby}; verify cubin was compiled with -lineinfo)'
        )
    runs = _group_runs(indices, rows)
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
            enclosing = _enclosing_loops(rows[left].pc, loops)
            if enclosing != _enclosing_loops(rows[right].pc, loops):
                continue
            gaps[index] = [
                (row, line) for row in rows[left + 1:right] if sync_family(row.opcode, row.predicate)
                and _enclosing_loops(row.pc, loops) == enclosing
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
    enc = _enclosing_loops(target_row.pc, loops)
    snippet = _read_source_snippet(resolved_file, matched_line)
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
            'target_call_stack': _format_frames(target_row.frames),
            'prev_pc': prev_row.pc if prev_row is not None else None,
            'prev_sass': prev_row.text if prev_row is not None else None,
            'prev_call_stack': _format_frames(prev_row.frames) if prev_row is not None else [],
            'enclosing_loops': [[h, t] for h, t in enc],
            'source_snippet': snippet,
            'warnings': warnings,
        },
    }


_UIADD3_SELF_INC_RE = re.compile(
    r'^UR(\d+),\s*(?:(?:UP\d+|UPT),\s*){0,2}UR\1,\s*(-?(?:0x[0-9a-fA-F]+|\d+)),\s*URZ$'
)
_IADD3_SELF_INC_RE = re.compile(
    r'^R(\d+),\s*(?:(?:P\d+|PT),\s*){0,2}R\1,\s*(-?(?:0x[0-9a-fA-F]+|\d+)),\s*RZ$'
)
_VIADD_SELF_INC_RE = re.compile(
    r'^R(\d+),\s*R\1,\s*(-?(?:0x[0-9a-fA-F]+|\d+))$'
)
_UMOV_INIT_RE = re.compile(r'^UR(\d+),\s*(URZ|-?(?:0x[0-9a-fA-F]+|\d+))$')
_MOV_INIT_RE = re.compile(r'^R(\d+),\s*(RZ|-?(?:0x[0-9a-fA-F]+|\d+))$')
_IMAD_MOV_INIT_RE = re.compile(r'^R(\d+),\s*RZ,\s*RZ,\s*(RZ|-?(?:0x[0-9a-fA-F]+|\d+))$')


_ANY_FOR_VAR_RE = re.compile(r'\bfor\s*\([^;]*\b([A-Za-z_]\w*)\s*=')


def _read_source_lines_cached(fpath: str, cache: dict[str, list[str]]) -> list[str]:
    if fpath not in cache:
        p = Path(fpath)
        cache[fpath] = p.read_text(errors='replace').splitlines() if p.is_file() else []
    else:
        pass
    return cache[fpath]


def _find_for_loop_init_line(
    rows: Sequence[SourceRow],
    loop_head: int,
    loop_tail: int,
    inner_loops: Sequence[tuple[int, int]],
    var_name: str,
    file_cache: dict[str, list[str]],
) -> tuple[str, int, int, bool] | None:
    """Locate `for (... <var_name> = <int_init>; ...)` for this loop; prefers body over preheader."""
    for_re = re.compile(
        rf'\bfor\s*\([^;]*\b{re.escape(var_name)}\s*=\s*(-?(?:0x[0-9a-fA-F]+|\d+))\s*;'
    )
    for in_body in (True, False):
        checked: set[tuple[str, int]] = set()
        for row in rows:
            if in_body:
                if not (loop_head <= row.pc <= loop_tail):
                    continue
                if any(ih <= row.pc <= it for ih, it in inner_loops):
                    continue
            else:
                if not (max(0, loop_head - 12 * 16) <= row.pc < loop_head):
                    continue
            for fpath, lno in row.frames:
                key = (fpath, lno)
                if key in checked:
                    continue
                checked.add(key)
                src_lines = _read_source_lines_cached(fpath, file_cache)
                if 1 <= lno <= len(src_lines):
                    m = for_re.search(src_lines[lno - 1])
                    if m is not None:
                        return fpath, lno, int(m.group(1), 0), in_body
                    else:
                        pass
                else:
                    pass
    return None


def _row_belongs_to_other_for_var(
    row: SourceRow,
    payload_expr: str,
    file_cache: dict[str, list[str]],
) -> bool:
    for fpath, lno in row.frames:
        src_lines = _read_source_lines_cached(fpath, file_cache)
        if 1 <= lno <= len(src_lines):
            m = _ANY_FOR_VAR_RE.search(src_lines[lno - 1])
            if m is not None and m.group(1) != payload_expr:
                return True
            else:
                pass
        else:
            pass
    return False


def _infer_single_loop_payload_register(
    rows: Sequence[SourceRow], text_bytes: bytes,
    site_pc: int,
    loop_head: int,
    loop_tail: int,
    inner_loops: Sequence[tuple[int, int]],
    payload_expr: str,
) -> tuple[str, int, int, str] | None:
    """Try to infer a unique constant-step induction register for one enclosing loop."""
    file_cache: dict[str, list[str]] = {}
    for_hit = _find_for_loop_init_line(rows, loop_head, loop_tail, inner_loops, payload_expr, file_cache)
    if for_hit is None:
        return None
    for_path, for_line, init_val, found_in_body = for_hit

    # Preheader initializations within 12 instructions before loop_head.
    preheader_inits: dict[tuple[str, int], int] = {}
    for row in rows:
        if not (max(0, loop_head - 12 * 16) <= row.pc < loop_head):
            continue
        if preheader_inits:
            word = int.from_bytes(text_bytes[row.pc:row.pc + 16], 'little')
            writes = decode_register_instruction(row.pc, word, row.text).writes
            for kind, register in list(preheader_inits):
                if f'{kind}{register}' in writes:
                    del preheader_inits[kind, register]
        if row.predicate is not None:
            continue
        if (row.opcode == 'CS2R'
                and (zero := re.fullmatch(r'R(\d+),\s*SRZ', row.operands))):
            # Unqualified CS2R reads a 64-bit zero into a register pair.
            base = int(zero[1])
            preheader_inits['R', base] = preheader_inits['R', base + 1] = 0
        elif row.opcode == 'UMOV':
            m = _UMOV_INIT_RE.fullmatch(row.operands)
            if m is not None:
                val = 0 if m.group(2) == 'URZ' else int(m.group(2), 0)
                preheader_inits[('UR', int(m.group(1)))] = val
            else:
                pass
        elif row.opcode == 'MOV':
            m = _MOV_INIT_RE.fullmatch(row.operands)
            if m is not None:
                val = 0 if m.group(2) == 'RZ' else int(m.group(2), 0)
                preheader_inits[('R', int(m.group(1)))] = val
            else:
                pass
        elif row.opcode.startswith('IMAD.MOV'):
            m = _IMAD_MOV_INIT_RE.fullmatch(row.operands)
            if m is not None:
                val = 0 if m.group(2) == 'RZ' else int(m.group(2), 0)
                preheader_inits[('R', int(m.group(1)))] = val
            else:
                pass
        else:
            pass

    # Candidate constant-step self-increments inside [loop_head .. loop_tail],
    # excluding increments belonging strictly to nested inner loops or other for-loops.
    on_for_line: list[tuple[str, int, int, int]] = []  # (kind, reg, inc_pc, step)
    any_in_loop: list[tuple[str, int, int, int]] = []
    for row in rows:
        if not (loop_head <= row.pc <= loop_tail):
            continue
        if any(ih <= row.pc <= it for ih, it in inner_loops):
            continue
        if _row_belongs_to_other_for_var(row, payload_expr, file_cache):
            continue
        cand: tuple[str, int, int, int] | None = None
        if row.opcode == 'UIADD3':
            m = _UIADD3_SELF_INC_RE.fullmatch(row.operands)
            if m is not None:
                cand = ('UR', int(m.group(1)), row.pc, int(m.group(2), 0))
            else:
                pass
        elif row.opcode == 'IADD3':
            m = _IADD3_SELF_INC_RE.fullmatch(row.operands)
            if m is not None:
                cand = ('R', int(m.group(1)), row.pc, int(m.group(2), 0))
            else:
                pass
        elif row.opcode == 'VIADD':
            m = _VIADD_SELF_INC_RE.fullmatch(row.operands)
            if m is not None:
                cand = ('R', int(m.group(1)), row.pc, int(m.group(2), 0))
            else:
                pass
        else:
            pass
        if cand is None or cand[3] == 0:
            continue
        if preheader_inits.get((cand[0], cand[1])) != init_val:
            continue
        any_in_loop.append(cand)
        if any(fp == for_path and ln == for_line for fp, ln in row.frames):
            on_for_line.append(cand)
        else:
            pass

    if on_for_line:
        chosen_pool = on_for_line
    elif found_in_body:
        chosen_pool = any_in_loop
    else:
        return None
    if len(chosen_pool) != 1:
        return None
    kind, reg_num, inc_pc, step = chosen_pool[0]
    # Even nested loops and other source lines can overwrite the same physical register.
    register_name = f'{kind}{reg_num}'
    for row in rows:
        if row.pc == inc_pc or not loop_head <= row.pc <= loop_tail:
            continue
        word = int.from_bytes(text_bytes[row.pc:row.pc + 16], 'little')
        if register_name in decode_register_instruction(row.pc, word, row.text).writes:
            return None
    addend = -step if site_pc > inc_pc else 0
    note = f"inferred from loop '{payload_expr}' at {Path(for_path).name}:{for_line} (inc@{inc_pc:#x})"
    return kind, reg_num, addend, note


def _infer_loop_payload_register(
    rows: Sequence[SourceRow], text_bytes: bytes,
    site_pc: int,
    enclosing_loops: Sequence[tuple[int, int]],
    payload_expr: str,
) -> tuple[str, int, int, str] | None:
    """Infer a unique constant-step loop induction register (R or UR) across nested loops."""
    if not enclosing_loops or not re.fullmatch(r'[A-Za-z_]\w*', payload_expr):
        return None
    tails: dict[int, int] = {}
    for head, tail in enclosing_loops:
        tails[head] = max(tails.get(head, tail), tail)
    ordered_loops = sorted(tails.items(), key=lambda pair: pair[1] - pair[0])
    for idx, (loop_head, loop_tail) in enumerate(ordered_loops):
        inner_loops = [
            (ih, it) for ih, it in ordered_loops[:idx]
            if loop_head <= ih and it <= loop_tail and (ih, it) != (loop_head, loop_tail)
        ]
        hit = _infer_single_loop_payload_register(
            rows, text_bytes, site_pc, loop_head, loop_tail, inner_loops, payload_expr
        )
        if hit is not None:
            return hit
        else:
            pass
    return None


def _apply_payload_binding(
    site: dict[str, object],
    rows: Sequence[SourceRow], text_bytes: bytes,
    *,
    payload_expr: str | None,
    override: PayloadOverride | None,
) -> None:
    """Attach explicit CLI override or automatically inferred loop-counter payload to a site."""
    res = site.get('source_resolution')
    if not isinstance(res, dict):
        return
    site['has_payload'] = override is not None or payload_expr is not None
    if override is not None:
        if override.reg_kind == 'UR':
            site['payload_ur'] = override.reg_num
            site['payload_register'] = None
        else:
            site['payload_register'] = override.reg_num
            site['payload_ur'] = None
        site['payload_addend'] = override.addend
        add_str = f' {override.addend:+d}' if override.addend else ''
        res['payload_resolution'] = f'{override.reg_kind}{override.reg_num}{add_str} (CLI --payload override)'
        return
    if not payload_expr:
        return
    stripped_expr = payload_expr.strip()
    if re.fullmatch(r'-?(?:0x[0-9a-fA-F]+|\d+)', stripped_expr):
        const_val = int(stripped_expr, 0)
        site['payload_register'] = None
        site['payload_ur'] = None
        site['payload_addend'] = const_val
        res['payload_resolution'] = f'const {const_val} (zero-overhead literal payload)'
        return
    enc_raw = res.get('enclosing_loops', [])
    enc_loops = [(int(a), int(b)) for a, b in enc_raw] if isinstance(enc_raw, list) else []
    inferred = _infer_loop_payload_register(rows, text_bytes, int(cast(int | str, site['original_pc'])), enc_loops, payload_expr)
    if inferred is not None:
        kind, reg_num, addend, note = inferred
        if kind == 'UR':
            site['payload_ur'] = reg_num
            site['payload_register'] = None
        else:
            site['payload_register'] = reg_num
            site['payload_ur'] = None
        site['payload_addend'] = addend
        add_str = f' {addend:+d}' if addend else ''
        res['payload_resolution'] = f'{kind}{reg_num}{add_str} ({note})'
    else:
        raise ValueError(f'{res["file_name"]}:{res["requested_line"]}: cannot bind payload {payload_expr!r} '
                         f'from -lineinfo. Use --payload {site["name"]}=R<n>|UR<n>, --marked M.cubin '
                         'or --backend source with the original nvcc command.')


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
    sites: list[dict[str, object]] = []
    for rspec in ranges:
        start_site = _resolve_single_anchor(
            rows,
            loops,
            name=rspec.name,
            phase='start',
            file_hint=rspec.file_hint,
            requested_line=rspec.start_line,
            occ=rspec.start_occ,
            explicit_occ=rspec.start_explicit_occ or rspec.start_occ != 1,
            snap_bounds=(rspec.start_line, rspec.end_line),
            snap_direction=1,
            targets=targets,
            origin=rspec.origin,
        )
        end_site = _resolve_single_anchor(
            rows,
            loops,
            name=rspec.name,
            phase='end',
            file_hint=rspec.file_hint,
            requested_line=rspec.end_line,
            occ=rspec.end_occ,
            explicit_occ=rspec.end_explicit_occ or rspec.end_occ != 1,
            start_pc=cast(int, start_site['original_pc']),
            snap_bounds=(rspec.start_line, rspec.end_line),
            snap_direction=-1,
            targets=targets,
            origin=rspec.origin,
        )
        _apply_payload_binding(
            start_site, rows, text_bytes,
            payload_expr=rspec.start_payload_expr,
            override=overrides_by_name.get(rspec.name),
        )
        _apply_payload_binding(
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
                f'loop_mismatch: start loops={start_res["enclosing_loops"]} != '
                f'end loops={end_res["enclosing_loops"]}'
            )
        sites.append(start_site)
        sites.append(end_site)
    for pspec in points:
        point_snap = (max(1, pspec.line - 6), pspec.line + 6) if pspec.origin == 'source_macro' else None
        psite = _resolve_single_anchor(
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
            _apply_payload_binding(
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
    cubin_bytes = cubin_path.read_bytes()
    selected = kernel if kernel is not None else discover_single_kernel(cubin_bytes)
    image = Cubin.parse(cubin_bytes, selected)
    listing = line_info_listing(cubin_path)
    return resolve_line_sites_from_listing(
        listing,
        selected,
        image.text,
        ranges=ranges,
        points=points,
        payload_overrides=payload_overrides,
        arch=image.arch,
    )


_DECL_AIKET_RANGE_RE = re.compile(r'\bAIKET_DECLARE_(?:RANGE|PUSH_POP)\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*"([^"]+)"\s*\)')
_DECL_AIKET_SINGLE_RE = re.compile(r'\bAIKET_DECLARE_(POINT|SYNC)\s*\(\s*(\d+)\s*,\s*"([^"]+)"\s*\)')
_CALL_AIKET_ID_RE = re.compile(
    r'\b(AIKET_RANGE_START(?:_PAYLOAD)?|AIKET_RANGE_END(?:_PAYLOAD)?|'
    r'AIKET_EVENT_POINT(?:_PAYLOAD)?|AIKET_MARK(?:_PAYLOAD)?|AIKET_SYNC_ANCHOR)\s*\(\s*(\d+)(?:\s*,\s*([^)]+?))?\s*\)'
)


def _clean_payload_expr(raw: str | None) -> str | None:
    if raw is None:
        return None
    expr = raw.strip()
    if re.fullmatch(r'0[uUlL]*', expr):
        return '0'
    return expr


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
        for m in _DECL_AIKET_RANGE_RE.finditer(text):
            if code[m.start()] != 'A':
                continue
            sid, eid, name = int(m.group(1)), int(m.group(2)), m.group(3)
            id_to_range_name[sid] = (name, 'start')
            id_to_range_name[eid] = (name, 'end')
        for m in _DECL_AIKET_SINGLE_RE.finditer(text):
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
            calls[marker.line].append((column, marker.phase, marker.name, _clean_payload_expr(marker.payload)))
        for line_no, (raw_line, code_line) in enumerate(zip(text.split("\n"), code.split("\n")), start=1):
            hits = calls.get(line_no, [])
            for m in _CALL_AIKET_ID_RE.finditer(raw_line):
                if code_line[m.start()] != 'A':
                    continue
                macro = m.group(1)
                site_id = int(m.group(2))
                pexpr = _clean_payload_expr(m.group(3))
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
                else:
                    pass
        unclosed = [name for name, q in open_named.items() if q]
        if unclosed:
            raise ValueError(f'Unclosed start macro(s) in {file_hint}: {unclosed}')
        else:
            pass
    if not ranges and not points:
        names = ', '.join(p.name for p in source_paths)
        raise ValueError(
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
            else:
                pass
    return discovered


def resolve_source_marker_sites(
    cubin_path: Path,
    *,
    sources: Sequence[Path] = (),
    payload_overrides: Sequence[PayloadOverride | str] = (),
    kernel: str | None = None,
) -> dict[str, object]:
    """Scan stripped AIKET macros from source and map them onto clean U.cubin via -lineinfo."""
    cubin_bytes = cubin_path.read_bytes()
    selected = kernel if kernel is not None else discover_single_kernel(cubin_bytes)
    image = Cubin.parse(cubin_bytes, selected)
    listing = line_info_listing(cubin_path)
    source_paths = list(sources) if sources else discover_source_files_from_listing(listing, selected)
    if not source_paths:
        raise ValueError(
            f'Could not auto-discover readable CUDA source files from {cubin_path} -lineinfo; '
            f'pass --source path/to/kernel.cu or explicit --range NAME=FILE:L1-L2'
        )
    ranges, points = scan_source_markers(source_paths)
    plan = resolve_line_sites_from_listing(
        listing,
        selected,
        image.text,
        ranges=ranges,
        points=points,
        payload_overrides=payload_overrides,
        arch=image.arch,
    )
    plan['resolution_mode'] = 'source_macro_lineinfo'
    plan['scanned_sources'] = [str(p) for p in source_paths]
    return plan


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
    if plan.get('resolution_mode') in ('auto_cta', 'auto_skeleton', 'auto_async'):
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
            if isinstance(enc, list) and enc:
                loop_str = ', '.join(f'{int(h):#x}..{int(t):#x}' for h, t in enc)
            else:
                loop_str = 'outside loop'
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
