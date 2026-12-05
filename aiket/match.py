"""Deterministic U <-> M site matcher for AIKET standalone and legacy IKET images.

Maps source marker sites from a marked cubin M (either lightweight AIKET
pmevent.mask sentinels or legacy IKET instrumentation) onto exact original PCs,
payload registers, and affine payload addends in an unmarked cubin U.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import difflib
import json
import math
from pathlib import Path
import re

from .elf import Cubin, discover_single_kernel
from .lineinfo import line_info_listing, parse_source_rows
from .lines import audit_site_ranges

AIKET_PMTRIG_BASE = 0x100
AIKET_PAYLOAD_MAGIC_BASE = 0x5A1E7000
AIKET_IKET_POP_SITE_ID = 63
AIKET_SITE_META_RE = re.compile(rb'AIKET_SITE:(\d+)(_END)?:([a-zA-Z_]+):([^\x00]{1,128})\x00')
GPR_RE = re.compile(r'\bR(\d+)\b')
UR_RE = re.compile(r'\bUR(\d+)\b')
PRED_RE = re.compile(r'\bP([0-6])\b')
BAR_RE = re.compile(r'\bB(\d+)\b')
LABEL_RE = re.compile(r'`?\(\.L_x_\d+\)')
CONST_RE = re.compile(r'c\[0x[0-9a-fA-F]+\]\[0x[0-9a-fA-F]+\]')
HEX_OR_DEC_RE = re.compile(r'^-?(?:0x[0-9a-fA-F]+|\d+)$')

HIGH_SIGNAL_FAMILIES = frozenset({
    'HGMMA', 'QGMMA', 'HMMA', 'IMMA', 'DMMA', 'GMMA',
    'WARPGROUP', 'BAR', 'UTMALDG', 'UTMASTG', 'UTMAPF', 'UTMACCTL',
    'LDG', 'STG', 'LDS', 'STS', 'LDSM', 'STSM', 'ATOMG', 'ATOMS', 'RED',
    'F2FP', 'MUFU', 'SYNCS', 'MEMBAR', 'FENCE', 'ELECT', 'VOTE', 'SHFL',
})


@dataclass(frozen=True)
class LineRow:
    pc: int
    opcode: str
    family: str
    predicate: str | None
    operands: str
    structural_sig: str
    call_stack: tuple[tuple[str, int], ...]
    user_stack: tuple[tuple[str, int], ...]
    is_iket_frame: bool
    const_offsets: tuple[str, ...]
    gpr_operands: tuple[int, ...]


@dataclass(frozen=True)
class DetectedMarker:
    marker_id: int
    name: str
    phase: str
    start_index: int
    end_index: int
    anchor_after_index: int
    marker_pc_m: int
    payload_reg_m: int | None
    payload_base_reg_m: int | None
    payload_addend: int
    marker_user_stack: tuple[tuple[str, int], ...]
    source_kind: str


@dataclass(frozen=True)
class MatchCandidate:
    original_pc: int
    score: float
    opcode: str
    call_stack: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class MatchedSite:
    site_id: int
    name: str
    phase: str
    original_pc: int
    marker_pc_m: int
    payload_register: int | None
    payload_addend: int
    confidence: float
    margin: float
    needs_review: bool
    reason: str
    source_kind: str
    candidates: tuple[MatchCandidate, ...]


def _parse_int_literal(token: str) -> int | None:
    cleaned = token.strip()
    if not HEX_OR_DEC_RE.fullmatch(cleaned):
        return None
    val = int(cleaned, 0)
    if cleaned.startswith('0x') and val >= 0x80000000:
        return val - 0x100000000
    else:
        return val


def _normalize_operands(operands: str) -> str:
    text = operands.replace('.reuse', '')
    text = LABEL_RE.sub('LBL', text)
    text = GPR_RE.sub('R', text)
    text = UR_RE.sub('UR', text)
    text = PRED_RE.sub('P', text)
    text = BAR_RE.sub('B', text)
    return ' '.join(text.split())


def parse_line_info_listing(listing: str, kernel: str) -> list[LineRow]:
    """Project full source frames and raw operands onto marker-matching signatures."""
    rows: list[LineRow] = []
    for row in parse_source_rows(listing, kernel):
        opcode, operands = row.opcode, row.operands
        current_iket = any('/iket/' in path or path.endswith(('iket.cuh', 'aiket_markers.cuh'))
                           for path, _ in row.frames)
        frames: list[tuple[str, int]] = []
        for path, line_no in row.frames:
            frame = (Path(path).name, line_no)
            if not frames or frames[-1] != frame:
                frames.append(frame)
            else:
                pass
        family = opcode.split('.')[0]
        sig = f'{opcode}|{_normalize_operands(operands)}'
        call_stack = tuple(frames)
        user_stack = tuple(
            frame for frame in frames
            if frame[0] not in ('iket.cuh', 'aiket_markers.cuh')
        )
        const_offsets = tuple(CONST_RE.findall(operands))
        gpr_operands = tuple(int(m) for m in GPR_RE.findall(operands))
        rows.append(LineRow(
            pc=row.pc,
            opcode=opcode,
            family=family,
            predicate=row.predicate,
            operands=operands,
            structural_sig=sig,
            call_stack=call_stack,
            user_stack=user_stack,
            is_iket_frame=current_iket,
            const_offsets=const_offsets,
            gpr_operands=gpr_operands,
        ))
    return rows


def extract_aiket_site_metadata(cubin_bytes: bytes) -> dict[int, tuple[str, str]]:
    """Extract embedded AIKET_SITE:<id>[_END]:<phase>:<name> strings from M.cubin."""
    meta: dict[int, tuple[str, str]] = {}
    for match in AIKET_SITE_META_RE.finditer(cubin_bytes):
        base_id = int(match.group(1).decode('ascii'))
        site_id = base_id + 1 if match.group(2) is not None else base_id
        phase = match.group(3).decode('ascii').lower()
        name = match.group(4).decode('utf-8', errors='replace')
        meta[site_id] = (phase, name)
    if AIKET_IKET_POP_SITE_ID not in meta:
        meta[AIKET_IKET_POP_SITE_ID] = ('pop', 'iket_pop')
    else:
        pass
    return meta


def _trace_affine_payload(rows: Sequence[LineRow], reg_m: int, up_to_idx: int) -> tuple[int, int, int | None]:
    """Trace reg_m backwards within the current block for simple affine offset R_base + imm."""
    reg_token = f'R{reg_m}'
    lookback = max(0, up_to_idx - 16)
    for idx in range(up_to_idx - 1, lookback - 1, -1):
        row = rows[idx]
        if row.family in ('BRA', 'RET', 'EXIT', 'BSSY', 'BSYNC', 'JMP', 'CALL'):
            break
        else:
            pass
        parts = [p.strip() for p in row.operands.split(',')]
        if not parts or parts[0] != reg_token:
            continue
        else:
            pass
        if row.family == 'VIADD' and len(parts) == 3:
            src = parts[1].replace('.reuse', '')
            imm = _parse_int_literal(parts[2])
            src_m = GPR_RE.fullmatch(src)
            if src_m is not None and imm is not None:
                return int(src_m.group(1)), imm, idx
            else:
                return reg_m, 0, None
        elif row.family == 'IADD3' and len(parts) == 4 and parts[3] == 'RZ':
            src = parts[1].replace('.reuse', '')
            imm = _parse_int_literal(parts[2])
            src_m = GPR_RE.fullmatch(src)
            if src_m is not None and imm is not None:
                return int(src_m.group(1)), imm, idx
            else:
                return reg_m, 0, None
        elif row.family == 'MOV' and len(parts) == 2:
            src = parts[1].replace('.reuse', '')
            src_m = GPR_RE.fullmatch(src)
            if src_m is not None:
                return int(src_m.group(1)), 0, idx
            else:
                return reg_m, 0, None
        else:
            return reg_m, 0, None
    return reg_m, 0, None


def _reg_read_after(rows: Sequence[LineRow], reg_m: int, start_idx: int, limit: int = 24) -> bool:
    reg_token = f'R{reg_m}'
    for idx in range(start_idx, min(len(rows), start_idx + limit)):
        row = rows[idx]
        parts = [p.strip().replace('.reuse', '') for p in row.operands.split(',')]
        if not parts:
            continue
        else:
            pass
        reads = parts[1:] if row.family not in ('STG', 'STS', 'STL', 'ST') else parts
        if any(GPR_RE.search(tok) is not None and reg_token in tok for tok in reads):
            return True
        elif row.family not in ('STG', 'STS', 'STL', 'ST') and parts[0] == reg_token and row.predicate is None:
            return False
        else:
            pass
    return False


def detect_markers_in_m(
    rows_m: Sequence[LineRow],
    meta_by_id: dict[int, tuple[str, str]],
) -> tuple[list[DetectedMarker], set[int]]:
    """Detect AIKET sentinel markers or legacy IKET marker spans in M."""
    markers: list[DetectedMarker] = []
    marker_indices: set[int] = set()

    # Pass 1: Lightweight AIKET pmevent.mask sentinels (PMTRIG 0x101..0x13f).
    for idx, row in enumerate(rows_m):
        if row.family != 'PMTRIG':
            continue
        else:
            pass
        imm = _parse_int_literal(row.operands)
        if imm is None or not (AIKET_PMTRIG_BASE + 1 <= imm <= AIKET_PMTRIG_BASE + 63):
            continue
        else:
            pass
        marker_id = imm - AIKET_PMTRIG_BASE
        expected_magic = AIKET_PAYLOAD_MAGIC_BASE | marker_id
        span_indices = [idx]
        payload_reg_m: int | None = None
        payload_base_reg_m: int | None = None
        payload_addend = 0
        if row.predicate is not None:
            pred_name = row.predicate.lstrip('@!')
            for back in range(idx - 1, max(-1, idx - 16), -1):
                cand = rows_m[back]
                if cand.family == 'ISETP' and cand.operands.startswith(f'{pred_name},'):
                    parts = [p.strip() for p in cand.operands.split(',')]
                    if len(parts) >= 4:
                        magic_val = _parse_int_literal(parts[3])
                        if magic_val == expected_magic or (magic_val is not None and (magic_val & 0xFFFFFFFF) == expected_magic):
                            span_indices.append(back)
                            src_m = GPR_RE.fullmatch(parts[2].replace('.reuse', ''))
                            if src_m is not None:
                                payload_reg_m = int(src_m.group(1))
                                base_r, addend, def_idx = _trace_affine_payload(rows_m, payload_reg_m, back)
                                payload_base_reg_m = base_r
                                payload_addend = addend
                                if def_idx is not None and not _reg_read_after(rows_m, payload_reg_m, back + 1):
                                    span_indices.append(def_idx)
                                else:
                                    pass
                            else:
                                pass
                            break
                        else:
                            pass
                    else:
                        pass
                else:
                    pass
        else:
            pass
        marker_indices.update(span_indices)
        phase, name = meta_by_id.get(marker_id, ('point', f'site_{marker_id}'))
        start_idx = min(span_indices)
        markers.append(DetectedMarker(
            marker_id=marker_id,
            name=name,
            phase=phase,
            start_index=start_idx,
            end_index=idx,
            anchor_after_index=idx + 1,
            marker_pc_m=rows_m[start_idx].pc,
            payload_reg_m=payload_reg_m,
            payload_base_reg_m=payload_base_reg_m,
            payload_addend=payload_addend,
            marker_user_stack=row.user_stack,
            source_kind='aiket_sentinel',
        ))

    if markers:
        return markers, marker_indices
    else:
        pass

    # Pass 2: Legacy iket-cuda marker windows (CS2R.32 SR_GLOBALTIMERLO + STS [UR*] + PMTRIG).
    next_id = 1
    idx = 0
    while idx < len(rows_m):
        row = rows_m[idx]
        if row.family == 'CS2R' and 'SR_GLOBALTIMERLO' in row.operands:
            # Verify an STS [UR...] + PMTRIG follows within 10 instructions (classic IKET record).
            pmtrig_idx: int | None = None
            sts_payload_reg: int | None = None
            has_sts_ur = False
            event_code: int | None = None
            for fwd in range(idx + 1, min(len(rows_m), idx + 12)):
                cand = rows_m[fwd]
                if cand.family == 'STS' and ('[UR' in cand.operands or '[R' in cand.operands):
                    has_sts_ur = True
                    if '+0x4]' in cand.operands:
                        parts = [p.strip() for p in cand.operands.split(',')]
                        if len(parts) >= 2:
                            m_reg = GPR_RE.fullmatch(parts[1].replace('.reuse', ''))
                            if m_reg is not None:
                                sts_payload_reg = int(m_reg.group(1))
                            else:
                                pass
                        else:
                            pass
                    else:
                        pass
                elif cand.family == 'PMTRIG':
                    pmtrig_idx = fwd
                    event_code = _parse_int_literal(cand.operands)
                    break
                else:
                    pass
            if has_sts_ur and pmtrig_idx is not None:
                start_idx = idx
                if start_idx > 0 and rows_m[start_idx - 1].family == 'ELECT' and rows_m[start_idx - 1].is_iket_frame:
                    start_idx -= 1
                else:
                    pass
                for k in range(start_idx, pmtrig_idx + 1):
                    marker_indices.add(k)
                payload_base_reg_m: int | None = None
                payload_addend = 0
                if sts_payload_reg is not None:
                    base_r, addend, _ = _trace_affine_payload(rows_m, sts_payload_reg, start_idx)
                    payload_base_reg_m = base_r
                    payload_addend = addend
                else:
                    pass
                user_stack = row.user_stack
                if not user_stack and start_idx > 0:
                    user_stack = rows_m[start_idx - 1].user_stack
                else:
                    pass
                markers.append(DetectedMarker(
                    marker_id=next_id,
                    name=f'iket_site_{next_id}' if event_code is None else f'iket_evt_{event_code}_{next_id}',
                    phase='point',
                    start_index=start_idx,
                    end_index=pmtrig_idx,
                    anchor_after_index=pmtrig_idx + 1,
                    marker_pc_m=rows_m[start_idx].pc,
                    payload_reg_m=sts_payload_reg,
                    payload_base_reg_m=payload_base_reg_m,
                    payload_addend=payload_addend,
                    marker_user_stack=user_stack,
                    source_kind='iket_marker',
                ))
                next_id += 1
                idx = pmtrig_idx + 1
                continue
            else:
                pass
        else:
            pass
        idx += 1

    return markers, marker_indices


def _row_weight(row: LineRow) -> float:
    base = 2.0 if row.family in HIGH_SIGNAL_FAMILIES else 1.0
    if row.const_offsets:
        return base + 0.5
    else:
        return base


def _call_stack_similarity(a: tuple[tuple[str, int], ...], b: tuple[tuple[str, int], ...]) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    # Compare from outermost to innermost (tail match).
    if a[-1] == b[-1]:
        common = 0
        for fa, fb in zip(reversed(a), reversed(b)):
            if fa == fb:
                common += 1
            else:
                break
        return 0.45 + 0.50 * (common / max(len(a), len(b)))
    elif a[0][0] == b[0][0]:
        dist = abs(a[0][1] - b[0][1])
        return 0.72 * math.exp(-dist / 4.0)
    else:
        return 0.0


def _window_similarity(
    m_rows: Sequence[LineRow],
    u_rows: Sequence[LineRow],
    u_start: int,
    direction: int,
) -> float:
    """Compare up to len(m_rows) structural signatures with small scheduling slack."""
    if not m_rows:
        return 0.5
    total_w = 0.0
    matched_w = 0.0
    used_u: set[int] = set()
    for step, m_row in enumerate(m_rows):
        w = _row_weight(m_row) * (1.5 if step == 0 else 1.0)
        total_w += w
        best_local = 0.0
        best_u: int | None = None
        for slack in (0, 1, -1, 2, -2, 3):
            u_idx = u_start + direction * (step + slack)
            if not (0 <= u_idx < len(u_rows)) or u_idx in used_u:
                continue
            else:
                pass
            u_row = u_rows[u_idx]
            penalty = 1.0 - 0.12 * abs(slack)
            if u_row.structural_sig == m_row.structural_sig:
                sim = 1.0 * penalty
            elif u_row.opcode == m_row.opcode:
                sim = 0.78 * penalty
            elif u_row.family == m_row.family:
                sim = 0.45 * penalty
            else:
                sim = 0.0
            if sim > best_local:
                best_local = sim
                best_u = u_idx
            else:
                pass
        if best_u is not None and best_local > 0.0:
            used_u.add(best_u)
            matched_w += w * best_local
        else:
            pass
    return matched_w / total_w if total_w > 0.0 else 0.0


def _build_coarse_anchor_map(m_clean: Sequence[LineRow], u_rows: Sequence[LineRow]) -> list[float]:
    """Compute approximate monotonic U index for every M_clean index."""
    m_tokens = [(r.opcode, r.user_stack[0] if r.user_stack else ('', 0)) for r in m_clean]
    u_tokens = [(r.opcode, r.user_stack[0] if r.user_stack else ('', 0)) for r in u_rows]
    matcher = difflib.SequenceMatcher(None, m_tokens, u_tokens, autojunk=False)
    anchors: list[tuple[int, int]] = []
    for block in matcher.get_matching_blocks():
        if block.size >= 2:
            anchors.append((block.a, block.b))
            anchors.append((block.a + block.size - 1, block.b + block.size - 1))
        else:
            pass
    if not anchors:
        scale = len(u_rows) / max(1, len(m_clean))
        return [i * scale for i in range(len(m_clean))]
    else:
        pass
    expected: list[float] = []
    a_ptr = 0
    for i in range(len(m_clean)):
        while a_ptr + 1 < len(anchors) and anchors[a_ptr + 1][0] <= i:
            a_ptr += 1
        left_m, left_u = anchors[a_ptr]
        if i <= left_m or a_ptr + 1 >= len(anchors):
            expected.append(float(max(0, min(len(u_rows) - 1, left_u + (i - left_m)))))
        else:
            right_m, right_u = anchors[a_ptr + 1]
            span = max(1, right_m - left_m)
            frac = (i - left_m) / span
            expected.append(left_u + frac * (right_u - left_u))
    return expected


def _infer_u_payload_register(
    m_clean: Sequence[LineRow],
    m_clean_anchor: int,
    u_rows: Sequence[LineRow],
    u_anchor: int,
    payload_base_reg_m: int,
) -> int | None:
    """Infer corresponding GPR in U by voting across nearby structurally-matched instructions."""
    votes: Counter[int] = Counter()
    m_lo = max(0, m_clean_anchor - 40)
    m_hi = min(len(m_clean), m_clean_anchor + 40)
    u_lo = max(0, u_anchor - 50)
    u_hi = min(len(u_rows), u_anchor + 50)
    for m_idx in range(m_lo, m_hi):
        m_row = m_clean[m_idx]
        if payload_base_reg_m not in m_row.gpr_operands:
            continue
        else:
            pass
        positions = [pos for pos, reg in enumerate(m_row.gpr_operands) if reg == payload_base_reg_m]
        rel = m_idx - m_clean_anchor
        best_u: LineRow | None = None
        best_sim = 0.0
        for u_idx in range(u_lo, u_hi):
            u_row = u_rows[u_idx]
            if u_row.opcode != m_row.opcode or len(u_row.gpr_operands) != len(m_row.gpr_operands):
                continue
            else:
                pass
            sim = 0.55 if u_row.structural_sig == m_row.structural_sig else 0.35
            sim += 0.30 * _call_stack_similarity(m_row.user_stack, u_row.user_stack)
            sim += 0.15 * math.exp(-abs((u_idx - u_anchor) - rel) / 10.0)
            if sim > best_sim:
                best_sim = sim
                best_u = u_row
            else:
                pass
        if best_u is not None and best_sim >= 0.65:
            weight = max(1, int(round(best_sim * 10)))
            for pos in positions:
                votes[best_u.gpr_operands[pos]] += weight
        else:
            pass
    if not votes:
        return None
    else:
        return votes.most_common(1)[0][0]


def match_sites_between_cubins(
    u_listing: str,
    m_listing: str,
    m_cubin_bytes: bytes,
    kernel: str,
    *,
    confidence_threshold: float = 0.72,
    margin_threshold: float = 0.05,
) -> dict[str, object]:
    """Deterministically match marker sites from M onto exact PCs and payloads in U."""
    u_rows = parse_line_info_listing(u_listing, kernel)
    m_rows = parse_line_info_listing(m_listing, kernel)
    meta_by_id = extract_aiket_site_metadata(m_cubin_bytes)
    markers, marker_indices = detect_markers_in_m(m_rows, meta_by_id)
    if not markers:
        raise ValueError(
            'No AIKET sentinel markers (PMTRIG 0x101..0x13f) or legacy IKET markers found in M'
        )
    else:
        pass

    m_clean: list[LineRow] = []
    m_to_clean: dict[int, int] = {}
    for orig_idx, row in enumerate(m_rows):
        if orig_idx not in marker_indices:
            m_to_clean[orig_idx] = len(m_clean)
            m_clean.append(row)
        else:
            pass

    expected_u_map = _build_coarse_anchor_map(m_clean, u_rows)
    radius = max(32.0, 0.05 * len(u_rows))

    matched_sites: list[MatchedSite] = []
    for seq_num, marker in enumerate(markers, start=1):
        # Find first non-marker instruction at or after marker.anchor_after_index.
        clean_after: int | None = None
        for probe_idx in range(marker.anchor_after_index, len(m_rows)):
            if probe_idx in m_to_clean:
                clean_after = m_to_clean[probe_idx]
                break
            else:
                pass
        if clean_after is None:
            clean_after = len(m_clean) - 1
        else:
            pass

        after_window = m_clean[clean_after:min(len(m_clean), clean_after + 8)]
        before_window = list(reversed(m_clean[max(0, clean_after - 8):clean_after]))
        after_stack = after_window[0].user_stack if after_window else ()
        before_stack = before_window[0].user_stack if before_window else ()
        expected_u = expected_u_map[clean_after]

        scored: list[tuple[float, int]] = []
        for u_idx in range(len(u_rows)):
            after_sim = _window_similarity(after_window, u_rows, u_idx, +1)
            before_sim = _window_similarity(before_window, u_rows, u_idx - 1, -1) if u_idx > 0 else 0.0
            sass_score = 0.32 * after_sim + 0.23 * before_sim

            u_after_stack = u_rows[u_idx].user_stack
            u_before_stack = u_rows[u_idx - 1].user_stack if u_idx > 0 else ()
            stack_after_sim = _call_stack_similarity(after_stack, u_after_stack)
            stack_before_sim = _call_stack_similarity(before_stack, u_before_stack)
            boundary_bonus = 0.0
            if marker.marker_user_stack and u_after_stack and u_before_stack:
                m_file, m_line = marker.marker_user_stack[0]
                if u_before_stack[0][0] == m_file and u_after_stack[0][0] == m_file:
                    if u_before_stack[0][1] <= m_line <= u_after_stack[0][1]:
                        boundary_bonus = 0.08
                    else:
                        pass
                else:
                    pass
            else:
                pass
            line_score = min(0.35, 0.20 * stack_after_sim + 0.12 * stack_before_sim + boundary_bonus)
            prox_score = 0.10 * math.exp(-abs(u_idx - expected_u) / radius)
            total = sass_score + line_score + prox_score
            scored.append((total, u_idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_u_idx = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        margin = best_score - second_score
        needs_review = best_score < confidence_threshold or margin < margin_threshold

        u_payload_reg: int | None = None
        if marker.payload_base_reg_m is not None:
            u_payload_reg = _infer_u_payload_register(
                m_clean, clean_after, u_rows, best_u_idx, marker.payload_base_reg_m
            )
            if u_payload_reg is None:
                needs_review = True
            else:
                pass
        else:
            pass

        reason_parts: list[str] = []
        if best_score < confidence_threshold:
            reason_parts.append(f'low confidence ({best_score:.3f} < {confidence_threshold:.2f})')
        else:
            pass
        if margin < margin_threshold:
            reason_parts.append(f'narrow margin ({margin:.3f} < {margin_threshold:.2f})')
        else:
            pass
        if marker.payload_base_reg_m is not None and u_payload_reg is None:
            reason_parts.append(f'unresolved payload register R{marker.payload_base_reg_m}')
        else:
            pass
        reason = '; '.join(reason_parts) if reason_parts else 'deterministic unique match'

        top_candidates = tuple(
            MatchCandidate(
                original_pc=u_rows[u_i].pc,
                score=round(sc, 4),
                opcode=u_rows[u_i].opcode,
                call_stack=u_rows[u_i].user_stack,
            )
            for sc, u_i in scored[:3]
        )
        matched_sites.append(MatchedSite(
            site_id=seq_num,
            name=marker.name,
            phase=marker.phase,
            original_pc=u_rows[best_u_idx].pc,
            marker_pc_m=marker.marker_pc_m,
            payload_register=u_payload_reg,
            payload_addend=marker.payload_addend,
            confidence=round(best_score, 4),
            margin=round(margin, 4),
            needs_review=needs_review,
            reason=reason,
            source_kind=marker.source_kind,
            candidates=top_candidates,
        ))

    review_count = sum(1 for s in matched_sites if s.needs_review)
    return {
        'kernel': kernel,
        'extra_registers': 0,
        'matching_summary': {
            'total_sites': len(matched_sites),
            'auto_resolved': len(matched_sites) - review_count,
            'needs_review': review_count,
            'u_instructions': len(u_rows),
            'm_instructions': len(m_rows),
            'm_clean_instructions': len(m_clean),
        },
        'sites': [
            {
                'site_id': s.site_id,
                'original_pc': s.original_pc,
                'name': s.name,
                'phase': s.phase,
                'meaning': f'{s.name} {s.phase}',
                'payload_register': s.payload_register,
                'payload_addend': s.payload_addend,
                'matching': {
                    'marker_pc_m': s.marker_pc_m,
                    'source_kind': s.source_kind,
                    'confidence': s.confidence,
                    'margin': s.margin,
                    'needs_review': s.needs_review,
                    'reason': s.reason,
                    'top_candidates': [
                        {
                            'original_pc': c.original_pc,
                            'score': c.score,
                            'opcode': c.opcode,
                            'call_stack': [f'{f}:{ln}' for f, ln in c.call_stack],
                        }
                        for c in s.candidates
                    ],
                },
            }
            for s in matched_sites
        ],
    }


def match_cubin_files(
    u_cubin: Path,
    m_cubin: Path,
    output: Path,
    *,
    kernel: str | None = None,
    audit_ranges: bool = False,
) -> dict[str, object]:
    """Run nvdisasm on U and M, match all sites, and write sites.json."""
    u_bytes = u_cubin.read_bytes()
    m_bytes = m_cubin.read_bytes()
    kernel_name = kernel if kernel is not None else discover_single_kernel(u_bytes)
    # Validate both cubins parse cleanly for kernel_name.
    Cubin.parse(u_bytes, kernel_name)
    Cubin.parse(m_bytes, kernel_name)
    u_listing = line_info_listing(u_cubin)
    m_listing = line_info_listing(m_cubin)
    plan = match_sites_between_cubins(u_listing, m_listing, m_bytes, kernel_name)
    if audit_ranges:
        audit_site_ranges(plan, parse_source_rows(u_listing, kernel_name))
    else:
        pass
    output.write_text(json.dumps(plan, indent=2) + '\n')
    return plan
