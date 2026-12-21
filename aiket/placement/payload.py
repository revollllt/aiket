"""Bind constants, explicit registers and induction variables to source probes."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import cast

from ..isa import arch_spec
from ..lineinfo import SourceRow
from ..operands import decode_register_instruction

PAYLOAD_OVERRIDE_RE = re.compile(
    r'^([^=]+)=(U?R)(\d+)(?:([+-](?:0x[0-9a-fA-F]+|\d+)))?$'
)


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


UIADD3_SELF_INC_RE = re.compile(
    r'^UR(\d+),\s*(?:(?:UP\d+|UPT),\s*){0,2}UR\1,\s*(-?(?:0x[0-9a-fA-F]+|\d+)),\s*URZ$'
)
IADD3_SELF_INC_RE = re.compile(
    r'^R(\d+),\s*(?:(?:P\d+|PT),\s*){0,2}R\1,\s*(-?(?:0x[0-9a-fA-F]+|\d+)),\s*RZ$'
)
VIADD_SELF_INC_RE = re.compile(
    r'^R(\d+),\s*R\1,\s*(-?(?:0x[0-9a-fA-F]+|\d+))$'
)
UMOV_INIT_RE = re.compile(r'^UR(\d+),\s*(URZ|-?(?:0x[0-9a-fA-F]+|\d+))$')
MOV_INIT_RE = re.compile(r'^R(\d+),\s*(RZ|-?(?:0x[0-9a-fA-F]+|\d+))$')
IMAD_MOV_INIT_RE = re.compile(r'^R(\d+),\s*RZ,\s*RZ,\s*(RZ|-?(?:0x[0-9a-fA-F]+|\d+))$')


ANY_FOR_VAR_RE = re.compile(r'\bfor\s*\([^;]*\b([A-Za-z_]\w*)\s*=')


def read_source_lines_cached(fpath: str, cache: dict[str, list[str]]) -> list[str]:
    if fpath not in cache:
        p = Path(fpath)
        cache[fpath] = p.read_text(errors='replace').splitlines() if p.is_file() else []
    return cache[fpath]


def find_for_loop_init_line(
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
                src_lines = read_source_lines_cached(fpath, file_cache)
                if 1 <= lno <= len(src_lines):
                    m = for_re.search(src_lines[lno - 1])
                    if m is not None:
                        return fpath, lno, int(m.group(1), 0), in_body
    return None


def row_belongs_to_other_for_var(
    row: SourceRow,
    payload_expr: str,
    file_cache: dict[str, list[str]],
) -> bool:
    for fpath, lno in row.frames:
        src_lines = read_source_lines_cached(fpath, file_cache)
        if 1 <= lno <= len(src_lines):
            m = ANY_FOR_VAR_RE.search(src_lines[lno - 1])
            if m is not None and m.group(1) != payload_expr:
                return True
    return False


def infer_single_loop_payload_register(
    rows: Sequence[SourceRow], text_bytes: bytes,
    site_pc: int,
    loop_head: int,
    loop_tail: int,
    inner_loops: Sequence[tuple[int, int]],
    payload_expr: str,
) -> tuple[str, int, int, str] | None:
    """Try to infer a unique constant-step induction register for one enclosing loop."""
    file_cache: dict[str, list[str]] = {}
    for_hit = find_for_loop_init_line(rows, loop_head, loop_tail, inner_loops, payload_expr, file_cache)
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
            m = UMOV_INIT_RE.fullmatch(row.operands)
            if m is not None:
                val = 0 if m.group(2) == 'URZ' else int(m.group(2), 0)
                preheader_inits[('UR', int(m.group(1)))] = val
        elif row.opcode == 'MOV':
            m = MOV_INIT_RE.fullmatch(row.operands)
            if m is not None:
                val = 0 if m.group(2) == 'RZ' else int(m.group(2), 0)
                preheader_inits[('R', int(m.group(1)))] = val
        elif row.opcode.startswith('IMAD.MOV'):
            m = IMAD_MOV_INIT_RE.fullmatch(row.operands)
            if m is not None:
                val = 0 if m.group(2) == 'RZ' else int(m.group(2), 0)
                preheader_inits[('R', int(m.group(1)))] = val

    # Candidate constant-step self-increments inside [loop_head .. loop_tail],
    # excluding increments belonging strictly to nested inner loops or other for-loops.
    on_for_line: list[tuple[str, int, int, int]] = []  # (kind, reg, inc_pc, step)
    any_in_loop: list[tuple[str, int, int, int]] = []
    for row in rows:
        if not (loop_head <= row.pc <= loop_tail):
            continue
        if any(ih <= row.pc <= it for ih, it in inner_loops):
            continue
        if row_belongs_to_other_for_var(row, payload_expr, file_cache):
            continue
        cand: tuple[str, int, int, int] | None = None
        if row.opcode == 'UIADD3':
            m = UIADD3_SELF_INC_RE.fullmatch(row.operands)
            if m is not None:
                cand = ('UR', int(m.group(1)), row.pc, int(m.group(2), 0))
        elif row.opcode == 'IADD3':
            m = IADD3_SELF_INC_RE.fullmatch(row.operands)
            if m is not None:
                cand = ('R', int(m.group(1)), row.pc, int(m.group(2), 0))
        elif row.opcode == 'VIADD':
            m = VIADD_SELF_INC_RE.fullmatch(row.operands)
            if m is not None:
                cand = ('R', int(m.group(1)), row.pc, int(m.group(2), 0))
        if cand is None or cand[3] == 0:
            continue
        if preheader_inits.get((cand[0], cand[1])) != init_val:
            continue
        any_in_loop.append(cand)
        if any(fp == for_path and ln == for_line for fp, ln in row.frames):
            on_for_line.append(cand)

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


def infer_loop_payload_register(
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
        hit = infer_single_loop_payload_register(
            rows, text_bytes, site_pc, loop_head, loop_tail, inner_loops, payload_expr
        )
        if hit is not None:
            return hit
    return None


def apply_payload_binding(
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
    inferred = infer_loop_payload_register(rows, text_bytes, int(cast(int | str, site['original_pc'])), enc_loops, payload_expr)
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
