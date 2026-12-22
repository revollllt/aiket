"""Bind constants, explicit registers and induction variables to source probes."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import cast

from ..isa import arch_spec
from ..isa.lineinfo import SourceRow
from ..isa.operands import decode_register_instruction

PAYLOAD_OVERRIDE_RE = re.compile(
    r'^([^=]+)=(?:(mem_addr)|(U?R)(\d+)(?::(U?R)(\d+))?(?:([+-](?:0x[0-9a-fA-F]+|\d+)))?)$'
)
MEM_ADDR_OPERAND_RE = re.compile(
    r'^(?:desc\[UR\d+\])?\[(U?R)(\d+)(\.64)?(?:\s*([+-]\s*(?:0x[0-9a-fA-F]+|\d+)))?\]$'
)
MEM_ADDR_OPCODE_PREFIXES = frozenset({
    'LD', 'LDG', 'LDL', 'LDS', 'LDSM', 'LDGSTS', 'LDC', 'LDCU',
    'ST', 'STG', 'STL', 'STS', 'STSM',
    'ATOM', 'ATOMG', 'ATOMS', 'RED', 'REDG', 'REDS',
    'UTMALDG', 'UTMASTG', 'UTMACCTL', 'UTMAPF', 'CCTL', 'CCTLL',
})
PRED_PREFIX_RE = re.compile(r'^@!?U?P\d+\s+')


@dataclass(frozen=True)
class PayloadOverride:
    name: str
    reg_kind: str  # 'R' | 'UR' | 'MEM_ADDR'
    reg_num: int = 0
    addend: int = 0
    width: int = 32  # 32 | 64

    def validate_register(self, arch: int) -> None:
        if self.reg_kind == 'MEM_ADDR':
            return
        limit = arch_spec(arch).max_encodable_ur if self.reg_kind == 'UR' else 254
        if self.width == 64:
            if self.reg_num % 2 != 0 or not 0 <= self.reg_num + 1 <= limit:
                raise ValueError(
                    f'Invalid 64-bit --payload register pair for SM{arch}: '
                    f'{self.reg_kind}{self.reg_num}:{self.reg_kind}{self.reg_num + 1}'
                )
        elif not 0 <= self.reg_num <= limit:
            raise ValueError(f'Invalid --payload register for SM{arch}: {self.reg_kind}{self.reg_num} out of range')


def resolve_mem_addr_operand(insn_text: str, *, arch: int = 90) -> tuple[str, int, int, int]:
    """Extract (reg_kind, base_reg, imm_offset, width_bits) from a SASS memory instruction."""
    body = PRED_PREFIX_RE.sub('', insn_text.strip().rstrip(';').strip())
    parts = body.split(None, 1)
    if len(parts) < 2:
        raise ValueError(f'Cannot resolve mem_addr operand from SASS instruction {insn_text!r}')
    base_opcode = parts[0].split('.', 1)[0].upper()
    if base_opcode not in MEM_ADDR_OPCODE_PREFIXES:
        raise ValueError(
            f'Unsupported instruction {parts[0]!r} for mem_addr payload (expected a memory load/store/atomic instruction)'
        )
    operands = [tok.strip() for tok in parts[1].split(',')]
    matches: list[tuple[str, str, str, str]] = []
    for op in operands:
        m = MEM_ADDR_OPERAND_RE.fullmatch(op)
        if m is not None:
            matches.append((m.group(1), m.group(2), m.group(3) or '', m.group(4) or ''))
        elif '[' in op and not op.startswith('desc['):
            raise ValueError(
                f'Unsupported compound or indirect mem_addr operand {op!r} in SASS instruction {insn_text!r}'
            )
    if len(matches) != 1:
        raise ValueError(
            f'Cannot uniquely resolve mem_addr operand from SASS instruction {insn_text!r} '
            f'(found {len(matches)} address operand(s))'
        )
    kind, reg_s, is_64, off_s = matches[0]
    reg_num = int(reg_s)
    width = 64 if is_64 else 32
    offset = int(off_s.replace(' ', ''), 0) if off_s else 0
    PayloadOverride('mem_addr', kind, reg_num, offset, width).validate_register(arch)
    return kind, reg_num, offset, width


def parse_payload_override(spec: str, *, arch: int = 90) -> PayloadOverride:
    """Parse `NAME=R<n>[±A]`, `NAME=R<e>:R<o>[±A]`, `NAME=UR<n>[:UR<o>][±A]`, or `NAME=mem_addr`."""
    match = PAYLOAD_OVERRIDE_RE.fullmatch(spec.strip())
    if match is None:
        raise ValueError(
            f'Invalid --payload spec {spec!r}; expected NAME=R<n>[±A], NAME=UR<n>[±A], '
            f'NAME=R<even>:R<odd>[±A], NAME=UR<even>:UR<odd>[±A], or NAME=mem_addr'
        )
    name = match.group(1).strip()
    if not name:
        raise ValueError(f'Empty --payload name in {spec!r}')
    if match.group(2) == 'mem_addr':
        return PayloadOverride(name, 'MEM_ADDR', 0, 0, 64)
    reg_kind = match.group(3)
    reg_num = int(match.group(4))
    width = 32
    if match.group(5) is not None:
        hi_kind = match.group(5)
        hi_num = int(match.group(6))
        if hi_kind != reg_kind or hi_num != reg_num + 1 or reg_num % 2 != 0:
            raise ValueError(
                f'64-bit payload register pair must be consecutive even:odd in {spec!r}'
            )
        width = 64
    addend = int(match.group(7), 0) if match.group(7) is not None else 0
    override = PayloadOverride(name, reg_kind, reg_num, addend, width)
    override.validate_register(arch)
    return override


def resolve_explicit_payload_expr(
    expr: str,
    insn_text: str,
    *,
    arch: int = 90,
) -> tuple[int | None, int | None, int, int, str]:
    """Resolve `R<n>`, `UR<n>`, `R<e>:R<o>`, `UR<e>:UR<o>`, or `mem_addr` against one SASS row."""
    override = parse_payload_override(f'_={expr.strip()}', arch=arch)
    if override.reg_kind == 'MEM_ADDR':
        kind, reg_num, addend, width = resolve_mem_addr_operand(insn_text, arch=arch)
        add_str = f' {addend:+d}' if addend else ''
        pair_str = f'{kind}{reg_num}:{kind}{reg_num + 1}' if width == 64 else f'{kind}{reg_num}'
        note = f'{pair_str}{add_str} (mem_addr from {insn_text.strip()})'
        return (reg_num if kind == 'R' else None, reg_num if kind == 'UR' else None, addend, width, note)
    add_str = f' {override.addend:+d}' if override.addend else ''
    pair_str = (f'{override.reg_kind}{override.reg_num}:{override.reg_kind}{override.reg_num + 1}'
                if override.width == 64 else f'{override.reg_kind}{override.reg_num}')
    note = f'{pair_str}{add_str} (explicit payload_expr)'
    return (override.reg_num if override.reg_kind == 'R' else None,
            override.reg_num if override.reg_kind == 'UR' else None,
            override.addend, override.width, note)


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
        if override.reg_kind == 'MEM_ADDR':
            pc = int(cast(int | str, site['original_pc']))
            row_map = {row.pc: row.text for row in rows}
            if pc not in row_map:
                raise ValueError(f'Cannot resolve mem_addr at unknown PC {pc:#x}')
            kind, reg_num, addend, width = resolve_mem_addr_operand(row_map[pc])
            site['payload_register'] = reg_num if kind == 'R' else None
            site['payload_ur'] = reg_num if kind == 'UR' else None
            site['payload_addend'] = addend
            site['payload_width'] = width
            add_str = f' {addend:+d}' if addend else ''
            pair_str = f'{kind}{reg_num}:{kind}{reg_num + 1}' if width == 64 else f'{kind}{reg_num}'
            res['payload_resolution'] = f'{pair_str}{add_str} (CLI --payload mem_addr)'
            return
        if override.reg_kind == 'UR':
            site['payload_ur'] = override.reg_num
            site['payload_register'] = None
        else:
            site['payload_register'] = override.reg_num
            site['payload_ur'] = None
        site['payload_addend'] = override.addend
        if override.width != 32:
            site['payload_width'] = override.width
        add_str = f' {override.addend:+d}' if override.addend else ''
        pair_str = (f'{override.reg_kind}{override.reg_num}:{override.reg_kind}{override.reg_num + 1}'
                    if override.width == 64 else f'{override.reg_kind}{override.reg_num}')
        res['payload_resolution'] = f'{pair_str}{add_str} (CLI --payload override)'
        return
    if not payload_expr:
        return
    stripped_expr = payload_expr.strip()
    if stripped_expr == 'mem_addr' or PAYLOAD_OVERRIDE_RE.fullmatch(f'_={stripped_expr}') is not None:
        pc = int(cast(int | str, site['original_pc']))
        row_map = {row.pc: row.text for row in rows}
        if pc not in row_map:
            raise ValueError(f'Cannot resolve payload {stripped_expr!r} at unknown PC {pc:#x}')
        reg_num, ur_num, addend, width, note = resolve_explicit_payload_expr(stripped_expr, row_map[pc])
        site['payload_register'] = reg_num
        site['payload_ur'] = ur_num
        site['payload_addend'] = addend
        if width != 32:
            site['payload_width'] = width
        res['payload_resolution'] = note
        return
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
