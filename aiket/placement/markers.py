"""CUDA marker calls and embedded site declarations shared by both backends."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import re

from ..isa.elf import discover_single_kernel
from .sites import MAX_STANDALONE_SITES, WARP_HEADER_BYTES, WARP_RECORD_BYTES

AIKET_SITE_META_RE = re.compile(rb'AIKET_SITE:(\d+):([a-zA-Z_]+):([^\x00]{1,128})\x00')


def source_report(image: bytes, kernel: str | None = None) -> dict[str, object]:
    """Read the declarations emitted by the CUDA recorder."""
    capacities = set(re.findall(rb'AIKET_SOURCE_CAPACITY:([1-9][0-9]*)\x00', image))
    if len(capacities) != 1:
        raise ValueError('Compile the cubin with one decimal -DAIKET_SOURCE_CAPACITY=N')
    capacity = int(capacities.pop())
    payload_sites = {int(site) for site in re.findall(rb'AIKET_PAYLOAD:(\d+)\x00', image)}
    sites: dict[int, dict[str, object]] = {}
    for match in AIKET_SITE_META_RE.finditer(image):
        site_id = int(match[1])
        if not 1 <= site_id <= MAX_STANDALONE_SITES:
            raise ValueError(f'Invalid source site ID {site_id}')
        site: dict[str, object] = dict(site_id=site_id, phase=match[2].decode(), name=match[3].decode(),
                                       has_payload=site_id in payload_sites)
        if sites.setdefault(site_id, site) != site:
            raise ValueError(f'Conflicting declarations for source site ID {site_id}')
    if not sites:
        raise ValueError('No AIKET site declarations found in source cubin')
    slab = WARP_HEADER_BYTES + (capacity + 2) * WARP_RECORD_BYTES
    return dict(
        backend='source_sm_clock', kernel=kernel or discover_single_kernel(image),
        capacity_per_warp=capacity, overflow_mode='stop', warp_slab_bytes=slab,
        warp_header_bytes=WARP_HEADER_BYTES, warp_record_bytes=WARP_RECORD_BYTES,
        sites=[sites[i] for i in sorted(sites)],
    )


@dataclass(frozen=True)
class NamedMarker:
    start: int
    end: int
    line: int
    name: str
    phase: str
    payload: str | None
    payload_line: int


def cuda_text(source: str) -> tuple[str, str]:
    """Blank comments, then literals too, preserving source offsets in both views."""
    tokens = re.compile(
        r'//[^\n]*|/\*.*?\*/|R"([^\s()\\]{0,16})\(.*?\)\1"|'
        r'"(?:\\.|[^"\\])*"|'
        r"'(?:\\.|[^'\\])'",
        re.DOTALL,
    )
    text = list(source)
    code = list(source)
    for match in tokens.finditer(source):
        blank = re.sub(r'[^\n]', ' ', match[0])
        code[match.start():match.end()] = blank
        if match[0].startswith('/'):
            text[match.start():match.end()] = blank
    return ''.join(text), ''.join(code)


def closing_offset(code: str, opening: int, path: Path) -> int:
    """Match a brace or parenthesis in the literal-free view."""
    left = code[opening]
    right = {'(': ')', '{': '}'}[left]
    depth = 1
    for index in range(opening + 1, len(code)):
        if code[index] == left:
            depth += 1
        elif code[index] == right:
            depth -= 1
            if depth == 0:
                return index
    line = code.count('\n', 0, opening) + 1
    raise ValueError(f'{path}:{line}: unclosed {left}')


def named_markers(text: str, code: str, path: Path) -> Iterator[NamedMarker]:
    phases = {'START': 'start', 'END': 'end', 'POINT': 'mark', 'SYNC': 'sync'}
    for call in re.finditer(r'\bAIKET_(START|END|POINT|SYNC)\s*\(', code):
        line = code.count('\n', 0, call.start()) + 1
        if code[code.rfind('\n', 0, call.start()) + 1:call.start()].lstrip().startswith('#'):
            continue
        close = closing_offset(code, call.end() - 1, path)
        args = text[call.end():close].rstrip()
        parsed = re.fullmatch(r'\s*(?:"([^"\\\n]+)"|([A-Za-z_]\w*))(?:\s*,\s*(.+))?', args, re.DOTALL)
        if not parsed:
            raise ValueError(f'{path}:{line}: expected a marker name and optional payload expression')
        payload = parsed[3]
        if call[1] == 'SYNC' and payload is not None:
            raise ValueError(f'{path}:{line}: AIKET_SYNC takes only a name')
        depth = commas = 0
        for token in code[call.end():close]:
            if token == '(':
                depth += 1
            elif token == ')':
                depth -= 1
            elif token == ',' and depth == 0:
                commas += 1
        if commas > 1:
            raise ValueError(f'{path}:{line}: expected one payload expression, parenthesize embedded commas')
        payload_line = line + text.count('\n', call.start(), call.end() + parsed.start(3)) if payload else line
        yield NamedMarker(call.start(), close + 1, line, parsed[1] or parsed[2], phases[call[1]], payload, payload_line)
