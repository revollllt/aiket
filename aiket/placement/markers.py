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


def _line_prefix(code: str, offset: int) -> str:
    start = code.rfind('\n', 0, offset) + 1
    while start >= 2 and code[start - 2] == '\\':
        start = code.rfind('\n', 0, start - 1) + 1
    return code[start:offset].lstrip()


def _require_direct_event(code: str, offset: int, path: Path, line: int) -> None:
    """Without preprocessing, a disabled declaration or call cannot be distinguished from a live one."""
    depth = 0
    for directive in re.finditer(r'(?m)^[ \t]*#[ \t]*(if|ifdef|ifndef|endif)\b', code[:offset]):
        depth += -1 if directive[1] == 'endif' else 1
    if depth or _line_prefix(code, offset).startswith('#'):
        raise ValueError(f'{path}:{line}: event declarations and calls cannot use macros or conditional compilation')


def _event_members(text: str, code: str, path: Path, scope: str, use: int, line: int) -> tuple[set[str], int]:
    """Resolve only the enum a marker references, leaving other C++ declarations untouched."""
    declarations = list(re.finditer(rf'\benum\s+class\s+{re.escape(scope)}\b', code))
    if not declarations:
        raise ValueError(f'{path}:{line}: unknown event type {scope!r}, declare enum class {scope} in this file')
    if len(declarations) != 1:
        raise ValueError(f'{path}:{line}: ambiguous event type {scope!r}, expected one enum class declaration')
    declaration = declarations[0]
    decl_line = code.count('\n', 0, declaration.start()) + 1
    _require_direct_event(code, declaration.start(), path, decl_line)
    body = re.match(r'\s*\{([^{}]*)\}\s*;', text[declaration.end():])
    if not body:
        raise ValueError(f'{path}:{decl_line}: expected a simple enum class {scope} {{ Name, ... }};')
    after = declaration.end() + body.end()
    if after > use:
        raise ValueError(f'{path}:{line}: declare enum class {scope} before its first event')
    members: set[str] = set()
    for raw in body[1].rstrip().removesuffix(',').split(','):
        member = raw.strip()
        if not re.fullmatch(r'[A-Za-z_]\w*', member):
            raise ValueError(f'{path}:{decl_line}: enum class {scope} requires plain member names, got {member!r}')
        if member in members:
            raise ValueError(f'{path}:{decl_line}: duplicate event member {scope}::{member}')
        members.add(member)
    # Clean builds strip the calls, so even an out-of-scope qualifier can compile.
    depth = 0
    for brace in re.finditer(r'[{}]', code[after:]):
        depth += 1 if brace[0] == '{' else -1
        if depth < 0:
            return members, after + brace.start()
    return members, len(code)


def _marker_calls(text: str, code: str, path: Path) -> Iterator[tuple[NamedMarker, str | None]]:
    """Read direct calls with an optional enum qualifier while retaining source positions."""
    phases = {'BEGIN': 'start', 'START': 'start', 'END': 'end', 'INSTANT': 'mark', 'POINT': 'mark', 'SYNC': 'sync'}
    previous_end = 0
    for call in re.finditer(r'\bAIKET_(BEGIN|START|END|INSTANT|POINT|SYNC)\s*\(', code):
        line = code.count('\n', 0, call.start()) + 1
        prefix = _line_prefix(code, call.start())
        if prefix.startswith('#'):
            if call[1] in ('BEGIN', 'INSTANT') and not re.fullmatch(r'#\s*define\s*', prefix):
                raise ValueError(f'{path}:{line}: use direct event calls outside preprocessor macros')
            continue
        if call.start() < previous_end:
            raise ValueError(f'{path}:{line}: nested marker call')
        close = closing_offset(code, call.end() - 1, path)
        previous_end = close + 1
        args = text[call.end():close].rstrip()
        parsed = re.fullmatch(r'\s*(?:"([^"\\\n]+)"|(?:([A-Za-z_]\w*)\s*::\s*)?([A-Za-z_]\w*))'
                              r'(?:\s*,\s*(.+))?', args, re.DOTALL)
        if not parsed:
            raise ValueError(f'{path}:{line}: expected a marker name and optional payload expression')
        literal, scope, member, payload = parsed.groups()
        name = literal or member
        if call[1] in ('BEGIN', 'INSTANT') and not scope:
            raise ValueError(f'{path}:{line}: AIKET_{call[1]} requires a qualified event such as Event::Name')
        if scope and call[1] not in ('BEGIN', 'END', 'INSTANT'):
            raise ValueError(f'{path}:{line}: use AIKET_BEGIN, AIKET_END or AIKET_INSTANT for scoped events')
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
        payload_line = line + text.count('\n', call.start(), call.end() + parsed.start(4)) if payload else line
        yield NamedMarker(call.start(), close + 1, line, name, phases[call[1]], payload, payload_line), scope


def named_markers(text: str, code: str, path: Path, *,
                  owners: dict[str, tuple[Path, str] | None] | None = None) -> Iterator[NamedMarker]:
    """Resolve scoped event labels before either backend assigns numeric site IDs."""
    # Only the member label survives in a capture. Keep it unambiguous across all scanned files.
    if owners is None:
        owners = {}
    enums: dict[str, tuple[set[str], int]] = {}
    kinds: dict[str, str] = {}
    pending: dict[str, int] = {}
    for marker, scope in _marker_calls(text, code, path):
        name, line = marker.name, marker.line
        owner = (path, scope) if scope else None
        if owners.setdefault(name, owner) != owner:
            raise ValueError(f'{path}:{line}: ambiguous event label {name!r}, use distinct member and marker names')
        if scope:
            _require_direct_event(code, marker.start, path, line)
            if scope not in enums:
                enums[scope] = _event_members(text, code, path, scope, marker.start, line)
            members, end = enums[scope]
            if marker.start >= end:
                raise ValueError(f'{path}:{line}: enum class {scope} is out of scope')
            if name not in members:
                raise ValueError(f'{path}:{line}: unknown event {scope}::{name}')
            if len(name.encode()) > 128:
                raise ValueError(f'{path}:{line}: event name longer than 128 bytes')
            kind = 'instant' if marker.phase == 'mark' else 'range'
            if kinds.setdefault(name, kind) != kind:
                raise ValueError(f'{path}:{line}: {scope}::{name} cannot be both a range and an instant')
            if marker.phase == 'start':
                if name in pending:
                    raise ValueError(f'{path}:{line}: {scope}::{name} already started on line {pending[name]}')
                pending[name] = line
            elif marker.phase == 'end' and pending.pop(name, None) is None:
                raise ValueError(f'{path}:{line}: unmatched end for {scope}::{name}')
        yield marker
    if pending:
        name, line = next(iter(pending.items()))
        raise ValueError(f'{path}:{line}: unclosed start for {name!r}')
