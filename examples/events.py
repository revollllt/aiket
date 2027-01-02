"""Resolve paired markers in short excerpts of inlined library code."""
from __future__ import annotations

import json
import re
from pathlib import Path

from aiket.placement.lines import parse_range_spec, scan_source_markers
from aiket.placement.markers import cuda_text


def event_ranges(source: Path) -> list[str]:
    """Preserve marker closure order, including nested ranges sharing an end."""
    ranges, points = scan_source_markers([source])
    if points:
        raise ValueError(f'Expected only paired events in {source}')
    copies: dict[str, list[str]] = json.loads(source.with_name('occurrences.json').read_text())
    if {r.name for r in ranges} != copies.keys():
        raise ValueError(f'Event names in {source} and occurrences.json must match')

    # A #line directive sets the original file and line of the next statement.
    # Inserted markers are on their own lines. Resume with #line after each
    # marker before including any more original code, even inside a parent.
    text, code = cuda_text(source.read_text())
    starts = {r.start_line for r in ranges}
    ends = {r.end_line for r in ranges}
    locations: dict[int, tuple[str, int]] = {}
    filename = ''
    line = 0
    depth = 0
    for index, (raw, tokens) in enumerate(zip(text.splitlines(), code.splitlines()), 1):
        if index in starts or index in ends:
            if not re.fullmatch(r'\s*AIKET_(?:BEGIN|END)\(Event::\w+\);\s*', tokens):
                raise ValueError(f'{source}:{index}: put one Event marker on its own line')
            depth += 1 if index in starts else -1
            filename = ''
        elif not depth:
            continue
        elif match := re.fullmatch(r'\s*#line\s+(\d+)\s+"([^"]+)"\s*', raw):
            line, filename = int(match[1]), match[2]
        else:
            if tokens.strip():
                if not filename:
                    raise ValueError(f'{source}:{index}: expected #line before original code')
                locations[index] = filename, line
            line += 1

    result: list[str] = []
    for spec in ranges:
        body = [loc for index, loc in locations.items() if spec.start_line < index < spec.end_line]
        if not body or len({file for file, _ in body}) != 1:
            raise ValueError(f'{spec.name} must enclose original lines from one file')
        file, first = body[0]
        last = body[-1][1]
        if not copies[spec.name]:
            raise ValueError(f'No compiled occurrences selected for {spec.name}')
        for pair in copies[spec.name]:
            start, end = pair.split('-')
            selector = f'{spec.name}={file}:{first}@{start}-{last}@{end}'
            parsed = parse_range_spec(selector)
            if parsed.start_total is None or parsed.end_total is None:
                raise ValueError(f'Expected checked occurrences for {spec.name}')
            result.append(selector)
    return result
