"""Offline HTML reports and selections over standalone capture directories."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .async_trace import Analysis
from .decode import StandaloneScan, Warp, captures_from_dir
from .diagnostics import TraceWork, compare_warp_visit


def time_origin(scan: StandaloneScan) -> int:
    """Keep absolute 64-bit global timer values out of browser floating point arithmetic."""
    return min((entry for entry, *_ in scan.headers if entry), default=0)


def export_report(directory: Path, output: Path, *, analysis: Analysis | None = None) -> None:
    if output.suffix.lower() != '.html':
        raise ValueError('The report output must be an .html file')
    captures = captures_from_dir(directory)
    before, after = Path(__file__).with_name('report.html').read_text().split('<!--CAPTURES-->')
    with NamedTemporaryFile(mode='w', dir=output.parent, encoding='utf-8', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(before + '[')
            for index, capture in enumerate(captures):
                with capture.scan() as scan:
                    origin = time_origin(scan)
                    metadata = dict(backend=scan.backend, missing_headers=scan.missing_headers,
                                    kernel=scan.kernel, rank=capture.launch.get('rank'), origin=str(origin),
                                    sites={n: [site.name, site.phase, site.range_name] for n, site in scan.sites.items()})
                    metadata['async'] = asdict(analysis) if analysis else None
                    encoded = json.dumps(metadata, ensure_ascii=True, separators=(',', ':')).replace('<', r'\u003c')
                    stream.write((',' if index else '') + encoded[:-1] + ',"rows":[')
                    work = TraceWork()
                    for row, warp in enumerate(scan.warps(analysis.cta if analysis else None,
                                                          include_events=True, visit_order=True)):
                        work.observe(warp)
                        # Keep the original ns tuple and its selection token intact.
                        cycle_sites = [(warp.events[order - 1].clock, span.end_site_id)
                                       for span, order in zip(warp.ranges, warp.range_start_order, strict=True)]
                        intervals = [(span.start - origin, span.end - origin, span.cycles, span.start_site_id)
                                     for span in warp.ranges]
                        events = [(event.timestamp - origin, event.site_id) for event in warp.events]
                        packed = dict(cta=warp.cta, warp=warp.local, sm=warp.sm,
                                      entry=warp.entry - origin, exit=warp.exit - origin,
                                      unmatched=warp.unmatched, overflow=warp.overflow, wrapped=warp.wrapped,
                                      ambiguous_clock=warp.index in scan.ambiguous_clock_warps,
                                      intervals=intervals, cycle_sites=cycle_sites, events=events)
                        stream.write((',' if row else '') + json.dumps(packed, separators=(',', ':')))
                    diagnostics = scan.diagnostics(work, filtered=analysis is not None)
                    stream.write('],' + json.dumps(diagnostics, separators=(',', ':')).replace('<', r'\u003c')[1:])
            stream.write(']' + after)
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def read_selection(directory: Path, token: str, *, peer_warp: int | None = None) -> dict[str, object]:
    match = re.fullmatch(r'aiket/(\d+)/(\d+)/(\d+),(\d+),(\d+)/(\d+),(\d+)/(-?\d+),(-?\d+)', token)
    if match is None:
        raise ValueError('Expected the selection copied from an AIKET HTML report')
    index, origin, x, y, z, first, last, begin, end = map(int, match.groups())
    captures = captures_from_dir(directory)
    if index >= len(captures):
        raise ValueError('Selection refers to a capture absent from this directory')
    capture = captures[index]
    with capture.scan() as scan:
        if origin != time_origin(scan):
            raise ValueError('Selection time origin differs from this capture; use the directory that produced the report')
        elif (first > last or last >= scan.warps_per_cta or begin > end
              or any(coord >= size for coord, size in zip((x, y, z), scan.grid))):
            raise ValueError('Invalid CTA, warp rows or time window for this capture')
        rows = []
        warp_ids = set(range(first, last + 1))
        result: dict[str, object] = dict(backend=scan.backend, kernel=scan.kernel, rank=capture.launch.get('rank'),
                                         time_origin_ns=origin, cta=[x, y, z], window_ns=[begin, end], warps=rows)
        decoded: Iterable[Warp]
        if peer_warp is None:
            decoded = scan.warps(cta_filter=(x, y, z), warp_filter=warp_ids, include_events=True)
        elif peer_warp not in warp_ids:
            raise ValueError('The reference warp must be one of the selected rows')
        else:
            group_base = peer_warp // 4 * 4
            warp_ids.update(range(group_base, group_base + 4))
            group_rows = list(scan.warps(cta_filter=(x, y, z), warp_filter=warp_ids,
                                         include_events=True, visit_order=True))
            result['peer_comparison'] = compare_warp_visit(
                scan.sites, scan.warps_per_cta, group_rows, peer_warp, origin + begin, origin + end,
            )
            decoded = (warp for warp in group_rows if first <= warp.local <= last)
        for warp in decoded:
            intervals = [
                dict(name=v.name, start_ns=v.start - origin, end_ns=v.end - origin, duration_sm_cycles=v.cycles,
                     overlap_ns=max(0, min(v.end - origin, end) - max(v.start - origin, begin)),
                     payload=v.payload, start_site_id=v.start_site_id, end_site_id=v.end_site_id)
                for v in warp.ranges if v.end - origin >= begin and v.start - origin <= end
            ]
            events = [
                dict(site_id=v.site_id, name=scan.sites[v.site_id].name, phase=scan.sites[v.site_id].phase,
                     time_ns=v.timestamp - origin, sm_cycles=v.clock, payload=v.payload, raw_payload=v.raw_payload)
                for v in warp.events if begin <= v.timestamp - origin <= end
            ]
            rows.append(dict(warp=warp.local, sm=warp.sm, ranges=intervals, events=events,
                             unmatched=warp.unmatched, overflow=warp.overflow, wrapped=warp.wrapped))
    return result
