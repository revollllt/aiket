"""Read one original event window and optionally compare it with the other warps in its group."""
from collections.abc import Iterable
from pathlib import Path
import re
from typing import cast

from .diagnostics import compare_warp_visit
from ..timeline.capture import captures_from_dir
from ..timeline.trace_format import Warp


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
        if origin != scan.time_origin:
            raise ValueError('Selection time origin differs from this capture; use the directory that produced the report')
        elif (first > last or last >= scan.warps_per_cta or begin > end
              or any(coord >= size for coord, size in zip((x, y, z), scan.grid))):
            raise ValueError('Invalid CTA, warp rows or time window for this capture')
        rows: list[dict[str, object]] = []
        warp_ids = set(range(first, last + 1))
        result: dict[str, object] = dict(backend=scan.backend, kernel=scan.kernel, rank=capture.launch.get('rank'),
                                         time_origin_ns=origin, cta=[x, y, z], window_ns=[begin, end], warps=rows)
        decoded: Iterable[Warp]
        if peer_warp is None:
            decoded = scan.warps(cta_filter=(x, y, z), warp_filter=warp_ids, include_events=True, visit_order=True)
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
        entries = cast(list[dict[str, object]], scan.report['sites'])
        pcs = {entry['site_id']: entry.get('original_pc') for entry in entries}
        for warp in decoded:
            intervals = [
                dict(name=v.name, start_ns=v.start - origin, end_ns=v.end - origin, duration_sm_cycles=v.cycles,
                     overlap_ns=max(0, min(v.end - origin, end) - max(v.start - origin, begin)),
                     payload=v.payload, start_site_id=v.start_site_id, end_site_id=v.end_site_id,
                     start_order=start - 1, end_order=stop - 1)
                for v, start, stop in zip(warp.ranges, warp.range_start_order, warp.range_end_order, strict=True)
                if v.end - origin >= begin and v.start - origin <= end
            ]
            events = [
                dict(order=order, site_id=v.site_id, original_pc=pcs[v.site_id], name=scan.sites[v.site_id].name,
                     phase=scan.sites[v.site_id].phase, has_payload=scan.sites[v.site_id].has_payload,
                     time_ns=v.timestamp - origin, sm_cycles=v.clock, payload=v.payload, raw_payload=v.raw_payload)
                for order, v in enumerate(warp.events) if begin <= v.timestamp - origin <= end
            ]
            rows.append(dict(warp=warp.local, sm=warp.sm, ranges=intervals, events=events,
                             unmatched=warp.unmatched, overflow=warp.overflow, wrapped=warp.wrapped))
    return result
