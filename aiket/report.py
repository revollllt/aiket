"""Offline HTML reports and selections over standalone capture directories."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import csv
from dataclasses import asdict
from itertools import accumulate, groupby
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
from tempfile import NamedTemporaryFile
from typing import TextIO, cast

from .async_trace import Analysis, Plan, Wait, WarpEvent, analyze_cta
from .decode import Dimensions, StandaloneScan, Warp, captures_from_dir
from .diagnostics import TraceWork, WarpLifetime, compare_warp_visit, summarize_launch_tail
from .tensor import TensorLayout, tensor_bounds


def time_origin(scan: StandaloneScan) -> int:
    """Keep absolute 64-bit global timer values out of browser floating point arithmetic."""
    return min((entry for entry, *_ in scan.headers if entry), default=0)


def paired_timings(path: Path) -> dict[str, object]:
    """Each CSV row is one warmed, matched round of whole-kernel device times."""
    columns = ['uninstrumented_us', 'instrumented_us']
    candidate_columns = ['candidate_' + name for name in columns]
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        columns += candidate_columns if fields.intersection(candidate_columns) else []
        if not fields.issuperset(columns):
            raise ValueError(f'Expected paired timing columns {", ".join(columns)}')
        samples = []
        for row in reader:
            values = [float(row[name] or 'nan') for name in columns]
            if not all(isfinite(value) and value > 0 for value in values):
                raise ValueError(f'Expected positive finite kernel times in {path} line {reader.line_num}')
            samples.append(values)
    if not samples:
        raise ValueError(f'No paired timing rounds in {path}')
    original, traced, *candidate = zip(*samples, strict=True)
    costs = [instrumented - plain for plain, instrumented in zip(original, traced)]
    cost = median(costs)
    result: dict[str, object] = dict(
        source=path.name, rounds=len(samples), uninstrumented_us=median(original), instrumented_us=median(traced),
        delta_us=cost, delta_mad_us=median(abs(d - cost) for d in costs) if len(costs) > 1 else None,
        delta_pct=median(100 * delta / plain for delta, plain in zip(costs, original)),
    )
    if not candidate:
        return result
    plain_delta = median(test - ref for test, ref in zip(candidate[0], original))
    traced_delta = median(test - ref for test, ref in zip(candidate[1], traced))
    result.update(candidate_delta_us=plain_delta, instrumented_candidate_delta_us=traced_delta,
                  ranking_reversed=plain_delta * traced_delta < 0 if plain_delta and traced_delta else None)
    return result


def pack_analysis(analysis: Analysis) -> dict[str, object]:
    """Refer to the CTA's events by local warp and zero-based event order."""
    def ref(event: WarpEvent) -> tuple[int, int]:
        return event.warp, event.order

    def wait_pair(wait: Wait) -> tuple[tuple[int, int], tuple[int, int], int | None]:
        return ref(wait.begin), ref(wait.end), wait.entry_depth

    visits = []
    for visit in analysis.visits:
        visits.append(dict(
            track=visit.track, keep=visit.keep, slot=visit.slot, generation=visit.generation,
            waits=[wait_pair(wait) for wait in visit.waits],
            dependencies=[([ref(p) for p in edge.sources], [ref(p) for p in edge.targets])
                          for edge in visit.dependencies()],
            pending=[[ref(p) for p in group] for group in visit.pending],
            first_mma=[[ref(p) for p in group] for group in visit.first_mma],
            releases=[ref(p) for p in visit.releases],
            next_acquire=wait_pair(visit.next_acquire) if visit.next_acquire else None,
            missing_consumers=visit.missing_consumers,
        ))
    return dict(visits=visits, depths=[asdict(d) for d in analysis.depths],
                roles={warp: asdict(role) for warp, role in analysis.roles.items()},
                health=analysis.health, findings=analysis.findings, inference=analysis.inference,
                unseen_sites=analysis.unseen_sites)


def embedded_json(value: object) -> str:
    return json.dumps(value, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')


def write_cta_blocks(stream: TextIO, scan: StandaloneScan, rank_index: int, cta: Dimensions | None,
                     plan: Plan | None, layout: TensorLayout | None = None) -> dict[str, object]:
    """Stream one CTA at a time, retaining only the launch index and phase statistics."""
    origin = plan.origin if plan else time_origin(scan)
    work = TraceWork()
    lifetimes = []
    blocks = []
    durations: dict[str, Counter[int]] = defaultdict(Counter)
    longest: dict[tuple[str, int], tuple[int, int, int]] = {}
    warps = scan.warps(cta, include_events=True, visit_order=True)
    for coords, group in groupby(warps, key=lambda w: w.cta):
        # Async matching needs the whole CTA. Ordinary timelines can stream one warp at a time.
        records = list(group) if plan else []
        first_warp = len(lifetimes)
        event_count = 0
        incomplete = False
        block_id = f'cta-{rank_index}-{len(blocks)}'
        stream.write(f'<script id="{block_id}" type="application/json">')
        stream.write('{"rows":[')
        for row_index, warp in enumerate(records if plan else group):
            work.observe(warp)
            lifetime = WarpLifetime.from_warp(warp)
            lifetimes.append(lifetime)
            event_count += warp.event_count
            incomplete |= lifetime.last_phase_status == 'incomplete_history' or warp.index in scan.ambiguous_clock_warps
            # Both endpoints index the same event array used by async analysis.
            intervals = []
            for span, start, stop in zip(warp.ranges, warp.range_start_order, warp.range_end_order, strict=True):
                intervals.append((start - 1, stop - 1))
                durations[span.name][span.cycles] += 1
                key = span.name, warp.local
                if key in longest and longest[key][0] >= span.cycles:
                    continue
                longest[key] = span.cycles, len(blocks), start - 1
            events = [(e.timestamp - origin, e.site_id, e.clock, e.payload)
                      if scan.sites[e.site_id].has_payload else (e.timestamp - origin, e.site_id, e.clock)
                      for e in warp.events]
            row = dict(warp=warp.local, sm=warp.sm, entry=warp.entry - origin,
                       exit=warp.exit - origin if warp.exit >= warp.entry else None,
                       unmatched=warp.unmatched, overflow=warp.overflow, wrapped=warp.wrapped,
                       ambiguous_clock=warp.index in scan.ambiguous_clock_warps,
                       intervals=intervals, events=events)
            stream.write((',' if row_index else '') + embedded_json(row))
        if plan:
            analysis = analyze_cta(scan, plan, coords, records=records)
            packed = pack_analysis(analysis)
            if layout:
                bounds, missing = tensor_bounds(analysis, records, layout, scan)
                packed['tensor'] = dict(bounds=bounds, missing=missing)
                coverage = dict(tensor=(len(bounds), len(bounds) + sum(missing.values())))
            else:
                coverage = {}
        else:
            packed, coverage = None, {}
        stream.write('],"async":' + embedded_json(packed) + '}</script>\n')
        window = work.windows.get(coords)
        last = window[1] if window else None
        members = lifetimes[first_warp:]
        blocks.append(dict(id=block_id, cta=coords, sm=None if coords in scan.mixed_sm_ctas else members[0].sm_id,
                           entry=min(w.entry_ns for w in members) - origin, exit=last - origin if last else None,
                           last=[w.warp_in_cta for w in members if w.exit_ns == last],
                           warps=len(members), events=event_count,
                           partial=incomplete or len(members) != scan.warps_per_cta, **coverage))
    if cta is not None and not blocks:
        raise ValueError(f'No warp records for CTA {cta}')
    phases = {}
    for name, histogram in sorted(durations.items()):
        # Same zero-based quantile ranks as the original browser view.
        cycles = sorted(histogram)
        totals = list(accumulate(histogram[t] for t in cycles))
        count = totals[-1]
        phases[name] = [count, cycles[bisect_right(totals, count // 2)],
                        cycles[bisect_right(totals, int(count * .95))], cycles[-1]]
    tail = summarize_launch_tail(
        lifetimes, scan.num_warps, scan.missing_headers, scan.cluster, scan.grid,
        work.partial_reasons(scan.missing_headers), windows=work.windows,
    ) if cta is None else None
    peaks = scan.sm_max_concurrent_ctas(work) if tail and not scan.missing_headers and not scan.mixed_sm_ctas else {}
    return dict(
        kernel=scan.kernel, backend=scan.backend, origin=str(origin), grid=scan.grid,
        missing_headers=scan.missing_headers, warps_per_cta=scan.warps_per_cta,
        sites={n: [s.name, s.phase, s.range_name] for n, s in scan.sites.items()},
        blocks=blocks, phases=phases, longest=[(*key, *best) for key, best in longest.items()],
        launch_tail=tail, peaks=peaks, **scan.diagnostics(work, filtered=cta is not None),
    )


def export_report(directory: Path, output: Path, *, cta: Dimensions | None = None,
                  infer_async: bool = False, async_plan: Path | None = None,
                  timings: Mapping[str, object] | None = None, sass: Mapping[str, object] | None = None) -> None:
    if output.suffix.lower() != '.html':
        raise ValueError('The report output must be an .html file')
    captures = captures_from_dir(directory)
    if timings is not None and len(captures) != 1:
        raise ValueError('Supply paired timings for a single capture')
    before, after = Path(__file__).with_name('report.html').read_text().split('<!--CAPTURES-->')
    with NamedTemporaryFile(mode='w', dir=output.parent, encoding='utf-8', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(before)
            index = []
            for rank_index, capture in enumerate(captures):
                with capture.scan() as scan:
                    try:
                        enabled = infer_async or async_plan is not None or 'async_bindings' in scan.report
                        plan = Plan(scan, async_plan) if enabled else None
                    except (KeyError, TypeError) as error:
                        raise ValueError(f'Invalid async bindings in {async_plan or directory}: {error}') from error
                    table = sass or cast(Mapping[str, object] | None, scan.report.get('sass'))
                    layout = TensorLayout(plan, scan.report, table) if plan and plan.actions else None
                    launch = write_cta_blocks(stream, scan, rank_index, cta, plan, layout)
                    launch.update(rank=capture.launch.get('rank'), device=capture.launch.get('device'), timings=timings)
                    index.append(launch)
            # All ranks share patched.json. Delay parsing the static table until the first click.
            report = captures[0].report
            entries = cast(list[dict[str, object]], report['sites'])
            table = sass or cast(Mapping[str, object] | None, report.get('sass'))
            code = dict(sites={entry['site_id']: entry for entry in entries}, sass=table,
                        arch=report.get('arch'), barriers=report.get('probe_barriers'),
                        machine=captures[0].machine_fields(table), schedule=report.get('probe_schedule'))
            stream.write('<script id="code-data" type="application/json">' + embedded_json(code) + '</script>\n')
            stream.write('<script id="capture-data" type="application/json">' + embedded_json(index) + '</script>')
            stream.write(after)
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
