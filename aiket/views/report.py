"""Offline HTML reports and selections over standalone capture directories."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict
from itertools import accumulate, groupby
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO, cast

from ..analysis.async_trace import Analysis, Plan, Wait, WarpEvent
from ..analysis.fidelity import paired_timings as paired_timings
from ..analysis.selection import read_selection as read_selection
from ..timeline.trace_format import Dimensions
from ..timeline.capture import captures_from_dir
from ..timeline.scan import StandaloneScan
from ..analysis.diagnostics import TraceWork, WarpLifetime, summarize_launch_tail
from ..analysis.tensor import TensorLayout, analyze_execution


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


def write_cta_blocks(stream: IO[str], scan: StandaloneScan, rank_index: int, cta: Dimensions | None,
                     plan: Plan | None, layout: TensorLayout | None = None) -> dict[str, object]:
    """Stream one CTA at a time, retaining only the launch index and phase statistics."""
    origin = plan.origin if plan else scan.time_origin
    work = TraceWork()
    lifetimes: list[WarpLifetime] = []
    blocks: list[dict[str, object]] = []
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
            analysis, tensor = analyze_execution(scan, plan, coords, records=records, layout=layout)
            packed = pack_analysis(analysis)
            if tensor is not None:
                bounds, missing = tensor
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
        work.partial_reasons(scan.missing_headers), windows=work.exit_windows(scan),
    ) if cta is None else None
    diagnostics, peaks = work.diagnostics(scan, filtered=cta is not None)
    return dict(
        kernel=scan.kernel, backend=scan.backend, origin=str(origin), grid=scan.grid,
        missing_headers=scan.missing_headers, warps_per_cta=scan.warps_per_cta,
        sites={n: [s.name, s.phase, s.range_name] for n, s in scan.sites.items()},
        blocks=blocks, phases=phases, longest=[(*key, *best) for key, best in longest.items()],
        launch_tail=tail, peaks=peaks, **diagnostics,
    )


def export_report(directory: Path, output: Path, *, cta: Dimensions | None = None,
                  infer_async: bool = False, async_plan: Path | None = None,
                  timings: Mapping[str, object] | None = None, sass: Mapping[str, object] | None = None) -> None:
    if output.suffix.lower() != '.html':
        raise ValueError('The report output must be an .html file')
    captures = captures_from_dir(directory)
    if timings is not None and len(captures) != 1:
        raise ValueError('Supply paired timings for a single capture')
    report = captures[0].report
    table = sass or cast(Mapping[str, object] | None, report.get('sass'))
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
                    layout = TensorLayout(plan, scan.report, table) if plan and plan.actions else None
                    launch = write_cta_blocks(stream.file, scan, rank_index, cta, plan, layout)
                    launch.update(rank=capture.launch.get('rank'), device=capture.launch.get('device'), timings=timings)
                    index.append(launch)
            # All ranks share patched.json. Delay parsing the static table until the first click.
            entries = cast(list[dict[str, object]], report['sites'])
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
