"""Offline HTML reports and selections over standalone capture directories."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from itertools import accumulate, groupby, pairwise
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import IO, cast
import warnings

from ..analysis.async_trace import Analysis, Plan, Wait, WarpEvent
from ..analysis.fidelity import paired_timings as paired_timings
from ..analysis.pm import fit_pm_clock, sample_windows
from ..analysis.selection import read_selection as read_selection
from ..timeline.trace_format import Dimensions
from ..timeline.capture import Capture, captures_from_dir
from ..timeline.scan import StandaloneScan
from ..analysis.diagnostics import TraceWork, WarpLifetime, summarize_launch_tail
from ..analysis.tensor import TensorLayout, analyze_execution
from ..isa.common import split_instruction_guard
from ..isa.opcodes import (
    CALL_RET_CONTROL_FAMILIES, FALLTHROUGH_FAMILIES, MMA_FAMILIES, ORDINARY_CONTROL_FAMILIES,
    TMA_TRANSFER_FAMILIES, UNSUPPORTED_LINE_CONTROL_FAMILIES,
)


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


def hardware_tracks(capture: Capture, scan: StandaloneScan) -> dict[str, object] | None:
    """Map this rank's PM windows to launch-relative ns before serializing timestamps for JavaScript."""
    pm = capture.load_pm()
    if pm is None:
        return None
    if pm.get('version', 1) != 1:
        return dict(reason='Unknown PM sample format')
    device = capture.launch.get('device_uuid')
    if device and pm.get('device_uuid') and pm['device_uuid'] != device:
        return dict(reason='PM samples and trace belong to different devices')
    clock = fit_pm_clock(pm)
    if clock is None:
        return dict(reason='No PM clock anchors')
    origin = scan.time_origin
    last = max((end for start, _, _, end, *_ in scan.headers if start and end >= start), default=origin)
    samples = sample_windows(pm, clock, origin, last)
    if not samples:
        return dict(reason='No PM samples overlap the launch')
    names = list(dict.fromkeys(name for sample in samples for name in sample.values))
    return dict(names=names, interval=pm.get('requested_interval_ns'), uncertainty=clock.uncertainty_ns,
                truncated=pm.get('truncated', False), chip=pm.get('chip'),
                windows=[(s.start_ns - origin, s.end_ns - origin, [s.values.get(name) for name in names])
                         for s in samples])


def merged_windows(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Union overlapping observations without counting concurrent warps twice."""
    windows: list[tuple[int, int]] = []
    for begin, end in sorted(spans):
        if end <= begin:
            continue
        if windows and begin <= windows[-1][1]:
            windows[-1] = windows[-1][0], max(end, windows[-1][1])
        else:
            windows.append((begin, end))
    return windows


def task_windows(report: Mapping[str, object], table: Mapping[str, object] | None,
                 transitions: set[tuple[int, int]], labels: Mapping[tuple[int, int], str]) -> dict[str, dict[str, object]]:
    """Describe the static contents of observed adjacent samples, never an opcode latency."""
    sites = {s['site_id']: s for s in cast(list[dict[str, int]], report['sites'])}
    instructions = {int(pc): split_instruction_guard(text)
                    for pc, text in cast(Mapping[int | str, str], table['instructions']).items()
                    } if table and table.get('version') == 1 else {}
    control = ORDINARY_CONTROL_FAMILIES | CALL_RET_CONTROL_FAMILIES | UNSUPPORTED_LINE_CONTROL_FAMILIES
    # A display category is only a hint. Retain the complete instruction mix for inspection.
    categories = (
        (MMA_FAMILIES, 'mma', 'MMA region'),
        (TMA_TRANSFER_FAMILIES, 'tma', 'TMA + setup'),
        ({'MUFU'}, 'sfu', 'SFU region'),
        ({'SHFL', 'FMNMX', 'REDUX'}, 'reduce', 'Shuffle / reduce'),
        ({'FMUL', 'FFMA', 'FADD', 'F2FP', 'HFMA2', 'HMUL2'}, 'math', 'FP math'),
        ({'LDG', 'STG', 'LDS', 'STS', 'LDSM', 'STSM', 'LDGSTS'}, 'memory', 'Data movement'),
        ({'BAR', 'SYNCS', 'DEPBAR', 'WARPGROUP', 'MEMBAR'}, 'sync', 'Synchronization'),
    )
    windows: dict[str, dict[str, object]] = {}
    for start, stop in sorted(transitions):
        begin, end = sites[start].get('original_pc'), sites[stop].get('original_pc')
        key = f'{start}:{stop}'
        if begin is None or end is None:
            windows[key] = dict(kind='unknown', name='Between probes')
            continue
        label = labels.get((begin, end))
        region = [instructions[pc] for pc in range(begin, end, 16) if pc in instructions] if (
            begin in instructions and end in instructions and end > begin) else []
        opcodes = [body.split()[0] for guard, body in region]
        counts = Counter(op if op.startswith('MUFU.') else op.partition('.')[0] for op in opcodes)
        families = {op.partition('.')[0] for op in opcodes}
        complete = bool(opcodes) and len(region) * 16 == end - begin
        linear = complete and families <= FALLTHROUGH_FAMILIES and 'WARPSYNC.COLLECTIVE' not in opcodes
        if linear:
            kind, name = next(((kind, name) for members, kind, name in categories if families & members),
                              ('other', 'Other instructions'))
            if kind == 'sfu' and 'MUFU.EX2' in counts:
                name = 'EX2 + math' if len(counts) > 1 else 'EX2'
        elif end < begin:
            kind, name = 'control', 'Across loop / return'
        elif end == begin:
            kind, name = 'unknown', 'Repeated boundary'
        elif complete and (families & control or 'WARPSYNC.COLLECTIVE' in opcodes):
            kind, name = 'control', 'Branch + sync checks' if any(
                op.startswith('SYNCS.PHASECHK') for op in opcodes) else 'Control flow'
        else:
            kind, name = 'unknown', 'Between probes'
        windows[key] = dict(kind=kind, name=label or name, annotated=bool(label),
                            linear=linear, counts=dict(counts.most_common()) if linear else {},
                            guarded=sum(guard is not None for guard, body in region) if linear else 0)
    return windows


def write_cta_blocks(stream: IO[str], scan: StandaloneScan, rank_index: int | str, cta: Dimensions | None,
                     plan: Plan | None, layout: TensorLayout | None = None, *,
                     table: Mapping[str, object] | None = None,
                     labels: Mapping[tuple[int, int], str] | None = None,
                     task_keys: Sequence[str] = (), task_ends: Sequence[int] = ()) -> dict[str, object]:
    """Stream one CTA at a time, retaining only the launch index and phase statistics."""
    origin = plan.origin if plan else scan.time_origin
    work = TraceWork()
    lifetimes: list[WarpLifetime] = []
    blocks: list[dict[str, object]] = []
    durations: dict[str, Counter[int]] = defaultdict(Counter)
    transitions: set[tuple[int, int]] = set()
    task_sites: dict[int, str] = {}
    end_sites = {s['site_id']: s['original_pc'] for s in cast(list[dict[str, int]], scan.report['sites'])
                 if s.get('original_pc') in task_ends}
    for pc in task_ends:
        if pc not in end_sites.values():
            raise ValueError(f'No recorded site at --task-end {pc:#x} in this layout')
    task_index: dict[str, tuple[int, int, int] | None] = {}
    for task_key in task_keys:
        candidates = [number for number, site in scan.sites.items()
                      if site.name == task_key and site.phase in ('mark', 'point') and site.has_payload]
        if len(candidates) != 1:
            raise ValueError(f'--task-key {task_key} needs one named point marker with a payload in each pass')
        if candidates[0] in end_sites:
            raise ValueError(f'--task-key {task_key} cannot also end the same task')
        task_sites[candidates[0]] = task_key
    longest: dict[tuple[str, int], tuple[int, int, int]] = {}
    warps = scan.warps(cta, include_events=True, visit_order=True)
    for coords, group in groupby(warps, key=lambda w: w.cta):
        # Async matching needs the whole CTA. Ordinary timelines can stream one warp at a time.
        records = list(group) if plan else []
        first_warp = len(lifetimes)
        measured: list[tuple[int, int]] = []
        unpaired: list[tuple[int, int, int]] = []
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
                measured.append((span.start - origin, span.end - origin))
                durations[span.name][span.cycles] += 1
                key = span.name, warp.local
                if key in longest and longest[key][0] >= span.cycles:
                    continue
                longest[key] = span.cycles, len(blocks), start - 1
            events = [(e.timestamp - origin, e.site_id, e.clock,
                       str(e.payload) if scan.sites[e.site_id].payload_width == 64 else e.payload)
                      if scan.sites[e.site_id].has_payload else (e.timestamp - origin, e.site_id, e.clock)
                      for e in warp.events]
            transitions.update((first.site_id, second.site_id) for first, second in pairwise(warp.events))
            if task_sites:
                # Scope ends just before the next key or an explicit epilogue.
                # A repeated key is ambiguous even when its two CTAs differ.
                boundaries = [order for order, event in enumerate(warp.events)
                              if event.site_id in task_sites or event.site_id in end_sites]
                for start, stop in pairwise([*boundaries, len(warp.events)]):
                    if warp.events[start].site_id in end_sites:
                        continue
                    key_id = f'{warp.local}/{warp.events[start].payload}'
                    task_index[key_id] = None if key_id in task_index else (len(blocks), start, stop)
            row = dict(warp=warp.local, sm=warp.sm, entry=warp.entry - origin,
                       exit=warp.exit - origin if warp.exit >= warp.entry else None,
                       unmatched=warp.unmatched, overflow=warp.overflow, wrapped=warp.wrapped,
                       ambiguous_clock=warp.index in scan.ambiguous_clock_warps,
                       intervals=intervals, events=events)
            stream.write((',' if row_index else '') + embedded_json(row))
            if not warp.unmatched:
                continue
            paired = {order for interval in intervals for order in interval}
            unpaired.extend((warp.local, order, event.timestamp - origin)
                            for order, event in enumerate(warp.events)
                            if order not in paired and scan.sites[event.site_id].phase in ('start', 'end', 'push', 'pop'))
        coverage: dict[str, object]
        if plan:
            analysis, tensor = analyze_execution(scan, plan, coords, records=records, layout=layout)
            packed = pack_analysis(analysis)
            if tensor is None:
                coverage = {}
            else:
                bounds, missing = tensor
                packed['tensor'] = dict(bounds=bounds, missing=missing)
                coverage = dict(tensor=(len(bounds), len(bounds) + sum(missing.values())))
                # Keep the launch map independent of the per-CTA event payloads. A first
                # marker and a confirming return bracket work, not physical busy time.
                if (not analysis.health and not analysis.outstanding and
                        analysis.inference.get('wgmma_issue') != 'unknown'):
                    coverage['mma'] = merged_windows(
                        (min(p.ns for p in first), max(w.end.ns for w in visit.waits))
                        for visit in analysis.visits if visit.keep is not None for first in visit.first_mma)
                    coverage['before_end'] = merged_windows(
                        (min(p.ns for p in analysis.visits[g.visit].first_mma[g.edge]), g.earliest_ns)
                        for g in bounds)
                else:
                    coverage['mma'] = []
        else:
            packed, coverage = None, {}
        stream.write('],"async":' + embedded_json(packed) + '}</script>\n')
        window = work.windows.get(coords)
        last = window[1] if window else None
        members = lifetimes[first_warp:]
        blocks.append(dict(id=block_id, cta=coords, sm=None if coords in scan.mixed_sm_ctas else members[0].sm_id,
                           entry=min(w.entry_ns for w in members) - origin, exit=last - origin if last else None,
                           last=[w.warp_in_cta for w in members if w.exit_ns == last],
                           warps=len(members), events=event_count, ranges=merged_windows(measured),
                           partial=incomplete or len(members) != scan.warps_per_cta, unpaired=unpaired, **coverage))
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
        kernel=scan.kernel, arch=scan.report.get('arch'), backend=scan.backend, origin=str(origin), grid=scan.grid,
        missing_headers=scan.missing_headers, warps_per_cta=scan.warps_per_cta,
        site_kinds=timeline_sites(plan) if plan else {},
        taskKey=dict(sites=task_sites, ends=end_sites, index=task_index) if task_sites else None,
        tasks=task_windows(scan.report, table, transitions, labels or {}),
        sites={n: [s.name, s.phase, s.range_name] for n, s in scan.sites.items()},
        blocks=blocks, phases=phases, longest=[(*key, *best) for key, best in longest.items()],
        launch_tail=tail, peaks=peaks, **diagnostics,
    )


def timeline_sites(plan: Plan) -> dict[int, str]:
    """Classify recorded sites by resolved actions, independent of kernel and phase names."""
    kinds = {site: 'mma_wait' if any(kind == 'wait' for kind, _ in actions) else 'mma'
             for site, actions in plan.actions.items()}
    kinds.update(dict.fromkeys(plan.issues, 'tma'))
    kinds.update(dict.fromkeys(plan.waits, 'tma_wait'))
    for transfer in plan.transfers:
        kinds[transfer.issue] = 'tma'
        if transfer.wait is None:
            continue
        kinds[transfer.wait[0]] = 'tma_wait'
    return kinds


def export_report(directory: Path, output: Path, *, cta: Dimensions | None = None,
                  infer_async: bool = False, async_plan: Path | None = None,
                  timings: Mapping[str, object] | None = None, sass: Mapping[str, object] | None = None,
                  title: str | None = None, passes: Sequence[Path] = (), tasks: Sequence[str] = (),
                  task_keys: Sequence[str] = (), task_ends: Sequence[int] = (), task_names: Path | None = None) -> None:
    if output.suffix.lower() != '.html':
        raise ValueError('The report output must be an .html file')
    if (task_ends or task_names) and not task_keys:
        raise ValueError('--task-end and --task-names require --task-key')
    names = json.loads(task_names.read_text()) if task_names else {}
    if not isinstance(names, dict) or not all(key.isdecimal() and isinstance(name, str) for key, name in names.items()):
        raise ValueError('--task-names expects a JSON object mapping decimal work IDs to display names')
    labels: dict[tuple[int, int], str] = {}
    for task in tasks:
        match = re.fullmatch(r'(.+?)=(0[xX][0-9a-fA-F]+)-(0[xX][0-9a-fA-F]+)', task)
        if not match or not match[1].strip():
            raise ValueError(f'Expected --task NAME=0xPC-0xPC, got {task!r}')
        pair = int(match[2], 16), int(match[3], 16)
        if pair in labels:
            raise ValueError(f'Duplicate task boundaries in {task!r}')
        labels[pair] = match[1].strip()
    layouts = [captures_from_dir(folder) for folder in (directory, *passes)]
    unused = set(labels)
    if timings is not None and len(layouts[0]) != 1:
        raise ValueError('Supply paired timings for a single capture')
    reference = layouts[0][0].report
    for folder, captures in zip(passes, layouts[1:], strict=True):
        if not captures or len(captures) != len(layouts[0]):
            raise ValueError(f'{folder}: --pass needs matching ranks')
        other = captures[0].report
        for field in ('kernel', 'arch', 'original_kernel_sha256'):
            if reference.get(field) and other.get(field) and reference[field] != other[field]:
                raise ValueError(f'{folder}: --pass has a different {field}')
        for base, run in zip(layouts[0], captures, strict=True):
            for field in ('rank', 'grid', 'block', 'cluster'):
                if base.launch.get(field) != run.launch.get(field):
                    raise ValueError(f'{folder}: --pass has a different launch {field}')
    template = Path(__file__).with_name('report.html').read_text()
    for part in ('tasks', 'hierarchy'):
        template = template.replace(f'<!--{part.upper()}-->', Path(__file__).with_name(part + '.html').read_text())
    before, after = template.split('<!--CAPTURES-->')
    with NamedTemporaryFile(mode='w', dir=output.parent, encoding='utf-8', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(before)
            stream.write('<script id="task-names" type="application/json">' + embedded_json(names) + '</script>\n')
            index = []
            for pass_index, (folder, captures) in enumerate(zip((directory, *passes), layouts, strict=True)):
                report = captures[0].report
                table = cast(Mapping[str, object] | None, report.get('sass'))
                if not pass_index and sass is not None:
                    table = sass
                code_id = f'code-data-{pass_index}' if pass_index else 'code-data'
                entries = cast(list[dict[str, object]], report['sites'])
                pcs = {cast(int, entry['site_id']): cast(int, entry['original_pc']) for entry in entries
                       if entry.get('original_pc') is not None}
                for rank_index, capture in enumerate(captures):
                    with capture.scan() as scan:
                        binding = None if pass_index else async_plan
                        try:
                            enabled = infer_async or binding is not None or 'async_bindings' in scan.report
                            plan = Plan(scan, binding) if enabled else None
                        except (KeyError, TypeError) as error:
                            raise ValueError(f'Invalid async bindings in {binding or folder}: {error}') from error
                        layout = TensorLayout(plan, scan.report, table) if plan and plan.actions else None
                        launch = write_cta_blocks(stream.file, scan, len(index), cta, plan, layout,
                                                  table=table, labels=labels, task_keys=task_keys, task_ends=task_ends)
                        for transition in cast(dict[str, object], launch['tasks']) if unused else ():
                            begin, end = map(int, transition.split(':'))
                            if begin in pcs and end in pcs:
                                unused.discard((pcs[begin], pcs[end]))
                        launch.update(rank=capture.launch.get('rank'), device=capture.launch.get('device'),
                                      timings=None if pass_index else timings, title=title, pm=hardware_tracks(capture, scan),
                                      roles=index[rank_index]['roles'] if pass_index else (plan.roles if plan else {}),
                                      passIndex=pass_index, rankIndex=rank_index, passName=folder.name or folder.resolve().name,
                                      codeId=code_id, pcs=pcs, image=report.get('original_kernel_sha256'))
                        index.append(launch)
                # Site IDs, clock locations and writeback layouts are local to a profiling pass.
                code = dict(sites={entry['site_id']: entry for entry in entries}, sass=table,
                            arch=report.get('arch'), barriers=report.get('probe_barriers'),
                            machine=captures[0].machine_fields(table), schedule=report.get('probe_schedule'),
                            layout=report.get('probe_layout'))
                stream.write(f'<script id="{code_id}" type="application/json">' + embedded_json(code) + '</script>\n')
            if unused:
                missing = ', '.join(f'{labels[pair]}={pair[0]:#x}-{pair[1]:#x}' for pair in sorted(unused))
                warnings.warn(f'No adjacent recorded probes matched --task {missing}', stacklevel=2)
            stream.write('<script id="capture-data" type="application/json">' + embedded_json(index) + '</script>')
            stream.write(after)
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
