"""Timeline records shared by the offline report and the local viewer."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import partial
import gc
import gzip
from itertools import accumulate, groupby, pairwise
import json
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from operator import itemgetter
import os
from pathlib import Path
import re
from shutil import copyfileobj
import signal
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import FrameType
from typing import IO, NamedTuple, cast
import warnings

from ..analysis.agent_summary import summarize_pc_stalls
from ..analysis.async_trace import Analysis, Plan, Wait, WarpEvent
from ..analysis.fidelity import paired_timings as paired_timings
from ..analysis.findings import LaunchFindings
from ..analysis.pm import fit_pm_clock, metric_alias, sample_windows
from ..analysis.selection import read_selection as read_selection
from ..timeline.trace_format import Dimensions
from ..timeline.capture import Capture, captures_from_dir
from ..timeline.scan import StandaloneScan
from ..analysis.diagnostics import TraceWork, WarpLifetime, summarize_launch_tail
from ..analysis.tensor import TensorLayout, analyze_execution
from ..analysis.work_kind import WorkKind, WorkKinds
from ..isa.common import split_instruction_guard
from ..isa.opcodes import (
    CALL_RET_CONTROL_FAMILIES, FALLTHROUGH_FAMILIES, MMA_FAMILIES, ORDINARY_CONTROL_FAMILIES,
    TMA_TRANSFER_FAMILIES, UNSUPPORTED_LINE_CONTROL_FAMILIES,
)
from .work_mix import WorkMix


def pack_analysis(analysis: Analysis) -> dict[str, object]:
    """Refer to the CTA's events by local warp and zero-based event order."""
    def ref(event: WarpEvent) -> tuple[int, int]:
        return event.warp, event.order

    def refs(events: Iterable[WarpEvent]) -> list[tuple[int, int]]:
        return [(event.warp, event.order) for event in events]

    def wait_pair(wait: Wait) -> tuple[tuple[int, int], tuple[int, int], int | None]:
        return ref(wait.begin), ref(wait.end), wait.entry_depth

    visits = []
    for visit in analysis.visits:
        visits.append(dict(
            track=visit.track, keep=visit.keep, slot=visit.slot, generation=visit.generation,
            waits=[wait_pair(wait) for wait in visit.waits],
            dependencies=[(refs(edge.sources), refs(edge.targets)) for edge in visit.dependencies()],
            pending=[refs(group) for group in visit.pending],
            first_mma=[refs(group) for group in visit.first_mma],
            releases=refs(visit.releases),
            next_acquire=wait_pair(visit.next_acquire) if visit.next_acquire else None,
            missing_consumers=visit.missing_consumers,
        ))
    # The result is only serialized. asdict() would first copy every depth sample.
    return dict(visits=visits, depths=[vars(d) for d in analysis.depths],
                roles={warp: vars(role) for warp, role in analysis.roles.items()},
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
    passes = pm.get('pass_captures')
    replayed = (pm.get('replay', 'none') != 'none' or pm.get('passes', 1) != 1 or
                pm.get('passes_collected', 1) != 1 or isinstance(passes, list) and len(passes) > 1)
    return dict(names=names, interval=pm.get('requested_interval_ns'), uncertainty=clock.uncertainty_ns,
                truncated=pm.get('truncated', False), chip=pm.get('chip'),
                replayed=replayed,
                windows=[(s.start_ns - origin, s.end_ns - origin, [s.values.get(name) for name in names])
                         for s in samples])


def wgmma_samples(marks: list[tuple[int, int, int, int]], windows: Iterable[tuple[int, int]],
                  uncertainty: int) -> list[dict[str, object]]:
    """Bin a confirmed group's static operation count once, at its earliest first-MMA probe.

    The inner and outer intervals bound sensitivity to the PM clock anchor alone.
    They say nothing about when the individual instructions execute on hardware.
    """
    marks.sort()
    times = [time for time, _, _, _ in marks]
    ops = list(accumulate((count for _, count, _, _ in marks), initial=0))
    samples: list[dict[str, object]] = []
    for start, stop in windows:
        first, end = bisect_left(times, start), bisect_left(times, stop)
        # Store cumulative counts for both edges. Combining consecutive windows
        # must apply the clock uncertainty only at the two outer boundaries.
        left = [ops[bisect_left(times, start + shift)] for shift in (-uncertainty, uncertainty)]
        right = [ops[bisect_left(times, stop + shift)] for shift in (-uncertainty, uncertainty)]
        example = marks[(first + end) // 2][2:] if first < end else None
        samples.append(dict(groups=end - first, operations=ops[end] - ops[first], left=left, right=right,
                            example=example))
    return samples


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
                 transitions: set[tuple[int, int]], labels: Mapping[tuple[int, int], str],
                 kinds: WorkKinds | None = None) -> dict[str, dict[str, object]]:
    """Describe the static contents of observed adjacent samples, never an opcode latency."""
    kinds = kinds or WorkKinds(report, table, set())
    sites = {s['site_id']: s for s in cast(list[dict[str, int]], report['sites'])}
    instructions = {int(pc): split_instruction_guard(text)
                    for pc, text in cast(Mapping[int | str, str], table['instructions']).items()
                    } if table and table.get('version') == 1 else {}
    control = ORDINARY_CONTROL_FAMILIES | CALL_RET_CONTROL_FAMILIES | UNSUPPORTED_LINE_CONTROL_FAMILIES
    # The PC range of a branching region does not say what ran, but the kind of work between its probes does.
    work_names: dict[WorkKind, str] = dict(compute='Compute', move='Data movement', wait='Wait', control='Control flow',
                                           other='Other instructions', unknown='Between probes')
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
        key, work = f'{start}:{stop}', kinds.adjacent(start, stop)
        if begin is None or end is None:
            windows[key] = dict(kind='unknown', name=work_names[work], work_kind=work)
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
            kind, name = 'control', f'{work_names[work]} across loop'
        elif end == begin:
            kind, name = 'unknown', 'Repeated boundary'
        elif complete and (families & control or 'WARPSYNC.COLLECTIVE' in opcodes):
            kind, name = 'control', work_names[work]
        else:
            kind, name = 'unknown', work_names[work]
        windows[key] = dict(kind=kind, name=label or name, annotated=bool(label), work_kind=work,
                            linear=linear, counts=dict(counts.most_common()) if linear else {},
                            guarded=sum(guard is not None for guard, body in region) if linear else 0)
    return windows


def write_block(stream: IO[str], key: str, content: str, *, json_lines: bool) -> None:
    """A named JSON block, either embedded in a report or streamed to the UI."""
    if json_lines:
        stream.write(f'["{key}",{content}]\n')
    else:
        stream.write(f'<script id="{key}" type="application/json">{content}</script>\n')


def write_cta_blocks(stream: IO[str], scan: StandaloneScan, rank_index: int | str, cta: Dimensions | None,
                     plan: Plan | None, layout: TensorLayout | None = None, *,
                     table: Mapping[str, object] | None = None,
                     labels: Mapping[tuple[int, int], str] | None = None,
                     task_keys: Sequence[str] = (), task_ends: Sequence[int] = (), json_lines: bool = False,
                     pm: dict[str, object] | None = None, block_prefix: str = 'cta') -> dict[str, object]:
    """Stream one CTA at a time, retaining only the launch index and phase statistics."""
    origin = plan.origin if plan else scan.time_origin
    work = TraceWork()
    findings = LaunchFindings(scan, plan, table)
    mix = WorkMix(scan, findings.kinds)
    lifetimes: list[WarpLifetime] = []
    blocks: list[dict[str, object]] = []
    durations: dict[str, Counter[int]] = defaultdict(Counter)
    marks: list[tuple[int, int, int, int]] = []
    match_pm = (cta is None and pm is not None and not pm.get('replayed') and
                any(metric_alias(name) == 'tensor_active_pct' for name in cast(list[str], pm.get('names', []))))
    transitions: set[tuple[int, int]] = set()
    range_sites: dict[str, set[tuple[int, int]]] = defaultdict(set)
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
    with_payload = {number for number, site in scan.sites.items() if site.has_payload}
    warps = scan.warps(cta, include_events=True, visit_order=True)
    for coords, group in groupby(warps, key=lambda w: w.cta):
        # Async matching needs the whole CTA. Ordinary timelines can stream one warp at a time.
        records = list(group) if plan else []
        first_warp = len(lifetimes)
        measured: list[tuple[int, int]] = []
        unpaired: list[tuple[int, int, int]] = []
        event_count = 0
        incomplete = False
        block_id = f'{block_prefix}-{rank_index}-{len(blocks)}'
        warp_rows: list[str] = []
        for warp in records if plan else group:
            work.observe(warp)
            findings.observe(warp)
            mix.observe(warp)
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
                range_sites[span.name].add((warp.events[start - 1].site_id, warp.events[stop - 1].site_id))
                key = span.name, warp.local
                if key in longest and longest[key][0] >= span.cycles:
                    continue
                longest[key] = span.cycles, len(blocks), start - 1
            events = [(ns - origin, site, clock, str(payload) if site in scan.wide_ids else payload)
                      if site in with_payload else (ns - origin, site, clock)
                      for site, ns, clock, payload, _ in warp.events]
            transitions.update(pairwise(map(itemgetter(0), warp.events)))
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
            warp_rows.append(embedded_json(row))
            if not warp.unmatched:
                continue
            paired = {order for interval in intervals for order in interval}
            unpaired.extend((warp.local, order, event.timestamp - origin)
                            for order, event in enumerate(warp.events)
                            if order not in paired and scan.sites[event.site_id].phase in ('start', 'end', 'push', 'pop'))
        coverage: dict[str, object]
        if plan:
            analysis, tensor = analyze_execution(scan, plan, coords, records=records, layout=layout)
            findings.observe_async(analysis)
            packed = pack_analysis(analysis)
            if tensor is None:
                coverage = {}
            else:
                bounds, missing = tensor
                packed['tensor'] = dict(bounds=bounds, missing=missing)
                coverage = dict(tensor=(len(bounds), len(bounds) + sum(missing.values())))
                if match_pm and not incomplete and coords not in scan.mixed_sm_ctas:
                    for number, bound in enumerate(bounds):
                        first = analysis.visits[bound.visit].first_mma[bound.edge]
                        marks.append((min(p.ns for p in first), bound.operations, len(blocks), number))
                # Keep the launch map independent of the per-CTA event payloads. A first
                # marker and a confirming return bracket work, not physical busy time.
                if (not analysis.health and not analysis.outstanding and
                        analysis.inference.get('wgmma_issue') != 'unknown'):
                    coverage['mma'] = merged_windows(
                        (min([p.ns for p in first]), max([w.end.ns for w in visit.waits]))
                        for visit in analysis.visits if visit.keep is not None for first in visit.first_mma)
                    coverage['before_end'] = merged_windows(
                        (min([p.ns for p in analysis.visits[g.visit].first_mma[g.edge]]), g.earliest_ns)
                        for g in bounds)
                else:
                    coverage['mma'] = []
        else:
            packed, coverage = None, {}
        content = '{"rows":[' + ','.join(warp_rows) + '],"async":' + embedded_json(packed) + '}'
        write_block(stream, block_id, content, json_lines=json_lines)
        window = work.windows.get(coords)
        last = window[1] if window else None
        members = lifetimes[first_warp:]
        entry = min(w.entry_ns for w in members) - origin
        blocks.append(dict(id=block_id, cta=coords, sm=None if coords in scan.mixed_sm_ctas else members[0].sm_id,
                           entry=entry, exit=last - origin if last else None,
                           mix=mix.finish(entry, last - origin, scan.warps_per_cta) if last else None,
                           last=[w.warp_in_cta for w in members if w.exit_ns == last],
                           warps=len(members), events=event_count, ranges=merged_windows(measured),
                           partial=incomplete or len(members) != scan.warps_per_cta, unpaired=unpaired, **coverage))
    if cta is not None and not blocks:
        raise ValueError(f'No warp records for CTA {cta}')
    if marks and pm is not None:
        windows = cast(list[tuple[int, int, list[float | None]]], pm['windows'])
        pm['wgmma'] = wgmma_samples(marks, ((a, b) for a, b, _ in windows), cast(int, pm['uncertainty']))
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
    kinds = findings.kinds
    return dict(
        kernel=scan.kernel, arch=scan.report.get('arch'), backend=scan.backend, origin=str(origin), grid=scan.grid,
        missing_headers=scan.missing_headers, warps_per_cta=scan.warps_per_cta,
        block=scan.block, cluster=scan.cluster,
        markers={i: s.name for i, s in scan.sites.items() if s.phase in ('mark', 'point') and s.has_payload},
        site_kinds=timeline_sites(plan) if plan else {}, site_trust=findings.trust,
        phase_kinds={name: kinds.named(range_sites[name]) for name in phases},
        taskKey=dict(sites=task_sites, ends=end_sites, index=task_index) if task_sites else None,
        tasks=task_windows(scan.report, table, transitions, labels or {}, kinds),
        sites={n: [s.name, s.phase, s.range_name] for n, s in scan.sites.items()},
        mix_ns=mix.slice_ns, blocks=blocks, phases=phases, longest=[(*key, *best) for key, best in longest.items()],
        launch_tail=tail, peaks=peaks, findings=findings.summarize(work, filtered=cta is not None), **diagnostics,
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


def viewer_page(*, interactive: bool) -> str:
    """Both viewers use the same timeline and the same block reader."""
    views = Path(__file__).parent
    template = (views / 'report.html').read_text()
    for part, filename in (('style', 'style.html'), ('tasks', 'tasks.html'), ('hierarchy', 'hierarchy.html'),
                           ('figure', 'figure.html'), ('compare', 'compare_view.html'), ('workspace', 'workspace.html')):
        include = interactive or part != 'workspace'
        fragment = (views / filename).read_text() if include else ''
        template = template.replace(f'<!--{part.upper()}-->', fragment)
    script = (views / 'workspace.js').read_text() if interactive else 'startReport();'
    return template.replace('<!--START-->', script)


def _write_compare_candidate(stream: IO[str], candidate: Path, *, json_lines: bool, cta: Dimensions | None,
                             infer_async: bool, async_plan: Path | None,
                             labels: Mapping[tuple[int, int], str]) -> None:
    """Stream an independent candidate capture for aligned A/B comparison."""
    captures = captures_from_dir(candidate)
    for capture in captures:
        if not isinstance(capture.report, Mapping) or not isinstance(capture.launch, Mapping):
            raise ValueError('Expected JSON objects in candidate patched.json and launch metadata')
    report = captures[0].report
    table = cast(Mapping[str, object] | None, report.get('sass'))
    entries = cast(list[dict[str, object]], report['sites'])
    pcs = {cast(int, entry['site_id']): cast(int, entry['original_pc']) for entry in entries
           if entry.get('original_pc') is not None}
    code_id = 'cmp-code-data'
    index = []
    for rank_index, capture in enumerate(captures):
        with capture.scan() as scan:
            try:
                enabled = infer_async or async_plan is not None or 'async_bindings' in scan.report
                plan = Plan(scan, async_plan) if enabled else None
            except (KeyError, TypeError) as error:
                raise ValueError(f'Invalid async bindings in {async_plan or candidate}: {error}') from error
            layout = TensorLayout(plan, scan.report, table) if plan and plan.actions else None
            pm = hardware_tracks(capture, scan)
            launch = write_cta_blocks(stream, scan, rank_index, cta, plan, layout,
                                      table=table, labels=labels, json_lines=json_lines, pm=pm,
                                      block_prefix='cmp-cta')
            rank_val = capture.launch.get('rank')
            dev_val = capture.launch.get('device')
            pc_stalls = summarize_pc_stalls(
                candidate, capture.report, top=10,
                expected_kernel=scan.kernel,
                expected_rank=rank_val if isinstance(rank_val, int) else None,
                expected_device=dev_val if isinstance(dev_val, int) else None,
                is_multi_rank=len(captures) > 1,
            )
            launch.update(rank=rank_val, device=dev_val, timings=None, title=None, pm=pm,
                          roles=plan.roles if plan else {}, passIndex=0, rankIndex=rank_index,
                          passName=candidate.name or candidate.resolve().name,
                          codeId=code_id, pcs=pcs, image=report.get('original_kernel_sha256'))
            if pc_stalls is not None:
                launch['pc_stalls'] = pc_stalls
            index.append(launch)
    code = dict(sites={entry['site_id']: entry for entry in entries}, sass=table,
                arch=report.get('arch'), barriers=report.get('probe_barriers'),
                machine=captures[0].machine_fields(table), schedule=report.get('probe_schedule'),
                layout=report.get('probe_layout'))
    write_block(stream, code_id, embedded_json(code), json_lines=json_lines)
    write_block(stream, 'compare-data', embedded_json(index), json_lines=json_lines)


class DecodedLaunch(NamedTuple):
    """What the launch index needs once the CTA blocks are written."""
    launch: dict[str, object]
    pm: dict[str, object] | None
    roles: dict[int, str]
    pc_stalls: dict[str, object] | None


STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def _unwind(number: int, frame: FrameType | None) -> None:
    # A closing terminal sends SIGHUP more than once, and a second signal must not interrupt the cleanup.
    # SIG_IGN would do that too, but a process that starts later would inherit it.
    for later in STOP_SIGNALS:
        signal.signal(later, lambda number, frame: None)
    sys.exit(128 + number)


def unwind_on_signals() -> None:
    """Leave through `finally` on Ctrl+C, on kill and when the terminal closes.

    Every process that starts decoders calls this, so that they stop with it and no temporary file stays.
    """
    for number in STOP_SIGNALS:
        if signal.getsignal(number) != signal.SIG_IGN:  # Set by nohup and for background jobs.
            signal.signal(number, _unwind)


LaunchJob = Callable[[IO[str]], DecodedLaunch]
DECODE_PROCESSES = min(4, os.cpu_count() or 1)  # Each one maps its own trace and holds one CTA at a time.


def decode_launch(stream: IO[str], folder: Path, capture: Capture, number: int, *, cta: Dimensions | None,
                  infer_async: bool, async_plan: Path | None, table: Mapping[str, object] | None,
                  labels: Mapping[tuple[int, int], str], task_keys: Sequence[str], task_ends: Sequence[int],
                  json_lines: bool, multi_rank: bool) -> DecodedLaunch:
    """Write the CTA blocks of one launch. Nothing here depends on another pass or rank."""
    with capture.scan() as scan:
        try:
            enabled = infer_async or async_plan is not None or 'async_bindings' in scan.report
            plan = Plan(scan, async_plan) if enabled else None
        except (KeyError, TypeError) as error:
            raise ValueError(f'Invalid async bindings in {async_plan or folder}: {error}') from error
        layout = TensorLayout(plan, scan.report, table) if plan and plan.actions else None
        pm = hardware_tracks(capture, scan)
        launch = write_cta_blocks(stream, scan, number, cta, plan, layout,
                                  table=table, labels=labels, task_keys=task_keys, task_ends=task_ends,
                                  json_lines=json_lines, pm=pm)
        rank_val = capture.launch.get('rank')
        dev_val = capture.launch.get('device')
        pc_stalls = summarize_pc_stalls(
            folder, capture.report, top=10,
            expected_kernel=scan.kernel,
            expected_rank=rank_val if isinstance(rank_val, int) else None,
            expected_device=dev_val if isinstance(dev_val, int) else None,
            is_multi_rank=multi_rank,
        )
        return DecodedLaunch(launch, pm, plan.roles if plan else {}, pc_stalls)


def _decode_to_file(job: LaunchJob, path: Path, results: Connection) -> None:
    """Child process entry. An exception travels to the parent, which raises it."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches the parent, which stops this process.
    gc.disable()  # Decoding allocates millions of tuples and no cycles. Scanning them costs a sixth of the time.
    try:
        with path.open('w', encoding='ascii') as stream:
            outcome: DecodedLaunch | Exception = job(stream)
    except Exception as error:
        outcome = error
    results.send(outcome)


def _decode_in_processes(stream: IO[str], jobs: Sequence[LaunchJob], processes: int) -> Iterator[DecodedLaunch]:
    """Decode launches side by side, but copy their blocks to the stream in order and as they are written."""
    context = get_context('spawn')
    waiting = deque(enumerate(jobs))
    running: deque[tuple[SpawnProcess, Connection, Path]] = deque()
    with TemporaryDirectory(prefix='aiket-decode-') as scratch:
        try:
            while waiting or running:
                while waiting and len(running) < processes:
                    number, job = waiting.popleft()
                    path = Path(scratch, str(number))
                    path.touch()
                    results, sender = context.Pipe(duplex=False)
                    process = context.Process(target=_decode_to_file, args=(job, path, sender), daemon=True)
                    process.start()
                    sender.close()
                    running.append((process, results, path))
                process, results, path = running[0]
                with path.open(encoding='ascii', newline='') as blocks:
                    while not results.poll(0.05):
                        copyfileobj(blocks, stream, 1024 * 1024)
                    try:
                        outcome: DecodedLaunch | Exception = results.recv()
                    except EOFError:
                        process.join()
                        raise ChildProcessError(f'A decoder process stopped with exit code {process.exitcode}') from None
                    copyfileobj(blocks, stream, 1024 * 1024)
                if isinstance(outcome, Exception):
                    raise outcome
                process.join()
                path.unlink()
                running.popleft()
                yield outcome
        finally:
            for process, _, _ in running:
                process.terminate()
                process.join()


def read_layouts(folders: Sequence[Path]) -> list[list[Capture]]:
    """Read the metadata of each pass: one list of ranks per folder. The traces stay on disk."""
    layouts = [captures_from_dir(folder) for folder in folders]
    for layout in layouts:
        for capture in layout:
            if not isinstance(capture.report, Mapping) or not isinstance(capture.launch, Mapping):
                raise ValueError('Expected JSON objects in patched.json and the launch metadata')
            kernel = capture.launch.get('kernel')
            if kernel and capture.report.get('kernel') and kernel != capture.report['kernel']:
                raise ValueError('Launch and patched.json refer to different kernels')
    return layouts


def write_report_data(stream: IO[str], directory: Path, *, json_lines: bool, cta: Dimensions | None = None,
                      infer_async: bool = False, async_plan: Path | None = None,
                      timings: Mapping[str, object] | None = None, sass: Mapping[str, object] | None = None,
                      title: str | None = None, passes: Sequence[Path] = (), tasks: Sequence[str] = (),
                      task_keys: Sequence[str] = (), task_ends: Sequence[int] = (), task_names: Path | None = None,
                      compare: Path | None = None, processes: int = 0) -> None:
    """Write one block per CTA, the code of each pass, then the launch index.

    With `processes`, up to that many launches decode at once in child processes.
    The output is the same either way.
    """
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
    layouts = read_layouts((directory, *passes))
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
    write_block(stream, 'task-names', embedded_json(names), json_lines=json_lines)
    tables = [cast(Mapping[str, object] | None, captures[0].report.get('sass')) for captures in layouts]
    if sass is not None:
        tables[0] = sass
    jobs: list[LaunchJob] = []
    for pass_index, (folder, captures, table) in enumerate(zip((directory, *passes), layouts, tables, strict=True)):
        for capture in captures:
            jobs.append(partial(
                decode_launch, folder=folder, capture=capture, number=len(jobs), cta=cta, infer_async=infer_async,
                async_plan=None if pass_index else async_plan, table=table, labels=labels,
                task_keys=task_keys, task_ends=task_ends, json_lines=json_lines, multi_rank=len(captures) > 1))
    decoded = _decode_in_processes(stream, jobs, processes) if processes else (job(stream) for job in jobs)
    index = []
    for pass_index, (folder, captures, table) in enumerate(zip((directory, *passes), layouts, tables, strict=True)):
        report = captures[0].report
        code_id = f'code-data-{pass_index}' if pass_index else 'code-data'
        entries = cast(list[dict[str, object]], report['sites'])
        pcs = {cast(int, entry['site_id']): cast(int, entry['original_pc']) for entry in entries
               if entry.get('original_pc') is not None}
        for rank_index, capture in enumerate(captures):
            launch, pm, roles, pc_stalls = next(decoded)
            for transition in cast(dict[str, object], launch['tasks']) if unused else ():
                begin, end = map(int, transition.split(':'))
                if begin in pcs and end in pcs:
                    unused.discard((pcs[begin], pcs[end]))
            launch.update(rank=capture.launch.get('rank'), device=capture.launch.get('device'),
                          timings=None if pass_index else timings, title=title, pm=pm,
                          roles=index[rank_index]['roles'] if pass_index else roles,
                          passIndex=pass_index, rankIndex=rank_index, passName=folder.name or folder.resolve().name,
                          codeId=code_id, pcs=pcs, image=report.get('original_kernel_sha256'))
            if pc_stalls is not None:
                launch['pc_stalls'] = pc_stalls
            index.append(launch)
        # Site IDs, clock locations and writeback layouts are local to a profiling pass.
        code = dict(sites={entry['site_id']: entry for entry in entries}, sass=table,
                    arch=report.get('arch'), barriers=report.get('probe_barriers'),
                    machine=captures[0].machine_fields(table), schedule=report.get('probe_schedule'),
                    layout=report.get('probe_layout'))
        write_block(stream, code_id, embedded_json(code), json_lines=json_lines)
    if unused:
        missing = ', '.join(f'{labels[pair]}={pair[0]:#x}-{pair[1]:#x}' for pair in sorted(unused))
        warnings.warn(f'No adjacent recorded probes matched --task {missing}', stacklevel=2)
    write_block(stream, 'capture-data', embedded_json(index), json_lines=json_lines)
    if compare is not None:
        _write_compare_candidate(stream, compare, json_lines=json_lines, cta=cta, infer_async=infer_async,
                                 async_plan=async_plan, labels=labels)


def export_report(directory: Path, output: Path, *, cta: Dimensions | None = None,
                  infer_async: bool = False, async_plan: Path | None = None,
                  timings: Mapping[str, object] | None = None, sass: Mapping[str, object] | None = None,
                  title: str | None = None, passes: Sequence[Path] = (), tasks: Sequence[str] = (),
                  task_keys: Sequence[str] = (), task_ends: Sequence[int] = (), task_names: Path | None = None,
                  compare: Path | None = None, processes: int = 0) -> None:
    archive = output.name.lower().endswith('.aiket.jsonl.gz')
    if not archive and output.suffix.lower() != '.html':
        raise ValueError('The report output must end in .html or .aiket.jsonl.gz')
    before, after = ('', '') if archive else viewer_page(interactive=False).split('<!--CAPTURES-->')
    with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with (gzip.open(path, 'wt', encoding='utf-8', compresslevel=1) if archive else
              path.open('w', encoding='utf-8')) as stream:
            stream.write(before)
            write_report_data(stream, directory, json_lines=archive, cta=cta, infer_async=infer_async,
                              async_plan=async_plan, timings=timings, sass=sass, title=title, passes=passes,
                              tasks=tasks, task_keys=task_keys, task_ends=task_ends, task_names=task_names,
                              compare=compare, processes=processes)
            stream.write(after)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)
