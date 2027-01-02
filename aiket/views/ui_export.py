"""Structured hierarchical timeline and SASS boundary export for visualization frontends."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain, groupby, islice
from pathlib import Path
from typing import cast

from ..analysis.agent_summary import capture_pc_stalls
from ..analysis.decode import collect_trace, write_json
from ..analysis.pm import (
    launch_samples, metric_alias, metric_group, metric_unit,
)
from ..isa.common import split_instruction_guard
from ..isa.lineinfo import pc_pairs, pc_strings
from ..isa.opcodes import FALLTHROUGH_FAMILIES, MMA_FAMILIES, TMA_TRANSFER_FAMILIES
from ..timeline.capture import captures_from_dir
from ..timeline.scan import StandaloneScan
from ..timeline.trace_format import Dimensions

UI_TRACE_SCHEMA = 'aiket_ui_trace'
UI_TRACE_VERSION = 1


def _classify_original_sass(region: Sequence[tuple[str | None, str]], complete: bool,
                            begin: int, end: int) -> str:
    if end < begin:
        return 'control'
    if end == begin or not complete or not region:
        return 'unknown'
    opcodes = [body.split()[0] for _, body in region]
    families = {op.partition('.')[0] for op in opcodes}
    if not (families <= FALLTHROUGH_FAMILIES and 'WARPSYNC.COLLECTIVE' not in opcodes):
        return 'control'
    if families & MMA_FAMILIES:
        return 'mma'
    if families & TMA_TRANSFER_FAMILIES:
        return 'tma'
    if 'MUFU' in families:
        return 'sfu'
    if families & {'SHFL', 'FMNMX', 'REDUX'}:
        return 'reduce'
    if families & {'FMUL', 'FFMA', 'FADD', 'F2FP', 'HFMA2', 'HMUL2'}:
        return 'math'
    if families & {'LDG', 'STG', 'LDS', 'STS', 'LDSM', 'STSM', 'LDGSTS'}:
        return 'memory'
    if families & {'BAR', 'SYNCS', 'DEPBAR', 'WARPGROUP', 'MEMBAR'}:
        return 'sync'
    return 'other'


def _schedule_mode(schedule: object) -> str:
    if isinstance(schedule, Mapping):
        return str(schedule.get('requested') or schedule.get('mode') or 'immediate')
    return 'immediate'


def _extract_site_probe_details(
    report: Mapping[str, object],
) -> tuple[dict[str, dict[str, object]], dict[int, str], dict[int, str], dict[int, str]]:
    """Build normalized per-site probe metadata including CS2R clock PC and STG store PCs."""
    sass_tbl = report.get('sass')
    layout = report.get('probe_layout')
    orig_insns = dict(pc_strings(sass_tbl.get('instructions'))) if isinstance(sass_tbl, Mapping) else {}
    orig_lines = dict(pc_strings(sass_tbl.get('lines'))) if isinstance(sass_tbl, Mapping) else {}
    patched_insns = dict(pc_strings(layout.get('instructions'))) if isinstance(layout, Mapping) else {}
    spans = dict(pc_pairs(layout.get('spans'))) if isinstance(layout, Mapping) else {}
    schedule_meta = report.get('probe_schedule')
    default_schedule = _schedule_mode(schedule_meta)
    shared: dict[int, int] = {}
    pair_site_ids: set[int] = set()
    sunk_site_ids: set[int] = set()
    fallback_site_ids: set[int] = set()
    explicit_clock_pc: dict[int, int] = {}
    explicit_store_pcs: dict[int, list[int]] = {}
    if isinstance(schedule_meta, Mapping):
        for group in cast(Sequence[Mapping[str, object]], schedule_meta.get('shared_boundaries', ())):
            for member in cast(Sequence[int], group['logical_site_ids']):
                shared[member] = cast(int, group['physical_site_id'])
        for pair in cast(Sequence[Mapping[str, object]], schedule_meta.get('pairs', ())):
            sids = [int(sid) for sid in cast(Sequence[int], pair.get('site_ids', ()))]
            c_pcs = [int(pc) for pc in cast(Sequence[int], pair.get('clock_pcs', ()))]
            s_pcs = [int(pc) for pc in cast(Sequence[int], pair.get('store_pcs', ()))]
            pair_site_ids.update(sids)
            explicit_clock_pc.update(zip(sids, c_pcs))
            for sid, store in zip(sids, s_pcs):
                explicit_store_pcs.setdefault(sid, []).append(store)
        for item in cast(Sequence[Mapping[str, object]], schedule_meta.get('sunk', ())):
            sunk_id = item.get('site_id')
            if not isinstance(sunk_id, int):
                continue
            sunk_site_ids.add(sunk_id)
            clock_pc_raw, store_pc_raw = item.get('clock_pc'), item.get('store_pc')
            if isinstance(clock_pc_raw, int):
                explicit_clock_pc[sunk_id] = int(clock_pc_raw)
            if isinstance(store_pc_raw, int):
                explicit_store_pcs.setdefault(sunk_id, []).append(int(store_pc_raw))
        raw_fb = schedule_meta.get('fallback')
        if isinstance(raw_fb, Mapping):
            for k in raw_fb:
                try:
                    fallback_site_ids.add(int(k))
                except (TypeError, ValueError):
                    pass
    record_mode = str(report.get('record_mode', 'timeline'))

    site_index: dict[str, dict[str, object]] = {}
    for entry in cast(Sequence[Mapping[str, object]], report.get('sites', ())):
        site_id = int(cast(int, entry['site_id']))
        orig_pc = entry.get('original_pc')
        orig_pc_int = int(orig_pc) if isinstance(orig_pc, int) else None
        physical = shared.get(site_id, site_id)
        span = spans.get(physical)
        clock_pc: int | None = explicit_clock_pc.get(physical)
        store_pcs: list[int] = list(explicit_store_pcs.get(physical, ()))
        if span is not None:
            span_start, word_count = span
            for pc in range(span_start, span_start + word_count * 16, 16):
                text = patched_insns.get(pc)
                if not text:
                    continue
                _, body = split_instruction_guard(text)
                op = body.split()[0] if body else ''
                family = op.partition('.')[0]
                if family == 'CS2R' and 'SR_CLOCKLO' in body and clock_pc is None:
                    clock_pc = pc
                elif family == 'STG' and pc not in store_pcs:
                    store_pcs.append(pc)
        store_pcs.sort()
        if entry.get('schedule_mode'):
            schedule_mode = str(entry['schedule_mode'])
        elif record_mode != 'timeline':
            schedule_mode = record_mode
        elif physical in sunk_site_ids:
            schedule_mode = 'sink'
        elif physical in pair_site_ids:
            schedule_mode = default_schedule if default_schedule != 'immediate' else 'packed'
        elif physical in fallback_site_ids:
            schedule_mode = 'immediate'
        else:
            schedule_mode = default_schedule
        src_line = orig_lines.get(orig_pc_int) if orig_pc_int is not None else None
        site_index[str(site_id)] = dict(
            site_id=site_id,
            name=str(entry.get('name', '')),
            phase=str(entry.get('phase', 'mark')),
            original_pc=orig_pc_int,
            patched_span=list(span) if span is not None else None,
            schedule_mode=schedule_mode,
            clock_pc=clock_pc,
            store_pcs=store_pcs,
            source_line=src_line,
        )
    return site_index, orig_insns, orig_lines, patched_insns


def _build_interval_sass(
    report: Mapping[str, object],
    site_index: Mapping[str, Mapping[str, object]],
    orig_insns: Mapping[int, str],
    orig_lines: Mapping[int, str],
    patched_insns: Mapping[int, str],
    observed_pairs: set[tuple[int, int]],
    max_patched_insns: int = 128,
) -> dict[str, dict[str, object]]:
    """Build deduplicated original + patched SASS windows with SM clock & store highlights."""
    layout = report.get('probe_layout')
    insertions = dict(pc_pairs(layout.get('insertions'))) if isinstance(layout, Mapping) else {}
    probe_pc_set = {start + i * 16 for start, count in insertions.values() for i in range(count)}

    out: dict[str, dict[str, object]] = {}
    for start_id, end_id in sorted(observed_pairs):
        s_info = site_index.get(str(start_id))
        e_info = site_index.get(str(end_id))
        if s_info is None or e_info is None:
            continue
        key = f'{start_id}:{end_id}'
        orig_start = cast(int | None, s_info.get('original_pc'))
        orig_end = cast(int | None, e_info.get('original_pc'))

        # Original SASS slice between original_start_pc and original_end_pc.
        original_sass: list[dict[str, object]] = []
        region_pairs: list[tuple[str | None, str]] = []
        complete = False
        if orig_start is not None and orig_end is not None and orig_end >= orig_start:
            present = (pc for pc in range(orig_start, orig_end + 16, 16) if pc in orig_insns)
            complete = (orig_end > orig_start) and all(pc in orig_insns for pc in range(orig_start, orig_end, 16))
            for pc in islice(present, max_patched_insns):
                text = orig_insns[pc]
                if pc < orig_end:
                    region_pairs.append(split_instruction_guard(text))
                original_sass.append(dict(pc=pc, text=text, line=orig_lines.get(pc)))
        kind = (
            _classify_original_sass(region_pairs, complete, orig_start, orig_end)
            if orig_start is not None and orig_end is not None else 'unknown'
        )

        # Patched SASS slice covering [start_clock_pc .. end_clock_pc] plus trailing store span.
        start_clock = cast(int | None, s_info.get('clock_pc'))
        end_clock = cast(int | None, e_info.get('clock_pc'))
        s_span = cast(list[int] | None, s_info.get('patched_span'))
        e_span = cast(list[int] | None, e_info.get('patched_span'))
        store_pc_set = set(cast(list[int], s_info.get('store_pcs', ()))) | set(cast(list[int], e_info.get('store_pcs', ())))

        # Include sunk writebacks between the clock reads, even outside both site spans.
        store_inside = None
        if start_clock is not None and end_clock is not None and end_clock > start_clock and patched_insns:
            for pc in range(start_clock + 16, end_clock, 16):
                if pc in probe_pc_set and (probe := patched_insns.get(pc)):
                    _, body = split_instruction_guard(probe)
                    if body and body.split()[0].partition('.')[0] == 'STG':
                        store_pc_set.add(pc)
            store_inside = any(start_clock < stg < end_clock for stg in store_pc_set)
        store_pcs = sorted(store_pc_set)

        patched_sass: list[dict[str, object]] = []
        if start_clock is not None and end_clock is not None and end_clock >= start_clock and patched_insns:
            lo = min(start_clock, s_span[0] if s_span else start_clock)
            hi = max(
                end_clock,
                (e_span[0] + (e_span[1] - 1) * 16) if e_span and e_span[1] > 0 else end_clock,
                max(store_pcs) if store_pcs else end_clock,
            )
            window_pcs: Iterable[int] = range(lo, hi + 16, 16)
            if (hi - lo) // 16 + 1 > max_patched_insns:
                # Large intervals retain both clock boundaries and the trailing stores.
                half_span = (max_patched_insns // 2) * 16
                head_hi = min(hi, lo + half_span)
                tail_lo = max(head_hi + 16, hi - half_span)
                window_pcs = chain(range(lo, head_hi + 16, 16), range(tail_lo, hi + 16, 16))
            for pc in window_pcs:
                if pc not in patched_insns:
                    continue
                if pc == start_clock:
                    role = 'start_clock'
                elif pc == end_clock:
                    role = 'end_clock'
                elif pc in store_pc_set:
                    role = 'store'
                elif pc in probe_pc_set:
                    role = 'probe_overhead'
                else:
                    role = 'measured' if start_clock < pc < end_clock else 'context'
                patched_sass.append(dict(pc=pc, text=patched_insns[pc], role=role))

        schedule_mode = str(e_info.get('schedule_mode') or s_info.get('schedule_mode') or 'immediate')
        out[key] = dict(
            start_site_id=start_id,
            end_site_id=end_id,
            name=str(s_info.get('name', '')) or str(e_info.get('name', '')),
            kind=kind,
            schedule_mode=schedule_mode,
            original_start_pc=orig_start,
            original_end_pc=orig_end,
            start_clock_pc=start_clock,
            end_clock_pc=end_clock,
            store_pcs=store_pcs,
            store_inside_clock_window=store_inside,
            original_sass=original_sass,
            patched_sass=patched_sass,
        )
    return out


def _expand_warp_role_map(warp_roles: Sequence[Mapping[str, object]]) -> dict[int, str]:
    """Map local warp index -> readable role label from warp_roles summary."""
    roles: dict[int, str] = {}
    for group in warp_roles:
        spec = str(group.get('warps', ''))
        top_phases = cast(Sequence[Mapping[str, object]], group.get('top_phases', ()))
        label = str(top_phases[0].get('phase', 'unmarked')) if top_phases else 'unmarked'
        for part in spec.split(','):
            first, sep, last = part.strip().partition('-')
            if first.isdigit() and (not sep or last.isdigit()):
                for warp in range(int(first), int(last or first) + 1):
                    roles[warp] = label
    return roles


def _pack_sm_lanes(ctas: list[dict[str, object]]) -> int:
    """Assign greedy non-overlapping resident_lane indices per SM for multi-wave CTAs."""
    ctas.sort(key=lambda item: (int(cast(int, item['entry_ns'])), tuple(cast(Sequence[int], item['cta']))))
    lane_releases: list[int] = []
    for cta in ctas:
        entry_ns = int(cast(int, cta['entry_ns']))
        raw_exit = cta.get('exit_ns')
        exit_ns = int(raw_exit) if isinstance(raw_exit, int) else (1 << 62)
        for chosen, release_ns in enumerate(lane_releases):
            if release_ns <= entry_ns:
                lane_releases[chosen] = exit_ns
                break
        else:
            chosen = len(lane_releases)
            lane_releases.append(exit_ns)
        cta['resident_lane'] = chosen
    return len(lane_releases)


def _export_rank_pm(
    pm: Mapping[str, object] | None, scan: StandaloneScan, hw_summary: Mapping[str, object] | None,
) -> dict[str, object] | None:
    if pm is None:
        return None
    aligned = launch_samples(pm, scan)
    if isinstance(aligned, str):
        return dict(reason=aligned)
    clock, origin, samples, raw_names = aligned
    series: list[dict[str, object]] = []
    groups: dict[str, list[str]] = defaultdict(list)
    for raw_name in raw_names:
        alias = metric_alias(raw_name)
        grp = metric_group(alias)
        series.append(dict(alias=alias, metric=raw_name, group=grp, unit=metric_unit(raw_name)))
        groups[grp].append(alias)
    out: dict[str, object] = dict(
        chip=str(pm.get('chip', 'unknown')),
        preset=str(pm.get('preset', 'custom')),
        passes_requested=int(cast(int, pm.get('passes_requested', 1))),
        passes_collected=int(cast(int, pm.get('passes_collected', 1))),
        interval_ns=pm.get('requested_interval_ns'),
        uncertainty_ns=clock.uncertainty_ns,
        truncated=bool(pm.get('truncated', False)),
        groups=dict(groups),
        series=series,
        windows=[
            [s.start_ns - origin, s.end_ns - origin, [s.values.get(name) for name in raw_names]]
            for s in samples
        ],
    )
    if isinstance(hw_summary, Mapping) and isinstance(hw_summary.get('hw_sol'), Mapping):
        out['hw_sol'] = hw_summary['hw_sol']
    return out


def build_ui_trace(
    trace_dir: Path,
    *,
    cta_filter: Dimensions | None = None,
    sm_filter: set[int] | None = None,
    include_marks: bool = True,
) -> dict[str, object]:
    """Build a versioned hierarchical Rank->SM(lanes)->CTA->Warp + SASS + PM UI payload."""
    captures = captures_from_dir(trace_dir)
    if not captures:
        raise ValueError(f'No captures found in {trace_dir}')
    base_report = captures[0].report
    site_index, orig_insns, orig_lines, patched_insns = _extract_site_probe_details(base_report)
    observed_pairs: set[tuple[int, int]] = set()
    ranks_out: list[dict[str, object]] = []

    for rank_idx, capture in enumerate(captures):
        pm_data = capture.load_pm()
        with capture.scan() as scan:
            summary = collect_trace(
                scan, launch_meta=capture.launch, cta_filter=cta_filter, sm_filter=sm_filter, pm_data=pm_data,
            )
            origin = scan.time_origin
            role_map = _expand_warp_role_map(cast(Sequence[Mapping[str, object]], summary.get('warp_roles', ())))
            sm_buckets: dict[int | None, list[dict[str, object]]] = defaultdict(list)
            max_rel_ns = 0

            for coords, group in groupby(scan.warps(cta_filter, sm_filter, include_events=True), key=lambda w: w.cta):
                members = list(group)
                mixed_sm = coords in scan.mixed_sm_ctas
                cta_sm: int | None = None if mixed_sm else members[0].sm
                cta_entry = min(w.entry for w in members) - origin
                cta_exit = max((w.exit - origin for w in members if w.exit >= w.entry), default=None)
                if cta_exit is not None and cta_exit > max_rel_ns:
                    max_rel_ns = cta_exit

                warps_out: list[dict[str, object]] = []
                cta_partial = mixed_sm or len(members) != scan.warps_per_cta
                for warp in members:
                    missing_exit = warp.exit < warp.entry
                    w_partial = bool(
                        missing_exit or warp.unmatched or warp.overflow or warp.wrapped
                        or warp.index in scan.ambiguous_clock_warps
                    )
                    cta_partial |= w_partial
                    intervals_out: list[dict[str, object]] = []
                    for span in warp.ranges:
                        observed_pairs.add((span.start_site_id, span.end_site_id))
                        intervals_out.append(dict(
                            name=span.name,
                            start_ns=span.start - origin,
                            end_ns=span.end - origin,
                            cycles=span.cycles,
                            start_site_id=span.start_site_id,
                            end_site_id=span.end_site_id,
                            sass_key=f'{span.start_site_id}:{span.end_site_id}',
                        ))
                    marks_out: list[dict[str, object]] = []
                    if include_marks:
                        for ev in warp.events:
                            site = scan.sites.get(ev.site_id)
                            if site is not None and site.phase in ('mark', 'point', 'sync'):
                                marks_out.append(dict(
                                    site_id=ev.site_id,
                                    name=site.name,
                                    phase=site.phase,
                                    ts_ns=ev.timestamp - origin,
                                    clock=ev.clock,
                                    payload=ev.payload if site.has_payload else None,
                                ))
                    warps_out.append(dict(
                        warp_id=warp.local,
                        role=role_map.get(warp.local, 'unmarked'),
                        entry_ns=warp.entry - origin,
                        exit_ns=None if missing_exit else warp.exit - origin,
                        partial=w_partial,
                        intervals=intervals_out,
                        marks=marks_out,
                    ))
                sm_buckets[cta_sm].append(dict(
                    cta=list(coords),
                    entry_ns=cta_entry,
                    exit_ns=cta_exit,
                    partial=cta_partial,
                    warps=warps_out,
                ))

            sms_out: list[dict[str, object]] = []
            for sm_id in sorted(sm_buckets, key=lambda sid: (sid is None, sid if sid is not None else 0)):
                ctas = sm_buckets[sm_id]
                lane_count = _pack_sm_lanes(ctas)
                sms_out.append(dict(sm_id=sm_id, lane_count=lane_count, ctas=ctas))

            hw_summary = cast(Mapping[str, object] | None, summary.get('hardware_utilization'))
            rank_val = capture.launch.get('rank')
            dev_val = capture.launch.get('device')
            pc_stalls = capture_pc_stalls(trace_dir, capture, scan.kernel, top=10, multi_rank=len(captures) > 1)
            clock_summary = cast(Mapping[str, object], summary.get('clock_summary', {}))
            eff_mhz = summary.get('effective_sm_clock_mhz')
            if eff_mhz is None:
                eff_mhz = clock_summary.get('effective_sm_clock_mhz')
            ranks_out.append(dict(
                rank=rank_val if isinstance(rank_val, int) else rank_idx,
                device=dev_val if isinstance(dev_val, int) else 0,
                origin_ns=origin,
                span_ns=max_rel_ns,
                grid=list(scan.grid),
                block=list(scan.block),
                warps_per_cta=scan.warps_per_cta,
                effective_sm_clock_mhz=eff_mhz,
                warp_roles=summary.get('warp_roles', []),
                pm=_export_rank_pm(pm_data, scan, hw_summary),
                pc_stalls=pc_stalls,
                sms=sms_out,
            ))

    interval_sass = _build_interval_sass(
        base_report, site_index, orig_insns, orig_lines, patched_insns, observed_pairs,
    )
    launch0 = captures[0].launch
    device_info = (
        dict(
            name=launch0.get('device_name'),
            sm_count=launch0.get('sm_count'),
            hw_peak_bw_gbs=launch0.get('hw_peak_bw_gbs'),
        )
        if any(launch0.get(k) is not None for k in ('device_name', 'sm_count', 'hw_peak_bw_gbs'))
        else None
    )
    schedule_meta = base_report.get('probe_schedule')
    return dict(
        schema=UI_TRACE_SCHEMA,
        version=UI_TRACE_VERSION,
        kernel=str(base_report.get('kernel', '')),
        arch=base_report.get('arch'),
        backend=str(base_report.get('backend', 'unknown')),
        slab_mode=str(base_report.get('slab_mode', 'standard')),
        probe_schedule=_schedule_mode(schedule_meta),
        device=device_info,
        sites=site_index,
        interval_sass=interval_sass,
        ranks=ranks_out,
    )


def export_ui_trace(
    trace_dir: Path,
    output: Path,
    *,
    cta_filter: Dimensions | None = None,
    sm_filter: set[int] | None = None,
    include_marks: bool = True,
) -> dict[str, object]:
    """Write a structured hierarchical UI JSON file and return the payload."""
    payload = build_ui_trace(trace_dir, cta_filter=cta_filter, sm_filter=sm_filter, include_marks=include_marks)
    write_json(output, payload)
    return payload
