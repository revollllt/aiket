"""Structured hierarchical timeline and SASS boundary export for visualization frontends."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import groupby
from pathlib import Path
from typing import cast

from ..analysis.agent_summary import summarize_pc_stalls
from ..analysis.decode import collect_trace, write_json
from ..analysis.pm import (
    fit_pm_clock, metric_alias, metric_group, metric_unit, sample_windows,
)
from ..isa.common import split_instruction_guard
from ..isa.opcodes import FALLTHROUGH_FAMILIES, MMA_FAMILIES, TMA_TRANSFER_FAMILIES
from ..timeline.capture import Capture, captures_from_dir
from ..timeline.scan import StandaloneScan
from ..timeline.trace_format import Dimensions

UI_TRACE_SCHEMA = 'aiket_ui_trace'
UI_TRACE_VERSION = 1


def _int_keyed_instructions(raw: object) -> dict[int, str]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[int, str] = {}
    for key, val in raw.items():
        if not isinstance(val, str):
            continue
        try:
            pc = int(key, 0) if isinstance(key, str) else int(key)
        except (TypeError, ValueError):
            continue
        out[pc] = val
    return out


def _int_keyed_spans(raw: object) -> dict[int, tuple[int, int]]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[int, tuple[int, int]] = {}
    for key, val in raw.items():
        if not (isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) == 2):
            continue
        try:
            k = int(key, 0) if isinstance(key, str) else int(key)
            out[k] = (int(val[0]), int(val[1]))
        except (TypeError, ValueError):
            continue
    return out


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


def _extract_site_probe_details(
    report: Mapping[str, object],
) -> tuple[dict[str, dict[str, object]], dict[int, str], dict[int, str], dict[int, str]]:
    """Build normalized per-site probe metadata including CS2R clock PC and STG store PCs."""
    sass_tbl = report.get('sass')
    orig_insns = (
        _int_keyed_instructions(sass_tbl.get('instructions'))
        if isinstance(sass_tbl, Mapping) else {}
    )
    orig_lines = (
        _int_keyed_instructions(sass_tbl.get('lines'))
        if isinstance(sass_tbl, Mapping) else {}
    )
    layout = report.get('probe_layout')
    patched_insns = (
        _int_keyed_instructions(layout.get('instructions'))
        if isinstance(layout, Mapping) else {}
    )
    spans = _int_keyed_spans(layout.get('spans')) if isinstance(layout, Mapping) else {}
    schedule_meta = report.get('probe_schedule')
    default_schedule = (
        str(schedule_meta.get('requested') or schedule_meta.get('mode') or 'immediate')
        if isinstance(schedule_meta, Mapping) else 'immediate'
    )
    pair_site_ids: set[int] = set()
    sunk_site_ids: set[int] = set()
    fallback_site_ids: set[int] = set()
    explicit_clock_pc: dict[int, int] = {}
    explicit_store_pcs: dict[int, list[int]] = {}
    if isinstance(schedule_meta, Mapping):
        for pair in cast(Sequence[Mapping[str, object]], schedule_meta.get('pairs', ())):
            sids = [int(sid) for sid in cast(Sequence[int], pair.get('site_ids', ()))]
            c_pcs = [int(pc) for pc in cast(Sequence[int], pair.get('clock_pcs', ()))]
            s_pcs = [int(pc) for pc in cast(Sequence[int], pair.get('store_pcs', ()))]
            for idx, sid in enumerate(sids):
                pair_site_ids.add(sid)
                if idx < len(c_pcs):
                    explicit_clock_pc[sid] = c_pcs[idx]
                if idx < len(s_pcs):
                    explicit_store_pcs.setdefault(sid, []).append(s_pcs[idx])
        for item in cast(Sequence[Mapping[str, object]], schedule_meta.get('sunk', ())):
            sid = item.get('site_id')
            if not isinstance(sid, int):
                continue
            sunk_site_ids.add(sid)
            if isinstance(item.get('clock_pc'), int):
                explicit_clock_pc[sid] = int(cast(int, item['clock_pc']))
            if isinstance(item.get('store_pc'), int):
                explicit_store_pcs.setdefault(sid, []).append(int(cast(int, item['store_pc'])))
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
        span = spans.get(site_id)
        clock_pc: int | None = explicit_clock_pc.get(site_id)
        store_pcs: list[int] = list(explicit_store_pcs.get(site_id, ()))
        if span is not None:
            span_start, word_count = span
            for pc in (span_start + i * 16 for i in range(word_count)):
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
        elif site_id in sunk_site_ids:
            schedule_mode = 'sink'
        elif site_id in pair_site_ids:
            schedule_mode = default_schedule if default_schedule != 'immediate' else 'packed'
        elif site_id in fallback_site_ids:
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
    insertions = _int_keyed_spans(layout.get('insertions')) if isinstance(layout, Mapping) else {}
    probe_pc_set: set[int] = set()
    for start_pc, count in insertions.values():
        for i in range(count):
            probe_pc_set.add(start_pc + i * 16)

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
            pcs = list(range(orig_start, orig_end + 16, 16))
            present = [pc for pc in pcs if pc in orig_insns]
            complete = (orig_end > orig_start) and all(pc in orig_insns for pc in range(orig_start, orig_end, 16))
            for pc in present[:max_patched_insns]:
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

        # Scan all inserted probe instructions strictly inside (start_clock, end_clock) so
        # relocated/sunk writebacks landing between the two clock reads are always caught.
        if start_clock is not None and end_clock is not None and end_clock > start_clock and patched_insns:
            for pc in range(start_clock + 16, end_clock, 16):
                if pc not in probe_pc_set:
                    continue
                text = patched_insns.get(pc)
                if not text:
                    continue
                _, body = split_instruction_guard(text)
                if body and body.split()[0].partition('.')[0] == 'STG':
                    store_pc_set.add(pc)
        store_pcs = sorted(store_pc_set)

        store_inside: bool | None
        if start_clock is None or end_clock is None or end_clock <= start_clock or not patched_insns:
            store_inside = None
        else:
            store_inside = any(start_clock < stg < end_clock for stg in store_pcs)

        patched_sass: list[dict[str, object]] = []
        window_pcs: list[int] = []
        if start_clock is not None and end_clock is not None and end_clock >= start_clock and patched_insns:
            lo = min(start_clock, s_span[0] if s_span else start_clock)
            hi = max(
                end_clock,
                (e_span[0] + (e_span[1] - 1) * 16) if e_span and e_span[1] > 0 else end_clock,
                max(store_pcs) if store_pcs else end_clock,
            )
            if (hi - lo) // 16 + 1 <= max_patched_insns:
                window_pcs = [pc for pc in range(lo, hi + 16, 16) if pc in patched_insns]
            else:
                # Large interval: show head around start_clock and tail around end_clock + store.
                head_hi = min(hi, lo + (max_patched_insns // 2) * 16)
                tail_lo = max(head_hi + 16, hi - (max_patched_insns // 2) * 16)
                window_pcs = (
                    [pc for pc in range(lo, head_hi + 16, 16) if pc in patched_insns]
                    + [pc for pc in range(tail_lo, hi + 16, 16) if pc in patched_insns]
                )
        for pc in window_pcs:
            text = patched_insns[pc]
            if pc == start_clock:
                role = 'start_clock'
            elif pc == end_clock:
                role = 'end_clock'
            elif pc in store_pcs:
                role = 'store'
            elif pc in probe_pc_set:
                role = 'probe_overhead'
            elif start_clock is not None and end_clock is not None and start_clock < pc < end_clock:
                role = 'measured'
            else:
                role = 'context'
            patched_sass.append(dict(pc=pc, text=text, role=role))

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
            part = part.strip()
            if not part:
                continue
            if '-' in part:
                lo_s, hi_s = part.split('-', 1)
                if lo_s.isdigit() and hi_s.isdigit():
                    for w in range(int(lo_s), int(hi_s) + 1):
                        roles[w] = label
            elif part.isdigit():
                roles[int(part)] = label
    return roles


def _pack_sm_lanes(ctas: list[dict[str, object]]) -> int:
    """Assign greedy non-overlapping resident_lane indices per SM for multi-wave CTAs."""
    ctas.sort(key=lambda item: (int(cast(int, item['entry_ns'])), tuple(cast(Sequence[int], item['cta']))))
    lane_releases: list[int] = []
    for cta in ctas:
        entry_ns = int(cast(int, cta['entry_ns']))
        raw_exit = cta.get('exit_ns')
        exit_ns = int(raw_exit) if isinstance(raw_exit, int) else (1 << 62)
        chosen = -1
        for idx, release_ns in enumerate(lane_releases):
            if release_ns <= entry_ns:
                chosen = idx
                break
        if chosen < 0:
            chosen = len(lane_releases)
            lane_releases.append(exit_ns)
        else:
            lane_releases[chosen] = exit_ns
        cta['resident_lane'] = chosen
    return len(lane_releases)


def _export_rank_pm(capture: Capture, scan: StandaloneScan, hw_summary: Mapping[str, object] | None) -> dict[str, object] | None:
    pm = capture.load_pm()
    if pm is None:
        return None
    clock = fit_pm_clock(pm)
    if clock is None:
        return dict(reason='No PM clock anchors')
    origin = scan.time_origin
    last = max((end for start, _, _, end, *_ in scan.headers if start and end >= start), default=origin)
    samples = sample_windows(pm, clock, origin, last)
    if not samples:
        return dict(reason='No PM samples overlap the launch')
    raw_names = list(dict.fromkeys(name for s in samples for name in s.values))
    series: list[dict[str, object]] = []
    groups: dict[str, list[str]] = defaultdict(list)
    for raw_name in raw_names:
        alias = metric_alias(raw_name)
        grp = metric_group(alias)
        series.append(dict(
            alias=alias,
            metric=raw_name,
            group=grp,
            unit=metric_unit(raw_name),
        ))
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
                if not members:
                    continue
                mixed_sm = coords in scan.mixed_sm_ctas
                cta_sm: int | None = None if mixed_sm else members[0].sm
                cta_entry = min(w.entry for w in members) - origin
                exits = [w.exit - origin for w in members if w.exit >= w.entry]
                cta_exit = max(exits) if exits else None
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
                    w_entry = warp.entry - origin
                    w_exit = warp.exit - origin if warp.exit >= warp.entry else None
                    warps_out.append(dict(
                        warp_id=warp.local,
                        role=role_map.get(warp.local, 'unmarked'),
                        entry_ns=w_entry,
                        exit_ns=w_exit,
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
            pc_stalls = summarize_pc_stalls(
                trace_dir, capture.report, top=10,
                expected_kernel=scan.kernel,
                expected_rank=rank_val if isinstance(rank_val, int) else None,
                expected_device=dev_val if isinstance(dev_val, int) else None,
                is_multi_rank=len(captures) > 1,
            )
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
                pm=_export_rank_pm(capture, scan, hw_summary),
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
        probe_schedule=str(schedule_meta.get('requested') or schedule_meta.get('mode') or 'immediate') if isinstance(schedule_meta, Mapping) else 'immediate',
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
