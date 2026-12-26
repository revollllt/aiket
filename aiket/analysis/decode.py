"""Decode single launches and aggregate measurements from ordered rank captures."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import heapq
import json
from pathlib import Path
from typing import cast

from .pm import PmPhaseAccumulator
from ..timeline.calibration import DEFAULT_SM_CLOCK_MHZ, MAX_NS_PER_CYCLE, MIN_NS_PER_CYCLE
from .async_trace import summarize_async_tracks
from .diagnostics import (
    VisitDynamics, WarpLifetime, summarize_clock_coverage, summarize_launch_tail, TraceWork,
    summarize_visit_dynamics,
)
from ..timeline.trace_format import Dimensions, Event as Event, Interval, Site, Warp as Warp
from ..timeline.capture import Capture, rank_captures as rank_captures, captures_from_dir as captures_from_dir
from ..timeline.scan import Buffer, HEADER as HEADER, MASK26 as MASK26, RECORD as RECORD, StandaloneScan, dimensions, resolve_cluster


def _format_warp_ranges(warps: Sequence[int]) -> str:
    """Compress sorted warp indices into compact ranges like '0-1,4-7'."""
    if not warps:
        return ''
    parts: list[str] = []
    start = prev = warps[0]
    for w in warps[1:]:
        if w == prev + 1:
            prev = w
        else:
            parts.append(f'{start}-{prev}' if prev > start else str(start))
            start = prev = w
    parts.append(f'{start}-{prev}' if prev > start else str(start))
    return ','.join(parts)


def _summarize_warp_roles(
    role_lifetimes: Mapping[int, list[int]],
    role_recorded_ns: Mapping[int, int],
    role_phase_ns: Mapping[int, Mapping[str, int]],
) -> list[dict[str, object]]:
    """Group local warps by observed phase signature and summarize time shares."""
    if not any(role_phase_ns.values()):
        return []
    groups: dict[frozenset[str], list[int]] = defaultdict(list)
    for w in sorted(role_lifetimes):
        sig = frozenset(name for name, ns in role_phase_ns.get(w, {}).items() if ns > 0)
        groups[sig].append(w)
    ordered = sorted(groups.items(), key=lambda item: item[1][0])
    out: list[dict[str, object]] = []
    for _sig, w_list in ordered:
        spans = sorted(ns for w in w_list for ns in role_lifetimes[w])
        total_life = sum(spans)
        if not spans or total_life <= 0:
            continue
        med_ns = spans[len(spans) // 2]
        total_rec = sum(role_recorded_ns.get(w, 0) for w in w_list)
        phase_totals: dict[str, int] = defaultdict(int)
        for w in w_list:
            for pname, ns in role_phase_ns.get(w, {}).items():
                phase_totals[pname] += ns
        top_phases = sorted(phase_totals.items(), key=lambda item: (-item[1], item[0]))[:2]
        out.append(dict(
            warps=_format_warp_ranges(w_list),
            warp_count=len(w_list),
            median_span_us=round(med_ns / 1000.0, 2),
            recorded_pct=round(100.0 * total_rec / total_life, 1),
            top_phases=[dict(phase=pname, pct=round(100.0 * p_ns / total_life, 1)) for pname, p_ns in top_phases],
        ))
    return out


def collect_trace(scan: StandaloneScan, *, detailed: bool = False, include_events: bool = False,
                  cta_filter: Dimensions | None = None, sm_filter: set[int] | None = None,
                  warp_filter: set[int] | None = None, top_k: int = 10,
                  work_sites: set[int] | None = None,
                  launch_meta: Mapping[str, object] | None = None, cluster: Dimensions | None = None,
                  combined_durations: dict[str, list[int]] | None = None,
                  pm_data: Mapping[str, object] | None = None) -> dict[str, object]:
    cluster, cluster_source = resolve_cluster(scan.grid, cluster,
                                              cast(Sequence[int] | None, (launch_meta or {}).get('cluster')),
                                              existing=(scan.cluster, scan.cluster_source))
    durations: dict[str, list[int]] = defaultdict(list)
    cycles: dict[str, list[int]] = defaultdict(list)
    slowest: list[tuple[int, int, Interval, int, Dimensions, int]] = []
    payloads: set[int] = set()
    if work_sites is not None and (not work_sites or not work_sites <= scan.sites.keys() - scan.sync_ids):
        raise ValueError('Expected non-sync work site IDs from this capture')
    work = TraceWork(work_sites)
    lifetimes: list[int] = []
    lifetime_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    range_rows: list[dict[str, object]] = []
    warp_lifetimes: list[WarpLifetime] = []
    visits = VisitDynamics()
    site_table = scan.site_table
    earliest: int | None = None
    latest: int | None = None
    pm_acc: PmPhaseAccumulator | None = None
    if pm_data is not None:
        hdr_entries = [entry for entry, *_ in scan.headers if entry]
        hdr_exits = [exit_ns for entry, _, _, exit_ns, *_ in scan.headers if entry and exit_ns >= entry]
        if hdr_entries and hdr_exits:
            pm_acc = PmPhaseAccumulator(pm_data, min(hdr_entries), max(hdr_exits))
    active = events = ranges = 0
    bubble_warps = 0
    bubble_truncated_warps = 0
    bubble_active_ns = 0
    bubble_lifetime_ns = 0
    top_gaps: list[tuple[int, int, str, str, int, Dimensions, int]] = []
    role_lifetimes: dict[int, list[int]] = defaultdict(list)
    role_recorded_ns: dict[int, int] = defaultdict(int)
    role_phase_ns: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for warp in scan.warps(cta_filter, sm_filter, warp_filter, include_events=include_events, visit_order=True):
        lifetime = WarpLifetime.from_warp(warp)
        warp_lifetimes.append(lifetime)
        truncated = lifetime.last_phase_status == 'incomplete_history'
        # Nested push/pop visits close inside-out. Opening record ordinals survive clock quantization.
        ordered_visits = sorted(zip(warp.range_start_order, warp.ranges)) if not truncated else []
        visits.observe(warp.local, (interval for _, interval in ordered_visits), truncated)
        active += 1
        events += warp.event_count
        work.observe(warp)
        if warp.first_ns is not None and warp.last_ns is not None:
            earliest = warp.first_ns if earliest is None else min(earliest, warp.first_ns)
            latest = warp.last_ns if latest is None else max(latest, warp.last_ns)
        if warp.exit >= warp.entry:
            w_life = warp.exit - warp.entry
            lifetimes.append(w_life)
            role_lifetimes[warp.local].append(w_life)
            if warp.ranges:
                w_spans = sorted((r.start, r.end, r.name) for r in warp.ranges)
                merged_active = 0
                cur_s, cur_e, cur_name = w_spans[0]
                for s_ns, e_ns, r_name in w_spans[1:]:
                    if s_ns > cur_e:
                        merged_active += cur_e - cur_s
                        gap = s_ns - cur_e
                        if len(top_gaps) < 5 or gap > top_gaps[0][0]:
                            g_item = (gap, -ranges, cur_name, r_name, warp.sm, warp.cta, warp.local)
                            if len(top_gaps) < 5:
                                heapq.heappush(top_gaps, g_item)
                            else:
                                heapq.heapreplace(top_gaps, g_item)
                        cur_s, cur_e, cur_name = s_ns, e_ns, r_name
                    elif e_ns > cur_e:
                        cur_e, cur_name = e_ns, r_name
                merged_active += cur_e - cur_s
                clamped_active = min(merged_active, w_life)
                bubble_warps += 1
                bubble_active_ns += clamped_active
                if truncated:
                    recorded_span = max(clamped_active, w_spans[-1][1] - w_spans[0][0])
                    bubble_lifetime_ns += min(w_life, recorded_span)
                    bubble_truncated_warps += 1
                else:
                    bubble_lifetime_ns += w_life
                role_recorded_ns[warp.local] += clamped_active
        if detailed:
            location: dict[str, object] = dict(
                warp_index=warp.index, cta_id=list(warp.cta), warp_in_cta=warp.local, sm_id=warp.sm
            )
            if warp.entry_hw_warp_id is not None:
                location['entry_hw_warp_id'] = warp.entry_hw_warp_id
            if warp.exit:
                lifetime_rows.append(dict(location, start_ns=warp.entry, end_ns=warp.exit,
                                          duration_ns=warp.exit - warp.entry))
            for event in warp.events:
                site = cast(Site, site_table[event.site_id])
                event_rows.append(dict(location, site_id=event.site_id, name=site.name, phase=site.phase,
                                       ts_ns=event.timestamp, sm_cycles=event.clock, payload=event.payload,
                                       raw_payload=event.raw_payload))
        for interval in warp.ranges:
            duration = interval.end - interval.start
            ranges += 1
            durations[interval.name].append(duration)
            cycles[interval.name].append(interval.cycles)
            payloads.add(interval.payload)
            role_phase_ns[warp.local][interval.name] += duration
            if pm_acc is not None:
                pm_acc.observe_range(interval.name, interval.start, interval.end)
            if top_k > 0 and (len(slowest) < top_k or duration > slowest[0][0]):
                item = duration, -ranges, interval, warp.sm, warp.cta, warp.local
                if len(slowest) < top_k:
                    heapq.heappush(slowest, item)
                else:
                    heapq.heapreplace(slowest, item)
            if detailed:
                range_rows.append(dict(location, name=interval.name, start_ns=interval.start, end_ns=interval.end,
                                       duration_ns=duration, duration_sm_cycles=interval.cycles, payload=interval.payload))

    unmatched, overflow, wrapped = work.unmatched, work.overflow, work.wrapped
    phase_stats: dict[str, dict[str, int]] = {}
    reg_summary: dict[str, dict[str, object]] = {}
    if scan.record_mode == 'reg-sum':
        per_name_sums: dict[str, list[int]] = defaultdict(list)
        per_name_counts: dict[str, list[int]] = defaultdict(list)
        per_name_means_cyc: dict[str, list[float]] = defaultdict(list)
        per_name_means_ns: dict[str, list[int]] = defaultdict(list)
        per_name_sum_ns: dict[str, list[int]] = defaultdict(list)
        per_name_warp_life_cyc: dict[str, float] = defaultdict(float)
        per_name_local_warps: dict[str, set[int]] = defaultdict(set)
        wrap_warning = False
        for _widx, _cta, _local, _sm, entry, exit_ns, rate, pairs in scan.reg_counters(cta_filter, sm_filter, warp_filter):
            _, entry_clk, _, _, exit_clk, _ = scan.headers[_widx]
            warp_life_cyc = 0.0
            if exit_ns > entry and rate > 0:
                est_cyc = (exit_ns - entry) / rate
                if est_cyc >= 0.9 * (1 << 32):
                    wrap_warning = True
                    warp_life_cyc = est_cyc
                elif exit_clk != entry_clk:
                    warp_life_cyc = float((exit_clk - entry_clk) & 0xFFFFFFFF)
                else:
                    warp_life_cyc = est_cyc
            for name, sum_cyc, cnt in pairs:
                if cnt == 0:
                    continue
                per_name_sums[name].append(sum_cyc)
                per_name_counts[name].append(cnt)
                mean_cyc = sum_cyc / cnt
                per_name_means_cyc[name].append(mean_cyc)
                per_name_means_ns[name].append(round(mean_cyc * rate))
                sum_ns_val = round(sum_cyc * rate)
                per_name_sum_ns[name].append(sum_ns_val)
                per_name_warp_life_cyc[name] += warp_life_cyc
                per_name_local_warps[name].add(_local)
                role_phase_ns[_local][name] += sum_ns_val
                ranges += cnt
                events += 2 * cnt
        for name in sorted(per_name_sums):
            sums = sorted(per_name_sums[name])
            cnts = sorted(per_name_counts[name])
            m_cycs = sorted(per_name_means_cyc[name])
            m_ns = sorted(per_name_means_ns[name])
            s_ns = sorted(per_name_sum_ns[name])
            nw = len(sums)
            total_cnt = sum(cnts)
            total_cyc = sum(sums)
            total_ns = sum(s_ns)
            mean_cyc_all = total_cyc / total_cnt
            mean_ns_all = round(total_ns / total_cnt)
            life_cyc = per_name_warp_life_cyc[name]
            pct_life = round(100.0 * total_cyc / life_cyc, 2) if life_cyc > 0 else None
            local_warps = sorted(per_name_local_warps[name])
            reg_summary[name] = dict(
                active_warps=nw,
                active_local_warps=local_warps,
                total_count=total_cnt,
                total_cycles=total_cyc,
                total_ns=total_ns,
                pct_of_active_warp_cycles=pct_life,
                mean_cycles_per_visit=round(mean_cyc_all, 2),
                mean_ns_per_visit=mean_ns_all,
                p50_warp_sum_cycles=sums[nw // 2],
                p95_warp_sum_cycles=sums[int(nw * .95)],
                max_warp_sum_cycles=sums[-1],
                p50_warp_sum_ns=s_ns[nw // 2],
                p50_warp_count=cnts[nw // 2],
                p50_warp_mean_cycles=round(m_cycs[nw // 2], 2),
                wrap_warning=wrap_warning,
            )
            phase_stats[name] = dict(
                count=total_cnt, total_ns=total_ns, min_ns=m_ns[0], max_ns=m_ns[-1],
                p50_ns=m_ns[nw // 2], median_ns=m_ns[nw // 2], p95_ns=m_ns[int(nw * .95)],
                p50_cycles=round(m_cycs[nw // 2]), median_sm_cycles=round(m_cycs[nw // 2]),
            )
    for name, times in sorted(durations.items()):
        times.sort()
        cycles[name].sort()
        n = len(times)
        median = times[n // 2]
        median_cycles = cycles[name][n // 2]
        phase_stats[name] = dict(count=n, total_ns=sum(times), min_ns=times[0], max_ns=times[-1],
                                 p50_ns=median, median_ns=median, p95_ns=times[int(n * .95)],
                                 p50_cycles=median_cycles, median_sm_cycles=median_cycles)
        if combined_durations is not None:
            combined_durations.setdefault(name, []).extend(times)
    span = latest - earliest if earliest is not None and latest is not None else 0
    lifetimes.sort()
    windows = sorted((end - start, cta, sm) for cta, (start, end, sm) in work.windows.items())
    n = len(windows)
    lifetime_stats = dict(min_ns=lifetimes[0] if lifetimes else 0, max_ns=lifetimes[-1] if lifetimes else 0,
                          p50_ns=lifetimes[len(lifetimes) // 2] if lifetimes else 0, kernel_span_ns=span)
    result: dict[str, object] = dict(
        schema_version=2, kernel=scan.kernel, candidate_register_count=scan.report.get('candidate_register_count'),
        original_register_count=scan.report.get('original_register_count'), backend=scan.backend,
        clock_policy='standalone_sm_clock_with_globaltimer_anchors',
        grid=list(scan.grid), block=list(scan.block), num_warps=scan.num_warps, active_warps=active,
        anchored_sms=len(scan.calibrators), inline_sync_anchors=scan.sync_count, effective_sm_clock_mhz=scan.mhz,
        overflow_mode=scan.mode, capacity_per_warp=scan.capacity, total_events=events, total_ranges=ranges,
        **({'record_mode': scan.record_mode} if scan.record_mode != 'timeline' else {}),
        **({'reg_summary': reg_summary} if reg_summary else {}),
        unmatched_events=unmatched, overflow_warps=overflow, ring_wrapped_warps=wrapped, phase_stats=phase_stats,
        clock_bounds=dict(min_ts_ns=earliest, max_ts_ns=latest, kernel_span_ns=span),
        launch_meta=dict(launch_meta or {}), cluster=cluster, cluster_source=cluster_source,
        top_slowest=[dict(name=r.name, duration_ns=d, cycles=r.cycles, sm_id=sm, cta_id=list(cta),
                          warp_in_cta=w, payload=r.payload) for d, _, r, sm, cta, w in sorted(slowest, reverse=True)],
        payload_summary=dict(unique_count=len(payloads), min=min(payloads, default=None),
                             max=max(payloads, default=None), total=ranges),
        cta_summary=dict(cta_count=n, min_duration_ns=windows[0][0] if n else 0,
                         p50_duration_ns=windows[n // 2][0] if n else 0, p95_duration_ns=windows[int(n * .95)][0] if n else 0,
                         max_duration_ns=windows[-1][0] if n else 0, median_cta=list(windows[n // 2][1]) if n else None,
                         median_sm=windows[n // 2][2] if n else None),
        warp_lifetime_summary=lifetime_stats,
    )
    filtered = any(value is not None for value in (cta_filter, sm_filter, warp_filter))
    diagnostics, _ = work.diagnostics(scan, filtered=filtered, top_k=top_k)
    result.update(diagnostics)
    result['placement'] = {key: scan.report[key] for key in
                           ('resolution_mode', 'warnings', 'async_bindings', 'auto_selection') if key in scan.report}
    missing_headers = scan.missing_headers
    reasons = [reason for reason, applies in (
        ('cta_filtered', cta_filter is not None), ('sm_filtered', sm_filter is not None),
        ('warp_filtered', warp_filter is not None),
    ) if applies] + work.partial_reasons(missing_headers)
    result['launch_tail'] = summarize_launch_tail(
        warp_lifetimes, scan.num_warps, missing_headers, cluster, scan.grid, reasons, top_k,
        windows=work.windows if filtered else work.exit_windows(scan))
    result['visit_dynamics'] = summarize_visit_dynamics(visits)
    clock_summary = summarize_clock_coverage(
        scan.mhz, {sm: 1000 / rate for sm, cal in scan.calibrators.items()
                   if (rate := cal.measured_ns_per_cycle) is not None},
        {sm: cal.anchors for sm, cal in scan.calibrators.items()}, scan.sync_count,
        (MIN_NS_PER_CYCLE, MAX_NS_PER_CYCLE),
    )
    clock_summary['quantized_calibration_segments'] = sum(cal.quantized_segments for cal in scan.calibrators.values())
    result['clock_summary'] = clock_summary
    if bubble_warps > 0 and bubble_lifetime_ns > 0:
        bubble_stats: dict[str, object] = dict(
            warps_with_ranges=bubble_warps,
            truncated_warps=bubble_truncated_warps,
            active_ratio_pct=round(100.0 * bubble_active_ns / bubble_lifetime_ns, 1),
            bubble_ratio_pct=round(100.0 * (1.0 - bubble_active_ns / bubble_lifetime_ns), 1),
            top_gaps=[
                dict(gap_ns=g, from_phase=p0, to_phase=p1, sm_id=sm, cta_id=list(cta), warp_in_cta=w)
                for g, _, p0, p1, sm, cta, w in sorted(top_gaps, reverse=True)
            ],
        )
        if bubble_truncated_warps > 0:
            bubble_stats['scope'] = 'recorded_window_only'
        result['bubble_stats'] = bubble_stats
    if pm_acc is not None:
        result['hardware_utilization'] = pm_acc.summarize()
    if role_lifetimes:
        warp_roles = _summarize_warp_roles(role_lifetimes, role_recorded_ns, role_phase_ns)
        if warp_roles:
            result['warp_roles'] = warp_roles
    if 'async_bindings' in scan.report and not filtered:
        async_summary = summarize_async_tracks(scan)
        if async_summary is not None:
            result['async_summary'] = async_summary
    if detailed:
        result.update(ranges=range_rows, warp_lifetimes=lifetime_rows)
        if include_events:
            result['events'] = event_rows
    return result


def decode_standalone_buffer(raw: Buffer, report: Mapping[str, object], *, grid: Dimensions, block: Dimensions,
                             sm_clock_mhz: float | None = None, cta_filter: Dimensions | None = None,
                             sm_filter: set[int] | None = None, warp_filter: set[int] | None = None,
                             include_events: bool = True, cluster: Dimensions | None = None) -> dict[str, object]:
    scan = StandaloneScan(raw, report, grid, block, DEFAULT_SM_CLOCK_MHZ if sm_clock_mhz is None else sm_clock_mhz, cluster=cluster)
    return collect_trace(scan, detailed=True, include_events=include_events, cta_filter=cta_filter,
                         sm_filter=sm_filter, warp_filter=warp_filter)


def summarize_standalone_buffer(raw: Buffer, report: Mapping[str, object], *, grid: Dimensions, block: Dimensions,
                                launch_meta: Mapping[str, object] | None = None, top_k: int = 10,
                                cluster: Dimensions | None = None) -> dict[str, object]:
    scan = StandaloneScan(raw, report, grid, block, cluster=cluster,
                          launch_cluster=cast(Sequence[int] | None, (launch_meta or {}).get('cluster')))
    return collect_trace(scan, launch_meta=launch_meta, top_k=top_k)


def write_json(path: Path, obj: dict[str, object], *, readable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as output:
        json.dump(obj, output, indent=2 if readable else None, separators=None if readable else (',', ':'))
        output.write('\n')


def load_trace(trace_dir: str | Path, *, cluster: Dimensions | None = None, cta: Sequence[int] | None = None,
               sm: int | Sequence[int] | None = None, warps: Sequence[int] | None = None,
               include_events: bool = True) -> dict[str, object]:
    """Load calibrated rows for a capture. Warp numbers are local to each CTA."""
    capture = Capture.from_dir(trace_dir)
    capture.cluster_override = cluster
    with capture.scan() as scan:
        return collect_trace(scan, detailed=True, include_events=include_events, launch_meta=capture.launch,
                             cta_filter=dimensions(cta) if cta is not None else None,
                             sm_filter={sm} if isinstance(sm, int) else set(sm) if sm is not None else None,
                             warp_filter=set(warps) if warps is not None else None,
                             pm_data=capture.load_pm())


def align_trace_clocks(
    traces: Sequence[Mapping[str, object]],
    *,
    align: str = 'auto',
) -> dict[str, object]:
    """Compute per-rank offsets from capture summaries without materializing event rows."""
    if align not in ('auto', 'none', 'global_timer'):
        raise ValueError(f'Unsupported merge alignment mode: {align!r}')
    if not traces:
        raise ValueError('Clock alignment requires at least one capture')

    max_auto_host_slack_ns = 50_000_000
    bounds_list: list[tuple[int, int]] = []
    launches = [cast(Mapping[str, object], trace.get('launch_meta', {})) for trace in traces]
    for trace in traces:
        bounds = cast(Mapping[str, int | None], trace['clock_bounds'])
        bounds_list.append((bounds['min_ts_ns'] or 0, bounds['max_ts_ns'] or 0))
    hostnames = {launch.get('hostname', 'unknown') for launch in launches}
    same_host = len(hostnames) == 1

    host_sync_anchors: list[tuple[int, int | None] | None] = []
    for lm, (lo_ns, hi_ns) in zip(launches, bounds_list):
        if same_host:
            h_launch = lm.get('host_launch_monotonic_ns')
            h_sync = lm.get('host_sync_monotonic_ns')
        else:
            h_launch = lm.get('host_launch_realtime_ns')
            h_sync = lm.get('host_sync_realtime_ns')
        if isinstance(h_sync, int) and h_sync > 0:
            if isinstance(h_launch, int) and h_launch > 0 and h_sync >= h_launch:
                slack: int | None = (h_sync - h_launch) - max(0, hi_ns - lo_ns)
            else:
                slack = None
            host_sync_anchors.append((h_sync, slack))
        else:
            host_sync_anchors.append(None)

    all_have_host_sync = all(item is not None for item in host_sync_anchors)
    slacks = [item[1] for item in host_sync_anchors if item is not None and item[1] is not None]
    max_slack_ns = max(slacks) if slacks else None

    if align == 'none':
        resolved_align = 'none'
        align_reason = 'kept original device timestamps'
        final_offsets = [0] * len(traces)
    elif align == 'global_timer':
        resolved_align = 'global_timer'
        align_reason = 'subtracted the earliest GPU timestamp from all ranks'
        global_origin = min(lo_ns for lo_ns, _ in bounds_list)
        final_offsets = [-global_origin] * len(traces)
    elif all_have_host_sync and (max_slack_ns is None or max_slack_ns <= max_auto_host_slack_ns):
        resolved_align = 'host_sync'
        clock_kind = 'CLOCK_MONOTONIC_RAW' if same_host else 'CLOCK_REALTIME'
        align_reason = f'anchored GPU exits to {clock_kind} (max bracket slack={max_slack_ns} ns)'
        raw_offsets = [anchor[0] - hi for (_, hi), anchor in zip(bounds_list, host_sync_anchors)
                       if anchor is not None]
        global_origin = min(lo + offset for (lo, _), offset in zip(bounds_list, raw_offsets))
        final_offsets = [offset - global_origin for offset in raw_offsets]
    else:
        resolved_align = 'launch_start'
        align_reason = f'aligned rank starts to zero (host sync unavailable or bracket slack={max_slack_ns} ns)'
        final_offsets = [-lo for lo, _ in bounds_list]

    rank_summaries: list[dict[str, object]] = []
    for idx, (trace, (lo_ns, hi_ns), launch, offset_ns, anchor) in enumerate(
        zip(traces, bounds_list, launches, final_offsets, host_sync_anchors)
    ):
        rank = launch.get('rank')
        device = launch.get('device')
        if rank is not None:
            label = f'rank{rank}'
        elif isinstance(device, int) and device >= 0:
            label = f'gpu{device}'
        else:
            label = f'trace{idx}'
        rank_summaries.append({
            'index': idx,
            'label': label,
            'kernel': str(trace.get('kernel', '')),
            'backend': trace.get('backend', 'unknown'),
            'rank': rank,
            'device': device,
            'device_uuid': launch.get('device_uuid', ''),
            'hostname': launch.get('hostname', 'unknown'),
            'pid': launch.get('pid'),
            'effective_sm_clock_mhz': trace.get('effective_sm_clock_mhz'),
            'anchored_sms': trace.get('anchored_sms', 0),
            'active_warps': trace.get('active_warps', 0),
            'num_warps': trace.get('num_warps', 0),
            'total_events': trace.get('total_events', 0),
            'total_ranges': trace.get('total_ranges', 0),
            'unmatched_events': trace.get('unmatched_events', 0),
            'overflow_warps': trace.get('overflow_warps', 0),
            'kernel_span_ns': max(0, hi_ns - lo_ns),
            'aligned_start_ns': lo_ns + offset_ns,
            'aligned_end_ns': hi_ns + offset_ns,
            'offset_applied_ns': offset_ns,
            'host_bracket_slack_ns': anchor[1] if anchor is not None else None,
            'phase_stats': trace.get('phase_stats', {}),
        })
    backends = {row['backend'] for row in rank_summaries}
    return {
        'kind': 'merged_multi_gpu_trace',
        'backend': backends.pop() if len(backends) == 1 else 'mixed',
        'align_requested': align, 'align_resolved': resolved_align, 'align_reason': align_reason,
        'same_host': same_host, 'rank_count': len(traces), 'ranks': rank_summaries,
    }


def combined_phase_statistics(combined_durs: Mapping[str, list[int]], traces: Sequence[Mapping[str, object]]
                              ) -> dict[str, dict[str, object]]:
    per_rank_medians: dict[str, list[int]] = defaultdict(list)
    for trace in traces:
        phase_stats = trace.get('phase_stats')
        if isinstance(phase_stats, Mapping):
            for pname, pstat in phase_stats.items():
                if isinstance(pstat, Mapping) and isinstance(pstat.get('median_ns'), int):
                    per_rank_medians[str(pname)].append(int(pstat['median_ns']))

    combined_phase_stats: dict[str, dict[str, object]] = {}
    for name, durs in sorted(combined_durs.items()):
        ordered = sorted(durs)
        n = len(ordered)
        rank_meds = per_rank_medians.get(name, [])
        if rank_meds and min(rank_meds) > 0:
            straggler_ratio: float | None = round(max(rank_meds) / min(rank_meds), 3)
        else:
            straggler_ratio = None
        combined_phase_stats[name] = {
            'count': n,
            'median_ns': ordered[n // 2],
            'p95_ns': ordered[min(n - 1, int(n * 0.95))],
            'min_ns': ordered[0],
            'max_ns': ordered[-1],
            'rank_median_min_ns': min(rank_meds) if rank_meds else None,
            'rank_median_max_ns': max(rank_meds) if rank_meds else None,
            'straggler_ratio': straggler_ratio,
        }

    return combined_phase_stats


def summarize_captures(
    captures: Sequence[Capture],
    align: str = 'auto',
    *, top_k: int = 10,
) -> dict[str, object]:
    pooled: dict[str, list[int]] = {}
    summaries: list[dict[str, object]] = []
    for capture in captures:
        with capture.scan() as scan:
            summary = collect_trace(scan, launch_meta=capture.launch, combined_durations=pooled, top_k=top_k,
                                    pm_data=capture.load_pm())
        summaries.append(summary)
    merged = align_trace_clocks(summaries, align=align)
    merged['schema_version'] = 2
    merged['combined_phase_stats'] = combined_phase_statistics(pooled, summaries)
    for rank, summary in zip(cast(list[dict[str, object]], merged['ranks']), summaries):
        rank.update(summary)
    return merged


if __name__ == '__main__':
    raise SystemExit('Use "aiket decode" or "python3 -m aiket decode"')
