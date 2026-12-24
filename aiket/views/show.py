"""Human-readable terminal trace summary (`aiket show`) for decoded standalone traces."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import json
from math import ceil
from pathlib import Path
from typing import cast
import warnings

from ..analysis.decode import collect_trace, summarize_captures
from ..timeline.capture import InvalidLaunch, captures_from_dir, rank_buffers, read_capture, root_buffer
from ..analysis.fidelity import observation_filters
from .pipeline import PipelineView


def trace_int(value: object) -> int:
    """Read an integer-valued field from decoded trace JSON."""
    return int(cast(int | float | str, value))


def format_ns(ns: int | float) -> str:
    if ns >= 1_000_000:
        return f'{ns / 1_000_000.0:.2f} ms'
    elif ns >= 10_000:
        return f'{ns / 1_000.0:.2f} us'
    else:
        return f'{ns} ns'


def format_range_summary(decoded: Mapping[str, object], top_slowest: int) -> list[str]:
    lines: list[str] = []
    top_obj = decoded.get('top_slowest')
    ranges_obj = decoded.get('ranges')
    if isinstance(top_obj, list) and top_obj and (not isinstance(ranges_obj, list) or len(top_obj) >= top_slowest):
        source_obj: object = top_obj
    else:
        source_obj = ranges_obj
    if isinstance(source_obj, list) and source_obj and top_slowest > 0:
        typed_ranges = [r for r in source_obj if isinstance(r, Mapping)]
        if typed_ranges:
            slowest = sorted(
                typed_ranges,
                key=lambda r: trace_int(r['duration_ns']),
                reverse=True,
            )[:top_slowest]
            lines.append('')
            lines.append(f'Top {len(slowest)} Slowest Instances')
            lines.append(f'{"Phase":<22} {"Duration":>10} {"Cycles":>8} {"SM":>4} {"CTA":<12} {"Warp":>4} {"Payload":>8}')
            lines.append('-' * 74)
            for r in slowest:
                cta = r['cta_id']
                cta_str = f'{cta[0]},{cta[1]},{cta[2]}' if isinstance(cta, list) and len(cta) == 3 else str(cta)
                pay = r.get('payload')
                pay_str = '-' if pay is None else str(pay)
                lines.append(
                    f'{str(r["name"]):<22} {format_ns(trace_int(r["duration_ns"])):>10} '
                    f'{trace_int(r.get("cycles", r.get("duration_sm_cycles"))):>8} {trace_int(r["sm_id"]):>4} '
                    f'{cta_str:<12} {trace_int(r["warp_in_cta"]):>4} {pay_str:>8}'
                )

    payload = decoded.get('payload_summary')
    if isinstance(payload, Mapping):
        stats = payload
    else:
        rows = cast(list[dict[str, object]], decoded.get('ranges', []))
        counts = Counter(trace_int(r['payload']) for r in rows if r.get('payload') is not None)
        stats = dict(unique_count=len(counts), min=min(counts, default=None),
                     max=max(counts, default=None), total=sum(counts.values()))
    if stats['total']:
        lines.extend(['', f"Payload summary: {stats['unique_count']} unique values "
                      f"(min={stats['min']}, max={stats['max']}, total={stats['total']})"])
    return lines


def format_merged_summary(merged: Mapping[str, object], *, top_slowest: int = 5) -> str:
    """Render a compact cross-rank comparison table for a merged multi-GPU trace."""
    ranks = cast(list[Mapping[str, object]], merged['ranks'])
    lines = [
        f"AIKET Multi-GPU Merged Trace Summary [{merged.get('backend', 'unknown')}]",
        '=' * 78,
        f"Ranks / GPUs   : {len(ranks)}   Alignment : {merged['align_resolved']}",
        f"Align details  : {merged['align_reason']}",
        '',
        'Per-Rank Alignment & Execution Window',
    ]
    header = f'{"Rank":<10} {"GPU":>4} {"Start":>10} {"Span":>10} {"SMs":>4} {"Warps":>7} {"Ranges":>8} {"Slack":>10} Backend'
    lines.extend([header, '-' * len(header)])
    for rank in ranks:
        device = rank['device']
        gpu = str(device) if isinstance(device, int) and device >= 0 else '-'
        start = format_ns(cast(int, rank['aligned_start_ns']))
        span = format_ns(cast(int, rank['kernel_span_ns']))
        slack = rank['host_bracket_slack_ns']
        slack_text = format_ns(slack) if isinstance(slack, int) else '-'
        lines.append(f"{rank['label']:<10} {gpu:>4} {start:>10} {span:>10} {rank['anchored_sms']:>4} "
                     f"{rank['active_warps']:>7} {rank['total_ranges']:>8} {slack_text:>10} {rank.get('backend', 'unknown')}")

    phases = cast(Mapping[str, Mapping[str, int | float | None]], merged['combined_phase_stats'])
    if phases:
        header = f'{"Phase":<22} {"Count":>7} {"p50":>10} {"p95":>10} {"RankMin":>10} {"RankMax":>10} {"Ratio":>6}'
        lines.extend(['', 'Combined Phase Latencies & Cross-Rank Straggler Ratio', header, '-' * len(header)])
        for name, stats in sorted(phases.items(), key=lambda item: cast(int, item[1]['median_ns']), reverse=True):
            median = format_ns(cast(int, stats['median_ns']))
            p95 = format_ns(cast(int, stats['p95_ns']))
            minimum, maximum = stats['rank_median_min_ns'], stats['rank_median_max_ns']
            low = format_ns(minimum) if isinstance(minimum, int) else '-'
            high = format_ns(maximum) if isinstance(maximum, int) else '-'
            ratio = stats['straggler_ratio']
            ratio_text = f'{ratio:.2f}x' if ratio is not None else '-'
            lines.append(f"{name:<22} {stats['count']:>7} {median:>10} {p95:>10} {low:>10} {high:>10} {ratio_text:>6}")

    for rank in ranks:
        detail = [*format_fidelity(rank), *format_launch_diagnostics(rank, top_slowest),
                  *format_range_summary(rank, top_slowest)]
        lines.extend(['', str(rank['label']), *detail])
    return '\n'.join(lines)


def format_fidelity(decoded: Mapping[str, object]) -> list[str]:
    health = decoded.get('fidelity')
    if not isinstance(health, Mapping):
        return ['Fidelity & Health  unknown (legacy summary)']
    delta = health['register_delta']
    change = 'unknown' if delta is None else f'{delta:+d}'
    return [f"Fidelity & Health  {health['status']}  ·  {health['backend']}  ·  GPR Δ {change}  ·  "
            f"shifted sites {health['window_shifted_sites']}",
            *([health['probe_schedule']] if 'probe_schedule' in health else []),
            *(f'  ! {message}' for message in health['issues'])]


def suggested_capacity(decoded: Mapping[str, object]) -> int | None:
    """Offer the existing next power-of-two trial after overflow. The required size is unknown."""
    if not (decoded.get('overflow_warps') or decoded.get('ring_wrapped_warps')):
        return None
    capacity = trace_int(decoded.get('capacity_per_warp', 64))
    return 1 << (max(4 * capacity, 256) - 1).bit_length()


def brief_summary(decoded: Mapping[str, object], top: int) -> dict[str, object]:
    """Project a saved or freshly decoded summary without mixing rank-local events."""
    if decoded.get('kind') == 'merged_multi_gpu_trace':
        ranks = cast(list[Mapping[str, object]], decoded['ranks'])
        return dict(version=1, align_resolved=decoded['align_resolved'], align_reason=decoded['align_reason'],
                    ranks=[brief_summary(rank, top) for rank in ranks])
    launch = cast(Mapping[str, object], decoded.get('launch_meta', {}))
    tail = cast(Mapping[str, object], decoded.get('launch_tail', {}))
    groups = decoded.get('work_groups')
    if isinstance(groups, Mapping) and groups.get('version') == 1:
        groups = dict(groups, tail=groups['tail'][:top], last_exit_ctas=groups['last_exit_ctas'][:top],
                      sites_hit=sum(site['hits'] > 0 for site in groups['sites']), sites=groups['sites'][:top],
                      omitted_sites=max(0, len(groups['sites']) - top))
    else:
        groups = None
    phases = cast(Mapping[str, Mapping[str, int]], decoded.get('phase_stats', {}))
    longest = sorted(phases, key=lambda key: -phases[key].get('p50_cycles', phases[key].get('median_sm_cycles', 0)))
    latest = cast(Sequence[Mapping[str, object]], tail.get('tail_ctas', ()))
    return dict(
        version=1, kernel=decoded.get('kernel'), backend=decoded.get('backend'),
        rank=launch.get('rank', decoded.get('rank')), device=launch.get('device', decoded.get('device')),
        host_bracket_slack_ns=decoded.get('host_bracket_slack_ns'),
        grid=decoded.get('grid'), block=decoded.get('block'), fidelity=decoded.get('fidelity'),
        capacity_per_warp=decoded.get('capacity_per_warp'), suggested_capacity=suggested_capacity(decoded),
        launch_count=launch.get('launch_count'), total_events=decoded.get('total_events'),
        total_ranges=decoded.get('total_ranges'), active_warps=decoded.get('active_warps'),
        placement=decoded.get('placement'), clock_summary=decoded.get('clock_summary'),
        latest_ctas=[row['cta_id'] for row in latest[:top]],
        launch_tail={key: tail.get(key) for key in (
            'partial_observation_reasons', 'kernel_span_ns', 'median_to_last_exit_ns', 'p90_to_last_exit_ns',
            'observed_ctas', 'exit_ctas', 'expected_ctas', 'observed_warps', 'expected_warps', 'drain_tail_ns',
            'peak_active_sms', 'time_weighted_active_sms', 'largest_exit_gap')},
        work_groups=groups, phases={name: phases[name] for name in longest[:top]},
        **({'hardware_utilization': decoded['hardware_utilization']} if 'hardware_utilization' in decoded else {}),
        **({'grouping_unavailable': observation_filters(decoded) or ['missing_site_counts']} if groups is None else {}),
        omitted_phases=max(0, len(phases) - top),
    )


def format_launch_diagnostics(decoded: Mapping[str, object], top_slowest: int) -> list[str]:
    lines: list[str] = []
    clock = decoded.get('clock_summary')
    if isinstance(clock, Mapping):
        coverage = f"Clock coverage (launch): {clock['anchored_sms']} fitted, {clock['fallback_sms']} fallback SMs"
        if clock['sm_mhz_min'] is not None and clock['sm_mhz_max'] is not None:
            coverage += f", {clock['sm_mhz_min']:.1f}–{clock['sm_mhz_max']:.1f} MHz"
        else:
            coverage += ", insufficient span for MHz range"
        if clock['short_span_sms']:
            coverage += f" ({clock['short_span_sms']} short-span excluded)"
        if clock['resolved_sms']:
            coverage += f", median early-to-late change {clock['drift_pct']:+.2f}% ({clock['resolved_sms']} SMs)"
        else:
            coverage += ", insufficient anchor separation for drift"
        lines.append(coverage)
    placement = cast(Mapping[str, object], decoded.get('placement', {}))
    selection = placement.get('auto_selection')
    if isinstance(selection, Mapping) and selection.get('version') == 1:
        lines.append(f"Automatic placement: {selection['effective_mode']} · "
                     f"{selection['emitted_sites']}/{selection['requested_sites']} proposed sites emitted")
    elif placement.get('resolution_mode'):
        lines.append(f"Placement: {placement['resolution_mode']}")
    for warning in cast(Sequence[str], placement.get('warnings', ())):
        lines.append(f'  ! {warning}')
    bindings = cast(Mapping[str, object], placement.get('async_bindings', {}))
    for reason in cast(Sequence[str], bindings.get('unknown', ())):
        lines.append(f'  ! {reason}')
    work = decoded.get('cta_work')
    if isinstance(work, Mapping):
        counts = f"CTAs  {work['launched_ctas']} launched · {work['observed_ctas']} observed"
        if decoded.get('capacity_per_warp') == 0:
            lines.extend(['', 'CTA Lifetimes & SM Residency', counts])
        else:
            activity = (f"{work['active_ctas']} with activity markers · {work['idle_ctas']} without "
                        f"· {work['active_sms']} marked SMs")
            lines.extend(['', 'CTA & SM Work Distribution', f'{counts} · {activity}'])
        for key, label in (('active_ctas_per_sm', 'Active CTAs / SM'), ('ranges_per_active_cta', 'Ranges / active CTA')):
            if not work[key]:
                continue
            lines.append(label + '  ' + '  '.join(f'{k} {v:g}' for k, v in work[key].items()))
        peaks = work['co_residency_peaks']
        lines.append('Peak resident CTAs → SMs  ' + ('unknown' if peaks is None else
                     '  '.join(f'{n} → {count}' for n, count in peaks.items())))
        groups = decoded.get('work_groups')
        if isinstance(groups, Mapping) and groups.get('version') == 1 and not groups['sites_considered']:
            lines.append(f"CTAs at last exit: {groups['last_exit_ties']} · no work sites for peer comparison")
        elif isinstance(groups, Mapping) and groups.get('version') == 1:
            coverage = groups['coverage']
            basis = 'Selected' if groups['group_by'] == 'selected_site_and_local_warp_counts' else 'Observed'
            lines.append(f"{basis} site counts by local warp ({groups.get('sites_hit', 'unknown')}/"
                         f"{groups['sites_considered']} sites hit, useful work unknown): "
                         f"{coverage['hit']} complete hits, {coverage['unseen']} unseen, "
                         f"{coverage['partial_hit']} partial hits, {coverage['unknown']} unknown")
            lines.append(f"CTAs at last exit: {groups['last_exit_ties']} · at last complete hit: "
                         f"{groups['last_hit_ties']} · hit groups (size: count): {groups['group_sizes']}")
            for row in groups['tail'][:top_slowest]:
                comparison = (f"{row['peers']} peers · duration Δ {row['duration_vs_peer_p50_ns']:+g} ns · "
                              f"entry lag {row['entry_lag_vs_peer_p50_ns']:+g} ns · typical {row['representative_cta']}"
                              if row['peers'] else 'no peers')
                lines.append(f"CTA {row['cta_id']} · {row['hits']} hits · {format_ns(row['duration_ns'])} · {comparison}")
        else:
            lines.append('Site-count groups unavailable for this selection or summary')
            for row in work['equal_work_tail'][:top_slowest]:
                comparison = (f"{row['peer_count']} peers · duration Δ {row['duration_vs_peer_p50_ns']:+g} ns · "
                              f"entry lag {row['entry_lag_vs_peer_p50_ns']:+g} ns" if row['peer_count'] else 'no peers')
                lines.append(f"CTA {row['cta_id']} · {row['range_count']} ranges · {format_ns(row['duration_ns'])} · "
                             f"same range count · {comparison}")
    tail = decoded.get('launch_tail')
    if isinstance(tail, Mapping):
        lines.extend(('', 'Launch Tail & SM Balance',
                      f"Observed warp lifetimes: {tail['observed_warps']}/{tail['expected_warps']}, "
                      f"Peak active SMs: {tail['peak_active_sms']}, time-weighted mean: {tail['time_weighted_active_sms']:.2f} "
                      f"({tail['time_weighted_active_sm_pct']:.1f}% of observed peak)"))
        history_reasons = {'ring_wrapped', 'overflow', 'unmatched_events'}
        header_limits = [r for r in tail['partial_observation_reasons'] if r not in history_reasons]
        if header_limits:
            lines.append(f"Lifetime coverage: {tail.get('exit_ctas', 'unknown')} CTAs used for exits · "
                         + ', '.join(header_limits))
        history_limits = [r for r in tail['partial_observation_reasons'] if r in history_reasons]
        if history_limits:
            lines.append('Incomplete event histories: ' + ', '.join(history_limits))
        gap = tail.get('largest_exit_gap')
        if isinstance(gap, Mapping):
            later = (f"{gap['later_ctas']} CTAs exited later" if gap['later_ctas'] is not None
                     else f"{gap['ties']} equal gaps, no unique split")
            spacing = f" · widest spacing: {format_ns(gap['ns'])} ({later})"
        else:
            spacing = ''
        if tail['drain_tail_ns'] is not None:
            lines.append(f"CTA exits — first-to-last: {format_ns(tail['drain_tail_ns'])}, "
                         f"median-to-last: {format_ns(tail['median_to_last_exit_ns'])}, "
                         f"p90-to-last: {format_ns(tail['p90_to_last_exit_ns'])}{spacing}")
            lines.append(f"Last-exiting warp counts: {tail['last_exiting_warp_counts']}")
        for cta in tail['tail_ctas'][:top_slowest]:
            winners = cta['last_warp_evidence']
            warps = '/'.join(f"W{w['warp_in_cta']}" for w in winners)
            label = f'{warps} tied' if len(winners) > 1 else warps
            if cta['last_phase'] is not None:
                evidence = f"{label}, last recorded phase: {cta['last_phase']}"
            elif all(w['status'] == 'no_recorded_range' for w in winners):
                evidence = f'{label}, no recorded range'
            else:
                evidence = ', '.join(f"W{w['warp_in_cta']}: {w['last_phase'] if w['status'] == 'recorded' else w['status']}"
                                     for w in winners)
            detail = f"CTA {cta['cta_id']} SM {cta['sm_id']}, {evidence}"
            if cta.get('cluster_partner_exit_skew_ns') is not None:
                detail += f", cluster exit skew {format_ns(cta['cluster_partner_exit_skew_ns'])}"
            lines.append(detail)
    hw = decoded.get('hardware_utilization')
    if isinstance(hw, Mapping):
        metrics = cast(Mapping[str, Mapping[str, object]], hw.get('metrics', {}))
        if metrics:
            def _fmt_pm_val(val: object, unit: str) -> str:
                num = float(cast(float, val))
                if unit == 'pct':
                    return f'{num}%'
                if unit == 'bytes_per_sec':
                    return f'{num / 1e9:.2f} GB/s'
                if unit == 'per_cycle':
                    return f'{num:.3f}/cyc'
                return f'{num}'

            parts = []
            for alias, row in metrics.items():
                unit = str(row.get('unit', 'pct'))
                parts.append(
                    f"{alias} mean={_fmt_pm_val(row['mean'], unit)} "
                    f"(p10={_fmt_pm_val(row['p10'], unit)}, p95={_fmt_pm_val(row['p95'], unit)})"
                )
            unc = hw.get('anchor_uncertainty_ns')
            unc_str = f' · anchor ±{unc} ns' if isinstance(unc, int) else ''
            lines.extend([
                '',
                f"Hardware Utilization (CUPTI PM {hw.get('requested_interval_ns', 0)} ns · "
                f"{hw.get('samples_in_window', 0)} samples · {hw.get('alignment', 'unknown')}{unc_str})",
                '  ' + '  |  '.join(parts),
            ])
            hw_sol = hw.get('hw_sol')
            if isinstance(hw_sol, Mapping):
                tl = cast(Mapping[str, object], hw_sol.get('timeline_us', {}))
                ls = cast(Mapping[str, object], hw_sol.get('loss_breakdown_us', {}))
                lines.append(
                    f"  Hardware SOL ({hw_sol.get('primary_pipe')}, active >= {hw_sol.get('active_threshold_pct')}%, "
                    f"headroom={hw_sol.get('hw_headroom_us')} us): "
                    f"ramp={tl.get('prologue_ramp')} us, steady={tl.get('steady_active')} us, "
                    f"mid_dips={tl.get('mid_dips')} us, drain={tl.get('epilogue_drain')} us"
                )
                if ls:
                    lines.append(
                        f"    Loss breakdown (us): ramp={ls.get('ramp')}, steady_underutil={ls.get('steady_underutil')}, "
                        f"mid_dips={ls.get('mid_dips')}, drain={ls.get('drain')}"
                    )
            dips = cast(Sequence[Mapping[str, object]], hw.get('dips', ()))
            if dips:
                lines.append(f"  Utilization dips (< {hw.get('dip_threshold_pct', 50)}% on {hw.get('primary_metric')}):")
                for dip in dips[:top_slowest]:
                    off = cast(Sequence[float], dip['offset_us'])
                    top_p = cast(Sequence[Mapping[str, object]], dip.get('top_active_phases', ()))
                    who = ', '.join(f"{p['phase']} ({p['warp_time_share_pct']}%)" for p in top_p) or 'unmarked'
                    lines.append(
                        f"    [{off[0]:.1f}..{off[1]:.1f} us] dur={dip['duration_us']} us "
                        f"mean={dip['mean_pct']}% min={dip['min_pct']}% -> {who}"
                    )
    visits = decoded.get('visit_dynamics')
    if isinstance(visits, Mapping) and (visits['phases'] or visits['excluded_truncated_warps']):
        lines.extend(('', 'Repeated-Visit Cycles (First vs Steady vs Last)'))
        if visits['excluded_truncated_warps']:
            lines.append(f"Excluded truncated warps: {visits['excluded_truncated_warps']}")
        lines.append('Phase | warps | med first | med interior | med last | med paired first Δ | med paired last Δ')
        phases = sorted(visits['phases'].items(),
                        key=lambda item: -max(abs(item[1]['first_delta_p50_cycles']), abs(item[1]['last_delta_p50_cycles'])))
        for label, phase in phases[:top_slowest]:
            roles = ' (mixed warp roles)' if phase['role_heterogeneous'] else ''
            lines.append(f"{label}{roles} | {phase['contributing_warps']} | {phase['first_p50_cycles']:g} | "
                         f"{phase['steady_p50_cycles']:g} | {phase['last_p50_cycles']:g} | "
                         f"{phase['first_delta_p50_cycles']:+g} | {phase['last_delta_p50_cycles']:+g}")
    return lines


def format_trace_summary(decoded: Mapping[str, object], *, top_slowest: int = 5) -> str:
    """Render a compact, scannable report from a decoded standalone or merged trace dict."""
    if decoded.get('kind') == 'merged_multi_gpu_trace':
        return format_merged_summary(decoded, top_slowest=top_slowest)
    kernel = str(decoded.get('kernel', '<unknown>'))
    short_kernel = kernel if len(kernel) <= 78 else f'{kernel[:75]}...'
    active_warps = trace_int(decoded['active_warps'])
    anchored_sms = trace_int(decoded['anchored_sms'])
    eff_mhz = float(cast(float, decoded['effective_sm_clock_mhz']))
    total_events = trace_int(decoded['total_events'])
    total_ranges = trace_int(decoded['total_ranges'])
    unmatched = trace_int(decoded['unmatched_events'])
    overflow_warps = trace_int(decoded['overflow_warps'])

    lines: list[str] = [
        f"AIKET Standalone Trace Summary [{decoded.get('backend', 'unknown')}]",
        '=' * 78,
        *format_fidelity(decoded),
        f'Kernel         : {short_kernel}',
        f'Active warps   : {active_warps}   Anchored SMs : {anchored_sms}   '
        f'Effective SM clock : {eff_mhz:.2f} MHz',
        f'Events / Ranges: {total_events} / {total_ranges}   '
        f'Unmatched : {unmatched}   Overflow warps : {overflow_warps}',
    ]
    ring_wrapped = trace_int(decoded.get('ring_wrapped_warps', 0))
    if ring_wrapped > 0:
        raw_cap = decoded.get('capacity_per_warp')
        cap = int(raw_cap) if isinstance(raw_cap, int) and raw_cap > 0 else 64
        lines.append(
            f'NOTE: ring buffer wrapped on {ring_wrapped} warp(s); showing latest {cap} slots per warp.'
        )
    reg_summary = decoded.get('reg_summary')
    if isinstance(reg_summary, Mapping) and reg_summary:
        lines.extend(['', f"Register-Only Precision Counters ({decoded.get('record_mode', 'reg-sum')}, 0 in-loop STGs)"])
        hdr = f'{"Phase":<24} {"Warps":>6} {"TotalCnt":>10} {"p50Cnt":>8} {"MeanCyc":>9} {"p50SumCyc":>11} {"p50Sum":>10}'
        lines.extend([hdr, '-' * len(hdr)])
        for name, row in reg_summary.items():
            r = cast(Mapping[str, object], row)
            lines.append(
                f"{name:<24} {trace_int(r['active_warps']):>6} {trace_int(r['total_count']):>10} "
                f"{trace_int(r['p50_warp_count']):>8} {float(cast(float, r['mean_cycles_per_visit'])):>9.1f} "
                f"{trace_int(r['p50_warp_sum_cycles']):>11} {format_ns(trace_int(r['p50_warp_sum_ns'])):>10}"
            )
            if r.get('wrap_warning'):
                lines.append(f'  ! WARNING: warp lifetime > 2.0 s; 32-bit sum_cycles for {name} may have wrapped.')
    elif overflow_warps > 0:
        raw_cap = decoded.get('capacity_per_warp')
        cap = int(raw_cap) if isinstance(raw_cap, int) and raw_cap > 0 else 64
        lines.append(
            f'WARNING: {overflow_warps} warp(s) hit slab capacity ({cap} slots). '
            f'For a separate capture, try --capacity {suggested_capacity(decoded)} and check coverage again.'
        )

    phase_stats_obj = decoded.get('phase_stats')
    if isinstance(phase_stats_obj, Mapping) and phase_stats_obj:
        lines.append('')
        lines.append('Phase Latencies (calibrated SM clock -> ns)')
        header = (
            f'{"Phase":<24} {"Count":>7} {"Min":>10} {"p50":>10} '
            f'{"p95":>10} {"Max":>10} {"p50 cyc":>9}'
        )
        lines.append(header)
        lines.append('-' * len(header))
        items: list[tuple[str, Mapping[str, object]]] = []
        for name, stats in phase_stats_obj.items():
            if isinstance(stats, Mapping):
                items.append((str(name), stats))
        items.sort(key=lambda pair: trace_int(pair[1].get('p50_ns', pair[1].get('median_ns'))), reverse=True)
        for name, stats in items:
            cnt = trace_int(stats['count'])
            mn = trace_int(stats['min_ns'])
            p50 = trace_int(stats.get('p50_ns', stats.get('median_ns')))
            p95 = trace_int(stats['p95_ns'])
            mx = trace_int(stats['max_ns'])
            cyc = trace_int(stats.get('p50_cycles', stats.get('median_sm_cycles')))
            lines.append(
                f'{name:<24} {cnt:>7} {format_ns(mn):>10} {format_ns(p50):>10} '
                f'{format_ns(p95):>10} {format_ns(mx):>10} {cyc:>9}'
            )
    elif decoded.get('capacity_per_warp') == 0:
        lines.extend(('', 'Lifetimes only · no interior probes. CTA activity was not measured.'))
    else:
        lines.extend(('', 'No paired phase ranges recorded (point-only trace).'))

    lines.extend(format_launch_diagnostics(decoded, top_slowest))
    lines.extend(format_range_summary(decoded, top_slowest))
    return '\n'.join(lines)


def load_decoded_or_raw(
    primary: Path,
    *,
    meta: Path | None = None,
    grid: tuple[int, int, int] | None = None,
    block: tuple[int, int, int] | None = None,
    cluster: tuple[int, int, int] | None = None,
    work_sites: set[int] | None = None,
    top_k: int = 10,
) -> dict[str, object]:
    """Load a pre-decoded JSON file, or decode a raw .bin/.bin.gz trace on the fly."""
    if primary.suffix == '.json' and not primary.is_dir():
        if work_sites is not None:
            raise ValueError('--work-sites requires raw records, not a summary')
        if cluster is not None:
            raise ValueError('A cluster override requires a raw capture')
        return json.loads(primary.read_text())

    if primary.is_dir():
        summary = primary / 'summary.json'
        if not summary.is_file() or any(value is not None for value in (cluster, meta, grid, block)):
            saved = None
        else:
            saved = json.loads(summary.read_text())
            if not isinstance(saved, dict):
                raise ValueError(f'{summary} must be a JSON summary object')
            ranks = cast(list[Mapping[str, object]], saved.get('ranks', [saved]))
            filtered = any(observation_filters(rank) for rank in ranks)
            raw = (primary / 'patched.json').is_file() and (
                root_buffer(primary).is_file() or bool(rank_buffers(primary / 'ranks')))
            has_pm = (primary / 'pm.json').is_file() or bool(list((primary / 'ranks').glob('pm_*.json')))
            pm_ready = not has_pm or all(
                isinstance(rank.get('hardware_utilization'), Mapping)
                and (
                    cast(Mapping[str, object], rank['hardware_utilization']).get('alignment') != 'anchored'
                    or 'hw_sol' in cast(Mapping[str, object], rank['hardware_utilization'])
                )
                for rank in ranks
            )
            ready = top_k <= 10 and pm_ready and all(
                'work_groups' in rank and 'fidelity' in rank
                and 'exit_ctas' in cast(Mapping[str, object], rank.get('launch_tail', {}))
                for rank in ranks)
            if work_sites is not None:
                if filtered or not raw:
                    raise ValueError('--work-sites requires an unfiltered raw capture')
                saved = None
            elif filtered or not raw or ready:
                return saved
        try:
            captures = captures_from_dir(primary, meta=meta, grid=grid, block=block, cluster=cluster)
        except InvalidLaunch as error:
            if saved is None:
                raise
            warnings.warn(f'Using saved summary because {error}', stacklevel=2)
            return saved
        capture = captures[0]
        if work_sites is not None and len(captures) != 1:
            raise ValueError('--work-sites requires one rank')
        if capture.path.parent == primary / 'ranks' and work_sites is None:
            return summarize_captures(captures, top_k=top_k)
    else:
        saved = None
        capture = read_capture(primary, meta=meta, grid=grid, block=block, cluster=cluster)
    launch = capture.launch
    if saved is not None and (not isinstance(launch, dict) or any(
            not isinstance(shape, (tuple, list)) or len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape)
            for shape in (launch.get('grid'), launch.get('block')))):
        return saved
    with capture.scan() as scan:
        return collect_trace(scan, launch_meta=launch, work_sites=work_sites, top_k=top_k, pm_data=capture.load_pm())


def format_pipeline_ascii(view: PipelineView) -> str:
    begin, end = view.window
    step = view.cycles_per_col
    columns = ceil((end - begin) / step)
    kernel = view.kernel if len(view.kernel) <= 56 else view.kernel[:53] + '...'
    lines = [f'Kernel {kernel}', f'SM {view.sm_id} / CTA {view.cta} / +{step} SM cycles per col / [{begin}, {end})']
    axis = [' '] * columns
    ticks = ['─'] * columns
    spacing = max(len(str(end)) + 2, columns // 4)
    for column in range(0, columns, spacing):
        label = str(begin + column * step)
        if column + len(label) > columns:
            break
        axis[column:column + len(label)] = label
        ticks[column] = '┬'
    lines.extend(['     ' + ''.join(axis).rstrip(), '     ' + ''.join(ticks) + '┐'])
    for warp, spans in view.lanes.items():
        strip = [' '] * columns
        # Later openings take precedence inside nested ranges. Clip the final bin to the window.
        for span in spans:
            first = max(0, (span.start_cycle - begin) // step)
            last = min(columns, ceil((span.end_cycle - begin) / step))
            for column in range(first, last):
                left = begin + column * step
                twice_midpoint = left + min(left + step, end)
                if not 2 * span.start_cycle <= twice_midpoint < 2 * span.end_cycle:
                    continue
                strip[column] = view.glyphs[span.name]
        lines.append(f'W{warp:<3} ' + ''.join(strip) + '│')
    legend = ''
    for name, glyph in view.glyphs.items():
        item = f'{glyph} {name}'
        if legend and len(legend) + len(item) + 3 > 86:
            lines.append(legend)
            legend = item
        else:
            legend = f'{legend}   {item}' if legend else item
    return '\n'.join([*lines, legend, 'Midpoint samples of instrumented SM-cycle intervals. Blank = unmarked.'])
