"""Human-readable terminal trace summary (`aiket show`) for decoded standalone traces."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import json
from pathlib import Path
from typing import cast

from .decode import Capture, collect_trace, rank_captures, summarize_captures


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
        else:
            pass
    else:
        pass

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
    else:
        pass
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
    else:
        pass

    for rank in ranks:
        detail = format_launch_diagnostics(rank, top_slowest) + format_range_summary(rank, top_slowest)
        if detail:
            lines.extend(['', str(rank['label']), *detail])
        else:
            continue
    return '\n'.join(lines)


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
        else:
            pass
        if clock['resolved_sms']:
            coverage += f", median early-to-late change {clock['drift_pct']:+.2f}% ({clock['resolved_sms']} SMs)"
        else:
            coverage += ", insufficient anchor separation for drift"
        lines.append(coverage)
    else:
        pass
    tail = decoded.get('launch_tail')
    if isinstance(tail, Mapping):
        lines.extend(('', 'Launch Tail & SM Balance',
                      f"Observed warp lifetimes: {tail['observed_warps']}/{tail['expected_warps']}, "
                      f"Peak active SMs: {tail['peak_active_sms']}, time-weighted mean: {tail['time_weighted_active_sms']:.2f} "
                      f"({tail['time_weighted_active_sm_pct']:.1f}%)"))
        history_reasons = {'ring_wrapped', 'overflow', 'unmatched_events'}
        header_limits = [r for r in tail['partial_observation_reasons'] if r not in history_reasons]
        if header_limits:
            lines.append('Lifetime coverage: ' + ', '.join(header_limits))
        else:
            pass
        history_limits = [r for r in tail['partial_observation_reasons'] if r in history_reasons]
        if history_limits:
            lines.append('Incomplete event histories: ' + ', '.join(history_limits))
        else:
            pass
        if tail['drain_tail_ns'] is not None:
            lines.append(f"CTA exits — first-to-last: {format_ns(tail['drain_tail_ns'])}, "
                         f"median-to-last: {format_ns(tail['median_to_last_exit_ns'])}, "
                         f"p90-to-last: {format_ns(tail['p90_to_last_exit_ns'])}")
            lines.append(f"Last-exiting warp counts: {tail['last_exiting_warp_counts']}")
        else:
            pass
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
            else:
                pass
            lines.append(detail)
    else:
        pass
    visits = decoded.get('visit_dynamics')
    if isinstance(visits, Mapping):
        lines.extend(('', 'Repeated-Visit Cycles (First vs Steady vs Last)'))
        if visits['excluded_truncated_warps']:
            lines.append(f"Excluded truncated warps: {visits['excluded_truncated_warps']}")
        else:
            pass
        lines.append('Phase | warps | med first | med interior | med last | med paired first Δ | med paired last Δ')
        phases = sorted(visits['phases'].items(),
                        key=lambda item: -max(abs(item[1]['first_delta_p50_cycles']), abs(item[1]['last_delta_p50_cycles'])))
        for label, phase in phases[:top_slowest]:
            roles = ' (mixed warp roles)' if phase['role_heterogeneous'] else ''
            lines.append(f"{label}{roles} | {phase['contributing_warps']} | {phase['first_p50_cycles']:g} | "
                         f"{phase['steady_p50_cycles']:g} | {phase['last_p50_cycles']:g} | "
                         f"{phase['first_delta_p50_cycles']:+g} | {phase['last_delta_p50_cycles']:+g}")
    else:
        pass
    return lines


def format_trace_summary(decoded: Mapping[str, object], *, top_slowest: int = 5) -> str:
    """Render a compact, scannable report from a decoded standalone or merged trace dict."""
    if decoded.get('kind') == 'merged_multi_gpu_trace':
        return format_merged_summary(decoded, top_slowest=top_slowest)
    else:
        pass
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
    elif overflow_warps > 0:
        raw_cap = decoded.get('capacity_per_warp')
        cap = int(raw_cap) if isinstance(raw_cap, int) and raw_cap > 0 else 64
        recommended = 1
        target = max(cap * 4, 256)
        while recommended < target:
            recommended <<= 1
        lines.append(
            f'WARNING: {overflow_warps} warp(s) hit slab capacity ({cap} slots); '
            f're-run with --capacity {recommended} to avoid truncation.'
        )
    else:
        pass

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
            else:
                pass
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
    else:
        lines.append('')
        lines.append('No paired phase ranges recorded (point-only trace).')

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
) -> dict[str, object]:
    """Load a pre-decoded JSON file, or decode a raw .bin/.bin.gz trace on the fly."""
    if primary.is_dir():
        summary = primary / 'summary.json'
        if summary.is_file() and cluster is None:
            return json.loads(summary.read_text())
        if (primary / 'ranks').is_dir():
            report = json.loads((meta or primary / 'patched.json').read_text())
            captures = rank_captures(primary / 'ranks', report)
            for capture in captures:
                capture.cluster_override = cluster
            if captures:
                return summarize_captures(captures)
            else:
                pass
        else:
            pass
        primary = primary / 'trace.bin'
    else:
        pass
    if primary.suffix == '.json' and cluster is not None:
        raise ValueError('A cluster override requires a raw capture')
    elif primary.suffix == '.json':
        return json.loads(primary.read_text())
    report = json.loads((meta or primary.with_name('patched.json')).read_text())
    launch_path = primary.with_name('launch.json')
    launch = json.loads(launch_path.read_text()) if launch_path.exists() else {}
    if grid is not None:
        launch['grid'] = grid
    else:
        pass
    if block is not None:
        launch['block'] = block
    else:
        pass
    with Capture(primary, report, launch, cluster).scan() as scan:
        return collect_trace(scan, launch_meta=launch)
