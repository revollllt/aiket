"""Human-readable terminal trace summary (`aiket show`) for decoded standalone traces."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import json
from pathlib import Path
from typing import cast

from .decode import Capture, collect_trace, rank_captures, summarize_captures
from .hw.analyze import DeviceMemorySummary, TransitionCoverage
from .hw.profiles import SpanPathWork
from .hw.spec import MachineSpec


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
    ranges_obj = decoded.get('ranges', decoded.get('top_slowest'))
    if isinstance(ranges_obj, list) and ranges_obj and top_slowest > 0:
        typed_ranges = [r for r in ranges_obj if isinstance(r, Mapping)]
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
        'AIKET Multi-GPU Merged Trace Summary',
        '=' * 78,
        f"Ranks / GPUs   : {len(ranks)}   Alignment : {merged['align_resolved']}",
        f"Align details  : {merged['align_reason']}",
        '',
        'Per-Rank Alignment & Execution Window',
    ]
    header = f'{"Rank":<10} {"GPU":>4} {"Start":>10} {"Span":>10} {"SMs":>4} {"Warps":>7} {"Ranges":>8} {"Slack":>10}'
    lines.extend([header, '-' * len(header)])
    for rank in ranks:
        device = rank['device']
        gpu = str(device) if isinstance(device, int) and device >= 0 else '-'
        start = format_ns(cast(int, rank['aligned_start_ns']))
        span = format_ns(cast(int, rank['kernel_span_ns']))
        slack = rank['host_bracket_slack_ns']
        slack_text = format_ns(slack) if isinstance(slack, int) else '-'
        lines.append(f"{rank['label']:<10} {gpu:>4} {start:>10} {span:>10} {rank['anchored_sms']:>4} "
                     f"{rank['active_warps']:>7} {rank['total_ranges']:>8} {slack_text:>10}")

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
        hw_obj = rank.get('hardware_analysis')
        if detail or isinstance(hw_obj, Mapping):
            lines.extend(['', str(rank['label'])])
            if detail:
                lines.extend(detail)
            else:
                pass
            if isinstance(hw_obj, Mapping):
                lines.extend(format_hardware_summary(hw_obj))
            else:
                pass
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
        'AIKET Standalone Trace Summary',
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
            f're-run with --capacity {recommended} (or --overflow-mode ring) to avoid truncation.'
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
    hw_obj = decoded.get('hardware_analysis')
    if isinstance(hw_obj, Mapping):
        lines.extend(format_hardware_summary(hw_obj))
    else:
        pass
    return '\n'.join(lines)


def format_hardware_summary(hw: Mapping[str, object]) -> list[str]:
    """Render compact Layer 1 hardware pressure, WG skew, and phase diagnosis tables."""
    lines: list[str] = [
        '',
        f"Hardware Analysis ({hw.get('machine', 'unknown')} | {hw.get('provenance', 'estimate')} "
        f"| {hw.get('analyzed_sms', 0)} SM(s))",
    ]
    rep = hw.get('representative_sm')
    if isinstance(rep, Mapping):
        sm_id = rep.get('sm_id')
        mapping = rep.get('subcore_mapping', 'unknown')
        agg_status = rep.get('aggregation_status', 'ok')
        win_cyc = rep.get('window_cycles', 0)
        warps = rep.get('subcore_active_warps')
        warp_note = f' subcore_warps={warps}' if warps is not None else ''
        cta_note = ' [CTA-filtered demand only]' if rep.get('cta_filtered_demand_only') else ''
        agg_note = f' [aggregation={agg_status}]' if agg_status != 'ok' else ''
        lines.append(
            f'Representative SM {sm_id}: window={win_cyc} cyc, mapping={mapping}, '
            f'max_conc_ctas={rep.get("max_concurrent_ctas")}{warp_note}{cta_note}{agg_note}'
        )
        units = rep.get('units')
        if isinstance(units, Mapping) and units:
            header = f'{"Unit":<14} {"Scope":<8} {"Avg %":>7} {"Max %":>7} {"Skew":>6}  Subcore Pressures (%)'
            lines.extend([header, '-' * len(header)])
            for unit_name, ustats in sorted(units.items()):
                if not isinstance(ustats, Mapping):
                    continue
                else:
                    pass
                scope = str(ustats.get('scope', ''))
                avg_p = ustats.get('avg_pressure', ustats.get('pressure'))
                max_p = ustats.get('max_pressure')
                imb = ustats.get('imbalance_ratio')
                sub_ps = ustats.get('subcore_pressures')
                avg_s = f'{100.0 * float(avg_p):6.1f}%' if isinstance(avg_p, (int, float)) else '      -'
                max_s = f'{100.0 * float(max_p):6.1f}%' if isinstance(max_p, (int, float)) else '      -'
                imb_s = f'{float(imb):5.2f}x' if isinstance(imb, (int, float)) else '     -'
                if isinstance(sub_ps, list):
                    parts_s = '[' + ', '.join(f'{100.0 * float(cast(int | float, p)):.1f}' for p in sub_ps) + ']'
                else:
                    parts_s = '-'
                lines.append(f'{str(unit_name):<14} {scope:<8} {avg_s:>7} {max_s:>7} {imb_s:>6}  {parts_s}')
            for unit_name, ustats in sorted(units.items()):
                if not isinstance(ustats, Mapping):
                    continue
                else:
                    qsum = ustats.get('queue_summary')
                if isinstance(qsum, Mapping):
                    contradictions = cast(int, qsum.get('completion_contradictions', 0))
                    wait_note = (
                        f', {contradictions} wait-bound contradiction(s) (max +{qsum["max_contradiction_ns"]} ns)'
                        if contradictions > 0 else ''
                    )
                    lines.append(
                        f'  {unit_name} FIFO queue: {qsum.get("queued_jobs", 0)}/{qsum.get("job_count", 0)} queued, '
                        f'p50 wait={qsum.get("p50_wait_ns", 0)} ns, p95 wait={qsum.get("p95_wait_ns", 0)} ns, '
                        f'max depth={qsum.get("max_queue_depth", 0)}{wait_note}'
                    )
                else:
                    continue
        else:
            pass
    else:
        pass

    if 'transition_coverage' in hw:
        coverage = cast(TransitionCoverage, hw['transition_coverage'])
        lines.append(f'Inter-Span CFG Gaps: {coverage["observed_visits"]} visits, '
                     f'{coverage["optional_branch_visits"]} optional, {coverage["cyclic_visits"]} cyclic, '
                     f'{coverage["unattributed_visits"]} unattributed, '
                     f'{coverage["deferred_collective_visits"]} deferred collective PC visits')
        shares: dict[str, float] = {}
        for unit, work in coverage['work_breakdown'].items():
            recovered = work['gap_mandatory_work'] + work['gap_predicated_work']
            if recovered > 0:
                shares[unit] = recovered / (work['user_work'] + recovered)
            else:
                continue
        if shares:
            unit = max(shares, key=shares.__getitem__)
            lines.append(f'  Largest gap share: {unit} {shares[unit]:.1%} of attributed work')
        else:
            lines.append('  No additional unit work attributed')
    else:
        pass

    cluster_info = hw.get('cluster_analysis')
    if isinstance(cluster_info, Mapping):
        shape = hw['cluster']
        lines.append(f'Cluster {shape} ({hw["cluster_source"]}): {cluster_info["complete_clusters"]} complete, '
                     f'{cluster_info["partial_clusters"]} partial')
        for label in ('entry_skew_ns', 'exit_skew_ns', 'common_overlap_ns'):
            stats = cast(Mapping[str, int | None], cluster_info[label])
            lines.append(f'  {label} p50/p95/max: {stats["p50"]}/{stats["p95"]}/{stats["max"]}')
        for pair, phase in cast(Mapping[str, Mapping[str, object]], cluster_info['phase_skew']).items():
            lines.append(f'  Sites {pair}: {phase["matched"]} matched, {phase["unaligned"]} unaligned')
            skew = cast(Mapping[str, int | None], phase['end_skew_ns'])
            if trace_int(phase['matched']) == 0 or None in (skew['p50'], skew['p95'], skew['max']):
                continue
            else:
                lines[-1] += f', end skew p50/p95/max {skew["p50"]}/{skew["p95"]}/{skew["max"]} ns'
            worst = phase['worst']
            if isinstance(worst, Mapping):
                lines[-1] += f' ({worst["name"]}, CTA {worst["cta"]}, rank {worst["rank"]}, SM {worst["sm"]})'
            else:
                continue
    elif hw.get('cluster_opcodes') and hw.get('cluster') is None:
        lines.append('Cluster geometry unknown')
    else:
        pass

    if 'device_memory' in hw:
        memory = cast(DeviceMemorySummary, hw['device_memory'])
        reasons = ', '.join(memory['partial_observation_reasons'])
        scope = f' [partial: {reasons}]' if reasons else ''
        basis = memory.get('source_read_basis', 'missing_kernel_read_summary')
        label = 'TMA fill / source payload (unicast)' if basis == 'unicast' else 'Known TMA destination fill'
        lines.extend(['', 'Memory & TMA Traffic Summary' + scope,
                      f'  {label} {memory["known_read_bytes"] / 1e6:.3f} MB ({memory["read_gb_per_s"]:.2f} GB/s), '
                      f'write {memory["known_write_bytes"] / 1e6:.3f} MB ({memory["write_gb_per_s"]:.2f} GB/s) '
                      f'over {memory["window_ns"]} ns'])
        lower, upper = memory.get('source_read_min_bytes'), memory.get('source_read_max_bytes')
        low_rate, high_rate = memory.get('source_read_min_gb_per_s'), memory.get('source_read_max_gb_per_s')
        if basis == 'unicast' or not memory['known_read_bytes']:
            pass
        elif lower is None or upper is None:
            lines.append(f'  TMA source payload unresolved ({basis})')
        else:
            size = f'{lower / 1e6:.3f}' if lower == upper else f'{lower / 1e6:.3f}–{upper / 1e6:.3f}'
            fanouts = memory['read_fanout_range']
            fanout_note = f', {fanouts[0]}×–{fanouts[1]}×' if fanouts and fanouts[0] != fanouts[1] else ''
            if low_rate is not None and high_rate is not None:
                rate = f'{low_rate:.2f}' if low_rate == high_rate else f'{low_rate:.2f}–{high_rate:.2f}'
                rate_note = f'{rate} GB/s, '
            else:
                rate_note = ''
            lines.append(f'  TMA source payload estimate {size} MB ({rate_note}{basis.replace("_", " ")}{fanout_note})')
        reference = memory.get('l2_ref_gb_per_s')
        if reference and low_rate is not None and high_rate is not None:
            if low_rate == high_rate:
                total_rate = low_rate + memory['write_gb_per_s']
                lines.append(f'  Source payload rate / calibrated L2 reference: '
                             f'{100 * total_rate / reference:.1f}% ({reference:.1f} GB/s) [read + write]')
            else:
                lines.append(f'  Calibrated L2 reference: {reference:.1f} GB/s')
        else:
            pass
        lines.append(f'  Unknown issue visits: {memory["unknown_load_issues"]} read, {memory["unknown_store_issues"]} write')
        lines.append('  PC       Phase / opcode                 Span hits  Conditional  Bytes/hit  Known MB  Unknown  Source / guard')
        for row in memory['rows']:
            amount = row['bytes_per_hit']
            basis = row['byte_source'] + (' (supplemental read)' if row['supplemental_read'] else '')
            lines.append(f'  {row["pc"]:#08x} {row["phase_name"]}/{row["opcode"]}  {row["observed_hits"]:9}  '
                         f'{row["conditional_hits"]:11}  {str(amount) if amount is not None else "?":>9}  '
                         f'{row["total_bytes"] / 1e6:8.3f}  {row["unknown_hits"]:7}  {basis}/{row["guard_status"]}')
    else:
        pass

    wg_skew = hw.get('wg_phase_skew')
    if isinstance(wg_skew, Mapping):
        phases = wg_skew.get('phases')
        if isinstance(phases, Mapping) and phases:
            lines.append('')
            lines.append('Intra-WG Phase End Skew (measured)')
            header = f'{"Phase":<24} {"Groups":>7} {"p50 Skew":>10} {"p95 Skew":>10} {"Max Skew":>10}'
            lines.extend([header, '-' * len(header)])
            for pname, pstats in sorted(phases.items()):
                if not isinstance(pstats, Mapping):
                    continue
                else:
                    grp_cnt = int(cast(int, pstats['group_count']))
                    p50_sk = int(cast(int, pstats['p50_end_skew_ns']))
                    p95_sk = int(cast(int, pstats['p95_end_skew_ns']))
                    max_sk = int(cast(int, pstats['max_end_skew_ns']))
                    lines.append(
                        f'{str(pname):<24} {grp_cnt:>7} {format_ns(p50_sk):>10} '
                        f'{format_ns(p95_sk):>10} {format_ns(max_sk):>10}'
                    )
            top_stragglers = wg_skew.get('top_stragglers')
            if isinstance(top_stragglers, list) and top_stragglers:
                worst = top_stragglers[0]
                if isinstance(worst, Mapping) and int(cast(int, worst.get('end_skew_ns', 0))) > 0:
                    worst_ns = int(cast(int, worst['end_skew_ns']))
                    lines.append(
                        f'Worst straggler: {worst["phase"]} on SM {worst["sm_id"]} CTA {worst["cta_id"]} '
                        f'WG{worst["wg_id"]} W{worst["straggler_warp"]} (+{format_ns(worst_ns)})'
                    )
                else:
                    pass
            else:
                pass
        else:
            pass
    else:
        pass

    pressure_status = hw.get('launch_elapsed_pressure_status')
    if pressure_status is not None:
        reasons = ', '.join(cast(list[str], hw.get('launch_elapsed_pressure_reasons', [])))
        lines.extend(('', f'Launch elapsed pressure ({pressure_status}{", " + reasons if reasons else ""})'))
        for unit, pressure in cast(Mapping[str, Mapping[str, object]], hw['device_unit_pressure']).items():
            value = cast(float | None, pressure['launch_elapsed_pressure'])
            percent = 'n/a' if value is None else f'{value:.2%}'
            lines.append(f'  {unit}: {percent} ({pressure.get("work_basis", "unassessed")})')
    else:
        pass

    diag_phases = hw.get('phases')
    if isinstance(diag_phases, Mapping) and diag_phases:
        profiled = [
            (str(pname), pstats)
            for pname, pstats in sorted(diag_phases.items())
            if isinstance(pstats, Mapping) and pstats.get('confidence') != 'unprofiled'
        ]
        if profiled:
            name_w = max(24, max(len(p) for p, _ in profiled))
            lines.append('')
            lines.append('Phase Hardware Bounds & Diagnosis')
            header = f'{"Phase":<{name_w}} {"Conf":<18} {"p50":>7} {"Tput":>7} {"Lat":>7} {"Resid":>7}  Diagnosis'
            lines.extend([header, '-' * len(header)])
            for pname, pstats in profiled:
                bounds = cast(Mapping[str, object], pstats.get('bounds_cycles', {}))
                unit_tputs = cast(Mapping[str, float], bounds.get('unit_tput', {}))
                max_tput = max(unit_tputs.values(), default=0.0)
                raw_lat = bounds.get('critical_path_lat')
                lat_s = f'{float(cast(int | float, raw_lat)):7.1f}' if raw_lat is not None else '  stale'
                if bounds.get('critical_path_status') == 'withheld_path_dependent':
                    lat_s = 'n/a'
                else:
                    pass
                p50_cyc = int(cast(int, pstats.get('measured_p50_cycles', 0)))
                residual = cast(float | None, pstats.get('residual_cycles', 0.0))
                resid = 'n/a' if residual is None else f'{residual:.1f}'
                lines.append(
                    f'{pname:<{name_w}} {str(pstats.get("confidence", "")):<18} {p50_cyc:>7} '
                    f'{max_tput:>7.1f} {lat_s:>7} {resid:>7}  {pstats.get("diagnosis", "")}'
                )
                if bounds.get('work_basis') == 'path_estimate':
                    path = SpanPathWork.from_dict(cast(Mapping[str, object], pstats['path_work']))
                    lines.append(f'  One-pass work estimate: {path.description()}')
                else:
                    pass
                witness = pstats.get('dependency_witness')
                if not isinstance(witness, Mapping) or not witness['limiting_edges']:
                    continue
                edge = witness['limiting_edges'][0]
                tie = 'tie on selected path' if witness['ambiguous_ties'] else 'no distinct-producer tie on selected path'
                edge_ties = f", edge ties: {edge['tied_alternatives']}" if edge['tied_alternatives'] else ''
                lines.append(
                    f"  Largest modeled edge: {edge['producer_pc']:#x} {edge['producer_opcode']} → "
                    f"{edge['consumer_pc']:#x} {edge['consumer_opcode']} ({edge['edge_kind']}, "
                    f"{edge['latency_kind']}, {edge['latency_source']}, {edge['cycles']:g} cyc{edge_ties}). "
                    f"Path: {witness['fixed_cycles']:g} fixed (including {witness['issue_spacing_cycles']:g} issue spacing), "
                    f"{witness['variable_proxy_cycles']:g} proxy cycles, "
                    f"{witness['unmodeled_cycles']:g} unmodeled cycles, {tie}."
                )
        else:
            pass
    else:
        pass
    return lines


def load_decoded_or_raw(
    primary: Path,
    *,
    meta: Path | None = None,
    grid: tuple[int, int, int] | None = None,
    block: tuple[int, int, int] | None = None,
    cluster: tuple[int, int, int] | None = None,
    include_hw: bool = False,
    machine_spec: MachineSpec | None = None,
) -> dict[str, object]:
    """Load a pre-decoded JSON file, or decode a raw .bin/.bin.gz trace on the fly."""
    if primary.is_dir():
        summary = primary / 'summary.json'
        if summary.is_file() and not include_hw and machine_spec is None and cluster is None:
            return json.loads(summary.read_text())
        if (primary / 'ranks').is_dir():
            report = json.loads((meta or primary / 'patched.json').read_text())
            captures = rank_captures(primary / 'ranks', report)
            for capture in captures:
                capture.cluster_override = cluster
            if captures:
                return summarize_captures(captures, include_hw=include_hw, machine_spec=machine_spec)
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
        if machine_spec is not None:
            raise ValueError(
                f'Cannot recompute hardware analysis with --machine on pre-decoded JSON {primary}; '
                'pass a capture directory or raw trace.bin instead.'
            )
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
        return collect_trace(scan, launch_meta=launch, include_hw=include_hw, machine_spec=machine_spec)
