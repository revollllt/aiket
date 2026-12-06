"""Accelerator-agnostic Layer 1 hardware pressure, WG skew, and bottleneck analyzer."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import math
import statistics
from typing import TypedDict, cast

from .machine import DEFAULT_SM90_SPEC, MachineSpec
from .profiles import (MeasuredSpan, MeasuredTransition, SpanWorkProfile, TmaReadSummary, TransitionProfile,
                       select_profiled_read_basis)
from .replay import (
    IMBALANCE_EXPAND_THRESHOLD, CollectiveSpan, CtaWindow, Dimensions, GapAttribution, QueuedJobResult,
    SmPressureSeries, SmReplay, TransitionCoverage, UnitWorkBreakdown, align_group_iterations,
    cluster_location, cluster_statistics, compute_sm_pressure_series, compute_wg_phase_skew,
    deduplicate_collective_spans, fifo_peak_queue_depths, filter_exclusive_sm_spans, hardware_work_visits,
    max_concurrent_ctas_from_spans, payloads_are_shared_iteration_keys, percentile_int, resolve_cluster,
    resolve_span_profile, resolve_subcore_mapping, round_conserving_counts, schedule_fifo_unit_jobs,
    summarize_clusters, summarize_sm_pressure,
)


def _diagnose_one_phase(
    measured_cycles: Sequence[int],
    profile: SpanWorkProfile | None,
    spec: MachineSpec,
    clock_mhz: float,
    spec_lat_sig: Mapping[str, float],
    *,
    phase_name: str | None = None,
    site_pair: str | None = None,
) -> dict[str, object]:
    measured_list = sorted(measured_cycles)
    measured_p50 = measured_list[len(measured_list) // 2] if measured_list else 0
    if profile is None:
        return {
            'evidence': 'measured_only',
            'confidence': 'unprofiled',
            'measured_count': len(measured_list),
            'measured_p50_cycles': measured_p50,
            'diagnosis': 'no_static_profile',
        }
    else:
        pass

    tput_cycles: dict[str, float] = {}
    for unit_name, work in profile.unit_work.items():
        if unit_name in spec.units:
            tput_cycles[unit_name] = tput_cycles.get(unit_name, 0.0) + spec.service_cycles(
                unit_name, work, collective_subcores=1
            )
        else:
            continue
    for unit_name, work in profile.collective_work.items():
        if unit_name in spec.units:
            tput_cycles[unit_name] = tput_cycles.get(unit_name, 0.0) + spec.service_cycles(
                unit_name, work, collective_subcores=profile.collective_size
            )
        else:
            continue

    bw_cycles: dict[str, float] = {}
    bw_regimes: dict[str, str] = {}
    synchronous_bw_cycles: dict[str, float] = {}
    tma_bytes = sum(op.observed_bytes or 0 for op in profile.tma_ops if op.projects_local_smem)
    for tier_name, nbytes in profile.observed_memory_bytes.items():
        if tier_name in spec.memory_tiers and nbytes > 0:
            bw_cycles[tier_name] = spec.tier_cycles(tier_name, float(nbytes), clock_mhz=clock_mhz)
            bw_regimes[tier_name] = spec.memory_tiers[tier_name].sharing_regime()
            # TMA demand can extend beyond the observation; it cannot set an issue span's time floor.
            synchronous_bytes = nbytes - tma_bytes if tier_name == 'smem' else nbytes
            synchronous_bw_cycles[tier_name] = spec.tier_cycles(tier_name, synchronous_bytes, clock_mhz=clock_mhz)
        else:
            continue

    # Reject stale critical-path DAG cycles if the active MachineSpec latencies differ from profile creation.
    lat_stale = bool(profile.latency_basis) and dict(profile.latency_basis) != dict(spec_lat_sig)
    crit_lat_usable = 0.0 if lat_stale else profile.critical_path_cycles
    dom_unit, max_tput = max(tput_cycles.items(), key=lambda kv: kv[1]) if tput_cycles else ('none', 0.0)
    dom_tier, max_bw = max(synchronous_bw_cycles.items(), key=lambda kv: kv[1], default=('none', 0.0))
    model_floor = max(max_tput, max_bw, crit_lat_usable)
    residual = max(0.0, float(measured_p50) - model_floor) if measured_p50 > 0 else 0.0
    notes = list(profile.notes)

    if profile.confidence in ('empty', 'unmodeled_op', 'ambiguous_duplicate_name'):
        diagnosis = f'incomplete_profile:{profile.confidence}'
    elif (
        measured_p50 > 0
        and max_tput > 0.0
        and measured_p50 < 0.90 * max_tput
        and profile.confidence == 'exact_bb'
    ):
        diagnosis = f'below_physical_floor:{dom_unit}'
    elif measured_p50 <= 0:
        diagnosis = 'static_only_no_samples'
    elif profile.mbarrier_phase is not None:
        diagnosis = profile.mbarrier_phase
    elif profile.confidence == 'async_unbounded' and max_tput > measured_p50:
        diagnosis = f'async_in_flight:{dom_unit}'
        notes.append('async service extends past end_pc; the span measures issue or a partial wait before full drain')
    elif max_tput >= max(max_bw, crit_lat_usable) and max_tput >= 0.70 * measured_p50:
        diagnosis = f'throughput_bound:{dom_unit}'
    elif max_bw >= max(max_tput, crit_lat_usable) and max_bw >= 0.70 * measured_p50:
        diagnosis = f'bandwidth_bound:{dom_tier}({bw_regimes[dom_tier]})'
    elif not lat_stale and crit_lat_usable >= max(max_tput, max_bw) and crit_lat_usable >= 0.70 * measured_p50:
        diagnosis = 'latency_or_ilp_bound'
    elif profile.sync_opcodes and residual >= 0.30 * measured_p50:
        diagnosis = 'sync_or_async_wait_residual'
    else:
        diagnosis = 'mixed_or_dynamic_residual'

    if lat_stale:
        notes.append(
            'stored critical_path_lat was built against different unit/tier latencies; '
            're-profile cubin against target MachineSpec to evaluate latency bound'
        )
    else:
        pass

    entry: dict[str, object] = {
        'evidence': 'measured_and_static',
        'confidence': profile.confidence,
        'instruction_count': profile.instruction_count,
        'predicated_instructions': profile.predicated_instructions,
        'unmodeled_opcodes': dict(profile.unmodeled_opcodes),
        'measured_count': len(measured_list),
        'measured_p50_cycles': measured_p50,
        'bounds_cycles': {
            'unit_tput': {k: round(v, 2) for k, v in sorted(tput_cycles.items())},
            'memory_bw': {k: round(v, 2) for k, v in sorted(bw_cycles.items())},
            'memory_bw_regimes': bw_regimes,
            'memory_traffic_basis': 'static_requested_bytes',
            'critical_path_lat': None if lat_stale else round(profile.critical_path_cycles, 2),
            'critical_path_status': 'stale_machine_mismatch' if lat_stale else 'matched',
            'opex_stall_sum': profile.opex_stall_sum,
        },
        'residual_cycles': round(residual, 2),
        'diagnosis': diagnosis,
        'sync_opcodes': dict(profile.sync_opcodes),
        'opcode_summary': dict(profile.opcode_summary),
        'notes': notes,
    }
    if site_pair is not None:
        entry['phase_name'] = phase_name if phase_name is not None else profile.name
        entry['site_pair'] = site_pair
        entry['start_pc'] = profile.start_pc
        entry['end_pc'] = profile.end_pc
    else:
        pass
    return entry


def diagnose_phases(
    spans: Sequence[MeasuredSpan],
    profiles: Mapping[str, SpanWorkProfile],
    spec: MachineSpec,
    clock_mhz: float,
    *,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
) -> dict[str, dict[str, object]]:
    by_name_and_key: dict[str, dict[str | None, list[int]]] = defaultdict(lambda: defaultdict(list))
    for span in spans:
        if profiles_by_site is not None and span.profile_key is not None and span.profile_key in profiles_by_site:
            by_name_and_key[span.name][span.profile_key].append(span.cycles)
        else:
            by_name_and_key[span.name][None].append(span.cycles)

    spec_lat_sig = spec.latency_signature()
    result: dict[str, dict[str, object]] = {}
    for phase_name in sorted(set(by_name_and_key) | set(profiles)):
        key_map = by_name_and_key.get(phase_name, {})
        resolved_keys = sorted(k for k in key_map if k is not None)
        if len(resolved_keys) > 1 or (len(resolved_keys) == 1 and None in key_map):
            assert profiles_by_site is not None
            for site_key in resolved_keys:
                prof = profiles_by_site[site_key]
                label = f'{phase_name} [{prof.start_pc:#x}..{prof.end_pc:#x})'
                result[label] = _diagnose_one_phase(
                    key_map[site_key], prof, spec, clock_mhz, spec_lat_sig,
                    phase_name=phase_name, site_pair=site_key,
                )
            if None in key_map:
                result[phase_name] = _diagnose_one_phase(
                    key_map[None], profiles.get(phase_name), spec, clock_mhz, spec_lat_sig,
                )
            else:
                pass
        elif len(resolved_keys) == 1:
            assert profiles_by_site is not None
            site_key = resolved_keys[0]
            result[phase_name] = _diagnose_one_phase(
                key_map[site_key], profiles_by_site[site_key], spec, clock_mhz, spec_lat_sig,
                phase_name=phase_name, site_pair=site_key,
            )
        elif not key_map and profiles_by_site is not None:
            name_prof = profiles.get(phase_name)
            matching_site_profs = sorted(
                ((k, p) for k, p in profiles_by_site.items() if p.name == phase_name),
                key=lambda item: (item[1].start_pc, item[1].end_pc, item[0]),
            )
            if name_prof is not None and name_prof.confidence == 'ambiguous_duplicate_name' and matching_site_profs:
                for site_key, prof in matching_site_profs:
                    label = f'{phase_name} [{prof.start_pc:#x}..{prof.end_pc:#x})'
                    result[label] = _diagnose_one_phase(
                        (), prof, spec, clock_mhz, spec_lat_sig,
                        phase_name=phase_name, site_pair=site_key,
                    )
            else:
                result[phase_name] = _diagnose_one_phase(
                    (), name_prof, spec, clock_mhz, spec_lat_sig,
                )
        else:
            result[phase_name] = _diagnose_one_phase(
                key_map.get(None, ()), profiles.get(phase_name), spec, clock_mhz, spec_lat_sig,
            )
    return result


class DeviceMemorySeries(TypedDict):
    timestamps_ns: list[int]
    window_end_ns: int
    bucket_ns: int
    read_bytes_per_bin: list[int]
    write_bytes_per_bin: list[int]
    read_gb_per_s: list[float]
    write_gb_per_s: list[float]
    total_gb_per_s: list[float]
    l2_pct_of_ref: list[float] | None
    partial_observation: bool


def compute_device_memory_series(
    intervals: Sequence[tuple[int, int, int, int]],
    window_start_ns: int,
    window_end_ns: int,
    *,
    l2_ref_gb_per_s: float | None = None,
    bucket_ns: int | None = None,
    partial_observation: bool = False,
) -> DeviceMemorySeries:
    """Distribute (start, end, read bytes, write bytes) on one device globaltimer grid."""
    duration = window_end_ns - window_start_ns
    width = max(100, (duration + 239) // 240) if bucket_ns is None else bucket_ns
    if width <= 0 or duration < 0:
        raise ValueError('Expected a positive bucket width and an ordered device window')
    else:
        bins = max(1, (duration + width - 1) // width) if intervals or duration else 0
    # Accumulate whole bytes exactly, and round fractional demand only after summing all SMs.
    whole = [[0] * bins for _ in range(2)]
    fractions = [[0.0] * bins for _ in range(2)]
    totals = [0, 0]
    for start, end, read_bytes, write_bytes in intervals:
        if not window_start_ns <= start <= end <= window_end_ns:
            raise ValueError('Memory interval outside the common device window')
        else:
            lo, hi = start - window_start_ns, end - window_start_ns
        first = min(lo // width, bins - 1)
        last = max(first, (hi - 1) // width)
        for direction, byte_count in enumerate((read_bytes, write_bytes)):
            if not byte_count:
                continue
            else:
                totals[direction] += byte_count
            if hi == lo:
                whole[direction][first] += byte_count
                continue
            else:
                for index in range(first, last + 1):
                    overlap = min(hi, (index + 1) * width) - max(lo, index * width)
                    integer, remainder = divmod(byte_count * overlap, hi - lo)
                    whole[direction][index] += integer
                    fractions[direction][index] += remainder / (hi - lo)

    rates: list[list[float]] = []
    for counts, residuals, total in zip(whole, fractions, totals):
        for index, residual in enumerate(residuals):
            counts[index] += int(residual)
        remaining = total - sum(counts)
        order = sorted(range(bins), key=lambda i: residuals[i] % 1, reverse=True)
        for index in order[:remaining]:
            counts[index] += 1
        rates.append([count / min(width, duration - i * width) if duration else 0.0
                      for i, count in enumerate(counts)])
    total_rates = [read + write for read, write in zip(*rates)]
    return DeviceMemorySeries(
        timestamps_ns=[window_start_ns + i * width for i in range(bins)],
        window_end_ns=window_end_ns, bucket_ns=width,
        read_bytes_per_bin=whole[0], write_bytes_per_bin=whole[1],
        read_gb_per_s=rates[0], write_gb_per_s=rates[1], total_gb_per_s=total_rates,
        l2_pct_of_ref=None,  # The grid describes destination demand, including multicast replicas.
        partial_observation=partial_observation,
    )


class TmaTrafficRow(TypedDict):
    multicast_mask: int | None
    pc: int
    phase_name: str
    kind: str
    opcode: str
    direction: str
    guard_status: str
    byte_source: str
    observed_hits: int
    conditional_hits: int
    supplemental_read: bool
    bytes_per_hit: int | None
    total_bytes: int
    unknown_hits: int


class DeviceMemorySummary(TypedDict):
    source_read_min_bytes: int | None
    source_read_max_bytes: int | None
    source_read_min_gb_per_s: float | None
    source_read_max_gb_per_s: float | None
    source_read_basis: str
    read_fanout_range: tuple[int, int] | None
    rows: list[TmaTrafficRow]
    known_read_bytes: int
    known_write_bytes: int
    known_expect_tx_bytes: int
    logical_interfaces_gb_per_s: dict[str, dict[str, float]]
    unknown_load_issues: int
    unknown_store_issues: int
    window_ns: int
    read_gb_per_s: float
    write_gb_per_s: float
    l2_ref_gb_per_s: float | None
    partial_observation_reasons: list[str]
    series: DeviceMemorySeries


def summarize_launch_tma_memory(
    spans_by_sm: Mapping[int, Sequence[MeasuredSpan]],
    profiles: Mapping[str, SpanWorkProfile],
    spec: MachineSpec = DEFAULT_SM90_SPEC,
    *,
    read_summary: TmaReadSummary | None = None,
    cluster: Dimensions | None = None,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
    window: tuple[int, int] | None = None,
    partial_observation_reasons: Sequence[str] = (),
    bucket_ns: int | None = None,
    block_is_1d: bool = True,
    gap_attribution: GapAttribution | None = None,
    transitions: Sequence[MeasuredTransition] = (),
    transition_profiles: Mapping[str, TransitionProfile] | None = None,
) -> DeviceMemorySummary:
    """Aggregate receiver budgets and per-issue source payload on their respective interfaces."""
    cluster, _ = resolve_cluster(None, cluster)
    reasons = set(partial_observation_reasons)
    rows: dict[int, TmaTrafficRow] = {}
    phase_names: dict[int, set[str]] = defaultdict(set)
    intervals: list[tuple[int, int, int, int]] = []
    issued_fill = issued_source = 0
    unknown_budget = budget_observed = False
    receiving_ranks: dict[Dimensions, int] = defaultdict(int)
    total_expect = total_read = total_write = unknown_loads = unknown_stores = 0
    lo: int | None = None
    hi: int | None = None
    if gap_attribution is None:
        gap_attribution = GapAttribution.prepare(spans_by_sm, profiles, profiles_by_site, transitions, transition_profiles or {})
    else:
        pass
    if gap_attribution.coverage['unattributed_visits']:
        reasons.add('unattributed_transition')
    else:
        pass
    reasons.update(gap_attribution.coverage['skipped_warps'])
    sm_ids = spans_by_sm.keys() | gap_attribution.by_sm.keys()
    for sm in sm_ids:
        spans = spans_by_sm.get(sm, ())
        timed: Sequence[MeasuredSpan | MeasuredTransition] = spans
        if sm in gap_attribution.by_sm:
            timed = [*spans, *gap_attribution.by_sm[sm]]
        else:
            pass
        if not timed:
            continue
        else:
            start = min(span.start_ns for span in timed)
            end = max(span.end_ns for span in timed)
            lo = min(lo, start) if lo is not None else start
            hi = max(hi, end) if hi is not None else end
        reasons.update('ring_wrapped' for span in spans if span.ring_wrapped)
        exclusive, status, _, _ = gap_attribution.exclusive.get(sm, ([], 'ok', 0, []))
        if status != 'ok':
            reasons.add(status)
        else:
            pass
        for span, profile in hardware_work_visits(exclusive, profiles, profiles_by_site, sm, gap_attribution):
            if profile is None:
                reasons.add('unprofiled_span')
                continue
            else:
                unknown_budget |= profile.untracked_receiver_budget
            if not profile.tma_ops:
                if profile.unit_work.get('tma'):
                    reasons.add('legacy_tma_profile')
                else:
                    pass
                continue
            else:
                phase_name = span.name if isinstance(span, MeasuredSpan) else f'gap {span.key}'
                read_bytes = write_bytes = 0
            for op in profile.tma_ops:
                if op.pc not in rows:
                    rows[op.pc] = TmaTrafficRow(
                        pc=op.pc, phase_name=phase_name, kind=op.kind, opcode=op.opcode,
                        direction=op.direction, guard_status=op.guard_status, byte_source=op.byte_source,
                        multicast_mask=op.multicast_mask, bytes_per_hit=op.logical_bytes, observed_hits=0, conditional_hits=0,
                        supplemental_read=op.supplemental_read, total_bytes=0, unknown_hits=0,
                    )
                else:
                    pass
                row = rows[op.pc]
                phase_names[op.pc].add(phase_name)
                row['observed_hits'] += 1
                amount = op.observed_bytes_for_warp(span.warp_in_cta, block_is_1d=block_is_1d)
                is_conditional = (
                    not op.path_required
                    or op.guard_status == 'predicated_unknown'
                    or (op.guard_status == 'tid_single_lane' and op.tid_mask_match is not None
                        and op.tid_mask_match[0] > 0x1f and not block_is_1d)
                )
                row['conditional_hits'] += int(is_conditional)
                budget_observed |= op.kind == 'expect_tx' and op.direction == 'read'
                unknown_budget |= op.kind == 'expect_tx' and amount is None
                if amount is None:
                    row['unknown_hits'] += 1
                    unknown_loads += int(op.kind != 'expect_tx' and op.direction == 'read')
                    unknown_stores += int(op.kind != 'expect_tx' and op.direction == 'write')
                    continue
                else:
                    row['total_bytes'] += amount
                if op.direction == 'read' and op.kind != 'expect_tx':
                    fanout = op.fanout
                    if op.is_multicast and (fanout is None or cluster is None or
                                            (op.multicast_mask or 0).bit_length() > math.prod(cluster)):
                        unknown_loads += 1
                        continue
                    else:
                        delivery = amount * (fanout or 1)
                        issued_fill += delivery
                        issued_source += amount
                    if not op.supplemental_read and not (op.is_multicast and reasons):
                        read_bytes += delivery
                    else:
                        pass
                    continue
                elif op.kind == 'expect_tx' and op.direction == 'read':
                    read_bytes += amount
                    total_expect += amount
                    if cluster and amount:
                        cid, rank = cluster_location(span.cta, cluster)
                        receiving_ranks[cid] |= 1 << rank
                    else:
                        pass
                elif op.direction == 'write':
                    write_bytes += amount
                else:
                    continue
            if read_bytes or write_bytes:
                intervals.append((span.start_ns, span.end_ns, read_bytes, write_bytes))
                total_read += read_bytes
                total_write += write_bytes
            else:
                continue
    for pc, row in rows.items():
        row['phase_name'] = ', '.join(sorted(phase_names[pc]))
    window_start, window_end = window if window is not None else (lo or 0, hi or 0)
    duration = window_end - window_start
    l2 = spec.memory_tiers.get('l2')
    reference = l2.bw_gb_per_s_total if l2 is not None else None
    series = compute_device_memory_series(intervals, window_start, window_end, bucket_ns=bucket_ns,
                                          partial_observation=bool(reasons))
    read_rate = total_read / duration if duration else 0.0
    write_rate = total_write / duration if duration else 0.0
    lower: int | None = None
    upper: int | None = None
    fanout_range: tuple[int, int] | None = None
    if read_summary is None:
        basis = 'missing_kernel_read_summary'
    elif read_summary['unresolved_multicast']:
        basis = 'unresolved_multicast_mask'
    elif read_summary['multicast_masks'] and cluster is None:
        basis = 'unknown_cluster_geometry'
    elif cluster and any(mask.bit_length() > math.prod(cluster) for mask in read_summary['multicast_masks']):
        basis = 'mask_outside_cluster'
    else:
        fanouts = {mask.bit_count() for mask in read_summary['multicast_masks']}
        if read_summary['unicast']:
            fanouts.add(1)
        else:
            pass
        if fanouts:
            fanout_range = min(fanouts), max(fanouts)
        else:
            pass
        if not fanouts:
            basis = 'no_known_read_form'
        elif reasons:
            basis = 'partial_observation'
        elif fanouts == {1}:
            lower = upper = total_read
            basis = 'uniform_fanout' if read_summary['multicast_masks'] else 'unicast'
        elif unknown_budget or (issued_fill > total_expect and budget_observed):
            basis = 'incomplete_receiver_budget'
        elif not budget_observed:
            if unknown_loads:
                basis = 'incomplete_issue_payload'
            else:
                lower = upper = issued_source
                basis = 'observed_issue_payload'
        elif (not set(read_summary['budget_pcs']).issubset(rows)
              or any(mask & ~observed for observed in receiving_ranks.values() for mask in read_summary['multicast_masks'])):
            basis = 'incomplete_receiver_budget'
        else:
            # Overrides measure source bytes per issue, even when supplemental to a receiver budget.
            residual = total_expect - issued_fill
            lower = issued_source + (residual + max(fanouts) - 1) // max(fanouts)
            upper = issued_source + residual // min(fanouts)
            if lower > upper:
                lower = upper = None
                basis = 'inconsistent_receiver_budget'
            elif not residual and issued_source:
                basis = 'reconciled_issue_payload'
            else:
                basis = 'uniform_fanout' if len(fanouts) == 1 else 'mixed_fanout'
    return DeviceMemorySummary(
        source_read_min_bytes=lower, source_read_max_bytes=upper, source_read_basis=basis,
        source_read_min_gb_per_s=lower / duration if lower is not None and duration else None,
        source_read_max_gb_per_s=upper / duration if upper is not None and duration else None,
        read_fanout_range=fanout_range,
        logical_interfaces_gb_per_s={'smem': {'read': write_rate, 'write': read_rate}},
        rows=[rows[pc] for pc in sorted(rows)], known_read_bytes=total_read, known_write_bytes=total_write,
        known_expect_tx_bytes=total_expect, unknown_load_issues=unknown_loads, unknown_store_issues=unknown_stores,
        window_ns=duration, read_gb_per_s=read_rate, write_gb_per_s=write_rate, l2_ref_gb_per_s=reference,
        partial_observation_reasons=sorted(reasons), series=series,
    )


def analyze_hardware_trace(
    spans: Sequence[MeasuredSpan],
    profiles: Mapping[str, SpanWorkProfile],
    *,
    spec: MachineSpec = DEFAULT_SM90_SPEC,
    clock_mhz: float,
    grid: Dimensions | None = None,
    cluster: Dimensions | None = None,
    cluster_source: str = 'override',
    cta_windows: Mapping[Dimensions, CtaWindow] | None = None,
    warps_per_cta: int = 0,
    read_summary: TmaReadSummary | None = None,
    group_size: int = 4,
    representative_sm: int | None = None,
    cta_filtered: bool = False,
    partial_observation_reasons: Sequence[str] = (),
    memory_window: tuple[int, int] | None = None,
    sm_concurrent_ctas: Mapping[int, int] | None = None,
    trace_arch: int | None = None,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
    block_is_1d: bool = True,
    transitions: Sequence[MeasuredTransition] = (),
    transition_profiles: Mapping[str, TransitionProfile] | None = None,
    skipped_warps: Mapping[str, int] | None = None,
) -> dict[str, object]:
    """Run Layer 1 hardware-unit analysis: WG skew, 4-SMSP pressure, and phase diagnosis."""
    if trace_arch is not None and trace_arch != spec.arch:
        raise ValueError(
            f'Capture architecture sm_{trace_arch} does not match machine spec {spec.name!r} (sm_{spec.arch})'
        )
    else:
        pass

    cluster, _ = resolve_cluster(grid, cluster)
    by_sm: dict[int, list[MeasuredSpan]] = defaultdict(list)
    for span in spans:
        by_sm[span.core_id].append(span)

    wg_skew = compute_wg_phase_skew(spans, clock_mhz=clock_mhz, group_size=group_size)
    phase_diag = diagnose_phases(spans, profiles, spec, clock_mhz, profiles_by_site=profiles_by_site)

    gaps = None
    total_work: dict[str, float] = defaultdict(float)
    if transition_profiles:
        gaps = GapAttribution.prepare(by_sm, profiles, profiles_by_site, transitions, transition_profiles, skipped_warps)
        for sm in gaps.by_sm:
            by_sm.setdefault(sm, [])
    else:
        pass
    if by_sm:
        if representative_sm is not None and representative_sm in by_sm:
            rep_sm = representative_sm
        else:
            ranked_sms = sorted(by_sm.keys(), key=lambda sm: (len(by_sm[sm]), sm))
            rep_sm = ranked_sms[len(ranked_sms) // 2]
        rep_conc = sm_concurrent_ctas.get(rep_sm) if sm_concurrent_ctas is not None else None
        rep_summary = summarize_sm_pressure(
            rep_sm, by_sm[rep_sm], profiles, spec, clock_mhz=clock_mhz,
            cta_filtered=cta_filtered, unfiltered_max_concurrent_ctas=rep_conc,
            profiles_by_site=profiles_by_site, block_is_1d=block_is_1d, gap_attribution=gaps,
        )
        per_sm_max_pressure: dict[str, list[float]] = defaultdict(list)
        per_sm_avg_pressure: dict[str, list[float]] = defaultdict(list)
        for sm_id, sm_spans in by_sm.items():
            unfilt_conc = sm_concurrent_ctas.get(sm_id) if sm_concurrent_ctas is not None else None
            sm_sum = rep_summary if sm_id == rep_sm else summarize_sm_pressure(
                sm_id, sm_spans, profiles, spec, clock_mhz=clock_mhz,
                cta_filtered=cta_filtered, unfiltered_max_concurrent_ctas=unfilt_conc,
                profiles_by_site=profiles_by_site, block_is_1d=block_is_1d, gap_attribution=gaps,
            )
            sm_units = sm_sum['units']
            if isinstance(sm_units, Mapping):
                for unit_name, ustats in sm_units.items():
                    if isinstance(ustats, Mapping):
                        if gaps is not None:
                            total_work[str(unit_name)] += float(cast(float, ustats['total_work']))
                        else:
                            pass
                        avg_val = ustats.get('avg_pressure', ustats.get('pressure'))
                        max_val = ustats.get('max_pressure')
                        if isinstance(avg_val, (int, float)):
                            per_sm_avg_pressure[str(unit_name)].append(float(avg_val))
                        else:
                            pass
                        if isinstance(max_val, (int, float)):
                            per_sm_max_pressure[str(unit_name)].append(float(max_val))
                        else:
                            pass
                    else:
                        continue
            else:
                pass
        device_unit_pressure: dict[str, dict[str, float | None]] = {}
        for unit_name in sorted(per_sm_avg_pressure):
            avgs = per_sm_avg_pressure[unit_name]
            maxs = per_sm_max_pressure.get(unit_name, [])
            device_unit_pressure[unit_name] = {
                'p50_sm_avg_pressure': round(statistics.median(avgs), 4),
                'max_sm_avg_pressure': round(max(avgs), 4),
                'max_subcore_pressure': round(max(maxs), 4) if maxs else None,
            }
    else:
        rep_summary = None
        device_unit_pressure = {}

    result: dict[str, object] = {
        'schema_version': 1,
        'machine': spec.name,
        'arch': spec.arch,
        'provenance': spec.provenance,
        'clock_mhz': round(clock_mhz, 3),
        'analyzed_sms': len(by_sm),
        'analyzed_spans': len(spans),
        'cluster_opcodes': bool(read_summary and read_summary['cluster_opcodes']),
        'cluster': cluster, 'cluster_source': cluster_source if cluster else 'unknown',
        'cta_filtered_demand_only': cta_filtered,
        'wg_phase_skew': wg_skew,
        'representative_sm': rep_summary,
        'device_unit_pressure': device_unit_pressure,
        'device_memory': summarize_launch_tma_memory(
            by_sm, profiles, spec, profiles_by_site=profiles_by_site, window=memory_window,
            read_summary=read_summary, cluster=cluster,
            partial_observation_reasons=tuple(partial_observation_reasons) + (('cta_filtered',) if cta_filtered else ()),
            block_is_1d=block_is_1d, gap_attribution=gaps,
        ),
        'phases': phase_diag,
    }
    if cluster and math.prod(cluster) > 1:
        result['cluster_analysis'] = summarize_clusters(cluster, grid, cta_windows or {}, warps_per_cta, spans)
    else:
        pass
    if gaps is not None:
        breakdown = gaps.coverage['work_breakdown']
        for unit, total in total_work.items():
            row = breakdown.setdefault(unit, {'user_work': 0.0, 'gap_mandatory_work': 0.0, 'gap_predicated_work': 0.0})
            row['user_work'] = total - row['gap_mandatory_work'] - row['gap_predicated_work']
        result['transition_coverage'] = gaps.coverage
    else:
        pass
    return result
