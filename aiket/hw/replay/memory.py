"""Device-wide TMA destination fill, source payload estimates, and demand on the globaltimer grid."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import math
from typing import TypedDict

from ..machine import DEFAULT_SM90_SPEC, MachineSpec
from ..profiles import MeasuredSpan, MeasuredTransition, SpanWorkProfile, TmaReadSummary, TransitionProfile
from .attribution import GapAttribution, hardware_work_visits
from .placement import Dimensions, cluster_location, resolve_cluster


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
