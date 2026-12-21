"""Launch lifetime, paired visit, and clock diagnostics from standalone observations."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import ceil, prod
from statistics import median
from typing import Literal, NamedTuple, Protocol, cast

from .trace_format import Dimensions, Interval, Site, Warp


def resolve_cluster(grid: Dimensions | None, override: Sequence[int] | None = None,
                    launch: Sequence[int] | None = None, static: Sequence[int] | None = None,
                    *, existing: tuple[Dimensions | None, str] = (None, 'unknown')) -> tuple[Dimensions | None, str]:
    selected, source = existing
    precedence = ('override', 'launch', 'static_elf', 'unknown')
    for name, dims in (('override', override), ('launch', launch), ('static_elf', static)):
        if dims is None:
            continue
        elif not isinstance(dims, Sequence) or len(dims) != 3 or any(type(v) is not int or v <= 0 for v in dims):
            raise ValueError(f'{name} cluster must have three positive integer dimensions: {dims}')
        shape = dims[0], dims[1], dims[2]
        if selected is not None and selected != shape:
            raise ValueError(f'{source} cluster {selected} conflicts with {name} cluster {shape}')
        elif selected is None or precedence.index(name) < precedence.index(source):
            selected, source = shape, name
    if selected and grid and any(n % c for n, c in zip(grid, selected)):
        raise ValueError(f'grid {grid} is not divisible by {source} cluster {selected}')
    return selected, source


def cluster_location(cta: Dimensions, cluster: Dimensions) -> tuple[Dimensions, int]:
    x, y, z = cta
    cx, cy, cz = cluster
    return (x // cx, y // cy, z // cz), x % cx + cx * (y % cy + cy * (z % cz))


def observation_filters(summary: Mapping[str, object]) -> list[str]:
    tail = cast(Mapping[str, object], summary.get('launch_tail', {}))
    reasons = cast(Sequence[str], tail.get('partial_observation_reasons', ()))
    return [r for r in reasons if r in ('cta_filtered', 'sm_filtered', 'warp_filtered')]


def describe_probe_schedule(report: Mapping[str, object]) -> str | None:
    schedule = report.get('probe_schedule')
    if schedule is None:
        return None
    if not isinstance(schedule, dict) or schedule.get('version') != 1:
        return 'Probe schedule unknown'
    return (f"Requested {schedule['requested']} · scheduled pairs {len(schedule['pairs'])} · "
            f"immediate sites {len(schedule['fallback'])}")


def summarize_fidelity(report: Mapping[str, object], *, missing_warp_lifetimes: int,
                       overflow_warps: int, ring_wrapped_warps: int, unmatched_events: int,
                       truncated_sync_warps: int, fallback_sms: int, ambiguous_clock_warps: int = 0,
                       fallback_calibration_segments: int = 0, mixed_sm_ctas: int = 0) -> dict[str, object]:
    recorded = report.get('backend')
    backend = recorded if recorded in ('standalone_sm_clock', 'source_sm_clock') else 'unknown'
    original, candidate = report.get('original_register_count'), report.get('candidate_register_count')
    delta = candidate - original if type(original) is int and type(candidate) is int else None
    sites = cast(Sequence[Mapping[str, object]], report.get('sites', ()))
    shifts = [site['window_shift_insns'] for site in sites if 'window_shift_insns' in site]
    shifted = sum(map(bool, shifts)) if shifts else report.get('window_shifted_sites', 0)
    issues = [f'{count} {message}' for count, message in (
        (missing_warp_lifetimes, 'missing or inverted warp lifetimes'),
        (overflow_warps, 'warps overflowed'),
        (ring_wrapped_warps, 'warps lost earlier records to ring wrap'),
        (unmatched_events, 'unmatched range endpoints'),
        (truncated_sync_warps, 'warps with truncated sync records'),
        (ambiguous_clock_warps, 'warps with ambiguous 26-bit clocks due to insufficient SYNC anchors'),
        (mixed_sm_ctas, 'CTAs span multiple SMs and are excluded from per-SM load'),
    ) if count]
    incomplete = bool(issues)
    barriers = report.get('probe_barriers')
    probes = barriers['boundaries'] if isinstance(barriers, dict) and barriers.get('version') == 1 else {}
    exposed = [probe for probe in probes.values() if probe['pending']]
    samples = sum(probe['sample'] is not None for probe in exposed)
    stores = sum(probe['store'] is not None for probe in exposed)
    issues.extend(message for applies, message in (
        (backend != 'standalone_sm_clock', 'Source recording recompiles the kernel' if backend == 'source_sm_clock'
         else 'Unknown recording backend'),
        (fallback_sms, f'{fallback_sms} SMs use fallback clock rates'),
        (fallback_calibration_segments, f'{fallback_calibration_segments} calibration segments used fallback rates'),
        (shifted, f'{shifted} probe sites shifted from requested instructions'),
        (exposed, f'Deferred CTA barrier may reach probe code (samples {samples}, first stores {stores}). '
                  'Actual waiting is unknown.'),
        (delta, f'Register count changed from {original} to {candidate}'),
    ) if applies)
    schedule = describe_probe_schedule(report)
    return dict(status='incomplete' if incomplete else 'caution' if issues else 'ok', backend=backend,
                **({'probe_schedule': schedule} if schedule else {}),
                register_delta=delta, window_shifted_sites=shifted, missing_warp_lifetimes=missing_warp_lifetimes,
                overflow_warps=overflow_warps, ring_wrapped_warps=ring_wrapped_warps, unmatched_events=unmatched_events,
                ambiguous_clock_warps=ambiguous_clock_warps, mixed_sm_ctas=mixed_sm_ctas,
                fallback_calibration_segments=fallback_calibration_segments,
                truncated_sync_warps=truncated_sync_warps, fallback_sms=fallback_sms, issues=issues)


class TraceWork:
    """Bounded per-CTA state shared by summary and streaming report readers."""

    def __init__(self) -> None:
        self.windows: dict[Dimensions, tuple[int, int, int]] = {}
        self.ranges: Counter[Dimensions] = Counter()
        self.overflow = self.wrapped = self.unmatched = 0
        self.has_ranges = False

    def observe(self, warp: Warp) -> None:
        self.overflow += warp.overflow
        self.wrapped += warp.wrapped
        self.unmatched += warp.unmatched
        self.has_ranges |= bool(warp.ranges)
        if not warp.entry or warp.exit < warp.entry:
            return
        start, end, sm = self.windows.get(warp.cta, (warp.entry, warp.exit, warp.sm))
        self.windows[warp.cta] = min(start, warp.entry), max(end, warp.exit), sm

        # Zero records a non-sync event on a warp with a valid lifetime.
        if not warp.event_count:
            return
        self.ranges[warp.cta] += len(warp.ranges)

    def active(self, *, filtered: bool = False) -> list[Dimensions]:
        mark_only = not filtered and not self.has_ranges
        return sorted((cta for cta, count in self.ranges.items() if count or mark_only),
                      key=lambda cta: (self.windows[cta][1] - self.windows[cta][0], cta))

    def partial_reasons(self, missing_headers: int) -> list[str]:
        return [reason for reason, count in (
            ('missing_warp_lifetimes', missing_headers), ('ring_wrapped', self.wrapped),
            ('overflow', self.overflow), ('unmatched_events', self.unmatched),
        ) if count]


def summarize_cta_work(work: TraceWork, grid: Dimensions | None,
                       peaks: Mapping[int, int] | None, mixed_sm_ctas: set[Dimensions], *,
                       filtered: bool = False, lifetime_only: bool = False) -> dict[str, object]:
    active = [] if lifetime_only else work.active(filtered=filtered)
    windows = work.windows
    loads = Counter(windows[cta][2] for cta in active if cta not in mixed_sm_ctas)
    counts = sorted(work.ranges[cta] for cta in active)
    tail = []
    for cta in sorted(active, key=lambda c: (-windows[c][1], c))[:3]:
        start, end, sm = windows[cta]
        duration = end - start
        peers = [windows[p] for p in active if p != cta and work.ranges[p] == work.ranges[cta]]
        typical = median(b - a for a, b, _ in peers) if peers else None
        # Subtract before taking the median to preserve 64-bit timer precision.
        tail.append(dict(cta_id=list(cta), sm_id=sm if cta not in mixed_sm_ctas else None,
                         range_count=work.ranges[cta], duration_ns=duration,
                         peer_count=len(peers), peer_p50_duration_ns=typical,
                         duration_vs_peer_p50_ns=duration - typical if typical is not None else None,
                         entry_lag_vs_peer_p50_ns=median(start - peer[0] for peer in peers) if peers else None))
    return dict(launched_ctas=prod(grid) if grid else None, observed_ctas=len(windows),
                active_ctas=None if lifetime_only else len(active),
                idle_ctas=None if lifetime_only else len(windows) - len(active),
                active_sms=None if lifetime_only else len(loads),
                active_ctas_per_sm=dict(min=min(loads.values()), p50=median(loads.values()),
                                        max=max(loads.values())) if loads else None,
                co_residency_peaks=dict(Counter(str(n) for n in peaks.values())) if peaks is not None else None,
                ranges_per_active_cta=dict(min=counts[0], p50=median(counts), p95=counts[ceil(.95 * len(counts)) - 1],
                                           max=counts[-1]) if counts else None,
                median_active_cta=list(active[len(active) // 2]) if active else None, equal_work_tail=tail)


class WarpLifetime(NamedTuple):
    entry_ns: int
    exit_ns: int
    sm_id: int
    cta: Dimensions
    warp_in_cta: int
    last_phase: str | None
    last_phase_status: Literal['recorded', 'no_recorded_range', 'incomplete_history']

    @classmethod
    def from_warp(cls, warp: Warp) -> 'WarpLifetime':
        if warp.overflow or warp.wrapped or warp.unmatched or warp.exit < warp.entry:
            phase, status = None, 'incomplete_history'
        elif warp.ranges:
            phase, status = max(warp.ranges, key=lambda r: (r.end, r.start)).name, 'recorded'
        else:
            phase, status = None, 'no_recorded_range'
        return cls(warp.entry, warp.exit, warp.sm, warp.cta, warp.local, phase, status)


def summarize_launch_tail(
    lifetimes: Sequence[WarpLifetime],
    expected_warps: int,
    missing_headers: int,
    cluster: Dimensions | None = None,
    grid: Dimensions | None = None,
    partial_reasons: Sequence[str] = (),
    top_k: int = 5,
    *, windows: Mapping[Dimensions, tuple[int, int, int]] | None = None,
) -> dict[str, object]:
    """Measure half-open warp lifetimes. Expected and missing header counts refer to the whole launch."""
    by_cta: dict[Dimensions, list[WarpLifetime]] = defaultdict(list)
    changes: dict[int, Counter[int]] = defaultdict(Counter)
    for w in lifetimes:
        if w.entry_ns <= 0 or w.exit_ns < w.entry_ns:
            continue
        by_cta[w.cta].append(w)
        changes[w.entry_ns][w.sm_id] += 1
        changes[w.exit_ns][w.sm_id] -= 1

    times = sorted(changes)
    active: Counter[int] = Counter()
    live_sms = peak = sm_ns = 0
    peak_end = times[-1] if times else 0
    for start, end in zip(times, times[1:]):
        for sm, delta in changes[start].items():
            was_live = active[sm] > 0
            active[sm] += delta
            live_sms += (active[sm] > 0) - was_live
        sm_ns += live_sms * (end - start)
        if live_sms >= peak:
            peak, peak_end = live_sms, end

    if windows is None:
        entries = {cta: min(w.entry_ns for w in rows) for cta, rows in by_cta.items()}
        exits = {cta: max(w.exit_ns for w in rows) for cta, rows in by_cta.items()}
    else:
        entries = {cta: window[0] for cta, window in windows.items()}
        exits = {cta: window[1] for cta, window in windows.items()}
    cluster_exits: dict[Dimensions, list[int]] = defaultdict(list)
    counts: Counter[str] = Counter()
    winners: dict[Dimensions, list[WarpLifetime]] = {}
    for cta, rows in by_cta.items():
        winners[cta] = sorted((w for w in rows if w.exit_ns == exits[cta]), key=lambda w: w.warp_in_cta)
        if len(winners[cta]) == 1:
            counts[str(winners[cta][0].warp_in_cta)] += 1
        else:
            counts['tied'] += 1
        if cluster and prod(cluster) > 1:
            cluster_exits[cluster_location(cta, cluster)[0]].append(exits[cta])
    tail_ctas: list[dict[str, object]] = []
    origin = times[0] if times else 0
    offsets = sorted(t - origin for t in exits.values())
    p50_exit_offset = median(offsets) if offsets else 0
    for cta in sorted(exits, key=lambda c: (-exits[c], c))[: max(0, top_k)]:
        last = winners[cta]
        row: dict[str, object] = dict(
            cta_id=list(cta),
            sm_id=last[0].sm_id,
            entry_ns=entries[cta],
            exit_ns=exits[cta],
            duration_ns=exits[cta] - entries[cta],
            exit_lag_from_p50_ns=(exits[cta] - origin) - p50_exit_offset,
            last_warp_in_cta=last[0].warp_in_cta if len(last) == 1 else None,
            last_phase=last[0].last_phase if all(
                w.last_phase_status == 'recorded' and w.last_phase == last[0].last_phase for w in last
            ) else None,
            last_warp_evidence=[
                dict(warp_in_cta=w.warp_in_cta, last_phase=w.last_phase, status=w.last_phase_status) for w in last
            ],
            last_warps_in_cta=[w.warp_in_cta for w in last],
        )
        tail_ctas.append(row)
        if cluster and prod(cluster) > 1:
            group, rank = cluster_location(cta, cluster)
            partners = cluster_exits[group]
            row.update(
                cluster_id=list(group),
                cluster_rank=rank,
                cluster_observed_members=len(partners),
                cluster_partner_exit_skew_ns=max(partners) - min(partners) if len(partners) > 1 else None,
            )
    span = times[-1] - times[0] if times else 0
    since_peak = times[-1] - peak_end if times else 0
    mean_active_sms = sm_ns / span if span else 0.0
    if missing_headers and 'missing_warp_lifetimes' not in partial_reasons:
        reasons = [*partial_reasons, 'missing_warp_lifetimes']
    else:
        reasons = list(partial_reasons)
    return dict(
        observed_sms=len({w.sm_id for rows in by_cta.values() for w in rows}),
        observed_ctas=len(entries),
        expected_ctas=prod(grid) if grid else None,
        observed_warps=sum(map(len, by_cta.values())),
        expected_warps=expected_warps,
        missing_headers=missing_headers,
        partial_observation_reasons=reasons,
        kernel_span_ns=span,
        peak_active_sms=peak,
        time_weighted_active_sms=mean_active_sms,
        time_weighted_active_sm_pct=round(100 * mean_active_sms / peak, 1) if peak else 0.0,
        first_cta_entry_ns=min(entries.values(), default=None),
        last_cta_entry_ns=max(entries.values(), default=None),
        first_cta_exit_ns=min(exits.values(), default=None),
        last_cta_exit_ns=max(exits.values(), default=None),
        drain_tail_ns=max(exits.values()) - min(exits.values()) if exits else None,
        median_to_last_exit_ns=offsets[-1] - p50_exit_offset if offsets else None,
        p90_to_last_exit_ns=offsets[-1] - offsets[ceil(0.90 * len(offsets)) - 1] if offsets else None,
        post_last_entry_ns=max(exits.values()) - max(entries.values()) if exits else None,
        time_since_last_peak_ns=since_peak,
        time_since_last_peak_pct=round(100 * since_peak / span, 1) if span else 0.0,
        last_exiting_warp_counts=dict(counts),
        tail_ctas=tail_ctas,
    )


class VisitSample(NamedTuple):
    count: int
    first: int
    steady: float
    last: int


class VisitDynamics:
    """Reduce each warp history before retaining samples for cross-warp quantiles."""

    def __init__(self) -> None:
        self.complete_warps = 0
        self.excluded_truncated_warps = 0
        self.samples: dict[tuple[str, str], dict[int, list[VisitSample]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.pairs: dict[str, set[str]] = defaultdict(set)

    def observe(self, role: int, visits: Iterable[Interval], truncated: bool) -> None:
        if truncated:
            self.excluded_truncated_warps += 1
            return
        self.complete_warps += 1
        groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for visit in visits:
            pair = (
                f'{visit.start_site_id}:{visit.end_site_id}'
                if min(visit.start_site_id, visit.end_site_id) > 0
                else visit.name
            )
            groups[visit.name, pair].append(visit.cycles)
            self.pairs[visit.name].add(pair)
        for key, cycles in groups.items():
            if len(cycles) < 3:
                continue
            self.samples[key][role].append(
                VisitSample(len(cycles), cycles[0], median(cycles[1:-1]), cycles[-1])
            )


def visit_statistics(samples: Sequence[VisitSample]) -> dict[str, float]:
    first_delta = sorted(s.first - s.steady for s in samples)
    return dict(
        contributing_warps=len(samples),
        median_visits_per_warp=median(s.count for s in samples),
        first_p50_cycles=median(s.first for s in samples),
        steady_p50_cycles=median(s.steady for s in samples),
        last_p50_cycles=median(s.last for s in samples),
        first_delta_p50_cycles=median(first_delta),
        first_delta_p95_cycles=first_delta[ceil(0.95 * len(samples)) - 1],
        last_delta_p50_cycles=median(s.last - s.steady for s in samples),
    )


def summarize_visit_dynamics(visits: VisitDynamics) -> dict[str, object]:
    phases: dict[str, dict[str, object]] = {}
    for (name, pair), roles in sorted(visits.samples.items()):
        stats = {str(role): visit_statistics(rows) for role, rows in sorted(roles.items())}
        steady = [s['steady_p50_cycles'] for s in stats.values()]
        label = name if len(visits.pairs[name]) == 1 else f'{name} [{pair}]'
        phases[label] = dict(
            visit_statistics([s for rows in roles.values() for s in rows]),
            name=name,
            site_pair=pair,
            role_heterogeneous=max(steady) > 1.25 * min(steady),
            by_warp_in_cta=stats,
        )
    return dict(
        complete_warps=visits.complete_warps,
        excluded_truncated_warps=visits.excluded_truncated_warps,
        phases=phases,
    )


def summarize_clock_coverage(
    launch_effective_mhz: float,
    fitted_mhz: Mapping[int, float],
    anchors: Mapping[int, Sequence[tuple[int, int]]],
    inline_sync_anchors: int,
    ns_per_cycle_limits: tuple[float, float],
) -> dict[str, object]:
    """Use real (unwrapped SM cycles, global ns) anchors supplied by the calibrator."""
    min_period, max_period = ns_per_cycle_limits
    rates: list[float] = []
    early: list[float] = []
    late: list[float] = []
    for sm, points in anchors.items():
        if sm not in fitted_mhz or len(points) < 2:
            continue
        # A full CLOCKLO period between consecutive samples makes the unwrap ambiguous.
        if any(b[1] - a[1] >= (1 << 32) * min_period for a, b in zip(points, points[1:])):
            continue
        start, end = points[0], points[-1]
        span_ns = end[1] - start[1]
        span_cycles = end[0] - start[0]
        if span_ns < 20_000 or span_cycles <= 0 or not min_period <= span_ns / span_cycles <= max_period:
            continue
        rates.append(1000 * span_cycles / span_ns)
        if len(points) < 3:
            continue
        middle = min(points[1:-1], key=lambda p: abs(2 * p[1] - start[1] - end[1]))
        spans = (middle[1] - start[1], end[1] - middle[1])
        # Each half spans at least 10 us, limiting one 32 ns timer tick to 0.32%.
        if min(spans) < 10_000:
            continue
        elapsed_cycles = (middle[0] - start[0], end[0] - middle[0])
        if any(c <= 0 or not min_period <= ns / c <= max_period for ns, c in zip(spans, elapsed_cycles)):
            continue
        early.append(1000 * elapsed_cycles[0] / spans[0])
        late.append(1000 * elapsed_cycles[1] / spans[1])
    return dict(
        launch_effective_mhz=launch_effective_mhz,
        anchored_sms=len(fitted_mhz),
        reported_mhz_sms=len(rates),
        short_span_sms=len(fitted_mhz) - len(rates),
        observed_sms=len(anchors),
        fallback_sms=len(anchors) - len(fitted_mhz),
        inline_sync_anchors=inline_sync_anchors,
        sm_mhz_min=min(rates, default=None),
        sm_mhz_max=max(rates, default=None),
        sm_mhz_p50=median(rates) if rates else None,
        sm_mhz_spread_pct=100 * (max(rates) - min(rates)) / median(rates) if rates else None,
        time_trend_status='resolved' if early else 'insufficient_anchor_separation',
        resolved_sms=len(early),
        early_mhz=median(early) if early else None,
        late_mhz=median(late) if late else None,
        drift_pct=median(100 * (b / a - 1) for a, b in zip(early, late)) if early else None,
    )


@dataclass(frozen=True, slots=True)
class MeasuredSpan:
    """One decoded visit, timed on its SM."""

    core_id: int
    cta: Dimensions
    warp_in_cta: int
    name: str
    start_ns: int
    end_ns: int
    cycles: int
    payload: int


def payloads_are_shared_iteration_keys(ordered: Mapping[int, Sequence[MeasuredSpan]]) -> bool:
    """Only use payloads that are unique per warp and shared across warps."""
    keys = [{span.payload for span in rows} for rows in ordered.values()]
    if any(len(values) != len(rows) for values, rows in zip(keys, ordered.values())):
        return False
    counts = Counter(value for values in keys for value in values)
    shared = {value for value, count in counts.items() if count >= 2}
    if not shared:
        return False
    if all(len(values) <= 1 for values in keys):
        return len(shared) == 1
    # At least half of each warp's observations must have a peer.
    return all(2 * len(values & shared) >= len(values) for values in keys)


def align_group_iterations(
    members_by_warp: Mapping[int, Sequence[MeasuredSpan]], *, allow_payload: bool = True,
) -> tuple[list[tuple[int, list[MeasuredSpan]]], str, int]:
    """Group peer visits by shared payload or inferred temporal proximity."""
    ordered = {warp: sorted(rows, key=lambda span: (span.start_ns, span.end_ns))
               for warp, rows in members_by_warp.items()}
    warp_count = len(ordered)
    if allow_payload and payloads_are_shared_iteration_keys(ordered):
        by_payload: dict[int, list[MeasuredSpan]] = defaultdict(list)
        for rows in ordered.values():
            for span in rows:
                by_payload[span.payload].append(span)
        groups = sorted(by_payload.items(), key=lambda item: min(span.start_ns for span in item[1]))
        missing = sum(len(members) < warp_count for _, members in groups)
        position = {key: index for index, (key, _) in enumerate(groups)}
        if all(position[a.payload] < position[b.payload] for rows in ordered.values() for a, b in zip(rows, rows[1:])):
            return groups, 'shared_payload', missing

    # Bound non-overlapping matches by the closest observed gap on one warp.
    gaps = (current.start_ns - previous.end_ns for rows in ordered.values()
            for previous, current in zip(rows, rows[1:]))
    join_gap = max(0, int(0.4 * min(gaps, default=0)))
    spans = sorted((span for rows in ordered.values() for span in rows),
                   key=lambda span: (span.start_ns, span.end_ns, span.warp_in_cta))
    visits: list[list[MeasuredSpan]] = []
    # A warp may join a later group, never one preceding its last match.
    active: dict[int, int] = {}
    last_group: dict[int, int] = {}
    for span in spans:
        active = {index: end for index, end in active.items()
                  if len(visits[index]) < warp_count and span.start_ns < end + join_gap}
        eligible = [index for index in active if index > last_group.get(span.warp_in_cta, -1)]
        if eligible:
            # Prefer actual overlap to a bounded gap. Resolve overlaps in visit order.
            index = next((i for i in eligible if span.start_ns < active[i]), eligible[-1])
            visits[index].append(span)
            active[index] = max(active[index], span.end_ns)
        else:
            index = len(visits)
            active[index] = span.end_ns
            visits.append([span])
        last_group[span.warp_in_cta] = index

    missing = sum(len(members) < warp_count for members in visits)
    mode = 'temporal_partial' if missing else 'temporal_exact'
    return list(enumerate(visits)), mode, missing


def compare_warp_visit(sites: Mapping[int, Site], warps_per_cta: int, warps: Sequence[Warp],
                       reference: int, begin_ns: int, end_ns: int) -> dict[str, object]:
    base = reference // 4 * 4
    members = {warp.local: warp for warp in warps if base <= warp.local < base + 4}
    anchors = [(span, order) for warp in members.values() if warp.local == reference
               for span, order in zip(warp.ranges, warp.range_start_order, strict=True)
               if (span.start, span.end) == (begin_ns, end_ns)]
    if len(anchors) != 1:
        raise ValueError(f'Expected one complete interval at the selection endpoints on W{reference}; '
                         f'found {len(anchors)}. Click an interval or use Find longest in capture.')
    anchor, anchor_order = anchors[0]
    first_clock = members[reference].events[anchor_order - 1].clock
    last_clock = first_clock + anchor.cycles
    by_warp: dict[int, list[MeasuredSpan]] = {}
    start_clocks: dict[int, list[int]] = {}
    reference_span: MeasuredSpan | None = None
    visits: dict[int, list[tuple[int, Interval]]] = {}
    for local, warp in members.items():
        if warp.sm != members[reference].sm:
            raise ValueError('Cannot compare warp clocks from different SMs')
        by_warp[local], start_clocks[local], visits[local] = [], [], []
        for interval, order in sorted(zip(warp.ranges, warp.range_start_order, strict=True), key=lambda pair: pair[1]):
            # Decoder ordinals are one-based and exclude clock calibration records, as does warp.events.
            clock = warp.events[order - 1].clock
            visits[local].append((clock, interval))
            if (interval.start_site_id, interval.end_site_id) != (anchor.start_site_id, anchor.end_site_id):
                continue
            span = MeasuredSpan(warp.sm, warp.cta, local, interval.name, interval.start,
                                interval.end, interval.cycles, interval.payload)
            by_warp[local].append(span)
            start_clocks[local].append(clock)
            if local == reference and order == anchor_order:
                reference_span = span
    has_payload = sites[anchor.start_site_id].has_payload
    groups, mode, _ = align_group_iterations(by_warp, allow_payload=has_payload)
    matched = next(group for _, group in groups if any(span is reference_span for span in group))
    alignment = {span.warp_in_cta: span for span in matched}
    peers: list[dict[str, object]] = []
    for local in range(base, min(base + 4, warps_per_cta)):
        if local not in members:
            peers.append(dict(warp=local, status='no_warp_header'))
            continue
        warp = members[local]
        corresponding: dict[str, object] | None
        if local in alignment:
            peer = alignment[local]
            index = next(i for i, span in enumerate(by_warp[local]) if span is peer)
            start = start_clocks[local][index]
            corresponding = dict(observed_visit=index + 1, payload=peer.payload if has_payload else None, duration_cycles=peer.cycles,
                                 start_minus_reference_cycles=start - first_clock,
                                 end_minus_reference_cycles=start + peer.cycles - last_clock)
        else:
            corresponding = None

        intersections = []
        uncovered = []
        frontier = first_clock
        for start, interval in visits[local]:
            lo, hi = max(first_clock, start), min(last_clock, start + interval.cycles)
            if hi <= lo:
                continue
            key = f'{interval.start_site_id}:{interval.end_site_id}'
            intersections.append(dict(phase=interval.name, site_pair=key, start_offset_cycles=lo - first_clock,
                                      end_offset_cycles=hi - first_clock, overlap_cycles=hi - lo))
            if lo > frontier:
                uncovered.append((frontier - first_clock, lo - first_clock))
                frontier = hi
            else:
                frontier = max(frontier, hi)
        uncovered.extend([(frontier - first_clock, anchor.cycles)] if frontier < last_clock else [])
        missing_cycles = sum(hi - lo for lo, hi in uncovered)
        peers.append(dict(warp=local, status='partial_records' if (warp.unmatched or warp.overflow or warp.wrapped
                                                       or warp.exit < warp.entry)
                          else 'recorded', aligned_visit=corresponding, intersecting_ranges=intersections,
                          covered_cycles=anchor.cycles - missing_cycles, unmarked_cycles=missing_cycles,
                          unmarked_windows=uncovered,
                          marks=[dict(name=sites[e.site_id].name, site_id=e.site_id,
                                      offset_cycles=e.clock - first_clock, payload=e.payload)
                                 for e in warp.events if first_clock <= e.clock <= last_clock
                                 and sites[e.site_id].phase in ('mark', 'point')]))
    return dict(reference_warp=reference, phase=anchor.name, sm=members[reference].sm,
                site_pair=[anchor.start_site_id, anchor.end_site_id], reference_start_sm_cycle=first_clock,
                duration_cycles=anchor.cycles, alignment=mode, peers=peers)


class PipelineScan(Protocol):
    """The part of StandaloneScan needed here, without importing the decoder."""

    kernel: str
    ambiguous_clock_warps: set[int]

    def warps(self, cta_filter: Dimensions | None = None, *, include_events: bool = False,
              visit_order: bool = False) -> Iterable[Warp]: ...


class CycleInterval(NamedTuple):
    name: str
    start_cycle: int
    end_cycle: int
    start_site_id: int
    end_site_id: int


class PipelineView(NamedTuple):
    kernel: str
    cta: Dimensions
    sm_id: int
    origin_clock: int
    lanes: dict[int, list[CycleInterval]]
    window: tuple[int, int]
    cycles_per_col: int
    glyphs: dict[str, str]


def pipeline_scale(span: int, width: int, *, nearest: bool = False) -> int:
    target = span / width
    unit = 10 ** max(0, len(str(ceil(target))) - 2)
    scales = (n * unit for n in (1, 2, 5, 10, 20, 25, 40, 50, 100))
    if nearest:
        return min(scales, key=lambda scale: abs(scale - target))
    return next(scale for scale in scales if scale >= target)


def pipeline_window(lanes: Mapping[int, Sequence[CycleInterval]], width: int) -> tuple[int, int]:
    """Use recurrence only to choose a viewport. It never supplies interval endpoints."""
    spans = [span for lane in lanes.values() for span in lane if span.end_cycle > span.start_cycle]
    if not spans:
        raise ValueError('Selected warps have no positive-duration ranges')
    start = min(span.start_cycle for span in spans)
    end = max(span.end_cycle for span in spans)
    if sum(s.end_cycle - s.start_cycle for s in spans) >= pipeline_scale(end - start, width) * len(spans):
        return start, end
    periods = []
    for lane in lanes.values():
        previous: dict[str, int] = {}
        for span in lane:
            last = previous.get(span.name, span.start_cycle)
            previous[span.name] = span.start_cycle
            if span.start_cycle <= last:
                continue
            periods.append(span.start_cycle - last)
    length = end - start
    if periods:
        # Aim for four recurrences, rounding to the nearest clean scale for a full strip.
        period = median(periods)
        length = min(length, round(6 * period), width * pipeline_scale(round(4 * period), width, nearest=True))
    center = round(median((s.start_cycle + s.end_cycle) / 2 for s in spans))

    def repetitions(left: int) -> int:
        names = [s.name for s in spans if left <= s.start_cycle < left + length]
        return len(names) - len(set(names)) if names else -1

    # Prefer repeated work near the center. The median can fall in a long gap.
    anchor = min(spans, key=lambda s: abs(s.start_cycle - center))
    candidates = [max(start, min(center - length // 2 + shift * length, end - length))
                  for shift in (0, -1, 1, -2, 2)]
    candidates.append(min(anchor.start_cycle, end - length))
    begin = max(candidates, key=repetitions)
    step = pipeline_scale(length, width)
    if any(begin <= s.start_cycle and s.end_cycle <= begin + length and s.end_cycle - s.start_cycle >= step
           for s in spans):
        return begin, begin + length
    # Anchor column zero inside a measured range even for isolated, sub-column bursts.
    length = min(length, width * (anchor.end_cycle - anchor.start_cycle))
    return anchor.start_cycle, min(end, anchor.start_cycle + length)


def build_pipeline_view(scan: PipelineScan, cta: Dimensions | Literal['tail'] | None = None,
                        warps: Sequence[int] | None = None, window: tuple[int, int] | None = None,
                        width: int = 72) -> PipelineView:
    if width <= 0:
        raise ValueError('Pipeline width must be positive')
    if window is not None and not 0 <= window[0] < window[1]:
        raise ValueError('Expected a nonnegative, increasing SM-cycle window START:END')
    if cta is None or cta == 'tail':
        work = TraceWork()
        for warp in scan.warps():
            work.observe(warp)
        active = work.active()
        if not active:
            raise ValueError('No active CTA with recorded ranges and valid lifetimes')
        cta = (min(active, key=lambda c: (-work.windows[c][1], c)) if cta == 'tail'
               else active[len(active) // 2])

    records = {w.local: w for w in scan.warps(cta, include_events=True, visit_order=True)}
    if len({w.sm for w in records.values()}) > 1:
        raise ValueError(f'CTA {cta} spans multiple SMs, cannot compare SM clocks')
    if any(w.index in scan.ambiguous_clock_warps for w in records.values()):
        raise ValueError(f'CTA {cta} has ambiguous 26-bit SM clocks. Record more frequent SYNC anchors.')
    starts = [w.events[i - 1].clock for w in records.values() for i in w.range_start_order]
    if not starts:
        raise ValueError(f'CTA {cta} has no recorded ranges')
    origin = min(starts)
    if warps is None:
        roles: dict[tuple[int, tuple[str, ...]], int] = {}
        for local, warp in records.items():
            sequence = tuple(r.name for order, r in sorted(zip(warp.range_start_order, warp.ranges, strict=True)))
            if not sequence:
                continue
            roles.setdefault((local // 4, sequence), local)
        warps = list(roles.values())[:8]
    elif not warps or len(set(warps)) != len(warps) or set(warps) - records.keys():
        raise ValueError(f'Expected distinct recorded warp IDs for CTA {cta}, available: {sorted(records)}')

    lanes: dict[int, list[CycleInterval]] = {}
    for local in warps:
        warp = records[local]
        lane = []
        for order, interval in sorted(zip(warp.range_start_order, warp.ranges, strict=True)):
            start = warp.events[order - 1].clock - origin
            lane.append(CycleInterval(interval.name, start, start + interval.cycles,
                                      interval.start_site_id, interval.end_site_id))
        lanes[local] = lane
    begin, end = window or pipeline_window(lanes, width)
    step = pipeline_scale(end - begin, width)
    names = sorted({s.name for lane in lanes.values() for s in lane
                    if s.start_cycle < end and s.end_cycle > begin})
    glyphs: dict[str, str] = {}
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz'
    for name in names:
        initials = ''.join(part[0] for part in name.upper().replace('-', '_').split('_') if part)
        choices = initials + name.upper() + alphabet
        glyph = next((c for c in choices if c in alphabet and c not in glyphs.values()), None)
        if glyph is None:
            raise ValueError('Too many phases for distinct glyphs, narrow --window or --warps')
        glyphs[name] = glyph
    return PipelineView(scan.kernel, cta, next(iter(records.values())).sm, origin, lanes, (begin, end), step, glyphs)
