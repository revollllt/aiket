"""Launch lifetime, paired visit, and clock diagnostics from standalone observations."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from math import ceil, prod
from statistics import median
from typing import Literal, NamedTuple, Protocol

from .placement import Dimensions, cluster_location


class WarpLifetime(NamedTuple):
    entry_ns: int
    exit_ns: int
    sm_id: int
    cta: Dimensions
    warp_in_cta: int
    last_phase: str | None
    last_phase_status: Literal['recorded', 'no_recorded_range', 'incomplete_history']


def summarize_launch_tail(
    lifetimes: Sequence[WarpLifetime],
    expected_warps: int,
    missing_headers: int,
    cluster: Dimensions | None = None,
    grid: Dimensions | None = None,
    partial_reasons: Sequence[str] = (),
    top_k: int = 5,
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
        else:
            continue

    entries = {cta: min(w.entry_ns for w in rows) for cta, rows in by_cta.items()}
    exits = {cta: max(w.exit_ns for w in rows) for cta, rows in by_cta.items()}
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
        else:
            continue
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
        if cluster and prod(cluster) > 1:
            group, rank = cluster_location(cta, cluster)
            partners = cluster_exits[group]
            row.update(
                cluster_id=list(group),
                cluster_rank=rank,
                cluster_observed_members=len(partners),
                cluster_partner_exit_skew_ns=max(partners) - min(partners) if len(partners) > 1 else None,
            )
        else:
            pass
        tail_ctas.append(row)
    span = times[-1] - times[0] if times else 0
    since_peak = times[-1] - peak_end if times else 0
    mean_active_sms = sm_ns / span if span else 0.0
    reasons = list(partial_reasons)
    if missing_headers and 'missing_warp_lifetimes' not in reasons:
        reasons.append('missing_warp_lifetimes')
    else:
        pass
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


class Visit(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def cycles(self) -> int: ...
    @property
    def start_site_id(self) -> int: ...
    @property
    def end_site_id(self) -> int: ...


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

    def observe(self, role: int, visits: Iterable[Visit], truncated: bool) -> None:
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
