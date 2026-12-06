"""Accelerator-agnostic Layer 1 hardware pressure, WG skew, and bottleneck analyzer."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
import math
import statistics
from typing import TypedDict, cast

from .machine import DEFAULT_SM90_SPEC, MachineSpec
from .profiles import (MeasuredSpan, MeasuredTransition, SpanWorkProfile, TmaReadSummary, TransitionProfile,
                       select_profiled_read_basis)

IMBALANCE_EXPAND_THRESHOLD = 1.15


@dataclass(frozen=True)
class QueuedJobResult:
    """One scheduled async operation on a work-conserving FIFO hardware unit."""

    arrive_rel_ns: float
    exec_start_rel_ns: float
    exec_end_rel_ns: float
    queue_wait_ns: float
    subcore: int | None
    job_index: int


def schedule_fifo_unit_jobs(
    jobs: Sequence[tuple[float, float, int | None]],
    subcore_count: int,
) -> list[QueuedJobResult]:
    """Schedule async jobs (arrive_rel_ns, service_ns, subcore_or_none) on a FIFO server.

    Collective jobs (`subcore is None`) acquire all `subcore_count` subcores together
    (e.g., SM90 4-warp WGMMA); per-subcore jobs acquire their own subcore server.
    Scheduled intervals per server are strictly non-overlapping, guaranteeing physical
    utilization <= 100% while excess arrivals wait in the queue.
    """
    ordered = sorted(range(len(jobs)), key=lambda i: (jobs[i][0], jobs[i][1], -1 if jobs[i][2] is None else jobs[i][2]))
    server_free = [0.0] * max(1, subcore_count)
    results: list[QueuedJobResult] = []
    for job_index in ordered:
        arrive, service, sc = jobs[job_index]
        if service <= 0.0:
            continue
        elif sc is None:
            ready = max(server_free)
            exec_start = arrive if arrive >= ready else ready
            exec_end = exec_start + service
            for idx in range(len(server_free)):
                server_free[idx] = exec_end
            results.append(QueuedJobResult(arrive, exec_start, exec_end, exec_start - arrive, None, job_index))
        else:
            ready = server_free[sc]
            exec_start = arrive if arrive >= ready else ready
            exec_end = exec_start + service
            server_free[sc] = exec_end
            results.append(QueuedJobResult(arrive, exec_start, exec_end, exec_start - arrive, sc, job_index))
    return results


def fifo_peak_queue_depths(
    scheduled: Sequence[QueuedJobResult],
    bucket_rel_starts: Sequence[float],
    bucket_rel_ends: Sequence[float],
) -> tuple[tuple[int, ...], int]:
    """Compute per-bucket peak in-flight queue depth and overall max depth via sweep-line."""
    events: list[tuple[float, int]] = []
    for job in scheduled:
        events.append((job.arrive_rel_ns, 1))
        events.append((job.exec_end_rel_ns, -1))
    # Process exits (-1) before arrivals (+1) at equal timestamps so handoffs never double-count.
    events.sort(key=lambda item: (item[0], item[1]))
    num_buckets = len(bucket_rel_starts)
    depths: list[int] = [0] * num_buckets
    cur = 0
    overall_max = 0
    ev_idx = 0
    n_events = len(events)
    for b in range(num_buckets):
        b_lo = bucket_rel_starts[b]
        b_hi = bucket_rel_ends[b]
        while ev_idx < n_events and events[ev_idx][0] <= b_lo:
            cur += events[ev_idx][1]
            if cur > overall_max:
                overall_max = cur
            else:
                pass
            ev_idx += 1
        peak = cur
        while ev_idx < n_events and events[ev_idx][0] < b_hi:
            cur += events[ev_idx][1]
            if cur > peak:
                peak = cur
            else:
                pass
            if cur > overall_max:
                overall_max = cur
            else:
                pass
            ev_idx += 1
        depths[b] = peak
    while ev_idx < n_events:
        cur += events[ev_idx][1]
        if cur > overall_max:
            overall_max = cur
        else:
            pass
        ev_idx += 1
    return tuple(depths), overall_max


@dataclass(frozen=True)
class SmPressureSeries:
    """Bucketed hardware resource pressure time series for one physical core (SM)."""

    core_id: int
    subcore_mapping: str
    aggregation_status: str
    bucket_ns: int
    window_end_ns: int
    timestamps_ns: tuple[int, ...]
    subcore_avg_pct: Mapping[str, tuple[int, ...]]
    subcore_max_pct: Mapping[str, tuple[int, ...]]
    subcore_per_partition_pct: Mapping[str, tuple[tuple[int, ...], ...]]
    subcore_max_imbalance: Mapping[str, float | None]
    shared_metrics: Mapping[str, tuple[str, tuple[int, ...]]]


def percentile_int(sorted_vals: Sequence[int], frac: float) -> int:
    if not sorted_vals:
        return 0
    else:
        idx = min(len(sorted_vals) - 1, max(0, int(len(sorted_vals) * frac)))
        return sorted_vals[idx]


Dimensions = tuple[int, int, int]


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
        else:
            shape = dims[0], dims[1], dims[2]
        if selected is not None and selected != shape:
            raise ValueError(f'{source} cluster {selected} conflicts with {name} cluster {shape}')
        elif selected is None or precedence.index(name) < precedence.index(source):
            selected, source = shape, name
        else:
            continue
    if selected and grid and any(n % c for n, c in zip(grid, selected)):
        raise ValueError(f'grid {grid} is not divisible by {source} cluster {selected}')
    else:
        return selected, source


@dataclass
class CtaWindow:
    entry_ns: int
    exit_ns: int
    sm: int
    observed_warps: int
    clean_events: bool


def cluster_location(cta: Dimensions, cluster: Dimensions) -> tuple[Dimensions, int]:
    x, y, z = cta
    cx, cy, cz = cluster
    return (x // cx, y // cy, z // cz), x % cx + cx * (y % cy + cy * (z % cz))


def cluster_statistics(samples: Sequence[int]) -> dict[str, int | None]:
    ordered = sorted(samples)
    return {label: percentile_int(ordered, fraction) if ordered else None
            for label, fraction in (('p50', 0.50), ('p95', 0.95), ('max', 1.0))}


def summarize_clusters(cluster: Dimensions, grid: Dimensions | None, windows: Mapping[Dimensions, CtaWindow],
                       warps_per_cta: int, spans: Sequence[MeasuredSpan]) -> dict[str, object]:
    size = math.prod(cluster)
    members: dict[Dimensions, dict[int, Dimensions]] = defaultdict(dict)
    for cta in windows:
        cid, rank = cluster_location(cta, cluster)
        members[cid][rank] = cta
    # A site's role is the set of local warps that executed that same site pair.
    visits: dict[Dimensions, dict[str, dict[int, list[MeasuredSpan]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)))
    for span in spans:
        if span.profile_key is None:
            continue
        else:
            visits[span.cta][span.profile_key][span.warp_in_cta].append(span)

    starts: list[int] = []
    ends: list[int] = []
    overlaps: list[int] = []
    placement: list[dict[str, object]] = []
    placements: Counter[int] = Counter()
    worst: dict[str, object] = {}
    phase_skews: dict[str, list[int]] = defaultdict(list)
    unaligned: Counter[str] = Counter()
    phase_worst: dict[str, dict[str, object]] = {}
    worst_phase_ns: dict[str, int] = {}
    max_exit = -1
    for cid, ranks in sorted(members.items()):
        complete = len(ranks) == size and all(windows[c].observed_warps == warps_per_cta for c in ranks.values())
        if complete:
            lifetimes = [windows[ranks[r]] for r in range(size)]
            entries = [w.entry_ns for w in lifetimes]
            exits = [w.exit_ns for w in lifetimes]
            starts.append(max(entries) - min(entries))
            ends.append(max(exits) - min(exits))
            overlaps.append(max(0, min(exits) - max(entries)))
            sms = [w.sm for w in lifetimes]
            placement.append(dict(cluster_id=cid, sm_ids_by_rank=sms))
            placements[len(set(sms))] += 1
            if ends[-1] > max_exit:
                max_exit = ends[-1]
                worst = dict(cluster_id=cid, sm_ids_by_rank=sms, exit_skew_ns=max_exit)
            else:
                pass
        else:
            pass
        pairs = {pair for c in ranks.values() for pair in visits[c]}
        for site_pair in sorted(pairs):
            roles = [visits[c].get(site_pair, {}) for c in ranks.values()]
            participant_warps = sorted(set.union(*(set(role) for role in roles)))
            pair = f'{site_pair} [warps {",".join(map(str, participant_warps))}]'
            streams = [stream for role in roles for stream in role.values()]
            count = max(len(stream) for stream in streams)
            if (not complete or any(not windows[c].clean_events for c in ranks.values())
                    or any(role.keys() != roles[0].keys() for role in roles)
                    or any(s.ring_wrapped for stream in streams for s in stream)):
                unaligned[pair] += count
                continue
            elif count == 1:
                instance = [stream[0] for stream in streams]
                if len({s.payload for s in instance if s.has_payload}) > 1:
                    unaligned[pair] += 1
                    continue
                else:
                    instances = [instance]
            elif all(all(s.has_payload for s in stream) and len({s.payload for s in stream}) == len(stream)
                     for stream in streams):
                keyed = [{s.payload: s for s in stream} for stream in streams]
                common = set.intersection(*(set(group) for group in keyed))
                instances = [[group[key] for group in keyed] for key in sorted(common)]
                unaligned[pair] += len(set.union(*(set(group) for group in keyed)) - common)
            else:
                unaligned[pair] += count
                continue
            for instance in instances:
                # Latest participating warp gives the CTA phase end.
                cta_ends: dict[Dimensions, int] = {}
                for s in instance:
                    cta_ends[s.cta] = max(s.end_ns, cta_ends.get(s.cta, s.end_ns))
                last_rank = max(sorted(ranks), key=lambda r: cta_ends[ranks[r]])
                last_cta = ranks[last_rank]
                skew = cta_ends[last_cta] - min(cta_ends.values())
                phase_skews[pair].append(skew)
                if skew > worst_phase_ns.get(pair, -1):
                    worst_phase_ns[pair] = skew
                    phase_worst[pair] = dict(cluster_id=cid, rank=last_rank, cta=last_cta, sm=windows[last_cta].sm,
                                             name=instance[0].name, end_skew_ns=skew, payload=instance[0].payload)
                else:
                    continue
    total = math.prod(grid) // size if grid else len(members)
    return dict(complete_clusters=len(ends), partial_clusters=total - len(ends), observed_clusters=len(members),
                placement=placement, sms_per_cluster_histogram=dict(sorted(placements.items())),
                entry_skew_ns=cluster_statistics(starts),
                exit_skew_ns=cluster_statistics(ends), common_overlap_ns=cluster_statistics(overlaps), worst_cluster=worst,
                phase_skew={k: dict(matched=len(phase_skews[k]), unaligned=unaligned[k],
                                    end_skew_ns=cluster_statistics(phase_skews[k]), worst=phase_worst.get(k))
                            for k in sorted(phase_skews.keys() | unaligned.keys())})


def payloads_are_shared_iteration_keys(ordered: Mapping[int, Sequence[MeasuredSpan]]) -> bool:
    """Return True only when payloads are per-warp unique AND genuinely shared across warps."""
    if len(ordered) < 2:
        return False
    else:
        pass
    per_warp_sets: list[set[int]] = []
    for rows in ordered.values():
        seen = {r.payload for r in rows}
        if len(seen) != len(rows):
            return False
        else:
            per_warp_sets.append(seen)
    payload_warp_counts: dict[int, int] = defaultdict(int)
    for seen in per_warp_sets:
        for val in seen:
            payload_warp_counts[val] += 1
    shared_payloads = {val for val, cnt in payload_warp_counts.items() if cnt >= 2}
    if not shared_payloads:
        return False
    elif max(len(s) for s in per_warp_sets) == 1:
        # Single iteration: all warps sharing the same payload is valid (and matches temporal clustering).
        return len(shared_payloads) == 1
    else:
        # Multi-iteration: require at least half of each warp's payloads to appear in another warp.
        return all(len(s & shared_payloads) * 2 >= len(s) for s in per_warp_sets if s)


def align_group_iterations(
    members_by_warp: Mapping[int, Sequence[MeasuredSpan]],
) -> tuple[list[tuple[int | str, list[MeasuredSpan]]], str, int]:
    """Align dynamic executions of the same phase across warps in one WG.

    1. Uses payload ONLY when payloads are unique within each warp AND shared across warps.
    2. Otherwise aligns by temporal coherence (overlapping intervals or bounded inter-iter gap)
       so ring-shifted warps never pair iteration k with iteration k+1 as fake skew.
    """
    ordered: dict[int, list[MeasuredSpan]] = {
        warp: sorted(rows, key=lambda s: (s.start_ns, s.end_ns))
        for warp, rows in members_by_warp.items()
    }
    if payloads_are_shared_iteration_keys(ordered):
        by_payload: dict[int, list[MeasuredSpan]] = defaultdict(list)
        for rows in ordered.values():
            for row in rows:
                by_payload[row.payload].append(row)
        groups = [(key, by_payload[key]) for key in sorted(by_payload)]
        unaligned = sum(1 for _k, mems in groups if len(mems) < len(ordered))
        return groups, 'shared_payload', unaligned
    else:
        pass

    # Compute minimum intra-warp inter-iteration gap to bound non-overlapping skew grouping.
    gaps: list[int] = []
    for rows in ordered.values():
        for prev, nxt in zip(rows, rows[1:]):
            gap = nxt.start_ns - prev.end_ns
            if gap > 0:
                gaps.append(gap)
            else:
                continue
    max_join_gap = int(0.4 * min(gaps)) if gaps else None

    all_spans = sorted(
        (span for rows in ordered.values() for span in rows),
        key=lambda s: (s.start_ns, s.end_ns, s.warp_in_cta),
    )
    target_warps = len(ordered)
    closed_clusters: list[tuple[int, list[MeasuredSpan]]] = []
    # Active clusters: (cluster_id, cluster_max_end, warps_in_cluster, members).
    active_clusters: list[tuple[int, int, set[int], list[MeasuredSpan]]] = []
    next_cluster_id = 0
    for span in all_spans:
        still_active: list[tuple[int, int, set[int], list[MeasuredSpan]]] = []
        for item in active_clusters:
            cid, c_end, c_warps, c_members = item
            if len(c_warps) >= target_warps:
                closed_clusters.append((cid, c_members))
            elif max_join_gap is not None and span.start_ns > c_end and (span.start_ns - c_end) >= max_join_gap:
                closed_clusters.append((cid, c_members))
            else:
                still_active.append(item)
        active_clusters = still_active

        best_idx: int | None = None
        for idx in range(len(active_clusters) - 1, -1, -1):
            _cid, cluster_max_end, warps_in_cluster, _members = active_clusters[idx]
            if span.warp_in_cta in warps_in_cluster:
                continue
            elif span.start_ns <= cluster_max_end:
                best_idx = idx
                break
            elif max_join_gap is not None and (span.start_ns - cluster_max_end) < max_join_gap:
                best_idx = idx
                break
            elif max_join_gap is None:
                best_idx = idx
                break
            else:
                continue
        if best_idx is not None:
            cid, c_end, c_warps, c_members = active_clusters[best_idx]
            c_warps.add(span.warp_in_cta)
            c_members.append(span)
            active_clusters[best_idx] = (cid, max(c_end, span.end_ns), c_warps, c_members)
        else:
            active_clusters.append((next_cluster_id, span.end_ns, {span.warp_in_cta}, [span]))
            next_cluster_id += 1

    all_clusters = closed_clusters + [(cid, members) for cid, _end, _warps, members in active_clusters]
    all_clusters.sort(key=lambda item: item[0])
    groups_out: list[tuple[int | str, list[MeasuredSpan]]] = [
        (cid, members) for cid, members in all_clusters
    ]
    unaligned_count = sum(1 for _idx, members in groups_out if len(members) < target_warps)
    mode = 'temporal_exact' if unaligned_count == 0 else 'temporal_partial'
    return groups_out, mode, unaligned_count


def compute_wg_phase_skew(
    spans: Sequence[MeasuredSpan],
    *,
    clock_mhz: float,
    group_size: int = 4,
    top_k: int = 10,
) -> dict[str, object]:
    """Compute measured intra-warpgroup phase end/start skew without SMSP assumptions."""
    if group_size <= 1:
        raise ValueError(f'group_size must be >= 2, got {group_size}')
    else:
        pass

    by_wg_phase: dict[tuple[int, tuple[int, int, int], int, str], dict[int, list[MeasuredSpan]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for span in spans:
        wg_id = span.warp_in_cta // group_size
        by_wg_phase[(span.core_id, span.cta, wg_id, span.name)][span.warp_in_cta].append(span)

    per_phase_end_skews: dict[str, list[int]] = defaultdict(list)
    per_phase_start_skews: dict[str, list[int]] = defaultdict(list)
    per_phase_full_groups: dict[str, int] = defaultdict(int)
    per_phase_unaligned: dict[str, int] = defaultdict(int)
    per_phase_wrapped_groups: dict[str, int] = defaultdict(int)
    per_phase_align_modes: dict[str, set[str]] = defaultdict(set)
    stragglers: list[dict[str, object]] = []

    for (sm_id, cta, wg_id, phase_name), warp_map in by_wg_phase.items():
        if len(warp_map) < 2:
            continue
        else:
            aligned, align_mode, unaligned = align_group_iterations(warp_map)
        per_phase_align_modes[phase_name].add(align_mode)
        per_phase_unaligned[phase_name] += unaligned
        for iter_key, members in aligned:
            if len(members) < 2:
                continue
            else:
                min_start = min(m.start_ns for m in members)
                max_start = max(m.start_ns for m in members)
                min_end = min(m.end_ns for m in members)
                max_end = max(m.end_ns for m in members)
                end_skew_ns = max_end - min_end
                start_skew_ns = max_start - min_start
                any_wrapped = any(m.ring_wrapped for m in members)
                straggler = max(members, key=lambda m: (m.end_ns, m.warp_in_cta))
                per_phase_end_skews[phase_name].append(end_skew_ns)
                per_phase_start_skews[phase_name].append(start_skew_ns)
                if len(members) == group_size:
                    per_phase_full_groups[phase_name] += 1
                else:
                    pass
                if any_wrapped:
                    per_phase_wrapped_groups[phase_name] += 1
                else:
                    pass
                stragglers.append({
                    'phase': phase_name,
                    'sm_id': sm_id,
                    'cta_id': list(cta),
                    'wg_id': wg_id,
                    'iter_key': iter_key,
                    'participants': len(members),
                    'straggler_warp': straggler.warp_in_cta,
                    'end_skew_ns': end_skew_ns,
                    'end_skew_cycles': int(round(end_skew_ns * clock_mhz / 1000.0)),
                    'start_skew_ns': start_skew_ns,
                    'min_end_ns': min_end,
                    'max_end_ns': max_end,
                    'ring_wrapped': any_wrapped,
                })

    phases_out: dict[str, dict[str, object]] = {}
    for phase_name in sorted(per_phase_end_skews):
        ends = sorted(per_phase_end_skews[phase_name])
        starts = sorted(per_phase_start_skews[phase_name])
        p50_end = ends[len(ends) // 2]
        p95_end = percentile_int(ends, 0.95)
        phases_out[phase_name] = {
            'evidence': 'measured',
            'group_size': group_size,
            'group_count': len(ends),
            'full_group_count': per_phase_full_groups[phase_name],
            'unaligned_instances': per_phase_unaligned[phase_name],
            'ring_wrapped_groups': per_phase_wrapped_groups[phase_name],
            'alignment': sorted(per_phase_align_modes[phase_name]),
            'p50_end_skew_ns': p50_end,
            'p50_end_skew_cycles': int(round(p50_end * clock_mhz / 1000.0)),
            'p95_end_skew_ns': p95_end,
            'max_end_skew_ns': ends[-1],
            'max_end_skew_cycles': int(round(ends[-1] * clock_mhz / 1000.0)),
            'p50_start_skew_ns': starts[len(starts) // 2],
            'max_start_skew_ns': starts[-1],
        }

    stragglers.sort(
        key=lambda row: (int(cast(int, row['end_skew_ns'])), int(cast(int, row['max_end_ns']))),
        reverse=True,
    )
    return {
        'evidence': 'measured',
        'group_size': group_size,
        'phases': phases_out,
        'top_stragglers': stragglers[:top_k],
    }


def max_concurrent_ctas_from_spans(spans: Sequence[MeasuredSpan | MeasuredTransition]) -> int:
    envelopes: dict[tuple[int, int, int], tuple[int, int]] = {}
    for span in spans:
        prev = envelopes.get(span.cta)
        if prev is None:
            envelopes[span.cta] = (span.start_ns, span.end_ns)
        else:
            envelopes[span.cta] = (min(prev[0], span.start_ns), max(prev[1], span.end_ns))
    events: list[tuple[int, int]] = []
    for start_ns, end_ns in envelopes.values():
        events.append((start_ns, 1))
        events.append((max(start_ns, end_ns), -1))
    # Process exits (-1) before entries (+1) at equal timestamps so back-to-back CTAs don't falsely overlap.
    events.sort(key=lambda item: (item[0], item[1]))
    active = peak = 0
    for _ts, delta in events:
        active += delta
        if active > peak:
            peak = active
        else:
            continue
    return peak


def resolve_subcore_mapping(
    spans: Sequence[MeasuredSpan | MeasuredTransition],
    spec: MachineSpec,
    max_concurrent_ctas: int,
) -> tuple[str, dict[tuple[tuple[int, int, int], int], int] | None]:
    has_hw_slots = bool(spans) and all(s.entry_hw_warp_id is not None for s in spans)
    if has_hw_slots and spec.subcore_slot_rule == 'mod4':
        mapping = {
            (s.cta, s.warp_in_cta): int(s.entry_hw_warp_id) % spec.subcore_count
            for s in spans
            if s.entry_hw_warp_id is not None
        }
        return 'verified_hw_slot', mapping
    elif max_concurrent_ctas <= 1:
        mapping = {(s.cta, s.warp_in_cta): s.warp_in_cta % spec.subcore_count for s in spans}
        return 'assumed_mod4_single_cta', mapping
    else:
        return 'unmapped_multi_cta', None


def resolve_span_profile(
    span: MeasuredSpan,
    profiles: Mapping[str, SpanWorkProfile],
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
) -> SpanWorkProfile | None:
    """Resolve an unambiguous site-pair profile when available, falling back to name."""
    if profiles_by_site is not None and span.profile_key is not None and span.profile_key in profiles_by_site:
        return profiles_by_site[span.profile_key]
    else:
        return profiles.get(span.name)


def filter_exclusive_sm_spans(
    spans: Sequence[MeasuredSpan],
    profiles: Mapping[str, SpanWorkProfile],
    *,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
) -> tuple[list[MeasuredSpan], str, int, list[str]]:
    """Prevent nested or crossing instrumented PC ranges from double-counting SM totals.

    - If an inner PC range is strictly contained inside a temporally overlapping outer range
      on the same warp, drop the inner span from SM physical aggregation.
    - If a phase has 'ambiguous_duplicate_name', exclude only that phase from SM totals
      and report it in skipped_ambiguous_phases so cleanly profiled phases still aggregate.
    - If two active profiled spans on the same warp partially cross in PC space (neither
      contains the other), fail closed with status 'ambiguous_crossing_pc_ranges'.
    """
    by_warp: dict[tuple[tuple[int, int, int], int], list[MeasuredSpan]] = defaultdict(list)
    for span in spans:
        by_warp[(span.cta, span.warp_in_cta)].append(span)

    kept: list[MeasuredSpan] = []
    nested_dropped = 0
    skipped_ambiguous: set[str] = set()
    for warp_spans in by_warp.values():
        ordered = sorted(warp_spans, key=lambda s: (s.start_ns, -(s.end_ns - s.start_ns), s.name))
        active: list[tuple[MeasuredSpan, SpanWorkProfile]] = []
        for cand in ordered:
            # Sweep-line retirement: spans ending at or before cand.start_ns can never overlap cand or later spans.
            if active:
                next_active: list[tuple[MeasuredSpan, SpanWorkProfile]] = []
                for ex_span, ex_prof in active:
                    if ex_span.end_ns <= cand.start_ns:
                        kept.append(ex_span)
                    else:
                        next_active.append((ex_span, ex_prof))
                active = next_active
            else:
                pass
            c_prof = resolve_span_profile(cand, profiles, profiles_by_site)
            if c_prof is None or c_prof.confidence == 'empty':
                kept.append(cand)
                continue
            elif c_prof.confidence == 'ambiguous_duplicate_name':
                skipped_ambiguous.add(cand.name)
                continue
            else:
                pass
            drop_cand = False
            replace_indices: list[int] = []
            for idx, (existing, e_prof) in enumerate(active):
                time_overlap = cand.start_ns < existing.end_ns and existing.start_ns < cand.end_ns
                pc_overlap = max(c_prof.start_pc, e_prof.start_pc) < min(c_prof.end_pc, e_prof.end_pc)
                if not (time_overlap and pc_overlap):
                    continue
                elif e_prof.start_pc <= c_prof.start_pc and c_prof.end_pc <= e_prof.end_pc:
                    drop_cand = True
                    nested_dropped += 1
                    break
                elif c_prof.start_pc <= e_prof.start_pc and e_prof.end_pc <= c_prof.end_pc:
                    replace_indices.append(idx)
                else:
                    return [], 'ambiguous_crossing_pc_ranges', nested_dropped, sorted(skipped_ambiguous)
            if drop_cand:
                continue
            else:
                for idx in reversed(replace_indices):
                    active.pop(idx)
                    nested_dropped += 1
                active.append((cand, c_prof))
        for ex_span, _ex_prof in active:
            kept.append(ex_span)
    status = 'partial_ambiguous_phases_excluded' if skipped_ambiguous else 'ok'
    return kept, status, nested_dropped, sorted(skipped_ambiguous)


@dataclass(frozen=True)
class CollectiveSpan:
    cta: tuple[int, int, int]
    wg_id: int
    start_ns: int
    ready_ns: int
    end_ns: int
    members: tuple[MeasuredSpan, ...]
    profile: SpanWorkProfile


def deduplicate_collective_spans(
    spans: Sequence[MeasuredSpan],
    profiles: Mapping[str, SpanWorkProfile],
    *,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
) -> tuple[list[CollectiveSpan], int]:
    """Deduplicate warpgroup collective executions so N warps bill 1 logical operation."""
    grouped: dict[tuple[tuple[int, int, int], int, str], dict[int, list[MeasuredSpan]]] = defaultdict(
        lambda: defaultdict(list)
    )
    group_profiles: dict[tuple[tuple[int, int, int], int, str], SpanWorkProfile] = {}
    for span in spans:
        profile = resolve_span_profile(span, profiles, profiles_by_site)
        if profile is None or not profile.collective_work or profile.collective_size <= 1:
            continue
        else:
            wg_id = span.warp_in_cta // profile.collective_size
            group_label = (
                f'{span.name}@{span.profile_key}'
                if profiles_by_site is not None and span.profile_key is not None and span.profile_key in profiles_by_site
                else span.name
            )
            gkey = (span.cta, wg_id, group_label)
            grouped[gkey][span.warp_in_cta].append(span)
            group_profiles[gkey] = profile

    logical_ops: list[CollectiveSpan] = []
    partial_groups = 0
    for gkey, warp_map in grouped.items():
        profile = group_profiles[gkey]
        aligned, _, _ = align_group_iterations(warp_map)
        for _iter_key, members in aligned:
            partial_groups += int(len(members) < profile.collective_size)
            logical_ops.append(CollectiveSpan(
                gkey[0], gkey[1],
                min(m.start_ns for m in members),
                max(m.start_ns for m in members),
                max(m.end_ns for m in members),
                tuple(members), profile,
            ))
    return logical_ops, partial_groups


class UnitWorkBreakdown(TypedDict):
    user_work: float
    gap_mandatory_work: float
    gap_predicated_work: float


class TransitionCoverage(TypedDict):
    static_direct_pairs: int
    observed_distinct_pairs: int
    observed_visits: int
    unattributed_visits: int
    zero_work_visits: int
    empty_edge_visits: int
    optional_branch_visits: int
    cyclic_visits: int
    deferred_collective_pcs: list[int]
    deferred_collective_visits: int
    skipped_warps: dict[str, int]
    work_breakdown: dict[str, UnitWorkBreakdown]


@dataclass
class GapAttribution:
    """Launch-wide read basis and direct gap visits shared by summary and timeline consumers."""

    by_sm: dict[int, list[MeasuredTransition]]
    transitions: dict[str, TransitionProfile]
    names: dict[str, SpanWorkProfile]
    sites: dict[str, SpanWorkProfile]
    exclusive: dict[int, tuple[list[MeasuredSpan], str, int, list[str]]]
    coverage: TransitionCoverage

    @classmethod
    def prepare(
        cls, by_sm: Mapping[int, Sequence[MeasuredSpan]], profiles: Mapping[str, SpanWorkProfile],
        profiles_by_site: Mapping[str, SpanWorkProfile] | None, visits: Sequence[MeasuredTransition],
        transition_profiles: Mapping[str, TransitionProfile], skipped_warps: Mapping[str, int] | None = None,
    ) -> GapAttribution:
        groups: dict[int, list[MeasuredTransition]] = defaultdict(list)
        counts: Counter[str] = Counter()
        for visit in visits:
            counts[visit.key] += 1
            if visit.key in transition_profiles:
                groups[visit.core_id].append(visit)
            else:
                continue
        exclusive = {sm: filter_exclusive_sm_spans(spans, profiles, profiles_by_site=profiles_by_site)
                     for sm, spans in by_sm.items()}
        observed = {(span.name, span.profile_key) for kept, _, _, _ in exclusive.values() for span in kept}
        names: dict[str, SpanWorkProfile] = {}
        sites: dict[str, SpanWorkProfile] = {}
        for name, key in observed:
            if profiles_by_site is not None and key is not None and key in profiles_by_site:
                sites[key] = profiles_by_site[key]
            elif name in profiles:
                names[name] = profiles[name]
            else:
                continue
        gaps = {key: transition_profiles[key] for key in counts if key in transition_profiles}
        has_budget = any(op.kind == 'expect_tx' and op.logical_bytes
                         for profile in chain(names.values(), sites.values(), gaps.values()) for op in profile.tma_ops)
        select_profiled_read_basis(names, has_budget=has_budget)
        select_profiled_read_basis(sites, has_budget=has_budget)
        gaps = {key: replace(p, tma_ops=tuple(op.with_read_basis(has_budget) for op in p.tma_ops))
                for key, p in gaps.items()}
        mandatory: dict[str, float] = defaultdict(float)
        predicated: dict[str, float] = defaultdict(float)
        for key, gap in gaps.items():
            for unit, work in gap.unit_work.items():
                mandatory[unit] += counts[key] * work
            for unit, work in gap.predicated_unit_work.items():
                predicated[unit] += counts[key] * work
        coverage: TransitionCoverage = {
            'static_direct_pairs': len(transition_profiles), 'observed_distinct_pairs': len(counts),
            'observed_visits': len(visits), 'unattributed_visits': sum(n for k, n in counts.items() if k not in gaps),
            'zero_work_visits': sum(counts[k] for k, p in gaps.items()
                                   if not (p.unit_work or p.predicated_unit_work or p.memory_bytes or p.tma_ops)),
            'empty_edge_visits': sum(counts[k] for k, p in gaps.items()
                                     if p.mandatory_instruction_count + p.optional_instruction_count == 0),
            'optional_branch_visits': sum(counts[k] for k, p in gaps.items() if p.optional_instruction_count),
            'cyclic_visits': sum(counts[k] for k, p in gaps.items() if p.has_cycle),
            'deferred_collective_pcs': sorted({pc for p in gaps.values() for pc in p.collective_pcs}),
            'deferred_collective_visits': sum(counts[k] * len(p.collective_pcs) for k, p in gaps.items()),
            'skipped_warps': dict(skipped_warps or {}),
            'work_breakdown': {u: {'user_work': 0.0, 'gap_mandatory_work': mandatory[u],
                                   'gap_predicated_work': predicated[u]} for u in sorted(mandatory.keys() | predicated.keys())},
        }
        return cls(groups, gaps, names, sites, exclusive, coverage)


def hardware_work_visits(
    spans: Sequence[MeasuredSpan], profiles: Mapping[str, SpanWorkProfile],
    profiles_by_site: Mapping[str, SpanWorkProfile] | None, core_id: int, gaps: GapAttribution | None,
) -> Iterator[tuple[MeasuredSpan | MeasuredTransition, SpanWorkProfile | TransitionProfile | None]]:
    if gaps is not None:
        profiles, profiles_by_site = gaps.names, gaps.sites
        for visit in gaps.by_sm.get(core_id, ()):
            yield visit, gaps.transitions[visit.key]
    else:
        pass
    for span in spans:
        yield span, resolve_span_profile(span, profiles, profiles_by_site)


def summarize_sm_pressure(
    core_id: int,
    spans: Sequence[MeasuredSpan],
    profiles: Mapping[str, SpanWorkProfile],
    spec: MachineSpec,
    *,
    clock_mhz: float,
    cta_filtered: bool = False,
    unfiltered_max_concurrent_ctas: int | None = None,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
    block_is_1d: bool = True,
    gap_attribution: GapAttribution | None = None,
) -> dict[str, object]:
    """Compute per-SMSP and SM-shared service demand & capacity pressure for one physical SM."""
    timed: Sequence[MeasuredSpan | MeasuredTransition] = spans
    gap_visits = gap_attribution.by_sm.get(core_id, ()) if gap_attribution is not None else ()
    if gap_visits:
        timed = [*spans, *gap_visits]
    else:
        pass
    if not timed:
        return {
            'sm_id': core_id,
            'window_ns': 0,
            'window_cycles': 0.0,
            'active_ctas': 0,
            'max_concurrent_ctas': 0,
            'subcore_mapping': 'empty',
            'aggregation_status': 'empty',
            'units': {},
            'memory_tiers': {},
        }
    else:
        pass

    min_ts = min(s.start_ns for s in timed)
    max_ts = max(s.end_ns for s in timed)
    window_ns = max(1, max_ts - min_ts)
    window_cycles = max(1.0, window_ns * clock_mhz / 1000.0)
    unique_ctas = {s.cta for s in timed}
    span_conc = max_concurrent_ctas_from_spans(timed)
    max_conc = max(span_conc, unfiltered_max_concurrent_ctas) if unfiltered_max_concurrent_ctas is not None else span_conc
    mapping_mode, subcore_map = resolve_subcore_mapping(timed, spec, max_conc)

    unique_warps = {(s.cta, s.warp_in_cta) for s in timed}
    if subcore_map is not None:
        subcore_warps = [0] * spec.subcore_count
        for key in unique_warps:
            subcore_warps[subcore_map[key]] += 1
    else:
        subcore_warps = []

    exclusive_spans, agg_status, nested_dedup, skipped_ambig = (
        gap_attribution.exclusive.get(core_id, ([], 'ok', 0, [])) if gap_attribution is not None else
        filter_exclusive_sm_spans(spans, profiles, profiles_by_site=profiles_by_site)
    )
    if agg_status == 'ambiguous_crossing_pc_ranges' and not gap_visits:
        return {
            'sm_id': core_id,
            'window_start_ns': min_ts,
            'window_end_ns': max_ts,
            'window_ns': window_ns,
            'window_cycles': round(window_cycles, 2),
            'active_ctas': len(unique_ctas),
            'max_concurrent_ctas': max_conc,
            'active_warps': len(unique_warps),
            'subcore_mapping': mapping_mode,
            'subcore_active_warps': subcore_warps if subcore_map is not None else None,
            'cta_filtered_demand_only': cta_filtered,
            'aggregation_status': agg_status,
            'skipped_ambiguous_phases': skipped_ambig,
            'nested_ranges_deduplicated': nested_dedup,
            'units': {},
            'memory_tiers': {},
        }
    else:
        pass

    subcore_work: list[dict[str, float]] = [defaultdict(float) for _ in range(spec.subcore_count)]
    sm_total_work: dict[str, float] = defaultdict(float)
    sm_mem_bytes: dict[str, float] = defaultdict(float)
    fifo_jobs: dict[str, list[tuple[float, float, int | None]]] = defaultdict(list)
    pending_issues: dict[tuple[tuple[int, int, int], int, str], MeasuredSpan] = {}
    wait_ends: dict[tuple[MeasuredSpan, str], int] = {}
    bound_by_job: dict[tuple[str, int], int] = {}
    unprofiled_spans = 0

    work_visits = hardware_work_visits(exclusive_spans, profiles, profiles_by_site, core_id, gap_attribution)
    for span, profile in sorted(work_visits, key=lambda item: item[0].start_ns):
        if profile is None:
            unprofiled_spans += 1
            continue
        else:
            pass
        # Match in each warp's program order. A new issue supersedes the previous
        # one even if other warps of the same WG have yet to reach its marker.
        if isinstance(profile, SpanWorkProfile) and isinstance(span, MeasuredSpan):
            for unit_name in profile.collective_work:
                pending_issues[span.cta, span.warp_in_cta, unit_name] = span
            for unit_name, completion in profile.collective_completion.items():
                if completion != 'drained' or unit_name in profile.collective_work:
                    continue
                else:
                    key = (span.cta, span.warp_in_cta, unit_name)
                issue = pending_issues.get(key)
                if issue is None or issue.end_ns > span.start_ns:
                    continue
                else:
                    wait_ends[issue, unit_name] = span.end_ns
                    del pending_issues[key]
        elif isinstance(profile, TransitionProfile) and profile.collective_pcs:
            pending_issues.pop((span.cta, span.warp_in_cta, 'tensor_core'), None)
        else:
            pass
        sc = subcore_map[(span.cta, span.warp_in_cta)] if subcore_map is not None else None
        for unit_name, work in profile.observed_unit_work.items():
            sm_total_work[unit_name] += work
            if unit_name in spec.units:
                unit = spec.units[unit_name]
                if sc is not None and unit.scope == 'subcore':
                    subcore_work[sc][unit_name] += work
                else:
                    pass
                if unit.execution_model == 'queued_fifo' and work > 0.0:
                    eff_subcores = 1 if (sc is not None or unit.scope != 'subcore') else spec.subcore_count
                    svc_ns = spec.service_cycles(unit_name, work, collective_subcores=eff_subcores) * 1000.0 / clock_mhz
                    fifo_jobs[unit_name].append((float(span.start_ns - min_ts), svc_ns, sc if unit.scope == 'subcore' else None))
                else:
                    pass
            else:
                continue
        for tier_name, nbytes in profile.observed_memory_bytes_for_warp(span.warp_in_cta, block_is_1d=block_is_1d).items():
            sm_mem_bytes[tier_name] += float(nbytes)

    logical_collectives, partial_collective_groups = deduplicate_collective_spans(
        exclusive_spans, profiles, profiles_by_site=profiles_by_site,
    )
    for collective in logical_collectives:
        profile = collective.profile
        for unit_name, work in profile.collective_work.items():
            sm_total_work[unit_name] += work
            if unit_name in spec.units:
                unit = spec.units[unit_name]
                if unit.scope == 'subcore':
                    share = work / float(spec.subcore_count)
                    for sc_idx in range(spec.subcore_count):
                        subcore_work[sc_idx][unit_name] += share
                else:
                    pass
                if unit.execution_model == 'queued_fifo' and work > 0.0:
                    svc_ns = (
                        spec.service_cycles(unit_name, work, collective_subcores=spec.subcore_count)
                        * 1000.0
                        / clock_mhz
                    )
                    job_index = len(fifo_jobs[unit_name])
                    fifo_jobs[unit_name].append((float(collective.ready_ns - min_ts), svc_ns, None))
                    completion = profile.collective_completion.get(unit_name)
                    if len(collective.members) != profile.collective_size:
                        continue
                    elif profile.confidence in ('exact_bb', 'predicated') or completion == 'drained':
                        bound_by_job[unit_name, job_index] = collective.end_ns - min_ts
                    elif completion == 'committed' and all((member, unit_name) in wait_ends for member in collective.members):
                        bound_by_job[unit_name, job_index] = max(
                            wait_ends[member, unit_name] for member in collective.members
                        ) - min_ts
                    else:
                        continue
                else:
                    pass
            else:
                continue

    units_out: dict[str, dict[str, object]] = {}
    for unit_name, unit in spec.units.items():
        total_w = sm_total_work.get(unit_name, 0.0)
        if total_w <= 0.0:
            continue
        else:
            pass
        queue_summary: dict[str, object] | None = None
        if unit.execution_model == 'queued_fifo' and fifo_jobs.get(unit_name):
            scheduled = schedule_fifo_unit_jobs(fifo_jobs[unit_name], spec.subcore_count)
            if scheduled:
                waits = sorted(job.queue_wait_ns for job in scheduled)
                _depths, max_qdepth = fifo_peak_queue_depths(scheduled, (0.0,), (float(window_ns),))
                overruns = [
                    job.exec_end_rel_ns - bound for job in scheduled
                    if (bound := bound_by_job.get((unit_name, job.job_index))) is not None
                    and job.exec_end_rel_ns > bound + 50.0
                ]
                queue_summary = {
                    'timing_model': 'fifo_service_estimate',
                    'completion_contradictions': len(overruns),
                    'max_contradiction_ns': round(max(overruns, default=0.0), 1),
                    'job_count': len(scheduled),
                    'queued_jobs': sum(1 for w in waits if w > 0.5),
                    'p50_wait_ns': round(waits[len(waits) // 2], 1),
                    'p95_wait_ns': round(waits[min(len(waits) - 1, int(len(waits) * 0.95))], 1),
                    'max_wait_ns': round(waits[-1], 1),
                    'max_queue_depth': max_qdepth,
                }
            else:
                pass
        else:
            pass
        if unit.scope == 'subcore':
            sm_service_cyc = total_w / (unit.rate_per_cycle * spec.subcore_count)
            avg_p = sm_service_cyc / window_cycles
            if subcore_map is not None:
                part_cyc = [subcore_work[i].get(unit_name, 0.0) / unit.rate_per_cycle for i in range(spec.subcore_count)]
                part_p = [c / window_cycles for c in part_cyc]
                max_p = max(part_p)
                imbalance: float | None = round(max_p / avg_p, 3) if avg_p > 0.0 else None
                subcore_vals: list[float] | None = [round(p, 4) for p in part_p]
                subcore_cyc_vals: list[float] | None = [round(c, 2) for c in part_cyc]
            else:
                max_p = avg_p
                imbalance = None
                subcore_vals = None
                subcore_cyc_vals = None
            entry_out: dict[str, object] = {
                'scope': 'subcore',
                'execution_model': unit.execution_model,
                'work_unit': unit.work_unit,
                'evidence': 'static_derived',
                'total_work': round(total_w, 2),
                'sm_avg_service_cycles': round(sm_service_cyc, 2),
                'avg_pressure': round(avg_p, 4),
                'max_pressure': round(max_p, 4) if subcore_map is not None else None,
                'imbalance_ratio': imbalance,
                'subcore_pressures': subcore_vals,
                'subcore_service_cycles': subcore_cyc_vals,
            }
            if queue_summary is not None:
                entry_out['queue_summary'] = queue_summary
            else:
                pass
            units_out[unit_name] = entry_out
        else:
            service_cyc = total_w / unit.rate_per_cycle
            core_entry: dict[str, object] = {
                'scope': 'core',
                'execution_model': unit.execution_model,
                'work_unit': unit.work_unit,
                'evidence': 'static_derived',
                'total_work': round(total_w, 2),
                'service_cycles': round(service_cyc, 2),
                'pressure': round(service_cyc / window_cycles, 4),
            }
            if queue_summary is not None:
                core_entry['queue_summary'] = queue_summary
            else:
                pass
            units_out[unit_name] = core_entry

    tiers_out: dict[str, dict[str, object]] = {}
    for tier_name, tier in spec.memory_tiers.items():
        nbytes = sm_mem_bytes.get(tier_name, 0.0)
        if nbytes <= 0.0:
            continue
        else:
            bw_bpc = tier.bytes_per_cycle_per_core(spec.core_count, clock_mhz)
            bw_cyc = nbytes / bw_bpc
            tiers_out[tier_name] = {
                'scope': tier.scope,
                'sharing_regime': tier.sharing_regime(),
                'traffic_basis': 'static_requested_bytes',
                'evidence': 'static_derived',
                'static_bytes': int(round(nbytes)),
                'bytes_per_cycle': round(nbytes / window_cycles, 3),
                'tier_bw_bytes_per_cycle': round(bw_bpc, 3),
                'bw_cycles': round(bw_cyc, 2),
                'pressure': round(bw_cyc / window_cycles, 4),
            }

    return {
        'sm_id': core_id,
        'window_start_ns': min_ts,
        'window_end_ns': max_ts,
        'window_ns': window_ns,
        'window_cycles': round(window_cycles, 2),
        'active_ctas': len(unique_ctas),
        'max_concurrent_ctas': max_conc,
        'active_warps': len(unique_warps),
        'subcore_mapping': mapping_mode,
        'subcore_active_warps': subcore_warps if subcore_map is not None else None,
        'cta_filtered_demand_only': cta_filtered,
        'aggregation_status': agg_status,
        'skipped_ambiguous_phases': skipped_ambig,
        'nested_ranges_deduplicated': nested_dedup,
        'logical_collective_ops': len(logical_collectives),
        'partial_collective_groups': partial_collective_groups,
        'unprofiled_spans': unprofiled_spans,
        'units': units_out,
        'memory_tiers': tiers_out,
    }


def round_conserving_counts(values: Sequence[float]) -> tuple[int, ...]:
    """Round fractional bucket counts while conserving total count via cumulative sum."""
    out: list[int] = []
    cum = 0.0
    prev_int = 0
    for val in values:
        cum += val
        cur_int = int(round(cum))
        out.append(max(0, cur_int - prev_int))
        prev_int = cur_int
    return tuple(out)


def compute_sm_pressure_series(
    core_id: int,
    spans: Sequence[MeasuredSpan],
    profiles: Mapping[str, SpanWorkProfile],
    spec: MachineSpec,
    *,
    clock_mhz: float,
    bucket_ns: int | None = None,
    max_buckets: int = 240,
    unfiltered_max_concurrent_ctas: int | None = None,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
    block_is_1d: bool = True,
    transitions: Sequence[MeasuredTransition] = (),
    transition_profiles: Mapping[str, TransitionProfile] | None = None,
    gap_attribution: GapAttribution | None = None,
) -> SmPressureSeries:
    """Compute time-windowed SMSP avg/max and SM-shared pressure counters for Perfetto."""
    if gap_attribution is None and transition_profiles:
        gap_attribution = GapAttribution.prepare({core_id: spans}, profiles, profiles_by_site, transitions, transition_profiles)
    else:
        pass
    timed: Sequence[MeasuredSpan | MeasuredTransition] = spans
    gap_visits = gap_attribution.by_sm.get(core_id, ()) if gap_attribution is not None else ()
    if gap_visits:
        timed = [*spans, *gap_visits]
    else:
        pass
    if not timed:
        return SmPressureSeries(core_id, 'empty', 'empty', 1, 0, (), {}, {}, {}, {}, {})
    else:
        pass

    min_ts = min(s.start_ns for s in timed)
    max_ts = max(s.end_ns for s in timed)
    total_ns = max(1, max_ts - min_ts)
    if bucket_ns is None:
        durs = sorted(max(1, s.end_ns - s.start_ns) for s in timed)
        median_dur = durs[len(durs) // 2]
        raw_bucket = max(100, median_dur // 2, int(math.ceil(total_ns / max_buckets)))
        resolved_bucket = max(1, raw_bucket)
    else:
        resolved_bucket = max(1, bucket_ns)

    num_buckets = max(1, int(math.ceil(total_ns / resolved_bucket)))
    span_conc = max_concurrent_ctas_from_spans(timed)
    max_conc = max(span_conc, unfiltered_max_concurrent_ctas) if unfiltered_max_concurrent_ctas is not None else span_conc
    mapping_mode, subcore_map = resolve_subcore_mapping(timed, spec, max_conc)

    exclusive_spans, agg_status, _nested, _skipped_ambig = (
        gap_attribution.exclusive.get(core_id, ([], 'ok', 0, [])) if gap_attribution is not None else
        filter_exclusive_sm_spans(spans, profiles, profiles_by_site=profiles_by_site)
    )
    if agg_status == 'ambiguous_crossing_pc_ranges' and not gap_visits:
        return SmPressureSeries(core_id, mapping_mode, agg_status, resolved_bucket, max_ts, (), {}, {}, {}, {}, {})
    else:
        pass

    bucket_starts = [min_ts + b * resolved_bucket for b in range(num_buckets)]
    bucket_rel_starts = [float(b * resolved_bucket) for b in range(num_buckets)]
    bucket_rel_ends = [float(min(total_ns, (b + 1) * resolved_bucket)) for b in range(num_buckets)]
    bucket_durs_ns = [max(1.0, bucket_rel_ends[b] - bucket_rel_starts[b]) for b in range(num_buckets)]
    bucket_cycles = [
        max(1.0, bucket_durs_ns[b] * clock_mhz / 1000.0)
        for b in range(num_buckets)
    ]

    subcore_units = [name for name, unit in spec.units.items() if unit.scope == 'subcore']
    subcore_acc: dict[str, list[list[float]]] = {
        name: [[0.0] * num_buckets for _ in range(spec.subcore_count)] for name in subcore_units
    }
    sm_unit_acc: dict[str, list[float]] = {name: [0.0] * num_buckets for name in spec.units}
    mem_acc: dict[str, list[float]] = {name: [0.0] * num_buckets for name in spec.memory_tiers}
    fifo_jobs: dict[str, list[tuple[float, float, int | None]]] = defaultdict(list)

    def distribute_range(start_ns: int, end_ns: int) -> list[tuple[int, float]]:
        span_dur = end_ns - start_ns
        if span_dur <= 0:
            idx = min(num_buckets - 1, max(0, (start_ns - min_ts) // resolved_bucket))
            return [(idx, 1.0)]
        else:
            b0 = min(num_buckets - 1, max(0, (start_ns - min_ts) // resolved_bucket))
            b1 = min(num_buckets - 1, max(0, (end_ns - 1 - min_ts) // resolved_bucket))
            out: list[tuple[int, float]] = []
            for b in range(b0, b1 + 1):
                lo = max(start_ns, bucket_starts[b])
                hi = min(end_ns, min(max_ts, bucket_starts[b] + resolved_bucket))
                if hi > lo:
                    out.append((b, (hi - lo) / float(span_dur)))
                else:
                    continue
            return out

    def accumulate_rel_interval(target: list[float], rel_start: float, rel_end: float) -> None:
        if rel_end <= 0.0 or rel_start >= float(total_ns) or rel_end <= rel_start:
            return
        else:
            clamped_lo = max(0.0, rel_start)
            clamped_hi = min(float(total_ns), rel_end)
            b0 = min(num_buckets - 1, max(0, int(clamped_lo // resolved_bucket)))
            b1 = min(num_buckets - 1, max(0, int(math.ceil(clamped_hi / resolved_bucket)) - 1))
            for b in range(b0, b1 + 1):
                lo = max(clamped_lo, bucket_rel_starts[b])
                hi = min(clamped_hi, bucket_rel_ends[b])
                if hi > lo:
                    target[b] += hi - lo
                else:
                    continue

    for span, profile in hardware_work_visits(exclusive_spans, profiles, profiles_by_site, core_id, gap_attribution):
        if profile is None:
            continue
        else:
            weights = distribute_range(span.start_ns, span.end_ns)
            sc = subcore_map[(span.cta, span.warp_in_cta)] if subcore_map is not None else None
        for unit_name, work in profile.observed_unit_work.items():
            if unit_name not in spec.units:
                continue
            elif spec.units[unit_name].execution_model == 'queued_fifo':
                if work > 0.0:
                    eff_subcores = 1 if (sc is not None or spec.units[unit_name].scope != 'subcore') else spec.subcore_count
                    svc_ns = (
                        spec.service_cycles(unit_name, work, collective_subcores=eff_subcores) * 1000.0 / clock_mhz
                    )
                    fifo_jobs[unit_name].append((
                        float(span.start_ns - min_ts),
                        svc_ns,
                        sc if spec.units[unit_name].scope == 'subcore' else None,
                    ))
                else:
                    pass
                continue
            else:
                for b, frac in weights:
                    sm_unit_acc[unit_name][b] += work * frac
                    if sc is not None and spec.units[unit_name].scope == 'subcore':
                        subcore_acc[unit_name][sc][b] += work * frac
                    else:
                        pass
        for tier_name, nbytes in profile.observed_memory_bytes_for_warp(span.warp_in_cta, block_is_1d=block_is_1d).items():
            if tier_name in mem_acc:
                for b, frac in weights:
                    mem_acc[tier_name][b] += nbytes * frac
            else:
                continue

    logical_collectives, _partial = deduplicate_collective_spans(
        exclusive_spans, profiles, profiles_by_site=profiles_by_site,
    )
    for collective in logical_collectives:
        profile = collective.profile
        weights = distribute_range(collective.start_ns, collective.end_ns)
        for unit_name, work in profile.collective_work.items():
            if unit_name not in spec.units:
                continue
            elif spec.units[unit_name].execution_model == 'queued_fifo':
                if work > 0.0:
                    svc_ns = (
                        spec.service_cycles(unit_name, work, collective_subcores=spec.subcore_count)
                        * 1000.0
                        / clock_mhz
                    )
                    fifo_jobs[unit_name].append((float(collective.ready_ns - min_ts), svc_ns, None))
                else:
                    pass
                continue
            else:
                for b, frac in weights:
                    sm_unit_acc[unit_name][b] += work * frac
                    if spec.units[unit_name].scope == 'subcore':
                        share = (work * frac) / float(spec.subcore_count)
                        for sc_idx in range(spec.subcore_count):
                            subcore_acc[unit_name][sc_idx][b] += share
                    else:
                        pass

    timestamps = tuple(bucket_starts)
    avg_pct: dict[str, tuple[int, ...]] = {}
    max_pct: dict[str, tuple[int, ...]] = {}
    per_part_pct: dict[str, tuple[tuple[int, ...], ...]] = {}
    max_imbalance: dict[str, float | None] = {}
    shared_metrics: dict[str, tuple[str, tuple[int, ...]]] = {}

    for unit_name in subcore_units:
        unit = spec.units[unit_name]
        if unit.execution_model == 'queued_fifo':
            raw_jobs = fifo_jobs.get(unit_name, [])
            if not raw_jobs:
                continue
            else:
                scheduled = schedule_fifo_unit_jobs(raw_jobs, spec.subcore_count)
            active_ns_per_sc: list[list[float]] = [[0.0] * num_buckets for _ in range(spec.subcore_count)]
            for job in scheduled:
                if job.subcore is None:
                    for sc_idx in range(spec.subcore_count):
                        accumulate_rel_interval(active_ns_per_sc[sc_idx], job.exec_start_rel_ns, job.exec_end_rel_ns)
                else:
                    accumulate_rel_interval(active_ns_per_sc[job.subcore], job.exec_start_rel_ns, job.exec_end_rel_ns)
            avg_vals = tuple(
                min(
                    100,
                    int(round(
                        100.0
                        * (sum(active_ns_per_sc[sc][b] for sc in range(spec.subcore_count)) / float(spec.subcore_count))
                        / bucket_durs_ns[b]
                    )),
                )
                for b in range(num_buckets)
            )
            avg_pct[unit_name] = avg_vals
            if subcore_map is not None:
                part_series = tuple(
                    tuple(
                        min(100, int(round(100.0 * active_ns_per_sc[sc][b] / bucket_durs_ns[b])))
                        for b in range(num_buckets)
                    )
                    for sc in range(spec.subcore_count)
                )
                max_vals = tuple(max(part_series[sc][b] for sc in range(spec.subcore_count)) for b in range(num_buckets))
                ratios = [
                    max_vals[b] / float(avg_vals[b])
                    for b in range(num_buckets)
                    if avg_vals[b] >= 5
                ]
                max_pct[unit_name] = max_vals
                per_part_pct[unit_name] = part_series
                max_imbalance[unit_name] = round(max(ratios), 3) if ratios else None
            else:
                max_imbalance[unit_name] = None
            q_depths, _max_q = fifo_peak_queue_depths(scheduled, bucket_rel_starts, bucket_rel_ends)
            shared_metrics[f'{unit_name}_queue_depth'] = ('ops', q_depths)
            continue
        elif max(sm_unit_acc[unit_name], default=0.0) <= 0.0:
            continue
        else:
            pass
        avg_vals = tuple(
            min(
                100,
                int(round(100.0 * (sm_unit_acc[unit_name][b] / (unit.rate_per_cycle * spec.subcore_count)) / bucket_cycles[b])),
            )
            for b in range(num_buckets)
        )
        avg_pct[unit_name] = avg_vals
        if subcore_map is not None:
            part_series = tuple(
                tuple(
                    min(100, int(round(100.0 * (subcore_acc[unit_name][sc][b] / unit.rate_per_cycle) / bucket_cycles[b])))
                    for b in range(num_buckets)
                )
                for sc in range(spec.subcore_count)
            )
            max_vals = tuple(max(part_series[sc][b] for sc in range(spec.subcore_count)) for b in range(num_buckets))
            ratios = [
                max_vals[b] / float(avg_vals[b])
                for b in range(num_buckets)
                if avg_vals[b] >= 5
            ]
            max_pct[unit_name] = max_vals
            per_part_pct[unit_name] = part_series
            max_imbalance[unit_name] = round(max(ratios), 3) if ratios else None
        else:
            max_imbalance[unit_name] = None

    if 'tma' in sm_unit_acc and sum(sm_unit_acc['tma']) > 0.0:
        shared_metrics['tma_issues'] = ('count', round_conserving_counts(sm_unit_acc['tma']))
    else:
        pass
    for tier_name, series in mem_acc.items():
        if max(series, default=0.0) > 0.0:
            shared_metrics[f'{tier_name}_bw'] = (
                'B/cyc',
                tuple(int(round(series[b] / bucket_cycles[b])) for b in range(num_buckets)),
            )
        else:
            continue

    return SmPressureSeries(
        core_id=core_id,
        subcore_mapping=mapping_mode,
        aggregation_status=agg_status,
        bucket_ns=resolved_bucket,
        window_end_ns=max_ts,
        timestamps_ns=timestamps,
        subcore_avg_pct=avg_pct,
        subcore_max_pct=max_pct,
        subcore_per_partition_pct=per_part_pct,
        subcore_max_imbalance=max_imbalance,
        shared_metrics=shared_metrics,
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
