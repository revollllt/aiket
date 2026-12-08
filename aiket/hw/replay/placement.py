"""Measured CTA placement, iteration alignment, and warpgroup and cluster skew."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from heapq import heappush, heapreplace
import math

from ..machine import MachineSpec
from ..profiles import MeasuredSpan, MeasuredTransition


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
    stragglers: list[tuple[tuple[int, int, int], str, int, Dimensions, int, int | str, int, int, int, int, bool]] = []
    seq = 0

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
                first = members[0]
            min_start = max_start = first.start_ns
            min_end = max_end = first.end_ns
            any_wrapped = first.ring_wrapped
            straggler_warp = first.warp_in_cta
            for member in members:
                start, end, warp = member.start_ns, member.end_ns, member.warp_in_cta
                if start < min_start:
                    min_start = start
                elif start > max_start:
                    max_start = start
                else:
                    pass
                if end < min_end:
                    min_end = end
                elif end > max_end or (end == max_end and warp > straggler_warp):
                    max_end, straggler_warp = end, warp
                else:
                    pass
                any_wrapped |= member.ring_wrapped
            end_skew_ns = max_end - min_end
            start_skew_ns = max_start - min_start
            if len(members) == group_size:
                per_phase_full_groups[phase_name] += 1
            else:
                pass
            if any_wrapped:
                per_phase_wrapped_groups[phase_name] += 1
            else:
                pass
            per_phase_end_skews[phase_name].append(end_skew_ns)
            per_phase_start_skews[phase_name].append(start_skew_ns)
            if top_k <= 0:
                continue
            else:
                key = end_skew_ns, max_end, -seq
            seq += 1
            if len(stragglers) < top_k or key > stragglers[0][0]:
                row = (key, phase_name, sm_id, cta, wg_id, iter_key, len(members),
                       straggler_warp, start_skew_ns, min_end, any_wrapped)
                if len(stragglers) < top_k:
                    heappush(stragglers, row)
                else:
                    heapreplace(stragglers, row)
            else:
                continue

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

    top_stragglers = [
        {
            'phase': phase_name, 'sm_id': sm_id, 'cta_id': list(cta), 'wg_id': wg_id,
            'iter_key': iter_key, 'participants': participants, 'straggler_warp': straggler_warp,
            'end_skew_ns': end_skew_ns, 'end_skew_cycles': int(round(end_skew_ns * clock_mhz / 1000.0)),
            'start_skew_ns': start_skew_ns, 'min_end_ns': min_end, 'max_end_ns': max_end,
            'ring_wrapped': any_wrapped,
        }
        for (end_skew_ns, max_end, _), phase_name, sm_id, cta, wg_id, iter_key, participants,
        straggler_warp, start_skew_ns, min_end, any_wrapped in sorted(stragglers, reverse=True)
    ]
    return {
        'evidence': 'measured',
        'group_size': group_size,
        'phases': phases_out,
        'top_stragglers': top_stragglers,
    }


def max_concurrent_ctas_from_spans(spans: Sequence[MeasuredSpan | MeasuredTransition]) -> int:
    envelopes: dict[tuple[int, int, int], tuple[int, int]] = {}
    for span in spans:
        prev = envelopes.get(span.cta)
        if prev is None:
            envelopes[span.cta] = (span.start_ns, span.end_ns)
        else:
            envelopes[span.cta] = (min(prev[0], span.start_ns), max(prev[1], span.end_ns))
    return peak_cta_concurrency(envelopes)


def peak_cta_concurrency(envelopes: Mapping[Dimensions, tuple[int, int]]) -> int:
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
