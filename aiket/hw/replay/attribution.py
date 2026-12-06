"""Exclusive span, warpgroup collective, and inter-site gap attribution."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from typing import TypedDict

from ..profiles import MeasuredSpan, MeasuredTransition, SpanWorkProfile, TransitionProfile, select_profiled_read_basis
from .placement import align_group_iterations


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
