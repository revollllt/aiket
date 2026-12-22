"""Conditional WGMMA completion bounds, using only work and confirmed deadlines."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, cast

from .async_trace import Analysis, Plan, analyze_cta
from ..timeline.scan import StandaloneScan
from ..timeline.trace_format import Dimensions, Warp


class TensorLayout:
    """Resolve static group work once for all CTAs, including interior marks when present."""

    def __init__(self, plan: Plan, report: Mapping[str, object], sass: Mapping[str, object] | None) -> None:
        self.groups: dict[tuple[int, int], tuple[int, dict[int, int]]] = {}
        if report.get('arch') != 90:
            self.reason = 'Requires SM90 dense BF16 WGMMA.'
            return
        if not sass or sass.get('version') != 1:
            self.reason = 'Original SASS unavailable.'
            return
        from ..isa.wgmma import wgmma_wait, wgmma_work

        code = {int(pc): text for pc, text in cast(Mapping[str, str], sass['instructions']).items()}
        sites = cast(list[dict[str, int]], report['sites'])
        pcs = {site['site_id']: site['original_pc'] for site in sites}
        starts = [sid for sid, actions in plan.actions.items() if ('start', 0) in actions]
        commits = [sid for sid, actions in plan.actions.items() if ('commit', 0) in actions]
        for sid, actions in plan.actions.items():
            for kind, value in actions:
                if kind != 'wait':
                    continue
                keep = wgmma_wait(code, pcs[sid], pcs[value])
                if ('return', keep) not in plan.actions[value]:
                    self.reason = 'Wait binding disagrees with original SASS.'
                    return
        self.reason = ('Unsupported or ambiguous MMA sequence.' if starts else 'First MMA marker unavailable.')
        peak = 4096  # H100 dense BF16 FLOP per SM cycle
        for start in starts:
            for commit in commits:
                work = wgmma_work(code, pcs[start], pcs[commit])
                if not work:
                    continue
                # Remaining peak-equivalent cycles at each observed instruction boundary.
                suffix = {sid: sum(cost for pc, cost in work.items() if pc >= here) // peak
                          for sid, here in pcs.items() if here in work}
                self.groups[start, commit] = len(work), suffix


class Completion(NamedTuple):
    """Link to the existing visit and dependency, without copying any warp events."""
    visit: int
    edge: int
    operations: int
    work: int
    earliest: int
    earliest_ns: int
    latest: int
    latest_ns: int
    partial_cycle: int | None
    remaining: int | None
    maximum: int | None


@dataclass
class Group:
    visit: int
    edge: int
    operations: int
    work: int
    pieces: list[tuple[int, int]]
    deadline: int
    partial_cycle: int | None


def tensor_bounds(analysis: Analysis, records: Sequence[Warp], layout: TensorLayout,
                  scan: StandaloneScan) -> tuple[list[Completion], Counter[str]]:
    """An interval limits a possible service end. It does not measure time spent busy."""
    groups: list[Group] = []
    missing: Counter[str] = Counter()
    rows = {row.local: row.events for row in records}
    origin = int(analysis.origin)
    pending: dict[tuple[int, int], int] = {}
    for index, visit in enumerate(analysis.visits):
        if visit.keep is None:
            continue
        deadline = max(w.end.cycle for w in visit.waits)
        for members in visit.pending:
            pending.setdefault((members[0].warp, members[0].order), deadline)
        for edge, members in enumerate(visit.confirmed):
            if analysis.health:
                missing['Incomplete CTA or ambiguous clock.'] += 1
                continue
            starts = visit.first_mma[edge] if visit.first_mma else []
            binding = layout.groups.get((starts[0].site, members[0].site)) if starts else None
            if binding is None:
                missing[layout.reason] += 1
                continue
            count, suffix = binding
            demand = suffix[starts[0].site]
            release = min(p.cycle for p in starts)
            remaining = demand
            pieces = []
            # Only split at an interior MMA observed by all four members.
            interior = [[e for e in rows[a.warp][a.order + 1:b.order] if e.site_id in suffix]
                        for a, b in zip(starts, members, strict=True)]
            for stamps in zip(*interior):
                site = stamps[0].site_id
                if any(e.site_id != site for e in stamps) or suffix[site] >= remaining:
                    continue
                pieces.append((release, remaining - suffix[site]))
                release, remaining = min(e.clock for e in stamps), suffix[site]
            pieces.append((release, remaining))
            prior = pending.pop((members[0].warp, members[0].order), None)
            groups.append(Group(index, edge, count, demand, pieces, deadline, prior))
    missing['Unconfirmed group.'] += len(analysis.outstanding)
    if not groups:
        return [], +missing
    result = []
    conflicts = worst = 0
    clock = scan.calibrators[records[0].sm]
    groups.sort(key=lambda group: group.pieces[0][0])
    # Partition at idle gaps in the minimum span of all released work. Earlier
    # pieces cannot tighten a later bound once even their combined demand fits.
    start = 0
    while start < len(groups):
        stop = start
        horizon = groups[start].pieces[0][0]
        while stop < len(groups) and (stop == start or groups[stop].pieces[0][0] < horizon):
            for tick, cost in groups[stop].pieces:
                horizon = max(horizon, tick) + cost
            stop += 1
        pieces_by_time = sorted(((tick, cost, g) for g in groups[start:stop] for tick, cost in g.pieces),
                                key=lambda piece: -piece[0])
        for group in groups[start:stop]:
            # For every release r, all demand released at/after r and due by T
            # must fit in T-r. Excess after a partial wait belongs to this group.
            cutoff = group.partial_cycle if group.partial_cycle is not None else group.deadline
            own = required = due = 0
            earliest = excess = conflict = 0
            for tick, cost, other in pieces_by_time:
                if other.deadline > group.deadline:
                    continue
                due += cost
                conflict = max(conflict, tick + due - group.deadline)
                if other is group:
                    own += cost
                    earliest = max(earliest, tick + own)
                elif other.deadline > cutoff:
                    continue
                required += cost
                excess = max(excess, tick + required - cutoff)
            if group.partial_cycle is None:
                minimum = maximum = None
            else:
                minimum = excess
                maximum = min(group.work, group.deadline - cutoff)
                earliest = max(earliest, cutoff + excess) if excess else earliest
                conflict = max(conflict, excess - maximum)
            if conflict:
                conflicts += 1
                worst = max(worst, conflict)
                continue
            latest_ns = max(w.end.ns for w in analysis.visits[group.visit].waits)
            result.append(Completion(group.visit, group.edge, group.operations, group.work, earliest,
                                     clock.unwrapped_to_ns(earliest) - origin, group.deadline,
                                     latest_ns, group.partial_cycle, minimum, maximum))
        start = stop
    missing[f'Inconsistent capacity and return bounds. Largest shortfall {worst} cycles.'] = conflicts
    return result, +missing


def analyze_execution(
    scan: StandaloneScan, plan: Plan, cta: Dimensions, *, records: Sequence[Warp] | None = None,
    layout: TensorLayout | None = None,
) -> tuple[Analysis, tuple[list[Completion], Counter[str]] | None]:
    """Query dependencies and conditional completion bounds from the same CTA event order.

    A single query reads one CTA. Streaming callers can reuse their decoded rows and
    the launch's static layout. A plan with no WGMMA actions has no tensor result.
    """
    if records is None:
        records = list(scan.warps(cta, include_events=True, visit_order=True))
    analysis = analyze_cta(scan, plan, cta, records=records)
    if not plan.actions:
        return analysis, None
    if layout is None:
        sass = cast(Mapping[str, object] | None, scan.report.get('sass'))
        layout = TensorLayout(plan, scan.report, sass)
    return analysis, tensor_bounds(analysis, records, layout, scan)
