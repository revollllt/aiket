"""Rank unusual recorded intervals of one launch as places to look first.

Every item is one recorded occurrence next to the median of comparable ones. Waits
overlap across warps, so nothing here is a sum, a cause or a recoverable time.

An interval between two probes is measured in SM cycles. Its ns use the average rate
between the nearest global timer readings, which only warp entries, exits and --sync
probes take. The rate can change in between: one H100 launch ran at 1,988 MHz up to
its first exits and at 1,688 MHz on average over the next 430 us without a reading.
CTAs share nearly the same average, so a comparison of them is one of cycles. The ns
of one interval can still be 15% off there. An item therefore also gives its cycles.

A comparison finds nothing in a kernel whose CTAs are all equally slow. The code that
takes the most warp time is therefore listed as well, apart from the unusual intervals.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import groupby, pairwise
from statistics import median, quantiles
from typing import NamedTuple, cast

from .async_trace import Analysis, Plan, WarpEvent, analyze_cta
from .diagnostics import TraceWork
from .trust import EndpointGrade, interval_grade, site_trust, weakest
from .work_kind import Work, WorkKinds, can_wait
from ..isa.opcodes import ASYNC_TENSOR_FAMILIES
from ..timeline.calibration import GLOBALTIMER_TICK_NS
from ..timeline.scan import StandaloneScan
from ..timeline.trace_format import Dimensions, Warp

TITLES = dict(late_cta='Late CTA', compute_gap='WGMMA gap', long_wait='Long wait', uneven_sm='Idle SM')
MAX_ITEMS = 5
MAX_PER_KIND = 2
MAX_LARGEST = 3
MIN_PEERS = 4  # Fewer values cannot fill four quarters
CLOCK_RESOLUTION_NS = 2 * GLOBALTIMER_TICK_NS  # One timer tick at each end

NO_TIMELINE = 'this capture has no event timeline. Capture with --auto async.'


class Occurrence(NamedTuple):
    """One interval in launch-relative ns. Sites, event and cycles are known only between two probes."""

    ns: int
    start: int
    warps: tuple[int, ...]
    sites: tuple[int, int] | None = None
    event: tuple[int, int, int] | None = None
    cycles: int | None = None

    def overlaps(self, other: Occurrence) -> bool:
        return self.start < other.start + other.ns and other.start < self.start + self.ns


Longest = dict[Dimensions, Occurrence]


class Spent:
    """Every interval between one pair of adjacent sites, and the longest one with its SM and CTA."""

    def __init__(self) -> None:
        self.ns = self.cycles = self.count = 0
        self.longest: tuple[int, Dimensions, Occurrence] | None = None


class Candidate(NamedTuple):
    kind: str
    cta: Dimensions
    sm: int
    typical: int
    row: Occurrence
    grade: EndpointGrade
    detail: str
    check: str
    peers: Longest
    transfers: bool = False

    @property
    def excess(self) -> int:
        return self.row.ns - self.typical

    def repeats(self, other: Candidate) -> bool:
        """One stretch of time must not be listed as two problems."""
        overlap = self.row.overlaps(other.row)
        if self.kind == other.kind:
            return self.cta == other.cta or overlap and self.row.sites == other.row.sites
        return (self.cta == other.cta and overlap
                or self.sm == other.sm and {self.kind, other.kind} == {'late_cta', 'uneven_sm'})

    def item(self, windows: Mapping[Dimensions, tuple[int, int, int]]) -> dict[str, object]:
        together = [cta_name(cta) for cta, row in self.peers.items() if cta != self.cta and self.row.overlaps(row)]
        shared = f', and compare it with {listed(together)}, unusually long at the same time' if together else ''
        # Whether the CTA of a long wait or gap still finished with the others. This is no proof of the cause.
        lag = (windows[self.cta][1] - round(median(end for _, end, _ in windows.values()))
               if self.peers and self.cta in windows else None)
        title = 'Long wait or TMA' if self.transfers else TITLES[self.kind]
        return dict(kind=self.kind, title=title, detail=self.detail, check=f'{self.check}{shared}.',
                    observed_ns=self.row.ns, observed_cycles=self.row.cycles, typical_ns=self.typical,
                    excess_ns=self.excess, exit_lag_ns=lag,
                    range=[self.row.start, self.row.start + self.row.ns], sm=self.sm, cta=list(self.cta),
                    warps=list(self.row.warps), event=list(self.row.event) if self.row.event else None,
                    grade=self.grade.grade, reason=self.grade.reason)


class Check(NamedTuple):
    """Unusual observations of one kind, or a note that says why there are none."""

    candidates: list[Candidate]
    note: str = 'Checked. The unusual ones rank below the findings listed or repeat the same time.'
    checked: bool = True


def unchecked(note: str) -> Check:
    """A kind that this capture cannot answer. Never read it as nothing unusual."""
    return Check([], 'Not checked: ' + note, checked=False)


def fences(values: Sequence[float]) -> tuple[float, float]:
    """Tukey's bounds: values outside them do not belong to the group's own spread."""
    low, _, high = quantiles(values, n=4, method='inclusive')
    return low - 1.5 * (high - low), high + 1.5 * (high - low)


def duration(ns: int) -> str:
    return f'{ns / 1000:.2f} µs' if ns >= 1000 else f'{ns} ns'


def cta_name(cta: Dimensions) -> str:
    return 'CTA ' + ','.join(map(str, cta))


def counted(number: int, noun: str) -> str:
    return f'{number} {noun}' if number == 1 else f'{number} {noun}s'


def listed(names: Sequence[str]) -> str:
    """Name the first three. A bare count would leave the reader to search for them."""
    if len(names) > 3:
        return f'{", ".join(names[:3])} and {len(names) - 3} more'
    return ' and '.join([', '.join(names[:-1]), names[-1]] if len(names) > 1 else names)


def too_few(number: int, noun: str, condition: str) -> Check:
    return unchecked(f'{counted(number, noun)} {condition}, and a comparison needs {MIN_PEERS}.')


def wait_sites(plan: Plan) -> set[int]:
    """Sites that begin a resolved WGMMA or TMA wait."""
    waits = {begin for begin, actions in plan.actions.items() if any(kind == 'wait' for kind, _ in actions)}
    declared = {span[0] for transfer in plan.transfers for span in (transfer.wait, transfer.acquire) if span}
    return waits | plan.waits.keys() | declared


class LaunchFindings:
    """Keep only the longest occurrence per CTA, warp and site pair while CTAs stream past.

    Comparing each CTA's longest occurrence with that of the median CTA keeps a wait
    that every CTA performs by design, such as the first load, out of the ranking.
    """

    def __init__(self, scan: StandaloneScan, plan: Plan | None, table: Mapping[str, object] | None) -> None:
        self.scan = scan
        self.plan = plan
        self.origin = scan.time_origin
        self.trust = site_trust({**scan.report, 'sass': table})
        self.kinds = WorkKinds(scan.report, table, wait_sites(plan) if plan else set())
        self.work: dict[tuple[int, int], Work] = {}
        self.waits: dict[tuple[tuple[int, int], int], Longest] = defaultdict(dict)
        self.gaps: dict[tuple[int, int], Longest] = defaultdict(dict)
        self.spent: dict[tuple[int, int], Spent] = defaultdict(Spent)
        self.warps = self.incomplete_warps = self.full_warps = self.lifetime_ns = self.ctas = self.unresolved_ctas = 0

    def observe(self, warp: Warp) -> None:
        self.warps += 1
        self.full_warps += warp.overflow or warp.wrapped
        if (warp.overflow or warp.wrapped or warp.unmatched or warp.exit < warp.entry
                or warp.index in self.scan.ambiguous_clock_warps or warp.cta in self.scan.mixed_sm_ctas
                or self.scan.calibrators[warp.sm].measured_ns_per_cycle is None):
            self.incomplete_warps += 1
            return
        self.lifetime_ns += warp.exit - warp.entry
        longest: dict[tuple[int, int], tuple[int, int]] = {}
        for order, (first, second) in enumerate(pairwise(warp.events)):
            pair = first.site_id, second.site_id
            ns = second.timestamp - first.timestamp
            spent = self.spent[pair]
            spent.ns += ns
            spent.cycles += second.clock - first.clock
            spent.count += 1
            if pair not in longest or ns > longest[pair][0]:
                longest[pair] = ns, order
        for pair, (ns, order) in longest.items():
            begin, end = warp.events[order], warp.events[order + 1]
            row = Occurrence(ns, begin.timestamp - self.origin, (warp.local,), pair, (warp.local, order, order + 1),
                             end.clock - begin.clock)
            spent = self.spent[pair]
            if spent.longest is None or ns > spent.longest[2].ns:
                spent.longest = warp.sm, warp.cta, row
            if pair not in self.work:
                self.work[pair] = self.kinds.work(*pair)
            if self.work[pair].only_waits:
                self.waits[pair, warp.local][warp.cta] = row

    def observe_async(self, analysis: Analysis) -> None:
        """Measure the gaps between merged WGMMA windows, each from a first MMA to its confirming return."""
        self.ctas += 1
        if analysis.health or analysis.outstanding or analysis.inference.get('wgmma_issue') == 'unknown':
            self.unresolved_ctas += 1
            return

        def time(event: WarpEvent) -> int:
            return event.ns

        windows = sorted(((min(first, key=time), max((wait.end for wait in visit.waits), key=time))
                          for visit in analysis.visits if visit.keep is not None for first in visit.first_mma),
                         key=lambda window: window[0].ns)
        closing: WarpEvent | None = None
        for opening, end in windows:
            if closing is not None and opening.ns > closing.ns:
                longest = self.gaps[closing.site, opening.site]
                ns = opening.ns - closing.ns
                if analysis.cta not in longest or ns > longest[analysis.cta].ns:
                    longest[analysis.cta] = Occurrence(
                        ns, closing.ns, tuple(sorted({closing.warp, opening.warp})), (closing.site, opening.site),
                        (closing.warp, closing.order, opening.order) if closing.warp == opening.warp else None,
                        opening.cycle - closing.cycle)
            if closing is None or end.ns > closing.ns:
                closing = end

    def summarize(self, work: TraceWork, *, filtered: bool = False) -> dict[str, object]:
        # Global timer values exceed the integer range of a float. Subtract before any median.
        windows = {cta: (start - self.origin, end - self.origin, sm)
                   for cta, (start, end, sm) in work.exit_windows(self.scan).items()}
        if filtered:
            partial = unchecked('only one CTA was exported. Export the whole launch to compare CTAs.')
            checks = dict.fromkeys(TITLES, partial)
        else:
            checks = dict(late_cta=self.late_cta(windows), compute_gap=self.compute_gap(work),
                          long_wait=self.long_wait(work), uneven_sm=self.uneven_sm(windows))
        # The recorded code can prove that this kernel never shows a kind. No other capture would change that.
        code = self.kinds.code.rows.values()
        if code and not any(row.family in ASYNC_TENSOR_FAMILIES for row in code):
            del checks['compute_gap']
        if code and not any(map(can_wait, code)):
            del checks['long_wait']
        ranked = sorted((row for check in checks.values() for row in check.candidates), key=lambda row: -row.excess)
        chosen: list[Candidate] = []
        for row in ranked:
            if len(chosen) == MAX_ITEMS:
                break
            if sum(other.kind == row.kind for other in chosen) < MAX_PER_KIND and not any(map(row.repeats, chosen)):
                chosen.append(row)
        shown = {row.kind for row in chosen}
        return dict(version=1, items=[row.item(windows) for row in chosen], largest=self.largest(),
                    incomplete=f'{self.full_warps} of {self.warps} warps filled their buffer, so part of what they did '
                               'was not recorded. Try a larger --capacity.' if self.full_warps else None,
                    skipped=[dict(kind=kind, title=TITLES[kind], checked=check.checked, reason=check.note)
                             for kind, check in checks.items() if kind not in shown])

    def largest(self) -> list[dict[str, object]]:
        """The pairs of adjacent sites with the most warp time. No other site lies between them, so nothing counts twice."""
        rows: list[dict[str, object]] = []
        if not self.lifetime_ns:
            return rows  # Every warp can live for less than one tick of the global timer.
        for sites, spent in sorted(self.spent.items(), key=lambda entry: -entry[1].ns)[:MAX_LARGEST]:
            first, second = self.scan.sites[sites[0]], self.scan.sites[sites[1]]
            sm, cta, row = cast(tuple[int, Dimensions, Occurrence], spent.longest)
            grade = interval_grade(self.trust, *sites)
            share, mean = spent.ns / self.lifetime_ns, round(spent.cycles / spent.count)
            inside = first.range_name == second.range_name and first.phase in ('start', 'push')
            rows.append(dict(
                kind='largest', title=first.name if inside else f'{first.name} → {second.name}',
                detail=f'{spent.count:,} interval{"s" if spent.count > 1 else ""} {self.place(sites)}, {mean:,} cycles on average.',
                check=f'The longest is on W{row.warps[0]} of {cta_name(cta)}.',
                share=round(share, 4), count=spent.count, mean_ns=round(spent.ns / spent.count), mean_cycles=mean,
                observed_ns=row.ns, observed_cycles=row.cycles, range=[row.start, row.start + row.ns], sm=sm,
                cta=list(cta), warps=list(row.warps), event=list(cast(tuple[int, int, int], row.event)),
                grade=grade.grade, reason=grade.reason))
        return rows

    def last_warps(self, cta: Dimensions) -> tuple[int, ...]:
        """The warps that decide when a complete CTA exits."""
        x, y, z = cta
        base = ((z * self.scan.grid[1] + y) * self.scan.grid[0] + x) * self.scan.warps_per_cta
        times = [header[3] for header in self.scan.headers[base:base + self.scan.warps_per_cta]]
        return tuple(warp for warp, time in enumerate(times) if time == max(times))

    def place(self, sites: tuple[int, int]) -> str:
        first, second = self.scan.sites[sites[0]], self.scan.sites[sites[1]]
        if first.range_name != second.range_name:
            return f'between {first.name} and {second.name}'
        return f'in {first.name}' if first.phase in ('start', 'push') else f'between visits of {first.name}'

    def late_cta(self, windows: Mapping[Dimensions, tuple[int, int, int]]) -> Check:
        if len(windows) < MIN_PEERS:
            return too_few(len(windows), 'CTA', 'with a complete lifetime')
        exits = [end for _, end, _ in windows.values()]
        typical = round(median(exits))
        cta = max(windows, key=lambda c: windows[c][1])
        _, last, sm = windows[cta]
        late = sum(end > fences(exits)[1] for end in exits)
        if not late or last - typical <= CLOCK_RESOLUTION_NS:
            return Check([], f'Checked {len(windows)} CTAs. The last exit is within their usual spread.')
        warps = self.last_warps(cta)
        warp = next(self.scan.warps(cta, warp_filter={warps[0]}, include_events=True))
        overlap, order = max(((min(b.timestamp - self.origin, last) - max(a.timestamp - self.origin, typical), order)
                              for order, (a, b) in enumerate(pairwise(warp.events))), default=(0, 0))
        detail = f'{cta_name(cta)} exits {duration(last - typical)} after the median CTA'
        detail += f', and {late} of {len(windows)} CTAs exit unusually late.' if late > 1 else '.'
        # Lifetimes are read from the global timer, so only missing CTAs weaken them.
        missing = self.missing_ctas(windows)
        grade = EndpointGrade('bounded', f'The lifetimes of {counted(missing, "CTA")} are incomplete, so a later exit is possible'
                              ) if missing else EndpointGrade('measured', None)
        if overlap > 0 and warp.index not in self.scan.ambiguous_clock_warps:
            event = warp.local, order, order + 1
            sites = warp.events[order].site_id, warp.events[order + 1].site_id
            check = f'Check its last warp first: W{warp.local} spends {duration(overlap)} of that time {self.place(sites)}'
            named = interval_grade(self.trust, *sites)
            if named.reason is not None:
                named = named._replace(reason=f'The exit time is measured, but the interval of W{warp.local} is '
                                              f'{named.grade}. {named.reason}')
            grade = weakest(grade, named)
        else:
            event = None
            check = 'Compare its work with a CTA that exits at the median'
        row = Occurrence(last - typical, typical, warps, event=event)
        return Check([Candidate('late_cta', cta, sm, 0, row, grade, detail, check, {})])

    def missing_ctas(self, windows: Mapping[Dimensions, tuple[int, int, int]]) -> int:
        return self.scan.num_warps // self.scan.warps_per_cta - len(windows)

    def uneven_sm(self, windows: Mapping[Dimensions, tuple[int, int, int]]) -> Check:
        """Report the longest time without a CTA on an SM that holds work for clearly less time than the others.

        Idle time counts only between the median SM's first entry and last exit. The
        time after that belongs to the late CTA.
        """
        missing = self.missing_ctas(windows)
        if missing:
            return unchecked(f'the lifetimes of {counted(missing, "CTA")} are incomplete, '
                             'so an SM can look idle when it is not.')
        by_sm: dict[int, list[tuple[int, int, Dimensions]]] = defaultdict(list)
        for cta, (start, end, sm) in windows.items():
            by_sm[sm].append((start, end, cta))
        if len(by_sm) < MIN_PEERS:
            return too_few(len(by_sm), 'SM', 'ran CTAs')
        opening = round(median(min(start for start, _, _ in rows) for rows in by_sm.values()))
        closing = round(median(max(end for _, end, _ in rows) for rows in by_sm.values()))
        held: dict[int, int] = {}
        idle: dict[int, tuple[int, int, Dimensions, bool]] = {}
        for sm, rows in by_sm.items():
            rows.sort()
            busy, previous = rows[0][0], rows[0][2]
            held[sm] = 0
            spans = [(busy - opening, opening, previous, True)]
            for start, end, cta in rows:
                held[sm] += max(0, end - max(start, busy))
                spans.append((min(start, closing) - max(busy, opening), max(busy, opening), previous, False))
                if end > busy:
                    busy, previous = end, cta
            idle[sm] = max(*spans, (closing - max(busy, opening), max(busy, opening), previous, False))
        typical = round(median(max(0, ns) for ns, *_ in idle.values()))
        typical_held, short = round(median(held.values())), fences(list(held.values()))[0]
        uneven = [sm for sm in sorted(held) if held[sm] < short and idle[sm][0] - typical > CLOCK_RESOLUTION_NS]
        candidates = []
        for sm in uneven:
            ns, start, cta, entry = idle[sm]
            detail = (f'SM {sm} has no CTA for {duration(ns)} {"before" if entry else "after"} {cta_name(cta)}, while the '
                      f'median SM still has work.')
            others = [f'SM {other}' for other in uneven if other != sm]
            check = (f'It holds CTAs for {duration(held[sm])}, against {duration(typical_held)} on the median SM, so check '
                     f'how work reaches it' + (f', and {listed(others)}, which are short as well' if others else ''))
            candidates.append(Candidate('uneven_sm', cta, sm, typical, Occurrence(ns, start, ()),
                                        EndpointGrade('measured', None), detail, check, {}))
        return Check(candidates) if candidates else Check(
            [], f'Checked {len(by_sm)} SMs. None holds work for clearly less time than the median.')

    def compute_gap(self, work: TraceWork) -> Check:
        if self.scan.record_mode != 'timeline' or not self.scan.capacity:
            return unchecked(NO_TIMELINE)
        if self.plan is None:
            return unchecked('no async bindings. Capture with --auto async.')
        if not self.plan.actions:
            hint = self.plan.unknown[:1] if self.plan.automatic else [
                'Add them to the async plan, or capture with --auto async.']
            return unchecked(' '.join(['no WGMMA waits are bound.', *hint]))
        if not any(('start', 0) in actions for actions in self.plan.actions.values()):
            return unchecked('the first MMA of each group was not recorded. Capture with --auto async.')
        if self.unresolved_ctas == self.ctas:
            return unchecked(f'none of {self.ctas} CTAs has a complete WGMMA history. Try a larger --capacity.')
        partial = (f'Incomplete WGMMA histories from {self.unresolved_ctas} of {self.ctas} CTAs were not compared'
                   if self.unresolved_ctas else None)
        return self.longest('compute_gap', list(self.gaps.values()), work, partial, 0)

    def long_wait(self, work: TraceWork) -> Check:
        if self.scan.record_mode != 'timeline' or not self.scan.capacity:
            return unchecked(NO_TIMELINE)
        if self.incomplete_warps == self.warps:
            return unchecked(f'all {self.warps} warps have incomplete records. Try a larger --capacity.')
        unknown = sum(work.kind == 'unknown' for work in self.work.values())
        if not self.waits:
            return unchecked(f'the code between {counted(unknown, "pair")} of adjacent probes is not known, and no other pair '
                             'holds only a wait. Capture again with the current AIKET.' if unknown else
                             'no two adjacent probes hold only a wait. Capture with --auto async or --sync.')
        partial = (f'Incomplete records from {self.incomplete_warps} of {self.warps} warps were not compared'
                   if self.incomplete_warps else None)
        return self.longest('long_wait', list(self.waits.values()), work, partial, unknown)

    def longest(self, kind: str, groups: Sequence[Longest], work: TraceWork, partial: str | None, unknown: int) -> Check:
        """Keep the CTAs whose longest occurrence lies outside the usual spread at the same sites and warp.

        ``unknown`` counts the site pairs whose code could hold a wait that nobody can identify.
        """
        noun = 'gap' if kind == 'compute_gap' else 'wait'
        compared: set[Dimensions] = set()
        candidates = []
        for rows in groups:
            if len(rows) < MIN_PEERS:
                continue
            compared.update(rows)
            typical = round(median(row.ns for row in rows.values()))
            limit = max(fences([row.ns for row in rows.values()])[1], typical + CLOCK_RESOLUTION_NS)
            unusual = {cta: row for cta, row in rows.items() if row.ns > limit}
            for cta, row in unusual.items():
                sites = cast(tuple[int, int], row.sites)
                grade = interval_grade(self.trust, *sites)
                if partial and grade.reason is None:
                    grade = EndpointGrade(grade.grade, partial)
                who = ' and '.join(f'W{warp}' for warp in row.warps)
                if kind == 'compute_gap':
                    detail, check = f'{cta_name(cta)} has no WGMMA window for', f'Check what {who} do there'
                else:
                    verb = 'waits or issues transfers for' if self.work[sites].transfers else 'waits'
                    detail, check = f'{who} of {cta_name(cta)} {verb}', 'Check what ends this wait'
                detail += (f' {duration(row.ns)} ({row.cycles:,} cycles) {self.place(sites)}, '
                           f'and the longest such {noun} in the median CTA is {duration(typical)}.')
                candidates.append(Candidate(kind, cta, work.windows[cta][2], typical, row, grade, detail, check, unusual,
                                            kind == 'long_wait' and self.work[sites].transfers))
        if not compared:
            return too_few(max(map(len, groups), default=0), 'CTA', f'recorded the same {noun}')
        few = sum(len(rows) < MIN_PEERS for rows in groups)
        left_out = [partial] if partial else []
        if few:
            left_out.append(f'{few} of {len(groups)} {noun}s were not compared, because fewer than {MIN_PEERS} CTAs recorded '
                            'the same probes' + (' on the same warp' if kind == 'long_wait' else ''))
        if unknown:
            left_out.append(f'{counted(unknown, "more pair")} of adjacent probes may hold a wait, but the code between them '
                            'is not known')
        result = ('The unusual ones rank below the findings listed or repeat the same time.' if candidates else
                  'None of those is unusually long.' if left_out else 'None is unusually long.')
        return Check(candidates, ' '.join([f'Checked the longest {noun}s of {len(compared)} CTAs. {result}',
                                           *(f'{reason}.' for reason in left_out)]))


def summarize_findings(scan: StandaloneScan) -> dict[str, object]:
    """Read a launch once, for callers that do not already stream its CTAs."""
    plan = Plan(scan) if 'async_bindings' in scan.report else None
    findings = LaunchFindings(scan, plan, cast(Mapping[str, object] | None, scan.report.get('sass')))
    work = TraceWork()
    for cta, group in groupby(scan.warps(include_events=True), key=lambda warp: warp.cta):
        records = list(group)
        for warp in records:
            work.observe(warp)
            findings.observe(warp)
        if plan is not None and plan.actions:
            findings.observe_async(analyze_cta(scan, plan, cta, records=records))
    return findings.summarize(work)
