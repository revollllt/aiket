"""Rank unusual recorded intervals of one launch as places to look first.

Every item is one recorded occurrence next to the median of comparable ones. Waits
overlap across warps, so nothing here is a sum, a cause or a recoverable time.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import groupby, pairwise
from statistics import median, quantiles
from typing import NamedTuple, cast

from .async_trace import Analysis, Plan, WarpEvent, analyze_cta
from .diagnostics import TraceWork
from .trust import EndpointGrade, interval_grade, site_trust
from ..isa.common import DISABLED_GUARDS, branch_target, split_instruction_guard
from ..isa.opcodes import CALL_RET_CONTROL_FAMILIES, UNSUPPORTED_LINE_CONTROL_FAMILIES
from ..placement.inspect import classify_instruction_kind
from ..timeline.calibration import GLOBALTIMER_TICK_NS
from ..timeline.scan import StandaloneScan
from ..timeline.trace_format import Dimensions, Warp

TITLES = dict(late_cta='Late CTA', compute_gap='WGMMA gap', long_wait='Long wait', uneven_sm='Idle SM')
MAX_ITEMS = 5
MAX_PER_KIND = 2
MIN_PEERS = 4  # Fewer values cannot fill four quarters
CLOCK_RESOLUTION_NS = 2 * GLOBALTIMER_TICK_NS  # One timer tick at each end

BLOCKING_SYNC = ('BAR.SYNC', 'SYNCS.PHASECHK', 'DEPBAR', 'WARPGROUP.DEPBAR', 'MEMBAR', 'ACQBULK', 'UCGABAR_WAIT')
FLAG_LOADS = ('LD.E.STRONG', 'LDG.E.STRONG')
WORK_KINDS = {'wgmma', 'mma', 'sfu', 'fp_math', 'memory', 'sys_mem'}
UNRESOLVED_FLOW = CALL_RET_CONTROL_FAMILIES | UNSUPPORTED_LINE_CONTROL_FAMILIES

NO_TIMELINE = 'this capture has no event timeline. Capture with --auto async.'


class Occurrence(NamedTuple):
    """One interval in launch-relative ns. Sites and event are known only between two probes."""

    ns: int
    start: int
    warps: tuple[int, ...]
    sites: tuple[int, int] | None = None
    event: tuple[int, int, int] | None = None

    def overlaps(self, other: Occurrence) -> bool:
        return self.start < other.start + other.ns and other.start < self.start + self.ns


Longest = dict[Dimensions, Occurrence]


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
                    observed_ns=self.row.ns, typical_ns=self.typical, excess_ns=self.excess, exit_lag_ns=lag,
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


def bound_waits(plan: Plan) -> set[tuple[int, int]]:
    """Site pairs that open and close a resolved WGMMA or TMA wait."""
    pairs = {(begin, end) for begin, actions in plan.actions.items() for kind, end in actions if kind == 'wait'}
    pairs.update(plan.waits.items())
    pairs.update(span for transfer in plan.transfers for span in (transfer.wait, transfer.acquire) if span)
    return pairs


def static_waits(report: Mapping[str, object], table: Mapping[str, object] | None) -> dict[tuple[int, int], bool]:
    """Site pairs whose code only waits, and whether it also issues asynchronous transfers.

    Follow every path from one probe to the next, including retry loops placed elsewhere. A
    path with math, a data load or store, or an unresolved jump proves nothing, so it is refused.
    """
    if not table or table.get('version') != 1:
        return {}
    code = {int(pc): split_instruction_guard(text)
            for pc, text in cast(Mapping[int | str, str], table['instructions']).items()}
    words = {int(pc): int(word[0], 16) for pc, word in cast(
        Mapping[int | str, Sequence[str]], cast(Mapping[str, object], table.get('encoding', {})).get('words', {})).items()}
    sites: dict[int, list[int]] = defaultdict(list)
    for entry in cast(list[Mapping[str, object]], report['sites']):
        if entry.get('original_pc') is not None and entry.get('phase') != 'sync':
            sites[cast(int, entry['original_pc'])].append(cast(int, entry['site_id']))

    def successors(pc: int) -> set[int] | None:
        if pc not in code:
            return None
        guard, body = code[pc]
        opcode, _, operands = body.partition(' ')
        family = opcode.partition('.')[0]
        if guard in DISABLED_GUARDS:
            return {pc + 16}
        if family == 'BRA':
            if pc not in words:
                return None
            # Some forms carry their condition as the first operand.
            conditional = guard is not None or ',' in operands
            return {branch_target(words[pc], pc), *([pc + 16] if conditional else [])}
        if family == 'EXIT':
            return {pc + 16} if guard else set()
        return None if family in UNRESOLVED_FLOW or opcode == 'WARPSYNC.COLLECTIVE' else {pc + 16}

    pairs: dict[tuple[int, int], bool] = {}
    for begin, starts in sites.items():
        before: dict[int, set[int]] = defaultdict(set)
        region, pending = {begin}, [begin]
        while pending:
            pc = pending.pop()
            following = successors(pc)
            if following is None:
                break
            for target in following:
                before[target].add(pc)
                if target not in sites and target not in region:
                    region.add(target)
                    pending.append(target)
        else:
            for end in before.keys() & sites.keys():
                transfers = only_waits(code, before, end)
                if transfers is not None:
                    pairs.update(((start, stop), transfers) for start in starts for stop in sites[end])
    return pairs


def only_waits(code: Mapping[int, tuple[str | None, str]], before: Mapping[int, set[int]], end: int) -> bool | None:
    """Check the code on the paths into one probe. Return whether it issues transfers, or None if it does other work."""
    def leading(target: int) -> set[int]:
        found: set[int] = set()
        pending = [target]
        while pending:
            fresh = before.get(pending.pop(), set()) - found
            found |= fresh
            pending.extend(fresh)
        return found

    blocking = transfers = False
    for pc in leading(end):
        opcode = code[pc][1].split()[0]
        kind = classify_instruction_kind(opcode)
        if kind in ('memory', 'sys_mem') and opcode.startswith(FLAG_LOADS):
            # A strong load that repeats until the warp leaves polls a flag that others write.
            blocking |= pc in leading(pc)
        elif kind in WORK_KINDS:
            return None
        transfers |= kind == 'tma'
        blocking |= opcode.startswith(BLOCKING_SYNC)
    return transfers if blocking else None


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
        static = static_waits(scan.report, table)
        self.transfers = {pair for pair, transfers in static.items() if transfers}
        self.waits: dict[tuple[int, int], dict[int, Longest]] = {
            pair: defaultdict(dict) for pair in sorted(static.keys() | (bound_waits(plan) if plan else set()))}
        self.gaps: dict[tuple[int, int], Longest] = defaultdict(dict)
        self.warps = self.incomplete_warps = self.ctas = self.unresolved_ctas = 0

    def observe(self, warp: Warp) -> None:
        self.warps += 1
        if (warp.overflow or warp.wrapped or warp.unmatched or warp.exit < warp.entry
                or warp.index in self.scan.ambiguous_clock_warps or warp.cta in self.scan.mixed_sm_ctas
                or self.scan.calibrators[warp.sm].measured_ns_per_cycle is None):
            self.incomplete_warps += 1
            return
        longest: dict[tuple[int, int], tuple[int, int]] = {}
        for order, (first, second) in enumerate(pairwise(warp.events)):
            pair = first.site_id, second.site_id
            if pair not in self.waits:
                continue
            ns = second.timestamp - first.timestamp
            if pair not in longest or ns > longest[pair][0]:
                longest[pair] = ns, order
        for pair, (ns, order) in longest.items():
            self.waits[pair][warp.local][warp.cta] = Occurrence(
                ns, warp.events[order].timestamp - self.origin, (warp.local,), pair, (warp.local, order, order + 1))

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
                        (closing.warp, closing.order, opening.order) if closing.warp == opening.warp else None)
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
        ranked = sorted((row for check in checks.values() for row in check.candidates), key=lambda row: -row.excess)
        chosen: list[Candidate] = []
        for row in ranked:
            if len(chosen) == MAX_ITEMS:
                break
            if sum(other.kind == row.kind for other in chosen) < MAX_PER_KIND and not any(map(row.repeats, chosen)):
                chosen.append(row)
        shown = {row.kind for row in chosen}
        return dict(version=1, items=[row.item(windows) for row in chosen],
                    skipped=[dict(kind=kind, title=TITLES[kind], checked=check.checked, reason=check.note)
                             for kind, check in checks.items() if kind not in shown])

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
        if overlap > 0 and warp.index not in self.scan.ambiguous_clock_warps:
            event = warp.local, order, order + 1
            sites = warp.events[order].site_id, warp.events[order + 1].site_id
            check = f'Check its last warp first: W{warp.local} spends {duration(overlap)} of that time {self.place(sites)}'
        else:
            event = None
            check = 'Compare its work with a CTA that exits at the median'
        # Lifetimes are read from the global timer, so only missing CTAs weaken them.
        missing = self.missing_ctas(windows)
        grade = EndpointGrade('bounded', f'The lifetimes of {counted(missing, "CTA")} are incomplete, so a later exit is possible'
                              ) if missing else EndpointGrade('measured', None)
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
        return self.longest('compute_gap', list(self.gaps.values()), work, partial)

    def long_wait(self, work: TraceWork) -> Check:
        if self.scan.record_mode != 'timeline' or not self.scan.capacity:
            return unchecked(NO_TIMELINE)
        if not self.waits:
            return unchecked('no two adjacent probes hold only a wait. Capture with --auto async or --sync.')
        if self.incomplete_warps == self.warps:
            return unchecked(f'all {self.warps} warps have incomplete records. Try a larger --capacity.')
        partial = (f'Incomplete records from {self.incomplete_warps} of {self.warps} warps were not compared'
                   if self.incomplete_warps else None)
        return self.longest('long_wait', [rows for warps in self.waits.values() for rows in warps.values()], work, partial)

    def longest(self, kind: str, groups: Sequence[Longest], work: TraceWork, partial: str | None) -> Check:
        """Keep the CTAs whose longest occurrence lies outside the usual spread at the same sites and warp."""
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
                    verb = 'waits or issues transfers for' if sites in self.transfers else 'waits'
                    detail, check = f'{who} of {cta_name(cta)} {verb}', 'Check what ends this wait'
                detail += (f' {duration(row.ns)} {self.place(sites)}, '
                           f'and the longest such {noun} in the median CTA is {duration(typical)}.')
                candidates.append(Candidate(kind, cta, work.windows[cta][2], typical, row, grade, detail, check, unusual,
                                            sites in self.transfers))
        if not compared:
            return too_few(max(map(len, groups), default=0), 'CTA', f'recorded the same {noun}')
        return Check(candidates) if candidates else Check(
            [], f'Checked the longest {noun}s of {len(compared)} CTAs. None is unusually long.'
                + (f' {partial}.' if partial else ''))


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
