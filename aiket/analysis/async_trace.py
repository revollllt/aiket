"""Offline collective waits and single-CTA slot reuse from automatic or explicit bindings."""
from __future__ import annotations

import itertools
import json
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from ..timeline.scan import StandaloneScan
from ..timeline.trace_format import Dimensions, Warp


@dataclass(slots=True)
class WarpEvent:
    """A dynamic event identified by (warp, order) within the selected CTA.

    Treat it as read-only. A frozen dataclass takes three times as long to build,
    and one launch can bind more than half a million events.
    """

    warp: int
    order: int
    site: int
    cycle: int
    ns: int
    payload: int


@dataclass
class Wait:
    begin: WarpEvent
    end: WarpEvent
    cycles: int
    entry_depth: int | None = None


@dataclass(frozen=True)
class Dependency:
    """A group of events confirmed by one or more successful wait returns."""

    sources: tuple[WarpEvent, ...]
    targets: tuple[WarpEvent, ...]


@dataclass
class Visit:
    track: str
    waits: list[Wait]
    confirmed: list[list[WarpEvent]]
    pending: list[list[WarpEvent]] = field(default_factory=list)
    keep: int | None = None
    slot: int | None = None
    generation: int | None = None
    releases: list[WarpEvent] = field(default_factory=list)
    next_acquire: Wait | None = None
    first_mma: list[list[WarpEvent]] = field(default_factory=list)
    missing_consumers: list[int] = field(default_factory=list)

    def dependencies(self) -> Iterator[Dependency]:
        """Keep collective groups intact and never link an unconfirmed operation."""
        returns = tuple(wait.end for wait in self.waits)
        for group in self.confirmed:
            yield Dependency(tuple(group), returns)
        if self.next_acquire is None:
            return
        yield Dependency(tuple(self.releases), (self.next_acquire.end,))


@dataclass
class Depth:
    track: str
    samples: list[tuple[int, int]]
    peak: int
    mean: float | None


@dataclass
class Role:
    declared: str
    state: str
    lifetime_cycles: int
    evidence: dict[str, list[int]] = field(default_factory=dict)
    wait_cycles: dict[str, int] = field(default_factory=dict)


@dataclass
class Analysis:
    cta: Dimensions
    selection: str
    origin: str
    sites: dict[int, str]
    roles: dict[int, Role]
    backend: str
    inference: dict[str, str] = field(default_factory=dict)
    health: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    unseen_sites: list[int] = field(default_factory=list)
    visits: list[Visit] = field(default_factory=list)
    depths: list[Depth] = field(default_factory=list)
    outstanding: list[list[WarpEvent]] = field(default_factory=list)
    perturbation: str = 'Unknown from this trace. Compare paired uninstrumented runs before claiming a gain.'

    def depth(self, track: str, samples: list[tuple[int, int]]) -> None:
        if any(end < start for (start, _), (end, _) in itertools.pairwise(samples)):
            self.health.append(f'{track}: inverted time calibration. Check clock anchors.')
            return
        duration = samples[-1][0] - samples[0][0]
        integral = sum((end - start) * value for (start, value), (end, _) in itertools.pairwise(samples))
        self.depths.append(Depth(track, samples, max(value for _, value in samples),
                                 integral / duration if duration else None))


@dataclass
class DeclaredTransfer:
    """Participant constraints supplied by an explicit TMA plan only."""

    name: str
    producer: int
    consumers: list[int]
    issue: int
    wait: tuple[int, int] | None
    release: int | None
    acquire: tuple[int, int] | None
    slot_bits: int


class Plan:
    """Static site bindings. Warp labels are optional annotations."""

    def __init__(self, scan: StandaloneScan, path: Path | None = None) -> None:
        self.automatic = path is None
        self.origin = scan.time_origin
        self.roles: dict[int, str] = {}
        self.actions: dict[int, list[tuple[str, int]]] = defaultdict(list)
        self.transfers: list[DeclaredTransfer] = []
        self.unknown: list[str] = []
        self.issues: set[int] = set()
        self.waits: dict[int, int] = {}

        def site(key: str | int, phase: str = '') -> int:
            matches = [i for i, s in scan.sites.items() if (i == key or s.name == key)
                       and (not phase or s.phase == phase)]
            if len(matches) != 1:
                raise ValueError(f'{key!r} {phase} site candidates {matches}, specify a unique name or site ID')
            return matches[0]

        def interval(key: str | list[int]) -> tuple[int, int]:
            if isinstance(key, list):
                begin, end = key
                return site(begin), site(end)
            return site(key, 'start'), site(key, 'end')

        if path is None:
            if 'async_bindings' not in scan.report:
                self.unknown.append('No automatic bindings. Recapture with --auto async.')
                return
            bindings = scan.report['async_bindings']
            if not isinstance(bindings, dict) or type(bindings.get('version')) is not int:
                raise ValueError('Invalid async_bindings in patched.json')
            if bindings['version'] != 1:
                self.unknown.append(f"Unsupported async_bindings version {bindings['version']}")
                return
            self.unknown.extend(bindings.get('unknown', []))
            if 'tma' in bindings:
                tma = bindings['tma']
                issues = {site(sid) for sid in tma['issues']}
                waits = {site(begin, 'start'): site(end, 'end') for begin, end in tma['waits']}
                if all(scan.sites[sid].has_payload for sid in issues | waits.keys()):
                    self.issues, self.waits = issues, waits
                else:
                    self.unknown.append('TMA: missing barrier address payload')
            if 'wgmma' not in bindings:
                return
            group = bindings['wgmma']
        else:
            spec = json.loads(path.read_text())
            if not isinstance(spec, dict) or set(spec) - {'roles', 'wgmma', 'tma'}:
                raise ValueError('Expected wgmma, tma or roles')
            self.roles = {int(warp): role for warp, role in dict(spec.get('roles', {})).items()}
            for op in spec.get('tma', []):
                members = [op['producer'], *op['consumers']]
                bits = op.get('slot_bits', 32)
                if (len(set(members)) != len(members) or len(members) < 2 or
                        any(w not in range(scan.warps_per_cta) for w in members)):
                    raise ValueError('Specify one producer and distinct CTA consumers')
                if type(bits) is not int or not 1 <= bits <= 32:
                    raise ValueError('slot_bits must be in 1..32')
                if not isinstance(op['name'], str) or not op['name'] or any(t.name == op['name'] for t in self.transfers):
                    raise ValueError('Use distinct operation names')
                self.transfers.append(DeclaredTransfer(
                    op['name'], members[0], members[1:], site(op['issue']),
                    interval(op['wait']) if 'wait' in op else None,
                    site(op['release']) if 'release' in op else None,
                    interval(op['acquire']) if 'acquire' in op else None, bits))

            if 'wgmma' not in spec:
                return
            group = spec['wgmma']
            group_names = {f'WG{base // 4}' for base in range(0, scan.warps_per_cta, 4)}
            for transfer in self.transfers:
                if transfer.name in group_names:
                    raise ValueError(f'TMA transfer name {transfer.name} conflicts with a WGMMA track')

        if not group['commits'] or not group['waits']:
            raise ValueError('Bind WGMMA commits and successful waits')
        for key in group.get('starts', []):
            self.actions[site(key)].append(('start', 0))
        for key in group['commits']:
            self.actions[site(key)].append(('commit', 0))
        for wait in group['waits']:
            keep = wait['keep']
            if type(keep) is not int or not 0 <= keep <= 7:
                raise ValueError('WGMMA keep must be an integer in 0..7')
            begin, end = site(wait['begin']), site(wait['end'])
            self.actions[begin].append(('wait', end))
            self.actions[end].append(('return', keep))
        for sid, actions in self.actions.items():
            if len(actions) > 1 and [kind for kind, value in actions] != ['commit', 'wait']:
                raise ValueError(f'Ambiguous WGMMA actions at site {sid}')


def collective_epoch(track: str, epoch: tuple[list[WarpEvent], ...], actions: dict[int, list[tuple[str, int]]],
                     result: Analysis, samples: list[tuple[int, int]], has_starts: bool) -> bool:
    """Publish a drain-delimited epoch only after all four histories agree."""
    pending: list[list[WarpEvent]] = []
    starts: list[list[WarpEvent]] = []
    waiting: list[WarpEvent] = []
    first: list[WarpEvent] = []
    expected = 0
    visits = []
    changes = []
    for group in zip(*epoch):
        points = list(group)
        sid = points[0].site
        boundary = max([p.ns for p in points])
        for kind, value in actions[sid]:
            if kind == 'start' and not first and not waiting:
                first = points
            elif kind == 'commit' and not waiting and bool(first) == has_starts:
                pending.append(points)
                starts.append(first)
                first = []
                changes.append((boundary, len(pending)))
            elif kind == 'wait' and not waiting and not first:
                waiting, expected = points, value
            elif kind == 'return' and waiting and sid == expected:
                waits = [Wait(b, e, e.cycle - b.cycle, len(pending)) for b, e in zip(waiting, points)]
                # A wait N confirms only the oldest pending groups beyond the newest N.
                count = max(0, len(pending) - value)
                visits.append(Visit(track, waits, pending[:count], pending[count:], keep=value,
                                    first_mma=starts[:count] if has_starts else []))
                pending, starts = pending[count:], starts[count:]
                changes.append((boundary, len(pending)))
                waiting = []
            else:
                return False
    if waiting or first:
        return False
    result.visits.extend(visits)
    samples.extend(changes)
    result.outstanding.extend(pending)
    return True


def collectives(result: Analysis, actions: dict[int, list[tuple[str, int]]],
                rows: dict[int, list[WarpEvent]], invalid: set[int]) -> None:
    if not actions:
        return
    has_starts = any(('start', 0) in kinds for kinds in actions.values())
    for base in range(0, len(result.roles), 4):
        track = f'WG{base // 4}'
        members = range(base, base + 4)
        sequences = []
        for warp in members:
            epochs: list[list[WarpEvent]] = [[]]
            for point in rows.get(warp, []):
                if point.site not in actions:
                    continue
                epochs[-1].append(point)
                if actions[point.site][-1] == ('return', 0):
                    epochs.append([])
            sequences.append(epochs)
        if not any(any(epochs) for epochs in sequences):
            continue
        if not any(('commit', 0) in actions[point.site] for epoch in sequences[0] for point in epoch):
            result.findings.append(f'{track}: no commits on W{base}. Check all four members and commit coverage.')
            continue
        missing = [w for w, epochs in zip(members, sequences) if not any(epochs) or w in invalid]
        if missing or len({len(epochs) for epochs in sequences}) != 1:
            result.findings.append(f'{track}: missing or invalid members {missing} or inconsistent drain counts '
                                   f'{[len(epochs)-1 for epochs in sequences]}. Check four warp histories.')
            continue
        samples: list[tuple[int, int]] = []
        complete = True
        for index, epoch in enumerate(zip(*sequences)):
            signatures = [[p.site for p in seq] for seq in epoch]
            if not any(signatures):
                continue
            if any(seq != signatures[0] for seq in signatures):
                result.findings.append(f'{track} epoch {index}: site order differs {signatures}. Check commits and waits.')
                complete = False
                continue
            if collective_epoch(track, epoch, actions, result, samples, has_starts):
                continue
            result.findings.append(f'{track} epoch {index}: inconsistent boundaries. Check start, commit and wait order.')
            complete = False
        if samples and complete:
            result.depth(track, samples)


def infer_tma(result: Analysis, plan: Plan, rows: dict[int, list[WarpEvent]]) -> None:
    """Resolve each CTA-local barrier independently, without assigning warp roles."""
    if result.health:
        result.findings.append('TMA unknown: incomplete CTA or inconsistent clocks.')
        return
    issues: dict[int, list[WarpEvent]] = defaultdict(list)
    waits: dict[int, list[Wait]] = defaultdict(list)
    for events in rows.values():
        pending: dict[int, WarpEvent] = {}
        for event in events:
            if event.site in plan.issues:
                issues[event.payload].append(event)
            elif event.site in plan.waits:
                end = plan.waits[event.site]
                if end in pending:
                    result.findings.append(f'TMA unknown: overlapping waits on W{event.warp}.')
                    return
                pending[end] = event
            elif event.site in pending:
                begin = pending.pop(event.site)
                waits[begin.payload].append(Wait(begin, event, event.cycle - begin.cycle))
            else:
                continue
    if not issues:
        result.findings.append('TMA unknown: no issue observed in this CTA.')
        return

    # A wait can start before the issue. Its successful return must fall
    # strictly between that issue and the next issue on the same address.
    resolved: list[Visit] = []
    incomplete: set[int] = set()
    for address, fills in issues.items():
        fills.sort(key=lambda event: event.cycle)
        cycles = [event.cycle for event in fills]
        generations: list[list[Wait]] = [[] for cycle in cycles]
        for wait in waits[address]:
            index = bisect_left(cycles, wait.end.cycle)
            if index == 0 or (index < len(cycles) and wait.end.cycle == cycles[index]):
                break
            generations[index - 1].append(wait)
        else:
            if all(group and len({w.begin.warp for w in group}) == len(group) for group in generations):
                for generation, (issue, group) in enumerate(zip(fills, generations)):
                    resolved.append(Visit(f'TMA site {issue.site}', group, [[issue]],
                                          slot=address, generation=generation))
                continue
        incomplete.update(event.site for event in fills)
        result.findings.append(f'TMA barrier {address:#x} unknown: missing or ambiguous issue/wait association.')

    by_track: dict[str, list[Visit]] = defaultdict(list)
    for visit in sorted(resolved, key=lambda v: v.confirmed[0][0].cycle):
        result.visits.append(visit)
        by_track[visit.track].append(visit)
    for track, visits in by_track.items():
        if visits[0].confirmed[0][0].site in incomplete:
            continue
        tma_depth(result, track, visits)
    unmatched = waits.keys() - issues.keys()
    if unmatched:
        result.findings.append(f'{len(unmatched)} barrier address(es) with waits but no observed issue. Source unknown.')
        return
    if incomplete or result.health:
        return
    result.inference['tma'] = 'inferred'
    result.findings.append('TMA reuse unknown: release and next acquire were not recorded.')


def declared_transfers(result: Analysis, scan: StandaloneScan, op: DeclaredTransfer, rows: dict[int, list[WarpEvent]],
                       invalid: set[int], intervals: dict[tuple[int, str], list[Wait]]) -> None:
    track = op.name
    packed = op.slot_bits < 32
    issues: dict[tuple[int, int], WarpEvent] = {}
    releases: dict[tuple[int, int, int], WarpEvent] = {}
    acquired: dict[tuple[int, int], Wait] = {}
    consumed: dict[tuple[int, int, int], Wait] = {}
    counts: dict[tuple[int, str, int], int] = defaultdict(int)
    ambiguous: set[tuple[int, str, int]] = set()
    for warp in [op.producer, *op.consumers]:
        producer = warp == op.producer
        span = op.acquire if producer else op.wait
        marker = op.issue if producer else op.release
        begin = None
        for point in rows.get(warp, []):
            if point.site == marker:
                kind = 'issue' if producer else 'release'
                source = point
            elif span and point.site == span[0]:
                if begin is not None:
                    result.findings.append(f'{track} W{warp}: overlapping waits. Check success endpoints.')
                    break
                begin = point
                continue
            elif span and point.site == span[1]:
                if begin is None:
                    result.findings.append(f'{track} W{warp}: missing wait entry. Capture both boundaries.')
                    break
                kind = 'acquire' if producer else 'ready'
                source, begin = begin, None
                interval = Wait(source, point, point.cycle - source.cycle)
                intervals[warp, f'{track} {kind}'].append(interval)
            else:
                continue
            if warp in invalid or not scan.sites[source.site].has_payload:
                continue
            slot = source.payload & ((1 << op.slot_bits) - 1)
            key = warp, kind, slot
            generation = source.payload >> op.slot_bits if packed else counts[key] + int(kind == 'acquire')
            counts[key] += 1
            identity = slot, generation
            if kind == 'issue':
                duplicate = identity in issues
                issues[identity] = source
            elif kind == 'release':
                duplicate = (*identity, warp) in releases
                releases[slot, generation, warp] = source
            elif kind == 'acquire':
                duplicate = identity in acquired
                acquired[identity] = interval
            else:
                duplicate = (*identity, warp) in consumed
                consumed[slot, generation, warp] = interval
            if duplicate:
                ambiguous.add(key)
        else:
            if begin is None:
                continue
            result.findings.append(f'{track} W{warp}: missing successful wait return.')
        ambiguous.update(k for k in counts if k[0] == warp)

    if op.wait is None:
        result.findings.append(f'{track}: missing consumer wait. Bind the first check and successful return with slot.')
        return
    if not all(scan.sites[s].has_payload for s in (op.issue, op.wait[0])):
        result.findings.append(f'{track}: missing slot payload. Record slot or generation at issue and wait start.')
        return
    if not issues:
        result.findings.append(f'{track}: no usable producer issue on W{op.producer}. Check the path and slot binding.')
        return
    candidates = []
    gaps = set()
    next_issue: dict[tuple[int, int], WarpEvent] = {}
    previous: dict[int, int] = {}
    discontinuous = False
    for slot, generation in issues:
        if slot in previous:
            prior = previous[slot]
            next_issue[slot, prior] = issues[slot, generation]
            if generation != prior + 1:
                discontinuous = True
                gaps.add(f'slot {slot} discontinuous generation {prior} -> {generation}')
        previous[slot] = generation
    for (slot, generation), issue in issues.items():
        total = counts[op.producer, 'issue', slot]
        following = next_issue.get((slot, generation))
        if (op.producer, 'issue', slot) in ambiguous:
            gaps.add(f'slot {slot} ambiguous producer')
            continue
        visit = Visit(track, [], [[issue]], slot=slot, generation=generation)
        for warp in op.consumers:
            consumer = slot, generation, warp
            wait = consumed.get(consumer)
            if (wait is None or (warp, 'ready', slot) in ambiguous or wait.end.cycle < issue.cycle
                    or (following and wait.end.cycle >= following.cycle)
                    or (not packed and counts[warp, 'ready', slot] != total)):
                gaps.add(f'slot {slot} W{warp} missing or ambiguous successful wait')
                visit.missing_consumers.append(warp)
                continue
            visit.waits.append(wait)
            release = releases.get(consumer)
            if (release and release.order > wait.end.order and (warp, 'release', slot) not in ambiguous
                    and (not following or release.cycle <= following.cycle)
                    and (packed or counts[warp, 'release', slot] == total)):
                visit.releases.append(release)
        if not visit.waits:
            continue
        candidates.append(visit)
        if not following:
            continue
        if packed and following.payload >> op.slot_bits != generation + 1:
            continue
        acquire = acquired.get((slot, generation + 1))
        if (acquire and len(visit.releases) == len(op.consumers)
                and (op.producer, 'acquire', slot) not in ambiguous
                and (packed or counts[op.producer, 'acquire', slot] == total - 1)
                and issue.order < acquire.begin.order < acquire.end.order < following.order
                and max(p.cycle for p in visit.releases) <= acquire.end.cycle):
            visit.next_acquire = acquire
        else:
            gaps.add(f'slot {slot} reuse unknown, check release and next acquire')
    result.visits.extend(candidates)
    for gap in sorted(gaps):
        result.findings.append(f'{track}: {gap}. Verify slot, generation and participant coverage.')
    if discontinuous:
        result.findings.append(f'{track}: generation order is incomplete. No depth.')
        return
    if (len(candidates) != len(issues) or any(v.missing_consumers for v in candidates)
            or len(consumed) != len(issues) * len(op.consumers)):
        result.findings.append(f'{track}: incomplete consumer set. No depth. Check rotation or add generation.')
        return
    tma_depth(result, track, candidates)


def tma_depth(result: Analysis, track: str, candidates: list[Visit]) -> None:
    """Count observed fills through their last successful wait return."""
    changes = []
    for visit in candidates:
        issue = visit.confirmed[0][0]
        changes.append((issue.cycle, issue.ns, 1))
        changes.append((max(w.end.cycle for w in visit.waits), max(w.end.ns for w in visit.waits), -1))
    depth = 0
    samples = []
    entries = sorted((w for v in candidates for w in v.waits), key=lambda w: w.begin.cycle, reverse=True)
    for cycle, ns, delta in sorted(changes, key=lambda change: (change[0], -change[2])):
        while entries and entries[-1].begin.cycle <= cycle:
            entry = entries.pop()
            entry.entry_depth = depth if entry.begin.cycle < cycle else None
        depth += delta
        samples.append((ns, depth))
    result.depth(track, samples)


def analyze_cta(scan: StandaloneScan, plan: Plan, cta: Dimensions, *, records: Iterable[Warp] | None = None) -> Analysis:
    origin = plan.origin
    roles = {w: Role(plan.roles.get(w, ''), 'missing record', 0) for w in range(scan.warps_per_cta)}
    result = Analysis(cta, 'requested CTA', str(origin), {i: s.name for i, s in scan.sites.items()}, roles, scan.backend)
    rows: dict[int, list[WarpEvent]] = {}
    invalid: set[int] = set()
    intervals: dict[tuple[int, str], list[Wait]] = defaultdict(list)
    observed = set()
    sms = set()
    for record in records if records is not None else scan.warps(cta, include_events=True):
        w = record.local
        sms.add(record.sm)
        role = roles[w]
        events = record.events
        sites = {e.site_id for e in events}
        observed.update(sites)
        entry, clock, sm, end, exit_clock = scan.headers[record.index][:5]
        role.lifetime_cycles = (exit_clock - clock) & 0xffffffff
        start = scan.calibrators[sm].unwrap_entry(clock, entry)
        faults = [label for label, flag in (
            ('overflow', record.overflow), ('wrapped', record.wrapped), ('unmatched', record.unmatched),
            ('ambiguous clock', end < entry or record.index in scan.ambiguous_clock_warps or
             (events and events[-1].clock > start + role.lifetime_cycles))) if flag]
        if faults:
            invalid.add(w)
            result.health.append(f'W{w}: {", ".join(faults)}. Check boundaries, time anchors and capacity.')
            role.state = 'incomplete'
        elif not events:
            role.state = 'declared idle' if role.declared == 'idle' else 'anchors only'
        else:
            role.state = 'no bound phase observed'
        collective = sorted(plan.actions.keys() & sites)
        role.evidence = {'WGMMA': collective} if collective else {}
        for sid in sorted(plan.issues & sites):
            role.evidence[f'TMA site {sid} issue'] = [sid]
        for sid in sorted(plan.waits.keys() & sites):
            role.evidence[f'TMA site {sid} wait'] = sorted(sites & {sid, plan.waits[sid]})
        for op in plan.transfers:
            phases: dict[str, tuple[int | None, ...]] = {
                'issue': (op.issue,), 'ready': op.wait or (), 'release': (op.release,), 'acquire': op.acquire or (),
            }
            for label, bindings in phases.items():
                hits = sorted(sid for sid in bindings if sid is not None and sid in sites)
                if not hits:
                    continue
                role.evidence[f'{op.name} {label}'] = hits
        spans = sorted((v.start, v.end) for v in record.ranges)
        if any(end > start for (_, end), (start, _) in itertools.pairwise(spans)):
            result.findings.append(f'W{w}: overlapping ranges. Use the union before attributing time to phases.')
        elif not plan.automatic and not role.evidence and len(spans) == 1 and len(events) == 2:
            result.findings.append(f'W{w}: only outer range visible. Bind or capture one critical wait.')
        bound = {sid for ids in role.evidence.values() for sid in ids}
        # Skip unbound sites while retaining their positions in the original event stream.
        rows[w] = [WarpEvent(w, i, site, clock, ns - origin, payload)
                   for i, (site, ns, clock, payload, _) in enumerate(events) if site in bound]
        for sid in sorted(sites - bound):
            role.evidence.setdefault(f'site {scan.sites[sid].name}', []).append(sid)
        role.state = 'observed' if role.evidence and not faults else role.state
    if not rows:
        raise ValueError(f'No warp records for CTA {cta}')
    if len(sms) != 1:
        invalid.update(rows)
        result.health.append('Different SM clock domains in CTA. Check launch boundaries.')
    else:
        result.unseen_sites = sorted(scan.sites.keys() - observed)
    for w in roles.keys() - rows.keys():
        result.health.append(f'W{w}: missing record. Check capture coverage.')
    uncovered = [w for w, role in roles.items() if role.state == 'anchors only']
    result.findings.extend([f'W{uncovered}: anchors only. Check another active CTA before adding probes.']
                           if uncovered else [])
    if plan.automatic:
        result.inference = dict(wgmma='unknown', wgmma_issue='unknown', tma='unknown', tma_reuse='unknown')
        result.findings.extend(f'Async unknown: {reason}' for reason in plan.unknown)
    collectives(result, plan.actions, rows, invalid)
    if plan.issues:
        infer_tma(result, plan, rows)
    for visit in result.visits:
        label = visit.track if visit.keep is not None else f'{visit.track} ready'
        for wait in visit.waits:
            intervals[wait.begin.warp, label].append(wait)
    for op in plan.transfers:
        declared_transfers(result, scan, op, rows, invalid, intervals)
    if plan.automatic:
        complete = {depth.track for depth in result.depths}
        groups = {f'WG{w // 4}' for w, role in roles.items() if 'WGMMA' in role.evidence}
        if groups and groups <= complete and groups <= {v.track for v in result.visits if v.keep is not None}:
            result.inference['wgmma'] = 'inferred'
            if groups <= {v.track for v in result.visits if v.first_mma}:
                result.inference['wgmma_issue'] = 'inferred'
            else:
                result.findings.append('WGMMA first issue unknown: no confirmed first MMA boundary.')
        elif plan.actions:
            result.findings.append('WGMMA unknown: missing or inconsistent warpgroup histories.')
    intervals.update({(w, 'all'): [] for w in rows})
    for (warp, name), waits in list(intervals.items()):
        if not waits or warp in invalid:
            continue
        if name != 'all':
            intervals[warp, 'all'].extend(waits)
        else:
            waits.sort(key=lambda w: w.begin.order)
        covered = 0
        previous = waits[0].begin.cycle
        for wait in waits:
            begin, end = wait.begin.cycle, wait.end.cycle
            if end > previous:
                covered += end - max(begin, previous)
                previous = end
        roles[warp].wait_cycles[name] = covered
        if name == 'all' and covered < sum(w.cycles for w in waits):
            result.findings.append(f'W{warp}: overlapping waits. Use the union, check crossed boundaries.')
    if result.visits:
        return result
    result.findings.append('No resolved waits. Check site coverage and successful wait boundaries.')
    return result


def select_cta(scan: StandaloneScan, plan: Plan, cta: Dimensions | None) -> Analysis:
    if cta is not None:
        return analyze_cta(scan, plan, cta)
    best = None
    gx, gy, gz = scan.grid
    for index in range(gx * gy * gz):
        start = index * scan.warps_per_cta
        if not any(h[0] for h in scan.headers[start:start + scan.warps_per_cta]):
            continue
        candidate = analyze_cta(scan, plan, (index % gx, index // gx % gy, index // (gx * gy)))
        if plan.automatic:
            if not plan.actions and not plan.issues:
                candidate.selection = 'first recorded CTA, async dependencies unknown'
                return candidate
            tma_complete = not plan.issues or candidate.inference['tma'] == 'inferred'
            groups_complete = not plan.actions or candidate.inference['wgmma'] == 'inferred'
        else:
            complete = {d.track for d in candidate.depths}
            groups = {f'WG{w // 4}' for w, role in candidate.roles.items() if 'WGMMA' in role.evidence}
            tma_complete = all(op.name in complete for op in plan.transfers)
            groups_complete = not plan.actions or bool(groups) and groups <= complete
        if candidate.visits and not candidate.health and tma_complete and groups_complete:
            candidate.selection = 'first active CTA with complete depth evidence'
            return candidate
        if best is None or len(candidate.visits) > len(best.visits):
            best = candidate
    if best is None:
        raise ValueError('No recorded CTAs')
    best.selection = 'partial coverage, most resolved visits'
    return best


def summarize_async_waits(analysis: Analysis) -> list[dict[str, object]]:
    """Partition each resolved consumer wait at observed issue/commit and slot boundaries."""
    reuse = {(v.track, v.slot, v.generation + 1): v.next_acquire for v in analysis.visits
             if v.generation is not None and v.releases and v.next_acquire is not None}
    samples: dict[tuple[str, int], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    visit_ids: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, visit in enumerate(analysis.visits):
        acquire = reuse.get((visit.track, visit.slot, visit.generation)) if visit.generation is not None else None
        # The last confirmed group can have four different commit clocks.
        marker = max(p.cycle for p in visit.confirmed[-1]) if visit.confirmed else None
        for wait in visit.waits:
            parts = samples[visit.track, wait.begin.warp]
            visit_ids[visit.track, wait.begin.warp].append(index)
            parts['wait_cycles'].append(wait.cycles)
            if marker is None:
                parts['uncovered'].append(wait.cycles)
                continue
            begin, end = wait.begin.cycle, wait.end.cycle
            cap = min(marker, end)
            before = max(0, cap - begin)
            after = wait.cycles - before
            parts['after_marker'].append(after)
            if end >= marker:
                # Per-visit decomposition: total_span = hidden + exposed,
                # where exposed = pre_issue_wait + post_issue_wait (== wait.cycles).
                hidden = max(0, begin - marker)
                pre_issue = max(0, marker - begin)
                post_issue = max(0, end - max(marker, begin))
                exposed = pre_issue + post_issue
                parts['total_span'].append(hidden + exposed)
                parts['hidden'].append(hidden)
                parts['pre_issue_wait'].append(pre_issue)
                parts['post_issue_wait'].append(post_issue)
                parts['exposed'].append(exposed)
            if acquire is None or not acquire.begin.cycle <= acquire.end.cycle <= marker:
                parts['before_marker'].append(before)
            else:
                waiting = max(0, min(cap, acquire.end.cycle) - max(begin, acquire.begin.cycle))
                gap = max(0, cap - max(begin, acquire.end.cycle))
                parts['waiting_slot'].append(waiting)
                parts['slot_to_marker'].append(gap)
                parts['uncovered'].append(before - waiting - gap)
    summary: list[dict[str, object]] = []
    for (track, warp), parts in sorted(samples.items()):
        stats: dict[str, object] = {
            name: dict(visits=len(values), p50=median(values), max=max(values))
            for name, values in parts.items()
        }
        if parts.get('total_span'):
            tot_sum = sum(parts['total_span'])
            exp_sum = sum(parts['exposed'])
            hid_sum = sum(parts['hidden'])
            stats['decomposition'] = dict(
                basis='observed_marker_to_wait_return',
                visits=len(parts['total_span']),
                total_span_p50=median(parts['total_span']),
                hidden_p50=median(parts['hidden']),
                pre_issue_wait_p50=median(parts['pre_issue_wait']),
                post_issue_wait_p50=median(parts['post_issue_wait']),
                exposed_p50=median(parts['exposed']),
                hidden_pct=round(100.0 * hid_sum / tot_sum, 1) if tot_sum > 0 else 0.0,
                exposed_pct=round(100.0 * exp_sum / tot_sum, 1) if tot_sum > 0 else 0.0,
            )
        durations = parts['wait_cycles']
        indices = visit_ids[track, warp]
        # Keep the original CTA-wide --visit index, even for interleaved tracks.
        typical = min(range(len(durations)), key=lambda i: abs(durations[i] - median(durations)))
        longest = durations.index(max(durations))
        summary.append(dict(track=track, warp=warp, visits=len(durations), representative_visit=indices[typical],
                            max_wait_visit=indices[longest], **stats))
    return summary


def summarize_async_tracks(scan: StandaloneScan, cta: Dimensions | None = None) -> dict[str, object] | None:
    """Compact per-track async in-flight depth and wait decomposition for summary.json and --agent."""
    if 'async_bindings' not in scan.report:
        return None
    try:
        bindings = Plan(scan, None)
        if not (bindings.actions or bindings.transfers or bindings.issues or bindings.waits):
            return None
        analysis = select_cta(scan, bindings, cta)
    except ValueError:
        return None

    waits_by_track: dict[str, list[dict[str, object]]] = {}
    for row in summarize_async_waits(analysis):
        waits_by_track.setdefault(str(row['track']), []).append(row)

    depths_by_track = {d.track: d for d in analysis.depths}
    track_names = list(depths_by_track.keys()) + [t for t in sorted(waits_by_track) if t not in depths_by_track]
    if not track_names:
        return None

    tracks: dict[str, dict[str, object]] = {}
    for name in track_names:
        row_out: dict[str, object] = {}
        depth = depths_by_track.get(name)
        if depth is not None:
            row_out['peak_in_flight'] = depth.peak
            row_out['mean_in_flight'] = round(depth.mean, 2) if depth.mean is not None else None
        track_rows = waits_by_track.get(name)
        if track_rows:
            p50s: list[float] = []
            maxes: list[int] = []
            visits_max = 0
            decomp_rows: list[dict[str, object]] = []
            for w in track_rows:
                v = w.get('visits')
                if isinstance(v, int):
                    visits_max = max(visits_max, v)
                wc = w.get('wait_cycles')
                if isinstance(wc, dict):
                    p50_val = wc.get('p50')
                    max_val = wc.get('max')
                    if isinstance(p50_val, (int, float)):
                        p50s.append(float(p50_val))
                    if isinstance(max_val, (int, float)):
                        maxes.append(int(max_val))
                dec = w.get('decomposition')
                if isinstance(dec, dict):
                    decomp_rows.append(dec)
            row_out['visits'] = visits_max
            row_out['wait_p50_cycles'] = round(max(p50s), 1) if p50s else None
            row_out['wait_max_cycles'] = max(maxes) if maxes else None
            if decomp_rows:
                # Pick the warp with the largest exposed wait (bottleneck warp on this track).
                worst = max(decomp_rows, key=lambda d: float(d.get('exposed_p50', 0)))  # type: ignore[arg-type]
                row_out['wait_decomposition'] = worst
        tracks[name] = row_out
    return dict(
        cta=list(analysis.cta),
        selection=analysis.selection,
        inference=analysis.inference,
        tracks=tracks,
        findings=analysis.findings[:3],
    )
