"""Grade how far a recorded interval can be attributed to the instructions between its probes.

A warp keeps issuing after ``BAR.SYNC.DEFER_BLOCKING``. It waits at the first instruction that
cannot pass the pending barrier. A probe reads its clock first and stores the record later. On
SM90 the clock can pass the barrier. The store cannot. A store ahead of the code that would have
waited therefore pulls the whole wait forward to itself.

Both clocks still enclose real time, so an interval is wrong only when the wait has moved across
one of them. Take the store of a probe at P and a later clock at Q.

- **P closes an interval.** The wait still follows this clock. The interval keeps its meaning.
- **P opens an interval.** The interval holds the wait, as it does in the original kernel if the
  original wait came before Q. Code between P and that wait now runs after it instead of during
  it. This adds at most the time of those instructions, so the interval is bounded. If the
  instruction at P itself waits, nothing changes.
- **Q closes an interval.** If the original code can reach Q without waiting, the wait belongs
  after Q and now falls before it. The interval gains an unknown wait.
- **Q opens an interval.** For the same reason the interval has lost that wait.

Only the store location matters, so one rule covers every schedule. An immediate probe stores
right after its own clock. A pair, interleaved or not, stores at or after its second clock. A sunk
probe stores before the next site. Sites that share a PC run in turn, and only the first clock
precedes the first store. The audit in patched.json records these locations.

In an H100 control the interval from A to B held 16 additions and measured 1,755 cycles with
immediate probes. The wait belonged after B, so B is unknown on both sides. Storing both records
after the instruction that waits gave 72 cycles, and both clocks are measured. See
docs/LOW_PERTURBATION_PLAN.md.

The grade covers attribution. Probe cost and other lost overlap need paired whole-kernel runs.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Literal, NamedTuple, cast

from .work_kind import RecordedCode

Grade = Literal['measured', 'bounded', 'unknown']


class EndpointGrade(NamedTuple):
    grade: Grade
    reason: str | None


class SiteTrust(NamedTuple):
    opens: EndpointGrade
    closes: EndpointGrade


def _unknown(opens: str, closes: str | None = None) -> SiteTrust:
    return SiteTrust(EndpointGrade('unknown', opens), EndpointGrade('unknown', closes or opens))


def _moved_waits(code: RecordedCode, probes: Mapping[int, Mapping[str, object]]) -> dict[int, set[int]]:
    """Barriers by PC whose wait an earlier probe store can take although the original code waits later."""
    moved: dict[int, set[int]] = defaultdict(set)
    for store, probe in probes.items():
        origins = set(cast(list[int], probe['pending']))
        if probe['store'] is None or not origins:
            continue
        reached: set[int] = set()
        work = [store]
        while work:
            pc = work.pop()
            if pc not in code.successors:
                # The targets are not recorded. The same barrier can reach any of these PCs.
                for other, live in code.pending.items():
                    moved[other] |= origins & live
                break
            # A guarded instruction can be skipped, so it does not end the search.
            if code.rows[pc].predicate is None and code.barrier_effect[pc] == 'block':
                continue
            found = code.successors[pc] - reached
            reached |= found
            work.extend(found)
        for pc in reached:
            moved[pc] |= origins
    return moved


def site_trust(report: Mapping[str, object]) -> dict[int, SiteTrust]:
    """Grade each site as the opening and as the closing boundary of an interval."""
    entries = cast(list[Mapping[str, object]], report['sites'])
    code = RecordedCode(cast(Mapping[str, object] | None, report.get('sass')))
    audit = cast(Mapping[str, object], report.get('probe_barriers', {}))
    probes = {int(pc): probe for pc, probe in cast(
        Mapping[int | str, Mapping[str, object]], audit['boundaries']).items()} if audit.get('version') == 1 else {}
    schedule = cast(Mapping[str, list[Mapping[str, object]]], report.get('probe_schedule', {}))
    sunk = {item['site_id'] for item in schedule.get('sunk', ())}
    shared = {member: group['physical_site_id'] for group in schedule.get('shared_boundaries', ())
              for member in cast(list[int], group['logical_site_ids'])}
    moved = _moved_waits(code, probes)

    def grade(site: Mapping[str, object]) -> SiteTrust:
        site_id, pc = site['site_id'], cast(int, site.get('original_pc'))
        pending, probe = code.pending.get(pc), probes.get(pc)
        if report.get('backend') == 'source_sm_clock':
            return _unknown('Source recording recompiled the kernel, so its probes have no original SASS')
        elif not code.barrier_effect or 'window_shift_insns' not in site or (pending and probe is None):
            return _unknown('No barrier audit for this probe. ' + (
                'Capture again with the current AIKET' if report.get('record_mode', 'timeline') == 'timeline'
                else 'Use the timeline record mode to get one'))
        opens = closes = EndpointGrade('measured', None)
        if pending and probe is not None:
            barrier = f'{min(moved[pc] or pending):#x}'
            if moved[pc] or probe['sample'] != shared.get(site_id, site_id):
                return _unknown(f'An earlier probe can take the wait for barrier {barrier} out of this interval',
                                f'An earlier probe can pull the wait for barrier {barrier} into this interval')
            # H100 tests cover the plain ELECT and CS2R prefix. A sunk clock uses its own stall count.
            elif report['arch'] != 90 or site['phase'] == 'sync' or site_id in sunk or site.get('reclaimed_scoreboard'):
                return _unknown(f'This clock can run before or after the wait for barrier {barrier}')
            elif probe['store'] is not None and (
                    code.rows[pc].predicate is not None or code.barrier_effect[pc] != 'block'):
                opens = EndpointGrade('bounded', f'This probe waits for barrier {barrier} first, '
                                                 'so the next instructions no longer overlap that wait')
        if site.get('reclaimed_scoreboard'):
            wait = f'This probe waits for scoreboard {site["scoreboard_slot"]} before its clock, so a later wait can be'
            return _unknown(f'{wait} missing here', f'{wait} counted here')
        if count := cast(int, site['window_shift_insns']):
            distance = (f'{abs(count)} instruction{"s" * (abs(count) > 1)} {"after" if count > 0 else "before"} '
                        f'the requested {cast(int, site["requested_pc"]):#x}')
            opens, closes = EndpointGrade('bounded', f'Starts {distance}'), EndpointGrade('bounded', f'Ends {distance}')
        return SiteTrust(opens, closes)

    return {cast(int, site['site_id']): grade(site) for site in entries}


def interval_grade(trust: Mapping[int, SiteTrust], start_site: int, end_site: int, *,
                   reliable: bool = True) -> EndpointGrade:
    """Combine both endpoints. Unreliable warp records override any site grade."""
    if not reliable:
        return EndpointGrade('unknown', 'Incomplete or ambiguous warp records')
    order: tuple[Grade, ...] = ('measured', 'bounded', 'unknown')
    opens, closes = trust[start_site].opens, trust[end_site].closes
    return max(opens, closes, key=lambda endpoint: order.index(endpoint.grade))
