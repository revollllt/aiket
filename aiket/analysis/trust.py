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

A scoreboard can move a wait in the same way. The cursor update of a probe waits until its store
has read its registers, so it waits for a scoreboard slot. The splicer picks a slot that holds no
register. Some instructions, such as ``UTMACMDFLUSH`` and fences, hold a slot and name no register,
so the probe can share theirs and then waits for them too. That wait is inside the interval that
the probe opens, so it is at most as long as that interval. This is why both this interval and a
later one that may have lost the wait are bounded and not unknown.

The grade covers attribution. Probe cost and other lost overlap need paired whole-kernel runs.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Set
import re
from typing import Literal, NamedTuple, cast

from .work_kind import RecordedCode
from ..isa.common import Control, split_instruction_guard

Grade = Literal['measured', 'bounded', 'unknown']


class EndpointGrade(NamedTuple):
    grade: Grade
    reason: str | None


class SiteTrust(NamedTuple):
    opens: EndpointGrade
    closes: EndpointGrade


def weakest(*grades: EndpointGrade) -> EndpointGrade:
    """The weakest grade decides, and it brings its own reason."""
    order: tuple[Grade, ...] = ('measured', 'bounded', 'unknown')
    return max(grades, key=lambda endpoint: order.index(endpoint.grade))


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


def _awaits(code: RecordedCode, pc: int, slot: int) -> bool:
    """The instruction waits until the slot is empty. DEPBAR names its slot outside the wait mask."""
    return bool(Control.from_word(int(code.words[pc][0], 16)).wait_mask >> slot & 1
                or re.search(rf'\bDEPBAR\.LE SB{slot}, 0x0\b', code.rows[pc].text))


def _released(code: RecordedCode, pc: int, slot: int) -> bool:
    """A guarded instruction can be skipped, so only an unguarded wait proves that the slot is empty."""
    return code.rows[pc].predicate is None and _awaits(code, pc, slot)


def _reach(code: RecordedCode, start: int, stops: Set[int]) -> set[int]:
    """PCs that the code can reach after start, up to and including the first stop on each path."""
    found: set[int] = set()
    work = [start]
    while work:
        fresh = code.successors[work.pop()] - found
        found |= fresh
        work.extend(fresh - stops)
    return found


def _holders(code: RecordedCode, slots: Set[int]) -> dict[int, set[int]]:
    """The given scoreboard slots that each instruction starts to hold."""
    controls = {pc: Control.from_word(int(word, 16)) for pc, (word, _) in code.words.items()}
    return {pc: held for pc, control in controls.items()
            if (held := slots & {control.read_barrier, control.write_barrier})}


def _held_slots(code: RecordedCode, holders: Mapping[int, Set[int]]) -> dict[int, set[tuple[int, int]]] | None:
    """Slots that may still be held before each PC, with the PC that holds them. None without complete control flow."""
    held: dict[int, set[tuple[int, int]]] = {}
    work: list[tuple[int, set[tuple[int, int]]]] = [(min(code.rows), set())]
    while work:
        pc, incoming = work.pop()
        if pc in held and incoming <= held[pc]:
            continue
        elif pc not in code.successors:
            return None
        held[pc] = held.get(pc, set()) | incoming
        outgoing = {(slot, holder) for slot, holder in held[pc] if not _released(code, pc, slot)}
        outgoing |= {(slot, pc) for slot in holders.get(pc, ())}
        work.extend((target, outgoing) for target in code.successors[pc])
    return held


def _store_pcs(report: Mapping[str, object]) -> dict[int, int] | None:
    """Original PC of the first store of each probe that does not store at its own clock. None if it is not recorded."""
    schedule = cast(Mapping[str, list[Mapping[str, object]]], report.get('probe_schedule', {}))
    emitted = {site: min(cast(list[int], pair['store_pcs']))
               for pair in schedule.get('pairs', ()) for site in cast(list[int], pair['site_ids'])}
    emitted.update({cast(int, item['site_id']): cast(int, item['store_pc']) for item in schedule.get('sunk', ())})
    if emitted and 'probe_layout' not in report:
        return None
    layout = cast(Mapping[str, Mapping[int | str, tuple[int, int]]], report.get('probe_layout', {'insertions': {}}))
    return {site: int(pc) for site, store in emitted.items()
            for pc, (start, count) in layout['insertions'].items() if start <= store < start + 16 * count}


def _shared_slots(report: Mapping[str, object], code: RecordedCode) -> dict[int, SiteTrust]:
    """Grades for the sites around a probe that also waits for a scoreboard slot of the original code."""
    sites = {cast(int, site['site_id']): site for site in cast(list[Mapping[str, object]], report['sites'])
             if 'scoreboard_slot' in site}
    slots = {site: cast(int, row['scoreboard_slot']) for site, row in sites.items()}
    pcs = {site: cast(int, row['original_pc']) for site, row in sites.items()}
    holders = _holders(code, set(slots.values()))
    if not holders:
        return {}
    held, stores = _held_slots(code, holders), _store_pcs(report)
    if held is None or stores is None:
        # The splicer avoided every slot that holds a register. Only the others stay in doubt.
        unnamed = {slot: pc for pc, starts in holders.items() for slot in starts
                   if not re.search(r'\bU?[RP][0-9]', split_instruction_guard(code.rows[pc].text)[1])}
        return {site: _unknown(
            f'The recorded {"control flow" if held is None else "probe layout"} is incomplete, so '
            f'{_name(code, unnamed[slot])} may still hold scoreboard {slot} here, and this probe would then wait for it')
            for site, slot in slots.items() if slot in unnamed}
    # Several sites can share a PC. The interval after it belongs to the last one. Clock anchors are not events.
    last = {pcs[site]: site for site in sorted(sites) if sites[site]['phase'] != 'sync'}
    inside = {pc: {pc} | _reach(code, pc, last.keys()) - last.keys() for pc in last}
    releases = {slot: {pc for pc in code.rows if _released(code, pc, slot)} for slot in set(slots.values())}
    measured = EndpointGrade('measured', None)
    grades = dict.fromkeys(sites, SiteTrust(measured, measured))
    for site, slot in slots.items():
        store = stores.get(site, pcs[site])
        sources = [pc for held_slot, pc in held.get(store, ()) if held_slot == slot]
        # Nothing moves when the original instruction at the store waits for the slot itself.
        if not sources or _released(code, store, slot):
            continue
        reached = _reach(code, store, releases[slot])
        later = [other for other, pc in pcs.items() if pc in reached]
        wait = f'scoreboard {slot}, which {_name(code, min(sources))} can still hold'
        opens = EndpointGrade('bounded', f'This interval includes a probe wait for {wait}. ' + (
            'That wait can belong to a later interval' if later else 'The next instructions no longer overlap it'))
        # Each interval that contains the store takes the wait.
        around = [last[pc] for pc, code_pcs in inside.items() if store in code_pcs]
        for opener in [site] if store == pcs[site] and sites[site]['phase'] != 'sync' else around:
            grades[opener] = grades[opener]._replace(opens=weakest(grades[opener].opens, opens))
        for other in later:
            effect = f'An earlier probe already waits for {wait}. That wait can be '
            opens, closes = grades[other]
            # The interval loses the wait only if some instruction in it would have waited.
            if any(_awaits(code, pc, slot) for pc in inside.get(pcs[other], ())):
                opens = weakest(opens, EndpointGrade('bounded', effect + 'missing here'))
            # Only a named range can hold an earlier probe. Adjacent events have none between them.
            if sites[other]['phase'] in ('end', 'pop'):
                closes = weakest(closes, EndpointGrade('bounded', effect + 'counted here'))
            grades[other] = SiteTrust(opens, closes)
    return grades


def _name(code: RecordedCode, pc: int) -> str:
    return f'{code.rows[pc].opcode} at {pc:#x}'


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
    slots = _shared_slots(report, code)

    def grade(site: Mapping[str, object]) -> SiteTrust:
        site_id, pc = cast(int, site['site_id']), cast(int, site.get('original_pc'))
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
        if site_id in slots:
            opens, closes = weakest(opens, slots[site_id].opens), weakest(closes, slots[site_id].closes)
        return SiteTrust(opens, closes)

    return {cast(int, site['site_id']): grade(site) for site in entries}


def interval_grade(trust: Mapping[int, SiteTrust], start_site: int, end_site: int, *,
                   reliable: bool = True) -> EndpointGrade:
    """Combine both endpoints. Unreliable warp records override any site grade."""
    if not reliable:
        return EndpointGrade('unknown', 'Incomplete or ambiguous warp records')
    return weakest(trust[start_site].opens, trust[end_site].closes)
