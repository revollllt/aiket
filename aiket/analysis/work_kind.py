"""Classify the original SASS between recorded sites by the kind of work it does.

Only opcodes, control flow and resolved async actions decide a kind. Names never do. The first
matching rule wins.

1. wait     The opening site begins a resolved WGMMA or TMA wait.
2. compute  The code issues an MMA, or repeats floating point math in a loop. A WGMMA wait after
            its own MMA is part of that compute.
3. wait     Every path into the closing site ends in a blocking wait. Straight-line math before
            it is bounded. The wait is not.
4. compute  Any other floating point math.
5. move     A TMA, bulk or asynchronous copy, with any wait for a free slot before it.
6. wait     A blocking wait or a polling loop anywhere else. Loads next to one usually read
            flags or task descriptors.
7. move     Ordinary loads, stores and atomics. Constant bank loads do not count.
8. control  Branches, calls or warp reconvergence.
9. other    Integer, predicate and register setup.

A single test of a barrier phase returns at once, so it is a wait only inside a loop that repeats
it. A deferred CTA barrier is no wait of this interval when every instruction up to the closing
clock can pass it. The next interval then holds the wait.

This is the only definition of a wait. ``Work.only_waits`` selects the intervals that findings.py
compares: the wait kind, and a move by rule 5 that also holds a wait.

The code between two adjacent events is every path from one site to the other that passes no
other recorded site, so loops, cold stubs and helpers count and skipped blocks do not. A kind is
unknown when the capture has no SASS, or when a path leaves the recorded control flow.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Set
import re
from typing import Literal, NamedTuple, cast

from ..isa.common import (
    DISABLED_GUARDS, PredicateInstruction, decode_predicate_instruction, split_instruction_guard,
)
from ..isa.flow import control_flow
from ..isa.opcodes import (
    ASYNC_MEM_TRANSFER_FAMILIES, CALL_RET_CONTROL_FAMILIES, FALLTHROUGH_FAMILIES, MMA_FAMILIES,
    ORDINARY_ATOMIC_FAMILIES, ORDINARY_CONTROL_FAMILIES, ORDINARY_MEM_LOAD_FAMILIES, ORDINARY_RED_FAMILIES,
    ORDINARY_STORE_FAMILIES, QUALIFIED_CALL_RET_OPCODES,
)

WorkKind = Literal['compute', 'move', 'wait', 'control', 'other', 'unknown']


class Work(NamedTuple):
    """What the code between two events does."""

    kind: WorkKind
    waits: bool = False  # It holds a blocking wait.
    transfers: bool = False  # It issues a TMA, bulk or asynchronous copy.

    @property
    def only_waits(self) -> bool:
        """An unusually long time here is a wait, or a transfer that could not issue."""
        return self.kind == 'wait' or self.kind == 'move' and self.waits


# Conversions to and from integers, comparisons and selects do not make a region compute.
FP_MATH_FAMILIES = frozenset({
    'FADD', 'FADD2', 'FMUL', 'FFMA', 'FMNMX', 'FRND', 'FSWZADD', 'MUFU', 'F2F', 'F2FP',
    'HADD2', 'HMUL2', 'HFMA2', 'HMNMX2', 'DADD', 'DMUL', 'DFMA', 'FHADD', 'FHFMA',
    'UFADD', 'UFMUL', 'UFFMA', 'UFMNMX', 'UFRND', 'UFHADD', 'UFHFMA', 'UF2F', 'UF2FP',
})
CHANGE_FAMILIES = ORDINARY_STORE_FAMILIES | ORDINARY_ATOMIC_FAMILIES | ORDINARY_RED_FAMILIES
WORK_FAMILIES = FP_MATH_FAMILIES | MMA_FAMILIES | ASYNC_MEM_TRANSFER_FAMILIES | CHANGE_FAMILIES
CONTROL_FAMILIES = ORDINARY_CONTROL_FAMILIES | CALL_RET_CONTROL_FAMILIES | {'WARPSYNC'}
# Code that tests the result of a wait, or completes a fence, before the closing site.
WAIT_TAIL_FAMILIES = CONTROL_FAMILIES | {
    'NOP', 'YIELD', 'ENDCOLLECTIVE', 'CCTL', 'ERRBAR', 'CGAERRBAR', 'ISETP', 'UISETP', 'PLOP3', 'UPLOP3',
}
DEFERRED_BARRIER = 'BAR.SYNC.DEFER_BLOCKING'
# A CTA fence only orders shared memory. Wider ones wait for memory outside the SM.
BLOCKING_WAIT = re.compile(r'(?:BAR\.SYNC|WARPGROUP\.DEPBAR|DEPBAR|MEMBAR(?!.*\.CTA)|NANOSLEEP'
                           r'|SYNCS\.PHASECHK\..*TRYWAIT|UCGABAR_WAIT|USETMAXREG\.TRY_ALLOC)(?:\.|$)')
PHASE_TEST = 'SYNCS.PHASECHK'  # Without TRYWAIT it reports the phase and returns.


class RecordedCode:
    """Original instructions, control flow and issue constraints stored in patched.json.

    ``successors`` has no entry for a transfer whose targets the table does not record.
    ``words``, ``barrier_effect`` and ``pending`` are empty without encoded control fields.
    """

    def __init__(self, table: Mapping[str, object] | None) -> None:
        fields = cast(Mapping[str, Mapping[int | str, object]],
                      table if table is not None and table.get('version') == 1 else {'instructions': {}})
        encoding = cast(Mapping[str, Mapping[int | str, object]], fields.get('encoding', {}))
        encoding = encoding if encoding.get('version') == 1 else {}
        words = self.words = {int(pc): cast(tuple[str, int], word) for pc, word in encoding.get('words', {}).items()}
        forms = cast(list[Mapping[str, str]], encoding.get('forms', []))
        # Deferred CTA barriers that may still be pending before each PC, and how it reacts to one.
        self.pending = {int(pc): frozenset(cast(list[int], origins))
                        for pc, origins in encoding.get('pending', {}).items()}
        self.barrier_effect = {pc: forms[form]['deferred_barrier'] for pc, (_, form) in words.items()}
        self.rows: dict[int, PredicateInstruction] = {}
        for key, assembly in fields['instructions'].items():
            pc, text = int(key), cast(str, assembly)
            guard, body = split_instruction_guard(text)
            # An instruction behind a false guard never runs.
            opcode = 'NOP' if guard in DISABLED_GUARDS else body.split()[0]
            family = opcode.partition('.')[0]
            if words and (family in ORDINARY_CONTROL_FAMILIES or opcode in QUALIFIED_CALL_RET_OPCODES
                          or opcode == 'WARPSYNC.COLLECTIVE'):
                self.rows[pc] = decode_predicate_instruction(pc, int(words[pc][0], 16), text)
                continue
            flow = 'fallthrough' if family in FALLTHROUGH_FAMILIES and opcode != 'WARPSYNC.COLLECTIVE' else 'unresolved'
            word = int(words[pc][0], 16) if words else 0
            self.rows[pc] = PredicateInstruction(pc, word, text, frozenset(), frozenset(), guard, None, flow, opcode)
        # The table does not record the targets of an indirect branch.
        resolved = all(row.flow != 'unresolved' and row.family != 'BRX' for row in self.rows.values())
        self.successors: Mapping[int, Set[int]] = {
            pc: {pc + 16} & self.rows.keys() for pc, row in self.rows.items() if row.flow == 'fallthrough'}
        if self.rows and resolved:
            self.successors = control_flow(list(self.rows.values()))
        self.predecessors: dict[int, set[int]] = {pc: set() for pc in self.rows}
        for pc, targets in self.successors.items():
            for target in targets:
                self.predecessors[target].add(pc)


class WorkKinds:
    """Kinds of the intervals between the sites of one instrumented layout."""

    def __init__(self, report: Mapping[str, object], table: Mapping[str, object] | None,
                 wait_sites: Set[int]) -> None:
        """``wait_sites`` are the sites that begin a resolved WGMMA or TMA wait."""
        self.code = RecordedCode(table)
        self.wait_sites = wait_sites
        # H100 tests show that the clock of a probe passes a pending barrier. No SM120 test does.
        self.clock_passes_barrier = report.get('arch') == 90
        self.pcs: dict[int, int] = {}
        self.cuts: set[int] = set()
        for site in cast(list[Mapping[str, object]], report['sites']):
            if site.get('original_pc') is None:
                continue
            pc = self.pcs[cast(int, site['site_id'])] = cast(int, site['original_pc'])
            # Clock anchors are not events.
            if site.get('phase') != 'sync':
                self.cuts.add(pc)

    def work(self, start: int, stop: int) -> Work:
        """The warp recorded no other site between these two events."""
        return self._between(start, stop, self.cuts)

    def adjacent(self, start: int, stop: int) -> WorkKind:
        return self.work(start, stop).kind

    def named(self, pairs: Iterable[tuple[int, int]]) -> WorkKind:
        """A named range can enclose other sites and can have several pairs of its own."""
        kinds = {self._between(start, stop, {self.pcs[site] for site in (start, stop) if site in self.pcs}).kind
                 for start, stop in pairs}
        order: tuple[WorkKind, ...] = ('unknown', 'compute', 'move', 'wait', 'control', 'other')
        return next(kind for kind in order if kind in kinds)

    def _between(self, start: int, stop: int, cuts: Set[int]) -> Work:
        if start in self.wait_sites:
            return Work('wait', waits=True)
        elif start not in self.pcs or stop not in self.pcs:
            return Work('unknown')
        begin, end = self.pcs[start], self.pcs[stop]
        if begin == end and start < stop:
            return Work('other')  # Probes at one PC run in site order. No original instruction separates them.
        region = self._region(begin, end, cuts)
        return self._classify(region, begin, end) if region else Work('unknown')

    def _region(self, start: int, stop: int, cuts: Set[int]) -> set[int]:
        """PCs on any path from start to stop that passes no cut. Empty if none is established."""
        code = self.code
        if start not in code.rows or stop not in code.rows:
            return set()
        ahead = {start}
        work = [start]
        while work:
            pc = work.pop()
            if pc not in code.successors:
                return set()
            found = code.successors[pc] - cuts - ahead
            ahead |= found
            work.extend(found)
        return self._behind(stop, ahead, start)

    def _behind(self, stop: int, within: Set[int], origin: int) -> set[int]:
        """PCs in the given set that lead to stop. The search does not continue behind origin."""
        found = self.code.predecessors[stop] & within
        work = list(found - {origin})
        while work:
            fresh = (self.code.predecessors[work.pop()] & within) - found
            found |= fresh
            work.extend(fresh - {origin})
        return found

    def _loops(self, region: Set[int], start: int) -> Iterator[Set[int]]:
        """Natural loop bodies inside a region, one for each backward edge."""
        for tail in region:
            for head in self.code.successors[tail] & region:
                if head > tail:
                    continue
                body = {head, tail} | (self._behind(tail, region, head) if head != tail else set())
                # A cold stub also jumps back, but the path into it does not pass its target.
                if start not in body:
                    yield body

    def _polled(self, region: Set[int], start: int) -> set[str]:
        """Addresses that some loop only loads or tests again, without changing them or doing other work."""
        polled: set[str] = set()
        for body in self._loops(region, start):
            rows = [self.code.rows[pc] for pc in body]
            if any(row.family in WORK_FAMILIES for row in rows):
                continue
            addresses = {_address(row) for row in rows if _reads_flag(row)}
            written = {row.operands[0] for row in rows if row.operands}
            if written.isdisjoint(re.findall(r'U?R[0-9]+', ' '.join(addresses))):
                polled |= addresses
        return polled

    def _deferred(self, region: Set[int], waits: Set[int]) -> set[int]:
        """Deferred barriers that no instruction before the closing clock can wait for.

        ``pending`` is no proof. It also lists a barrier that only some paths leave pending, or that a
        guarded instruction may already have waited for.
        """
        code = self.code
        deferred: set[int] = set()
        for barrier in waits:
            if not self.clock_passes_barrier or code.rows[barrier].opcode != DEFERRED_BARRIER:
                continue
            following: set[int] = set()
            work = [barrier]
            while work:
                fresh = (code.successors[work.pop()] & region) - following
                following |= fresh
                work.extend(fresh)
            if all(code.barrier_effect.get(pc) in ('pass', 'exempt') for pc in following):
                deferred.add(barrier)
        return deferred

    def _classify(self, region: Set[int], start: int, stop: int) -> Work:
        code = self.code
        families = {code.rows[pc].family for pc in region}
        if families & MMA_FAMILIES:
            return Work('compute')
        # An integer division takes the reciprocal of a rounded-up conversion. That is not FP math.
        divisors = {code.rows[pc].operands[0] for pc in region if re.fullmatch(r'I2F.*\.RP', code.rows[pc].opcode)}
        math = {pc for pc in region if code.rows[pc].family in FP_MATH_FAMILIES and not (
            code.rows[pc].opcode == 'MUFU.RCP' and code.rows[pc].operands[1] in divisors)}
        flags = {pc for pc in region if _reads_flag(code.rows[pc])}
        polled = self._polled(region, start) if flags else set()
        blocking = {pc for pc in region if BLOCKING_WAIT.match(code.rows[pc].opcode)}
        waits = (blocking | {pc for pc in flags if _address(code.rows[pc]) in polled}) - self._deferred(region, blocking)
        # A barrier from before the opening clock can also complete here.
        waiting = bool(waits or code.pending.get(start, frozenset()) - code.pending.get(stop, frozenset()))
        kind: WorkKind
        if self._ends_in_wait(region, waits, stop):
            kind = 'compute' if math and any(math & body for body in self._loops(region, start)) else 'wait'
        elif math:
            kind = 'compute'
        elif families & ASYNC_MEM_TRANSFER_FAMILIES:
            kind = 'move'
        elif waiting:
            kind = 'wait'
        elif families & (ORDINARY_MEM_LOAD_FAMILIES | CHANGE_FAMILIES):
            kind = 'move'
        else:
            kind = 'control' if families & CONTROL_FAMILIES else 'other'
        return Work(kind, waiting, bool(families & ASYNC_MEM_TRANSFER_FAMILIES))

    def _ends_in_wait(self, region: Set[int], waits: Set[int], stop: int) -> bool:
        """Walk back from the closing site through code that only acts on the result of a wait."""
        code = self.code
        seen: set[int] = set()
        work = list(code.predecessors[stop] & region)
        while work:
            pc = work.pop()
            before = code.predecessors[pc] & region
            if pc in waits:
                # A deferred barrier makes the warp wait later, possibly after the closing clock.
                if code.rows[pc].opcode == DEFERRED_BARRIER and (
                        not code.barrier_effect or pc in code.pending.get(stop, frozenset())):
                    return False
            elif code.rows[pc].family not in WAIT_TAIL_FAMILIES or not before:
                return False
            else:
                seen.add(pc)
                work.extend(before - seen)
        return True


def can_wait(row: PredicateInstruction) -> bool:
    """Whether an interval that holds this instruction can be a wait. A load counts, because a loop can poll it."""
    return bool(BLOCKING_WAIT.match(row.opcode)) or _reads_flag(row)


def _reads_flag(row: PredicateInstruction) -> bool:
    """A load or a phase test returns at once. Only a loop that repeats it waits."""
    return row.family in ORDINARY_MEM_LOAD_FAMILIES or (
        row.opcode.startswith(PHASE_TEST) and not BLOCKING_WAIT.match(row.opcode))


def _address(row: PredicateInstruction) -> str:
    return next(operand for operand in row.operands if '[' in operand)
