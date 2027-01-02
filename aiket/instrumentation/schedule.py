"""Place record probes and verify deferred stores against the original control flow."""
from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from ..isa import Control
from ..isa.emit import encode_lea_imm
from ..isa.opcodes import ARITHMETIC, ASYNC_TENSOR_FAMILIES, OBSERVATION_CUT_FAMILIES
from ..isa.sm90 import WGMMA_COMMIT, WGMMA_FAMILIES, commit_only, hgmma_f32_n, wgmma_keep
from ..placement.sites import StandaloneSite
from .probes import (
    STOP_ADVANCE_CONTROL, STOP_COMPARE_CONTROL, STOP_OFFSET_CONTROL,
    build_packed_pair_words, build_packed_payload_pair_words, build_packed_quad_words, build_record_words,
    build_sync_anchor_words, build_uniform64_single_words,
)
from .scratch import (
    ProbeResources, Scratch, ScratchUnavailable, WarpSlab, even_gpr_pairs,
    observation_safe_window_pcs, pick_free_scoreboard, usable_gpr_cap,
)

PROBE_SCHEDULES = ('immediate', 'deferred', 'interleaved', 'sink', 'packed', 'packed128')
PARTICIPATION_BARRIER_FAMILIES = frozenset({'ELECT', 'BSSY', 'BSYNC', 'WARPSYNC', 'USETMAXREG'})
GPR_SHORTAGE = 'insufficient scratch GPRs across interval'
PREDICATE_SHORTAGE = 'insufficient scratch predicates across interval'
PENDING_WAIT = 'automatic pairing would move a store past a pending scoreboard wait'
LSU_FAMILIES = frozenset({'LD', 'LDG', 'LDL', 'LDS', 'LDSM', 'LDGSTS', 'LDC', 'LDCU',
                          'ST', 'STG', 'STL', 'STS', 'STSM', 'ATOM', 'ATOMG', 'ATOMS',
                          'RED', 'REDG', 'REDS', 'UTMALDG', 'UTMASTG', 'CCTL', 'CCTLL'})
SINK_STOP_FAMILIES = OBSERVATION_CUT_FAMILIES | frozenset({
    'BAR', 'BSYNC', 'BSSY', 'MEMBAR', 'SYNCS', 'WARPSYNC', 'WARPGROUP', 'USETMAXREG',
})
SINK_REGISTER_FAMILIES = ARITHMETIC | {'MOV', 'NOP', 'MUFU', 'F2FP'}
PAYLOAD_SINK_FAMILIES = SINK_REGISTER_FAMILIES | {'UMOV', 'UIADD3', 'LEA', 'LDC', 'LDCU', 'LDS'}
MAX_SINK_INSNS = 16


@dataclass
class RecordProbe:
    site_id: int
    site: StandaloneSite
    pc: int  # Actual observation boundary in the original kernel.
    resources: ProbeResources
    words: list[int] = field(default_factory=list)
    offset: int = 0  # Byte offset within the insertions at this boundary.
    clock_offset: int = 0  # Byte offset of the CS2R instruction within insertions at this boundary.
    store_offset: int = 0  # Byte offset of a deferred/packed store at its writeback PC.
    elided: bool = False  # The probe leaves the zero payload word of its cleared slot alone.

    def to_report(self) -> dict[str, object]:
        """Serialize the resources and instruction count after writeback scheduling."""
        site = self.site
        allocation = self.resources
        return {
            'site_id': self.site_id,
            'requested_pc': site.original_pc,
            'original_pc': self.pc,
            'window_shift_insns': (self.pc - site.original_pc) // 16,
            'name': site.name or site.meaning,
            'phase': site.phase,
            'meaning': site.meaning,
            'payload_register': site.payload_register,
            'payload_ur': site.payload_ur,
            'payload_addend': site.payload_addend or 0,
            **({'payload_width': site.payload_width} if site.payload_width != 32 else {}),
            'has_payload': site.has_payload,
            'scratch_gpr': allocation.clock_gpr,
            'guard_predicate': allocation.guard_predicate,
            'preserved_predicate': allocation.guard_predicate if allocation.predicate_save_gpr is not None else None,
            'predicate_save_gpr': allocation.predicate_save_gpr,
            'scoreboard_slot': allocation.scoreboard_slot,
            'reclaimed_scoreboard': allocation.reclaimed_scoreboard,
            'coalesced_record': allocation.coalesced,
            'probe_instruction_count': len(self.words),
        }


class RecordUnavailable(ScratchUnavailable):
    """No safe placement for this record at any allowed boundary."""

    def __init__(self, site: StandaloneSite, reason: ScratchUnavailable) -> None:
        self.site = site
        super().__init__(f'{site.meaning} at {site.original_pc:#x}: {reason}')


def place_records(sites: Sequence[StandaloneSite], scratch: Scratch, window_shift: int) -> list[RecordProbe]:
    """Resolve each requested site to the nearest safe PC before scheduling any pairs."""
    records: list[RecordProbe] = []
    site_pcs = {site.original_pc for site in sites}
    for site_id, site in enumerate(sites, start=1):
        candidates = observation_safe_window_pcs(
            site.original_pc, scratch.by_pc, scratch.branch_targets, site_pcs, site.payload_names, window_shift,
        )
        first_error: ScratchUnavailable | None = None
        for pc in candidates:
            try:
                allocation = scratch.allocate_record(pc, site)
            except ScratchUnavailable as error:
                first_error = first_error or error
                continue
            records.append(RecordProbe(site_id, site, pc, allocation))
            break
        else:
            assert first_error is not None
            raise RecordUnavailable(site, first_error) from first_error
    return records


@dataclass(frozen=True)
class Writeback:
    first: RecordProbe
    second: RecordProbe
    pc: int  # Original instruction boundary at which both stores are inserted.


@dataclass(frozen=True)
class CursorSchedule:
    """Original boundaries for the store-read wait/compare and guarded increment."""

    wait_pc: int
    advance_pc: int
    compare_stall: int
    advance_stall: int


@dataclass(frozen=True)
class SunkWriteback:
    record: RecordProbe
    pc: int  # Original STG boundary. Cursor maintenance may follow later.
    sample_stall: int  # Stall cycles kept on CS2R at record.pc.
    elect_pc: int
    prepare_pc: int  # Original boundary for the optional copy, tag and offset.
    elect_stall: int  # Stall cycles on ELECT to keep >= 14 cycles before @P STG.
    snapshot_gpr: bool = False  # Save the original lane value before an intervening write.
    offset_stall: int = STOP_OFFSET_CONTROL.stall
    cursor: CursorSchedule | None = None


@dataclass(frozen=True)
class SharedBoundary:
    leader: RecordProbe
    members: tuple[RecordProbe, ...]

    @property
    def followers(self) -> tuple[RecordProbe, ...]:
        """Members are in logical order. The physical probe can be the second member."""
        return tuple(member for member in self.members if member is not self.leader)


@dataclass(frozen=True)
class PackedPair:
    first: RecordProbe
    second: RecordProbe
    pc: int  # Writeback boundary (= second.pc).
    pair_gpr: int
    guard_predicate: int
    scoreboard_slot: int


@dataclass(frozen=True)
class PackedQuad:
    members: tuple[RecordProbe, RecordProbe, RecordProbe, RecordProbe]
    pc: int  # Writeback boundary (= members[3].pc).
    quad_gpr: int
    guard_predicate: int
    scoreboard_slot: int


@dataclass(frozen=True)
class PackedPayloadPair:
    first: RecordProbe
    second: RecordProbe
    pc: int  # Writeback boundary (= second.pc).
    quad_gpr: int
    guard_predicate: int
    scoreboard_slot: int


@dataclass(frozen=True)
class ProbeSchedule:
    records: list[RecordProbe]
    pairs: list[Writeback]
    fallback: dict[int, str]
    growth: int = 0  # Beyond the cap already used for immediate placement.
    sunk: list[SunkWriteback] = field(default_factory=list)
    packed_pairs: list[PackedPair] = field(default_factory=list)
    uniform64_singles: dict[int, tuple[int, int | None]] = field(default_factory=dict)
    packed_quads: list[PackedQuad] = field(default_factory=list)
    packed_payload_pairs: list[PackedPayloadPair] = field(default_factory=list)


def share_boundaries(records: list[RecordProbe], *, packed_tags: bool, overflow_mode: str) -> list[SharedBoundary]:
    """Identify logical aliases before scheduling physical clocks and stores.

    Packed tags retain their first-ID wire format. Ordinary slots keep START's
    verified allocation and payload, including on a scheduler fallback.
    """
    shared: list[SharedBoundary] = []
    if overflow_mode != 'stop':
        return shared
    i = 0
    while i + 1 < len(records):
        end, start = records[i:i + 2]
        left, right = end.site, start.site
        if packed_tags:
            j = i + 1
            while (j < len(records) and records[j].site.original_pc == left.original_pc
                   and records[j].pc == end.pc
                   and records[j].resources.predicate_save_gpr == end.resources.predicate_save_gpr):
                j += 1
            if j > i + 1:
                shared.append(SharedBoundary(end, tuple(records[i:j])))
            i = j
            continue
        if (left.phase == 'end' and right.phase == 'start'
                and (left.name or left.meaning) != (right.name or right.meaning)
                and left.original_pc == end.pc == start.pc == right.original_pc
                and left.payload_width == right.payload_width == 32 and not left.has_payload):
            shared.append(SharedBoundary(start, (end, start)))
        i += 1
    return shared


def sample_registers(
    bank: str, busy_a: set[str], cap_a: int, busy_b: set[str], cap_b: int,
) -> tuple[int, int] | None:
    """Keep the original allocation if possible. B may reuse a value that dies before B."""
    shared = [index for index in range(cap_a) if f'{bank}{index}' not in busy_a]
    if len(shared) >= 2:
        return shared[0], shared[1]
    if not shared:
        return None
    first = shared[0]
    for second in range(cap_b):
        if second != first and f'{bank}{second}' not in busy_b:
            return first, second
    return None


def schedule_writebacks(
    records: Sequence[RecordProbe], scratch: Scratch, *, arch: int, growth: int,
    tag_only: bool, barrier_origins: Mapping[int, list[int]], text_size: int,
    previous: ProbeSchedule | None, guard_waits: bool, compact: bool = False,
) -> tuple[list[Writeback], dict[int, str]]:
    """Choose store boundaries and resources without moving clocks or renumbering events."""
    by_pc = scratch.by_pc
    fallback: dict[int, str] = {}
    pairs: list[Writeback] = []
    arithmetic = ARITHMETIC | {'MUFU', 'F2FP'}

    def pair_resources(start: int, sample: int, end: int) -> tuple[ProbeResources, ProbeResources] | str:
        if arch != 90:
            return 'requires SM90'
        if compact:
            return 'requires 2-pair uniform slab'
        if not tag_only:
            return 'requires stop mode without SYNC or stored payloads'
        if start == sample:
            return 'same observation boundary'
        if len(scratch.occupied_slots(start)) == 6:
            return 'requires scoreboard reclamation at sample'
        # A commit alone need not end the issue sequence. Leave an interior
        # observation available to pair with the following one.
        hgmma = by_pc[start].opcode.startswith('HGMMA.')
        if hgmma and not WGMMA_COMMIT.search(by_pc[end - 16].text):
            return 'expected an HGMMA commit immediately before writeback'
        cursor = end
        while hgmma and cursor in by_pc:
            family = by_pc[cursor].family
            if family in ASYNC_TENSOR_FAMILIES:
                return 'writeback would precede another MMA'
            if family in OBSERVATION_CUT_FAMILIES:
                break
            cursor += 16
        # The first clock spans [start, end), the second only [sample, end).
        # Both remain live at the store boundary, even when sample == end.
        busy_b, _ = scratch.unavailable_at(end)
        busy_a: set[str] = set()
        cap_a = cap_b = usable_gpr_cap(scratch.caps[end])
        for pc in range(start, end, 16):
            row = by_pc[pc]
            if row.flow != 'fallthrough' or scratch.successors[pc] != {pc + 16} or pc + 16 in scratch.branch_targets:
                return 'control flow or side entry'
            family = row.family
            # Only SS descriptors may bypass the arithmetic memory-operand check.
            if hgmma and family == 'HGMMA':
                allowed = (row.opcode.endswith('.BF16') and hgmma_f32_n(row.opcode) is not None
                           and re.match(r'gdesc\[UR\d+\]', row.operands[1]) is not None)
            else:
                allowed = ((family in arithmetic and '[' not in row.text) or (hgmma and row.opcode == 'NOP')
                           or (pc >= sample and row.opcode in {'NOP', 'CS2R.32'}))
            if row.predicate is not None or not allowed:
                return 'outside unpredicated register arithmetic or SS HGMMA'
            unavailable, _ = scratch.unavailable_at(pc)
            if pc < sample:
                busy_a.update(unavailable, row.reads, row.writes)
                cap_a = min(cap_a, usable_gpr_cap(scratch.caps[pc]))
            else:
                busy_b.update(unavailable, row.reads, row.writes)
                cap_b = min(cap_b, usable_gpr_cap(scratch.caps[pc]))
        busy_a.update(busy_b)
        cap_a = min(cap_a, cap_b)
        # Reserve common-lifetime pairs before considering overlapping alternatives.
        if previous is None:
            busy_b, cap_b = busy_a, cap_a
        preds = sample_registers('P', busy_a, 7, busy_b, 7)
        if preds is None:
            return PREDICATE_SHORTAGE
        # Both stores use the slot at the actual writeback PC. Their source
        # reads retire serially before the cursor can be advanced.
        occupied = scratch.occupied_slots(end)
        control = by_pc[end].control
        occupied.update((control.read_barrier, control.write_barrier))
        occupied.update(control.wait_slots)
        slot, reclaim = pick_free_scoreboard(occupied)
        if reclaim:
            return 'no free store barrier at writeback'
        if growth and any(pc in barrier_origins for pc in (start, sample, end)):
            return 'automatic growth at a pending CTA barrier'
        # Only a static cap can grow, uniformly across the span.
        gprs = sample_registers('R', busy_a, cap_a + growth, busy_b, cap_b + growth)
        if gprs is None:
            return GPR_SHORTAGE
        # Even at +0 a new pair can lose overlap between A's store and a wait.
        if guard_waits and any(scratch.occupied_slots(pc).intersection(by_pc[pc].control.wait_slots)
                               for pc in range(start, end, 16)):
            return PENDING_WAIT
        return ProbeResources(gprs[0], preds[0], slot), ProbeResources(gprs[1], preds[1], slot)

    # Stable order matters for adjacent ranges that share a PC. Only the last
    # record at A and the first at B can straddle application instructions.
    fixed = {p.first.site_id: p for p in previous.pairs} if previous else {}
    pending = deque(sorted(records, key=lambda record: record.pc))
    while pending:
        first = pending.popleft()
        if not pending:
            fallback[first.site_id] = 'no following site'
            break
        second = pending[0]
        if first.site_id in fixed:
            pair = fixed[first.site_id]
            first.resources, second.resources = pair.first.resources, pair.second.resources
            pending.popleft()
            pairs.append(Writeback(first, second, pair.pc))
            continue
        if previous is not None:
            reason = previous.fallback[first.site_id]
            retry = reason == GPR_SHORTAGE or (not growth and reason == PREDICATE_SHORTAGE)
            if not retry or second.site_id in fixed:
                fallback[first.site_id] = reason
                continue
        begin, sample = first.pc, second.pc
        # Two pre-MMA clocks can both survive the last instruction. If a
        # post-MMA site exists, leave it to pair with the last pre-MMA clock.
        after = sample + 16
        limit = pending[1].pc if len(pending) > 1 else text_size
        if (begin < sample and by_pc[begin].opcode.startswith('HGMMA.')
                and by_pc[sample].opcode.startswith('HGMMA.') and after < limit):
            writeback = after
        else:
            writeback = sample
        resources = pair_resources(begin, sample, writeback)
        if isinstance(resources, str):
            fallback[first.site_id] = resources
            continue
        # Preserve a pending barrier's original blocking NOP. A longer
        # lifetime must pass the same checks with identical scratch choices.
        can_delay = sample in barrier_origins and by_pc[begin].family != 'HGMMA'
        suffix = range(sample, limit - 16, 16) if can_delay else ()
        for pc in suffix:
            row = by_pc[pc]
            if row.predicate is not None or row.scheduling_mark:
                break
            if row.opcode == 'NOP':
                writeback = pc + 16 if pair_resources(begin, sample, pc + 16) == resources else sample
                break
            if row.deferred_barrier(arch) != 'pass' or (row.family not in arithmetic and row.opcode != 'CS2R.32'):
                break
        pending.popleft()
        first.resources, second.resources = resources
        pairs.append(Writeback(first, second, writeback))
    return pairs, fallback


def writeback_candidates(
    records: list[RecordProbe], scratch: Scratch, *, arch: int, max_growth: int,
    tag_only: bool, barrier_origins: Mapping[int, list[int]], text_size: int,
    automatic: bool, compact: bool = False,
) -> list[ProbeSchedule]:
    """Try distinct improvements in order of pair coverage, with the original plan last."""
    choices: dict[int, ProbeSchedule] = {}
    previous = None
    # Preserve existing pairs, then try separate lifetimes at +0 before
    # spending any extra registers. Only distinct schedules need encoding.
    for growth in (0, *range(max_growth + 1)):
        if previous is not None:
            reasons = previous.fallback.values()
            if GPR_SHORTAGE not in reasons and (growth or PREDICATE_SHORTAGE not in reasons):
                break
        trial = [replace(record) for record in records] if growth else records
        pairs, fallback = schedule_writebacks(
            trial, scratch, arch=arch, growth=growth, tag_only=tag_only,
            barrier_origins=barrier_origins, text_size=text_size, previous=previous,
            guard_waits=automatic and previous is not None, compact=compact,
        )
        if growth and previous is not None and len(pairs) == len(previous.pairs):
            previous.fallback.update(fallback)
            continue
        previous = ProbeSchedule(trial, pairs, fallback, growth)
        choices[growth] = previous
    return list(reversed(choices.values()))


def _schedule_preparation(item: SunkWriteback, scratch: Scratch) -> SunkWriteback:
    """Hide election and tag latency inside the already proven standard stop window."""
    record = item.record
    src = record.site.payload_register
    high = record.resources.clock_gpr + 1
    late_copy = record.site.payload_ur is not None or (src not in (None, 255, high) and not item.snapshot_gpr)
    guard = f'P{record.resources.guard_predicate}'

    # Clock and any snapshot already own their registers through STG. A late
    # copy extends the upper register's lifetime only from preparation onward.
    earliest_elect = earliest_prepare = record.pc + 16
    elapsed = {record.pc: 0}
    for pc in range(record.pc, item.pc, 16):
        row = scratch.by_pc[pc]
        if row.scheduling_mark or row.family not in PAYLOAD_SINK_FAMILIES:
            return item
        elapsed[pc + 16] = elapsed[pc] + row.control.stall
        busy = scratch.unavailable_at(pc)[0] | row.reads | row.writes
        if guard in busy:
            earliest_elect = pc + 16
        if late_copy and f'R{high}' in busy:
            earliest_prepare = pc + 16

    # Search latest boundaries first. Count only encoded stalls, never
    # estimated scoreboard waits. The tag LEA and optional copy each issue
    # with stall 1. Keep six cycles from tag to STG and fourteen from ELECT.
    best = item
    for prepare in range(item.pc, max(earliest_prepare, earliest_elect) - 1, -16):
        hidden = elapsed[item.pc] - elapsed[prepare]
        offset = max(1, STOP_OFFSET_CONTROL.stall - hidden)
        # Preserve CS2R -> LEA and the immediate probe's spacing before
        # reading a late payload. An early snapshot stays next to CS2R.
        ready = (8 if late_copy else 6) - item.sample_stall - elapsed[prepare]
        for elect in range(prepare, earliest_elect - 1, -16):
            covered = elapsed[item.pc] - elapsed[elect] + int(late_copy) + 1 + offset
            stall = max(1, ready, 14 - covered)
            if stall + offset < best.elect_stall + best.offset_stall:
                best = replace(item, elect_pc=elect, elect_stall=stall, prepare_pc=prepare, offset_stall=offset)
                if stall == offset == 1:
                    return best
    return best


def _schedule_cursor(
    store_pc: int, regs: ProbeResources, scratch: Scratch, site_pcs: set[int],
) -> CursorSchedule | None:
    """Overlap standard stop-mode cursor maintenance with proven independent work.

    The slab owns its URs and UP throughout the kernel. Only the interval
    before the unconditional wait also needs the STG sources and scoreboard
    slot. The store itself never moves across an original wait.
    """
    sources = {f'R{regs.clock_gpr}', f'P{regs.guard_predicate}'}
    if regs.coalesced:
        sources.add(f'R{regs.clock_gpr + 1}')
    slot = regs.scoreboard_slot
    elapsed = [0]
    last_wait = 0
    for i in range(MAX_SINK_INSNS):
        pc = store_pc + 16 * i
        row = scratch.by_pc[pc]
        nxt = pc + 16
        if (row.flow != 'fallthrough' or scratch.successors.get(pc) != {nxt}
                or row.predicate is not None or row.scheduling_mark
                or row.family not in PAYLOAD_SINK_FAMILIES
                or nxt in scratch.branch_targets or nxt in site_pcs or nxt not in scratch.caps):
            break
        ctrl = row.control
        if (last_wait == i and not sources.intersection(row.reads | row.writes)
                and slot not in (ctrl.read_barrier, ctrl.write_barrier) and slot not in ctrl.wait_slots):
            last_wait += 1
        elapsed.append(elapsed[-1] + ctrl.stall)

    # Preserve the template's two issue distances, including on the path
    # where the cursor is clamped. Only count encoded minimum spacing.
    # Prefer guaranteed savings, then give the store as much time as possible.
    best = (0, 0)
    result = None
    for wait in range(last_wait + 1):
        for advance in range(wait, len(elapsed)):
            compare_credit = min(STOP_COMPARE_CONTROL.stall - 1, elapsed[advance] - elapsed[wait])
            advance_credit = min(STOP_ADVANCE_CONTROL.stall - 1, elapsed[-1] - elapsed[advance])
            score = (compare_credit + advance_credit, elapsed[wait])
            if score > best:
                best = score
                result = CursorSchedule(store_pc + wait * 16, store_pc + advance * 16,
                                        STOP_COMPARE_CONTROL.stall - compare_credit,
                                        STOP_ADVANCE_CONTROL.stall - advance_credit)
    return result


def schedule_single_sinks(
    records: Sequence[RecordProbe], scratch: Scratch, *, arch: int, overflow_mode: str,
    slab: WarpSlab, max_sink_insns: int = MAX_SINK_INSNS,
) -> tuple[list[SunkWriteback], dict[int, str]]:
    """Sink single 32-bit stop-mode records within the same straight-line basic block.

    Leaves CS2R and any required GPR snapshot at the sample PC. The store follows
    a separate election and the cursor can advance after independent original instructions.
    Supports both standard (5-UR + 1-UP) and compact Plan B (2-UR + 0-UP) slabs.
    """
    by_pc = scratch.by_pc
    fallback: dict[int, str] = {}
    sunk: list[SunkWriteback] = []
    if overflow_mode != 'stop':
        return [], {r.site_id: 'requires stop mode' for r in records}

    ordered = sorted(records, key=lambda r: (r.pc, r.site_id))
    site_pcs = {r.pc for r in ordered}
    claimed_writebacks: set[int] = set()

    for idx, record in enumerate(ordered):
        site = record.site
        if site.phase == 'sync' or site.payload_width != 32:
            fallback[record.site_id] = 'requires a 32-bit non-sync record'
            continue
        payload = site.payload_name
        sample_pc = record.pc
        # Another probe at the same PC shares the boundary; skip sinking to preserve relative order.
        if any(other.pc == sample_pc and other.site_id != record.site_id for other in ordered):
            fallback[record.site_id] = 'shared observation boundary'
            continue
        next_site_pc = ordered[idx + 1].pc if idx + 1 < len(ordered) else None

        span_busy, _ = scratch.unavailable_at(sample_pc)
        span_busy = set(span_busy) | set(site.payload_names)
        snapshot = False
        span_cap = usable_gpr_cap(scratch.caps[sample_pc])
        intervening_stalls = 0
        best: tuple[int, ProbeResources, SunkWriteback] | None = None
        stop_reason = 'no legal sink target in basic block'

        cur_pc = sample_pc
        for step in range(1, max_sink_insns + 1):
            row = by_pc.get(cur_pc)
            if row is None:
                break
            # Must cross only unpredicated straight-line instructions inside the same basic block.
            if row.predicate is not None:
                stop_reason = 'predicated instruction in sink window'
                break
            if row.flow != 'fallthrough' or scratch.successors.get(cur_pc) != {cur_pc + 16}:
                stop_reason = 'control flow boundary'
                break
            if payload is not None:
                # Decoded effects include implicit upper halves of wide writes.
                if payload in row.writes:
                    if site.payload_ur is not None:
                        stop_reason = 'uniform payload overwritten in sink window'
                        break
                    snapshot = True
                if row.scheduling_mark or row.family not in PAYLOAD_SINK_FAMILIES:
                    stop_reason = 'outside payload sink window'
                    break
            elif arch == 120 and (row.scheduling_mark or '[' in row.text
                                  or row.family not in SINK_REGISTER_FAMILIES):
                stop_reason = 'outside SM120 register arithmetic'
                break
            if row.family in SINK_STOP_FAMILIES:
                stop_reason = f'observation or sync cut ({row.family})'
                break
            if scratch.occupied_slots(cur_pc).intersection(row.control.wait_slots):
                stop_reason = PENDING_WAIT
                break

            nxt_pc = cur_pc + 16
            if nxt_pc not in by_pc or nxt_pc not in scratch.caps:
                break
            if nxt_pc in scratch.branch_targets:
                stop_reason = 'side branch target'
                break
            if next_site_pc is not None and nxt_pc >= next_site_pc:
                stop_reason = 'reached next probe boundary'
                break
            if nxt_pc in site_pcs or nxt_pc in claimed_writebacks:
                break

            unavail_cur, _ = scratch.unavailable_at(cur_pc)
            span_busy.update(unavail_cur, row.reads, row.writes)
            span_cap = min(span_cap, usable_gpr_cap(scratch.caps[cur_pc]))
            intervening_stalls += row.control.stall

            unavail_wb, _ = scratch.unavailable_at(nxt_pc)
            wb_cap = min(span_cap, usable_gpr_cap(scratch.caps[nxt_pc]))
            wb_busy = span_busy | unavail_wb
            free_gprs = [g for g in range(wb_cap) if f'R{g}' not in wb_busy]
            if not free_gprs:
                stop_reason = GPR_SHORTAGE
                break

            clock = free_gprs[0]
            if payload is not None:
                # Prefer an unchanged odd source already adjacent to a free
                # clock. A snapshot must instead own both halves throughout.
                src = site.payload_register
                if snapshot:
                    pair = next(iter(even_gpr_pairs(free_gprs)), None)
                elif src is not None and src % 2 and src - 1 in free_gprs:
                    pair = src - 1
                else:
                    pair = next((r for r in free_gprs if r % 2 == 0 and r + 1 < wb_cap
                                 and f'R{r + 1}' not in unavail_wb), None)
                if pair is None:
                    stop_reason = 'no even clock/payload pair at writeback'
                    if snapshot:
                        break
                    cur_pc = nxt_pc
                    continue
                clock = pair

            # Predicate and scoreboard slot are needed at writeback_pc; optionally hoist ELECT
            # 1..4 original instructions earlier inside (sample_pc, nxt_pc) so ELECT's latency
            # hides behind original instructions with zero extra stall at writeback_pc.
            free_preds = [p for p in range(7) if f'P{p}' not in unavail_wb]
            wb_row = by_pc[nxt_pc]
            wb_occ = scratch.occupied_slots(nxt_pc)
            wb_occ.update((wb_row.control.read_barrier, wb_row.control.write_barrier))
            wb_occ.update(wb_row.control.wait_slots)
            sb_slot, reclaimed = pick_free_scoreboard(wb_occ)

            if free_preds and not reclaimed:
                chosen_pred = free_preds[0]
                chosen_elect_pc = nxt_pc
                chosen_elect_stall = 8
                for pred in free_preds:
                    pred_name = f'P{pred}'
                    hoist_pc = nxt_pc
                    hidden = 0
                    for back in range(1, min(step, 4) + 1):
                        prev_pc = nxt_pc - 16 * back
                        if prev_pc <= sample_pc:
                            break
                        prev_row = by_pc[prev_pc]
                        prev_unavail, _ = scratch.unavailable_at(prev_pc)
                        if pred_name in prev_unavail or pred_name in prev_row.reads or pred_name in prev_row.writes:
                            break
                        hidden += prev_row.control.stall
                        hoist_pc = prev_pc
                        if hidden >= 6:
                            break
                    e_stall = max(2, 8 - hidden)
                    if e_stall < chosen_elect_stall:
                        chosen_pred = pred
                        chosen_elect_pc = hoist_pc
                        chosen_elect_stall = e_stall
                        if chosen_elect_stall == 2:
                            break
                # Prefer landing right before a non-LSU instruction and hiding ELECT stall; tie-break further away.
                non_lsu = 1 if wb_row.family not in LSU_FAMILIES else 0
                hidden_bonus = (8 - chosen_elect_stall) * 4
                score = non_lsu * 100 + hidden_bonus + step
                # ELECT and intervening stalls cover the clock dependency.
                # A source consumed at the original boundary is already ready.
                # Otherwise keep the immediate probe's eight cycles before a copy.
                sample_stall = 1 if payload is not None else max(1, 6 - intervening_stalls)
                if snapshot and payload not in by_pc[sample_pc].reads:
                    sample_stall = 8
                cand_res = ProbeResources(clock, chosen_pred, sb_slot, coalesced=payload is not None)
                if best is None or score > best[0]:
                    best = (score, cand_res, SunkWriteback(record, nxt_pc, sample_stall, chosen_elect_pc,
                                                          nxt_pc, chosen_elect_stall, snapshot))

            cur_pc = nxt_pc

        if best is None:
            fallback[record.site_id] = stop_reason
            continue
        _, cand_res, writeback = best
        record.resources = cand_res
        if slab.stop_clamp is not None and slab.stop_clamp.offset_ur is not None:
            writeback = _schedule_preparation(writeback, scratch)
            cursor = _schedule_cursor(writeback.pc, cand_res, scratch, site_pcs)
            writeback = replace(writeback, cursor=cursor)
        claimed_writebacks.add(writeback.pc)
        sunk.append(writeback)

    return sunk, fallback


def _has_wgmma_participation_witness(wait_pc: int, scratch: Scratch) -> bool:
    """Bounded backward fallthrough scan proving a real committed WGMMA precedes wait_pc."""
    cur = wait_pc
    seen_commit = False
    while cur not in scratch.branch_targets:
        prev_pc = cur - 16
        if prev_pc not in scratch.by_pc or scratch.successors.get(prev_pc) != {cur}:
            return False
        prev = scratch.by_pc[prev_pc]
        if prev.flow != 'fallthrough' or prev.family in PARTICIPATION_BARRIER_FAMILIES:
            return False
        if prev.opcode == 'BAR' or prev.opcode.startswith('BAR.SYNC') or prev.opcode.startswith('SYNCS.PHASECHK'):
            return False
        if prev.family in WGMMA_FAMILIES:
            has_commit = bool(WGMMA_COMMIT.search(prev.text))
            if commit_only(prev.opcode, prev.operands):
                seen_commit = seen_commit or has_commit
            elif prev.predicate is None and (has_commit or seen_commit):
                return True
        cur = prev_pc
    return False


def _pick_uniform64_single_gprs(
    record: RecordProbe,
    scratch: Scratch,
) -> tuple[int, int | None] | None:
    """Return `(r_pair_lo, r_save_pred)` for a uniform-width 64-bit fallback single, or None."""
    unavail, _ = scratch.unavailable_at(record.pc)
    cap = usable_gpr_cap(scratch.caps[record.pc])
    free = [g for g in range(cap) if f'R{g}' not in unavail]
    pairs = even_gpr_pairs(free)
    if not pairs:
        return None
    pair_lo = pairs[0]
    if record.resources.predicate_save_gpr is None:
        return pair_lo, None
    extra = next((g for g in free if g not in (pair_lo, pair_lo + 1)), None)
    if extra is None:
        return None
    return pair_lo, extra


def schedule_packed(
    physical: list[RecordProbe], scratch: Scratch, *, arch: int,
    barrier_origins: Mapping[int, list[int]], compact: bool = False,
) -> ProbeSchedule:
    """Pack isolated SM90 WARPGROUP.DEPBAR.LE wait pairs in a payload-free stop plan."""
    fallback: dict[int, str] = {}
    packed_pairs: list[PackedPair] = []
    paired_ids: set[int] = set()
    ordered = sorted(physical, key=lambda rec: rec.pc)
    pos = 0
    while pos < len(ordered):
        first = ordered[pos]
        if arch != 90:
            fallback[first.site_id] = 'packed pairs require SM90'
            pos += 1
            continue
        if pos + 1 >= len(ordered):
            fallback[first.site_id] = 'no following site'
            pos += 1
            continue
        second = ordered[pos + 1]
        row_a = scratch.by_pc[first.pc]
        row_b = scratch.by_pc[second.pc]
        reason: str | None = None
        if second.pc != first.pc + 16:
            reason = 'not an isolated adjacent instruction'
        elif row_a.predicate is not None or wgmma_keep(row_a.text) is None:
            reason = 'not an unpredicated SM90 WARPGROUP.DEPBAR.LE'
        elif scratch.successors.get(first.pc) != {second.pc} or second.pc in scratch.branch_targets:
            reason = 'control flow or side entry'
        elif first.pc in barrier_origins or second.pc in barrier_origins:
            reason = 'pending CTA barrier exposure'
        elif scratch.occupied_slots(first.pc).intersection(row_a.control.wait_slots):
            reason = PENDING_WAIT
        elif not _has_wgmma_participation_witness(first.pc, scratch):
            reason = 'no backward WGMMA participation witness'
        if reason is not None:
            fallback[first.site_id] = reason
            pos += 1
            continue

        unavail_a, _ = scratch.unavailable_at(first.pc)
        unavail_b, _ = scratch.unavailable_at(second.pc)
        busy = unavail_a | unavail_b | row_a.reads | row_a.writes
        cap = min(usable_gpr_cap(scratch.caps[first.pc]), usable_gpr_cap(scratch.caps[second.pc]))
        free_gprs = [g for g in range(cap) if f'R{g}' not in busy]
        gpr_pairs = even_gpr_pairs(free_gprs)
        free_preds = [p for p in range(7) if f'P{p}' not in unavail_b]
        wb_occ = scratch.occupied_slots(second.pc)
        wb_occ.update((row_b.control.read_barrier, row_b.control.write_barrier))
        wb_occ.update(row_b.control.wait_slots)
        sb_slot, reclaimed = pick_free_scoreboard(wb_occ)

        if not gpr_pairs:
            fallback[first.site_id] = GPR_SHORTAGE
            pos += 1
            continue
        if not free_preds:
            fallback[first.site_id] = PREDICATE_SHORTAGE
            pos += 1
            continue
        if reclaimed:
            fallback[first.site_id] = 'no free store barrier at writeback'
            pos += 1
            continue

        pair_lo = gpr_pairs[0]
        pred = free_preds[0]
        first.resources = ProbeResources(pair_lo, pred, sb_slot)
        second.resources = ProbeResources(pair_lo + 1, pred, sb_slot)
        packed_pairs.append(PackedPair(first, second, second.pc, pair_lo, pred, sb_slot))
        paired_ids.update((first.site_id, second.site_id))
        pos += 2

    # Uniform 64-bit store safety & net-instruction profitability check:
    # each packed pair saves 5 insns (standard) / 8 insns (compact), while each fallback single
    # converted to uniform 64-bit adds 1 LEA insn. If net instructions would increase or any
    # fallback single lacks an even GPR pair, demote pairs and retain shared-boundary dedup only.
    uniform64_singles: dict[int, tuple[int, int | None]] = {}
    if packed_pairs:
        unpaired = [rec for rec in physical if rec.site_id not in paired_ids]
        saved_per_pair = 8 if compact else 5
        demote_reason: str | None = None
        if len(packed_pairs) * saved_per_pair < len(unpaired):
            demote_reason = (
                f'uniform 64-bit fallback overhead ({len(unpaired)} singles) exceeds '
                f'{len(packed_pairs)} packed pair savings'
            )
        else:
            for rec in unpaired:
                alloc = _pick_uniform64_single_gprs(rec, scratch)
                if alloc is None:
                    demote_reason = f'uniform 64-bit fallback single #{rec.site_id} lacks even GPR pair'
                    break
                uniform64_singles[rec.site_id] = alloc
        if demote_reason is not None:
            uniform64_singles.clear()
            for pair in packed_pairs:
                # Restore original single-site scratch allocations on fail-closed demotion.
                pair.first.resources = scratch.allocate_record(pair.first.pc, pair.first.site)
                pair.second.resources = scratch.allocate_record(pair.second.pc, pair.second.site)
                fallback[pair.first.site_id] = demote_reason
                fallback[pair.second.site_id] = demote_reason
            packed_pairs.clear()
        else:
            for rec in unpaired:
                pair_lo, save_gpr = uniform64_singles[rec.site_id]
                rec.resources = replace(rec.resources, clock_gpr=pair_lo, predicate_save_gpr=save_gpr)

    return ProbeSchedule(
        physical, [], fallback, packed_pairs=packed_pairs, uniform64_singles=uniform64_singles,
    )


_PACK128_SAFE_FAMILIES = SINK_REGISTER_FAMILIES | {'LEA'}


def _straight_line_pack_reason(
    pcs: Sequence[int], scratch: Scratch, barrier_origins: Mapping[int, list[int]],
) -> str | None:
    """Verify a strictly straight-line, unpredicated, wait-free, barrier-free register span."""
    if any(a >= b for a, b in zip(pcs, pcs[1:])):
        return 'shared or non-ascending observation boundary'
    if any(pc in barrier_origins for pc in pcs):
        return 'pending CTA barrier exposure'
    start_pc, end_pc = pcs[0], pcs[-1]
    by_pc = scratch.by_pc
    for pc in range(start_pc, end_pc, 16):
        row = by_pc.get(pc)
        if row is None or row.flow != 'fallthrough' or scratch.successors.get(pc) != {pc + 16}:
            return 'control flow boundary'
        if pc + 16 in scratch.branch_targets:
            return 'control flow or side entry'
        if row.predicate is not None:
            return 'predicated instruction in packed window'
        if row.family in SINK_STOP_FAMILIES or row.family not in _PACK128_SAFE_FAMILIES or '[' in row.text:
            return 'outside unpredicated register arithmetic'
        if scratch.occupied_slots(pc).intersection(row.control.wait_slots):
            return PENDING_WAIT
    return None


def _pick_packed_quad_gpr(
    pcs: tuple[int, int, int, int], scratch: Scratch,
) -> int | None:
    """Find a 4-aligned GPR quad `q..q+3` where `q+i` is unused from `pcs[i]` through `pcs[3]`."""
    by_pc = scratch.by_pc
    unavail_end, _ = scratch.unavailable_at(pcs[3])
    cap_end = usable_gpr_cap(scratch.caps[pcs[3]])
    # Accumulate busy sets and minimum caps backward from pcs[3] to each pcs[i].
    busy_suffix: list[set[str]] = [set() for _ in range(4)]
    cap_suffix = [cap_end] * 4
    cur_busy = set(unavail_end)
    cur_cap = cap_end
    busy_suffix[3] = set(cur_busy)
    for idx in (2, 1, 0):
        for pc in range(pcs[idx + 1] - 16, pcs[idx] - 16, -16):
            row = by_pc[pc]
            unavail, _ = scratch.unavailable_at(pc)
            cur_busy.update(unavail, row.reads, row.writes)
            cur_cap = min(cur_cap, usable_gpr_cap(scratch.caps[pc]))
        busy_suffix[idx] = set(cur_busy)
        cap_suffix[idx] = cur_cap
    limit = min(cap_suffix)
    for base in range(0, min(limit - 3, 249), 4):
        if all(f'R{base + i}' not in busy_suffix[i] and base + i < cap_suffix[i] for i in range(4)):
            return base
    return None


def _pick_payload_pair_quad_gpr(
    first: RecordProbe, second: RecordProbe, scratch: Scratch,
) -> int | None:
    """Find a 4-aligned GPR quad `q..q+3`: `q..q+1` free across [first, second], `q+2..q+3` free at second."""
    by_pc = scratch.by_pc
    busy_end, _ = scratch.unavailable_at(second.pc)
    busy_end = set(busy_end) | set(second.site.payload_names)
    cap_end = usable_gpr_cap(scratch.caps[second.pc])
    busy_span = set(busy_end) | set(first.site.payload_names)
    cap_span = cap_end
    for pc in range(first.pc, second.pc, 16):
        row = by_pc[pc]
        unavail, _ = scratch.unavailable_at(pc)
        busy_span.update(unavail, row.reads, row.writes)
        cap_span = min(cap_span, usable_gpr_cap(scratch.caps[pc]))
    for base in range(0, min(cap_span - 1, cap_end - 3, 249), 4):
        if (f'R{base}' not in busy_span and f'R{base + 1}' not in busy_span
                and f'R{base + 2}' not in busy_end and f'R{base + 3}' not in busy_end):
            return base
    return None


def _try_pack_wgmma_pair(
    first: RecordProbe, second: RecordProbe, scratch: Scratch, *,
    arch: int, barrier_origins: Mapping[int, list[int]],
) -> PackedPair | str:
    """Try packing an isolated SM90 WARPGROUP.DEPBAR.LE wait pair into one STG.E.64."""
    if arch != 90:
        return 'packed pairs require SM90'
    row_a = scratch.by_pc[first.pc]
    row_b = scratch.by_pc[second.pc]
    if second.pc != first.pc + 16:
        return 'not an isolated adjacent instruction'
    if row_a.predicate is not None or wgmma_keep(row_a.text) is None:
        return 'not an unpredicated SM90 WARPGROUP.DEPBAR.LE'
    if scratch.successors.get(first.pc) != {second.pc} or second.pc in scratch.branch_targets:
        return 'control flow or side entry'
    if first.pc in barrier_origins or second.pc in barrier_origins:
        return 'pending CTA barrier exposure'
    if scratch.occupied_slots(first.pc).intersection(row_a.control.wait_slots):
        return PENDING_WAIT
    if not _has_wgmma_participation_witness(first.pc, scratch):
        return 'no backward WGMMA participation witness'
    unavail_a, _ = scratch.unavailable_at(first.pc)
    unavail_b, _ = scratch.unavailable_at(second.pc)
    busy = unavail_a | unavail_b | row_a.reads | row_a.writes
    cap = min(usable_gpr_cap(scratch.caps[first.pc]), usable_gpr_cap(scratch.caps[second.pc]))
    free_gprs = [g for g in range(cap) if f'R{g}' not in busy]
    gpr_pairs = even_gpr_pairs(free_gprs)
    if not gpr_pairs:
        return GPR_SHORTAGE
    free_preds = [p for p in range(7) if f'P{p}' not in unavail_b]
    if not free_preds:
        return PREDICATE_SHORTAGE
    wb_occ = scratch.occupied_slots(second.pc)
    wb_occ.update((row_b.control.read_barrier, row_b.control.write_barrier))
    wb_occ.update(row_b.control.wait_slots)
    sb_slot, reclaimed = pick_free_scoreboard(wb_occ)
    if reclaimed:
        return 'no free store barrier at writeback'
    return PackedPair(first, second, second.pc, gpr_pairs[0], free_preds[0], sb_slot)


def schedule_packed128(
    physical: list[RecordProbe], scratch: Scratch, *, arch: int,
    barrier_origins: Mapping[int, list[int]], tag_only: bool, compact: bool = False,
) -> ProbeSchedule:
    """3-tier fail-closed STG.E.128 batching: 128-bit quad/payload-pair -> 64-bit pair -> immediate."""
    ordered = sorted(physical, key=lambda rec: (rec.pc, rec.site_id))
    fallback: dict[int, str] = {}

    if not tag_only:
        # 32-bit payload stop plan: pack 2 consecutive straight-line records into one STG.E.128.
        payload_pairs: list[PackedPayloadPair] = []
        pos = 0
        while pos < len(ordered):
            first = ordered[pos]
            if pos + 1 >= len(ordered):
                fallback[first.site_id] = 'no following site'
                pos += 1
                continue
            second = ordered[pos + 1]
            reason = _straight_line_pack_reason((first.pc, second.pc), scratch, barrier_origins)
            if reason is not None:
                fallback[first.site_id] = reason
                pos += 1
                continue
            quad = _pick_payload_pair_quad_gpr(first, second, scratch)
            if quad is None:
                fallback[first.site_id] = GPR_SHORTAGE
                pos += 1
                continue
            unavail_b, _ = scratch.unavailable_at(second.pc)
            free_preds = [p for p in range(7) if f'P{p}' not in unavail_b]
            if not free_preds:
                fallback[first.site_id] = PREDICATE_SHORTAGE
                pos += 1
                continue
            row_b = scratch.by_pc[second.pc]
            wb_occ = scratch.occupied_slots(second.pc)
            wb_occ.update((row_b.control.read_barrier, row_b.control.write_barrier))
            wb_occ.update(row_b.control.wait_slots)
            sb_slot, reclaimed = pick_free_scoreboard(wb_occ)
            if reclaimed:
                fallback[first.site_id] = 'no free store barrier at writeback'
                pos += 1
                continue
            pred = free_preds[0]
            first.resources = ProbeResources(quad, pred, sb_slot, coalesced=True)
            second.resources = ProbeResources(quad + 2, pred, sb_slot, coalesced=True)
            payload_pairs.append(PackedPayloadPair(first, second, second.pc, quad, pred, sb_slot))
            pos += 2
        return ProbeSchedule(physical, [], fallback, packed_payload_pairs=payload_pairs)

    # Payload-free stop plan: Tier 1 = 4-event STG.E.128 quad, Tier 2 = SM90 2-event STG.E.64 pair, Tier 3 = immediate.
    packed_quads: list[PackedQuad] = []
    packed_pairs: list[PackedPair] = []
    grouped_ids: set[int] = set()
    pos = 0
    while pos < len(ordered):
        if pos + 3 < len(ordered):
            group = (ordered[pos], ordered[pos + 1], ordered[pos + 2], ordered[pos + 3])
            pcs = (group[0].pc, group[1].pc, group[2].pc, group[3].pc)
            quad_reason = _straight_line_pack_reason(pcs, scratch, barrier_origins)
            if quad_reason is None:
                quad_gpr = _pick_packed_quad_gpr(pcs, scratch)
                unavail_d, _ = scratch.unavailable_at(pcs[3])
                free_preds = [p for p in range(7) if f'P{p}' not in unavail_d]
                row_d = scratch.by_pc[pcs[3]]
                wb_occ = scratch.occupied_slots(pcs[3])
                wb_occ.update((row_d.control.read_barrier, row_d.control.write_barrier))
                wb_occ.update(row_d.control.wait_slots)
                sb_slot, reclaimed = pick_free_scoreboard(wb_occ)
                if quad_gpr is not None and free_preds and not reclaimed:
                    pred = free_preds[0]
                    for offset, member in enumerate(group):
                        member.resources = ProbeResources(quad_gpr + offset, pred, sb_slot, coalesced=True)
                    packed_quads.append(PackedQuad(group, pcs[3], quad_gpr, pred, sb_slot))
                    grouped_ids.update(member.site_id for member in group)
                    pos += 4
                    continue
                quad_reason = (GPR_SHORTAGE if quad_gpr is None else
                               PREDICATE_SHORTAGE if not free_preds else 'no free store barrier at writeback')
        else:
            quad_reason = 'fewer than 4 remaining sites'

        # Tier 2 fallback: try SM90 64-bit WGMMA wait pair before falling back to immediate.
        if pos + 1 < len(ordered):
            pair_result = _try_pack_wgmma_pair(
                ordered[pos], ordered[pos + 1], scratch, arch=arch, barrier_origins=barrier_origins,
            )
            if isinstance(pair_result, PackedPair):
                pair_result.first.resources = ProbeResources(
                    pair_result.pair_gpr, pair_result.guard_predicate, pair_result.scoreboard_slot,
                )
                pair_result.second.resources = ProbeResources(
                    pair_result.pair_gpr + 1, pair_result.guard_predicate, pair_result.scoreboard_slot,
                )
                packed_pairs.append(pair_result)
                grouped_ids.update((pair_result.first.site_id, pair_result.second.site_id))
                pos += 2
                continue
        fallback[ordered[pos].site_id] = quad_reason
        pos += 1

    uniform64_singles: dict[int, tuple[int, int | None]] = {}
    if packed_quads or packed_pairs:
        unpaired = [rec for rec in physical if rec.site_id not in grouped_ids]
        saved = (len(packed_quads) * (24 if compact else 15)
                 + len(packed_pairs) * (8 if compact else 5))
        demote_reason: str | None = None
        if saved < len(unpaired):
            demote_reason = (
                f'uniform 64-bit fallback overhead ({len(unpaired)} singles) exceeds '
                f'packed savings ({saved} insns)'
            )
        else:
            for rec in unpaired:
                alloc = _pick_uniform64_single_gprs(rec, scratch)
                if alloc is None:
                    demote_reason = f'uniform 64-bit fallback single #{rec.site_id} lacks even GPR pair'
                    break
                uniform64_singles[rec.site_id] = alloc
        if demote_reason is not None:
            uniform64_singles.clear()
            for quad in packed_quads:
                for member in quad.members:
                    member.resources = scratch.allocate_record(member.pc, member.site)
                    fallback[member.site_id] = demote_reason
            for pair in packed_pairs:
                pair.first.resources = scratch.allocate_record(pair.first.pc, pair.first.site)
                pair.second.resources = scratch.allocate_record(pair.second.pc, pair.second.site)
                fallback[pair.first.site_id] = demote_reason
                fallback[pair.second.site_id] = demote_reason
            packed_quads.clear()
            packed_pairs.clear()
        else:
            for rec in unpaired:
                pair_lo, save_gpr = uniform64_singles[rec.site_id]
                rec.resources = replace(rec.resources, clock_gpr=pair_lo, predicate_save_gpr=save_gpr)

    return ProbeSchedule(
        physical, [], fallback, packed_pairs=packed_pairs, uniform64_singles=uniform64_singles,
        packed_quads=packed_quads,
    )


def _store_offset(words: Sequence[int], slot: int) -> int:
    """Byte offset of the first store taking this scoreboard slot."""
    return 16 * next(i for i, word in enumerate(words) if Control.from_word(word).read_barrier == slot)


def encode_records(
    records: Sequence[RecordProbe], pairs: Sequence[Writeback], insertion: dict[int, list[int]], *,
    arch: int, slab: WarpSlab, interleaved: bool, sunk: Sequence[SunkWriteback] = (),
    packed_pairs: Sequence[PackedPair] = (), shared_boundaries: Sequence[SharedBoundary] = (),
    uniform64_singles: Mapping[int, tuple[int, int | None]] | None = None,
    packed_quads: Sequence[PackedQuad] = (),
    packed_payload_pairs: Sequence[PackedPayloadPair] = (),
) -> None:
    """Encode each final allocation once. Keep insertion offsets relative to their original PCs."""
    sunk_ids = {item.record.site_id for item in sunk}
    skipped_followers = {member.site_id for sb in shared_boundaries for member in sb.followers}
    packed_first = {pair.first.site_id for pair in packed_pairs}
    packed_by_second = {pair.second.site_id: pair for pair in packed_pairs}
    quad_early = {member.site_id for quad in packed_quads for member in quad.members[:-1]}
    quad_by_last = {quad.members[3].site_id: quad for quad in packed_quads}
    payload_pair_first = {pair.first.site_id for pair in packed_payload_pairs}
    payload_pair_by_second = {pair.second.site_id: pair for pair in packed_payload_pairs}

    for record in records:
        if record.site_id in skipped_followers:
            record.words = []
            continue
        if (record.site_id in packed_first or record.site_id in packed_by_second
                or record.site_id in quad_early or record.site_id in quad_by_last
                or record.site_id in payload_pair_first or record.site_id in payload_pair_by_second):
            continue
        site, regs = record.site, record.resources
        wait = 1 << regs.scoreboard_slot if regs.reclaimed_scoreboard else 0
        if uniform64_singles and record.site_id in uniform64_singles:
            assert slab.stop_clamp is not None
            pair_lo, save_gpr = uniform64_singles[record.site_id]
            record.words = build_uniform64_single_words(
                record.site_id, slab.cursor_pair, pair_lo, regs.guard_predicate, regs.scoreboard_slot,
                stop_clamp=slab.stop_clamp, r_save_pred=save_gpr, reclaim_entry_wait=wait, arch=arch,
            )
            continue
        if regs.timer_and_tag is not None:
            timer_pair, tag = regs.timer_and_tag
            record.words = build_sync_anchor_words(
                record.site_id, slab.cursor_pair, timer_pair, regs.clock_gpr, tag, regs.guard_predicate,
                regs.scoreboard_slot, r_save_pred=regs.predicate_save_gpr, reclaim_entry_wait=wait,
                ring_wrap=slab.ring_wrap, stop_clamp=slab.stop_clamp, arch=arch,
            )
        else:
            payload = site.payload_register if site.payload_register is not None else 255
            # In stop mode each retained slot is written once. The reader takes only the tag from the overflow slot.
            record.elided = slab.ring_wrap is None and site.tag_only
            record.words = build_record_words(
                record.site_id, slab.cursor_pair, regs.clock_gpr, payload, regs.guard_predicate, regs.scoreboard_slot,
                payload_ur=site.payload_ur, payload_width=site.payload_width, coalesced=regs.coalesced,
                early_ur_move=record.site_id in sunk_ids and site.payload_ur is not None,
                elide_zero_payload=record.elided, r_save_pred=regs.predicate_save_gpr,
                reclaim_entry_wait=wait, ring_wrap=slab.ring_wrap, stop_clamp=slab.stop_clamp, arch=arch,
            )

    for pair in packed_pairs:
        assert slab.stop_clamp is not None
        pair.first.words, pair.second.words = build_packed_pair_words(
            pair.first.site_id, pair.second.site_id, slab.cursor_pair, pair.pair_gpr,
            pair.guard_predicate, pair.scoreboard_slot, stop_clamp=slab.stop_clamp, arch=arch,
        )

    for quad in packed_quads:
        assert slab.stop_clamp is not None
        sids = (quad.members[0].site_id, quad.members[1].site_id,
                quad.members[2].site_id, quad.members[3].site_id)
        words_tuple = build_packed_quad_words(
            sids, slab.cursor_pair, quad.quad_gpr, quad.guard_predicate, quad.scoreboard_slot,
            stop_clamp=slab.stop_clamp, arch=arch,
        )
        for member, mwords in zip(quad.members, words_tuple, strict=True):
            member.words = mwords

    for pp in packed_payload_pairs:
        assert slab.stop_clamp is not None
        pp.first.words, pp.second.words = build_packed_payload_pair_words(
            pp.first.site_id, pp.second.site_id, slab.cursor_pair, pp.quad_gpr,
            pp.guard_predicate, pp.scoreboard_slot,
            payload_a_gpr=pp.first.site.payload_register, payload_a_ur=pp.first.site.payload_ur,
            payload_b_gpr=pp.second.site.payload_register, payload_b_ur=pp.second.site.payload_ur,
            stop_clamp=slab.stop_clamp, arch=arch,
        )

    for item in sunk:
        record = item.record
        # build_record_words starts with [ELECT, CS2R, *tag_store_advance].
        # Keep CS2R at the sample. Hoist ELECT across proven independent
        # instructions or pay its full stall at the writeback boundary.
        elect_ctrl = Control.from_word(record.words[0])
        cs2r_ctrl = Control.from_word(record.words[1])
        cs2r_word = replace(cs2r_ctrl, stall=item.sample_stall).apply(record.words[1])
        sample = [cs2r_word]
        suffix = record.words[2:]
        src = record.site.payload_register
        high = record.resources.clock_gpr + 1
        if src is not None and src != 255 and src != high:
            # LEA with zero shift and offset preserves every lane's raw bits.
            # The tag calculation covers the copy-to-store dependency.
            copy = encode_lea_imm(high, src, 0, 0, Control(stall=1, yield_flag=False))
            if item.snapshot_gpr:
                sample.append(copy)
            else:
                suffix.insert(0, copy)
        elect_word = replace(elect_ctrl, stall=item.elect_stall).apply(record.words[0])
        insertion.setdefault(item.elect_pc, []).append(elect_word)
        if item.prepare_pc < item.pc:
            # Standard stop mode ends with STG, UISETP and UIADD3.64.
            preparation, suffix = suffix[:-3], suffix[-3:]
            offset = preparation[-1]
            preparation[-1] = replace(STOP_OFFSET_CONTROL, stall=item.offset_stall).apply(offset)
            insertion.setdefault(item.prepare_pc, []).extend(preparation)
        record.words = sample
        wb_prefix = insertion.setdefault(item.pc, [])
        record.store_offset = 16 * len(wb_prefix) + _store_offset(suffix, record.resources.scoreboard_slot)
        cursor = item.cursor
        if cursor is None:
            wb_prefix.extend(suffix)
            continue
        # Only standard single-store records have this two-word suffix.
        # Keep the unconditional source-read wait on UISETP and the original
        # uniform guard on UIADD3.64, even when both land at one boundary.
        *store_words, compare, advance = suffix
        cmp_ctrl = Control.from_word(compare)
        assert cmp_ctrl.wait_mask == 1 << record.resources.scoreboard_slot
        wb_prefix.extend(store_words)
        cmp_ctrl = replace(cmp_ctrl, stall=cursor.compare_stall, yield_flag=cursor.compare_stall > 11)
        inc_ctrl = replace(Control.from_word(advance), stall=cursor.advance_stall)
        insertion.setdefault(cursor.wait_pc, []).append(cmp_ctrl.apply(compare))
        insertion.setdefault(cursor.advance_pc, []).append(inc_ctrl.apply(advance))

    for writeback in pairs:
        # The only eligible template starts with ELECT and CS2R. Both stay at the sample PC.
        first, second = writeback.first, writeback.second
        tag_a, offset_a, store_a, wait_a, advance_a = first.words[2:]
        tag_b, offset_b, store_b, wait_b, advance_b = second.words[2:]
        if interleaved:
            # The second tag can hide the first store-read latency. Its offset needs the updated cursor.
            writes = [tag_a, offset_a, store_a, tag_b, wait_a, advance_a, offset_b, store_b, wait_b, advance_b]
        else:
            writes = first.words[2:] + second.words[2:]
        del first.words[2:], second.words[2:]
        # The second sample is first at its PC. A later writeback PC has no other site.
        prefix = second.words if writeback.pc == second.pc else insertion.setdefault(writeback.pc, [])
        first.store_offset = 16 * (len(prefix) + writes.index(store_a))
        second.store_offset = 16 * (len(prefix) + writes.index(store_b))
        prefix.extend(writes)

    for record in records:
        if not record.words:
            continue
        prefix = insertion.setdefault(record.pc, [])
        record.offset = 16 * len(prefix)
        if record.site_id in packed_first or record.site_id in quad_early or record.site_id in payload_pair_first or record.site_id in sunk_ids:
            record.clock_offset = record.offset
        elif record.site_id in packed_by_second:
            pair = packed_by_second[record.site_id]
            record.clock_offset = record.offset + 16
            offset = record.offset + _store_offset(record.words, pair.scoreboard_slot)
            pair.first.store_offset = pair.second.store_offset = offset
        elif record.site_id in quad_by_last:
            quad = quad_by_last[record.site_id]
            record.clock_offset = record.offset + 16
            offset = record.offset + _store_offset(record.words, quad.scoreboard_slot)
            for member in quad.members:
                member.store_offset = offset
        elif record.site_id in payload_pair_by_second:
            pp = payload_pair_by_second[record.site_id]
            record.clock_offset = record.offset + 16
            offset = record.offset + _store_offset(record.words, pp.scoreboard_slot)
            pp.first.store_offset = pp.second.store_offset = offset
        else:
            record.clock_offset = record.offset + (32 if record.resources.predicate_save_gpr is not None else 16)
        prefix.extend(record.words)

    for sb in shared_boundaries:
        for member in sb.followers:
            member.resources = sb.leader.resources
            member.offset = sb.leader.offset
            member.clock_offset = sb.leader.clock_offset
            member.store_offset = sb.leader.store_offset
