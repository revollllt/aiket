"""Place record probes and verify deferred stores against the original control flow."""
from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from ..isa.opcodes import ARITHMETIC, ASYNC_TENSOR_FAMILIES, OBSERVATION_CUT_FAMILIES
from ..isa.sm90 import WGMMA_COMMIT, hgmma_f32_n
from ..placement.sites import StandaloneSite
from .probes import build_record_words, build_sync_anchor_words
from .scratch import (
    ProbeResources, Scratch, ScratchUnavailable, WarpSlab, observation_safe_window_pcs,
    pick_free_scoreboard, usable_gpr_cap,
)

PROBE_SCHEDULES = ('immediate', 'deferred', 'interleaved')
GPR_SHORTAGE = 'insufficient scratch GPRs across interval'
PREDICATE_SHORTAGE = 'insufficient scratch predicates across interval'
PENDING_WAIT = 'automatic pairing would move a store past a pending scoreboard wait'


@dataclass
class RecordProbe:
    site_id: int
    site: StandaloneSite
    pc: int  # Actual observation boundary in the original kernel.
    resources: ProbeResources
    words: list[int] = field(default_factory=list)
    offset: int = 0  # Byte offset within the insertions at this boundary.
    store_offset: int = 0  # Byte offset of a deferred store at its writeback PC.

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
            'has_payload': (site.payload_register is not None or site.payload_ur is not None
                            or site.payload_addend is not None),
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
class ProbeSchedule:
    records: list[RecordProbe]
    pairs: list[Writeback]
    fallback: dict[int, str]
    growth: int = 0  # Beyond the cap already used for immediate placement.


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
    elide_zero_payload: bool, barrier_origins: Mapping[int, list[int]], text_size: int,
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
        if not elide_zero_payload:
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
    elide_zero_payload: bool, barrier_origins: Mapping[int, list[int]], text_size: int,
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
            trial, scratch, arch=arch, growth=growth, elide_zero_payload=elide_zero_payload,
            barrier_origins=barrier_origins, text_size=text_size, previous=previous,
            guard_waits=automatic and previous is not None, compact=compact,
        )
        if growth and previous is not None and len(pairs) == len(previous.pairs):
            previous.fallback.update(fallback)
            continue
        previous = ProbeSchedule(trial, pairs, fallback, growth)
        choices[growth] = previous
    return list(reversed(choices.values()))


def encode_records(
    records: Sequence[RecordProbe], pairs: Sequence[Writeback], insertion: dict[int, list[int]], *,
    arch: int, slab: WarpSlab, interleaved: bool,
) -> None:
    """Encode each final allocation once. Keep insertion offsets relative to their original PCs."""
    for record in records:
        site, regs = record.site, record.resources
        wait = 1 << regs.scoreboard_slot if regs.reclaimed_scoreboard else 0
        if regs.timer_and_tag is not None:
            timer_pair, tag = regs.timer_and_tag
            record.words = build_sync_anchor_words(
                record.site_id, slab.cursor_pair, timer_pair, regs.clock_gpr, tag, regs.guard_predicate,
                regs.scoreboard_slot, r_save_pred=regs.predicate_save_gpr, reclaim_entry_wait=wait,
                ring_wrap=slab.ring_wrap, stop_clamp=slab.stop_clamp, arch=arch,
            )
        else:
            payload = site.payload_register if site.payload_register is not None else 255
            record.words = build_record_words(
                record.site_id, slab.cursor_pair, regs.clock_gpr, payload, regs.guard_predicate, regs.scoreboard_slot,
                payload_ur=site.payload_ur, payload_width=site.payload_width, coalesced=regs.coalesced,
                elide_zero_payload=slab.elide_zero_payload, r_save_pred=regs.predicate_save_gpr,
                reclaim_entry_wait=wait, ring_wrap=slab.ring_wrap, stop_clamp=slab.stop_clamp, arch=arch,
            )

    for pair in pairs:
        # The only eligible template starts with ELECT and CS2R. Both stay at the sample PC.
        first, second = pair.first, pair.second
        tag_a, offset_a, store_a, wait_a, advance_a = first.words[2:]
        tag_b, offset_b, store_b, wait_b, advance_b = second.words[2:]
        if interleaved:
            # The second tag can hide the first store-read latency. Its offset needs the updated cursor.
            writes = [tag_a, offset_a, store_a, tag_b, wait_a, advance_a, offset_b, store_b, wait_b, advance_b]
        else:
            writes = first.words[2:] + second.words[2:]
        del first.words[2:], second.words[2:]
        # The second sample is first at its PC. A later writeback PC has no other site.
        prefix = second.words if pair.pc == second.pc else insertion.setdefault(pair.pc, [])
        first.store_offset = 16 * (len(prefix) + writes.index(store_a))
        second.store_offset = 16 * (len(prefix) + writes.index(store_b))
        prefix.extend(writes)

    for record in records:
        prefix = insertion.setdefault(record.pc, [])
        record.offset = 16 * len(prefix)
        prefix.extend(record.words)
