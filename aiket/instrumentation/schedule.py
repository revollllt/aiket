"""Place record probes and verify deferred stores against the original control flow."""
from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..isa.opcodes import ARITHMETIC, ASYNC_TENSOR_FAMILIES, OBSERVATION_CUT_FAMILIES
from ..isa.sm90 import HGMMA_F32, WGMMA_COMMIT
from ..sites import StandaloneSite
from .probes import build_record_words, build_sync_anchor_words
from .scratch import (
    Scratch, even_gpr_pairs, observation_safe_window_pcs, pick_free_gprs, pick_free_scoreboard, usable_gpr_cap,
)

PROBE_SCHEDULES = ('immediate', 'deferred', 'interleaved')


@dataclass
class RecordProbe:
    pc: int  # Actual observation boundary in the original kernel.
    words: list[int]
    report: dict[str, object]
    offset: int = 0  # Bytes after the first insertion at this PC, before relocation.


def place_records(
    sites: Sequence[StandaloneSite], scratch: Scratch, *, arch: int, window_shift: int,
    ur_cursor_pair: int, ring_wrap: tuple[int, int, int, int] | None, stop_clamp: tuple[int, int, int, int] | None,
    elide_zero_payload: bool,
) -> list[RecordProbe]:
    """Try the requested PC first. Every alternative must preserve the observation."""
    records: list[RecordProbe] = []
    for index, site in enumerate(sites):
        site_id = index + 1
        payload_reg = site.payload_register if site.payload_register is not None else 255
        payload_ur = site.payload_ur
        payload_name = site.payload_name
        other_site_pcs = {s.original_pc for j, s in enumerate(sites) if j != index}
        candidates = observation_safe_window_pcs(
            site.original_pc, scratch.by_pc, scratch.branch_targets, other_site_pcs, payload_name, window_shift,
        )

        first_error: ValueError | None = None
        for cand_pc in candidates:
            try:
                cap = usable_gpr_cap(scratch.caps[cand_pc])
                unavailable, held = scratch.unavailable_at(cand_pc)
                if payload_name is not None:
                    if any(reg == payload_name for _, reg in scratch.holds[cand_pc].writes):
                        raise ValueError(f'Payload {payload_name} at {cand_pc:#x} has an unretired scoreboard write')
                    unavailable.add(payload_name)
                occupied_slots = scratch.occupied_slots(cand_pc)
                sb_slot, reclaimed = pick_free_scoreboard(occupied_slots)
                reclaim_wait = (1 << sb_slot) if reclaimed else 0

                is_sync = site.phase == 'sync'
                free_preds = [p for p in range(7) if f'P{p}' not in unavailable]
                save_guard = not free_preds
                if free_preds:
                    p_guard = free_preds[0]
                else:
                    if site.preserve_predicate is not None:
                        if f'P{site.preserve_predicate}' in held:
                            raise ValueError(
                                f'Requested preserve_predicate P{site.preserve_predicate} has pending hold at {cand_pc:#x}'
                            )
                        p_guard = site.preserve_predicate
                    else:
                        eligible_preds = [p for p in range(7) if f'P{p}' not in held]
                        if not eligible_preds:
                            raise ValueError(f'All 7 predicates have pending variable-latency holds at {cand_pc:#x}')
                        p_guard = eligible_preds[-1]

                if is_sync:
                    coalesced = False
                    need_count = 4 + int(save_guard)
                    gprs = pick_free_gprs(unavailable, cap, need_count)
                    r_gt_pair, r_clk, r_tag = gprs[0], gprs[2], gprs[3]
                    r_save_pred = gprs[4] if save_guard else None
                    probe_words = build_sync_anchor_words(
                        site_id, ur_cursor_pair, r_gt_pair, r_clk, r_tag, p_guard, sb_slot,
                        r_save_pred=r_save_pred, reclaim_entry_wait=reclaim_wait,
                        ring_wrap=ring_wrap, stop_clamp=stop_clamp, arch=arch,
                    )
                else:
                    need_count = 1 + int(save_guard)
                    free = [reg for reg in range(cap) if f'R{reg}' not in unavailable]
                    if len(free) < need_count:
                        raise ValueError(
                            f'Need {need_count} physically free GPRs below R{cap}; found {len(free)} '
                            f'(try --extra-registers for static-allocation kernels)'
                        )
                    if payload_ur is not None and len(free) > need_count:
                        pair_base = next(iter(even_gpr_pairs(free)), None)
                    elif payload_ur is None and payload_reg < 255 and payload_reg % 2 == 1 and payload_reg - 1 in free:
                        pair_base = payload_reg - 1
                    else:
                        pair_base = None
                    coalesced = pair_base is not None
                    r_clk = pair_base if pair_base is not None else free[0]
                    if save_guard:
                        r_save_pred = next(reg for reg in free if reg != r_clk and not (coalesced and reg == r_clk + 1))
                    else:
                        r_save_pred = None
                    probe_words = build_record_words(
                        site_id, ur_cursor_pair, r_clk, payload_reg, p_guard, sb_slot, payload_ur=payload_ur,
                        coalesced=coalesced, elide_zero_payload=elide_zero_payload, r_save_pred=r_save_pred,
                        reclaim_entry_wait=reclaim_wait, ring_wrap=ring_wrap, stop_clamp=stop_clamp, arch=arch,
                    )
                break
            except ValueError as exc:
                first_error = first_error or exc
        else:
            assert first_error is not None
            raise first_error
        pc = cand_pc
        shift_insns = (pc - site.original_pc) // 16
        records.append(RecordProbe(pc, probe_words, {
            'site_id': site_id,
            'requested_pc': site.original_pc,
            'original_pc': pc,
            'window_shift_insns': shift_insns,
            'name': site.name or site.meaning,
            'phase': site.phase,
            'meaning': site.meaning,
            'payload_register': site.payload_register,
            'payload_ur': site.payload_ur,
            'payload_addend': site.payload_addend or 0,
            'has_payload': (site.payload_register is not None or site.payload_ur is not None
                            or site.payload_addend is not None),
            'scratch_gpr': r_clk,
            'guard_predicate': p_guard,
            'preserved_predicate': p_guard if r_save_pred is not None else None,
            'predicate_save_gpr': r_save_pred,
            'scoreboard_slot': sb_slot,
            'reclaimed_scoreboard': reclaimed,
            'coalesced_record': coalesced,
            'probe_instruction_count': len(probe_words),
        }))
    return records


@dataclass(frozen=True)
class Writeback:
    first: int   # Index of the first record in the original plan.
    second: int
    pc: int      # Original boundary at which the two stores are inserted.
    store_offsets: tuple[int, int]


def schedule_writebacks(
    records: list[RecordProbe], insertion: dict[int, list[int]], scratch: Scratch, *,
    arch: int, extra_registers: int, probe_schedule: str, elide_zero_payload: bool,
    ur_cursor_pair: int, stop_clamp: tuple[int, int, int, int] | None,
    barrier_origins: Mapping[int, list[int]], text_size: int,
) -> tuple[list[Writeback], dict[int, str]]:
    """Move only writebacks. Never move a clock or change the order of site IDs at a shared PC."""
    by_pc = scratch.by_pc
    fallback: dict[int, str] = {}
    pairs: list[Writeback] = []
    arithmetic = ARITHMETIC | {'MUFU', 'F2FP'}

    def pair_resources(start: int, sample: int, end: int) -> tuple[int, int, int, int, int] | str:
        if arch != 90 or extra_registers:
            return 'requires SM90 with no extra registers'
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
        busy, _ = scratch.unavailable_at(end)
        cap = usable_gpr_cap(scratch.caps[end])
        for pc in range(start, end, 16):
            row = by_pc[pc]
            if row.flow != 'fallthrough' or scratch.successors[pc] != {pc + 16} or pc + 16 in scratch.branch_targets:
                return 'control flow or side entry'
            family = row.family
            # Only SS descriptors may bypass the arithmetic memory-operand check.
            if hgmma and family == 'HGMMA':
                allowed = (row.opcode.endswith('.BF16') and HGMMA_F32.fullmatch(row.opcode) is not None
                           and re.match(r'gdesc\[UR\d+\]', row.operands[1]) is not None)
            else:
                allowed = ((family in arithmetic and '[' not in row.text) or (hgmma and row.opcode == 'NOP')
                           or (pc >= sample and row.opcode in {'NOP', 'CS2R.32'}))
            if row.predicate is not None or not allowed:
                return 'outside unpredicated register arithmetic or SS HGMMA'
            unavailable, _ = scratch.unavailable_at(pc)
            busy.update(unavailable, row.reads, row.writes)
            cap = min(cap, usable_gpr_cap(scratch.caps[pc]))
        gprs = [r for r in range(cap) if f'R{r}' not in busy]
        preds = [p for p in range(7) if f'P{p}' not in busy]
        if len(gprs) < 2 or len(preds) < 2:
            return 'insufficient scratch across interval'
        # Both stores use the slot at the actual writeback PC. Their source
        # reads retire serially before the cursor can be advanced.
        occupied = scratch.occupied_slots(end)
        control = by_pc[end].control
        occupied.update((control.read_barrier, control.write_barrier))
        occupied.update(control.wait_slots)
        slot, reclaim = pick_free_scoreboard(occupied)
        if reclaim:
            return 'no free store barrier at writeback'
        return gprs[0], gprs[1], preds[0], preds[1], slot

    # Stable order matters for adjacent ranges that share a PC. Only the last
    # record at A and the first at B can straddle application instructions.
    pending = deque(sorted(range(len(records)), key=lambda index: records[index].pc))
    while pending:
        first = pending.popleft()
        if not pending:
            fallback[first + 1] = 'no following site'
            break
        second = pending[0]
        begin, sample = records[first].pc, records[second].pc
        # Two pre-MMA clocks can both survive the last instruction. If a
        # post-MMA site exists, leave it to pair with the last pre-MMA clock.
        after = sample + 16
        limit = records[pending[1]].pc if len(pending) > 1 else text_size
        if (begin < sample and by_pc[begin].opcode.startswith('HGMMA.')
                and by_pc[sample].opcode.startswith('HGMMA.') and after < limit):
            writeback = after
        else:
            writeback = sample
        resources = pair_resources(begin, sample, writeback)
        if isinstance(resources, str):
            fallback[first + 1] = resources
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
        clock_a, clock_b, guard_a, guard_b, slot = resources
        pending.popleft()
        tails = []
        for index, clock, guard in ((first, clock_a, guard_a), (second, clock_b, guard_b)):
            # Decompose the qualified zero-payload template before relocation.
            elect, read, tag, offset, store, wait, advance = build_record_words(
                index + 1, ur_cursor_pair, clock, 255, guard, slot,
                elide_zero_payload=True, stop_clamp=stop_clamp, arch=arch,
            )
            records[index].words = [elect, read]
            tails.append([tag, offset, store, wait, advance])
            records[index].report.update(scratch_gpr=clock, guard_predicate=guard, scoreboard_slot=slot,
                                       preserved_predicate=None, predicate_save_gpr=None, reclaimed_scoreboard=False)
        tag_a, offset_a, store_a, wait_a, advance_a = tails[0]
        tag_b, offset_b, store_b, wait_b, advance_b = tails[1]
        if probe_schedule == 'interleaved':
            # B's tag depends only on its clock. Put it in A's store-read
            # latency window. B's offset still needs the updated cursor.
            writes = [
                tag_a, offset_a, store_a, tag_b, wait_a, advance_a, offset_b, store_b, wait_b, advance_b,
            ]
        else:
            writes = tails[0] + tails[1]
        # The second sample is first at its PC. A later writeback PC has no other site.
        prefix = records[second].words if writeback == sample else insertion.setdefault(writeback, [])
        start = len(prefix)
        offsets = (16 * (start + writes.index(store_a)), 16 * (start + writes.index(store_b)))
        pairs.append(Writeback(first, second, writeback, offsets))
        prefix.extend(writes)
    return pairs, fallback
