"""Choose temporary registers, predicates and scoreboard slots without changing the kernel allocation."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
from typing import NamedTuple

from ..flow import register_liveness
from ..hazards import (
    pending_register_holds, pending_tensor_holds, tensor_fence_uses, unbarriered_async_reads,
    unbarriered_async_writes,
)
from ..isa import Instruction, arch_spec
from ..isa.opcodes import OBSERVATION_CUT_FAMILIES
from ..sites import WARP_HEADER_BYTES, WARP_RECORD_BYTES, StandaloneSite

RESERVED_TAIL_GPRS = 2  # SM90/SM120 reserve the top 2 registers of nominal allocation


def select_unused_ur_pairs(
    used_registers: set[str],
    entry_live_registers: frozenset[str] = frozenset(),
    *, max_scratch_ur: int = arch_spec(90).max_scratch_ur,
) -> tuple[int, int, int]:
    """Return base, cursor and INIT temporary. Only INIT may borrow a register dead at entry."""
    pairs = [reg for reg in range(0, max_scratch_ur, 2)
             if f'UR{reg}' not in used_registers and f'UR{reg + 1}' not in used_registers]
    if len(pairs) < 2:
        raise ValueError(f'Standalone splicer requires two untouched even UR pairs; found {pairs}')
    cursor_pair, base_pair = pairs[:2]
    reserved = {cursor_pair, cursor_pair + 1, base_pair, base_pair + 1}
    singles = [reg for reg in range(max_scratch_ur, -1, -1) if reg not in reserved]
    for unavailable in (used_registers, entry_live_registers):
        for reg in singles:
            if f'UR{reg}' not in unavailable:
                return base_pair, cursor_pair, reg
    raise ValueError('Standalone splicer requires one temporary UR dead at kernel entry for INIT')


class CursorBounds(NamedTuple):
    """Uniform operands for wrapping a ring or clamping the cursor at the stop slot."""

    base_pair: int
    offset_ur: int
    limit_predicate: int
    limit_bytes: int


class RecordBoundsUnavailable(ValueError):
    """The record cursor cannot be bounded. Header-only storage has no such cursor check."""


@dataclass(frozen=True)
class WarpSlab:
    """Per-warp trace storage and its uniform registers, shared by INIT, records and EXIT."""

    base_pair: int
    cursor_pair: int
    init_ur: int
    size_bytes: int
    elide_zero_payload: bool
    stop_clamp: CursorBounds | None = None
    ring_wrap: CursorBounds | None = None


def allocate_warp_slab(
    rows: Sequence[Instruction], sites: Sequence[StandaloneSite], entry_live: frozenset[str], *,
    capacity: int, overflow_mode: str, max_scratch_ur: int,
) -> WarpSlab:
    """Size the record area and reserve the registers required by the overflow mode."""
    limit = WARP_HEADER_BYTES + capacity * WARP_RECORD_BYTES
    has_sync = any(site.phase == 'sync' for site in sites)
    if not sites:
        size = WARP_HEADER_BYTES
    elif overflow_mode == 'ring':
        # The second half of a retained SYNC can cross the logical limit.
        size = limit + (WARP_RECORD_BYTES if has_sync else 0)
    else:
        # An overflowing SYNC may follow a retained SYNC that straddles the limit.
        size = limit + (3 if has_sync else 1) * WARP_RECORD_BYTES
    if size >= 1 << 31:
        raise ValueError(f'{overflow_mode} mode warp slab size must be less than 2^31 bytes; got {size}')

    used = {reg for row in rows for reg in row.reads | row.writes if reg.startswith('U')}
    used.update(f'UR{site.payload_ur}' for site in sites if site.payload_ur is not None)
    # Reserve descriptor pairs even when nvdisasm omits a half from its life table.
    for row in rows:
        for match in re.finditer(r'g?desc\[UR(\d+)\]', row.text):
            base = int(match[1])
            used.update((f'UR{base}', f'UR{base + 1}'))

    base_pair, cursor_pair, init_ur = select_unused_ur_pairs(used, entry_live, max_scratch_ur=max_scratch_ur)
    if not sites:
        return WarpSlab(base_pair, cursor_pair, init_ur, size, elide_zero_payload=False)
    # INIT finishes before the first bounds check. Its UR can hold the offset
    # on every visit only if the original kernel never uses it.
    if f'UR{init_ur}' in used:
        raise RecordBoundsUnavailable(f'{overflow_mode} mode requires one untouched UR outside the slab base and cursor pairs')
    predicate = next((p for p in range(6, -1, -1) if f'UP{p}' not in used), None)
    if predicate is None:
        raise RecordBoundsUnavailable(f'{overflow_mode} mode requires one untouched UP0..UP6')
    bounds = CursorBounds(base_pair, init_ur, predicate, limit)
    if overflow_mode == 'ring':
        return WarpSlab(base_pair, cursor_pair, init_ur, size, elide_zero_payload=False, ring_wrap=bounds)
    # A zeroed slab keeps the payload zero only if no record can ever overwrite it.
    elide = not has_sync and all(site.payload_register is None and site.payload_ur is None for site in sites)
    return WarpSlab(base_pair, cursor_pair, init_ur, size, elide_zero_payload=elide, stop_clamp=bounds)


def usable_gpr_cap(guaranteed_cap: int) -> int:
    """Exclude the two hardware-reserved tail GPRs of the nominal allocation."""
    return max(0, min(guaranteed_cap - RESERVED_TAIL_GPRS, 255))


def even_gpr_pairs(free: Sequence[int]) -> list[int]:
    """Return the low halves of intact even pairs in ascending free GPR indices."""
    return [low for low, high in zip(free, free[1:]) if low % 2 == 0 and high == low + 1]


@dataclass(frozen=True)
class ProbeResources:
    clock_gpr: int
    guard_predicate: int
    scoreboard_slot: int
    predicate_save_gpr: int | None = None
    reclaimed_scoreboard: bool = False
    coalesced: bool = False
    timer_and_tag: tuple[int, int] | None = None  # SYNC globaltimer pair base and tag GPR.


class ScratchUnavailable(ValueError):
    """This instruction boundary cannot supply the probe's temporary registers."""


def pick_free_gprs(unavailable: set[str], cap: int, count: int, *, prefer_second_pair: bool = False) -> list[int]:
    """Return `count` physically free GPR indices below `cap` starting with an even pair."""
    free = [index for index in range(cap) if f'R{index}' not in unavailable]
    pairs = even_gpr_pairs(free)
    if not pairs:
        raise ScratchUnavailable(
            f'No physically free even GPR pair below R{cap} '
            f'(top {RESERVED_TAIL_GPRS} GPRs reserved, '
            f'try --extra-registers for static-allocation kernels)'
        )
    selected_pairs = pairs[:2] if prefer_second_pair else pairs[:1]
    chosen = [reg for low in selected_pairs for reg in (low, low + 1)]
    rest = [r for r in free if r not in chosen]
    if len(free) < count:
        raise ScratchUnavailable(
            f'Need {count} free GPRs (including even pair) below R{cap}; found {len(free)} '
            f'(try --extra-registers for static-allocation kernels)'
        )
    return chosen + rest[:count - len(chosen)]


def pick_free_scoreboard(occupied: set[int]) -> tuple[int, bool]:
    """Return (slot, needs_reclaim) from scoreboard slots 0..5."""
    for slot in range(6):
        if slot not in occupied:
            return slot, False
    return 0, True


def try_exit_resources(
    unavailable: set[str],
    cap: int,
    occupied: set[int],
    needs_reclaim: bool,
) -> tuple[list[int], int, int, int] | None:
    """Return (gt_pair_and_clk, pred, sb_slot, reclaim_wait) for a cold EXIT group, or None."""
    free_gprs = [index for index in range(cap) if f'R{index}' not in unavailable]
    pairs = even_gpr_pairs(free_gprs)
    if not pairs or len(free_gprs) < 3:
        return None
    preds = [p for p in range(7) if f'P{p}' not in unavailable]
    if not preds:
        return None
    sb_slot, reclaimed = pick_free_scoreboard(occupied)
    if reclaimed != needs_reclaim:
        return None
    pair_base = pairs[0]
    clk_gpr = next(reg for reg in free_gprs if reg not in {pair_base, pair_base + 1})
    reclaim_wait = (1 << sb_slot) if reclaimed else 0
    return [pair_base, pair_base + 1, clk_gpr], preds[0], sb_slot, reclaim_wait


def non_fallthrough_targets(
    by_pc: Mapping[int, Instruction],
    successors: Mapping[int, Set[int]],
) -> set[int]:
    """Return PCs targeted by any non-fallthrough CFG edge."""
    return {
        target
        for src_pc, targets in successors.items()
        for target in targets
        if target != src_pc + 16 or by_pc[src_pc].flow != 'fallthrough'
    }


def observation_safe_window_pcs(
    origin_pc: int,
    by_pc: Mapping[int, Instruction],
    branch_targets: set[int],
    site_pcs: set[int],
    payload_name: str | None,
    max_shift: int,
) -> list[int]:
    """Return [origin_pc, ...] within ±max_shift instructions without crossing observation cuts."""
    if max_shift <= 0:
        return [origin_pc]
    forward: list[int] = []
    cur = origin_pc
    for _ in range(max_shift):
        row = by_pc[cur]
        nxt = cur + 16
        if (nxt not in by_pc or nxt in branch_targets or nxt in site_pcs
                or row.flow != 'fallthrough'
                or row.family in OBSERVATION_CUT_FAMILIES
                or (payload_name is not None and payload_name in row.writes)):
            break
        forward.append(nxt)
        cur = nxt

    backward: list[int] = []
    cur = origin_pc
    for _ in range(max_shift):
        prev_pc = cur - 16
        if cur in branch_targets or prev_pc not in by_pc or prev_pc in site_pcs:
            break
        prev_row = by_pc[prev_pc]
        if (prev_row.flow != 'fallthrough'
                or prev_row.family in OBSERVATION_CUT_FAMILIES
                or (payload_name is not None and payload_name in prev_row.writes)):
            break
        backward.append(prev_pc)
        cur = prev_pc

    candidates = [origin_pc]
    for step in range(max(len(forward), len(backward))):
        if step < len(forward):
            candidates.append(forward[step])
        if step < len(backward):
            candidates.append(backward[step])
    return candidates


class Scratch:
    """Register availability at original PCs, shared by records, writeback and exits."""

    def __init__(self, rows: Sequence[Instruction], successors: dict[int, set[int]],
                 caps: dict[int, int], sites: Sequence[StandaloneSite]) -> None:
        self.by_pc = {row.pc: row for row in rows}
        self.successors = successors
        self.branch_targets = non_fallthrough_targets(self.by_pc, successors)
        self.caps = caps
        self.holds = pending_register_holds(rows, successors=successors)
        self.tensors = pending_tensor_holds(rows, successors=successors)
        self.future = tensor_fence_uses(rows, successors=successors)
        self.late_writes = unbarriered_async_writes(rows, successors)
        self.late_reads = unbarriered_async_reads(rows, successors)

        # Each payload is an extra use *before* its original instruction.
        reads: dict[int, set[str]] = {}
        for site in sites:
            name = site.payload_name
            if name is not None:
                reads.setdefault(site.original_pc, set()).add(name)
        self.live = register_liveness(
            [replace(row, reads=row.reads | reads[row.pc]) if row.pc in reads else row for row in rows],
            successors=successors,
        )

    def occupied_slots(self, pc: int) -> set[int]:
        holds = self.holds[pc]
        return {slot for slot, _ in holds.reads | holds.writes}

    def held(self, pc: int) -> set[str]:
        holds = self.holds[pc]
        return {reg for _, reg in holds.reads | holds.writes} | self.late_reads[pc] | self.late_writes[pc]

    def unavailable_at(self, pc: int) -> tuple[set[str], set[str]]:
        held = self.held(pc)
        tensors = self.tensors[pc]
        return held | self.live[pc] | tensors.open | tensors.committed | self.future[pc], held

    def allocate_record(self, pc: int, site: StandaloneSite) -> ProbeResources:
        """Allocate a complete RECORD or SYNC probe at one original instruction boundary."""
        cap = usable_gpr_cap(self.caps[pc])
        unavailable, held = self.unavailable_at(pc)
        payload = site.payload_name
        if payload is not None and any(reg == payload for _, reg in self.holds[pc].writes):
            raise ScratchUnavailable(f'Payload {payload} at {pc:#x} has an unretired scoreboard write')
        unavailable.update((payload,) if payload is not None else ())
        slot, reclaimed = pick_free_scoreboard(self.occupied_slots(pc))

        # A live predicate may be saved and restored. An outstanding access forbids borrowing it.
        free_preds = [p for p in range(7) if f'P{p}' not in unavailable]
        save_guard = not free_preds
        if free_preds:
            guard = free_preds[0]
        elif site.preserve_predicate is not None:
            guard = site.preserve_predicate
            if f'P{guard}' in held:
                raise ScratchUnavailable(f'Requested preserve_predicate P{guard} has pending hold at {pc:#x}')
        else:
            eligible = [p for p in range(7) if f'P{p}' not in held]
            if not eligible:
                raise ScratchUnavailable(f'All 7 predicates have pending variable-latency holds at {pc:#x}')
            guard = eligible[-1]

        if site.phase == 'sync':
            gprs = pick_free_gprs(unavailable, cap, 4 + int(save_guard))
            return ProbeResources(
                gprs[2], guard, slot, predicate_save_gpr=gprs[4] if save_guard else None,
                reclaimed_scoreboard=reclaimed, timer_and_tag=(gprs[0], gprs[3]),
            )

        required = 1 + int(save_guard)
        free = [reg for reg in range(cap) if f'R{reg}' not in unavailable]
        if len(free) < required:
            raise ScratchUnavailable(
                f'Need {required} physically free GPRs below R{cap}; found {len(free)} '
                f'(try --extra-registers for static-allocation kernels)'
            )
        # A single 64-bit store needs an even pair: clock in the low half, payload in the high half.
        payload_gpr = site.payload_register
        if site.payload_ur is not None and len(free) > required:
            pair = next(iter(even_gpr_pairs(free)), None)
        elif payload_gpr is not None and payload_gpr < 255 and payload_gpr % 2 and payload_gpr - 1 in free:
            pair = payload_gpr - 1
        else:
            pair = None
        clock = pair if pair is not None else free[0]
        if save_guard:
            saved = next(reg for reg in free if reg != clock and (pair is None or reg != pair + 1))
        else:
            saved = None
        return ProbeResources(clock, guard, slot, predicate_save_gpr=saved,
                              reclaimed_scoreboard=reclaimed, coalesced=pair is not None)
