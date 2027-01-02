"""Choose temporary registers, predicates and scoreboard slots without changing the kernel allocation."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
from typing import NamedTuple

from ..isa.flow import register_liveness
from ..isa.hazards import (
    held_slots, pending_register_holds, pending_tensor_holds, tensor_fence_uses, unbarriered_async_reads,
    unbarriered_async_writes,
)
from ..isa import Instruction, arch_spec
from ..isa.opcodes import OBSERVATION_CUT_FAMILIES
from ..placement.sites import WARP_HEADER_BYTES, WARP_RECORD_BYTES, StandaloneSite

RESERVED_TAIL_GPRS = 2  # SM90/SM120 reserve the top 2 registers of nominal allocation


def used_uniform_registers(rows: Sequence[Instruction], sites: Sequence[StandaloneSite] = ()) -> set[str]:
    used = {reg for row in rows for reg in row.reads | row.writes if reg.startswith('U')}
    for site in sites:
        if site.payload_ur is not None:
            used.add(f'UR{site.payload_ur}')
            if site.payload_width == 64:
                used.add(f'UR{site.payload_ur + 1}')
    # Reserve descriptor pairs even when nvdisasm omits a half from its life table.
    for row in rows:
        for match in re.finditer(r'g?desc\[UR(\d+)\]', row.text):
            base = int(match[1])
            used.update((f'UR{base}', f'UR{base + 1}'))
    return used


def unused_ur_pairs(used: Set[str], max_scratch_ur: int) -> list[int]:
    return [reg for reg in range(0, max_scratch_ur, 2)
            if f'UR{reg}' not in used and f'UR{reg + 1}' not in used]


def select_unused_ur_pairs(
    used_registers: set[str],
    entry_live_registers: frozenset[str] = frozenset(),
    *, max_scratch_ur: int = arch_spec(90).max_scratch_ur,
) -> tuple[int, int, int]:
    """Return base, cursor and INIT temporary. Only INIT may borrow a register dead at entry."""
    pairs = unused_ur_pairs(used_registers, max_scratch_ur)
    if len(pairs) < 2:
        raise ValueError(f'Standalone splicer requires two untouched even UR pairs; found {pairs}')
    cursor_pair, base_pair = pairs[:2]
    reserved = {cursor_pair, cursor_pair + 1, base_pair, base_pair + 1}
    return base_pair, cursor_pair, select_init_ur(reserved, used_registers, entry_live_registers, max_scratch_ur)


class CursorBounds(NamedTuple):
    """Operands for wrapping a ring or clamping the cursor at the stop slot.

    In compact 2-UR / 0-UP mode, ``offset_ur`` and ``limit_predicate`` are None
    and ``slab_bytes`` holds the power-of-2 slab stride used for bitmask recovery.
    """

    base_pair: int
    offset_ur: int | None
    limit_predicate: int | None
    limit_bytes: int
    slab_bytes: int = 0


class RecordBoundsUnavailable(ValueError):
    """The record cursor cannot be bounded. Header-only storage has no such cursor check."""


@dataclass(frozen=True)
class WarpSlab:
    """Per-warp trace storage and its uniform registers, shared by INIT, records and EXIT."""

    base_pair: int
    cursor_pair: int
    init_ur: int
    size_bytes: int
    stop_clamp: CursorBounds | None = None
    ring_wrap: CursorBounds | None = None
    compact: bool = False
    effective_capacity: int = 0


def select_init_ur(
    reserved: set[int],
    used_registers: set[str],
    entry_live_registers: frozenset[str],
    max_scratch_ur: int, *, owner: str = 'Standalone splicer',
) -> int:
    """Pick an untouched UR if available, otherwise an entry-dead UR for INIT."""
    singles = [reg for reg in range(max_scratch_ur, -1, -1) if reg not in reserved]
    for unavailable in (used_registers, entry_live_registers):
        for reg in singles:
            if f'UR{reg}' not in unavailable:
                return reg
    raise ValueError(f'{owner} requires one temporary UR dead at kernel entry for INIT')


def compact_fitted_capacity(capacity: int, *, overflow_mode: str, has_wide: bool) -> int:
    """Fit a power-of-two default capacity tightly into its natural power-of-two compact slab.

    Avoids doubling slab memory for just 40-56 header/overflow bytes (e.g. 1024 -> 1019 fits
    8,192 B instead of 16,384 B; 128 -> 123 fits 1,024 B instead of 2,048 B).
    """
    if capacity < 16 or (capacity & (capacity - 1)) != 0:
        return capacity
    target_slab = capacity * WARP_RECORD_BYTES
    if overflow_mode == 'ring':
        overhead = WARP_HEADER_BYTES + (WARP_RECORD_BYTES if has_wide else 0)
        fitted = (target_slab - overhead - 1) // WARP_RECORD_BYTES
        if has_wide:
            fitted &= ~1
        return fitted if fitted >= 2 else capacity
    overhead = WARP_HEADER_BYTES + (3 if has_wide else 1) * WARP_RECORD_BYTES
    fitted = (target_slab - overhead) // WARP_RECORD_BYTES
    return fitted if fitted >= 1 else capacity


def allocate_warp_slab(
    rows: Sequence[Instruction], sites: Sequence[StandaloneSite], entry_live: frozenset[str], *,
    capacity: int, overflow_mode: str, max_scratch_ur: int,
    auto_capacity: bool = False, force_compact: bool = False, has_packed128: bool = False,
) -> WarpSlab:
    """Size the record area and reserve the registers required by the overflow mode.

    Prefers the fast 5-UR + 1-UP uniform-datapath bounds check when two untouched
    even UR pairs, one extra untouched UR, and one untouched UP0..UP6 exist.
    Automatically falls back to the compact 2-UR + 0-UP power-of-2 aligned slab
    when uniform registers or uniform predicates are exhausted (or ``force_compact``).
    """
    has_wide = has_packed128 or any(site.phase == 'sync' or site.payload_width == 64 for site in sites)

    def _raw_size(cap: int) -> tuple[int, int]:
        lim = WARP_HEADER_BYTES + cap * WARP_RECORD_BYTES
        if not sites:
            return lim, WARP_HEADER_BYTES
        if overflow_mode == 'ring':
            # The second half of a retained 2-slot record (SYNC or 64-bit payload) can cross the logical limit.
            return lim, lim + (WARP_RECORD_BYTES if has_wide else 0)
        # An overflowing 2-slot record may follow a retained 2-slot record that straddles the limit.
        size = lim + (3 if has_wide else 1) * WARP_RECORD_BYTES
        if has_packed128:
            size = (size + 15) & ~15
        return lim, size

    eff_cap = (compact_fitted_capacity(capacity, overflow_mode=overflow_mode, has_wide=has_wide)
               if auto_capacity and sites else capacity)
    limit, raw_size = _raw_size(eff_cap)
    if raw_size >= 1 << 31:
        raise ValueError(f'{overflow_mode} mode warp slab size must be less than 2^31 bytes; got {raw_size}')

    used = used_uniform_registers(rows, sites)
    pairs = unused_ur_pairs(used, max_scratch_ur)
    if not pairs:
        raise ValueError(f'Standalone splicer requires at least one untouched even UR pair; found {pairs}')

    # Fast 5-UR + 1-UP path (or 2-pair header-only path).
    if not force_compact and len(pairs) >= 2:
        cursor_pair, base_pair = pairs[:2]
        init_ur = select_init_ur({cursor_pair, cursor_pair + 1, base_pair, base_pair + 1},
                                  used, entry_live, max_scratch_ur)
        if not sites:
            return WarpSlab(base_pair, cursor_pair, init_ur, raw_size)
        predicate = next((p for p in range(6, -1, -1) if f'UP{p}' not in used), None)
        if f'UR{init_ur}' not in used and predicate is not None:
            bounds = CursorBounds(base_pair, init_ur, predicate, limit)
            if overflow_mode == 'ring':
                return WarpSlab(base_pair, cursor_pair, init_ur, raw_size,
                                ring_wrap=bounds, effective_capacity=eff_cap)
            return WarpSlab(base_pair, cursor_pair, init_ur, raw_size,
                            stop_clamp=bounds, effective_capacity=eff_cap)

    # Compact 2-UR + 0-UP power-of-2 aligned slab path.
    cursor_pair = pairs[0]
    init_ur = select_init_ur({cursor_pair, cursor_pair + 1}, used, entry_live, max_scratch_ur)
    if not sites:
        return WarpSlab(cursor_pair, cursor_pair, init_ur, WARP_HEADER_BYTES, compact=True)
    # Compact stop mode needs max_cursor_offset < size and max_written <= size (raw_size <= size).
    # Compact ring mode advances before checking, so max_new_offset == raw_size must stay strictly < size.
    size = 1 << (raw_size.bit_length() if overflow_mode == 'ring' else (raw_size - 1).bit_length())
    if size >= 1 << 31:
        raise ValueError(f'{overflow_mode} mode compact warp slab size must be less than 2^31 bytes; got {size}')
    bounds = CursorBounds(cursor_pair, None, None, limit, size)
    if overflow_mode == 'ring':
        return WarpSlab(cursor_pair, cursor_pair, init_ur, size,
                        ring_wrap=bounds, compact=True, effective_capacity=eff_cap)
    return WarpSlab(cursor_pair, cursor_pair, init_ur, size,
                    stop_clamp=bounds, compact=True, effective_capacity=eff_cap)


def usable_gpr_cap(guaranteed_cap: int) -> int:
    """Exclude the two hardware-reserved tail GPRs of the nominal allocation."""
    return max(0, min(guaranteed_cap - RESERVED_TAIL_GPRS, 255))


def even_gpr_pairs(free: Sequence[int]) -> list[int]:
    """Return the low halves of intact even pairs in ascending free GPR indices."""
    return [low for low, high in zip(free, free[1:]) if low % 2 == 0 and high == low + 1]


def aligned_gpr_quads(free: Sequence[int]) -> list[int]:
    """Return the bases of intact 4-aligned GPR quads (`base..base+3 <= R251`) in ascending order."""
    free_set = set(free)
    return [base for base in free if base % 4 == 0 and base <= 248
            and (base + 1) in free_set and (base + 2) in free_set and (base + 3) in free_set]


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
    *,
    gpr_count: int = 3,
) -> tuple[list[int], int, int, int] | None:
    """Return (gt_pair_and_extras, pred, sb_slot, reclaim_wait) for a cold EXIT group, or None."""
    free_gprs = [index for index in range(cap) if f'R{index}' not in unavailable]
    pairs = even_gpr_pairs(free_gprs)
    if not pairs or len(free_gprs) < gpr_count:
        return None
    preds = [p for p in range(7) if f'P{p}' not in unavailable]
    if not preds:
        return None
    sb_slot, reclaimed = pick_free_scoreboard(occupied)
    if reclaimed != needs_reclaim:
        return None
    pair_base = pairs[0]
    rest = [reg for reg in free_gprs if reg not in {pair_base, pair_base + 1}]
    reclaim_wait = (1 << sb_slot) if reclaimed else 0
    return [pair_base, pair_base + 1, *rest[:gpr_count - 2]], preds[0], sb_slot, reclaim_wait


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
    payload_name: str | Sequence[str] | None,
    max_shift: int,
) -> list[int]:
    """Return [origin_pc, ...] within ±max_shift instructions without crossing observation cuts."""
    if max_shift <= 0:
        return [origin_pc]
    if payload_name is None:
        protected: frozenset[str] = frozenset()
    elif isinstance(payload_name, str):
        protected = frozenset((payload_name,))
    else:
        protected = frozenset(payload_name)
    forward: list[int] = []
    cur = origin_pc
    for _ in range(max_shift):
        row = by_pc[cur]
        nxt = cur + 16
        if (nxt not in by_pc or nxt in branch_targets or nxt in site_pcs
                or row.flow != 'fallthrough'
                or row.family in OBSERVATION_CUT_FAMILIES
                or bool(protected & row.writes)):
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
                or bool(protected & prev_row.writes)):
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
        self.slots = held_slots(rows, successors)
        self.tensors = pending_tensor_holds(rows, successors=successors)
        self.future = tensor_fence_uses(rows, successors=successors)
        self.late_writes = unbarriered_async_writes(rows, successors)
        self.late_reads = unbarriered_async_reads(rows, successors)

        # Each payload is an extra use *before* its original instruction.
        reads: dict[int, set[str]] = {}
        for site in sites:
            for name in site.payload_names:
                reads.setdefault(site.original_pc, set()).add(name)
        self.live = register_liveness(
            [replace(row, reads=row.reads | reads[row.pc]) if row.pc in reads else row for row in rows],
            successors=successors,
        )

    def occupied_slots(self, pc: int) -> set[int]:
        """Slots that an original instruction may still hold, including those that name no register."""
        return {slot for slot, _ in self.slots[pc]}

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
        tensors = self.tensors[pc]
        future = self.future[pc]
        late_writes = self.late_writes[pc]
        for payload in site.payload_names:
            if payload.startswith('R'):
                reg_idx = int(payload[1:])
                if not 0 <= reg_idx < cap:
                    raise ScratchUnavailable(
                        f'Payload {payload} at {pc:#x} exceeds guaranteed GPR allocation R{cap}'
                    )
            if any(reg == payload for _, reg in self.holds[pc].writes):
                raise ScratchUnavailable(f'Payload {payload} at {pc:#x} has an unretired scoreboard write')
            if payload in tensors.open or payload in tensors.committed:
                raise ScratchUnavailable(f'Payload {payload} at {pc:#x} has a pending WGMMA tensor operation')
            if payload in future or payload in late_writes:
                raise ScratchUnavailable(f'Payload {payload} at {pc:#x} has an unbarriered async/fence-sensitive write')
            unavailable.add(payload)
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
            free_sync = [reg for reg in range(cap) if f'R{reg}' not in unavailable]
            quads = aligned_gpr_quads(free_sync)
            if quads and len(free_sync) >= 4 + int(save_guard):
                q = quads[0]
                saved = next(reg for reg in free_sync if reg not in (q, q + 1, q + 2, q + 3)) if save_guard else None
                return ProbeResources(
                    q, guard, slot, predicate_save_gpr=saved,
                    reclaimed_scoreboard=reclaimed, coalesced=True, timer_and_tag=(q + 2, q),
                )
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
        # Coalesce 64-bit payload records into one STG.E.128 when a 4-aligned quad is free;
        # coalesce 32-bit payload records into one STG.E.64 when an even pair is free.
        payload_gpr = site.payload_register
        if site.payload_width == 64:
            quads = aligned_gpr_quads(free)
            if quads and len(free) >= 4 + int(save_guard):
                q = quads[0]
                saved = next(reg for reg in free if reg not in (q, q + 1, q + 2, q + 3)) if save_guard else None
                return ProbeResources(q, guard, slot, predicate_save_gpr=saved,
                                      reclaimed_scoreboard=reclaimed, coalesced=True)
            pair = None
        elif site.payload_ur is not None and len(free) > required:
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
