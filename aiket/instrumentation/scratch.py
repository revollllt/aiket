"""Choose temporary registers, predicates and scoreboard slots without changing the kernel allocation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from dataclasses import replace

from ..flow import register_liveness
from ..hazards import (
    pending_register_holds, pending_tensor_holds, tensor_fence_uses, unbarriered_async_reads,
    unbarriered_async_writes,
)
from ..isa import Instruction, arch_spec
from ..isa.opcodes import OBSERVATION_CUT_FAMILIES
from ..sites import StandaloneSite

RESERVED_TAIL_GPRS = 2  # SM90/SM120 reserve the top 2 registers of nominal allocation


def select_unused_ur_pairs(
    used_registers: set[str],
    entry_live_registers: frozenset[str] = frozenset(),
    *, max_scratch_ur: int = arch_spec(90).max_scratch_ur,
) -> tuple[int, int, int]:
    """Select (ur_base_pair, ur_cursor_pair, ur_init_tmp).

    ur_base_pair and ur_cursor_pair remain live for the whole kernel and must be
    completely untouched in U. ur_init_tmp is only live inside INIT (before
    original PC 0 executes), so an untouched UR is preferred with fallback to
    any UR dead at kernel entry.
    """
    free_pairs = [
        index for index in range(0, max_scratch_ur, 2)
        if f'UR{index}' not in used_registers and f'UR{index + 1}' not in used_registers
    ]
    if len(free_pairs) < 2:
        raise ValueError(f'Standalone splicer requires two untouched even UR pairs; found {free_pairs}')
    ur_cursor_pair = free_pairs[0]
    ur_base_pair = free_pairs[1]
    used_for_pairs = {ur_cursor_pair, ur_cursor_pair + 1, ur_base_pair, ur_base_pair + 1}
    free_singles = [
        index for index in range(max_scratch_ur, -1, -1)
        if index not in used_for_pairs and f'UR{index}' not in used_registers
    ]
    if free_singles:
        return ur_base_pair, ur_cursor_pair, free_singles[0]
    else:
        entry_dead_singles = [
            index for index in range(max_scratch_ur, -1, -1)
            if index not in used_for_pairs and f'UR{index}' not in entry_live_registers
        ]
        if not entry_dead_singles:
            raise ValueError('Standalone splicer requires one temporary UR dead at kernel entry for INIT')
        return ur_base_pair, ur_cursor_pair, entry_dead_singles[0]


def select_bounds_temps(
    used_registers: set[str], reserved_urs: set[int], overflow_mode: str, *,
    max_scratch_ur: int = arch_spec(90).max_scratch_ur,
) -> tuple[int, int]:
    """Select an untouched temporary UR and UP0..UP6 for the slab bounds check."""
    ur_tmp = next(
        (idx for idx in range(max_scratch_ur, -1, -1) if idx not in reserved_urs and f'UR{idx}' not in used_registers),
        None,
    )
    if ur_tmp is None:
        raise ValueError(f'{overflow_mode} mode requires one untouched UR outside the slab base and cursor pairs')
    up_tmp = next(
        (idx for idx in range(6, -1, -1) if f'UP{idx}' not in used_registers),
        None,
    )
    if up_tmp is None:
        raise ValueError(f'{overflow_mode} mode requires one untouched UP0..UP6')
    return ur_tmp, up_tmp


def usable_gpr_cap(guaranteed_cap: int) -> int:
    """Exclude the two hardware-reserved tail GPRs of the nominal allocation."""
    return max(0, min(guaranteed_cap - RESERVED_TAIL_GPRS, 255))


def even_gpr_pairs(free: Sequence[int]) -> list[int]:
    """Return the low halves of intact even pairs in ascending free GPR indices."""
    return [low for low, high in zip(free, free[1:]) if low % 2 == 0 and high == low + 1]


def pick_free_gprs(unavailable: set[str], cap: int, count: int, *, prefer_second_pair: bool = False) -> list[int]:
    """Return `count` physically free GPR indices below `cap` starting with an even pair."""
    free = [index for index in range(cap) if f'R{index}' not in unavailable]
    pairs = even_gpr_pairs(free)
    if not pairs:
        raise ValueError(
            f'No physically free even GPR pair below R{cap} '
            f'(top {RESERVED_TAIL_GPRS} GPRs reserved, '
            f'try --extra-registers for static-allocation kernels)'
        )
    selected_pairs = pairs[:2] if prefer_second_pair else pairs[:1]
    chosen = [reg for low in selected_pairs for reg in (low, low + 1)]
    rest = [r for r in free if r not in chosen]
    if len(free) < count:
        raise ValueError(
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
    other_site_pcs: set[int],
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
        if (nxt not in by_pc or nxt in branch_targets or nxt in other_site_pcs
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
        if cur in branch_targets or prev_pc not in by_pc or prev_pc in other_site_pcs:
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
