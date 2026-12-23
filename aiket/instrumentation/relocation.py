"""Qualify indirect control flow, place exit probes and relocate text and constant-memory tables."""
from __future__ import annotations

import re
import struct
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace

from ..isa.elf import Cubin, decode_attributes, encode_attributes
from ..isa import (
    Control, Instruction, brx_base, encode_nop, relocate_branch, relocate_brx, relocate_call_rel,
    relocate_mov_imm32, relocate_ret_rel,
)
from ..isa.common import DISABLED_GUARDS
from ..isa.emit import encode_bra, encode_exit
from .probes import build_exit_anchor_words, build_reg_exit_flush_words
from .scratch import (
    Scratch, non_fallthrough_targets, pick_free_gprs, pick_free_scoreboard, try_exit_resources, usable_gpr_cap,
)

C2_TABLE_LOAD_RE = re.compile(
    r'^(?:@\S+\s+)?LDC\s+R(\d+),\s*c\[0x2\]\[R\d+(?:\+(0x[0-9a-fA-F]+|\d+))?\]$'
)


def guard_fields_from_predicate(predicate: str | None) -> tuple[int, bool]:
    if predicate is None:
        return 7, False
    negated = predicate.startswith('!')
    body = predicate[1:] if negated else predicate
    match = re.fullmatch(r'P([0-6])', body)
    if match is None:
        raise ValueError(f'Unsupported EXIT guard predicate for cold stub redirection: {predicate}')
    return int(match.group(1)), negated


@dataclass(frozen=True)
class BrxJumpTablePlan:
    old_base: int
    constant2_index: int
    table_byte_offset: int
    table_targets: tuple[int, ...]


def plan_brx_jump_tables(
    container: Cubin,
    rows: Sequence[Instruction],
    successors: Mapping[int, set[int]],
) -> dict[int, BrxJumpTablePlan]:
    """Qualify plain SM90 BRX instructions backed by `.nv.constant2.<kernel>` jump tables."""
    declared = container.indirect_targets()
    brx_indices = [idx for idx, row in enumerate(rows) if row.family == 'BRX']
    if not brx_indices:
        return {}
    c2_index = container.constant2_index()
    if c2_index is None:
        raise ValueError('Standalone splicer refuses BRX without a kernel .nv.constant2 jump-table section')
    if container.constant2_has_relocations(c2_index):
        raise ValueError('Standalone splicer refuses BRX whose .nv.constant2 section has ELF relocations')
    c2_data = container.sections[c2_index].data
    # Precompute incoming branch/jump targets so backward scan stays within one basic block.
    block_entries: set[int] = {0}
    for src_pc, edges in successors.items():
        for dst_pc in edges:
            if dst_pc != src_pc + 16:
                block_entries.add(dst_pc)
    plans: dict[int, BrxJumpTablePlan] = {}
    claimed_offsets: dict[int, int] = {}
    for brx_idx in brx_indices:
        row = rows[brx_idx]
        targets = declared.get(row.pc)
        if not targets:
            raise ValueError(f'Standalone splicer refuses BRX@{row.pc:#x} without EIATTR 0x34 declared targets')
        old_base = brx_base(row.word, row.pc)
        r_target = (row.word >> 24) & 255
        r_target_name = f'R{r_target}'
        table_offset: int | None = None
        scan_low = max(0, brx_idx - 16)
        for prev_idx in range(brx_idx - 1, scan_low - 1, -1):
            prev = rows[prev_idx]
            if prev.flow != 'fallthrough':
                break
            load_match = C2_TABLE_LOAD_RE.fullmatch(prev.text.strip())
            if load_match is not None and int(load_match.group(1)) == r_target:
                table_offset = int(load_match.group(2), 0) if load_match.group(2) is not None else 0
                break
            elif r_target_name in prev.writes:
                raise ValueError(
                    f'Standalone splicer refuses BRX@{row.pc:#x}: {r_target_name} defined by {prev.text} instead of c[0x2] table load'
                )
            if prev.pc in block_entries:
                break
        if table_offset is None:
            raise ValueError(f'Standalone splicer refuses BRX@{row.pc:#x}: no local LDC c[0x2] jump-table load found')
        table_bytes = 4 * len(targets)
        if table_offset % 4 != 0 or table_offset + table_bytes > len(c2_data):
            raise ValueError(
                f'Standalone splicer refuses BRX@{row.pc:#x}: c[0x2] table [{table_offset:#x}..{table_offset + table_bytes:#x}) out of bounds'
            )
        raw_entries = struct.unpack_from(f'<{len(targets)}i', c2_data, table_offset)
        resolved = tuple(old_base + entry for entry in raw_entries)
        if set(resolved) != set(targets):
            raise ValueError(
                f'Standalone splicer refuses BRX@{row.pc:#x}: c[0x2] entries {[hex(t) for t in resolved]} '
                f'do not match EIATTR 0x34 targets {[hex(t) for t in targets]}'
            )
        for slot_i, old_target in enumerate(resolved):
            word_off = table_offset + 4 * slot_i
            if word_off in claimed_offsets and claimed_offsets[word_off] != old_target:
                raise ValueError(f'Conflicting BRX jump-table entries at c[0x2]+{word_off:#x}')
            claimed_offsets[word_off] = old_target
        plans[row.pc] = BrxJumpTablePlan(old_base, c2_index, table_offset, resolved)
    return plans


def plan_call_rel_returns(
    rows: Sequence[Instruction],
    successors: Mapping[int, set[int]],
) -> dict[int, int]:
    """Qualify return-PC MOV materializers for intra-kernel CALL.REL.NOINC sites.

    SM90 ptxas emits `MOV Rk, <call_pc + 16>` immediately ahead of
    `CALL.REL.NOINC` so `RET.REL.NODEC` can return via `kernel_base + Rk`.
    Returns a map `{mov_pc: old_return_pc}` and fails closed if any call site
    lacks an unambiguous same-block return-PC MOV materializer.
    """
    call_rows = [row for row in rows if row.flow == 'call_rel' and row.predicate not in DISABLED_GUARDS]
    ret_rows = [row for row in rows if row.flow == 'ret_rel' and row.predicate not in DISABLED_GUARDS]
    if not call_rows and not ret_rows:
        return {}
    elif ret_rows and not call_rows:
        raise ValueError(f'Standalone splicer refuses RET.REL.NODEC@{ret_rows[0].pc:#x} without CALL.REL.NOINC')
    by_pc = {row.pc: row for row in rows}
    branch_targets = non_fallthrough_targets(by_pc, successors)
    mov_map: dict[int, int] = {}
    for row in call_rows:
        old_ret_pc = row.pc + 16
        if old_ret_pc not in by_pc:
            raise ValueError(f'CALL.REL.NOINC@{row.pc:#x} return PC {old_ret_pc:#x} outside text')
        matches: list[int] = []
        scan_pc = row.pc - 16
        for _ in range(16):
            prev = by_pc.get(scan_pc)
            if prev is None:
                break
            if prev.flow != 'fallthrough':
                break
            if (prev.word & 0xFFF) == 0x802 and prev.predicate is None:
                imm = (prev.word >> 32) & 0xFFFFFFFF
                if imm == old_ret_pc:
                    matches.append(prev.pc)
            if scan_pc in branch_targets:
                break
            scan_pc -= 16
        if len(matches) != 1:
            raise ValueError(
                f'Standalone splicer refuses CALL.REL.NOINC@{row.pc:#x}: expected 1 same-block '
                f'MOV imm32 materializer for return PC {old_ret_pc:#x}, found {len(matches)}'
            )
        mov_pc = matches[0]
        if mov_pc in mov_map and mov_map[mov_pc] != old_ret_pc:
            raise ValueError(f'Conflicting return-PC MOV materializer at {mov_pc:#x}')
        mov_map[mov_pc] = old_ret_pc
    return mov_map


@dataclass
class ExitProbes:
    inline: dict[int, int]         # Original EXIT PC -> modified EXIT word.
    redirects: dict[int, int]      # Conditional EXIT PC -> index of a shared stub.
    stubs: list[tuple[int, ...]]
    reports: list[dict[str, object]]


def place_exits(
    scratch: Scratch, insertion: dict[int, list[int]], *, arch: int, ur_base_pair: int,
    ring_head: tuple[int, int] | None,
    compact_slab_bytes: int | None = None,
    compact_ring: bool = False,
    reserved_gprs: Set[str] = frozenset(),
    reg_flush_slots: Sequence[tuple[int, int, int]] = (),
    reg_flush_exits: Set[int] | None = None,
) -> ExitProbes:
    """Keep predicated exits off the fall-through path and share compatible cold stubs."""
    exit_reports_by_pc: dict[int, dict[str, object]] = {}
    all_exit_pcs: list[int] = []
    cold_stubs: dict[tuple[int, ...], int] = {}  # Complete emitted words -> layout index.
    replaced_exit_words: dict[int, int] = {}
    conditional_exit_stub_index: dict[int, int] = {}
    cold_groups: list[tuple[int, set[str], set[int], bool, bool, list[tuple[int, str]]]] = []
    has_conditional_flush_exit = any(
        row.flow == 'exit' and row.predicate not in DISABLED_GUARDS and row.predicate is not None
        and row.pc in scratch.caps and (reg_flush_exits is None or row.pc in reg_flush_exits)
        for row in scratch.by_pc.values()
    )
    for row in scratch.by_pc.values():
        if row.flow != 'exit' or row.predicate in DISABLED_GUARDS or row.pc not in scratch.caps:
            continue
        pc = row.pc
        all_exit_pcs.append(pc)
        cap = usable_gpr_cap(scratch.caps[pc])
        occupied_slots = scratch.occupied_slots(pc)
        sb_slot, reclaimed = pick_free_scoreboard(occupied_slots)
        reclaim_wait = (1 << sb_slot) if reclaimed else 0
        flush_here = bool(reg_flush_slots) and (reg_flush_exits is None or pc in reg_flush_exits)
        # No future uses on the exiting path. Outstanding accesses still matter.
        tensors = scratch.tensors[pc]
        unavailable = scratch.held(pc) | tensors.open | tensors.committed | (reserved_gprs if flush_here else frozenset())
        if row.predicate is None:
            gprs = pick_free_gprs(unavailable, cap, 3)
            preds = [p for p in range(7) if f'P{p}' not in unavailable]
            if preds:
                guard_pred = preds[0]
                exit_wait = reclaim_wait
            else:
                # Drain scoreboard-only holds before ELECT overwrites a dead exit predicate.
                fixed = scratch.late_reads[pc] | scratch.late_writes[pc] | tensors.open | tensors.committed
                holds = scratch.holds[pc].reads | scratch.holds[pc].writes
                drainable = [
                    (
                        {slot for slot, reg in holds if reg == f'P{p}'},
                        p,
                    )
                    for p in range(7)
                    if f'P{p}' not in fixed
                ]
                if not drainable:
                    raise ValueError(f'No free predicate at unconditional EXIT {pc:#x}')
                wait_slots, guard_pred = min(drainable, key=lambda item: (len(item[0]), item[1]))
                exit_wait = reclaim_wait
                for slot in wait_slots:
                    exit_wait |= 1 << slot
            anchor_words = build_exit_anchor_words(
                ur_base_pair, gprs[0], gprs[2], guard_pred, sb_slot,
                reclaim_entry_wait=exit_wait, ring_head=ring_head,
                compact_slab_bytes=compact_slab_bytes, compact_ring=compact_ring, arch=arch,
            )
            if flush_here:
                extra_preds = [p for p in preds if p != guard_pred]
                if has_conditional_flush_exit and len(reg_flush_slots) > 1 and not extra_preds:
                    raise ValueError(f'Multi-range register-only mode needs an extra free predicate at EXIT {pc:#x}')
                p_guard = extra_preds[0] if extra_preds else guard_pred
                anchor_words.extend(build_reg_exit_flush_words(
                    ur_base_pair, guard_pred, p_guard if has_conditional_flush_exit else None, sb_slot, reg_flush_slots,
                    conditional_exit=has_conditional_flush_exit, arch=arch,
                ))
            insertion.setdefault(pc, []).extend(anchor_words)
            exit_ctrl = row.control
            replaced_exit_words[pc] = replace(exit_ctrl, wait_mask=exit_ctrl.wait_mask | (1 << sb_slot)).apply(row.word)
            exit_reports_by_pc[pc] = {
                'original_pc': pc,
                'kind': 'unconditional_inline',
                'gt_pair': [gprs[0], gprs[0] + 1],
                'clk_gpr': gprs[2],
                'guard_predicate': guard_pred,
                'scoreboard_slot': sb_slot,
            }
        else:
            cold_gprs = 4 if (compact_slab_bytes is not None and compact_slab_bytes > 32) else 3
            # Validate individual feasibility with descriptive errors before group merging.
            pick_free_gprs(unavailable, cap, cold_gprs)
            if not any(f'P{p}' not in unavailable for p in range(7)):
                raise ValueError(f'No free predicate for cold exit stub of {pc:#x}')
            for group_idx, (g_cap, g_unavail, g_occ, g_reclaim, g_flush, g_members) in enumerate(cold_groups):
                if g_reclaim != reclaimed or g_flush != flush_here:
                    continue
                cand_cap = min(g_cap, cap)
                cand_unavail = g_unavail | unavailable
                cand_occ = g_occ | occupied_slots
                if (try_exit_resources(cand_unavail, cand_cap, cand_occ, g_reclaim, gpr_count=cold_gprs) is not None
                        and (not flush_here or len(reg_flush_slots) <= 1
                             or sum(f'P{p}' not in cand_unavail for p in range(7)) >= 2)):
                    g_members.append((pc, row.predicate))
                    cold_groups[group_idx] = (cand_cap, cand_unavail, cand_occ, g_reclaim, g_flush, g_members)
                    break
            else:
                cold_groups.append((cap, unavailable, occupied_slots, reclaimed, flush_here, [(pc, row.predicate)]))

    cold_gprs = 4 if (compact_slab_bytes is not None and compact_slab_bytes > 32) else 3
    for g_cap, g_unavail, g_occ, g_reclaim, g_flush, g_members in cold_groups:
        allocated = try_exit_resources(g_unavail, g_cap, g_occ, g_reclaim, gpr_count=cold_gprs)
        if allocated is None:
            raise ValueError('Failed to allocate shared cold EXIT stub resources')
        gprs, pred, sb_slot, reclaim_wait = allocated
        stub_words = build_exit_anchor_words(
            ur_base_pair, gprs[0], gprs[2], pred, sb_slot,
            reclaim_entry_wait=reclaim_wait, ring_head=ring_head,
            compact_slab_bytes=compact_slab_bytes, compact_ring=compact_ring,
            r_save_cursor=gprs[3] if len(gprs) > 3 else None, arch=arch,
        )
        if g_flush:
            extra_preds = [p for p in range(7) if p != pred and f'P{p}' not in g_unavail]
            if len(reg_flush_slots) > 1 and not extra_preds:
                raise ValueError('Multi-range register-only mode needs an extra free predicate at conditional EXIT')
            p_guard = extra_preds[0] if extra_preds else pred
            stub_words.extend(build_reg_exit_flush_words(
                ur_base_pair, pred, p_guard, sb_slot, reg_flush_slots,
                conditional_exit=True, arch=arch,
            ))
        stub_words.append(encode_exit(7, False, Control(stall=1, yield_flag=False, wait_mask=1 << sb_slot)))
        stub_index = cold_stubs.setdefault(tuple(stub_words), len(cold_stubs))
        for pc, orig_guard in g_members:
            conditional_exit_stub_index[pc] = stub_index
            exit_reports_by_pc[pc] = {
                'original_pc': pc,
                'kind': 'conditional_cold_stub',
                'original_guard': orig_guard,
                'gt_pair': [gprs[0], gprs[0] + 1],
                'clk_gpr': gprs[2],
                'guard_predicate': pred,
                'scoreboard_slot': sb_slot,
            }
    exit_reports = [exit_reports_by_pc[pc] for pc in all_exit_pcs]
    return ExitProbes(replaced_exit_words, conditional_exit_stub_index, list(cold_stubs), exit_reports)


def relocate(
    container: Cubin, rows: Sequence[Instruction], insertion: Mapping[int, list[int]], exits: ExitProbes,
    *, init_bytes: int, target_register_count: int, brx_plans: Mapping[int, BrxJumpTablePlan],
    call_return_movs: Mapping[int, int],
) -> tuple[dict[int, int], int, int]:
    """Rewrite text and branch targets. Return pre-probe entries, branch count and call count."""
    pc_map: dict[int, int] = {}
    entry_map: dict[int, int] = {}
    cursor = 0
    for row in rows:
        entry_map[row.pc] = cursor
        cursor += 16 * len(insertion.get(row.pc, ()))
        pc_map[row.pc] = cursor
        cursor += 16
    # Align cold stubs right after original text (already 16-byte aligned).
    cold_stub_pcs: list[int] = []
    for stub_words in exits.stubs:
        cold_stub_pcs.append(cursor)
        cursor += 16 * len(stub_words)

    # An internal branch/call targeting original PC 0 must land AFTER INIT so
    # INIT executes exactly once at kernel launch entry.
    branch_entry_map = dict(entry_map)
    branch_entry_map[0] = init_bytes

    emitted: list[int] = []
    relocated_branches = 0
    relocated_calls = 0
    c2_updates_by_section: dict[int, dict[int, int]] = {}
    for row in rows:
        emitted.extend(insertion.get(row.pc, ()))
        new_pc = pc_map[row.pc]
        if row.pc in exits.redirects:
            guard_pred, negated = guard_fields_from_predicate(row.predicate)
            stub_target = cold_stub_pcs[exits.redirects[row.pc]]
            # Keep the EXIT controls and the three opaque bits above them.
            branch = encode_bra(guard_pred, negated, new_pc, stub_target, row.control)
            emitted.append(branch | (row.word & (7 << 125)))
            relocated_branches += 1
        elif row.pc in exits.inline:
            emitted.append(exits.inline[row.pc])
        elif row.pc in brx_plans:
            plan = brx_plans[row.pc]
            new_base = plan.old_base
            emitted.append(relocate_brx(row.word, row.pc, new_pc, new_base))
            sec_updates = c2_updates_by_section.setdefault(plan.constant2_index, {})
            for slot_i, old_target in enumerate(plan.table_targets):
                new_offset = branch_entry_map[old_target] - new_base
                if not -(1 << 31) <= new_offset < (1 << 31) or new_offset % 16 != 0:
                    raise ValueError(f'Relocated BRX jump-table offset invalid: {new_offset:#x}')
                sec_updates[plan.table_byte_offset + 4 * slot_i] = new_offset
            relocated_branches += 1
        elif row.flow == 'call_rel':
            assert row.target is not None
            emitted.append(relocate_call_rel(row.word, row.pc, new_pc, branch_entry_map[row.target]))
            relocated_calls += 1
        elif row.flow == 'ret_rel':
            # RET.REL.NODEC adds kernel base (0x0) + return-PC GPR materialized by MOV imm32.
            emitted.append(relocate_ret_rel(row.word, row.pc, new_pc, 0))
            relocated_calls += 1
        elif row.pc in call_return_movs:
            old_ret_pc = call_return_movs[row.pc]
            emitted.append(relocate_mov_imm32(row.word, old_ret_pc, branch_entry_map[old_ret_pc]))
        elif row.target is not None:
            target_pc = branch_entry_map[row.target]
            emitted.append(relocate_branch(row.word, row.pc, new_pc, target_pc))
            relocated_branches += 1
        else:
            emitted.append(row.word)

    for c2_index, sec_updates in c2_updates_by_section.items():
        container.rewrite_constant2_words(c2_index, sec_updates)

    for stub_words in exits.stubs:
        emitted.extend(stub_words)

    # Preserve ELF .text alignment (128 bytes = 8 SASS instructions) after appending cold stubs.
    text_align_slots = max(1, container.sections[container.text_index].alignment // 16)
    pad_slots = (-len(emitted)) % text_align_slots
    for _ in range(pad_slots):
        emitted.append(encode_nop(Control(stall=1, yield_flag=False)))

    if target_register_count != container.register_count:
        index = next(i for i, section in enumerate(container.sections) if section.name == '.nv.info')
        attrs = decode_attributes(container.sections[index].data)
        for attr in attrs:
            if attr.kind != 0x2F or not isinstance(attr.value, bytes):
                continue
            symbol = int.from_bytes(attr.value[:4], 'little')
            if symbol == container.symbol_index:
                attr.value = struct.pack('<II', symbol, target_register_count)
        container.sections[index].data = encode_attributes(attrs)

    container.replace_text(b''.join(word.to_bytes(16, 'little') for word in emitted), pc_map, entry_map=branch_entry_map)
    return entry_map, relocated_branches, relocated_calls
