"""Encode INIT, RECORD, SYNC and EXIT sequences with the existing per-target instruction encoders."""
from __future__ import annotations

import struct
from dataclasses import replace
from functools import lru_cache

from ..isa.elf import Cubin
from ..isa import SUPPORTED_ARCHS, Control, arch_spec, encode_nop
from ..isa.emit import (
    SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z, SR_TID_X, SR_TID_Y, SR_TID_Z, SR_VIRTID, SR_VIRTUALSMID,
    encode_cs2r_clock32, encode_cs2r_globaltimer64, encode_elect, encode_iadd3_sub_acc, encode_imad_ru,
    encode_isetp_ge_u32_imm, encode_isetp_pred_from_gpr, encode_lea_imm, encode_lea_rr, encode_lop3_and_imm,
    encode_mov_r_ur, encode_r2ur, encode_s2r, encode_sel_save_pred, encode_shf_r_u32_hi, encode_stg_ur,
    encode_uiadd3_64_imm, encode_uiadd3_sub_ur, encode_uimad_wide_u32_imm, encode_uisetp_ge_u32_imm,
    encode_uldc_u32, encode_uldc_u64,
)
from ..placement.sites import SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES, WARP_SYNC_RECORD_BYTES
from .scratch import CursorBounds

C0_DIM_OFFSETS = {arch: arch_spec(arch).c0_dim_offsets for arch in SUPPORTED_ARCHS}


# Immutable controls without scoreboard dependencies, reused across probe templates.
_STALL_1 = Control(stall=1, yield_flag=False)
_STALL_6 = Control(stall=6, yield_flag=False)
_YIELD_13 = Control(stall=13, yield_flag=True)
STOP_OFFSET_CONTROL = Control(stall=5, yield_flag=False)
STOP_COMPARE_CONTROL = _YIELD_13
STOP_ADVANCE_CONTROL = _STALL_6


@lru_cache
def _store_control(slot: int, stall: int) -> Control:
    """Immutable store control shared by probes using the same scoreboard slot and latency."""
    return Control(stall=stall, yield_flag=False, read_barrier=slot)


def build_ring_wrap_words(
    ur_base_pair: int,
    ur_cursor_pair: int,
    ur_ring_tmp: int,
    up_ring_tmp: int,
    ring_limit_bytes: int,
    *,
    arch: int = 90,
) -> list[int]:
    """Wrap ur_cursor_pair back to ur_base_pair + WARP_HEADER_BYTES once offset >= ring_limit_bytes."""
    return [
        encode_uiadd3_sub_ur(ur_ring_tmp, ur_cursor_pair, ur_base_pair, _STALL_6, arch=arch),
        encode_uisetp_ge_u32_imm(up_ring_tmp, ur_ring_tmp, ring_limit_bytes, _YIELD_13, arch=arch),
        encode_uiadd3_64_imm(
            ur_cursor_pair,
            ur_base_pair,
            WARP_HEADER_BYTES,
            _STALL_6,
            up_guard=up_ring_tmp,
            arch=arch,
        ),
    ]


def build_record_tag(
    site_id: int, clock: int, tag: int, cursor: int, stop_clamp: CursorBounds | None, *, arch: int,
) -> list[int]:
    """Pack clock and site ID. In standard stop mode, overlap the uniform offset subtract."""
    if stop_clamp is None or stop_clamp.offset_ur is None:
        return [encode_lea_imm(tag, clock, site_id, SITE_ID_BITS, _STALL_6)]
    return [
        encode_lea_imm(tag, clock, site_id, SITE_ID_BITS, _STALL_1),
        encode_uiadd3_sub_ur(stop_clamp.offset_ur, cursor, stop_clamp.base_pair,
                             STOP_OFFSET_CONTROL, arch=arch),
    ]


def advance_cursor(
    cursor: int, record_bytes: int, store_slot: int, *, arch: int,
    stop_clamp: CursorBounds | None, ring_wrap: CursorBounds | None,
    scratch_gpr: int | None = None, guard_pred: int | None = None,
) -> list[int]:
    """Retire store source reads before moving the cursor for either RECORD or SYNC."""
    wait = 1 << store_slot
    if stop_clamp is not None and stop_clamp.offset_ur is not None:
        # The probe computed the offset before its first store.
        assert stop_clamp.limit_predicate is not None
        return [
            encode_uisetp_ge_u32_imm(stop_clamp.limit_predicate, stop_clamp.offset_ur,
                                     stop_clamp.limit_bytes, replace(STOP_COMPARE_CONTROL, wait_mask=wait), arch=arch),
            encode_uiadd3_64_imm(cursor, cursor, record_bytes, STOP_ADVANCE_CONTROL,
                                 up_guard=stop_clamp.limit_predicate, negated=True, arch=arch),
        ]
    words: list[int] = []
    if stop_clamp is not None:
        bounds = stop_clamp
    else:
        stall = 6 if ring_wrap is not None else 2
        words.append(encode_uiadd3_64_imm(cursor, cursor, record_bytes,
                                          Control(stall=stall, yield_flag=False, wait_mask=wait), arch=arch))
        if ring_wrap is None:
            return words
        if ring_wrap.offset_ur is not None:
            assert ring_wrap.limit_predicate is not None
            words.extend(build_ring_wrap_words(ring_wrap.base_pair, cursor, ring_wrap.offset_ur,
                                                ring_wrap.limit_predicate, ring_wrap.limit_bytes, arch=arch))
            return words
        bounds = ring_wrap
        wait = 0  # The advance already waited for the store.

    # Compact slabs recover the offset from the cursor. Stop checks before the
    # increment, ring checks after it and resets to the first record on wrap.
    assert scratch_gpr is not None and guard_pred is not None
    mask = bounds.slab_bytes - 1
    words.extend([
        encode_mov_r_ur(scratch_gpr, cursor, Control(stall=6, yield_flag=False, wait_mask=wait), arch=arch),
        encode_lop3_and_imm(scratch_gpr, scratch_gpr, mask, _STALL_6),
        encode_isetp_ge_u32_imm(guard_pred, scratch_gpr, bounds.limit_bytes, _YIELD_13),
        encode_mov_r_ur(scratch_gpr, cursor, _STALL_6, arch=arch),
    ])
    if stop_clamp is not None:
        words.append(encode_lea_imm(scratch_gpr, scratch_gpr, record_bytes, 0, _STALL_6,
                                    pred_guard=guard_pred, negated=True))
    else:
        words.extend([
            encode_lop3_and_imm(scratch_gpr, scratch_gpr, (~mask) & 0xFFFFFFFF, _STALL_6, pred_guard=guard_pred),
            encode_lea_imm(scratch_gpr, scratch_gpr, WARP_HEADER_BYTES, 0, _STALL_6, pred_guard=guard_pred),
        ])
    words.append(encode_r2ur(cursor, scratch_gpr, _YIELD_13, arch=arch))
    return words


def build_init_words(
    c0_param_offset: int,
    slab_bytes: int,
    ur_base_pair: int,
    ur_cursor_pair: int,
    ur_tmp: int,
    r_gt_pair: int,
    r_acc: int,
    r_tmp: int,
    p_init: int,
    *,
    init_1d_cta: bool = False,
    arch: int = 90,
    pack_entry_warpid: bool = False,
    advance_cursor: bool = True,
) -> list[int]:
    """Build warp-entry INIT probe: compute per-warp slab base/cursor + write entry anchor."""
    if pack_entry_warpid and arch != 90:
        raise ValueError(f'pack_entry_warpid is only verified on SM90; got sm_{arch}')
    # Entry runs at PC 0 before original kernel uses any scoreboard slot.
    sb_s2r = 0
    sb_smid = 1
    sb_stg = 2
    w_s2r = 1 << sb_s2r
    w_smid = 1 << sb_smid
    w_stg = 1 << sb_stg
    spec = arch_spec(arch)
    bdim_x, bdim_y, bdim_z, gdim_x, gdim_y = spec.c0_dim_offsets
    # SM120 LDCU requires >=6 cycles before a consumer wait_mask observes its
    # write_barrier; pad LDCU stalls on SM120 so INIT never races past LDCU.
    load_barrier = sb_s2r if spec.use_ldcu else 7
    dim_control = Control(stall=spec.dim_load_stall, yield_flag=False, write_barrier=load_barrier)
    first_dim_control = replace(dim_control, stall=1) if spec.use_ldcu else dim_control
    stg_wait_stall = spec.stg_wait_stall
    words = [
        # global_tid = (((((ctaid.z * gridDim.y + ctaid.y) * gridDim.x + ctaid.x)
        #                 * blockDim.z + tid.z) * blockDim.y + tid.y) * blockDim.x + tid.x)
        encode_uldc_u32(ur_tmp, gdim_y, first_dim_control, arch=arch),
        encode_s2r(r_acc, SR_CTAID_Z, Control(stall=1, yield_flag=False, write_barrier=sb_s2r)),
        encode_s2r(r_tmp, SR_CTAID_Y, Control(stall=4, yield_flag=False, write_barrier=sb_s2r)),
        encode_imad_ru(r_acc, r_acc, ur_tmp, r_tmp, Control(stall=5, yield_flag=False, wait_mask=w_s2r), arch=arch),
    ]
    block_yz = () if init_1d_cta else ((bdim_z, SR_TID_Z), (bdim_y, SR_TID_Y))
    for dimension, coordinate in ((gdim_x, SR_CTAID_X), *block_yz, (bdim_x, SR_TID_X)):
        words.extend([
            encode_uldc_u32(ur_tmp, dimension, dim_control, arch=arch),
            encode_s2r(r_tmp, coordinate, Control(stall=4, yield_flag=False, write_barrier=sb_s2r)),
            encode_imad_ru(r_acc, r_acc, ur_tmp, r_tmp, Control(stall=5, yield_flag=False, wait_mask=w_s2r), arch=arch),
        ])
    words.append(encode_shf_r_u32_hi(r_acc, r_acc, 5, _STALL_6))
    pointer_load = encode_uldc_u64(ur_cursor_pair, c0_param_offset,
                                   Control(stall=spec.pointer_load_stall, yield_flag=False, write_barrier=load_barrier),
                                   arch=arch)
    if spec.use_ldcu:
        words.extend([encode_r2ur(ur_tmp, r_acc, Control(stall=1, yield_flag=False, write_barrier=sb_s2r), arch=arch),
                      pointer_load])
        base_wait = w_s2r
    else:
        # SM90 ULDC uses two-cycle spacing. R2UR needs 13 cycles with yield to
        # prevent the slab multiply from reading the previous warp-index register value.
        words.extend([pointer_load, encode_r2ur(ur_tmp, r_acc, _YIELD_13, arch=arch)])
        base_wait = 0
    single_pair = ur_base_pair == ur_cursor_pair
    words.append(encode_uimad_wide_u32_imm(ur_base_pair, ur_tmp, slab_bytes, ur_cursor_pair,
                                           Control(stall=6, yield_flag=False, wait_mask=base_wait), arch=arch))
    if not single_pair:
        words.append(encode_uiadd3_64_imm(ur_cursor_pair, ur_base_pair, WARP_HEADER_BYTES,
                                          _STALL_1, arch=arch))
    quad_header = (not pack_entry_warpid and slab_bytes % 16 == 0
                   and r_gt_pair % 4 == 0 and r_gt_pair <= 248
                   and r_acc == r_gt_pair + 2 and r_tmp == r_gt_pair + 3)
    words.extend([
        encode_elect(p_init, Control(stall=2, yield_flag=False), arch=arch),
        encode_cs2r_globaltimer64(r_gt_pair, _YIELD_13),
        encode_cs2r_clock32(r_acc, _STALL_6),
        encode_s2r(r_tmp, SR_VIRTUALSMID, Control(stall=1, yield_flag=False, write_barrier=sb_smid)),
    ])
    if quad_header:
        ready_smid = Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_stg, wait_mask=w_smid)
        words.append(encode_stg_ur(r_gt_pair, ur_base_pair, 0x00, p_init, 128, ready_smid, arch=arch))
    else:
        words.append(encode_stg_ur(
            r_gt_pair, ur_base_pair, 0x00, p_init, 64,
            _store_control(sb_stg, stg_wait_stall if pack_entry_warpid else 1),
            arch=arch,
        ))
        # Both SM90 and SM120 STG read_barrier require >=2 cycles before a following
        # wait_mask (especially on Uniform Datapath UIADD3.64) observes it; pad to 4
        # cycles, which hides inside LSU operand capture at zero instruction cost.
        if pack_entry_warpid:
            # Reuse r_gt_pair after STG.64 retires (+0 GPRs): pack 7-bit entry %warpid
            # ((SR_VIRTID >> 8) & 0x7F) into bits [16..22] of header word 0x0c.
            words.extend([
                encode_s2r(r_gt_pair, SR_VIRTID, Control(stall=4, yield_flag=False, write_barrier=sb_s2r, wait_mask=w_stg)),
                encode_lop3_and_imm(r_gt_pair, r_gt_pair, 0x7F00, Control(stall=6, yield_flag=False, wait_mask=w_s2r)),
                encode_lea_rr(r_tmp, r_gt_pair, r_tmp, 8, Control(stall=6, yield_flag=False, wait_mask=w_smid)),
            ])
            ready_smid = _store_control(sb_stg, stg_wait_stall)
        else:
            ready_smid = Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_stg, wait_mask=w_smid)
        if r_acc % 2 == 0 and r_tmp == r_acc + 1:
            words.append(encode_stg_ur(r_acc, ur_base_pair, 0x08, p_init, 64, ready_smid, arch=arch))
        else:
            words.extend([
                encode_stg_ur(r_acc, ur_base_pair, 0x08, p_init, 32, _store_control(sb_stg, 1), arch=arch),
                encode_stg_ur(r_tmp, ur_base_pair, 0x0C, p_init, 32, ready_smid, arch=arch),
            ])
    # Retire STG source/address capture before original kernel runs (and before advancing single-pair cursor).
    if single_pair and advance_cursor and slab_bytes > WARP_HEADER_BYTES:
        words.append(encode_uiadd3_64_imm(ur_cursor_pair, ur_cursor_pair, WARP_HEADER_BYTES,
                                          Control(stall=6, yield_flag=False, wait_mask=w_stg), arch=arch))
    else:
        words.append(encode_nop(Control(stall=1, yield_flag=False, wait_mask=w_stg)))
    return words


def build_reg_init_words(gprs: list[int] | tuple[int, ...]) -> list[int]:
    """Zero persistent register-only probe GPRs once at kernel entry."""
    if not gprs:
        return []
    words = [encode_lea_imm(reg, 255, 0, 0, _STALL_1) for reg in gprs[:-1]]
    words.append(encode_lea_imm(gprs[-1], 255, 0, 0, _STALL_6))
    return words


def build_reg_start_words(r_start: int) -> list[int]:
    """Capture 32-bit SM clock into persistent r_start (1 instruction, 0 STG)."""
    return [encode_cs2r_clock32(r_start, _STALL_1)]


def build_reg_end_words(
    record_mode: str,
    r_start: int,
    r_val1: int,
    r_val2: int | None,
    r_tmp: int | None,
) -> list[int]:
    """Update register-only range state at end PC (0 STG, 0 UR, 0 predicate).

    - ``reg-last``: 1 instruction (`CS2R.32 r_end`).
    - ``reg-sum``: 3 instructions (`CS2R.32 r_tmp`, `IADD3 r_sum, -r_start, r_tmp, r_sum`, `LEA r_cnt, r_cnt, 1, 0`).
    """
    if record_mode == 'reg-last':
        return [encode_cs2r_clock32(r_val1, _STALL_1)]
    assert r_val2 is not None and r_tmp is not None
    return [
        encode_cs2r_clock32(r_tmp, _STALL_6),
        encode_iadd3_sub_acc(r_val1, r_start, r_tmp, r_val1, _STALL_1),
        encode_lea_imm(r_val2, r_val2, 1, 0, _STALL_1),
    ]


def build_reg_exit_flush_words(
    ur_base_pair: int,
    p_exit: int,
    p_guard: int | None,
    sb_slot: int,
    range_slots: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]],
    *,
    conditional_exit: bool,
    slab_bytes: int = 0,
    arch: int = 90,
) -> list[int]:
    """Write register-only range pairs (r_lo, r_hi) once at warp EXIT.

    For conditional/divergent EXITs, guards each store with `(r_hi != 0) && p_exit` so idle
    exiting lanes do not overwrite a valid accumulated count or last-iteration end clock.
    """
    if not range_slots:
        return []
    store = _store_control(sb_slot, 1)
    final_store = _store_control(sb_slot, arch_spec(arch).stg_wait_stall)
    words: list[int] = []
    wr_pred = p_guard if conditional_exit and p_guard is not None else p_exit
    idx = 0
    while idx < len(range_slots):
        offset, r_lo, r_hi = range_slots[idx]
        if (not conditional_exit and slab_bytes > 0 and slab_bytes % 16 == 0 and offset % 16 == 0
                and idx + 1 < len(range_slots)):
            next_offset, r_lo2, r_hi2 = range_slots[idx + 1]
            if (next_offset == offset + 8 and r_lo % 4 == 0 and r_lo <= 248
                    and (r_hi, r_lo2, r_hi2) == (r_lo + 1, r_lo + 2, r_lo + 3)):
                control = final_store if idx + 2 == len(range_slots) else store
                words.append(encode_stg_ur(r_lo, ur_base_pair, offset, wr_pred, 128, control, arch=arch))
                idx += 2
                continue
        if conditional_exit:
            words.append(encode_isetp_pred_from_gpr(wr_pred, r_hi, _YIELD_13, pred_and=p_exit))
        control = final_store if idx + 1 == len(range_slots) else store
        if r_lo % 2 == 0 and r_hi == r_lo + 1:
            words.append(encode_stg_ur(r_lo, ur_base_pair, offset, wr_pred, 64, control, arch=arch))
        else:
            words.append(encode_stg_ur(r_lo, ur_base_pair, offset, wr_pred, 32, store, arch=arch))
            words.append(encode_stg_ur(r_hi, ur_base_pair, offset + 4, wr_pred, 32, control, arch=arch))
        idx += 1
    return words


def build_exit_anchor_words(
    ur_base_pair: int,
    r_gt_pair: int,
    r_clk: int,
    p_exit: int,
    sb_slot: int,
    *,
    reclaim_entry_wait: int = 0,
    ring_head: tuple[int, int] | None = None,
    compact_slab_bytes: int | None = None,
    compact_ring: bool = False,
    r_save_cursor: int | None = None,
    arch: int = 90,
) -> list[int]:
    """Build exit anchor capturing (exit_globaltimer, exit_sm_clock[, ring_head_offset])."""
    stg_wait_stall = arch_spec(arch).stg_wait_stall
    words = [encode_elect(p_exit, Control(stall=2, yield_flag=False, wait_mask=reclaim_entry_wait), arch=arch)]
    final_store = _store_control(sb_slot, stg_wait_stall)
    store = _store_control(sb_slot, 1)
    timer_wait = 0
    compact_size = compact_slab_bytes or 0
    compact = compact_size > WARP_HEADER_BYTES
    if compact:
        # Recover the base before any stores. A compact ring also needs the current head.
        mask = compact_size - 1
        cursor = r_save_cursor if r_save_cursor is not None else (r_gt_pair if compact_ring else r_clk)
        words.append(encode_mov_r_ur(cursor, ur_base_pair, _STALL_6, arch=arch))
        words.append(encode_lop3_and_imm(r_clk, cursor, (~mask) & 0xFFFFFFFF, _STALL_6))
        if compact_ring:
            words.append(encode_lop3_and_imm(r_gt_pair, cursor, mask, _STALL_6))
        words.append(encode_r2ur(ur_base_pair, r_clk, _YIELD_13, arch=arch))
        if compact_ring:
            words.append(encode_stg_ur(r_gt_pair, ur_base_pair, 0x1C, p_exit, 32, final_store, arch=arch))
            timer_wait = 1 << sb_slot

    standard_head = None if compact else ring_head
    words.extend([
        encode_cs2r_globaltimer64(r_gt_pair, Control(stall=13, yield_flag=True, wait_mask=timer_wait)),
        encode_cs2r_clock32(r_clk, _STALL_6),
        encode_stg_ur(r_gt_pair, ur_base_pair, 0x10, p_exit, 64, store, arch=arch),
        encode_stg_ur(r_clk, ur_base_pair, 0x18, p_exit, 32, store if standard_head is not None else final_store, arch=arch),
    ])
    if compact and r_save_cursor is not None:
        # Other lanes survive a divergent EXIT. Restore the cursor after the header reads.
        words.append(encode_r2ur(ur_base_pair, r_save_cursor,
                                 Control(stall=13, yield_flag=True, wait_mask=1 << sb_slot), arch=arch))
    elif standard_head is not None:
        ur_cursor_pair, ur_ring_tmp = standard_head
        words.extend([
            encode_uiadd3_sub_ur(ur_ring_tmp, ur_cursor_pair, ur_base_pair, _STALL_6, arch=arch),
            encode_mov_r_ur(r_clk, ur_ring_tmp, Control(stall=6, yield_flag=False, wait_mask=1 << sb_slot), arch=arch),
            encode_stg_ur(r_clk, ur_base_pair, 0x1C, p_exit, 32, final_store, arch=arch),
        ])
    return words


def _elect_guard(guard: int, save: int | None, wait: int, arch: int) -> list[int]:
    """Only the first instruction waits for a reclaimed scoreboard slot."""
    words: list[int] = []
    if save is not None:
        words.append(encode_sel_save_pred(save, guard, Control(stall=2, yield_flag=False, wait_mask=wait)))
        wait = 0
    words.append(encode_elect(guard, Control(stall=2, yield_flag=False, wait_mask=wait), arch=arch))
    return words


def build_record_words(
    site_id_1based: int,
    ur_cursor_pair: int,
    r_clk: int,
    r_payload: int,
    p_guard: int,
    sb_slot: int,
    *,
    payload_ur: int | None = None,
    payload_width: int = 32,
    coalesced: bool = False,
    elide_zero_payload: bool = False,
    early_ur_move: bool = False,
    r_save_pred: int | None = None,
    reclaim_entry_wait: int = 0,
    ring_wrap: CursorBounds | None = None,
    stop_clamp: CursorBounds | None = None,
    cursor_16b_aligned: bool = False,
    arch: int = 90,
) -> list[int]:
    """Build one SM-clock probe with a 32-bit paired/scalar/zero or 64-bit 2-slot payload.

    Retire STG source reads within the probe. In stop mode the bounds comparison
    waits unconditionally and the cursor increment is predicated on its result.
    """
    words = _elect_guard(p_guard, r_save_pred, reclaim_entry_wait, arch)
    words.append(encode_cs2r_clock32(r_clk, _STALL_6))
    stg_wait_stall = arch_spec(arch).stg_wait_stall
    store_control = _store_control(sb_slot, 1)
    wait_store_control = _store_control(sb_slot, stg_wait_stall)
    record_bytes = WARP_SYNC_RECORD_BYTES if payload_width == 64 else WARP_RECORD_BYTES
    if payload_width == 64 and coalesced:
        # Pack [tag, payload_lo, payload_hi, 0] into the 4-aligned quad r_clk..r_clk+3.
        # Emit STG.E.128 only when ur_cursor_pair is proven 16-byte aligned; otherwise
        # emit two 8-byte-aligned STG.E.64 stores (still eliminating UR wait barriers).
        if payload_ur is not None:
            words.append(encode_mov_r_ur(r_clk + 1, payload_ur, _STALL_1, arch=arch))
            words.append(encode_mov_r_ur(r_clk + 2, payload_ur + 1, _STALL_1, arch=arch))
        else:
            hi_src = r_payload + 1 if r_payload < 255 else 255
            words.append(encode_lea_imm(r_clk + 1, r_payload, 0, 0, _STALL_1))
            words.append(encode_lea_imm(r_clk + 2, hi_src, 0, 0, _STALL_1))
        words.append(encode_lea_imm(r_clk + 3, 255, 0, 0, _STALL_1))
        words.extend(build_record_tag(site_id_1based, r_clk, r_clk, ur_cursor_pair, stop_clamp, arch=arch))
        if cursor_16b_aligned:
            words.append(encode_stg_ur(r_clk, ur_cursor_pair, 0, p_guard, 128, wait_store_control, arch=arch))
        else:
            words.append(encode_stg_ur(r_clk, ur_cursor_pair, 0, p_guard, 64, store_control, arch=arch))
            words.append(encode_stg_ur(r_clk + 2, ur_cursor_pair, 8, p_guard, 64, wait_store_control, arch=arch))
    else:
        if early_ur_move:
            # The sink scheduler proves the UR stable and the even pair free.
            # LEA and the offset calculation provide six cycles before STG.64.
            assert payload_ur is not None and payload_width == 32 and coalesced
            words.append(encode_mov_r_ur(r_clk + 1, payload_ur, _STALL_1, arch=arch))
        words.extend(build_record_tag(site_id_1based, r_clk, r_clk, ur_cursor_pair, stop_clamp, arch=arch))
        if payload_width == 64:
            hi_ctrl = store_control if ring_wrap is not None else wait_store_control
            if payload_ur is not None:
                words.append(encode_stg_ur(r_clk, ur_cursor_pair, 0, p_guard, 32, wait_store_control, arch=arch))
                words.append(encode_mov_r_ur(r_clk, payload_ur,
                                             Control(stall=6, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
                words.append(encode_stg_ur(r_clk, ur_cursor_pair, 4, p_guard, 32, wait_store_control, arch=arch))
                words.append(encode_mov_r_ur(r_clk, payload_ur + 1,
                                             Control(stall=6, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
                words.append(encode_stg_ur(r_clk, ur_cursor_pair, 8, p_guard, 32, hi_ctrl, arch=arch))
            else:
                words.append(encode_stg_ur(r_clk, ur_cursor_pair, 0, p_guard, 32, store_control, arch=arch))
                words.append(encode_stg_ur(r_payload, ur_cursor_pair, 4, p_guard, 32, store_control, arch=arch))
                words.append(encode_stg_ur(r_payload + 1, ur_cursor_pair, 8, p_guard, 32, hi_ctrl, arch=arch))
            if ring_wrap is not None:
                words.append(encode_stg_ur(255, ur_cursor_pair, 12, p_guard, 32, wait_store_control, arch=arch))
        elif coalesced:
            if payload_ur is not None and not early_ur_move:
                words.append(encode_mov_r_ur(r_clk + 1, payload_ur, _STALL_6, arch=arch))
            words.append(encode_stg_ur(r_clk, ur_cursor_pair, 0, p_guard, 64, wait_store_control, arch=arch))
        else:
            first_store_control = wait_store_control if (payload_ur is not None or elide_zero_payload) else store_control
            words.append(encode_stg_ur(r_clk, ur_cursor_pair, 0, p_guard, 32, first_store_control, arch=arch))
            if payload_ur is not None:
                # Reuse the tag GPR only after the scalar store captures it.
                words.append(encode_mov_r_ur(r_clk, payload_ur, Control(stall=6, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
                r_payload = r_clk
            if not elide_zero_payload:
                words.append(encode_stg_ur(r_payload, ur_cursor_pair, 4, p_guard, 32, wait_store_control, arch=arch))
    words.extend(advance_cursor(ur_cursor_pair, record_bytes, sb_slot, arch=arch,
                                stop_clamp=stop_clamp, ring_wrap=ring_wrap,
                                scratch_gpr=r_clk, guard_pred=p_guard))
    if r_save_pred is not None:
        words.append(encode_isetp_pred_from_gpr(p_guard, r_save_pred, _YIELD_13))
    return words


def build_sync_anchor_words(
    site_id_1based: int,
    ur_cursor_pair: int,
    r_gt_pair: int,
    r_clk: int,
    r_tag: int,
    p_guard: int,
    sb_slot: int,
    *,
    r_save_pred: int | None = None,
    reclaim_entry_wait: int = 0,
    ring_wrap: CursorBounds | None = None,
    stop_clamp: CursorBounds | None = None,
    cursor_16b_aligned: bool = False,
    arch: int = 90,
) -> list[int]:
    """Build a 2-slot (16-byte) inline (globaltimer64, sm_clock32) sync anchor probe.

    Layout at [ur_cursor + 0x00 .. 0x0C]:
      +0x00: (sm_clock32 << 6) | site_id_1based   (tag word, non-zero)
      +0x04: globaltimer_lo (32-bit)
      +0x08: sm_clock32     (exact 32-bit SM cycle counter)
      +0x0C: globaltimer_hi (32-bit)
    Advances ur_cursor by 16 bytes (2 record slots) after retiring STG source
    reads, with stop mode holding the cursor once it reaches the sink.
    """
    stg_wait_stall = arch_spec(arch).stg_wait_stall
    words = _elect_guard(p_guard, r_save_pred, reclaim_entry_wait, arch)
    quad_sync = r_tag % 4 == 0 and r_tag <= 248 and r_clk == r_tag and r_gt_pair == r_tag + 2
    if quad_sync:
        # Pack [tag, gt_lo, sm_clock32, gt_hi] into r_tag..r_tag+3.
        # Use one STG.E.128 when ur_cursor_pair is proven 16-byte aligned, else two STG.E.64.
        words.extend([
            encode_cs2r_globaltimer64(r_gt_pair, _YIELD_13),
            encode_cs2r_clock32(r_tag, _STALL_6),
            encode_lea_imm(r_tag + 1, r_tag + 2, 0, 0, _STALL_1),
            encode_lea_imm(r_tag + 2, r_tag, 0, 0, _STALL_1),
        ])
        words.extend(build_record_tag(site_id_1based, r_tag, r_tag, ur_cursor_pair, stop_clamp, arch=arch))
        if cursor_16b_aligned:
            words.append(encode_stg_ur(r_tag, ur_cursor_pair, 0x00, p_guard, 128,
                                       _store_control(sb_slot, stg_wait_stall), arch=arch))
        else:
            words.append(encode_stg_ur(r_tag, ur_cursor_pair, 0x00, p_guard, 64,
                                       _store_control(sb_slot, 1), arch=arch))
            words.append(encode_stg_ur(r_tag + 2, ur_cursor_pair, 0x08, p_guard, 64,
                                       _store_control(sb_slot, stg_wait_stall), arch=arch))
    else:
        words.extend([
            encode_cs2r_globaltimer64(r_gt_pair, _YIELD_13),
            encode_cs2r_clock32(r_clk, _STALL_6),
        ])
        words.extend(build_record_tag(site_id_1based, r_clk, r_tag, ur_cursor_pair, stop_clamp, arch=arch))
        store = _store_control(sb_slot, 1)
        words.extend([
            encode_stg_ur(r_tag, ur_cursor_pair, 0x00, p_guard, 32, store, arch=arch),
            encode_stg_ur(r_gt_pair, ur_cursor_pair, 0x04, p_guard, 32, store, arch=arch),
            encode_stg_ur(r_clk, ur_cursor_pair, 0x08, p_guard, 32, store, arch=arch),
            encode_stg_ur(r_gt_pair + 1, ur_cursor_pair, 0x0C, p_guard, 32,
                          _store_control(sb_slot, stg_wait_stall), arch=arch),
        ])
    words.extend(advance_cursor(ur_cursor_pair, WARP_SYNC_RECORD_BYTES, sb_slot, arch=arch,
                                stop_clamp=stop_clamp, ring_wrap=ring_wrap,
                                scratch_gpr=r_clk, guard_pred=p_guard))
    if r_save_pred is not None:
        words.append(encode_isetp_pred_from_gpr(p_guard, r_save_pred, _YIELD_13))
    return words


def init_slab_bytes(cubin: Cubin) -> int | None:
    """Read the slab stride from either standard 2-pair or compact 1-pair INIT."""
    if cubin.arch not in SUPPORTED_ARCHS:
        return None
    operand_mask = 0x000001FFFFFFFFFF
    urz = arch_spec(cubin.arch).urz_encoding
    text = cubin.text
    for slot in (13, 19):
        offset = 16 * slot
        if len(text) < offset + 32:
            continue
        mad_lo, mad_hi, next_lo, next_hi = struct.unpack_from('<QQQQ', text, offset)
        ur_base = (mad_lo >> 16) & 0xFF
        ur_cursor = mad_hi & 0xFF
        if (mad_lo & 0xFFFF) != 0x78A5 or (mad_hi & operand_mask & ~0xFF) != 0x0F8E0000:
            continue
        slab = mad_lo >> 32
        if not (WARP_HEADER_BYTES <= slab < (1 << 31) and slab % WARP_RECORD_BYTES == 0):
            continue
        # Standard 2-pair INIT: immediate UIADD3.64 ur_cursor, ur_base, 32, URZ.
        if ((next_lo & 0xFFFF) == 0x7897 and ((next_lo >> 16) & 0xFF) == ur_cursor
                and ((next_lo >> 24) & 0xFF) == ur_base and (next_lo >> 32) == WARP_HEADER_BYTES
                and (next_hi & operand_mask) == (0x0FFFE000 | urz)):
            return slab
        # Compact 1-pair or register-only INIT: ur_base == ur_cursor and ELECT follows immediately.
        if ur_base == ur_cursor and (next_lo & 0xFFFF) == 0x782F:
            for delta in (6, 7, 8, 10, 11):
                tail_off = offset + 16 * delta
                if len(text) < tail_off + 16:
                    continue
                tail_lo, tail_hi = struct.unpack_from('<QQ', text, tail_off)
                if (tail_lo & 0xFFFF) == 0x7918:
                    return slab
                if (slab > WARP_HEADER_BYTES and (slab & (slab - 1)) == 0
                        and (tail_lo & 0xFFFF) == 0x7897 and ((tail_lo >> 16) & 0xFF) == ur_cursor
                        and ((tail_lo >> 24) & 0xFF) == ur_cursor and (tail_lo >> 32) == WARP_HEADER_BYTES
                        and (tail_hi & operand_mask) == (0x0FFFE000 | urz)):
                    return slab
    return None


def _packed_store(pair: int, cursor: int, guard: int, slot: int, bounds: CursorBounds, arch: int) -> list[int]:
    """Paired tags and fallback singles share the same 64-bit overflow store."""
    control = _store_control(slot, arch_spec(arch).stg_wait_stall)
    return [
        encode_stg_ur(pair, cursor, 0, guard, 64, control, arch=arch),
        *advance_cursor(cursor, WARP_RECORD_BYTES, slot, arch=arch, stop_clamp=bounds,
                        ring_wrap=None, scratch_gpr=pair, guard_pred=guard),
    ]


def build_packed_pair_words(
    site_id_a: int,
    site_id_b: int,
    ur_cursor_pair: int,
    r_pair_lo: int,
    p_guard: int,
    sb_slot: int,
    *,
    stop_clamp: CursorBounds,
    arch: int = 90,
) -> tuple[list[int], list[int]]:
    """Build a 2-event packed pair sharing one STG.E.64 and one stop-mode cursor advance.

    Returns ``(words_at_a, words_at_b)``:
      - Standard stop (5 UR + 1 UP): 1 + 8 = 9 instructions total.
      - Compact stop (2 UR + 0 UP): 1 + 11 = 12 instructions total.
    ELECT -> STG spacing is 15 cycles; last LEA -> STG spacing is 6 cycles in both modes.
    """
    r_pair_hi = r_pair_lo + 1
    words_a = [encode_cs2r_clock32(r_pair_lo, _STALL_6)]
    words_b: list[int] = [
        encode_elect(p_guard, Control(stall=2, yield_flag=False), arch=arch),
        encode_cs2r_clock32(r_pair_hi, _STALL_6),
        encode_lea_imm(r_pair_lo, r_pair_lo, site_id_a, SITE_ID_BITS, _STALL_1),
    ]
    words_b.extend(build_record_tag(site_id_b, r_pair_hi, r_pair_hi, ur_cursor_pair, stop_clamp, arch=arch))
    words_b.extend(_packed_store(r_pair_lo, ur_cursor_pair, p_guard, sb_slot, stop_clamp, arch))
    return words_a, words_b


def build_uniform64_single_words(
    site_id_1based: int,
    ur_cursor_pair: int,
    r_pair_lo: int,
    p_guard: int,
    sb_slot: int,
    *,
    stop_clamp: CursorBounds,
    r_save_pred: int | None = None,
    reclaim_entry_wait: int = 0,
    arch: int = 90,
) -> list[int]:
    """Build a uniform-width 64-bit fallback single record `(tag_A, 0)` for `tag32_pairs` mode.

    Uses ``STG.E.64`` so fallback singles and packed pairs never mix store widths at the overflow sink.
    """
    r_pair_hi = r_pair_lo + 1
    words = _elect_guard(p_guard, r_save_pred, reclaim_entry_wait, arch)
    words.extend([
        encode_cs2r_clock32(r_pair_lo, _STALL_6),
        encode_lea_imm(r_pair_hi, 255, 0, 0, _STALL_1),
    ])
    words.extend(build_record_tag(site_id_1based, r_pair_lo, r_pair_lo, ur_cursor_pair, stop_clamp, arch=arch))
    words.extend(_packed_store(r_pair_lo, ur_cursor_pair, p_guard, sb_slot, stop_clamp, arch))
    if r_save_pred is not None:
        words.append(encode_isetp_pred_from_gpr(p_guard, r_save_pred, _YIELD_13))
    return words


def build_packed_quad_words(
    site_ids: tuple[int, int, int, int],
    ur_cursor_pair: int,
    r_quad_base: int,
    p_guard: int,
    sb_slot: int,
    *,
    stop_clamp: CursorBounds,
    arch: int = 90,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Build a 4-event packed quad sharing one STG.E.128 and one stop-mode cursor advance (+16 B).

    Returns ``(words_a, words_b, words_c, words_d)``:
      - Standard stop (5 UR + 1 UP): 1 + 1 + 1 + 10 = 13 instructions total.
      - Compact stop (2 UR + 0 UP): 1 + 1 + 1 + 13 = 16 instructions total.
    ELECT -> STG.E.128 spacing is 17 cycles; last LEA -> STG.E.128 spacing is 6 cycles.
    """
    sid_a, sid_b, sid_c, sid_d = site_ids
    words_a = [encode_cs2r_clock32(r_quad_base, _STALL_6)]
    words_b = [encode_cs2r_clock32(r_quad_base + 1, _STALL_6)]
    words_c = [encode_cs2r_clock32(r_quad_base + 2, _STALL_6)]
    words_d: list[int] = [
        encode_elect(p_guard, Control(stall=2, yield_flag=False), arch=arch),
        encode_cs2r_clock32(r_quad_base + 3, _STALL_6),
        encode_lea_imm(r_quad_base, r_quad_base, sid_a, SITE_ID_BITS, _STALL_1),
        encode_lea_imm(r_quad_base + 1, r_quad_base + 1, sid_b, SITE_ID_BITS, _STALL_1),
        encode_lea_imm(r_quad_base + 2, r_quad_base + 2, sid_c, SITE_ID_BITS, _STALL_1),
    ]
    words_d.extend(build_record_tag(sid_d, r_quad_base + 3, r_quad_base + 3, ur_cursor_pair, stop_clamp, arch=arch))
    control = _store_control(sb_slot, arch_spec(arch).stg_wait_stall)
    words_d.append(encode_stg_ur(r_quad_base, ur_cursor_pair, 0, p_guard, 128, control, arch=arch))
    words_d.extend(advance_cursor(
        ur_cursor_pair, 2 * WARP_RECORD_BYTES, sb_slot, arch=arch, stop_clamp=stop_clamp,
        ring_wrap=None, scratch_gpr=r_quad_base, guard_pred=p_guard,
    ))
    return words_a, words_b, words_c, words_d


def build_packed_payload_pair_words(
    site_id_a: int,
    site_id_b: int,
    ur_cursor_pair: int,
    r_quad_base: int,
    p_guard: int,
    sb_slot: int,
    *,
    payload_a_gpr: int | None,
    payload_a_ur: int | None,
    payload_b_gpr: int | None,
    payload_b_ur: int | None,
    stop_clamp: CursorBounds,
    arch: int = 90,
) -> tuple[list[int], list[int]]:
    """Pack two ordinary 32-bit payload records `(tag_A, pay_A, tag_B, pay_B)` into one STG.E.128.

    Wire layout matches two consecutive standard 8-byte records so no decoder change is required.
    ELECT -> STG.E.128 spacing is 15 cycles; CS2R -> LEA is 7 cycles; last LEA -> STG.E.128 is 6 cycles.
    """
    def _copy(dst: int, gpr: int | None, ur: int | None, ctrl: Control) -> int:
        if ur is not None:
            return encode_mov_r_ur(dst, ur, ctrl, arch=arch)
        return encode_lea_imm(dst, gpr if gpr is not None else 255, 0, 0, ctrl)

    words_a = [
        encode_cs2r_clock32(r_quad_base, _STALL_1),
        _copy(r_quad_base + 1, payload_a_gpr, payload_a_ur, _STALL_6),
    ]
    words_b: list[int] = [
        encode_elect(p_guard, Control(stall=2, yield_flag=False), arch=arch),
        encode_cs2r_clock32(r_quad_base + 2, Control(stall=5, yield_flag=False)),
        _copy(r_quad_base + 3, payload_b_gpr, payload_b_ur, _STALL_1),
        encode_lea_imm(r_quad_base, r_quad_base, site_id_a, SITE_ID_BITS, _STALL_1),
    ]
    words_b.extend(build_record_tag(site_id_b, r_quad_base + 2, r_quad_base + 2, ur_cursor_pair, stop_clamp, arch=arch))
    control = _store_control(sb_slot, arch_spec(arch).stg_wait_stall)
    words_b.append(encode_stg_ur(r_quad_base, ur_cursor_pair, 0, p_guard, 128, control, arch=arch))
    words_b.extend(advance_cursor(
        ur_cursor_pair, 2 * WARP_RECORD_BYTES, sb_slot, arch=arch, stop_clamp=stop_clamp,
        ring_wrap=None, scratch_gpr=r_quad_base, guard_pred=p_guard,
    ))
    return words_a, words_b
