"""Encode INIT, RECORD, SYNC and EXIT sequences with the existing per-target instruction encoders."""
from __future__ import annotations

import struct
from dataclasses import replace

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
        encode_uiadd3_sub_ur(ur_ring_tmp, ur_cursor_pair, ur_base_pair, Control(stall=6, yield_flag=False), arch=arch),
        encode_uisetp_ge_u32_imm(up_ring_tmp, ur_ring_tmp, ring_limit_bytes, Control(stall=13, yield_flag=True), arch=arch),
        encode_uiadd3_64_imm(
            ur_cursor_pair,
            ur_base_pair,
            WARP_HEADER_BYTES,
            Control(stall=6, yield_flag=False),
            up_guard=up_ring_tmp,
            arch=arch,
        ),
    ]


def build_record_tag(
    site_id: int, clock: int, tag: int, cursor: int, stop_clamp: CursorBounds | None, *, arch: int,
) -> list[int]:
    """Pack clock and site ID. In standard stop mode, overlap the uniform offset subtract."""
    if stop_clamp is None or stop_clamp.offset_ur is None:
        return [encode_lea_imm(tag, clock, site_id, SITE_ID_BITS, Control(stall=6, yield_flag=False))]
    return [
        encode_lea_imm(tag, clock, site_id, SITE_ID_BITS, Control(stall=1, yield_flag=False)),
        encode_uiadd3_sub_ur(stop_clamp.offset_ur, cursor, stop_clamp.base_pair,
                             Control(stall=5, yield_flag=False), arch=arch),
    ]


def advance_cursor(
    cursor: int, record_bytes: int, store_slot: int, *, arch: int,
    stop_clamp: CursorBounds | None, ring_wrap: CursorBounds | None,
    scratch_gpr: int | None = None, guard_pred: int | None = None,
) -> list[int]:
    """Retire store source reads before moving the cursor for either RECORD or SYNC."""
    wait = 1 << store_slot
    if stop_clamp is not None:
        if stop_clamp.offset_ur is None:
            assert scratch_gpr is not None and guard_pred is not None
            mask = stop_clamp.slab_bytes - 1
            return [
                encode_mov_r_ur(scratch_gpr, cursor, Control(stall=6, yield_flag=False, wait_mask=wait), arch=arch),
                encode_lop3_and_imm(scratch_gpr, scratch_gpr, mask, Control(stall=6, yield_flag=False)),
                encode_isetp_ge_u32_imm(guard_pred, scratch_gpr, stop_clamp.limit_bytes,
                                        Control(stall=13, yield_flag=True)),
                encode_mov_r_ur(scratch_gpr, cursor, Control(stall=6, yield_flag=False), arch=arch),
                encode_lea_imm(scratch_gpr, scratch_gpr, record_bytes, 0, Control(stall=6, yield_flag=False),
                               pred_guard=guard_pred, negated=True),
                encode_r2ur(cursor, scratch_gpr, Control(stall=13, yield_flag=True), arch=arch),
            ]
        # The probe computed the offset before its first store.
        assert stop_clamp.limit_predicate is not None
        return [
            encode_uisetp_ge_u32_imm(stop_clamp.limit_predicate, stop_clamp.offset_ur,
                                     stop_clamp.limit_bytes, Control(wait_mask=wait), arch=arch),
            encode_uiadd3_64_imm(cursor, cursor, record_bytes, Control(stall=6, yield_flag=False),
                                 up_guard=stop_clamp.limit_predicate, negated=True, arch=arch),
        ]
    stall = 6 if ring_wrap is not None else 2
    advance = encode_uiadd3_64_imm(cursor, cursor, record_bytes,
                                  Control(stall=stall, yield_flag=False, wait_mask=wait), arch=arch)
    if ring_wrap is None:
        return [advance]
    if ring_wrap.offset_ur is None:
        assert scratch_gpr is not None and guard_pred is not None
        mask = ring_wrap.slab_bytes - 1
        base_mask = (~mask) & 0xFFFFFFFF
        return [
            advance,
            encode_mov_r_ur(scratch_gpr, cursor, Control(stall=6, yield_flag=False), arch=arch),
            encode_lop3_and_imm(scratch_gpr, scratch_gpr, mask, Control(stall=6, yield_flag=False)),
            encode_isetp_ge_u32_imm(guard_pred, scratch_gpr, ring_wrap.limit_bytes,
                                    Control(stall=13, yield_flag=True)),
            encode_mov_r_ur(scratch_gpr, cursor, Control(stall=6, yield_flag=False), arch=arch),
            encode_lop3_and_imm(scratch_gpr, scratch_gpr, base_mask, Control(stall=6, yield_flag=False),
                                pred_guard=guard_pred),
            encode_lea_imm(scratch_gpr, scratch_gpr, WARP_HEADER_BYTES, 0, Control(stall=6, yield_flag=False),
                           pred_guard=guard_pred),
            encode_r2ur(cursor, scratch_gpr, Control(stall=13, yield_flag=True), arch=arch),
        ]
    assert ring_wrap.limit_predicate is not None
    return [advance, *build_ring_wrap_words(ring_wrap.base_pair, cursor, ring_wrap.offset_ur,
                                            ring_wrap.limit_predicate, ring_wrap.limit_bytes, arch=arch)]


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
    words.append(encode_shf_r_u32_hi(r_acc, r_acc, 5, Control(stall=6, yield_flag=False)))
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
        words.extend([pointer_load, encode_r2ur(ur_tmp, r_acc, Control(stall=13, yield_flag=True), arch=arch)])
        base_wait = 0
    single_pair = ur_base_pair == ur_cursor_pair
    words.append(encode_uimad_wide_u32_imm(ur_base_pair, ur_tmp, slab_bytes, ur_cursor_pair,
                                           Control(stall=6, yield_flag=False, wait_mask=base_wait), arch=arch))
    if not single_pair:
        words.append(encode_uiadd3_64_imm(ur_cursor_pair, ur_base_pair, WARP_HEADER_BYTES,
                                          Control(stall=1, yield_flag=False), arch=arch))
    words.extend([
        encode_elect(p_init, Control(stall=2, yield_flag=False), arch=arch),
        encode_cs2r_globaltimer64(r_gt_pair, Control(stall=13, yield_flag=True)),
        encode_cs2r_clock32(r_acc, Control(stall=6, yield_flag=False)),
        encode_s2r(r_tmp, SR_VIRTUALSMID, Control(stall=1, yield_flag=False, write_barrier=sb_smid)),
        encode_stg_ur(
            r_gt_pair, ur_base_pair, 0x00, p_init, 64,
            Control(stall=stg_wait_stall if pack_entry_warpid else 1, yield_flag=False, read_barrier=sb_stg),
            arch=arch,
        ),
    ])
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
        ready_smid = Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_stg)
    else:
        ready_smid = Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_stg, wait_mask=w_smid)
    if r_acc % 2 == 0 and r_tmp == r_acc + 1:
        words.append(encode_stg_ur(r_acc, ur_base_pair, 0x08, p_init, 64, ready_smid, arch=arch))
    else:
        words.extend([
            encode_stg_ur(r_acc, ur_base_pair, 0x08, p_init, 32, Control(stall=1, yield_flag=False, read_barrier=sb_stg), arch=arch),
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
    words = [encode_lea_imm(reg, 255, 0, 0, Control(stall=1, yield_flag=False)) for reg in gprs[:-1]]
    words.append(encode_lea_imm(gprs[-1], 255, 0, 0, Control(stall=6, yield_flag=False)))
    return words


def build_reg_start_words(r_start: int) -> list[int]:
    """Capture 32-bit SM clock into persistent r_start (1 instruction, 0 STG)."""
    return [encode_cs2r_clock32(r_start, Control(stall=1, yield_flag=False))]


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
        return [encode_cs2r_clock32(r_val1, Control(stall=1, yield_flag=False))]
    assert r_val2 is not None and r_tmp is not None
    return [
        encode_cs2r_clock32(r_tmp, Control(stall=6, yield_flag=False)),
        encode_iadd3_sub_acc(r_val1, r_start, r_tmp, r_val1, Control(stall=1, yield_flag=False)),
        encode_lea_imm(r_val2, r_val2, 1, 0, Control(stall=1, yield_flag=False)),
    ]


def build_reg_exit_flush_words(
    ur_base_pair: int,
    p_exit: int,
    p_guard: int | None,
    sb_slot: int,
    range_slots: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]],
    *,
    conditional_exit: bool,
    arch: int = 90,
) -> list[int]:
    """Write register-only range pairs (r_lo, r_hi) once at warp EXIT.

    For conditional/divergent EXITs, guards each store with `(r_hi != 0) && p_exit` so idle
    exiting lanes do not overwrite a valid accumulated count or last-iteration end clock.
    """
    if not range_slots:
        return []
    stg_wait_stall = arch_spec(arch).stg_wait_stall
    words: list[int] = []
    last_idx = len(range_slots) - 1
    for idx, (offset, r_lo, r_hi) in enumerate(range_slots):
        is_last = idx == last_idx
        if conditional_exit:
            wr_pred = p_guard if p_guard is not None else p_exit
            words.append(encode_isetp_pred_from_gpr(
                wr_pred, r_hi, Control(stall=13, yield_flag=True), pred_and=p_exit,
            ))
        else:
            wr_pred = p_exit
        final_stall = stg_wait_stall if is_last else 1
        if r_lo % 2 == 0 and r_hi == r_lo + 1:
            words.append(encode_stg_ur(
                r_lo, ur_base_pair, offset, wr_pred, 64,
                Control(stall=final_stall, yield_flag=False, read_barrier=sb_slot), arch=arch,
            ))
        else:
            words.extend([
                encode_stg_ur(
                    r_lo, ur_base_pair, offset, wr_pred, 32,
                    Control(stall=1, yield_flag=False, read_barrier=sb_slot), arch=arch,
                ),
                encode_stg_ur(
                    r_hi, ur_base_pair, offset + 4, wr_pred, 32,
                    Control(stall=final_stall, yield_flag=False, read_barrier=sb_slot), arch=arch,
                ),
            ])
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
    if compact_slab_bytes is not None and compact_slab_bytes > WARP_HEADER_BYTES:
        mask = compact_slab_bytes - 1
        base_mask = (~mask) & 0xFFFFFFFF
        cursor_src = r_save_cursor if r_save_cursor is not None else r_gt_pair
        if compact_ring:
            words = [
                encode_elect(p_exit, Control(stall=2, yield_flag=False, wait_mask=reclaim_entry_wait), arch=arch),
                encode_mov_r_ur(cursor_src, ur_base_pair, Control(stall=6, yield_flag=False), arch=arch),
                encode_lop3_and_imm(r_clk, cursor_src, base_mask, Control(stall=6, yield_flag=False)),
                encode_lop3_and_imm(r_gt_pair, cursor_src, mask, Control(stall=6, yield_flag=False)),
                encode_r2ur(ur_base_pair, r_clk, Control(stall=13, yield_flag=True), arch=arch),
                encode_stg_ur(r_gt_pair, ur_base_pair, 0x1C, p_exit, 32,
                              Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot), arch=arch),
                encode_cs2r_globaltimer64(r_gt_pair, Control(stall=13, yield_flag=True, wait_mask=1 << sb_slot)),
                encode_cs2r_clock32(r_clk, Control(stall=6, yield_flag=False)),
                encode_stg_ur(r_gt_pair, ur_base_pair, 0x10, p_exit, 64,
                              Control(stall=1, yield_flag=False, read_barrier=sb_slot), arch=arch),
                encode_stg_ur(r_clk, ur_base_pair, 0x18, p_exit, 32,
                              Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot), arch=arch),
            ]
        else:
            src_reg = r_save_cursor if r_save_cursor is not None else r_clk
            words = [
                encode_elect(p_exit, Control(stall=2, yield_flag=False, wait_mask=reclaim_entry_wait), arch=arch),
                encode_mov_r_ur(src_reg, ur_base_pair, Control(stall=6, yield_flag=False), arch=arch),
                encode_lop3_and_imm(r_clk, src_reg, base_mask, Control(stall=6, yield_flag=False)),
                encode_r2ur(ur_base_pair, r_clk, Control(stall=13, yield_flag=True), arch=arch),
                encode_cs2r_globaltimer64(r_gt_pair, Control(stall=13, yield_flag=True)),
                encode_cs2r_clock32(r_clk, Control(stall=6, yield_flag=False)),
                encode_stg_ur(r_gt_pair, ur_base_pair, 0x10, p_exit, 64,
                              Control(stall=1, yield_flag=False, read_barrier=sb_slot), arch=arch),
                encode_stg_ur(r_clk, ur_base_pair, 0x18, p_exit, 32,
                              Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot), arch=arch),
            ]
        if r_save_cursor is not None:
            # Divergent conditional EXIT leaves other lanes alive; restore the warp-uniform cursor
            # after header STGs finish reading ur_base_pair.
            words.append(encode_r2ur(
                ur_base_pair, r_save_cursor,
                Control(stall=13, yield_flag=True, wait_mask=1 << sb_slot),
                arch=arch,
            ))
        return words
    clk_store_stall = 1 if ring_head is not None else stg_wait_stall
    words = [
        encode_elect(p_exit, Control(stall=2, yield_flag=False, wait_mask=reclaim_entry_wait), arch=arch),
        encode_cs2r_globaltimer64(r_gt_pair, Control(stall=13, yield_flag=True)),
        encode_cs2r_clock32(r_clk, Control(stall=6, yield_flag=False)),
        encode_stg_ur(r_gt_pair, ur_base_pair, 0x10, p_exit, 64, Control(stall=1, yield_flag=False, read_barrier=sb_slot), arch=arch),
        encode_stg_ur(r_clk, ur_base_pair, 0x18, p_exit, 32, Control(stall=clk_store_stall, yield_flag=False, read_barrier=sb_slot), arch=arch),
    ]
    if ring_head is not None:
        ur_cursor_pair, ur_ring_tmp = ring_head
        words.extend([
            encode_uiadd3_sub_ur(ur_ring_tmp, ur_cursor_pair, ur_base_pair, Control(stall=6, yield_flag=False), arch=arch),
            encode_mov_r_ur(r_clk, ur_ring_tmp, Control(stall=6, yield_flag=False, wait_mask=1 << sb_slot), arch=arch),
            encode_stg_ur(r_clk, ur_base_pair, 0x1C, p_exit, 32, Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot), arch=arch),
        ])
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
    r_save_pred: int | None = None,
    reclaim_entry_wait: int = 0,
    ring_wrap: CursorBounds | None = None,
    stop_clamp: CursorBounds | None = None,
    arch: int = 90,
) -> list[int]:
    """Build one SM-clock probe with a 32-bit paired/scalar/zero or 64-bit 2-slot payload.

    Retire STG source reads within the probe. In stop mode the bounds comparison
    waits unconditionally and the cursor increment is predicated on its result.
    """
    words: list[int] = []
    if r_save_pred is not None:
        words.append(encode_sel_save_pred(r_save_pred, p_guard, Control(stall=2, yield_flag=False, wait_mask=reclaim_entry_wait)))
        first_wait = 0
    else:
        first_wait = reclaim_entry_wait
    words.extend([
        encode_elect(p_guard, Control(stall=2, yield_flag=False, wait_mask=first_wait), arch=arch),
        encode_cs2r_clock32(r_clk, Control(stall=6, yield_flag=False)),
    ])
    words.extend(build_record_tag(site_id_1based, r_clk, r_clk, ur_cursor_pair, stop_clamp, arch=arch))
    stg_wait_stall = arch_spec(arch).stg_wait_stall
    store_control = Control(stall=1, yield_flag=False, read_barrier=sb_slot)
    wait_store_control = Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot)
    record_bytes = WARP_SYNC_RECORD_BYTES if payload_width == 64 else WARP_RECORD_BYTES
    if payload_width == 64:
        if payload_ur is not None:
            words.append(encode_stg_ur(r_clk, ur_cursor_pair, 0, p_guard, 32, wait_store_control, arch=arch))
            words.append(encode_mov_r_ur(r_clk, payload_ur,
                                         Control(stall=6, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
            words.append(encode_stg_ur(r_clk, ur_cursor_pair, 4, p_guard, 32, wait_store_control, arch=arch))
            words.append(encode_mov_r_ur(r_clk, payload_ur + 1,
                                         Control(stall=6, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
            hi_ctrl = store_control if ring_wrap is not None else wait_store_control
            words.append(encode_stg_ur(r_clk, ur_cursor_pair, 8, p_guard, 32, hi_ctrl, arch=arch))
        else:
            words.append(encode_stg_ur(r_clk, ur_cursor_pair, 0, p_guard, 32, store_control, arch=arch))
            words.append(encode_stg_ur(r_payload, ur_cursor_pair, 4, p_guard, 32, store_control, arch=arch))
            hi_ctrl = store_control if ring_wrap is not None else wait_store_control
            words.append(encode_stg_ur(r_payload + 1, ur_cursor_pair, 8, p_guard, 32, hi_ctrl, arch=arch))
        if ring_wrap is not None:
            words.append(encode_stg_ur(255, ur_cursor_pair, 12, p_guard, 32, wait_store_control, arch=arch))
    elif coalesced:
        if payload_ur is not None:
            words.append(encode_mov_r_ur(r_clk + 1, payload_ur, Control(stall=6, yield_flag=False), arch=arch))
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
        words.append(encode_isetp_pred_from_gpr(p_guard, r_save_pred, Control(stall=13, yield_flag=True)))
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
    words: list[int] = []
    if r_save_pred is not None:
        words.append(encode_sel_save_pred(r_save_pred, p_guard, Control(stall=2, yield_flag=False, wait_mask=reclaim_entry_wait)))
        first_wait = 0
    else:
        first_wait = reclaim_entry_wait
    words.extend([
        encode_elect(p_guard, Control(stall=2, yield_flag=False, wait_mask=first_wait), arch=arch),
        encode_cs2r_globaltimer64(r_gt_pair, Control(stall=13, yield_flag=True)),
        encode_cs2r_clock32(r_clk, Control(stall=6, yield_flag=False)),
    ])
    words.extend(build_record_tag(site_id_1based, r_clk, r_tag, ur_cursor_pair, stop_clamp, arch=arch))
    words.extend([
        encode_stg_ur(r_tag, ur_cursor_pair, 0x00, p_guard, 32, Control(stall=1, yield_flag=False, read_barrier=sb_slot), arch=arch),
        encode_stg_ur(r_gt_pair, ur_cursor_pair, 0x04, p_guard, 32, Control(stall=1, yield_flag=False, read_barrier=sb_slot), arch=arch),
        encode_stg_ur(r_clk, ur_cursor_pair, 0x08, p_guard, 32, Control(stall=1, yield_flag=False, read_barrier=sb_slot), arch=arch),
        encode_stg_ur(r_gt_pair + 1, ur_cursor_pair, 0x0C, p_guard, 32, Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot), arch=arch),
    ])
    words.extend(advance_cursor(ur_cursor_pair, WARP_SYNC_RECORD_BYTES, sb_slot, arch=arch,
                                stop_clamp=stop_clamp, ring_wrap=ring_wrap,
                                scratch_gpr=r_clk, guard_pred=p_guard))
    if r_save_pred is not None:
        words.append(encode_isetp_pred_from_gpr(p_guard, r_save_pred, Control(stall=13, yield_flag=True)))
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
            for delta in (7, 8, 10, 11):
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
    words_a = [encode_cs2r_clock32(r_pair_lo, Control(stall=6, yield_flag=False))]
    words_b: list[int] = [
        encode_elect(p_guard, Control(stall=2, yield_flag=False), arch=arch),
        encode_cs2r_clock32(r_pair_hi, Control(stall=6, yield_flag=False)),
        encode_lea_imm(r_pair_lo, r_pair_lo, site_id_a, SITE_ID_BITS, Control(stall=1, yield_flag=False)),
    ]
    if stop_clamp.offset_ur is not None:
        words_b.extend([
            encode_lea_imm(r_pair_hi, r_pair_hi, site_id_b, SITE_ID_BITS, Control(stall=1, yield_flag=False)),
            encode_uiadd3_sub_ur(stop_clamp.offset_ur, ur_cursor_pair, stop_clamp.base_pair,
                                 Control(stall=5, yield_flag=False), arch=arch),
        ])
    else:
        words_b.append(
            encode_lea_imm(r_pair_hi, r_pair_hi, site_id_b, SITE_ID_BITS, Control(stall=6, yield_flag=False)),
        )
    stg_wait_stall = arch_spec(arch).stg_wait_stall
    words_b.append(encode_stg_ur(
        r_pair_lo, ur_cursor_pair, 0, p_guard, 64,
        Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot),
        arch=arch,
    ))
    words_b.extend(advance_cursor(
        ur_cursor_pair, WARP_RECORD_BYTES, sb_slot, arch=arch,
        stop_clamp=stop_clamp, ring_wrap=None, scratch_gpr=r_pair_lo, guard_pred=p_guard,
    ))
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
    words: list[int] = []
    if r_save_pred is not None:
        words.append(encode_sel_save_pred(r_save_pred, p_guard,
                                          Control(stall=2, yield_flag=False, wait_mask=reclaim_entry_wait)))
        first_wait = 0
    else:
        first_wait = reclaim_entry_wait
    words.extend([
        encode_elect(p_guard, Control(stall=2, yield_flag=False, wait_mask=first_wait), arch=arch),
        encode_cs2r_clock32(r_pair_lo, Control(stall=6, yield_flag=False)),
        encode_lea_imm(r_pair_hi, 255, 0, 0, Control(stall=1, yield_flag=False)),
    ])
    words.extend(build_record_tag(site_id_1based, r_pair_lo, r_pair_lo, ur_cursor_pair, stop_clamp, arch=arch))
    stg_wait_stall = arch_spec(arch).stg_wait_stall
    words.append(encode_stg_ur(
        r_pair_lo, ur_cursor_pair, 0, p_guard, 64,
        Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot),
        arch=arch,
    ))
    words.extend(advance_cursor(
        ur_cursor_pair, WARP_RECORD_BYTES, sb_slot, arch=arch,
        stop_clamp=stop_clamp, ring_wrap=None, scratch_gpr=r_pair_lo, guard_pred=p_guard,
    ))
    if r_save_pred is not None:
        words.append(encode_isetp_pred_from_gpr(p_guard, r_save_pred, Control(stall=13, yield_flag=True)))
    return words
