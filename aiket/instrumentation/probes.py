"""Encode INIT, RECORD, SYNC and EXIT sequences with the existing per-target instruction encoders."""
from __future__ import annotations

import struct
from dataclasses import replace

from ..elf import Cubin
from ..isa import SUPPORTED_ARCHS, Control, arch_spec, encode_nop
from ..isa.emit import (
    SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z, SR_TID_X, SR_TID_Y, SR_TID_Z, SR_VIRTID, SR_VIRTUALSMID,
    encode_cs2r_clock32, encode_cs2r_globaltimer64, encode_elect, encode_imad_ru, encode_isetp_pred_from_gpr,
    encode_lea_imm, encode_lea_rr, encode_lop3_and_imm, encode_mov_r_ur, encode_r2ur, encode_s2r,
    encode_sel_save_pred, encode_shf_r_u32_hi, encode_stg_ur, encode_uiadd3_64_imm, encode_uiadd3_sub_ur,
    encode_uimad_wide_u32_imm, encode_uisetp_ge_u32_imm, encode_uldc_u32, encode_uldc_u64,
)
from ..sites import SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES, WARP_SYNC_RECORD_BYTES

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
    words.extend([
        encode_uimad_wide_u32_imm(ur_base_pair, ur_tmp, slab_bytes, ur_cursor_pair,
                                  Control(stall=6, yield_flag=False, wait_mask=base_wait), arch=arch),
        encode_uiadd3_64_imm(ur_cursor_pair, ur_base_pair, WARP_HEADER_BYTES, Control(stall=1, yield_flag=False), arch=arch),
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
    # Retire STG source capture before original kernel overwrites entry scratch GPRs.
    words.append(encode_nop(Control(stall=1, yield_flag=False, wait_mask=w_stg)))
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
    arch: int = 90,
) -> list[int]:
    """Build exit anchor capturing (exit_globaltimer, exit_sm_clock[, ring_head_offset])."""
    stg_wait_stall = arch_spec(arch).stg_wait_stall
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
    coalesced: bool = False,
    elide_zero_payload: bool = False,
    r_save_pred: int | None = None,
    reclaim_entry_wait: int = 0,
    ring_wrap: tuple[int, int, int, int] | None = None,
    stop_clamp: tuple[int, int, int, int] | None = None,
    arch: int = 90,
) -> list[int]:
    """Build one SM-clock probe with a paired, scalar, or implicit-zero payload.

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
        encode_lea_imm(r_clk, r_clk, site_id_1based, SITE_ID_BITS,
                       Control(stall=1 if stop_clamp is not None else 6, yield_flag=False)),
    ])
    if stop_clamp is not None:
        ur_base_pair, ur_tmp, up_tmp, limit_bytes = stop_clamp
        words.append(encode_uiadd3_sub_ur(ur_tmp, ur_cursor_pair, ur_base_pair, Control(stall=5, yield_flag=False), arch=arch))
    stg_wait_stall = arch_spec(arch).stg_wait_stall
    store_control = Control(stall=1, yield_flag=False, read_barrier=sb_slot)
    wait_store_control = Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot)
    if coalesced:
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
    if stop_clamp is not None:
        words.extend([
            encode_uisetp_ge_u32_imm(up_tmp, ur_tmp, limit_bytes,
                                    Control(stall=13, yield_flag=True, wait_mask=1 << sb_slot), arch=arch),
            encode_uiadd3_64_imm(ur_cursor_pair, ur_cursor_pair, WARP_RECORD_BYTES,
                                 Control(stall=6, yield_flag=False), up_guard=up_tmp, negated=True, arch=arch),
        ])
    elif ring_wrap is not None:
        words.append(encode_uiadd3_64_imm(ur_cursor_pair, ur_cursor_pair, WARP_RECORD_BYTES,
                                         Control(stall=6, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
        ur_base_pair, ur_ring_tmp, up_ring_tmp, ring_limit_bytes = ring_wrap
        words.extend(build_ring_wrap_words(ur_base_pair, ur_cursor_pair, ur_ring_tmp, up_ring_tmp, ring_limit_bytes, arch=arch))
    else:
        words.append(encode_uiadd3_64_imm(ur_cursor_pair, ur_cursor_pair, WARP_RECORD_BYTES,
                                         Control(stall=2, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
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
    ring_wrap: tuple[int, int, int, int] | None = None,
    stop_clamp: tuple[int, int, int, int] | None = None,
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
        encode_lea_imm(r_tag, r_clk, site_id_1based, SITE_ID_BITS,
                       Control(stall=1 if stop_clamp is not None else 6, yield_flag=False)),
    ])
    if stop_clamp is not None:
        ur_base_pair, ur_tmp, up_tmp, limit_bytes = stop_clamp
        words.append(encode_uiadd3_sub_ur(ur_tmp, ur_cursor_pair, ur_base_pair, Control(stall=5, yield_flag=False), arch=arch))
    words.extend([
        encode_stg_ur(r_tag, ur_cursor_pair, 0x00, p_guard, 32, Control(stall=1, yield_flag=False, read_barrier=sb_slot), arch=arch),
        encode_stg_ur(r_gt_pair, ur_cursor_pair, 0x04, p_guard, 32, Control(stall=1, yield_flag=False, read_barrier=sb_slot), arch=arch),
        encode_stg_ur(r_clk, ur_cursor_pair, 0x08, p_guard, 32, Control(stall=1, yield_flag=False, read_barrier=sb_slot), arch=arch),
        encode_stg_ur(r_gt_pair + 1, ur_cursor_pair, 0x0C, p_guard, 32, Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot), arch=arch),
    ])
    if stop_clamp is not None:
        words.extend([
            encode_uisetp_ge_u32_imm(up_tmp, ur_tmp, limit_bytes,
                                    Control(stall=13, yield_flag=True, wait_mask=1 << sb_slot), arch=arch),
            encode_uiadd3_64_imm(ur_cursor_pair, ur_cursor_pair, WARP_SYNC_RECORD_BYTES,
                                 Control(stall=6, yield_flag=False), up_guard=up_tmp, negated=True, arch=arch),
        ])
    elif ring_wrap is not None:
        words.append(encode_uiadd3_64_imm(ur_cursor_pair, ur_cursor_pair, WARP_SYNC_RECORD_BYTES,
                                         Control(stall=6, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
        ur_base_pair, ur_ring_tmp, up_ring_tmp, ring_limit_bytes = ring_wrap
        words.extend(build_ring_wrap_words(ur_base_pair, ur_cursor_pair, ur_ring_tmp, up_ring_tmp, ring_limit_bytes, arch=arch))
    else:
        words.append(encode_uiadd3_64_imm(ur_cursor_pair, ur_cursor_pair, WARP_SYNC_RECORD_BYTES,
                                         Control(stall=2, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
    if r_save_pred is not None:
        words.append(encode_isetp_pred_from_gpr(p_guard, r_save_pred, Control(stall=13, yield_flag=True)))
    return words


def init_slab_bytes(cubin: Cubin) -> int | None:
    """Read the slab stride from the INIT multiply and cursor setup."""
    if cubin.arch not in SUPPORTED_ARCHS:
        return None
    operand_mask = 0x000001FFFFFFFFFF
    urz = arch_spec(cubin.arch).urz_encoding
    text = cubin.text
    for slot in (13, 19):
        offset = 16 * slot
        if len(text) < offset + 32:
            continue
        mad_lo, mad_hi, add_lo, add_hi = struct.unpack_from('<QQQQ', text, offset)
        ur_base = (mad_lo >> 16) & 0xFF
        ur_cursor = mad_hi & 0xFF
        if ((mad_lo & 0xFFFF) != 0x78A5 or (mad_hi & operand_mask & ~0xFF) != 0x0F8E0000
                or (add_lo & 0xFFFF) != 0x7897 or ((add_lo >> 16) & 0xFF) != ur_cursor
                or ((add_lo >> 24) & 0xFF) != ur_base or (add_lo >> 32) != WARP_HEADER_BYTES
                or (add_hi & operand_mask) != (0x0FFFE000 | urz)):
            continue
        slab = mad_lo >> 32
        return slab if WARP_HEADER_BYTES <= slab < (1 << 31) and slab % WARP_RECORD_BYTES == 0 else None
    return None
