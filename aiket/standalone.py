"""Standalone SM90/SM120 SM-clock binary splicer without an external profiler runtime.

Splices a zero-atomic per-warp UR-addressed SM-clock recorder directly into an
unmarked SM90 or SM120 cubin:
  * Appends one 8-byte aligned uint64 trace-buffer pointer kernel parameter.
  * Computes per-warp slab base/cursor in completely untouched uniform register
    pairs (0 persistent GPRs) and captures entry (globaltimer, SM clock, smid).
  * Uses physical-availability analysis (logical liveness + WGMMA/QGMMA open/
    committed/fence holds + ordinary scoreboard holds + role register quotas)
    to reuse local dead GPRs and predicates (+0 GPRs on typical sites).
  * Automatically preserves a live predicate via SEL/ISETP when all 7 predicates
    are live at an exact site PC (e.g., dense WGMMA/softmax boundaries).
  * Redirects conditional early EXITs to cold exit-anchor stubs so active
    fall-through warps execute zero exit-anchor instructions.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from typing import cast

from .auto_sites import ARITHMETIC
from .elf import Cubin, decode_attributes, encode_attributes
from .flow import (
    ScoreboardHolds, control_flow, issue_constraints, register_definitions, register_liveness, scoreboard_holds,
)
from .hazards import pending_register_holds, pending_tensor_holds, tensor_fence_uses
from .lineinfo import line_info_listing, parse_source_rows
from .lines import audit_site_ranges
from .operands import parse_life_listing, parse_listing
from .roles import register_budgets
from .isa import (
    Control,
    Instruction,
    SUPPORTED_ARCHS,
    UnsupportedStaticDecodeError,
    arch_spec,
    brx_base,
    encode_nop,
    relocate_branch,
    relocate_brx,
    relocate_call_rel,
    relocate_mov_imm32,
    relocate_ret_rel,
)
from .isa.common import DISABLED_GUARDS
from .isa.opcodes import (
    ASYNC_TENSOR_FAMILIES,
    OBSERVATION_CUT_FAMILIES,
    QUALIFIED_CALL_RET_OPCODES,
    UNBARRIERED_ASYNC_LOAD_FAMILIES,
    UNBARRIERED_MEM_FAMILIES,
    UNSUPPORTED_CONTROL_OPCODES,
)
from .isa.sm90 import HGMMA_F32, WGMMA_COMMIT
from .isa.emit import (
    SR_CTAID_X,
    SR_CTAID_Y,
    SR_CTAID_Z,
    SR_TID_X,
    SR_TID_Y,
    SR_TID_Z,
    SR_VIRTID,
    SR_VIRTUALSMID,
    encode_bra,
    encode_cs2r_clock32,
    encode_cs2r_globaltimer64,
    encode_elect,
    encode_exit,
    encode_imad_ru,
    encode_isetp_pred_from_gpr,
    encode_lea_imm,
    encode_lea_rr,
    encode_lop3_and_imm,
    encode_mov_r_ur,
    encode_r2ur,
    encode_s2r,
    encode_sel_save_pred,
    encode_shf_r_u32_hi,
    encode_stg_ur,
    encode_uiadd3_64_imm,
    encode_uiadd3_sub_ur,
    encode_uimad_wide_u32_imm,
    encode_uisetp_ge_u32_imm,
    encode_uldc_u32,
    encode_uldc_u64,
)
from .sites import (
    StandaloneSite, infer_phase_and_name,
    MAX_STANDALONE_SITES, SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES, WARP_SYNC_RECORD_BYTES,
)


DEFAULT_WINDOW_SHIFT = 3
PROBE_SCHEDULES = ('immediate', 'deferred', 'interleaved')
RESERVED_TAIL_GPRS = 2  # SM90/SM120 reserve the top 2 registers of nominal allocation
C0_DIM_OFFSETS = {arch: arch_spec(arch).c0_dim_offsets for arch in SUPPORTED_ARCHS}
UR_DESC_RE = re.compile(r'g?desc\[UR(\d+)\]')
C2_TABLE_LOAD_RE = re.compile(
    r'^(?:@\S+\s+)?LDC\s+R(\d+),\s*c\[0x2\]\[R\d+(?:\+(0x[0-9a-fA-F]+|\d+))?\]$'
)


def _select_unused_ur_pairs(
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


def _build_ring_wrap_words(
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


def _usable_gpr_cap(guaranteed_cap: int) -> int:
    """Exclude the two hardware-reserved tail GPRs of the nominal allocation."""
    return max(0, min(guaranteed_cap - RESERVED_TAIL_GPRS, 255))


def even_gpr_pairs(free: Sequence[int]) -> list[int]:
    """Return the low halves of intact even pairs in ascending free GPR indices."""
    return [low for low, high in zip(free, free[1:]) if low % 2 == 0 and high == low + 1]


def _pick_free_gprs(unavailable: set[str], cap: int, count: int, *, need_even_pair: bool = False,
                    prefer_second_pair: bool = False) -> list[int]:
    """Return `count` physically free GPR indices below `cap` (with an even pair first if requested)."""
    free = [index for index in range(cap) if f'R{index}' not in unavailable]
    if need_even_pair:
        pairs = even_gpr_pairs(free)
        if not pairs:
            raise ValueError(
                f'No physically free even GPR pair below R{cap} '
                f'(top {RESERVED_TAIL_GPRS} GPRs reserved, '
                f'try --extra-registers for static-allocation kernels)'
            )
        selected_pairs = pairs[:2] if prefer_second_pair and count >= 4 else pairs[:1]
        chosen = [reg for low in selected_pairs for reg in (low, low + 1)]
        rest = [r for r in free if r not in chosen]
        if len(free) < count:
            raise ValueError(
                f'Need {count} free GPRs (including even pair) below R{cap}; found {len(free)} '
                f'(try --extra-registers for static-allocation kernels)'
            )
        return chosen + rest[:count - len(chosen)]
    if len(free) < count:
        raise ValueError(
            f'Need {count} physically free GPRs below R{cap}; found {len(free)} '
            f'(try --extra-registers for static-allocation kernels)'
        )
    return free[:count]


def _pick_free_scoreboard(occupied: set[int]) -> tuple[int, bool]:
    """Return (slot, needs_reclaim) from scoreboard slots 0..5."""
    for slot in range(6):
        if slot not in occupied:
            return slot, False
    return 0, True


def _try_exit_resources(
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
    sb_slot, reclaimed = _pick_free_scoreboard(occupied)
    if reclaimed != needs_reclaim:
        return None
    pair_base = pairs[0]
    clk_gpr = next(reg for reg in free_gprs if reg not in {pair_base, pair_base + 1})
    reclaim_wait = (1 << sb_slot) if reclaimed else 0
    return [pair_base, pair_base + 1, clk_gpr], preds[0], sb_slot, reclaim_wait


def _build_init_words(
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
    else:
        pass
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


def _build_exit_anchor_words(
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
    else:
        pass
    return words


def _build_record_words(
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
    else:
        pass
    stg_wait_stall = arch_spec(arch).stg_wait_stall
    store_control = Control(stall=1, yield_flag=False, read_barrier=sb_slot)
    wait_store_control = Control(stall=stg_wait_stall, yield_flag=False, read_barrier=sb_slot)
    if coalesced:
        if payload_ur is not None:
            words.append(encode_mov_r_ur(r_clk + 1, payload_ur, Control(stall=6, yield_flag=False), arch=arch))
        else:
            pass  # The odd application GPR already holds the payload.
        words.append(encode_stg_ur(r_clk, ur_cursor_pair, 0, p_guard, 64, wait_store_control, arch=arch))
    else:
        first_store_control = wait_store_control if (payload_ur is not None or elide_zero_payload) else store_control
        words.append(encode_stg_ur(r_clk, ur_cursor_pair, 0, p_guard, 32, first_store_control, arch=arch))
        if payload_ur is not None:
            # Reuse the tag GPR only after the scalar store captures it.
            words.append(encode_mov_r_ur(r_clk, payload_ur, Control(stall=6, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
            r_payload = r_clk
        else:
            pass
        if not elide_zero_payload:
            words.append(encode_stg_ur(r_payload, ur_cursor_pair, 4, p_guard, 32, wait_store_control, arch=arch))
        else:
            pass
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
        words.extend(_build_ring_wrap_words(ur_base_pair, ur_cursor_pair, ur_ring_tmp, up_ring_tmp, ring_limit_bytes, arch=arch))
    else:
        words.append(encode_uiadd3_64_imm(ur_cursor_pair, ur_cursor_pair, WARP_RECORD_BYTES,
                                         Control(stall=2, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
    if r_save_pred is not None:
        words.append(encode_isetp_pred_from_gpr(p_guard, r_save_pred, Control(stall=13, yield_flag=True)))
    else:
        pass
    return words


def _build_sync_anchor_words(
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
    else:
        pass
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
        words.extend(_build_ring_wrap_words(ur_base_pair, ur_cursor_pair, ur_ring_tmp, up_ring_tmp, ring_limit_bytes, arch=arch))
    else:
        words.append(encode_uiadd3_64_imm(ur_cursor_pair, ur_cursor_pair, WARP_SYNC_RECORD_BYTES,
                                         Control(stall=2, yield_flag=False, wait_mask=1 << sb_slot), arch=arch))
    if r_save_pred is not None:
        words.append(encode_isetp_pred_from_gpr(p_guard, r_save_pred, Control(stall=13, yield_flag=True)))
    else:
        pass
    return words


def propagate_register_holds(
    entry: int, successors: Mapping[int, set[int]],
    transfers: Mapping[int, tuple[frozenset[str], frozenset[str]]],
) -> dict[int, frozenset[str]]:
    """Return may-held registers on entry to each original instruction."""
    pending: dict[int, frozenset[str]] = {pc: frozenset() for pc in successors}
    reached = {entry}
    queue = deque([entry])
    queued = {entry}
    while queue:
        pc = queue.popleft()
        queued.remove(pc)
        kill, gen = transfers[pc]
        outgoing = (pending[pc] - kill) | gen
        for target in successors[pc]:
            if target in reached and outgoing <= pending[target]:
                continue
            reached.add(target)
            pending[target] |= outgoing
            if target in queued:
                continue
            queue.append(target)
            queued.add(target)
    return pending


def _unbarriered_async_writes(
    rows: Sequence[Instruction], successors: Mapping[int, set[int]],
) -> dict[int, frozenset[str]]:
    """Keep slotless load destinations unavailable until an unguarded original read."""
    transfers = {}
    for row in rows:
        family = row.family
        slotless = family in UNBARRIERED_ASYNC_LOAD_FAMILIES and row.control.write_barrier >= 6
        transfers[row.pc] = (row.reads if row.predicate is None else frozenset(),
                             row.writes if slotless and row.predicate not in DISABLED_GUARDS else frozenset())
    return propagate_register_holds(rows[0].pc, successors, transfers)


def _unbarriered_async_reads(
    rows: Sequence[Instruction], successors: Mapping[int, set[int]],
) -> dict[int, frozenset[str]]:
    """Protect late-captured memory operands, including through branches and CTA barriers."""
    fixed_writers = {
        'MOV', 'UMOV', 'SEL', 'USEL', 'FSEL', 'PRMT', 'UPRMT', 'IADD', 'IADD3', 'UIADD3',
        'IMAD', 'UIMAD', 'LEA', 'ULEA', 'SHF', 'USHF', 'LOP3', 'ULOP3', 'FFMA', 'FADD',
        'FMUL', 'FMNMX', 'ISETP', 'FSETP', 'UISETP', 'UFSETP', 'PLOP3', 'UPLOP3',
    }
    transfers = {}
    for row in rows:
        kill: frozenset[str] = frozenset()
        gen: frozenset[str] = frozenset()
        if row.predicate in DISABLED_GUARDS:
            transfers[row.pc] = kill, gen
            continue
        family = row.family
        ctrl = row.control
        if family in UNBARRIERED_MEM_FAMILIES and ctrl.read_barrier >= 6:
            gen = row.reads - {'RZ', 'URZ', 'PT', 'UPT'}
        else:
            pass
        # Retire explicit whole destinations only. The native SM120 life reader
        # can mark a high UR source as both read and written. A masked MOV or a
        # subregister destination also isn't evidence of a full overwrite.
        # For delayed writes, the slot, slotless-load or tensor pass continues
        # to protect the destination. Keep unqualified slotless writers held.
        ordered = (family in fixed_writers or ctrl.write_barrier < 6
                   or family in UNBARRIERED_ASYNC_LOAD_FAMILIES or family in ASYNC_TENSOR_FAMILIES)
        if row.predicate is not None or not row.writes or not ordered:
            transfers[row.pc] = kill, gen
            continue
        operands = row.operands
        if (family in {'MOV', 'UMOV'}
                and (row.opcode not in {'MOV', 'UMOV', 'MOV.64', 'UMOV.64'} or len(operands) != 2)):
            transfers[row.pc] = kill, gen
            continue
        destinations: set[str] = set()
        for register in operands:
            if register in {'PT', 'UPT'}:
                continue
            if register not in row.writes or not re.fullmatch(r'U?[RP][0-9]+', register):
                break
            destinations.add(register)
            if register.startswith(('R', 'UR')):
                break
            else:
                continue
        kill = frozenset(destinations)
        transfers[row.pc] = kill, gen
    return propagate_register_holds(rows[0].pc, successors, transfers)


def _guard_fields_from_predicate(predicate: str | None) -> tuple[int, bool]:
    if predicate is None:
        return 7, False
    negated = predicate.startswith('!')
    body = predicate[1:] if negated else predicate
    match = re.fullmatch(r'P([0-6])', body)
    if match is None:
        raise ValueError(f'Unsupported EXIT guard predicate for cold stub redirection: {predicate}')
    return int(match.group(1)), negated


@dataclass(frozen=True)
class _BrxJumpTablePlan:
    old_base: int
    constant2_index: int
    table_byte_offset: int
    table_targets: tuple[int, ...]


def _plan_brx_jump_tables(
    container: Cubin,
    rows: Sequence[Instruction],
    successors: Mapping[int, set[int]],
) -> dict[int, _BrxJumpTablePlan]:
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
    for src_pc, targets in successors.items():
        for dst_pc in targets:
            if dst_pc != src_pc + 16:
                block_entries.add(dst_pc)
            else:
                pass
    plans: dict[int, _BrxJumpTablePlan] = {}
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
            else:
                pass
            if prev.pc in block_entries:
                break
            else:
                pass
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
        plans[row.pc] = _BrxJumpTablePlan(old_base, c2_index, table_offset, resolved)
    return plans


def _non_fallthrough_targets(
    by_pc: Mapping[int, Instruction],
    successors: Mapping[int, tuple[int, ...]],
) -> set[int]:
    """Return PCs targeted by any non-fallthrough CFG edge."""
    return {
        target
        for src_pc, targets in successors.items()
        for target in targets
        if target != src_pc + 16 or by_pc[src_pc].flow != 'fallthrough'
    }


def _plan_call_rel_returns(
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
    else:
        pass
    by_pc = {row.pc: row for row in rows}
    branch_targets = _non_fallthrough_targets(by_pc, successors)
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
                else:
                    pass
            else:
                pass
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


def _observation_safe_window_pcs(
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
    else:
        pass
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
        else:
            pass
        if step < len(backward):
            candidates.append(backward[step])
        else:
            pass
    return candidates


def life_listing(original: Path, image: Cubin) -> str:
    """Some nvdisasm releases require the complete image for register life ranges."""
    executable = shutil.which('nvdisasm')
    if executable is None:
        raise FileNotFoundError('nvdisasm must be available on PATH')
    command = [executable, '--print-life-ranges']
    path = str(original.resolve())
    proc = subprocess.run([*command, '--cuda-function-index', str(image.symbol_index), path],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode == 0:
        return proc.stdout
    if 'Invalid register count' in proc.stderr:
        return subprocess.run([*command, path], stdout=subprocess.PIPE, text=True, check=True).stdout
    raise subprocess.CalledProcessError(proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr)


def recover_instruction_table(original: Path, report: Mapping[str, object]) -> dict[str, object]:
    """Enrich an older report only from its exact original cubin."""
    raw = original.read_bytes()
    if hashlib.sha256(raw).hexdigest() != report.get('original_cubin_sha256'):
        raise ValueError('Cannot verify --cubin against original_cubin_sha256 in patched.json')
    image = Cubin.parse(raw, str(report['kernel']))
    if report.get('analysis_mode') == 'native_effects':
        listing = life_listing(original, image)
        rows = parse_life_listing(image, listing)
    else:
        listing = line_info_listing(original)
        try:
            rows = parse_listing(image, listing)
        except UnsupportedStaticDecodeError as error:
            return dict(version=1, instructions={r.pc: r.text for r in parse_source_rows(listing, image.kernel)},
                        unknown=str(error))
    return instruction_table(rows, control_flow(rows), listing, image.kernel, image.arch)


def instruction_table(rows: Sequence[Instruction], successors: Mapping[int, set[int]],
                      listing: str, kernel: str, arch: int, *,
                      holds: Mapping[int, ScoreboardHolds] | None = None,
                      constraints: tuple[dict[int, list[int]], dict[int, str]] | None = None) -> dict[str, object]:
    """Keep one lossless original word per PC and share repeated field layouts."""
    lines = {}
    if '//##' in listing:
        for row in parse_source_rows(listing, kernel):
            if not row.frames:
                continue
            path, line = row.frames[0]
            lines[row.pc] = f'{Path(path).name}:{line}'
    pending, priorities = constraints or issue_constraints(rows, successors, arch)
    holds = scoreboard_holds(rows, successors=successors) if holds is None else holds
    waits = {}
    forms = {}
    words = {}
    for instruction in rows:
        form = (instruction.fields, instruction.pipeline, instruction.asynchronous, instruction.deferred_barrier(arch),
                instruction.reuse_mask, instruction.scheduling_mark)
        # JSON numbers cannot preserve a 128-bit instruction in the browser.
        words[instruction.pc] = (f'{instruction.word:032x}', forms.setdefault(form, len(forms)))
        if not instruction.control.wait_mask:
            continue
        incoming = holds[instruction.pc]
        waits[instruction.pc] = {
            slot: dict(reads=sorted(reg for sb, reg in incoming.reads if sb == slot),
                       writes=sorted(reg for sb, reg in incoming.writes if sb == slot))
            for slot in instruction.control.wait_slots
        }
    encoding = dict(version=1, words=words, pending=pending, waits=waits,
                    group_waits={row.pc: keep for row in rows if (keep := row.wgmma_keep) is not None},
                    priority={pc: level for pc, level in priorities.items() if level != 'normal'},
                    forms=[dict(fields=fields, pipeline=pipe, asynchronous=asynchronous,
                                deferred_barrier=effect, reuse_mask=mask, scheduling_mark=mark)
                           for fields, pipe, asynchronous, effect, mask, mark in forms])
    return dict(version=1, instructions={row.pc: row.text for row in rows}, encoding=encoding,
                definitions=register_definitions(rows, successors), lines=lines)


def splice_standalone_sm_clock(
    original: Cubin,
    original_listing: str,
    sites: Sequence[StandaloneSite],
    *,
    site_plan: Mapping[str, object] | None = None,
    capacity: int = 64,
    extra_registers: int = 0,
    native_effects: bool = False,
    window_shift: int = DEFAULT_WINDOW_SHIFT,
    overflow_mode: str = 'stop',
    pack_entry_warpid: bool = False,
    probe_schedule: str = 'immediate',
) -> tuple[bytes, dict[str, object]]:
    """Splice standalone SM-clock + guarded globaltimer-anchor tracer into unmarked U."""
    spec = arch_spec(original.arch)
    arch = spec.arch
    if pack_entry_warpid and arch != 90:
        raise ValueError(f'pack_entry_warpid is only verified on SM90; got sm_{arch}')
    if len(sites) > MAX_STANDALONE_SITES:
        raise ValueError(f'Expected 0..{MAX_STANDALONE_SITES} standalone sites; got {len(sites)}')
    if type(capacity) is not int or capacity < 1:
        raise ValueError('capacity must be a positive integer')
    if type(extra_registers) is not int or extra_registers < 0:
        raise ValueError('extra_registers must be a nonnegative integer')
    if overflow_mode not in {'stop', 'ring'}:
        raise ValueError(f'overflow_mode must be "stop" or "ring"; got {overflow_mode!r}')
    if probe_schedule not in PROBE_SCHEDULES:
        raise ValueError(f'Unknown probe schedule {probe_schedule!r}')
    reader = parse_life_listing if native_effects else parse_listing
    rows = reader(original, original_listing)

    target_register_count = original.register_count + extra_registers
    if extra_registers:
        if any(row.family == 'USETMAXREG' for row in rows):
            raise ValueError('extra_registers requires static allocation; U contains USETMAXREG')
        else:
            limit = next((attr.value for attr in decode_attributes(original.sections[original.info_index].data)
                          if attr.kind == 0x1B), None)
        if not isinstance(limit, int) or target_register_count > min(limit, 255):
            raise ValueError(f'Requested register count {target_register_count} exceeds static MAXREG_COUNT/{limit}')
        else:
            pass
    else:
        pass

    by_pc = {row.pc: row for row in rows}
    site_pcs = {site.original_pc for site in sites}
    missing = sorted(pc for pc in site_pcs if pc not in by_pc)
    if missing:
        raise ValueError(f'Requested site PCs do not exist in U: {[hex(pc) for pc in missing]}')

    unsupported_cf = [
        (row.pc, row.opcode) for row in rows
        if row.family in UNSUPPORTED_CONTROL_OPCODES
        or (row.family in {'CALL', 'RET'} and row.opcode not in QUALIFIED_CALL_RET_OPCODES)
    ]
    if unsupported_cf:
        sample = ', '.join(f'{op}@{pc:#x}' for pc, op in unsupported_cf[:4])
        raise ValueError(
            f'Standalone splicer refuses unmodeled indirect/call control flow ({sample})'
        )
    else:
        pass

    successors = control_flow(rows)
    entry_is_branch_target = any(0 in targets for targets in successors.values())
    call_return_movs = _plan_call_rel_returns(rows, successors)

    used_registers = {reg for row in rows for reg in row.reads | row.writes}
    for row in rows:
        for match in UR_DESC_RE.finditer(row.text):
            base_ur = int(match.group(1))
            used_registers.add(f'UR{base_ur}')
            used_registers.add(f'UR{base_ur + 1}')

    budgets = register_budgets(rows, target_register_count, successors=successors)
    # The listing CFG includes paths ruled out by correlated TRY_ALLOC
    # results. Only here do we have the actual entry quota and full effects.
    unavailable_pcs = site_pcs - budgets.guaranteed_caps.keys()
    skipped: set[str] = set()
    if unavailable_pcs:
        if site_plan is None or site_plan.get('resolution_mode') not in ('auto_skeleton', 'auto_async'):
            raise ValueError(f'Site at {min(unavailable_pcs):#x} is unreachable under register-budget analysis')
        skipped = {site.name for site in sites if site.original_pc in unavailable_pcs}
        sites = [site for site in sites if site.name not in skipped]
        site_pcs = {site.original_pc for site in sites}

    limit_bytes = WARP_HEADER_BYTES + capacity * WARP_RECORD_BYTES
    has_sync = any(site.phase == 'sync' for site in sites)
    if not sites:
        slab_bytes = WARP_HEADER_BYTES
    elif overflow_mode == 'ring':
        # Leave room for a retained sync's continuation past the logical capacity.
        slab_bytes = limit_bytes + (WARP_RECORD_BYTES if has_sync else 0)
    else:
        # A retained sync can straddle the boundary, followed by a two-slot dropped sync.
        slab_bytes = limit_bytes + (3 * WARP_RECORD_BYTES if has_sync else WARP_RECORD_BYTES)
    if slab_bytes >= (1 << 31):
        raise ValueError(f'{overflow_mode} mode warp slab size must be less than 2^31 bytes; got {slab_bytes}')

    holds = pending_register_holds(rows, successors=successors)
    tensors = pending_tensor_holds(rows, successors=successors)
    future = tensor_fence_uses(rows, successors=successors)

    # Keep all site payload registers (GPR or UR) live through their observation points.
    payload_reads: dict[int, frozenset[str]] = {}
    for pc in site_pcs:
        regs: set[str] = set()
        for site in sites:
            if site.original_pc != pc:
                continue
            if site.payload_register is not None and site.payload_ur is not None:
                raise ValueError(f'Site at {pc:#x} cannot specify both payload_register and payload_ur')
            if site.payload_register is not None and site.payload_register < 255:
                regs.add(f'R{site.payload_register}')
            elif site.payload_ur is not None:
                regs.add(f'UR{site.payload_ur}')
                used_registers.add(f'UR{site.payload_ur}')
            else:
                pass
        payload_reads[pc] = frozenset(regs)
    live = register_liveness(
        [replace(row, reads=row.reads | payload_reads.get(row.pc, frozenset())) for row in rows],
        successors=successors,
    )
    entry_live_for_ur = frozenset() if entry_is_branch_target else live[rows[0].pc]
    ur_base_pair, ur_cursor_pair, ur_init_tmp = _select_unused_ur_pairs(
        used_registers, entry_live_for_ur, max_scratch_ur=spec.max_scratch_ur,
    )

    container = Cubin.parse(original.original, original.kernel)
    brx_plans = _plan_brx_jump_tables(container, rows, successors)
    param_ordinal, c0_param_offset = container.append_u64_parameter()
    # The entire slab starts zeroed. Only these plans leave every record's
    # payload word zero across all visits and replays.
    elide_zero_payload = overflow_mode == 'stop' and not has_sync and all(
        site.payload_register is None and site.payload_ur is None for site in sites
    )
    if sites:
        ur_tmp, up_tmp = select_bounds_temps(
            used_registers,
            {ur_base_pair, ur_base_pair + 1, ur_cursor_pair, ur_cursor_pair + 1},
            overflow_mode,
            max_scratch_ur=spec.max_scratch_ur,
        )
        bounds = (ur_base_pair, ur_tmp, up_tmp, limit_bytes)
        ring_wrap = bounds if overflow_mode == 'ring' else None
        ring_head = (ur_cursor_pair, ur_tmp) if ring_wrap else None
        stop_clamp = bounds if overflow_mode == 'stop' else None
    else:
        ring_wrap = ring_head = stop_clamp = None

    # 1. Build INIT probe at entry PC 0. At hardware kernel entry (prior to any
    #    backedge targeting PC 0), no GPR or predicate carries live state yet.
    entry_cap = _usable_gpr_cap(budgets.guaranteed_caps[rows[0].pc])
    if entry_is_branch_target:
        entry_unavailable: set[str] = set()
    else:
        entry_unavailable = set(live[rows[0].pc]) | {reg for _, reg in holds[rows[0].pc].reads | holds[rows[0].pc].writes}
    entry_gprs = _pick_free_gprs(entry_unavailable, entry_cap, 4, need_even_pair=True, prefer_second_pair=True)
    entry_preds = [p for p in range(7) if f'P{p}' not in entry_unavailable]
    if not entry_preds:
        raise ValueError('No free predicate at kernel entry PC 0x0 for INIT probe')
    required_dims = original.required_cta_dims()
    init_1d_cta = required_dims is not None and required_dims[0] > 0 and required_dims[1:] == (1, 1)
    init_words = _build_init_words(
        c0_param_offset,
        slab_bytes,
        ur_base_pair,
        ur_cursor_pair,
        ur_init_tmp,
        entry_gprs[0],
        entry_gprs[2],
        entry_gprs[3],
        entry_preds[0],
        init_1d_cta=init_1d_cta,
        arch=arch,
        pack_entry_warpid=pack_entry_warpid,
    )

    insertion: dict[int, list[int]] = {rows[0].pc: list(init_words)}
    # 2. Build per-site SM-clock RECORD probes in original order (with optional
    #    observation-preserving ±window_shift fallback on saturated PCs).
    unbarriered_writes = _unbarriered_async_writes(rows, successors)
    unbarriered_reads = _unbarriered_async_reads(rows, successors)
    branch_targets = _non_fallthrough_targets(by_pc, successors)

    def unavailable_at(pc: int) -> tuple[set[str], set[str]]:
        held = ({reg for _, reg in holds[pc].reads | holds[pc].writes}
                | unbarriered_reads[pc] | unbarriered_writes[pc])
        return held | live[pc] | tensors[pc].open | tensors[pc].committed | future[pc], held

    record_pcs: list[int] = []
    records: list[list[int]] = []
    site_reports: list[dict[str, object]] = []
    window_shifted_sites = 0
    for index, site in enumerate(sites):
        site_id = index + 1
        payload_reg = site.payload_register if site.payload_register is not None else 255
        payload_ur = site.payload_ur
        if payload_ur is not None:
            payload_name: str | None = f'UR{payload_ur}'
        elif payload_reg < 255:
            payload_name = f'R{payload_reg}'
        else:
            payload_name = None
        other_site_pcs = {s.original_pc for j, s in enumerate(sites) if j != index}
        candidates = _observation_safe_window_pcs(
            site.original_pc, by_pc, branch_targets, other_site_pcs, payload_name, window_shift
        )

        first_error: ValueError | None = None
        for cand_pc in candidates:
            try:
                cap = _usable_gpr_cap(budgets.guaranteed_caps[cand_pc])
                unavailable, held = unavailable_at(cand_pc)
                if payload_name is not None:
                    if any(reg == payload_name for _, reg in holds[cand_pc].writes):
                        raise ValueError(f'Payload {payload_name} at {cand_pc:#x} has an unretired scoreboard write')
                    unavailable.add(payload_name)
                else:
                    pass
                occupied_slots = {slot for slot, _ in holds[cand_pc].reads | holds[cand_pc].writes}
                sb_slot, reclaimed = _pick_free_scoreboard(occupied_slots)
                reclaim_wait = (1 << sb_slot) if reclaimed else 0

                is_sync = site.phase == 'sync'
                free_preds = [p for p in range(7) if f'P{p}' not in unavailable]
                if free_preds:
                    p_guard = free_preds[0]
                    r_save_pred: int | None = None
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
                    r_save_pred = -1

                if is_sync:
                    coalesced = False
                    need_count = 5 if r_save_pred is not None else 4
                    gprs = _pick_free_gprs(unavailable, cap, need_count, need_even_pair=True)
                    r_gt_pair, r_clk, r_tag = gprs[0], gprs[2], gprs[3]
                    if r_save_pred is not None:
                        r_save_pred = gprs[4]
                    else:
                        pass
                    probe_words = _build_sync_anchor_words(
                        site_id,
                        ur_cursor_pair,
                        r_gt_pair,
                        r_clk,
                        r_tag,
                        p_guard,
                        sb_slot,
                        r_save_pred=r_save_pred,
                        reclaim_entry_wait=reclaim_wait,
                        ring_wrap=ring_wrap,
                        stop_clamp=stop_clamp,
                        arch=arch,
                    )
                else:
                    need_count = 2 if r_save_pred is not None else 1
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
                    if r_save_pred is not None:
                        r_save_pred = next(reg for reg in free if reg != r_clk and not (coalesced and reg == r_clk + 1))
                    else:
                        pass
                    probe_words = _build_record_words(
                        site_id,
                        ur_cursor_pair,
                        r_clk,
                        payload_reg,
                        p_guard,
                        sb_slot,
                        payload_ur=payload_ur,
                        coalesced=coalesced,
                        elide_zero_payload=elide_zero_payload,
                        r_save_pred=r_save_pred,
                        reclaim_entry_wait=reclaim_wait,
                        ring_wrap=ring_wrap,
                        stop_clamp=stop_clamp,
                        arch=arch,
                    )
                break
            except ValueError as exc:
                if first_error is None:
                    first_error = exc
                else:
                    pass
        else:
            assert first_error is not None
            raise first_error
        pc = cand_pc
        shift_insns = (pc - site.original_pc) // 16
        if shift_insns != 0:
            window_shifted_sites += 1
        else:
            pass
        record_pcs.append(pc)
        records.append(probe_words)
        site_reports.append({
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
        })

    # Resolve ordinary observations first. Scheduling cannot rescue an unsafe
    # site, move its clock to another original PC or renumber the event.
    fallback: dict[int, str] = {}
    pairs: list[tuple[int, int, int]] = []
    store_words: dict[int, int] = {}
    arithmetic = ARITHMETIC | {'MUFU', 'F2FP'}
    constraints = issue_constraints(rows, successors, arch) if sites else None
    barrier_origins = constraints[0] if constraints else {}

    def pair_resources(start: int, sample: int, end: int) -> tuple[int, int, int, int, int] | str:
        if arch != 90 or extra_registers:
            return 'requires SM90 with no extra registers'
        if not elide_zero_payload:
            return 'requires stop mode without SYNC or stored payloads'
        if start == sample:
            return 'same observation boundary'
        if len({slot for slot, _ in holds[start].reads | holds[start].writes}) == 6:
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
        busy, _ = unavailable_at(end)
        cap = _usable_gpr_cap(budgets.guaranteed_caps[end])
        for pc in range(start, end, 16):
            row = by_pc[pc]
            if row.flow != 'fallthrough' or successors[pc] != {pc + 16} or pc + 16 in branch_targets:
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
            unavailable, _ = unavailable_at(pc)
            busy.update(unavailable, row.reads, row.writes)
            cap = min(cap, _usable_gpr_cap(budgets.guaranteed_caps[pc]))
        gprs = [r for r in range(cap) if f'R{r}' not in busy]
        preds = [p for p in range(7) if f'P{p}' not in busy]
        if len(gprs) < 2 or len(preds) < 2:
            return 'insufficient scratch across interval'
        # Both stores use the slot at the actual writeback PC. Their source
        # reads retire serially before the cursor can be advanced.
        occupied = {slot for slot, _ in holds[end].reads | holds[end].writes}
        control = by_pc[end].control
        occupied.update((control.read_barrier, control.write_barrier))
        occupied.update(control.wait_slots)
        slot, reclaim = _pick_free_scoreboard(occupied)
        if reclaim:
            return 'no free store barrier at writeback'
        return gprs[0], gprs[1], preds[0], preds[1], slot

    # Stable order matters for adjacent ranges that share a PC. Only the last
    # record at A and the first at B can straddle application instructions.
    pending = deque(sorted(range(len(sites)), key=record_pcs.__getitem__)) if probe_schedule != 'immediate' else deque()
    while pending:
        first = pending.popleft()
        if not pending:
            fallback[first + 1] = 'no following site'
            break
        second = pending[0]
        begin, sample = record_pcs[first], record_pcs[second]
        # Two pre-MMA clocks can both survive the last instruction. If a
        # post-MMA site exists, leave it to pair with the last pre-MMA clock.
        after = sample + 16
        limit = record_pcs[pending[1]] if len(pending) > 1 else len(original.text)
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
        pairs.append((first, second, writeback))
        samples, tails = [], []
        for index, clock, guard in ((first, clock_a, guard_a), (second, clock_b, guard_b)):
            # Decompose the qualified zero-payload template before relocation.
            elect, read, tag, offset, store, wait, advance = _build_record_words(
                index + 1, ur_cursor_pair, clock, 255, guard, slot,
                elide_zero_payload=True, stop_clamp=stop_clamp, arch=arch,
            )
            samples.append([elect, read])
            tails.append([tag, offset, store, wait, advance])
            store_words[index] = store
            site_reports[index].update(scratch_gpr=clock, guard_predicate=guard, scoreboard_slot=slot,
                                       preserved_predicate=None, predicate_save_gpr=None, reclaimed_scoreboard=False)
        records[first], records[second] = samples
        if probe_schedule == 'interleaved':
            # B's tag depends only on its clock. Put it in A's store-read
            # latency window. B's offset still needs the updated cursor.
            tag_a, offset_a, store_a, wait_a, advance_a = tails[0]
            tag_b, offset_b, store_b, wait_b, advance_b = tails[1]
            writes = [
                tag_a, offset_a, store_a, tag_b, wait_a, advance_a, offset_b, store_b, wait_b, advance_b,
            ]
        else:
            writes = tails[0] + tails[1]
        if writeback == sample:
            records[second].extend(writes)
        else:
            insertion[writeback] = writes
        for index in (first, second):
            site_reports[index]['probe_instruction_count'] = len(records[index])
    record_offsets = []
    for pc, words in zip(record_pcs, records, strict=True):
        prefix = insertion.setdefault(pc, [])
        record_offsets.append(16 * len(prefix))
        prefix.extend(words)

    # 3. Handle EXIT instructions:
    #    - Unconditional EXIT: insert exit anchor directly before EXIT, wait sb on EXIT.
    #    - Conditional @[!]P EXIT: rewrite in-place to @[!]P BRA cold_stub so active
    #      fall-through warps execute ZERO exit-anchor instructions! Compatible
    #      conditional EXITs share one cold stub via common free (gt_pair, clk, pred, sb).
    exit_reports_by_pc: dict[int, dict[str, object]] = {}
    all_exit_pcs: list[int] = []
    cold_stubs: dict[tuple[int, ...], int] = {}  # Complete emitted words -> layout index.
    replaced_exit_words: dict[int, int] = {}
    conditional_exit_stub_index: dict[int, int] = {}
    cold_groups: list[tuple[int, set[str], set[int], bool, list[tuple[int, str]]]] = []
    for row in rows:
        if row.flow != 'exit' or row.predicate in DISABLED_GUARDS or row.pc not in budgets.guaranteed_caps:
            continue
        pc = row.pc
        all_exit_pcs.append(pc)
        cap = _usable_gpr_cap(budgets.guaranteed_caps[pc])
        occupied_slots = {slot for slot, _ in holds[pc].reads | holds[pc].writes}
        sb_slot, reclaimed = _pick_free_scoreboard(occupied_slots)
        reclaim_wait = (1 << sb_slot) if reclaimed else 0
        unavailable = (
            tensors[pc].open
            | tensors[pc].committed
            | unbarriered_writes[pc]
            | {reg for _, reg in holds[pc].reads | holds[pc].writes}
            | unbarriered_reads[pc]
        )
        if row.predicate is None:
            gprs = _pick_free_gprs(unavailable, cap, 3, need_even_pair=True)
            preds = [p for p in range(7) if f'P{p}' not in unavailable]
            if not preds:
                raise ValueError(f'No free predicate at unconditional EXIT {pc:#x}')
            anchor_words = _build_exit_anchor_words(
                ur_base_pair, gprs[0], gprs[2], preds[0], sb_slot,
                reclaim_entry_wait=reclaim_wait, ring_head=ring_head, arch=arch,
            )
            insertion.setdefault(pc, []).extend(anchor_words)
            exit_ctrl = row.control
            replaced_exit_words[pc] = replace(exit_ctrl, wait_mask=exit_ctrl.wait_mask | (1 << sb_slot)).apply(row.word)
            exit_reports_by_pc[pc] = {
                'original_pc': pc,
                'kind': 'unconditional_inline',
                'gt_pair': [gprs[0], gprs[0] + 1],
                'clk_gpr': gprs[2],
                'guard_predicate': preds[0],
                'scoreboard_slot': sb_slot,
            }
        else:
            # Validate individual feasibility with descriptive errors before group merging.
            _pick_free_gprs(unavailable, cap, 3, need_even_pair=True)
            if not any(f'P{p}' not in unavailable for p in range(7)):
                raise ValueError(f'No free predicate for cold exit stub of {pc:#x}')
            merged = False
            for group_idx, (g_cap, g_unavail, g_occ, g_reclaim, g_members) in enumerate(cold_groups):
                if g_reclaim != reclaimed:
                    continue
                cand_cap = min(g_cap, cap)
                cand_unavail = g_unavail | unavailable
                cand_occ = g_occ | occupied_slots
                if _try_exit_resources(cand_unavail, cand_cap, cand_occ, g_reclaim) is not None:
                    g_members.append((pc, row.predicate))
                    cold_groups[group_idx] = (cand_cap, cand_unavail, cand_occ, g_reclaim, g_members)
                    merged = True
                    break
                else:
                    pass
            if not merged:
                cold_groups.append((cap, set(unavailable), set(occupied_slots), reclaimed, [(pc, row.predicate)]))
            else:
                pass

    for g_cap, g_unavail, g_occ, g_reclaim, g_members in cold_groups:
        allocated = _try_exit_resources(g_unavail, g_cap, g_occ, g_reclaim)
        if allocated is None:
            raise ValueError('Failed to allocate shared cold EXIT stub resources')
        gprs, pred, sb_slot, reclaim_wait = allocated
        stub_words = _build_exit_anchor_words(
            ur_base_pair, gprs[0], gprs[2], pred, sb_slot,
            reclaim_entry_wait=reclaim_wait, ring_head=ring_head, arch=arch,
        )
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

    # 4. Lay out new instruction stream, relocate all original direct branches, and emit cold stubs.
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
    for stub_words in cold_stubs:
        cold_stub_pcs.append(cursor)
        cursor += 16 * len(stub_words)

    # An internal branch/call targeting original PC 0 must land AFTER INIT so
    # INIT executes exactly once at kernel launch entry.
    branch_entry_map = dict(entry_map)
    branch_entry_map[0] = 16 * len(init_words)

    emitted: list[int] = []
    relocated_branches = 0
    relocated_calls = 0
    c2_updates_by_section: dict[int, dict[int, int]] = {}
    for row in rows:
        emitted.extend(insertion.get(row.pc, ()))
        new_pc = pc_map[row.pc]
        if row.pc in conditional_exit_stub_index:
            guard_pred, negated = _guard_fields_from_predicate(row.predicate)
            stub_target = cold_stub_pcs[conditional_exit_stub_index[row.pc]]
            # Keep the EXIT controls and the three opaque bits above them.
            branch = encode_bra(guard_pred, negated, new_pc, stub_target, row.control)
            emitted.append(branch | (row.word & (7 << 125)))
            relocated_branches += 1
        elif row.pc in replaced_exit_words:
            emitted.append(replaced_exit_words[row.pc])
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

    for stub_words in cold_stubs:
        emitted.extend(stub_words)

    # Preserve ELF .text alignment (128 bytes = 8 SASS instructions) after appending cold stubs.
    text_align_slots = max(1, container.sections[container.text_index].alignment // 16)
    pad_slots = (-len(emitted)) % text_align_slots
    for _ in range(pad_slots):
        emitted.append(encode_nop(Control(stall=1, yield_flag=False)))

    # Update static register count in .nv.info if extra_registers > 0.
    if extra_registers:
        global_info_index = next(i for i, sec in enumerate(container.sections) if sec.name == '.nv.info')
        global_attrs = decode_attributes(container.sections[global_info_index].data)
        for attr in global_attrs:
            if attr.kind == 0x2F and isinstance(attr.value, bytes):
                sym_idx, _ = int.from_bytes(attr.value[:4], 'little'), int.from_bytes(attr.value[4:8], 'little')
                if sym_idx == container.symbol_index:
                    attr.value = container.symbol_index.to_bytes(4, 'little') + target_register_count.to_bytes(4, 'little')
                else:
                    pass
            else:
                pass
        container.sections[global_info_index].data = encode_attributes(global_attrs)
    else:
        pass

    container.replace_text(b''.join(word.to_bytes(16, 'little') for word in emitted), pc_map, entry_map=branch_entry_map)
    output_bytes = container.to_bytes()
    emitted_cubin = Cubin.parse(output_bytes, original.kernel)

    # Only banks whose contents are in the canonical ELF stream can match across modules.
    bank_operand = re.compile(r'\bc(x?)\s*\[\s*([^\]]+?)\s*\]\s*\[', re.IGNORECASE)
    allowed_bank = r'(?:0x)?0*(?:0|2)' if original.constant2_index() is not None else r'(?:0x)?0+'
    covered = all(
        not indirect and re.fullmatch(allowed_bank, bank, re.IGNORECASE)
        for row in rows if row.predicate not in DISABLED_GUARDS
        for indirect, bank in bank_operand.findall(row.text)
    )
    identity = original.kernel_identity_stream() if covered else None
    # Only the first sample and first store at a shared boundary can see
    # the incoming barrier. Paired stores start with A, even if B has a
    # lower site ID. A clock alone cannot prove that a barrier has drained.
    if barrier_origins:
        first_samples: dict[int, int] = {}
        for site_id, pc in enumerate(record_pcs, 1):
            first_samples.setdefault(pc, site_id)
        first_stores = {pc: sid for pc, sid in first_samples.items() if probe_schedule == 'immediate' or sid in fallback}
        first_stores.update({writeback: first + 1 for first, _, writeback in pairs})
        origins, _ = issue_constraints(rows, successors, arch, blocking_before=first_stores.keys())
        boundaries = {
            pc: dict(pending=origins.get(pc, []), sample=first_samples.get(pc), store=first_stores.get(pc))
            for pc in sorted(first_samples.keys() | first_stores.keys())
        }
    else:
        boundaries = {}
    report: dict[str, object] = {
        'backend': 'standalone_sm_clock',
        'original_kernel_sha256': hashlib.sha256(identity).hexdigest() if identity is not None else None,
        'original_cubin_sha256': hashlib.sha256(original.original).hexdigest(),
        'arch': original.arch,
        'kernel': original.kernel,
        'original_slots': len(rows),
        'new_slots': len(emitted),
        'net_slot_growth': len(emitted) - len(rows),
        'original_register_count': original.register_count,
        'candidate_register_count': emitted_cubin.register_count,
        'extra_registers': extra_registers,
        'appended_param_ordinal': param_ordinal,
        'appended_param_offset': container.parameter_size - 8,
        'appended_param_c0_offset': c0_param_offset,
        'ur_base_pair': [ur_base_pair, ur_base_pair + 1],
        'ur_cursor_pair': [ur_cursor_pair, ur_cursor_pair + 1],
        'warp_header_bytes': WARP_HEADER_BYTES,
        'warp_record_bytes': WARP_RECORD_BYTES,
        'header_smid_encoding': 'smid16_warpid16' if pack_entry_warpid else 'smid32',
        'capacity_per_warp': capacity if sites else 0,
        'overflow_mode': overflow_mode,
        'warp_slab_bytes': slab_bytes,
        'site_id_bits': SITE_ID_BITS,
        'relocated_branches': relocated_branches,
        'relocated_brx': len(brx_plans),
        'relocated_calls': relocated_calls,
        'entry_is_branch_target': entry_is_branch_target,
        'window_shifted_sites': window_shifted_sites,
        'init_instruction_count': len(init_words),
        'init_1d_cta': init_1d_cta,
        'init_coalesced_header_store': entry_gprs[2] % 2 == 0 and entry_gprs[3] == entry_gprs[2] + 1,
        'coalesced_record_sites': sum(1 for site_report in site_reports if site_report['coalesced_record']),
        'elided_zero_payload_sites': len(sites) if elide_zero_payload else 0,
        'cold_exit_stub_count': len(cold_stubs),
        'deduplicated_cold_exit_stubs': len(conditional_exit_stub_index) - len(cold_stubs),
        'sites': site_reports,
        'sass': instruction_table(rows, successors, original_listing, original.kernel, arch, holds=holds,
                                  constraints=constraints) if sites else None,
        **({'probe_barriers': dict(version=1, boundaries=boundaries)} if boundaries else {}),
        'exits': exit_reports,
    }
    if site_plan is not None:
        report.update({key: site_plan[key] for key in ('resolution_mode', 'warnings', 'range_audits')
                       if key in site_plan})
        if 'async_bindings' in site_plan:
            report['async_bindings'] = (dict(version=1, unknown=['Unreachable sites removed during splicing'])
                                        if skipped else site_plan['async_bindings'])
        planned = cast(Sequence[Mapping[str, object]], site_plan['sites'])
        kept = (entry for entry in planned if entry.get('name') not in skipped)
        for entry, emitted_site in zip(kept, site_reports, strict=True):
            emitted_site.update({key: entry[key] for key in ('auto_resolution', 'source_resolution') if key in entry})
        if skipped:
            audits = cast(Sequence[Mapping[str, object]], site_plan['range_audits'])
            report['range_audits'] = [audit for audit in audits if audit['name'] not in skipped]
            pcs = ', '.join(hex(pc) for pc in sorted(unavailable_pcs))
            warning = f'Skipped unreachable ranges {", ".join(sorted(skipped))} (no register budget at {pcs}).'
            report['warnings'] = [*cast(Sequence[str], site_plan.get('warnings', ())),
                                  warning if sites else warning + ' CTA lifetimes only.']
    if window_shifted_sites:
        audit_site_ranges(report, parse_source_rows(original_listing, original.kernel))
    static_cluster = original.required_cluster_dims()
    if static_cluster is not None:
        report['static_cluster'] = list(static_cluster)
    else:
        pass
    if original.has_explicit_cluster():
        report['explicit_cluster'] = True
    else:
        pass
    if probe_schedule == 'immediate':
        return output_bytes, report
    scheduled = []
    for first, second, writeback in pairs:
        entry_a = entry_map[record_pcs[first]] + record_offsets[first]
        entry_b = entry_map[record_pcs[second]] + record_offsets[second]
        # The second site is first at its PC. A later writeback PC has no site.
        scheduled.append(dict(site_ids=[first + 1, second + 1], clock_pcs=[entry_a + 16, entry_b + 16],
                              store_pcs=[entry_map[writeback] + 16 * insertion[writeback].index(store_words[i])
                                         for i in (first, second)]))
    report['probe_schedule'] = dict(version=1, requested=probe_schedule, pairs=scheduled, fallback=fallback)
    return output_bytes, report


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


def optimize_standalone(
    original: Path,
    sites: Path,
    output: Path,
    *,
    capacity: int = 64,
    extra_registers: int = 0,
    native_effects: bool | None = None,
    overflow_mode: str = 'stop',
    pack_entry_warpid: bool = False,
    probe_schedule: str = 'immediate',
) -> dict[str, object]:
    """Splice standalone SM-clock + guarded globaltimer-anchor recorder directly into U."""
    plan = json.loads(sites.read_text())
    kernel = str(plan['kernel'])
    plan_native = plan.get('native_effects', False)
    if type(plan_native) is not bool:
        raise ValueError('native_effects must be a boolean')
    auto_fallback = native_effects is None and not plan_native
    use_native_effects = plan_native if native_effects is None else native_effects
    standalone_sites: list[StandaloneSite] = []
    for entry in plan['sites']:
        name, phase = infer_phase_and_name(entry)
        raw_addend = entry.get('payload_addend')
        addend = int(raw_addend) if raw_addend is not None else 0
        # Old plans wrote zero for unbound sites as well as register bindings.
        has_literal = entry.get('has_payload', addend != 0) is True
        standalone_sites.append(StandaloneSite(
            original_pc=int(entry['original_pc']),
            meaning=str(entry['meaning']),
            name=name,
            phase=phase,
            payload_register=entry.get('payload_register'),
            payload_ur=entry.get('payload_ur'),
            payload_addend=addend if has_literal else None,
            preserve_predicate=entry.get('preserve_predicate'),
        ))
    original_bytes = original.read_bytes()
    original_image = Cubin.parse(original_bytes, kernel)
    disassembler = shutil.which('nvdisasm')
    if disassembler is None:
        raise FileNotFoundError('nvdisasm must be available on PATH')

    def _run_splice(native_mode: bool) -> tuple[bytes, dict[str, object]]:
        listing = life_listing(original, original_image) if native_mode else line_info_listing(original)
        return splice_standalone_sm_clock(
            original_image,
            listing,
            standalone_sites,
            site_plan=plan,
            capacity=capacity,
            extra_registers=extra_registers,
            native_effects=native_mode,
            # The CFG proof applies to the selected endpoints only.
            window_shift=0 if plan.get('resolution_mode') in ('auto_skeleton', 'auto_async') else DEFAULT_WINDOW_SHIFT,
            overflow_mode=overflow_mode,
            pack_entry_warpid=pack_entry_warpid,
            probe_schedule=probe_schedule,
        )

    used_native = use_native_effects
    try:
        candidate, report = _run_splice(use_native_effects)
    except UnsupportedStaticDecodeError:
        if not auto_fallback:
            raise
        used_native = True
        candidate, report = _run_splice(True)
    report['analysis_mode'] = 'native_effects' if used_native else 'standard'
    with tempfile.TemporaryDirectory(prefix='aiket-standalone-') as directory:
        candidate_path = Path(directory) / 'candidate.cubin'
        candidate_path.write_bytes(candidate)
        subprocess.run([disassembler, '--no-dataflow', str(candidate_path)],
                       stdout=subprocess.DEVNULL, check=True)
    output.write_bytes(candidate)
    output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
