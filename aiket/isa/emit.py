"""Verified SM90/SM120 128-bit instruction encoders for standalone AIKET probes.

Each encoder emits an observed CUDA 13.1/13.2 SM90a/SM120 instruction encoding
verified against nvcc/nvdisasm round-trips. Control words are applied through
common.Control. Bit ranges here are absolute within the little-endian word,
including those on the high half. [15:12] is the guard, [11:0] the opcode.
"""
from __future__ import annotations

from . import sm90, sm120
from .arch import ArchSpec, arch_spec
from .common import Control, relocate_branch
from .opcodes import BRA_OPCODE

SR_VIRTID = 0x03
SR_TID_X = 0x21
SR_TID_Y = 0x22
SR_TID_Z = 0x23
SR_CTAID_X = 0x25
SR_CTAID_Y = 0x26
SR_CTAID_Z = 0x27
SR_VIRTUALSMID = 0x43


def check_gpr(reg: int, *, allow_rz: bool = False, even: bool = False, align: int = 1) -> None:
    limit = 255 if allow_rz else 254
    if not 0 <= reg <= limit:
        raise ValueError(f'GPR index out of range: R{reg}')
    effective_align = max(align, 2 if even else 1)
    if effective_align > 1 and reg < 255:
        if reg % effective_align != 0:
            label = '64-bit GPR pair must be even-aligned' if effective_align == 2 else f'{effective_align * 32}-bit GPR tuple must be {effective_align}-aligned'
            raise ValueError(f'{label}: R{reg}')
        if reg + effective_align - 1 > 254:
            raise ValueError(f'{effective_align * 32}-bit GPR tuple exceeds R254: R{reg}')


def check_ur(reg: int, spec: ArchSpec, *, even: bool = False) -> None:
    if not 0 <= reg <= spec.max_encodable_ur:
        raise ValueError(f'SM{spec.arch} UR index out of range: UR{reg}')
    if even and reg % 2 != 0:
        raise ValueError(f'SM{spec.arch} 64-bit UR pair must be even-aligned: UR{reg}')


def check_pred(pred: int, *, allow_pt: bool = False) -> None:
    limit = 7 if allow_pt else 6
    if not 0 <= pred <= limit:
        raise ValueError(f'Predicate index out of range: P{pred}')


def encode_uldc_u32(ur_dst: int, c0_offset: int, control: Control, *, arch: int = 90) -> int:
    """Encode `ULDC` (SM90) or `LDCU` (SM120) `URd, c[0x0][c0_offset]`."""
    spec = arch_spec(arch)
    check_ur(ur_dst, spec)
    if c0_offset < 0 or c0_offset % 4 != 0 or c0_offset >= 0x10000:
        raise ValueError(f'Unsupported c[0x0] offset for uniform cbank load: {c0_offset:#x}')
    load = sm120.ldcu if spec.use_ldcu else sm90.uldc
    return control.apply(load(ur_dst, c0_offset))


def encode_uldc_u64(ur_dst_pair: int, c0_offset: int, control: Control, *, arch: int = 90) -> int:
    """Encode `ULDC.64` (SM90) or `LDCU.64` (SM120) `URd, c[0x0][c0_offset]`."""
    spec = arch_spec(arch)
    check_ur(ur_dst_pair, spec, even=True)
    if c0_offset < 0 or c0_offset % 8 != 0 or c0_offset >= 0x10000:
        raise ValueError(f'Unsupported c[0x0] offset for 64-bit uniform cbank load: {c0_offset:#x}')
    load = sm120.ldcu if spec.use_ldcu else sm90.uldc
    return control.apply(load(ur_dst_pair, c0_offset) | (1 << 73))  # [75:73] 101 selects a 64-bit pair.


def encode_s2r(r_dst: int, sr_id: int, control: Control) -> int:
    """Encode `S2R Rd, SR_*`."""
    check_gpr(r_dst)
    if sr_id not in {SR_VIRTID, SR_TID_X, SR_TID_Y, SR_TID_Z, SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z, SR_VIRTUALSMID}:
        raise ValueError(f'Unsupported special register id: {sr_id:#x}')
    lo = (r_dst << 16) | 0x7919  # [23:16] Destination GPR.
    hi = sr_id << 8              # [79:72] Special register selector.
    return control.apply((hi << 64) | lo)


def encode_cs2r_clock32(r_dst: int, control: Control) -> int:
    """Encode `CS2R.32 Rd, SR_CLOCKLO`."""
    check_gpr(r_dst)
    lo = (r_dst << 16) | 0x7805  # [23:16] Destination GPR.
    hi = 0x0000000000005000      # [79:72] SR_CLOCKLO, [80] 32-bit read.
    return control.apply((hi << 64) | lo)


def encode_cs2r_globaltimer64(r_dst_pair: int, control: Control) -> int:
    """Encode `CS2R Rd, SR_GLOBALTIMERLO` (64-bit into even pair Rd:Rd+1)."""
    check_gpr(r_dst_pair, even=True)
    lo = (r_dst_pair << 16) | 0x7805  # [23:16] Destination pair base.
    hi = 0x0000000000015200           # [79:72] SR_GLOBALTIMERLO, [80] 64-bit read.
    return control.apply((hi << 64) | lo)


def encode_imad_ru(r_dst: int, r_a: int, ur_b: int, r_c: int, control: Control, *, arch: int = 90) -> int:
    """Encode `IMAD Rd, Ra, URb, Rc`."""
    check_gpr(r_dst)
    check_gpr(r_a, allow_rz=True)
    check_ur(ur_b, arch_spec(arch))
    check_gpr(r_c, allow_rz=True)
    lo = (ur_b << 32) | (r_a << 24) | (r_dst << 16) | 0x7C24  # [39:32] URb, [31:24] Ra, [23:16] Rd.
    hi = 0x000000000F8E0200 | r_c                              # [71:64] Rc.
    return control.apply((hi << 64) | lo)


def encode_shf_r_u32_hi(r_dst: int, r_src: int, shift: int, control: Control) -> int:
    """Encode `SHF.R.U32.HI Rd, RZ, shift, Rsrc`."""
    check_gpr(r_dst)
    check_gpr(r_src, allow_rz=True)
    if not 0 <= shift <= 31:
        raise ValueError(f'Unsupported SHF shift amount: {shift}')
    lo = (shift << 32) | (255 << 24) | (r_dst << 16) | 0x7819  # Shift immediate, [31:24] RZ, [23:16] Rd.
    hi = 0x0000000000011600 | r_src                             # [71:64] Upper source.
    return control.apply((hi << 64) | lo)


def encode_r2ur(ur_dst: int, r_src: int, control: Control, *, arch: int = 90) -> int:
    """Encode `R2UR URd, Rsrc`."""
    check_ur(ur_dst, arch_spec(arch))
    check_gpr(r_src)
    lo = (r_src << 24) | (ur_dst << 16) | 0x72CA  # [31:24] GPR input, [23:16] uniform destination.
    hi = 0x00000000000E0000
    return control.apply((hi << 64) | lo)


def encode_uimad_wide_u32_imm(ur_dst_pair: int, ur_a: int, imm32: int, ur_c_pair: int,
                              control: Control, *, arch: int = 90) -> int:
    """Encode `UIMAD.WIDE.U32 URd, URa, imm32, URc`."""
    spec = arch_spec(arch)
    check_ur(ur_dst_pair, spec, even=True)
    check_ur(ur_a, spec)
    check_ur(ur_c_pair, spec, even=True)
    lo = ((imm32 & 0xFFFFFFFF) << 32) | (ur_a << 24) | (ur_dst_pair << 16) | 0x78A5  # [63:32] Multiplier.
    hi = 0x000000000F8E0000 | ur_c_pair                                             # [71:64] Addend pair.
    return control.apply((hi << 64) | lo)


def encode_uiadd3_64_imm(
    ur_dst_pair: int,
    ur_src_pair: int,
    imm32: int,
    control: Control,
    *,
    up_guard: int = 7,
    negated: bool = False,
    arch: int = 90,
) -> int:
    """Encode `[@[!]UP] UIADD3.64 URd, URs, imm32, URZ`."""
    spec = arch_spec(arch)
    check_ur(ur_dst_pair, spec, even=True)
    check_ur(ur_src_pair, spec, even=True)
    check_pred(up_guard, allow_pt=True)
    guard_field = up_guard | (8 if negated and up_guard < 7 else 0)
    urz = spec.urz_encoding
    lo = (((imm32 & 0xFFFFFFFF) << 32)  # [63:32] Cursor increment.
          | (ur_src_pair << 24)         # [31:24] Source pair base.
          | (ur_dst_pair << 16)         # [23:16] Destination pair base.
          | (guard_field << 12)         # [15:12] Uniform predicate and negation.
          | 0x897)                      # [11:0]  UIADD3.64 immediate form.
    hi = 0x000000000FFFE000 | urz       # [71:64] Third input, architecture-specific URZ.
    return control.apply((hi << 64) | lo)


def encode_uiadd3_sub_ur(ur_dst: int, ur_a: int, ur_b: int, control: Control, *, arch: int = 90) -> int:
    """Encode `UIADD3 URd, URa, -URb, URZ` (32-bit uniform subtraction)."""
    spec = arch_spec(arch)
    check_ur(ur_dst, spec)
    check_ur(ur_a, spec)
    check_ur(ur_b, spec)
    urz = spec.urz_encoding
    lo = (1 << 63) | (ur_b << 32) | (ur_a << 24) | (ur_dst << 16) | 0x7290  # [63] Negate URb.
    hi = 0x000000000FFFE000 | urz
    return control.apply((hi << 64) | lo)


def encode_uisetp_ge_u32_imm(up_dst: int, ur_src: int, imm32: int, control: Control, *, arch: int = 90) -> int:
    """Encode `UISETP.GE.U32.AND UPd, UPT, URs, imm32, UPT`."""
    check_pred(up_dst)
    check_ur(ur_src, arch_spec(arch))
    lo = ((imm32 & 0xFFFFFFFF) << 32) | (ur_src << 24) | 0x788C
    hi = 0x000000000BF06070 | (up_dst << 17)  # [83:81] Uniform predicate destination.
    return control.apply((hi << 64) | lo)


def encode_mov_r_ur(r_dst: int, ur_src: int, control: Control, *, arch: int = 90) -> int:
    """Encode `MOV Rd, URs` (uniform register to GPR copy)."""
    check_gpr(r_dst)
    check_ur(ur_src, arch_spec(arch))
    lo = (ur_src << 32) | (r_dst << 16) | 0x7C02  # [39:32] Uniform input, [23:16] GPR destination.
    hi = 0x0000000008000F00
    return control.apply((hi << 64) | lo)


def encode_elect(pred_dst: int, control: Control, *, arch: int = 90) -> int:
    """Encode `ELECT Pd, URZ, ~URZ` (SM90) or `ELECT Pd, URZ, PT` (SM120)."""
    check_pred(pred_dst)
    base = sm120.ELECT_BASE if arch_spec(arch).elect_uses_sm120_encoding else sm90.ELECT_BASE
    return control.apply(base | (pred_dst << 81))  # [83:81] Destination predicate.


def encode_lea_imm(
    r_dst: int,
    r_src: int,
    imm32: int,
    shift: int,
    control: Control,
    *,
    pred_guard: int = 7,
    negated: bool = False,
) -> int:
    """Encode `[@[!]P] LEA Rd, Rsrc, imm32, shift` -> `(Rsrc << shift) + imm32`."""
    check_gpr(r_dst)
    check_gpr(r_src, allow_rz=True)
    check_pred(pred_guard, allow_pt=True)
    if not 0 <= shift <= 31:
        raise ValueError(f'Unsupported LEA shift amount: {shift}')
    guard_field = pred_guard | (8 if negated and pred_guard < 7 else 0)
    lo = ((imm32 & 0xFFFFFFFF) << 32) | (r_src << 24) | (r_dst << 16) | (guard_field << 12) | 0x811
    hi = 0x00000000078E00FF | (shift << 11)  # [79:75] Left shift applied before adding imm32.
    return control.apply((hi << 64) | lo)


def encode_lea_rr(r_dst: int, r_a: int, r_b: int, shift: int, control: Control) -> int:
    """Encode `LEA Rd, Ra, Rb, shift` -> `(Ra << shift) + Rb` (verified SM90)."""
    check_gpr(r_dst)
    check_gpr(r_a, allow_rz=True)
    check_gpr(r_b, allow_rz=True)
    if not 0 <= shift <= 31:
        raise ValueError(f'Unsupported LEA shift amount: {shift}')
    lo = (r_b << 32) | (r_a << 24) | (r_dst << 16) | 0x7211
    hi = 0x00000000078E00FF | (shift << 11)  # [79:75] Left shift applied before adding Rb.
    return control.apply((hi << 64) | lo)


def encode_lop3_and_imm(
    r_dst: int,
    r_src: int,
    imm32: int,
    control: Control,
    *,
    pred_guard: int = 7,
    negated: bool = False,
) -> int:
    """Encode `[@[!]P] LOP3.LUT Rd, Rsrc, imm32, RZ, 0xC0, !PT` -> `Rsrc & imm32`."""
    check_gpr(r_dst)
    check_gpr(r_src, allow_rz=True)
    check_pred(pred_guard, allow_pt=True)
    guard_field = pred_guard | (8 if negated and pred_guard < 7 else 0)
    lo = ((imm32 & 0xFFFFFFFF) << 32) | (r_src << 24) | (r_dst << 16) | (guard_field << 12) | 0x812
    hi = 0x00000000078EC0FF
    return control.apply((hi << 64) | lo)


_STG_WIDTH_HI = {32: 0x08100900, 64: 0x08100B00, 128: 0x08100D00}


def encode_stg_ur(r_val: int, ur_base_pair: int, offset: int, pred_guard: int,
                  width_bits: int, control: Control, *, arch: int = 90) -> int:
    """Encode `@P STG.E[.64|.128] [RZ.U32+URbase+offset], Rval`."""
    if width_bits not in _STG_WIDTH_HI:
        raise ValueError(f'Unsupported STG width_bits: {width_bits}')
    check_gpr(r_val, allow_rz=True, align=width_bits // 32)
    check_ur(ur_base_pair, arch_spec(arch), even=True)
    check_pred(pred_guard, allow_pt=True)
    if not -(1 << 23) <= offset < (1 << 23):
        raise ValueError(f'STG signed 24-bit offset out of range: {offset}')
    lo = (((offset & 0xFFFFFF) << 40)  # [63:40] Signed byte displacement.
          | (r_val << 32)              # [39:32] Store data, single GPR, pair, or 4-aligned quad base.
          | (255 << 24)                # [31:24] Zero per-lane offset (RZ).
          | (pred_guard << 12)         # [15:12] Elected lane predicate.
          | 0x986)                     # [11:0]  STG.E.
    hi = _STG_WIDTH_HI[width_bits] | ur_base_pair  # [75:73] sz (4/5/6), [72] .E, [71:64] Address UR pair.
    return control.apply((hi << 64) | lo)


def encode_sel_save_pred(r_dst: int, pred_src: int, control: Control) -> int:
    """Encode `SEL Rd, RZ, 0x1, !Psrc` (stores 1 if Psrc else 0)."""
    check_gpr(r_dst)
    check_pred(pred_src)
    lo = (1 << 32) | (255 << 24) | (r_dst << 16) | 0x7807
    hi = (pred_src | 8) << 23  # [90:87] Negated input predicate.
    return control.apply((hi << 64) | lo)


def encode_iadd3_sub_acc(r_dst: int, r_neg_a: int, r_b: int, r_c: int, control: Control) -> int:
    """Encode `IADD3 Rd, -Ra, Rb, Rc` -> `Rb + Rc - Ra` (verified SM90/SM120)."""
    check_gpr(r_dst)
    check_gpr(r_neg_a, allow_rz=True)
    check_gpr(r_b, allow_rz=True)
    check_gpr(r_c, allow_rz=True)
    lo = (r_b << 32) | (r_neg_a << 24) | (r_dst << 16) | 0x7210
    hi = 0x0000000007FFE100 | r_c  # [72]=1 negates Ra.
    return control.apply((hi << 64) | lo)


def encode_isetp_pred_from_gpr(
    pred_dst: int,
    r_src: int,
    control: Control,
    *,
    pred_and: int = 7,
) -> int:
    """Encode `ISETP.NE.AND Pd, PT, Rsrc, RZ, Pand` (sets Pd from `(Rsrc != 0) && Pand`, verified SM90/SM120)."""
    check_pred(pred_dst)
    check_gpr(r_src)
    check_pred(pred_and, allow_pt=True)
    lo = (255 << 32) | (r_src << 24) | 0x720C
    hi = 0x0000000000705270 | (pred_and << 23) | (pred_dst << 17)  # [89:87] Pand, [83:81] Pd.
    return control.apply((hi << 64) | lo)


def encode_isetp_ge_u32_imm(pred_dst: int, r_src: int, imm32: int, control: Control) -> int:
    """Encode `ISETP.GE.U32.AND Pd, PT, Rsrc, imm32, PT` (verified SM90/SM120)."""
    check_pred(pred_dst)
    check_gpr(r_src)
    lo = ((imm32 & 0xFFFFFFFF) << 32) | (r_src << 24) | 0x780C
    hi = 0x0000000003F06070 | (pred_dst << 17)  # [83:81] Predicate destination.
    return control.apply((hi << 64) | lo)


def encode_bra(pred_guard: int, negated: bool, pc: int, target_pc: int, control: Control) -> int:
    """Encode `[@[!]P] BRA target_pc`."""
    check_pred(pred_guard, allow_pt=True)
    guard_field = pred_guard | (8 if negated and pred_guard < 7 else 0)
    base = (0x0000000003800000 << 64) | (guard_field << 12) | BRA_OPCODE
    return control.apply(relocate_branch(base, pc, pc, target_pc))


def encode_exit(pred_guard: int, negated: bool, control: Control) -> int:
    """Encode `[@[!]P] EXIT`."""
    check_pred(pred_guard, allow_pt=True)
    guard_field = pred_guard | (8 if negated and pred_guard < 7 else 0)
    word = (0x0000000003800000 << 64) | (guard_field << 12) | 0x94D
    return control.apply(word)
