"""Verified SM90/SM120 128-bit instruction encoders for standalone AIKET probes.

Each encoder emits an observed CUDA 13.1/13.2 SM90a/SM120 instruction encoding
verified against nvcc/nvdisasm round-trips. Control words are applied through
sm90.Control (OPEX bits 105..125 are identical across SM90 and SM120).
"""
from __future__ import annotations

from .arch import ArchSpec, arch_spec
from .sm90 import Control, relocate_branch

SR_VIRTID = 0x03
SR_TID_X = 0x21
SR_TID_Y = 0x22
SR_TID_Z = 0x23
SR_CTAID_X = 0x25
SR_CTAID_Y = 0x26
SR_CTAID_Z = 0x27
SR_VIRTUALSMID = 0x43


def check_gpr(reg: int, *, allow_rz: bool = False, even: bool = False) -> None:
    limit = 255 if allow_rz else 254
    if not 0 <= reg <= limit:
        raise ValueError(f'GPR index out of range: R{reg}')
    if even and reg < 255 and reg % 2 != 0:
        raise ValueError(f'64-bit GPR pair must be even-aligned: R{reg}')
    else:
        pass


def check_ur(reg: int, spec: ArchSpec, *, even: bool = False) -> None:
    if not 0 <= reg <= spec.max_encodable_ur:
        raise ValueError(f'SM{spec.arch} UR index out of range: UR{reg}')
    if even and reg % 2 != 0:
        raise ValueError(f'SM{spec.arch} 64-bit UR pair must be even-aligned: UR{reg}')
    else:
        pass


def check_pred(pred: int, *, allow_pt: bool = False) -> None:
    limit = 7 if allow_pt else 6
    if not 0 <= pred <= limit:
        raise ValueError(f'Predicate index out of range: P{pred}')
    else:
        pass


def encode_uldc_u32(ur_dst: int, c0_offset: int, control: Control, *, arch: int = 90) -> int:
    """Encode `ULDC` (SM90) or `LDCU` (SM120) `URd, c[0x0][c0_offset]`."""
    spec = arch_spec(arch)
    check_ur(ur_dst, spec)
    if c0_offset < 0 or c0_offset % 4 != 0 or c0_offset >= 0x10000:
        raise ValueError(f'Unsupported c[0x0] offset for uniform cbank load: {c0_offset:#x}')
    if spec.use_ldcu:
        lo = ((c0_offset >> 2) << 39) | (0xFF << 24) | (ur_dst << 16) | 0x77AC
        hi = 0x0000000008000800
    else:
        lo = ((c0_offset >> 2) << 40) | (ur_dst << 16) | 0x7AB9
        hi = 0x0000000000000800
    return control.apply((hi << 64) | lo)


def encode_uldc_u64(ur_dst_pair: int, c0_offset: int, control: Control, *, arch: int = 90) -> int:
    """Encode `ULDC.64` (SM90) or `LDCU.64` (SM120) `URd, c[0x0][c0_offset]`."""
    spec = arch_spec(arch)
    check_ur(ur_dst_pair, spec, even=True)
    if c0_offset < 0 or c0_offset % 8 != 0 or c0_offset >= 0x10000:
        raise ValueError(f'Unsupported c[0x0] offset for 64-bit uniform cbank load: {c0_offset:#x}')
    if spec.use_ldcu:
        lo = ((c0_offset >> 2) << 39) | (0xFF << 24) | (ur_dst_pair << 16) | 0x77AC
        hi = 0x0000000008000A00
    else:
        lo = ((c0_offset >> 2) << 40) | (ur_dst_pair << 16) | 0x7AB9
        hi = 0x0000000000000A00
    return control.apply((hi << 64) | lo)


def encode_s2r(r_dst: int, sr_id: int, control: Control) -> int:
    """Encode `S2R Rd, SR_*`."""
    check_gpr(r_dst)
    if sr_id not in {SR_VIRTID, SR_TID_X, SR_TID_Y, SR_TID_Z, SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z, SR_VIRTUALSMID}:
        raise ValueError(f'Unsupported SM90 special register id: {sr_id:#x}')
    lo = (r_dst << 16) | 0x7919
    hi = sr_id << 8
    return control.apply((hi << 64) | lo)


def encode_cs2r_clock32(r_dst: int, control: Control) -> int:
    """Encode `CS2R.32 Rd, SR_CLOCKLO`."""
    check_gpr(r_dst)
    lo = (r_dst << 16) | 0x7805
    hi = 0x0000000000005000
    return control.apply((hi << 64) | lo)


def encode_cs2r_globaltimer64(r_dst_pair: int, control: Control) -> int:
    """Encode `CS2R Rd, SR_GLOBALTIMERLO` (64-bit into even pair Rd:Rd+1)."""
    check_gpr(r_dst_pair, even=True)
    lo = (r_dst_pair << 16) | 0x7805
    hi = 0x0000000000015200
    return control.apply((hi << 64) | lo)


def encode_imad_ru(r_dst: int, r_a: int, ur_b: int, r_c: int, control: Control, *, arch: int = 90) -> int:
    """Encode `IMAD Rd, Ra, URb, Rc`."""
    check_gpr(r_dst)
    check_gpr(r_a, allow_rz=True)
    check_ur(ur_b, arch_spec(arch))
    check_gpr(r_c, allow_rz=True)
    lo = (ur_b << 32) | (r_a << 24) | (r_dst << 16) | 0x7C24
    hi = 0x000000000F8E0200 | r_c
    return control.apply((hi << 64) | lo)


def encode_shf_r_u32_hi(r_dst: int, r_src: int, shift: int, control: Control) -> int:
    """Encode `SHF.R.U32.HI Rd, RZ, shift, Rsrc`."""
    check_gpr(r_dst)
    check_gpr(r_src, allow_rz=True)
    if not 0 <= shift <= 31:
        raise ValueError(f'Unsupported SHF shift amount: {shift}')
    lo = (shift << 32) | (255 << 24) | (r_dst << 16) | 0x7819
    hi = 0x0000000000011600 | r_src
    return control.apply((hi << 64) | lo)


def encode_r2ur(ur_dst: int, r_src: int, control: Control, *, arch: int = 90) -> int:
    """Encode `R2UR URd, Rsrc`."""
    check_ur(ur_dst, arch_spec(arch))
    check_gpr(r_src)
    lo = (r_src << 24) | (ur_dst << 16) | 0x72CA
    hi = 0x00000000000E0000
    return control.apply((hi << 64) | lo)


def encode_uimad_wide_u32_imm(ur_dst_pair: int, ur_a: int, imm32: int, ur_c_pair: int,
                              control: Control, *, arch: int = 90) -> int:
    """Encode `UIMAD.WIDE.U32 URd, URa, imm32, URc`."""
    spec = arch_spec(arch)
    check_ur(ur_dst_pair, spec, even=True)
    check_ur(ur_a, spec)
    check_ur(ur_c_pair, spec, even=True)
    lo = ((imm32 & 0xFFFFFFFF) << 32) | (ur_a << 24) | (ur_dst_pair << 16) | 0x78A5
    hi = 0x000000000F8E0000 | ur_c_pair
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
    lo = ((imm32 & 0xFFFFFFFF) << 32) | (ur_src_pair << 24) | (ur_dst_pair << 16) | (guard_field << 12) | 0x897
    hi = 0x000000000FFFE000 | urz
    return control.apply((hi << 64) | lo)


def encode_uiadd3_sub_ur(ur_dst: int, ur_a: int, ur_b: int, control: Control, *, arch: int = 90) -> int:
    """Encode `UIADD3 URd, URa, -URb, URZ` (32-bit uniform subtraction)."""
    spec = arch_spec(arch)
    check_ur(ur_dst, spec)
    check_ur(ur_a, spec)
    check_ur(ur_b, spec)
    urz = spec.urz_encoding
    lo = (1 << 63) | (ur_b << 32) | (ur_a << 24) | (ur_dst << 16) | 0x7290
    hi = 0x000000000FFFE000 | urz
    return control.apply((hi << 64) | lo)


def encode_uisetp_ge_u32_imm(up_dst: int, ur_src: int, imm32: int, control: Control, *, arch: int = 90) -> int:
    """Encode `UISETP.GE.U32.AND UPd, UPT, URs, imm32, UPT`."""
    check_pred(up_dst)
    check_ur(ur_src, arch_spec(arch))
    lo = ((imm32 & 0xFFFFFFFF) << 32) | (ur_src << 24) | 0x788C
    hi = 0x000000000BF06070 | (up_dst << 17)
    return control.apply((hi << 64) | lo)


def encode_mov_r_ur(r_dst: int, ur_src: int, control: Control, *, arch: int = 90) -> int:
    """Encode `MOV Rd, URs` (uniform register to GPR copy)."""
    check_gpr(r_dst)
    check_ur(ur_src, arch_spec(arch))
    lo = (ur_src << 32) | (r_dst << 16) | 0x7C02
    hi = 0x0000000008000F00
    return control.apply((hi << 64) | lo)


def encode_elect(pred_dst: int, control: Control, *, arch: int = 90) -> int:
    """Encode `ELECT Pd, URZ, ~URZ` (SM90) or `ELECT Pd, URZ, PT` (SM120)."""
    check_pred(pred_dst)
    if arch_spec(arch).elect_uses_sm120_encoding:
        lo = 0x0000000000FF782F
        hi = 0x0000000003800000 | (pred_dst << 17)
    else:
        lo = 0x000000003F3F782F
        hi = 0x0000000008000100 | (pred_dst << 17)
    return control.apply((hi << 64) | lo)


def encode_lea_imm(r_dst: int, r_src: int, imm32: int, shift: int, control: Control) -> int:
    """Encode `LEA Rd, Rsrc, imm32, shift` -> `(Rsrc << shift) + imm32`."""
    check_gpr(r_dst)
    check_gpr(r_src, allow_rz=True)
    if not 0 <= shift <= 31:
        raise ValueError(f'Unsupported LEA shift amount: {shift}')
    lo = ((imm32 & 0xFFFFFFFF) << 32) | (r_src << 24) | (r_dst << 16) | 0x7811
    hi = 0x00000000078E00FF | (shift << 11)
    return control.apply((hi << 64) | lo)


def encode_lea_rr(r_dst: int, r_a: int, r_b: int, shift: int, control: Control) -> int:
    """Encode `LEA Rd, Ra, Rb, shift` -> `(Ra << shift) + Rb` (verified SM90)."""
    check_gpr(r_dst)
    check_gpr(r_a, allow_rz=True)
    check_gpr(r_b, allow_rz=True)
    if not 0 <= shift <= 31:
        raise ValueError(f'Unsupported LEA shift amount: {shift}')
    lo = (r_b << 32) | (r_a << 24) | (r_dst << 16) | 0x7211
    hi = 0x00000000078E00FF | (shift << 11)
    return control.apply((hi << 64) | lo)


def encode_lop3_and_imm(r_dst: int, r_src: int, imm32: int, control: Control) -> int:
    """Encode `LOP3.LUT Rd, Rsrc, imm32, RZ, 0xC0, !PT` -> `Rsrc & imm32` (verified SM90)."""
    check_gpr(r_dst)
    check_gpr(r_src, allow_rz=True)
    lo = ((imm32 & 0xFFFFFFFF) << 32) | (r_src << 24) | (r_dst << 16) | 0x7812
    hi = 0x00000000078EC0FF
    return control.apply((hi << 64) | lo)


def encode_stg_ur(r_val: int, ur_base_pair: int, offset: int, pred_guard: int,
                  width_bits: int, control: Control, *, arch: int = 90) -> int:
    """Encode `@P STG.E[.64] [RZ.U32+URbase+offset], Rval`."""
    check_gpr(r_val, allow_rz=True, even=(width_bits == 64))
    check_ur(ur_base_pair, arch_spec(arch), even=True)
    check_pred(pred_guard, allow_pt=True)
    if width_bits not in (32, 64):
        raise ValueError(f'Unsupported STG width_bits: {width_bits}')
    if not -(1 << 23) <= offset < (1 << 23):
        raise ValueError(f'STG signed 24-bit offset out of range: {offset}')
    lo = ((offset & 0xFFFFFF) << 40) | (r_val << 32) | (255 << 24) | (pred_guard << 12) | 0x986
    hi = (0x08100B00 if width_bits == 64 else 0x08100900) | ur_base_pair
    return control.apply((hi << 64) | lo)


def encode_sel_save_pred(r_dst: int, pred_src: int, control: Control) -> int:
    """Encode `SEL Rd, RZ, 0x1, !Psrc` (stores 1 if Psrc else 0)."""
    check_gpr(r_dst)
    check_pred(pred_src)
    lo = (1 << 32) | (255 << 24) | (r_dst << 16) | 0x7807
    hi = (pred_src | 8) << 23
    return control.apply((hi << 64) | lo)


def encode_isetp_restore_pred(pred_dst: int, r_src: int, control: Control) -> int:
    """Encode `ISETP.NE.AND Pd, PT, Rsrc, RZ, PT` (restores Pd from Rsrc != 0)."""
    check_pred(pred_dst)
    check_gpr(r_src)
    lo = (255 << 32) | (r_src << 24) | 0x720C
    hi = 0x0000000003F05270 | (pred_dst << 17)
    return control.apply((hi << 64) | lo)


def encode_bra(pred_guard: int, negated: bool, pc: int, target_pc: int, control: Control) -> int:
    """Encode `[@[!]P] BRA target_pc`."""
    check_pred(pred_guard, allow_pt=True)
    guard_field = pred_guard | (8 if negated and pred_guard < 7 else 0)
    base = (0x0000000003800000 << 64) | (guard_field << 12) | 0x947
    return control.apply(relocate_branch(base, pc, pc, target_pc))


def encode_exit(pred_guard: int, negated: bool, control: Control) -> int:
    """Encode `[@[!]P] EXIT`."""
    check_pred(pred_guard, allow_pt=True)
    guard_field = pred_guard | (8 if negated and pred_guard < 7 else 0)
    word = (0x0000000003800000 << 64) | (guard_field << 12) | 0x94D
    return control.apply(word)
