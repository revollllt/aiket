from __future__ import annotations

import unittest

from aiket.isa import Control, branch_target
from aiket.isa.emit import (
    SR_CTAID_Z, SR_VIRTUALSMID, encode_bra, encode_cs2r_clock32, encode_cs2r_globaltimer64, encode_elect,
    encode_exit, encode_imad_ru, encode_isetp_ge_u32_imm, encode_isetp_pred_from_gpr, encode_lea_imm,
    encode_lop3_and_imm, encode_mov_r_ur, encode_r2ur, encode_s2r, encode_sel_save_pred, encode_shf_r_u32_hi,
    encode_stg_ur, encode_uiadd3_64_imm, encode_uiadd3_sub_ur, encode_uimad_wide_u32_imm, encode_uisetp_ge_u32_imm,
    encode_uldc_u32, encode_uldc_u64,
)


class EncodingTests(unittest.TestCase):
    def test_sm90_encodings_match_observed_nvcc_words(self) -> None:
        """CUDA 13.1 SM90a words. The BRA reference covers the low 16 bits."""
        issue = Control(stall=1, yield_flag=False)
        s2r = Control(stall=1, yield_flag=False, write_barrier=0, read_barrier=1)
        stall6 = Control(stall=6, yield_flag=False)
        # Dimensions and warp indexing
        self.assertEqual(encode_uldc_u32(62, 0x10, issue), 0x000FE2000000080000000400003E7AB9)
        self.assertEqual(encode_uldc_u64(54, 0x780, issue), 0x000FE20000000A000001E00000367AB9)
        self.assertEqual(encode_s2r(45, SR_VIRTUALSMID, s2r), 0x000222000000430000000000002D7919)
        self.assertEqual(encode_s2r(212, SR_CTAID_Z, s2r), 0x00022200000027000000000000D47919)
        multiply = Control(stall=1, yield_flag=False, wait_mask=5)
        self.assertEqual(encode_imad_ru(27, 212, 62, 236, multiply), 0x005FE2000F8E02EC0000003ED41B7C24)
        self.assertEqual(encode_shf_r_u32_hi(40, 39, 5, stall6), 0x000FEC000001162700000005FF287819)
        self.assertEqual(encode_r2ur(56, 40, issue), 0x000FE200000E000000000000283872CA)
        self.assertEqual(encode_uimad_wide_u32_imm(2, 56, 0x240, 54, issue), 0x000FE2000F8E003600000240380278A5)
        advance = Control(stall=7, yield_flag=False)
        self.assertEqual(encode_uiadd3_64_imm(0, 2, 0x28, advance), 0x000FEE000FFFE03F0000002802007897)

        # Lane election, clocks and stores
        self.assertEqual(encode_elect(3, issue), 0x000FE20008060100000000003F3F782F)
        timer = Control(stall=2, yield_flag=False)
        self.assertEqual(encode_cs2r_globaltimer64(42, timer), 0x000FE4000001520000000000002A7805)
        self.assertEqual(encode_cs2r_clock32(44, issue), 0x000FE2000000500000000000002C7805)
        self.assertEqual(encode_lea_imm(8, 8, 0x15, 6, issue), 0x000FE200078E30FF0000001508087811)
        store64 = Control(stall=1, yield_flag=False, read_barrier=1)
        store32 = Control(stall=1, yield_flag=False, read_barrier=2)
        store128 = Control(stall=4, yield_flag=False, read_barrier=1)
        self.assertEqual(encode_stg_ur(42, 2, 0, 3, 64, store64), 0x0003E20008100B020000002AFF003986)
        self.assertEqual(encode_stg_ur(222, 0, 4, 4, 32, store32), 0x0005E20008100900000004DEFF004986)
        self.assertEqual(encode_stg_ur(40, 2, 0, 3, 128, store128), 0x0003E80008100D0200000028FF003986)
        self.assertEqual(encode_stg_ur(40, 2, 0, 3, 128, store128, arch=120), 0x0003E80008100D0200000028FF003986)
        for bad_reg in (1, 2, 3, 252):
            with self.assertRaises(ValueError):
                encode_stg_ur(bad_reg, 2, 0, 3, 128, store128)

        # Predicate save at 0x02a40, restore at 0x000a0, exit at 0x00590
        save = Control(stall=4, yield_flag=True)
        restore = Control(stall=1, yield_flag=False, wait_mask=2)
        self.assertEqual(encode_sel_save_pred(11, 3, save), 0x000FC8000580000000000001FF0B7807)
        self.assertEqual(encode_isetp_pred_from_gpr(1, 0, restore), 0x002FE20003F25270000000FF0000720C)
        exit_ctrl = Control(stall=5, yield_flag=False)
        self.assertEqual(encode_exit(0, False, exit_ctrl), 0x000FEA0003800000000000000000094D)
        branch = encode_bra(0, False, 0xF40, 0x1120, stall6)
        self.assertEqual(branch & 0xFFFF, 0x0947)
        self.assertEqual(branch_target(branch, 0xF40), 0x1120)

    def test_negated_bra_encoding(self) -> None:
        bra_neg = encode_bra(0, True, 0x100, 0x200, Control(stall=5, yield_flag=False))
        # Negated P0 sets guard nibble (bits 12..15) to 0x8.
        self.assertEqual((bra_neg >> 12) & 0xF, 0x8)
        bra_pos = encode_bra(0, False, 0x100, 0x200, Control(stall=5, yield_flag=False))
        self.assertEqual((bra_pos >> 12) & 0xF, 0x0)

    def test_control_apply_rejects_out_of_range_opex_fields(self) -> None:
        """Control.apply must reject out-of-range OPEX bitfields instead of spilling into neighbors."""

        for bad in (
            Control(stall=16, yield_flag=True),
            Control(stall=-1, yield_flag=True),
            Control(stall=1, yield_flag=True, write_barrier=8),
            Control(stall=1, yield_flag=True, read_barrier=8),
            Control(stall=1, yield_flag=True, wait_mask=64),
            Control(stall=1, yield_flag=True, reuse=16),
        ):
            with self.assertRaises(ValueError):
                bad.apply(0)

    def test_sm120_ldcu_elect_and_uniform_register_encodings(self) -> None:
        ctrl = Control(stall=2, yield_flag=False)
        # LDCU UR6, c[0x0][0x388] and LDCU.64 UR6, c[0x0][0x380] match CUDA 13.2 nvdisasm -b SM120.
        self.assertEqual(
            encode_uldc_u32(6, 0x388, ctrl, arch=120),
            ctrl.apply((0x0000000008000800 << 64) | 0x00007100FF0677AC),
        )
        self.assertEqual(
            encode_uldc_u64(6, 0x380, ctrl, arch=120),
            ctrl.apply((0x0000000008000A00 << 64) | 0x00007000FF0677AC),
        )
        # ELECT P3, URZ, PT uses SM120 URZ=0xFF and PT field.
        self.assertEqual(
            encode_elect(3, ctrl, arch=120),
            ctrl.apply(((0x0000000003800000 | (3 << 17)) << 64) | 0x0000000000FF782F),
        )
        # UIADD3.64 and UIADD3 sub encode URZ=0xFF instead of SM90 0x3F.
        self.assertEqual(
            encode_uiadd3_64_imm(0, 2, 0x20, ctrl, up_guard=4, arch=120),
            ctrl.apply((0x000000000FFFE0FF << 64) | (0x20 << 32) | (2 << 24) | (0 << 16) | (4 << 12) | 0x897),
        )
        self.assertEqual(
            encode_uiadd3_sub_ur(6, 0, 4, ctrl, arch=120),
            ctrl.apply((0x000000000FFFE0FF << 64) | (1 << 63) | (4 << 32) | (0 << 24) | (6 << 16) | 0x7290),
        )
        # SM120 permits high UR payload indices (>= 63) while SM90 rejects them.
        self.assertEqual(
            encode_mov_r_ur(5, 68, ctrl, arch=120),
            ctrl.apply((0x0000000008000F00 << 64) | (68 << 32) | (5 << 16) | 0x7C02),
        )
        with self.assertRaises(ValueError):
            encode_mov_r_ur(5, 68, ctrl, arch=90)

    def test_ring_cursor_instruction_words(self) -> None:
        ctrl = Control(stall=2, yield_flag=False)
        self.assertEqual(
            encode_uiadd3_sub_ur(10, 8, 6, ctrl),
            ctrl.apply((0x000000000FFFE03F << 64) | (1 << 63) | (6 << 32) | (8 << 24) | (10 << 16) | 0x7290),
        )
        self.assertEqual(
            encode_uisetp_ge_u32_imm(2, 10, 0x420, ctrl),
            ctrl.apply((0x000000000BF06070 << 64) | (2 << (64 + 17)) | (0x420 << 32) | (10 << 24) | 0x788C),
        )
        self.assertEqual(
            encode_uiadd3_64_imm(8, 6, 0x20, ctrl, up_guard=2),
            ctrl.apply((0x000000000FFFE03F << 64) | (0x20 << 32) | (6 << 24) | (8 << 16) | (2 << 12) | 0x897),
        )
        self.assertEqual(
            encode_mov_r_ur(5, 10, ctrl),
            ctrl.apply((0x0000000008000F00 << 64) | (10 << 32) | (5 << 16) | 0x7C02),
        )

    def test_compact_slab_instruction_words(self) -> None:
        """Observed CUDA 13.2 SM90a/SM120a words for compact 2-UR, 0-UP bounds checks."""
        ctrl = Control(stall=6, yield_flag=False)
        self.assertEqual(
            encode_isetp_ge_u32_imm(2, 4, 0x1FE0, Control(stall=13, yield_flag=True)),
            Control(stall=13, yield_flag=True).apply((0x0000000003F46070 << 64) | (0x1FE0 << 32) | (4 << 24) | 0x780C),
        )
        self.assertEqual(
            encode_lea_imm(4, 4, 8, 0, ctrl, pred_guard=2, negated=True),
            ctrl.apply((0x00000000078E00FF << 64) | (8 << 32) | (4 << 24) | (4 << 16) | (0xA << 12) | 0x811),
        )
        self.assertEqual(
            encode_lop3_and_imm(4, 4, 0xFFFFE000, ctrl, pred_guard=2),
            ctrl.apply((0x00000000078EC0FF << 64) | (0xFFFFE000 << 32) | (4 << 24) | (4 << 16) | (2 << 12) | 0x812),
        )
