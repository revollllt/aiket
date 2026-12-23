"""Register reads and writes of qualified SASS operand layouts."""
import unittest

from aiket.isa import UnsupportedStaticDecodeError
from aiket.isa.operands import decode_register_instruction


class OperandsTests(unittest.TestCase):
    def test_sm90_fp8_accumulator_and_commit_only_operands(self) -> None:
        mma = decode_register_instruction(0, 0, 'QGMMA.64x32x32.F32.E4M3.E4M3 R16, gdesc[UR4], R16')
        self.assertEqual(mma.writes, {f'R{i}' for i in range(16, 32)})
        self.assertEqual(mma.reads, mma.writes | {'UR4', 'UR5', 'UR6', 'UR7'})
        fa3_d256_ss = decode_register_instruction(8, 0, 'HGMMA.64x80x16.F32.BF16 R152, gdesc[UR48], RZ, !UPT')
        self.assertEqual(fa3_d256_ss.writes, {f'R{i}' for i in range(152, 192)})
        self.assertEqual(fa3_d256_ss.reads, {'UR48', 'UR49', 'UR50', 'UR51'})
        fa3_d256_rs = decode_register_instruction(12, 0, 'HGMMA.64x80x16.F32.BF16 R24, R208, gdesc[UR4].tnspB, R24')
        self.assertEqual(fa3_d256_rs.writes, {f'R{i}' for i in range(24, 64)})
        self.assertEqual(fa3_d256_rs.reads, fa3_d256_rs.writes | {'R208', 'R209', 'R210', 'R211', 'UR4', 'UR5', 'UR6', 'UR7'})
        commit = decode_register_instruction(16, 0, 'HGMMA.64x8x16.F16 RZ, gdesc[URZ], RZ, !UPT, gsb0')
        self.assertEqual((commit.reads, commit.writes), (set(), set()))

    def test_scalar_and_warp_ops_preserve_register_banks(self) -> None:
        for text, reads, writes in (
            ('SGXT.U32 R0, R1, 0x8', 'R1', 'R0'),
            ('USGXT.U32 UR0, UR1, 0x8', 'UR1', 'UR0'),
            ('FLO.U32 R10, UR8', 'UR8', 'R10'),
            ('IADD R3, R2, -R47', 'R2 R47', 'R3'),
            ('I2FP.F32.S32 R3, R47', 'R47', 'R3'),
            ('UI2FP.F32.U32 UR5, UR4', 'UR4', 'UR5'),
            ('MATCH.ANY R3, R0', 'R0', 'R3'),
            ('REDUX.OR UR4, R0', 'R0', 'UR4'),
            ('HADD2.BF16_V2 R159, R24, R168.reuse', 'R24 R168', 'R159'),
            ('HADD2.BF16_V2 R173, R2, -136, -136', 'R2', 'R173'),
        ):
            with self.subTest(text=text):
                row = decode_register_instruction(0, 0, text)
                self.assertEqual((row.reads, row.writes), (set(reads.split()), set(writes.split())))

    def test_wide_moves_and_adds_use_register_pairs(self) -> None:
        for text, reads, writes in (
            ('MOV.64 R178, UR6', {'UR6', 'UR7'}, {'R178', 'R179'}),
            ('UMOV.64 UR8, UR10', {'UR10', 'UR11'}, {'UR8', 'UR9'}),
            ('IADD.64 R6, R6, UR32', {'R6', 'R7', 'UR32', 'UR33'}, {'R6', 'R7'}),
        ):
            with self.subTest(text=text):
                row = decode_register_instruction(0, 0, text)
                self.assertEqual((row.reads, row.writes), (reads, writes))
        with self.assertRaisesRegex(UnsupportedStaticDecodeError, 'Unqualified wide scalar form'):
            decode_register_instruction(0, 0, 'FADD.F64 R0, R2, R4')

    def test_matrix_load_and_store_cover_the_same_fragment(self) -> None:
        address = {'R9', 'UR13'}
        for shape, fragment in (('16.M88', {'R4'}), ('16.MT88.2', {'R4', 'R5'}),
                                ('16.M88.4', {'R4', 'R5', 'R6', 'R7'})):
            with self.subTest(shape=shape):
                load = decode_register_instruction(0, 0, f'LDSM.{shape} R4, [R9+UR13]')
                store = decode_register_instruction(0, 0, f'STSM.{shape} [R9+UR13], R4')
                self.assertEqual((load.reads, load.writes), (address, fragment))
                self.assertEqual((store.reads, store.writes), (address | fragment, set()))

    def test_tma_coordinates_and_descriptor_are_distinct_input_tuples(self) -> None:
        for opcode, count in (('UTMALDG.2D', 4), ('UTMASTG.2D', 3), ('UTMALDG.4D', 6),
                              ('UTMASTG.4D', 5), ('UTMAPF.L2.4D', 4), ('UTMASTG.5D', 6)):
            with self.subTest(opcode=opcode):
                row = decode_register_instruction(0, 0, f'{opcode} [UR8], [UR16]')
                coordinates = {f'UR{number}' for number in range(8, 8 + count)}
                self.assertEqual(row.reads, coordinates | {'UR16', 'UR17'})
                self.assertEqual(row.writes, set())

    def test_wide_conversions_expand_only_the_integer_operand(self) -> None:
        for text, reads, writes in (
            ('I2F.U64.RP R31, R24', 'R24 R25', 'R31'),
            ('I2F.S64 R31, R24', 'R24 R25', 'R31'),
            ('F2I.U64.TRUNC R32, R32', 'R32', 'R32 R33'),
            ('F2I.S64 R2, R4', 'R4', 'R2 R3'),
        ):
            with self.subTest(text=text):
                row = decode_register_instruction(0, 0, text)
                self.assertEqual((row.reads, row.writes), (set(reads.split()), set(writes.split())))

    def test_ldgsts_reads_both_addresses_and_the_optional_predicate(self) -> None:
        for text, reads in (
            ('LDGSTS.E.BYPASS.128 [R17+0x4200], desc[UR18][R4.64]', {'R17', 'UR18', 'UR19', 'R4', 'R5'}),
            ('LDGSTS.E.BYPASS.128 [R47], desc[UR14][R32.64], P0', {'R47', 'UR14', 'UR15', 'R32', 'R33', 'P0'}),
            ('LDGSTS.E.BYPASS.128 [R15], desc[UR10][R8.64], !P3', {'R15', 'UR10', 'UR11', 'R8', 'R9', 'P3'}),
            ('LDGSTS.E.BYPASS.128.ZFILL [R6], desc[UR0][R2.64], PT', {'R6', 'UR0', 'UR1', 'R2', 'R3'}),
        ):
            with self.subTest(text=text):
                copy = decode_register_instruction(0, 0, text)
                self.assertEqual(copy.reads, reads)
                self.assertEqual(copy.writes, set())

    def test_memory_operands_separate_address_pairs_and_results(self) -> None:
        for text, reads, writes in (
            ('LD.E R24, desc[UR18][R156.64]', 'UR18 UR19 R156 R157', 'R24'),
            ('@P2 ATOM.E.ADD.BF16x2.RN.STRONG.GPU P1, R0, desc[UR18][R156.64], R161',
             'P2 UR18 UR19 R156 R157 R161', 'P1 R0'),
            ('ATOMG.E.ADD.STRONG.GPU PT, RZ, desc[UR18][R2.64], R157', 'UR18 UR19 R2 R3 R157', ''),
            ('QSPC.E.S P1, RZ, [R156]', 'R156 R157', 'P1'),
            ('QSPC.E.S P1, RZ, [R156+0x4]', 'R156 R157', 'P1'),
            ('QSPC.E.S P1, RZ, [R156-0xc]', 'R156 R157', 'P1'),
            ('QSPC.E.S PT, R1, [R2]', 'R2 R3', 'R1'),
            ('ATOMS.CAST.SPIN R159, [R24], R158, R159', 'R24 R158 R159', 'R159'),
            ('REDG.E.ADD.S32.STRONG.GPU desc[UR18][R2.64], R157', 'UR18 UR19 R2 R3 R157', ''),
        ):
            with self.subTest(text=text):
                row = decode_register_instruction(0, 0, text)
                self.assertEqual((row.reads, row.writes), (set(reads.split()), set(writes.split())))

    def test_barrier_and_control_forms_have_no_register_effects(self) -> None:
        for text in ('BREAK B1', 'MEMBAR.ALL.GPU', 'ERRBAR', 'CGAERRBAR', 'LDGDEPBAR'):
            with self.subTest(text=text):
                row = decode_register_instruction(0, 0, text)
                self.assertEqual((row.reads, row.writes), (set(), set()))

    def test_hmma_reads_and_writes_the_accumulator(self) -> None:
        accumulator = {'R0', 'R1', 'R2', 'R3'}
        for suffix in ('', '.BF16', '.F16'):
            row = decode_register_instruction(0, 0, f'HMMA.16816.F32{suffix} R0, R8.reuse, R16, R0')
            self.assertEqual(row.writes, accumulator, suffix)
            self.assertEqual(row.reads, accumulator | {'R8', 'R9', 'R10', 'R11', 'R16', 'R17'}, suffix)

    def test_subword_local_access_uses_one_data_register(self) -> None:
        for size in ('U8', 'S8', 'U16', 'S16'):
            ld = decode_register_instruction(0, 0, f'LDL.{size} R5, [R1+0x4]')
            st = decode_register_instruction(0, 0, f'STL.{size} [R1+0x4], R5')
            self.assertEqual((ld.reads, ld.writes), ({'R1'}, {'R5'}), size)
            self.assertEqual((st.reads, st.writes), ({'R1', 'R5'}, set()), size)

    def test_unqualified_widths_and_layouts(self) -> None:
        for text in ('I2F.F64.U64 R0, R2', 'F2I.U64.F64 R0, R2', 'LD.E.64 R0, desc[UR2][R4.64]',
                     'MATCH.ANY R1, R2, P3', 'REDUX.OR R4, R0',
                     'STL.128 [R1], R4', 'HMMA.1688.F32 R0, R8, R16, R0',
                     'ATOM.E.ADD.64 P1, R0, desc[UR18][R4.64], R8',
                     'QSPC.E.S P1, R0, [UR2]', 'HADD2.BF16_V2 R0, R1, R2, 4'):
            with self.subTest(text=text), self.assertRaises(UnsupportedStaticDecodeError):
                decode_register_instruction(0, 0, text)

    def test_prefetch_and_cache_control_forms_qualify_for_hazards(self) -> None:
        from aiket.isa.hazards import pending_register_holds

        ublk = decode_register_instruction(0, 0, 'UBLKPF.L2 [UR6], UR4')
        self.assertEqual((ublk.reads, ublk.writes), ({'UR6', 'UR7', 'UR4'}, set()))
        cctl_e = decode_register_instruction(16, 0, 'CCTL.E.PF2 [R2]')
        self.assertEqual((cctl_e.reads, cctl_e.writes), ({'R2', 'R3'}, set()))
        cctl_p = decode_register_instruction(32, 0, 'CCTL.PF2 [R4]')
        self.assertEqual((cctl_p.reads, cctl_p.writes), ({'R4'}, set()))
        holds = pending_register_holds([ublk, cctl_e, cctl_p, decode_register_instruction(48, 0, 'EXIT')])
        self.assertIn(0, holds)

    def test_unsupported_memory_forms_require_native_effects(self) -> None:
        for opcode in ('UTMALDG.5D [UR8], [UR16]', 'UTMAREDG.4D [UR4], [UR8]', 'LD.E R0, [R2]'):
            with self.subTest(opcode=opcode), self.assertRaises(UnsupportedStaticDecodeError):
                decode_register_instruction(0, 0, opcode)
