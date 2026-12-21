from __future__ import annotations

from aiket.hazards import pending_register_holds
from aiket.isa import Control, Instruction, UnsupportedStaticDecodeError, encode_nop
from aiket.isa.emit import encode_exit
from aiket.operands import decode_register_instruction
from tests.fixtures.cubin import SpliceTestCase


class OperandsTests(SpliceTestCase):
    def test_native_warpsync_all_is_fallthrough(self) -> None:
        body = [('WARPSYNC.ALL', encode_nop(Control())), ('EXIT', encode_exit(7, False, Control()))]
        listing = ('\n.section .text.k,\n// | GPR | PRED |\n// | # 0| # 0|\n'
                   '/*0000*/ WARPSYNC.ALL; // |    |    |\n/*0010*/ EXIT; // |    |    |')
        _, report = self.splice_kernel(90, body, [], native_listing=listing)
        self.assertEqual(report['exits'][0]['original_pc'], 16)

    def test_sm90_fp8_accumulator_and_commit_only_operands(self) -> None:
        mma = decode_register_instruction(0, 0, 'QGMMA.64x32x32.F32.E4M3.E4M3 R16, gdesc[UR4], R16')
        self.assertEqual(mma.writes, {f'R{i}' for i in range(16, 32)})
        self.assertEqual(mma.reads, mma.writes | {'UR4', 'UR5', 'UR6', 'UR7'})
        commit = decode_register_instruction(16, 0, 'HGMMA.64x8x16.F16 RZ, gdesc[URZ], RZ, !UPT, gsb0')
        self.assertEqual((commit.reads, commit.writes), (set(), set()))

    def test_qualified_register_layouts(self) -> None:
        for text, reads, writes in (
            ('SGXT.U32 R0, R1, 0x8', 'R1', 'R0'),
            ('USGXT.U32 UR0, UR1, 0x8', 'UR1', 'UR0'),
            ('I2F.U64.RP R31, R24', 'R24 R25', 'R31'),
            ('I2F.S64 R31, R24', 'R24 R25', 'R31'),
            ('F2I.U64.TRUNC R32, R32', 'R32', 'R32 R33'),
            ('F2I.S64 R2, R4', 'R4', 'R2 R3'),
            ('HADD2.BF16_V2 R159, R24, R168.reuse', 'R24 R168', 'R159'),
            ('HADD2.BF16_V2 R173, R2, -136, -136', 'R2', 'R173'),
            ('LDGSTS.E.BYPASS.128 [R17+0x4200], desc[UR18][R4.64]', 'R17 UR18 UR19 R4 R5', ''),
            ('LDGSTS.E.BYPASS.128 [R47], desc[UR14][R32.64], P0', 'R47 UR14 UR15 R32 R33 P0', ''),
            ('LDGSTS.E.BYPASS.128 [R15], desc[UR10][R8.64], !P3', 'R15 UR10 UR11 R8 R9 P3', ''),
            ('MATCH.ANY R3, R0', 'R0', 'R3'),
            ('REDUX.OR UR4, R0', 'R0', 'UR4'),
            ('LDGSTS.E.BYPASS.128.ZFILL [R6], desc[UR0][R2.64], PT', 'R6 UR0 UR1 R2 R3', ''),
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
            ('BREAK B1', '', ''), ('MEMBAR.ALL.GPU', '', ''), ('ERRBAR', '', ''),
            ('CGAERRBAR', '', ''), ('LDGDEPBAR', '', ''),
        ):
            with self.subTest(text=text):
                row = decode_register_instruction(0, 0, text)
                self.assertEqual((row.reads, row.writes), (set(reads.split()), set(writes.split())))

        for suffix in ('', '.BF16', '.F16'):
            row = decode_register_instruction(0, 0, f'HMMA.16816.F32{suffix} R0, R8.reuse, R16, R0')
            self.assertEqual(row.writes, {'R0', 'R1', 'R2', 'R3'})
            self.assertEqual(row.reads, row.writes | {'R8', 'R9', 'R10', 'R11', 'R16', 'R17'})
        for size in ('U8', 'S8', 'U16', 'S16'):
            ld = decode_register_instruction(0, 0, f'LDL.{size} R5, [R1+0x4]')
            st = decode_register_instruction(0, 0, f'STL.{size} [R1+0x4], R5')
            self.assertEqual((ld.reads, ld.writes), ({'R1'}, {'R5'}))
            self.assertEqual((st.reads, st.writes), ({'R1', 'R5'}, set()))

    def test_unqualified_widths_and_layouts(self) -> None:
        for text in ('I2F.F64.U64 R0, R2', 'F2I.U64.F64 R0, R2', 'LD.E.64 R0, desc[UR2][R4.64]',
                     'MATCH.ANY R1, R2, P3', 'REDUX.OR R4, R0',
                     'STL.128 [R1], R4', 'HMMA.1688.F32 R0, R8, R16, R0',
                     'ATOM.E.ADD.64 P1, R0, desc[UR18][R4.64], R8',
                     'QSPC.E.S P1, R0, [UR2]', 'HADD2.BF16_V2 R0, R1, R2, 4'):
            with self.subTest(text=text), self.assertRaises(UnsupportedStaticDecodeError):
                decode_register_instruction(0, 0, text)

    def test_unsupported_memory_forms_require_native_effects(self) -> None:
        for opcode in ('UTMALDG.5D [UR8], [UR16]', 'LD.E R0, [R2]'):
            with self.subTest(opcode=opcode), self.assertRaises(UnsupportedStaticDecodeError):
                decode_register_instruction(0, 0, opcode)

    def test_ui2fp_is_a_qualified_register_operation(self) -> None:
        ui2fp_inst = Instruction(
            pc=0x0,
            word=encode_nop(Control(stall=1, yield_flag=False)),
            text='UI2FP.F32.U32 UR5, UR4',
            reads=frozenset({'UR4'}),
            writes=frozenset({'UR5'}),
            predicate=None,
            target=None,
            flow='next',
            opcode='UI2FP.F32.U32',
        )
        holds = pending_register_holds([ui2fp_inst])
        self.assertIn(0x0, holds)
