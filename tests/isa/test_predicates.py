"""Predicate operands and execution guards in static and NVIDIA life-table listings."""
import unittest
from unittest.mock import Mock

from aiket.isa.elf import Cubin
from aiket.isa.flow import control_flow
from aiket.isa.hazards import pending_register_holds, pending_tensor_holds
from aiket.isa import Control, UnsupportedStaticDecodeError, decode_predicate_instruction
from aiket.isa.operands import decode_register_instruction, parse_life_listing


class PredicateTests(unittest.TestCase):
    def test_voteu_writes_the_optional_uniform_mask_and_predicate(self) -> None:
        for text, reads, writes in (
            ('VOTEU.ANY UR8, UPT, PT', set(), {'UR8'}),
            ('VOTEU.ALL UR12, UP2, P3', {'P3'}, {'UR12', 'UP2'}),
            ('VOTEU.ANY UP1, !P4', {'P4'}, {'UP1'}),
        ):
            with self.subTest(text=text):
                vote = decode_register_instruction(0, 0, text)
                self.assertEqual((vote.reads, vote.writes), (reads, writes))

    def test_carry_destinations_do_not_hide_guard_or_carry_inputs(self) -> None:
        for text, reads, writes in (
            ('@P0 IADD3 R57, P2, R95, R18, RZ', {'P0', 'R95', 'R18'}, {'R57', 'P2'}),
            ('UIADD3 UR6, UP0, UR4, 0x370, URZ', {'UR4'}, {'UR6', 'UP0'}),
            ('UIADD3.X UR7, URZ, UR5, URZ, UP0, !UPT', {'UR5', 'UP0'}, {'UR7'}),
        ):
            with self.subTest(text=text):
                row = decode_register_instruction(0, 0, text)
                self.assertEqual((row.reads, row.writes), (reads, writes))

    def test_signed_sgxt_static_effects(self) -> None:
        for opcode, guard, bank in [('SGXT', 'P0', 'R'), ('USGXT', 'UP0', 'UR')]:
            with self.subTest(opcode=opcode):
                assembly = f'@{guard} {opcode} {bank}2, {bank}3, 0x7'
                predicates = decode_predicate_instruction(0, 0, assembly)
                self.assertEqual((predicates.reads, predicates.writes), ({guard}, set()))
                registers = decode_register_instruction(0, 0, assembly)
                self.assertEqual((registers.reads, registers.writes), ({guard, f'{bank}3'}, {f'{bank}2'}))

    def test_static_and_native_guard_agreement(self) -> None:
        image = Mock(spec=Cubin, arch=90, text=bytes(16), kernel='kernel')
        image.indirect_targets.return_value = {}
        for guard in ('PT', 'UPT', '!PT', '!UPT'):
            with self.subTest(guard=guard):
                text = f'@{guard} MOV R0, UR0'
                listing = ('\n.section .text.kernel,\n// | GPR | UGPR |\n// | # 0| # 0|\n'
                           f'/*0000*/ {text}; // |   ^|   v|\n')
                row = decode_register_instruction(0, 0, text)
                native, = parse_life_listing(image, listing)
                self.assertEqual(row, native)
                disabled = guard.startswith('!')
                self.assertEqual(row.predicate, guard if disabled else None)
                self.assertEqual(row.text, text)
                self.assertEqual(row.reads, set() if disabled else {'UR0'})
                self.assertEqual(row.writes, set() if disabled else {'R0'})

    def test_native_predicate_masks_with_blank_predicate_columns(self) -> None:
        image = Mock(spec=Cubin, arch=90, text=bytes(16), kernel='kernel')
        image.indirect_targets.return_value = {}
        numbers = ' # ' + ' '.join(map(str, range(163)))
        pred_columns = ' # 0 1 2 3 4 5 6'
        header = f'\n.section .text.kernel,\n// | GPR | PRED |\n// |{numbers}|{pred_columns}|\n'
        for asm, marker, reads, writes in (
            ('P2R R162, PR, RZ, 0x1', '^', {'P0'}, {'R162'}),
            ('R2P PR, R162, 0x41', 'v', {'R162'}, {'P0', 'P6'}),
            ('@!PT P2R R162, PR, RZ, 0x1', '^', set(), set()),
        ):
            with self.subTest(asm=asm):
                listing = header + f'/*0000*/ {asm}; // |{" " * (len(numbers) - 1)}{marker}|{" " * len(pred_columns)}|'
                row, = parse_life_listing(image, listing)
                self.assertEqual((row.reads, row.writes), (reads, writes))

    def test_unqualified_uniform_bank_transfer_is_rejected(self) -> None:
        image = Mock(spec=Cubin, arch=90, text=bytes(16), kernel='kernel')
        image.indirect_targets.return_value = {}
        header = '\n.section .text.kernel,\n// | UGPR | UPRED |\n// | # 0| # 0|\n'
        for asm, marker in (('UP2UR UR0, UPR, URZ, 0x1', '^'), ('UR2P UPR, UR0, 0x1', 'v'),
                            ('UR2UP UPR, UR0, 0x1', 'v')):
            with self.subTest(asm=asm), self.assertRaises(UnsupportedStaticDecodeError):
                parse_life_listing(image, header + f'/*0000*/ {asm}; // |   {marker}|    |')

    def test_disabled_control_has_only_fallthrough(self) -> None:
        for asm, word in [('BRA 0x20', 0x7947), ('WARPSYNC.COLLECTIVE 0x20', 0x7348),
                          ('CALL.REL.NOINC `(sub)', 0x0000391000247944), ('BSYNC B0', 0), ('EXIT', 0)]:
            with self.subTest(asm=asm):
                row = decode_predicate_instruction(0, word, '@!PT ' + asm)
                nxt = decode_predicate_instruction(16, 0, 'EXIT')
                self.assertEqual(control_flow([row, nxt])[0], {16})

    def test_disabled_wait_preserves_ordinary_and_tensor_operands(self) -> None:
        load = decode_register_instruction(0, Control(write_barrier=2).apply(0), 'LDS R4, [R2]')
        dead = decode_register_instruction(16, Control(wait_mask=4).apply(0), '@!UPT LDS RZ, [RZ]')
        end = decode_register_instruction(32, 0, 'EXIT')
        self.assertIn((2, 'R4'), pending_register_holds([load, dead, end])[32].writes)
        mma = decode_register_instruction(0, Control().apply(0), 'HGMMA.64x128x16.F32.BF16 R0, gdesc[UR4], R0, gsb0')
        wait = decode_register_instruction(16, 0, '@!PT WARPGROUP.DEPBAR.LE gsb0, 0x0')
        self.assertIn('R0', pending_tensor_holds([mma, wait, end])[32].committed)
