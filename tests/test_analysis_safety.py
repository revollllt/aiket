"""Standalone register, control-flow and async hazard regressions."""
import re
import unittest

from aiket.elf import Cubin, Section
from aiket.flow import control_flow, register_liveness
from aiket.hazards import pending_register_holds, pending_tensor_holds, tensor_fence_uses
from aiket.isa import UnsupportedStaticDecodeError
from aiket.isa.sm90 import Control, Instruction, branch_target, encode_nop, relocate_branch
from aiket.operands import decode_register_instruction, parse_life_listing
from aiket.roles import register_budgets


def instruction(pc: int, text: str, *, control: Control = Control(stall=1),
                target: int | None = None) -> Instruction:
    """Join test listing effects with real control fields, not a CUDA assembler."""
    word = (7 << 12) | 0x918
    if target is not None:
        body = text.split(maxsplit=1)[1] if text.startswith('@') else text
        opcode = 0x945 if body.startswith('BSSY ') else 0x947
        word = relocate_branch((7 << 12) | opcode, pc, pc, target)
    return decode_register_instruction(pc, control.apply(word), text)


class AnalysisSafetyTests(unittest.TestCase):
    def test_native_bank_effects_protect_implicit_five_D_TMA_operands(self) -> None:
        # Actual observed 5D load: UR8..14 plus descriptor UR16/17. The text
        # names only UR8/16; all nine source operands need the existing hold.
        header = [' # 0 1 2', ' # 0', ' # ' + ' '.join(map(str, range(18))), ' # 0']
        banks = [list(' ' * len(bank)) for bank in header]
        columns = {int(match[0]): match.end() - 1 for match in re.finditer(r'\d+', header[2])}
        for register in [*range(8, 15), 16, 17]:
            banks[2][columns[register]] = 'v'
        listing = ('\n.section .text.kernel,\n// | GPR | PRED | UGPR | UPRED |\n// |'
                   + '|'.join(header) + '|\n/*0000*/ UTMALDG.5D [UR8], [UR16]; // |'
                   + '|'.join(''.join(bank) for bank in banks) + '|\n')
        word = 20201282443534993952241305056736692
        bodies = [('.text.kernel', word.to_bytes(16, 'little')), ('.nv.info.kernel', b''),
                  ('.nv.constant0.kernel', b''), ('.symtab', bytes(24))]
        sections = [Section(0, 1, 0, 0, 0, len(body), 0, 0, 1, 0, body, name)
                    for name, body in bodies]
        image = Cubin(original=b'synthetic', kernel='kernel', sections=sections,
                      text_index=0, info_index=1, constant_index=2, symbol_table_index=3,
                      symbol_index=0, arch=90, register_count=32,
                      parameter_base=0, parameter_size=0, shared_size=0)
        rows = parse_life_listing(image, listing) + [instruction(0x10, 'EXIT')]
        self.assertIn((1, 'UR14'), pending_register_holds(rows)[0x10].reads)
        self.assertIn((1, 'UR17'), pending_register_holds(rows)[0x10].reads)

    def test_allocation_success_not_a_request_grants_the_tail_prefix(self) -> None:
        rows = [instruction(0x00, 'USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xa0'),
                instruction(0x10, 'PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0'),
                instruction(0x20, '@!P0 BRA 0x0', target=0), instruction(0x30, 'NOP'),
                instruction(0x40, 'USETMAXREG.DEALLOC.CTAPOOL 0x20'),
                instruction(0x50, 'NOP'), instruction(0x60, 'EXIT')]
        caps = register_budgets(rows, 128)
        self.assertEqual(caps.possible_caps[0x30], frozenset({160}))
        self.assertEqual(caps.guaranteed_caps[0x50], 32)
        unchecked = rows[:2] + [instruction(0x20, 'NOP')] + rows[3:]
        self.assertEqual(register_budgets(unchecked, 128).guaranteed_caps[0x30], 128)

    def test_reused_bssy_binding_does_not_create_a_false_backedge(self) -> None:
        rows = [instruction(0x00, 'BSSY B0, 0x30', target=0x30),
                instruction(0x10, 'NOP'), instruction(0x20, 'BSYNC B0'),
                instruction(0x30, 'BSSY B0, 0x70', target=0x70),
                instruction(0x40, 'NOP'), instruction(0x50, 'BSYNC B0'),
                instruction(0x60, 'NOP'), instruction(0x70, 'EXIT')]
        successors = control_flow(rows)
        self.assertEqual(successors[0x20], {0x30})
        self.assertEqual(successors[0x50], {0x60, 0x70})
        # A conditional bind leaves an actual path with no reconvergence
        # binding; accepting it as the unconditional case is unsafe.
        unbound = [instruction(0x00, '@P0 BSSY B0, 0x30', target=0x30),
                   instruction(0x10, 'NOP'), instruction(0x20, 'BSYNC B0'),
                   instruction(0x30, 'EXIT')]
        with self.assertRaisesRegex(ValueError, 'Unresolved BSYNC'):
            control_flow(unbound)

    def test_predicated_definition_keeps_the_old_value_live(self) -> None:
        consumer = instruction(0x10, 'FFMA R8, R4, R7, R6')
        exit_instruction = instruction(0x20, 'EXIT')
        conditional = [instruction(0x00, '@P0 MOV R4, 0x1'), consumer, exit_instruction]
        unconditional = [instruction(0x00, 'MOV R4, 0x1'), consumer, exit_instruction]
        self.assertTrue({'P0', 'R4', 'R6', 'R7'} <= register_liveness(conditional)[0])
        self.assertNotIn('R4', register_liveness(unconditional)[0])

    def test_register_overwrite_and_predicated_wait_do_not_retire_holds(self) -> None:
        wait_mask = (1 << 2) | (1 << 3)
        rows = [instruction(0x00, '@P2 STG.E [RZ.U32+UR0], R4',
                            control=Control(stall=1, read_barrier=2)),
                instruction(0x10, 'LDG.E.64 R8, [R12.64]',
                            control=Control(stall=1, write_barrier=3)),
                instruction(0x20, '@P0 NOP', control=Control(stall=1, wait_mask=wait_mask)),
                instruction(0x30, 'MOV R4, 0x1'),
                instruction(0x40, 'NOP', control=Control(stall=1, wait_mask=wait_mask)),
                instruction(0x50, 'EXIT')]
        holds = pending_register_holds(rows)
        expected_reads = frozenset((2, register) for register in ('P2', 'R4', 'UR0', 'UR1'))
        expected_writes = frozenset({(3, 'R8'), (3, 'R9')})
        self.assertEqual(holds[0x20].reads, expected_reads)
        self.assertEqual(holds[0x20].writes, expected_writes)
        self.assertEqual(holds[0x40].reads, expected_reads)
        self.assertEqual(holds[0x40].writes, expected_writes)
        self.assertEqual(holds[0x50].reads | holds[0x50].writes, frozenset())

    def test_tensor_initializer_outputs_survive_partial_wait_and_need_fence_protection(self) -> None:
        rows = [instruction(0x00, 'WARPGROUP.ARRIVE'),
                instruction(0x10, 'HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0'),
                instruction(0x20, 'WARPGROUP.DEPBAR.LE gsb0, 0x1'),
                instruction(0x30, 'NOP'),
                instruction(0x40, 'WARPGROUP.DEPBAR.LE gsb0, 0x0'),
                instruction(0x50, 'EXIT')]
        holds = pending_tensor_holds(rows)
        accumulators = {f'R{register}' for register in range(24, 56)}
        self.assertTrue(accumulators | {'UR4', 'UR5', 'UR6', 'UR7'} <= holds[0x30].committed)
        self.assertEqual(holds[0x50].open | holds[0x50].committed, frozenset())
        # Initializing MMA does not read old accumulators, but its outputs
        # still cannot become scratch after the original register fence.
        self.assertNotIn('R24', register_liveness(rows)[0x10])
        protected = tensor_fence_uses(rows)
        self.assertTrue(accumulators <= protected[0x10])
        self.assertEqual(protected[0x00], frozenset())
        self.assertIn("R55", rows[1].writes)

    def test_unmodeled_tensor_reduction_is_rejected(self) -> None:
        # A real remaining input family, not a misspelled imaginary opcode.
        with self.assertRaisesRegex(ValueError, 'Unsupported predicate/control semantics'):
            instruction(0, 'UTMAREDG.4D [UR4], [UR8]')

    def test_backward_branch_relocation_preserves_non_address_fields(self) -> None:
        # One observed BRA word; no external native image or SDK is required.
        original_word = 0x000FEA000383FFFFFFFFFFD8002C0947
        self.assertEqual(branch_target(original_word, 0x6570), 0x3E30)
        moved = relocate_branch(original_word, 0x6570, 0x6600, 0x3F40)
        self.assertEqual(branch_target(moved, 0x6600), 0x3F40)
        displacement_mask = (255 << 16) | (((1 << 48) - 1) << 34)
        self.assertEqual(original_word & ~displacement_mask, moved & ~displacement_mask)
        with self.assertRaisesRegex(ValueError, '16-byte aligned'):
            relocate_branch(original_word, 0x6570, 0x6600, 0x3F41)

    def test_sm120_wide_and_matrix_static_register_decoding(self) -> None:

        nop_word = encode_nop(Control(stall=1, yield_flag=False))

        mov64 = decode_register_instruction(0x0, nop_word, 'MOV.64 R178, UR6')
        self.assertEqual(mov64.writes, frozenset({'R178', 'R179'}))
        self.assertEqual(mov64.reads, frozenset({'UR6', 'UR7'}))

        umov64 = decode_register_instruction(0x10, nop_word, 'UMOV.64 UR8, UR10')
        self.assertEqual(umov64.writes, frozenset({'UR8', 'UR9'}))
        self.assertEqual(umov64.reads, frozenset({'UR10', 'UR11'}))

        iadd64 = decode_register_instruction(0x20, nop_word, 'IADD.64 R6, R6, UR32')
        self.assertEqual(iadd64.writes, frozenset({'R6', 'R7'}))
        self.assertEqual(iadd64.reads, frozenset({'R6', 'R7', 'UR32', 'UR33'}))

        iadd32 = decode_register_instruction(0x30, nop_word, 'IADD R3, R2, -R47')
        self.assertEqual(iadd32.writes, frozenset({'R3'}))
        self.assertEqual(iadd32.reads, frozenset({'R2', 'R47'}))

        i2fp = decode_register_instruction(0x40, nop_word, 'I2FP.F32.S32 R3, R47')
        self.assertEqual(i2fp.writes, frozenset({'R3'}))
        self.assertEqual(i2fp.reads, frozenset({'R47'}))

        ui2fp = decode_register_instruction(0x50, nop_word, 'UI2FP.F32.U32 UR5, UR4')
        self.assertEqual(ui2fp.writes, frozenset({'UR5'}))
        self.assertEqual(ui2fp.reads, frozenset({'UR4'}))

        ldsm1 = decode_register_instruction(0x60, nop_word, 'LDSM.16.M88 R94, [R9+UR13]')
        self.assertEqual(ldsm1.writes, frozenset({'R94'}))
        self.assertEqual(ldsm1.reads, frozenset({'R9', 'UR13'}))

        stsm1 = decode_register_instruction(0x70, nop_word, 'STSM.16.M88 [R2], R51')
        self.assertEqual(stsm1.writes, frozenset())
        self.assertEqual(stsm1.reads, frozenset({'R2', 'R51'}))

        with self.assertRaisesRegex(UnsupportedStaticDecodeError, 'Unqualified wide scalar form'):
            decode_register_instruction(0, nop_word, 'FADD.F64 R0, R2, R4')

    def test_voteu_ballot_and_predicate_forms(self) -> None:
        nop_word = 0x000FC000000000000000000000007918
        voteu_ballot = decode_register_instruction(0x80, nop_word, 'VOTEU.ANY UR8, UPT, PT')
        self.assertEqual(voteu_ballot.writes, frozenset({'UR8'}))
        self.assertEqual(voteu_ballot.reads, frozenset())

        voteu_both = decode_register_instruction(0x90, nop_word, 'VOTEU.ALL UR12, UP2, P3')
        self.assertEqual(voteu_both.writes, frozenset({'UR12', 'UP2'}))
        self.assertEqual(voteu_both.reads, frozenset({'P3'}))

        voteu_pred = decode_register_instruction(0xa0, nop_word, 'VOTEU.ANY UP1, !P4')
        self.assertEqual(voteu_pred.writes, frozenset({'UP1'}))
        self.assertEqual(voteu_pred.reads, frozenset({'P4'}))
