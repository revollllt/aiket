"""Standalone register, control-flow and async hazard regressions."""
import re
import unittest

from aiket.isa.elf import Cubin, Section
from aiket.isa.flow import control_flow, register_liveness
from aiket.isa.hazards import pending_register_holds, pending_tensor_holds, tensor_fence_uses
from aiket.isa import Control, Instruction, relocate_branch
from aiket.isa.operands import decode_register_instruction, parse_life_listing
from aiket.isa.roles import register_budgets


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
        # Issue-stage guard @P2 is evaluated before pipe entry and is not held by read_barrier.
        expected_reads = frozenset((2, register) for register in ('R4', 'UR0', 'UR1'))
        expected_writes = frozenset({(3, 'R8'), (3, 'R9')})
        self.assertEqual(holds[0x20].reads, expected_reads)
        self.assertEqual(holds[0x20].writes, expected_writes)
        self.assertEqual(holds[0x40].reads, expected_reads)
        self.assertEqual(holds[0x40].writes, expected_writes)
        self.assertEqual(holds[0x50].reads | holds[0x50].writes, frozenset())

        # An explicit predicate operand (such as LDGSTS zfill predicate) stays held on read_barrier.
        zfill = [instruction(0x00, '@P1 LDGSTS.E.BYPASS.128 [R4], desc[UR0][R8.64], P2',
                             control=Control(stall=1, read_barrier=2)),
                 instruction(0x10, 'EXIT')]
        zfill_reads = pending_register_holds(zfill)[0x10].reads
        self.assertIn((2, 'P2'), zfill_reads)
        self.assertNotIn((2, 'P1'), zfill_reads)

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

    def test_ui2fp_holds_the_uniform_destination_until_its_wait(self) -> None:
        conversion = instruction(0, 'UI2FP.F32.U32 UR5, UR4', control=Control(write_barrier=3))
        wait = instruction(16, 'NOP', control=Control(wait_mask=1 << 3))
        holds = pending_register_holds([conversion, wait, instruction(32, 'EXIT')])
        self.assertEqual(holds[16].writes, {(3, 'UR5')})
        self.assertEqual(holds[32].writes, set())
