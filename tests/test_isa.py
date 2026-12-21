"""Architecture facts and their use in source-line payload resolution."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from aiket.elf import Cubin
from aiket.flow import control_flow, issue_constraints
from aiket.hazards import pending_register_holds
from aiket.isa import (Control, SUPPORTED_ARCHS, arch_spec, branch_target, brx_base, call_rel_target,
                       decode_predicate_instruction, relocate_branch, relocate_mov_imm32, ret_rel_base)
from aiket.isa.emit import encode_bra
from aiket.isa.opcodes import (
    ASYNC_TENSOR_FAMILIES,
    FALLTHROUGH_FAMILIES,
    ORDINARY_ATOMIC_FAMILIES,
    ORDINARY_LOAD_FAMILIES,
    ORDINARY_MEM_LOAD_FAMILIES,
    ORDINARY_RED_FAMILIES,
    ORDINARY_STORE_FAMILIES,
    ORDINARY_HAZARD_FAMILIES,
    UNBARRIERED_ASYNC_LOAD_FAMILIES,
    UNBARRIERED_MEM_FAMILIES,
    UNSUPPORTED_CONTROL_OPCODES,
)
from aiket.lines import parse_payload_override, parse_point_spec, resolve_line_sites
from aiket.operands import decode_register_instruction, parse_life_listing


class ArchitectureTests(unittest.TestCase):
    def test_control_fields_do_not_consume_reserved_or_operand_bits(self) -> None:
        word = 0x000362000c1e19000000002602057981  # LDG.E R5, desc[UR38][R2.64]
        control = Control.from_word(word)
        self.assertEqual(control, Control(stall=1, yield_flag=False, write_barrier=5, read_barrier=1))
        for high in range(8):
            raw = word | (high << 125)
            self.assertEqual(Control.from_word(raw), control)
            self.assertEqual(control.apply(raw), raw)
            self.assertEqual(Control(stall=4, reuse=5).apply(raw) >> 125, high)
        with self.assertRaisesRegex(ValueError, '3-bit'):
            Control(reuse=8).apply(word)

    def test_reuse_and_priority_share_a_field_but_not_an_effect(self) -> None:
        # H100 FA3. Raw bit 109 is one on each of these arithmetic instructions.
        for raw, text, mask in [
            (0x040fe200078e020cfffffffe030c7824, 'IMAD R12, R3.reuse, -0x2, R12', 1),
            (0x080fe20000010813000000094a4a7223, 'FFMA.FTZ R74, R74, R9.reuse, -R19', 2),
            (0x100fe200078e0097000000ffff967224, 'IMAD.MOV.U32 R150, RZ, RZ, R151.reuse', 4),
        ]:
            row = decode_register_instruction(0, raw, text)
            self.assertFalse(row.control.yield_flag)
            self.assertEqual(row.reuse_mask, mask)
            self.assertIsNone(row.scheduling_mark)
        start = decode_register_instruction(0, 0x040fc200078e020cfffffffe030c7824, 'IMAD R12, R3, -0x2, R12')
        self.assertTrue(start.control.yield_flag)
        self.assertEqual(start.scheduling_mark, 'START')
        self.assertIsNone(start.reuse_mask)
        self.assertEqual(start.operands, ['R12', 'R3', '-0x2', 'R12'])

        # The same no-yield 101 pattern can be operand reuse, a scheduling
        # mark, or unqualified.
        control = Control(stall=4, yield_flag=False, reuse=5)
        for text, base, mask, mark, effect in [
            ('IMAD R12, R3.reuse, -0x2, R12.reuse', start.word, 5, None, 'pass'),
            ('STG.E [RZ.U32+UR8], R2', 0x7986, None, 'EXEMPT', 'exempt'),
            ('NOP', 0x7918, None, 'unknown', 'unknown'),
            ('CS2R.32 R7, SR_CLOCKLO', 0x000fc800000050000000000000077805, None, 'unknown', 'unknown'),
        ]:
            row = decode_register_instruction(0, control.apply(base), text)
            self.assertEqual((row.reuse_mask, row.scheduling_mark, row.deferred_barrier(90)), (mask, mark, effect))

    def test_m126b_nop_changes_which_instruction_can_expose_the_barrier(self) -> None:
        # Same disassembly and 4-cycle spacing. Only [124:122] changes.
        barrier = decode_register_instruction(0, 0, 'BAR.SYNC.DEFER_BLOCKING 0x2, 0x100')
        clock = decode_register_instruction(32, 0x000fc800000050000000000000077805, 'CS2R.32 R7, SR_CLOCKLO')
        for word, mark, effect, at_clock in [
            (0x000fc800000000000000000000007918, None, 'block', []),
            (0x140fc800000000000000000000007918, 'EXEMPT', 'exempt', [0]),
        ]:
            nop = decode_register_instruction(16, word, 'NOP')
            rows = [barrier, nop, clock]
            pending, priorities = issue_constraints(rows, control_flow(rows), 90)
            self.assertEqual((nop.scheduling_mark, nop.deferred_barrier(90)), (mark, effect))
            self.assertEqual(pending[16], [0])
            self.assertEqual(pending.get(32, []), at_clock)
            self.assertEqual(priorities[32], 'normal')
        self.assertEqual(clock.deferred_barrier(90), 'pass')

    def test_h100_sample_preserves_the_pending_barrier_until_the_store(self) -> None:
        rows = [
            decode_register_instruction(0, 0, 'BAR.SYNC.DEFER_BLOCKING 0x2, 0x100'),
            decode_register_instruction(16, 0x000fe40008020100000000003f3f782f, 'ELECT P1, URZ, ~URZ'),
            decode_register_instruction(32, 0x000fec00000050000000000000077805, 'CS2R.32 R7, SR_CLOCKLO'),
            decode_register_instruction(48, 0x7986, 'STG.E [RZ.U32+UR8], R7'),
            decode_register_instruction(64, 0, 'NOP'),
        ]
        pending, _ = issue_constraints(rows, control_flow(rows), 90)
        self.assertEqual(pending, {16: [0], 32: [0], 48: [0]})
        self.assertEqual([row.deferred_barrier(90) for row in rows[1:4]], ['pass', 'pass', 'block'])
        self.assertEqual([row.deferred_barrier(120) for row in rows[1:3]], ['unknown', 'unknown'])
        timer = decode_register_instruction(0, 0x000fda00000152000000000000027805, 'CS2R R2, SR_GLOBALTIMERLO')
        self.assertEqual(timer.deferred_barrier(90), 'unknown')

    def test_shared_and_register_a_mma_have_distinct_operand_fields(self) -> None:
        shared = decode_register_instruction(0, 0x000fe8000c7018ff01e00000301879f0,
            'HGMMA.64x128x16.F32.BF16 R24, gdesc[UR48], RZ, !UPT')
        register = decode_register_instruction(16, 0x000fe2000870185841e00010b4587df0,
            'HGMMA.64x128x16.F32.BF16 R88, R180, gdesc[UR16].tnspB, R88')
        self.assertEqual(shared.reads, {'UR48', 'UR49', 'UR50', 'UR51'})
        self.assertEqual(shared.writes, {f'R{i}' for i in range(24, 88)})
        self.assertEqual(register.writes, {f'R{i}' for i in range(88, 152)})
        self.assertEqual(register.reads, register.writes | {
            'R180', 'R181', 'R182', 'R183', 'UR16', 'UR17', 'UR18', 'UR19',
        })
        for row, expected in [
            (shared, {'D base GPR': 24, 'Descriptor UR': 48, 'C base GPR': 255}),
            (register, {'D base GPR': 88, 'A base GPR': 180, 'B descriptor UR': 16, 'C base GPR': 88}),
        ]:
            fields = {}
            lo = 0
            for hi, label in row.fields:
                fields[label] = (row.word >> lo) & ((1 << (hi + 1 - lo)) - 1)
                lo = hi + 1
            self.assertEqual(lo, 128)
            self.assertEqual({key: fields[key] for key in expected}, expected)
            self.assertEqual((fields['Tile N / 8 − 1'] + 1) * 8, 128)
            self.assertEqual(fields['Group scoreboard'], 7)

    def test_exempt_does_not_cancel_scoreboards_or_memory_fences(self) -> None:
        word = Control(stall=4, wait_mask=2, read_barrier=0, reuse=5).apply(0x7986)
        store = decode_register_instruction(0, word, 'STG.E [RZ.U32+UR8], R2')
        fence = decode_register_instruction(16, Control(reuse=5).apply(0), 'MEMBAR.ALL.CTA')
        self.assertEqual(store.deferred_barrier(90), 'exempt')
        self.assertEqual(store.control.wait_mask, 2)
        self.assertIn((0, 'R2'), pending_register_holds([store, fence])[16].reads)
        self.assertEqual(fence.deferred_barrier(90), 'block')
        reserved = decode_register_instruction(0, Control(reuse=3).apply(0x7918), 'NOP')
        self.assertEqual((reserved.scheduling_mark, reserved.deferred_barrier(90)), ('unknown', 'unknown'))

    def test_constant_load_offset_moves_one_bit_on_sm120(self) -> None:
        for word, text, hi, expected in [
            (0x000fe40000000a000000660000047ab9, 'ULDC.64 UR4, c[0x0][0x198]', 53, 0x198),
            (0x000f2a0008000a0000006b00ff0a77ac, 'LDCU.64 UR10, c[0x0][0x358]', 52, 0x358),
        ]:
            row = decode_register_instruction(0, word, text)
            self.assertIn((hi, 'Word offset'), row.fields)
            self.assertEqual(((word >> (hi - 13)) & 0x3fff) * 4, expected)

    def test_priority_context_and_predicated_marks(self) -> None:
        # END undoes START. END after TILE lowers priority. TILE restores it.
        marks = [1, 0, 4, 2, 4, 0, 2, 0, 1, 0]
        rows = [decode_register_instruction(16 * i, Control(reuse=m).apply(0x7918), '@P0 NOP' if i == 8 else 'NOP')
                for i, m in enumerate(marks)]
        _, priorities = issue_constraints(rows, control_flow(rows), 90)
        self.assertEqual([priorities[row.pc] for row in rows],
                         ['normal', 'high', 'high', 'normal', 'normal', 'low', 'low', 'normal', 'normal', 'unknown'])

    def test_start_after_tile_does_not_prove_high_priority(self) -> None:
        for marks in ([2, 1, 0], [2, 4, 1, 0]):
            rows = [decode_register_instruction(i * 16, Control(1, reuse=bits).apply(0x7918), 'NOP')
                    for i, bits in enumerate(marks)]
            _, priorities = issue_constraints(rows, control_flow(rows), 90)
            self.assertEqual(priorities[rows[-1].pc], 'unknown')

    def test_path_join_keeps_a_possible_barrier_and_ambiguous_priority(self) -> None:
        rows = [
            decode_register_instruction(0, 0, 'BAR.SYNC.DEFER_BLOCKING 0x1, 0x100'),
            decode_register_instruction(16, encode_bra(0, False, 16, 48, Control()), '@P0 BRA 0x30'),
            decode_register_instruction(32, Control(reuse=1).apply(0x7918), 'NOP'),
            decode_register_instruction(48, 0, 'WARPGROUP.ARRIVE'),
            decode_register_instruction(64, 0, 'HGMMA.64x128x16.F32.BF16 R0, gdesc[UR4], R0, gsb0'),
            decode_register_instruction(80, 0, 'WARPGROUP.DEPBAR.LE gsb0, 0x0'),
        ]
        pending, priority = issue_constraints(rows, control_flow(rows), 90)
        self.assertEqual(pending[64], [0])
        self.assertNotIn(80, pending)
        self.assertEqual(priority[48], 'unknown')
        self.assertEqual(rows[4].pipeline, 'Tensor WGMMA')
        self.assertTrue(rows[4].asynchronous)

    def test_store_before_predicated_instruction_drains_only_its_path(self) -> None:
        rows = [
            decode_register_instruction(0, 0, 'BAR.SYNC.DEFER_BLOCKING 0x1, 0x100'),
            decode_register_instruction(16, encode_bra(0, False, 16, 48, Control()), '@P0 BRA 0x30'),
            decode_register_instruction(32, 0, '@P1 FADD R0, R1, R2'),
            decode_register_instruction(48, 0, 'WARPGROUP.ARRIVE'),
            decode_register_instruction(64, 0, 'NOP'),
        ]
        cfg = control_flow(rows)
        one_arm, _ = issue_constraints(rows, cfg, 90, blocking_before={32})
        self.assertEqual(one_arm[64], [0])
        before_branch, _ = issue_constraints(rows, cfg, 90, blocking_before={16})
        self.assertEqual(before_branch, {16: [0]})

    def test_supported_architecture_facts(self) -> None:
        self.assertEqual(SUPPORTED_ARCHS, {90, 120})
        sm90, sm120 = arch_spec(90), arch_spec(120)
        self.assertEqual(sm90.c0_dim_offsets, (0, 4, 8, 12, 16))
        self.assertEqual(sm120.c0_dim_offsets, (0x360, 0x364, 0x368, 0x370, 0x374))
        for spec, limit, urz, life_cap, ldcu, elect in (
            (sm90, 62, 63, None, False, False), (sm120, 79, 255, 62, True, True),
        ):
            with self.subTest(arch=spec.arch):
                self.assertEqual((spec.max_encodable_ur, spec.urz_encoding), (limit, urz))
                self.assertEqual(spec.nvdisasm_ugpr_life_cap, life_cap)
                self.assertEqual(spec.use_ldcu, ldcu)
                self.assertEqual(spec.elect_uses_sm120_encoding, elect)
                self.assertEqual(spec.max_scratch_ur, 62)
                self.assertEqual(spec.stg_wait_stall, 4)
        with self.assertRaisesRegex(ValueError, 'sm_100'):
            arch_spec(100)

    def test_payload_register_limits(self) -> None:
        self.assertEqual(parse_payload_override('x=UR62', arch=90).reg_num, 62)
        for number in range(63, 80):
            payload = f'x=UR{number}-1'
            with self.subTest(number=number):
                self.assertEqual(parse_payload_override(payload, arch=120).reg_num, number)
                with self.assertRaisesRegex(ValueError, 'out of range'):
                    parse_payload_override(payload, arch=90)
        for arch in SUPPORTED_ARCHS:
            for register in ('UR80', 'UR254', 'UR255', 'R255'):
                with self.assertRaisesRegex(ValueError, 'out of range'):
                    parse_payload_override(f'x={register}', arch=arch)

    def test_sm120_high_ur_effects_follow_the_visible_life_columns(self) -> None:
        ugpr_header = ' # ' + ' '.join(str(index) for index in range(63))
        listing = ('\n.section .text.kernel,\n// | GPR | UGPR |\n'
                   f'// | # 0|{ugpr_header}|\n'
                   f'/*0000*/ MOV R0, UR79; // |   ^|{" " * len(ugpr_header)}|\n')
        image = Mock(spec=Cubin, arch=120, text=bytes(16), kernel='kernel')
        image.indirect_targets.return_value = {}
        instruction, = parse_life_listing(image, listing)
        self.assertEqual(instruction.reads, {'UR79'})
        self.assertEqual(instruction.writes, {'R0', 'UR79'})
        # A missing effect for a displayed UR still fails validation.
        with self.assertRaisesRegex(ValueError, 'omits an explicit operand'):
            parse_life_listing(image, listing.replace('UR79;', 'UR62;'))
        image.arch = 90
        with self.assertRaisesRegex(ValueError, 'omits an explicit operand'):
            parse_life_listing(image, listing)

    def test_line_resolver_uses_selected_image_arch(self) -> None:
        listing = (
            '.section .text.kernel_extra,"ax"\n/*0000*/ NOP ;\n'
            '.section .text.kernel,"ax"\n.sectioninfo @"SHI_REGISTERS=8"\n.text.kernel:\n'
            '//## File "/work/kernel.cu", line 12\n/*0000*/ NOP ;\n'
        )
        with TemporaryDirectory() as directory:
            cubin = Path(directory) / 'U.cubin'
            cubin.touch()
            point = parse_point_spec('tile=kernel.cu:12', 'mark')
            with (patch('aiket.lines.Cubin.parse') as parse,
                  patch('aiket.lines.line_info_listing', return_value=listing)):
                parse.return_value.text = bytes(16)
                parse.return_value.arch = 120
                plan = resolve_line_sites(cubin, kernel='kernel', points=[point], payload_overrides=['tile=UR79-1'])
                sites = plan['sites']
                assert isinstance(sites, list)
                self.assertEqual((sites[0]['payload_ur'], sites[0]['payload_addend']), (79, -1))
                with self.assertRaisesRegex(ValueError, 'SM120'):
                    resolve_line_sites(cubin, kernel='kernel', points=[point], payload_overrides=['tile=UR80-1'])
                parse.return_value.arch = 90
                with self.assertRaisesRegex(ValueError, 'SM90'):
                    resolve_line_sites(cubin, kernel='kernel', points=[point], payload_overrides=['tile=UR79-1'])

    def test_13bit_control_opcodes_and_direct_relocation(self) -> None:
        bit91 = 1 << 91
        # Uniform-indirect CALL.REL (0x1944) and RET.REL (0x1950) share low 12 bits with 0x944/0x950.
        with self.assertRaisesRegex(ValueError, '0x1944'):
            call_rel_target(bit91 | 0x7944, 0x100)
        with self.assertRaisesRegex(ValueError, '0x1950'):
            ret_rel_base(bit91 | 0x7950, 0x100)
        with self.assertRaisesRegex(ValueError, 'Unsupported plain BRX'):
            brx_base(bit91 | (7 << 87) | 0x7949, 0x100)
        with self.assertRaisesRegex(ValueError, '0x1802'):
            relocate_mov_imm32(bit91 | (0x20 << 32) | 0x7802, 0x20, 0x40)
        # BRA.U UPq requires bit 91 (0x1547); 0x547 without bit 91 is rejected.
        with self.assertRaisesRegex(ValueError, '0x547'):
            branch_target(0x7547, 0x100)
        # BSSY displacement is 4-byte scaled in [63:34]; non-zero low bits [33:32] fail closed.
        with self.assertRaisesRegex(ValueError, '4-byte aligned'):
            branch_target((1 << 32) | 0x7945, 0x100)
        # Qualified 13-bit direct branches (BRA.U 0x1947, BRA.U UPq 0x1547, WARPSYNC.COLLECTIVE imm 0x948) round-trip.
        for opcode13, asm in (
            (0x1947, 'BRA.U `(.L_0)'),
            (0x1547, 'BRA.U !UP0, `(.L_0)'),
            (0x948, 'WARPSYNC.COLLECTIVE 0x180'),
        ):
            base = (((opcode13 >> 12) & 1) << 91) | (7 << 12) | (opcode13 & 0xFFF)
            word = relocate_branch(base, 0x100, 0x100, 0x180)
            self.assertEqual(branch_target(word, 0x100), 0x180)
            moved = relocate_branch(word, 0x100, 0x140, 0x200)
            self.assertEqual(branch_target(moved, 0x140), 0x200)
            proj = decode_predicate_instruction(0x140, moved, asm)
            self.assertEqual(proj.target, 0x200)

    def test_sm120_compute_and_tensor_families_in_native_life_and_hazards(self) -> None:
        header = '\n.section .text.kernel,\n// | GPR | UGPR |\n// | # 0 1 2 3| # 0 1|\n'
        asm_rows = [
            ('OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.2X R0, R1, R2, R3, UPT, R1, R2, UR0', '   ^ v v v', '   v  '),
            ('MXQMMA.SF.16832.F32.E4M3.E4M3.E8M0.1X R0, R1, R2, R3, UPT, R1, R2, UR0', '   ^ v v v', '   v  '),
            ('UFFMA UR0, UR1, UR1, UR0', '          ', '   x v'),
            ('BMSK R0, R1, R2', '   ^ v v  ', '      '),
            ('FRND.F32 R0, R1', '   ^ v    ', '      '),
            ('LDGMC.E.ADD.F32.STRONG.SYS R0, [R2.64]', '   ^   v  ', '      '),
            ('REDS.ADD.U32 [R2], R1', '     v v  ', '      '),
            ('EXIT', '          ', '      '),
        ]
        listing = header + ''.join(
            f'/*{idx * 16:04x}*/ {asm}; // |{gpr}|{ugpr}|\n'
            for idx, (asm, gpr, ugpr) in enumerate(asm_rows)
        )
        words = b''.join(Control(stall=1).apply(0).to_bytes(16, 'little') for _ in asm_rows)
        image = Mock(spec=Cubin, arch=120, text=words, kernel='kernel')
        image.indirect_targets.return_value = {}
        rows = parse_life_listing(image, listing)
        self.assertEqual(len(rows), len(asm_rows))
        holds = pending_register_holds(rows)
        self.assertIn(0x70, holds)
        # Async/PC-reading/unqualified control families must remain fail-closed.
        for rejected, gpr, ugpr in (
            ('IGMMA.64x64x32.S32.S8.S8 R0, gdesc[UR0], R0, gsb0', '   x      ', '   v  '),
            ('LEPC R0', '   ^      ', '      '),
            ('BRXU UR0', '          ', '   v  '),
        ):
            with self.subTest(rejected=rejected), self.assertRaises(ValueError):
                bad_image = Mock(spec=Cubin, arch=120, text=bytes(16), kernel='kernel')
                bad_image.indirect_targets.return_value = {}
                parse_life_listing(bad_image, header + f'/*0000*/ {rejected}; // |{gpr}|{ugpr}|\n')

    def test_opcode_catalog_invariants_prevent_module_drift(self) -> None:
        # Every ordinary memory family must stay protected across all three boundaries.
        self.assertTrue(ORDINARY_LOAD_FAMILIES <= FALLTHROUGH_FAMILIES)
        self.assertTrue(ORDINARY_LOAD_FAMILIES <= ORDINARY_HAZARD_FAMILIES)
        self.assertTrue(ORDINARY_LOAD_FAMILIES <= UNBARRIERED_ASYNC_LOAD_FAMILIES)
        self.assertTrue(ORDINARY_MEM_LOAD_FAMILIES <= UNBARRIERED_MEM_FAMILIES)
        for mem_group in (ORDINARY_STORE_FAMILIES, ORDINARY_ATOMIC_FAMILIES, ORDINARY_RED_FAMILIES):
            self.assertTrue(mem_group <= FALLTHROUGH_FAMILIES)
            self.assertTrue(mem_group <= ORDINARY_HAZARD_FAMILIES)
            self.assertTrue(mem_group <= UNBARRIERED_MEM_FAMILIES)
        # LDGMC and REDS must both be covered consistently.
        self.assertIn('LDGMC', UNBARRIERED_ASYNC_LOAD_FAMILIES)
        self.assertIn('LDGMC', UNBARRIERED_MEM_FAMILIES)
        self.assertIn('REDS', UNBARRIERED_MEM_FAMILIES)
        # Async tensor and unsupported control families must never leak into ordinary sets.
        self.assertTrue(ASYNC_TENSOR_FAMILIES.isdisjoint(ORDINARY_HAZARD_FAMILIES))
        self.assertTrue(UNSUPPORTED_CONTROL_OPCODES.isdisjoint(FALLTHROUGH_FAMILIES))
        self.assertTrue(UNSUPPORTED_CONTROL_OPCODES.isdisjoint(ORDINARY_HAZARD_FAMILIES))
