from __future__ import annotations

import struct
from typing import cast

from aiket.isa import (
    Control, Instruction, branch_target, brx_base, call_rel_target, decode_predicate_instruction, encode_nop,
    relocate_branch, relocate_brx, relocate_call_rel, relocate_mov_imm32, relocate_ret_rel, ret_rel_base,
)
from aiket.isa.emit import encode_bra, encode_exit
from aiket.placement.sites import StandaloneSite
from tests.fixtures.cubin import SpliceTestCase


class RelocationTests(SpliceTestCase):
    def test_native_warpsync_all_is_fallthrough(self) -> None:
        body = [('WARPSYNC.ALL', encode_nop(Control())), ('EXIT', encode_exit(7, False, Control()))]
        listing = ('\n.section .text.k,\n// | GPR | PRED |\n// | # 0| # 0|\n'
                   '/*0000*/ WARPSYNC.ALL; // |    |    |\n/*0010*/ EXIT; // |    |    |')
        _, report = self.splice_kernel(90, body, [], native_listing=listing)
        self.assertEqual(report['exits'][0]['original_pc'], 16)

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

    def test_split_displacement_preserves_the_register_and_control_fields(self) -> None:
        # PC 0x1000, next instruction 0x1010. +0x410 and -0x410 span both parts of the field.
        for word, relocate, target in (
            (0x7947, relocate_branch, branch_target),
            (0x7944, relocate_call_rel, call_rel_target),
            (0x7950, relocate_ret_rel, ret_rel_base),
            ((7 << 87) | (4 << 24) | 0x7949, relocate_brx, brx_base),
        ):
            with self.subTest(opcode=hex(word & 0xfff)):
                original = Control(stall=3, wait_mask=5).apply(word)
                forward = relocate(original, 0x1000, 0x1000, 0x1420)
                backward = relocate(forward, 0x1000, 0x1000, 0xc00)
                self.assertEqual(forward, original | (0x04 << 16) | (1 << 34))
                self.assertEqual(backward, original | (0xfc << 16) | (0xfffffffffffe << 34))
                self.assertEqual(target(backward, 0x1000), 0xc00)

    def test_disabled_branch_relocated_and_disabled_exit_has_no_anchor(self) -> None:
        ctrl = Control(stall=1, yield_flag=False)
        body = [('@!PT BRA 0x20', encode_bra(7, True, 0, 32, ctrl)),
                ('@!PT EXIT', encode_exit(7, True, ctrl)), ('@PT EXIT', encode_exit(7, False, ctrl))]
        words, report = self.splice_kernel(90, body, [StandaloneSite(16, 'mark')])
        exits = cast(list[dict[str, object]], report['exits'])
        self.assertEqual([entry['original_pc'] for entry in exits], [32])
        self.assertEqual(report['cold_exit_stub_count'], 0)
        branch_pc = 16 * cast(int, report['init_instruction_count'])
        target = branch_target(words[branch_pc//16], branch_pc)
        dead_exit_pc = words.index(body[1][1]) * 16
        self.assertEqual(target, dead_exit_pc + 16)

    def test_constant_true_branch_skips_unreachable_exit_anchor(self) -> None:
        ctrl = Control(stall=1, yield_flag=False)
        dead_exit = encode_exit(7, False, Control(stall=3, yield_flag=False))
        body = [('@PT BRA 0x20', encode_bra(7, False, 0, 32, ctrl)),
                ('EXIT', dead_exit), ('EXIT', encode_exit(7, False, ctrl))]
        words, report = self.splice_kernel(90, body, [StandaloneSite(32, 'mark')])
        exits = cast(list[dict[str, object]], report['exits'])
        self.assertEqual([entry['original_pc'] for entry in exits], [32])
        self.assertEqual(report['cold_exit_stub_count'], 0)
        branch_index = cast(int, report['init_instruction_count'])
        self.assertEqual(words[branch_index + 1], dead_exit)
        self.assertEqual(branch_target(words[branch_index], branch_index * 16), (branch_index + 2) * 16)

    def test_break_decode_and_brx_relocation_round_trip(self) -> None:
        """Verify SM90 BREAK fallthrough decode and plain BRX base relocation."""

        brk = decode_predicate_instruction(0x14A80, 0, '@P0 BREAK B4 ;')
        self.assertEqual((brk.opcode, brk.flow, brk.predicate, brk.barrier), ('BREAK', 'fallthrough', 'P0', 4))
        self.assertEqual(brk.reads, frozenset({'P0'}))
        self.assertEqual(brk.writes, frozenset())
        with self.assertRaises(ValueError):
            decode_predicate_instruction(0x100, 0, 'BREAK R4 ;')

        # Real observed CUDA 13.1 SM90a word for `/*08a0*/ BRX R4 -0x8b0 ;`
        k02_brx = (0x000FEA000383FFFF << 64) | 0xFFFFFFF404D47949
        self.assertEqual(brx_base(k02_brx, 0x8A0), 0)
        relocated = relocate_brx(k02_brx, 0x8A0, 0xA70, 0)
        self.assertEqual(brx_base(relocated, 0xA70), 0)
        self.assertEqual((relocated >> 24) & 255, 4)
        self.assertEqual(Control.from_word(relocated), Control.from_word(k02_brx))

    def test_brx_jump_table_plan_and_constant2_rewrite(self) -> None:
        """Verify strict c[0x2] jump-table qualification and int32 rewrite."""
        from aiket.isa.elf import Cubin, NvAttribute, Section, encode_attributes
        from aiket.instrumentation.relocation import plan_brx_jump_tables

        k02_brx = (0x000FEA000383FFFF << 64) | 0xFFFFFFF404D47949
        # EIATTR 0x34: pc=0x8a0, flags=0, count=3, targets=[0x41f0, 0x08b0, 0xab70]
        attr34 = struct.pack('<6I', 0x8A0, 0, 3, 0x41F0, 0x08B0, 0xAB70)
        info_data = encode_attributes([NvAttribute(4, 0x34, attr34)])
        c2_data = struct.pack('<3i', 0x41F0, 0x08B0, 0xAB70)
        sections = [
            Section(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b'', ''),
            Section(0, 0x70000000, 0, 0, 0, len(info_data), 0, 0, 4, 0, info_data, '.nv.info.k'),
            Section(0, 1, 2, 0, 0, len(c2_data), 0, 0, 4, 0, c2_data, '.nv.constant2.k'),
        ]
        cubin = Cubin(b'', 'k', sections, 0, 1, 0, 0, 0, 90, 168, 0x210, 0x10, 0)
        rows = [
            Instruction(0x880, 0, 'LDC R4, c[0x2][R3]', frozenset({'R3'}), frozenset({'R4'}), None, None, 'fallthrough', 'LDC'),
            Instruction(0x890, 0, 'SHF.R.S32.HI R5, RZ, 0x1f, R4', frozenset({'R4'}), frozenset({'R5'}), None, None, 'fallthrough', 'SHF.R.S32.HI'),
            Instruction(0x8A0, k02_brx, 'BRX R4 -0x8b0', frozenset({'R4', 'R5'}), frozenset(), None, None, 'branch', 'BRX', None, (0x41F0, 0x08B0, 0xAB70)),
        ]
        plans = plan_brx_jump_tables(cubin, rows, {0x880: {0x890}, 0x890: {0x8A0}, 0x8A0: {0x41F0, 0x08B0, 0xAB70}})
        self.assertIn(0x8A0, plans)
        plan = plans[0x8A0]
        self.assertEqual((plan.old_base, plan.constant2_index, plan.table_byte_offset), (0, 2, 0))
        self.assertEqual(plan.table_targets, (0x41F0, 0x08B0, 0xAB70))
        cubin.rewrite_constant2_words(2, {0: 0x4410, 4: 0x0A80, 8: 0xAEA0})
        self.assertEqual(struct.unpack('<3i', cubin.sections[2].data), (0x4410, 0x0A80, 0xAEA0))

        # Tampering with a constant2 word must cause fail-closed rejection.
        cubin.rewrite_constant2_words(2, {4: 0xDEAD0})
        with self.assertRaises(ValueError):
            plan_brx_jump_tables(cubin, rows, {0x880: {0x890}, 0x890: {0x8A0}, 0x8A0: {0x41F0, 0x08B0, 0xAB70}})

    def test_call_rel_ret_rel_and_return_pc_mov_relocation(self) -> None:
        """Verify K08-observed SM90 CALL.REL.NOINC / RET.REL.NODEC / MOV imm32 relocation."""
        from aiket.isa.flow import control_flow
        from aiket.instrumentation.relocation import plan_call_rel_returns

        k08_mov = (0x000FCE0000000F00 << 64) | 0x00003910000E7802
        k08_call = (0x000FEA0003C00000 << 64) | 0x0000013800247944
        k08_ret = (0x002FEA0003C3FFFF << 64) | 0xFFFFFE880AC07950

        self.assertEqual(call_rel_target(k08_call, 0x3900), 0x171A0)
        self.assertEqual(ret_rel_base(k08_ret, 0x174F0), 0x0)

        rel_call = relocate_call_rel(k08_call, 0x3900, 0x3A20, 0x17310)
        self.assertEqual(call_rel_target(rel_call, 0x3A20), 0x17310)
        self.assertEqual(Control.from_word(rel_call), Control.from_word(k08_call))

        rel_ret = relocate_ret_rel(k08_ret, 0x174F0, 0x17660, 0x0)
        self.assertEqual(ret_rel_base(rel_ret, 0x17660), 0x0)
        self.assertEqual(Control.from_word(rel_ret), Control.from_word(k08_ret))

        rel_mov = relocate_mov_imm32(k08_mov, 0x3910, 0x3A30)
        self.assertEqual((rel_mov >> 32) & 0xFFFFFFFF, 0x3A30)
        self.assertEqual(rel_mov & 0xFFFFFFFF, k08_mov & 0xFFFFFFFF)

        p_call = decode_predicate_instruction(0x3900, k08_call, 'CALL.REL.NOINC `(slowpath) ;')
        p_ret = decode_predicate_instruction(0x174F0, k08_ret, 'RET.REL.NODEC R10 `(base) ;')
        from aiket.isa.operands import decode_register_instruction
        self.assertEqual(decode_register_instruction(0x174F0, k08_ret, p_ret.text).reads, {'R10', 'R11'})
        self.assertEqual(decode_register_instruction(0x3900, k08_call, p_call.text).reads, set())
        self.assertEqual((p_call.flow, p_call.target), ('call_rel', 0x171A0))
        self.assertEqual((p_ret.flow, p_ret.target), ('ret_rel', None))

        mov_ret = relocate_mov_imm32(k08_mov, 0x3910, 0x20)
        call_30 = relocate_call_rel(k08_call, 0x3900, 0x10, 0x30)
        ret_40 = relocate_ret_rel(k08_ret, 0x174F0, 0x40, 0x0)
        rows = [
            Instruction(0x00, mov_ret, 'MOV R14, 0x20', frozenset(), frozenset({'R14'}), None, None, 'fallthrough', 'MOV'),
            Instruction(0x10, call_30, 'CALL.REL.NOINC `(sub)', frozenset(), frozenset(), None, 0x30, 'call_rel', 'CALL.REL.NOINC'),
            Instruction(0x20, 0, 'EXIT', frozenset(), frozenset(), None, None, 'exit', 'EXIT'),
            Instruction(0x30, 0, 'MOV R10, R14', frozenset({'R14'}), frozenset({'R10'}), None, None, 'fallthrough', 'MOV'),
            Instruction(0x40, ret_40, 'RET.REL.NODEC R10 `(k)', frozenset({'R10', 'R11'}), frozenset(), None, None, 'ret_rel', 'RET.REL.NODEC'),
        ]
        succ = control_flow(rows)
        self.assertEqual(succ[0x10], {0x30})
        self.assertEqual(succ[0x40], {0x20})
        self.assertEqual(plan_call_rel_returns(rows, succ), {0x00: 0x20})

        rows_missing = [
            Instruction(0x00, 0, 'NOP', frozenset(), frozenset(), None, None, 'fallthrough', 'NOP'),
            *rows[1:],
        ]
        with self.assertRaises(ValueError):
            plan_call_rel_returns(rows_missing, succ)

    def test_conditional_exit_preserves_high_bits_when_redirected(self) -> None:
        control = Control(stall=4, reuse=1)
        conditional = encode_exit(0, False, control) | (5 << 125)
        body = [('@P0 EXIT', conditional), ('EXIT', encode_exit(7, False, Control()))]
        words, _ = self.splice_kernel(90, body, [StandaloneSite(0, 'before')])
        branch, = [word for word in words if word & 0xfff == 0x947]
        self.assertEqual(branch >> 105, conditional >> 105)

    def test_unconditional_exit_drains_scoreboard_held_predicate(self) -> None:
        # Define P0..P6 after entry, then hold all seven via explicit LDGSTS read barriers before EXIT.
        defs = [(f'ISETP.EQ.AND P{p}, PT, R0, RZ, PT', encode_nop(Control())) for p in range(7)]
        holds = [
            (f'LDGSTS.E.BYPASS.128 [R4], desc[UR0][R8.64], P{p}',
             encode_nop(Control(stall=1, read_barrier=p % 5)))
            for p in range(7)
        ]
        body = defs + holds + [('EXIT', encode_exit(7, False, Control()))]
        words, report = self.splice_kernel(90, body, [])
        exits = cast(list[dict[str, object]], report['exits'])
        self.assertEqual(len(exits), 1)
        guard_pred = cast(int, exits[0]['guard_predicate'])
        # ELECT preceding EXIT must wait on the scoreboard slot holding guard_pred.
        elect_word = words[cast(int, report['init_instruction_count']) + 14]
        self.assertTrue(Control.from_word(elect_word).wait_mask & (1 << (guard_pred % 5)))
