from __future__ import annotations

import unittest

from aiket.isa.flow import control_flow, issue_constraints
from aiket.isa.hazards import pending_register_holds
from aiket.isa import Control
from aiket.isa.emit import encode_bra
from aiket.isa.operands import decode_register_instruction


class IssueConstraintsTests(unittest.TestCase):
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
