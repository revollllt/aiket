"""Prove lane payload lifetime and store layout independently of any kernel."""
from typing import cast

from aiket.isa import Control
from aiket.isa.emit import encode_exit, encode_lea_imm, encode_stg_ur
from aiket.placement.sites import StandaloneSite
from tests.fixtures.cubin import SpliceTestCase

CTRL = Control(stall=3)
EXIT = ('EXIT', encode_exit(7, False, CTRL))
ADD = ('FADD R0, R1, R2', CTRL.apply(1))


class GprSinkTests(SpliceTestCase):
    def test_direct_late_copy_and_snapshot(self) -> None:
        for arch in (90, 120):
            for compact in (False, True):
                for reg, first, mode in [
                    (7, ADD, 'direct'),
                    (4, ADD, 'late'),
                    (1, ADD, 'late'),  # The adjacent low half is written.
                    (7, ('FFMA R7, R7, R1, R2', CTRL.apply(2)), 'snapshot'),
                    (9, ('LDS.64 R8, [R2]', Control(write_barrier=1).apply(3)), 'snapshot'),
                ]:
                    with self.subTest(arch=arch, compact=compact, reg=reg, mode=mode):
                        site = StandaloneSite(0, 'bits', payload_register=reg, payload_addend=-1)
                        words, report = self.splice_kernel(arch, [first, ADD, ADD, EXIT], [site],
                                                           register_count=24, probe_schedule='sink',
                                                           force_compact=compact)
                        item, = cast(dict[str, list[dict[str, int]]], report['probe_schedule'])['sunk']
                        meta, = cast(list[dict[str, int]], report['sites'])
                        self.assertEqual((meta['payload_register'], meta['payload_addend']), (reg, -1))
                        low = meta['scratch_gpr']
                        self.assertEqual(low % 2, 0)
                        self.assertNotEqual(low, reg)
                        self.assertTrue(meta['coalesced_record'])
                        clock, store = item['clock_pc'] // 16, item['store_pc'] // 16
                        self.assertEqual(words[clock + 1 + int(mode == 'snapshot')], first[1])
                        self.assertEqual(low + 1 == reg, mode == 'direct')
                        copy = encode_lea_imm(low + 1, reg, 0, 0, Control(stall=1, yield_flag=False))
                        if mode == 'direct':
                            self.assertNotIn(copy, words[clock:store])
                        else:
                            pos = words.index(copy, clock + 1, store)
                            self.assertEqual(pos == clock + 1, mode == 'snapshot')
                            self.assertGreaterEqual(sum(Control.from_word(w).stall for w in words[pos:store]), 6)
                        if mode == 'snapshot':
                            self.assertEqual(Control.from_word(words[clock]).stall, 1 if reg == 7 else 8)
                        cursor = cast(list[int], report['ur_cursor_pair'])[0]
                        ctrl = Control.from_word(words[store])
                        self.assertEqual(words[store], encode_stg_ur(low, cursor, 0, meta['guard_predicate'],
                                                                    64, ctrl, arch=arch))
                        self.assertEqual(ctrl.read_barrier, meta['scoreboard_slot'])
                        self.assertEqual(Control.from_word(words[store + 1]).wait_mask, 1 << ctrl.read_barrier)

    def test_snapshot_cannot_borrow_pair_used_in_window(self) -> None:
        body = [('MOV R0, RZ', CTRL.apply(3)), ('IADD3 R2, PT, PT, R2, 0x1, RZ', CTRL.apply(2)),
                ('FFMA R6, R0, R4, R6', CTRL.apply(1)), EXIT]
        for arch in (90, 120):
            site = StandaloneSite(16, 'lane', payload_register=2)
            before, _ = self.splice_kernel(arch, body, [site], register_count=10)
            after, report = self.splice_kernel(arch, body, [site], register_count=10, probe_schedule='sink')
            self.assertEqual(before, after)
            self.assertFalse(cast(dict[str, object], report['probe_schedule'])['sunk'])

    def test_observation_cuts_and_ring_keep_immediate(self) -> None:
        for arch in (90, 120):
            for first, mode in [(ADD, 'ring'), (('@P0 FADD R0, R1, R2', CTRL.apply(1)), 'stop'),
                                (('BAR.SYNC 0x0', CTRL.apply(2)), 'stop')]:
                site = StandaloneSite(0, 'sample', payload_register=0)
                body = [first, ADD, EXIT]
                before, _ = self.splice_kernel(arch, body, [site], register_count=24, overflow_mode=mode)
                after, _ = self.splice_kernel(arch, body, [site], register_count=24, overflow_mode=mode,
                                              probe_schedule='sink')
                self.assertEqual(before, after)

    def test_stable_writeback_survives_later_clobber_without_spare_pair(self) -> None:
        # R1 can share the free R0 at the first boundary. The later update
        # would require both halves of another pair to survive the entire span.
        body = [('MOV R2, RZ', CTRL.apply(3)), ('IADD3 R1, PT, PT, R1, 0x1, RZ', CTRL.apply(2)),
                ('FFMA R6, R2, R4, R6', CTRL.apply(1)), EXIT]
        for arch in (90, 120):
            site = StandaloneSite(0, 'counter', payload_register=1)
            _, report = self.splice_kernel(arch, body, [site], register_count=10, probe_schedule='sink')
            item, = cast(dict[str, list[dict[str, int]]], report['probe_schedule'])['sunk']
            self.assertEqual(item['writeback_pc'], 16)
            meta, = cast(list[dict[str, int]], report['sites'])
            self.assertEqual((meta['scratch_gpr'], meta['probe_instruction_count']), (0, 1))
