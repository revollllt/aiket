"""Validate uniform-payload motion against decoded effects and emitted SASS."""
from typing import cast

from aiket.isa import Control
from aiket.isa.emit import encode_exit, encode_mov_r_ur, encode_stg_ur
from aiket.placement.sites import StandaloneSite
from aiket.timeline.scan import HEADER, RECORD, StandaloneScan
from tests.fixtures.cubin import SpliceTestCase

CTRL = Control(stall=3)
ADD = ('FADD R0, R1, R2', CTRL.apply(0))
EXIT = ('EXIT', encode_exit(7, False, CTRL))
COUNTER = StandaloneSite(0, 'counter', payload_ur=4)


class UniformSinkTests(SpliceTestCase):
    def test_stable_payload_combines_with_clock_after_arithmetic_and_loads(self) -> None:
        for arch in (90, 120):
            for compact in (False, True):
                for body in ([ADD, ADD, ADD, EXIT], [('LDS R2, [R8]', Control(write_barrier=1).apply(1)), EXIT]):
                    with self.subTest(arch=arch, compact=compact, first=body[0]):
                        words, report = self.splice_kernel(arch, body, [COUNTER], register_count=24,
                                                           probe_schedule='sink', force_compact=compact)
                        schedule = cast(dict[str, list[dict[str, int]]], report['probe_schedule'])
                        item, = schedule['sunk']
                        site, = cast(list[dict[str, int]], report['sites'])
                        self.assertTrue(site['coalesced_record'])
                        self.assertEqual(site['probe_instruction_count'], 1)
                        clock, store = item['clock_pc'] // 16, item['store_pc'] // 16
                        self.assertEqual(words[clock + 1], body[0][1])
                        low = site['scratch_gpr']
                        self.assertEqual(low % 2, 0)
                        mov = encode_mov_r_ur(low + 1, 4, Control(stall=1, yield_flag=False), arch=arch)
                        move_pc = words.index(mov, clock + 2, store)
                        self.assertGreaterEqual(sum(Control.from_word(w).stall for w in words[move_pc:store]), 6)
                        cursor = cast(list[int], report['ur_cursor_pair'])[0]
                        ctrl = Control.from_word(words[store])
                        self.assertEqual(words[store], encode_stg_ur(low, cursor, 0, site['guard_predicate'], 64,
                                                                    ctrl, arch=arch))
                        self.assertEqual(ctrl.read_barrier, site['scoreboard_slot'])
                        self.assertEqual(Control.from_word(words[store + 1]).wait_mask, 1 << ctrl.read_barrier)

    def test_source_overwrite_stops_motion_including_upper_register(self) -> None:
        for arch in (90, 120):
            load = 'ULDC' if arch == 90 else 'LDCU'
            for text, ur in [('UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ', 4), (f'{load}.64 UR4, c[0x0][0x20]', 5)]:
                site = StandaloneSite(0, 'sample', payload_ur=ur)
                update = (text, CTRL.apply(0))
                for prefix in ([], [ADD]):
                    with self.subTest(arch=arch, text=text, prefix=prefix):
                        body = [*prefix, update, ADD, EXIT]
                        _, report = self.splice_kernel(arch, body, [site], probe_schedule='sink', register_count=24)
                        schedule = cast(dict[str, object], report['probe_schedule'])
                        if prefix:
                            row, = cast(list[dict[str, int]], schedule['sunk'])
                            self.assertEqual(row['writeback_pc'], 16)
                        else:
                            self.assertEqual(schedule['sunk'], [])
                            self.assertIn('overwritten', cast(dict[int, str], schedule['fallback'])[1])

    def test_shared_start_preserves_addend_and_raw_payload(self) -> None:
        sites = [StandaloneSite(0, 'a start', 'a', 'start'), StandaloneSite(16, 'a end', 'a', 'end'),
                 StandaloneSite(16, 'b start', 'b', 'start', payload_ur=4, payload_addend=-1),
                 StandaloneSite(64, 'b end', 'b', 'end')]
        for arch in (90, 120):
            _, report = self.splice_kernel(arch, [ADD] * 4 + [EXIT], sites, capacity=3, register_count=24,
                                           probe_schedule='sink')
            schedule = cast(dict[str, list[dict[str, int]]], report['probe_schedule'])
            row, = schedule['sunk']
            self.assertEqual((row['site_id'], row['sample_pc']), (3, 16))
            raw = HEADER.pack(1000, 100, 0, 1200, 500, 0) + b''.join(
                RECORD.pack(clock << 6 | sid, value) for clock, sid, value in [(120, 1, 0), (200, 3, 1), (310, 4, 0)]
            ) + bytes(8)
            warp, = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1)).warps(include_events=True)
            self.assertEqual([(e.site_id, e.clock, e.raw_payload, e.payload) for e in warp.events],
                             [(1, 120, 0, 0), (2, 200, 0, 0), (3, 200, 1, 0), (4, 310, 0, 0)])
            self.assertFalse(warp.unmatched or warp.overflow)

    def test_no_even_pair_falls_back_to_original_store(self) -> None:
        body = [('MOV R0, RZ', CTRL.apply(2)), ('FFMA R6, R2, R4, R6', CTRL.apply(1)), EXIT]
        for arch in (90, 120):
            before, _ = self.splice_kernel(arch, body, [COUNTER], register_count=10)
            after, report = self.splice_kernel(arch, body, [COUNTER], register_count=10, probe_schedule='sink')
            self.assertEqual(before, after)
            self.assertFalse(cast(dict[str, object], report['probe_schedule'])['sunk'])

    def test_ineligible_records_stay_immediate(self) -> None:
        for site, mode in [(COUNTER, 'ring'), (StandaloneSite(0, 'wide', payload_ur=4, payload_width=64), 'stop'),
                           (StandaloneSite(0, 'lane', payload_register=2, payload_width=64), 'stop')]:
            body = [ADD, ADD, EXIT]
            before, _ = self.splice_kernel(120, body, [site], overflow_mode=mode, register_count=24)
            after, _ = self.splice_kernel(120, body, [site], overflow_mode=mode, register_count=24,
                                          probe_schedule='sink')
            self.assertEqual(before, after)
