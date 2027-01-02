"""Exercise END/START sharing from spliced cubin to decoded events."""
from dataclasses import replace
from typing import cast

from aiket.analysis.fidelity import describe_probe_schedule
from aiket.instrumentation.schedule import PROBE_SCHEDULES
from aiket.isa import Control, encode_nop
from aiket.isa.emit import encode_exit
from aiket.placement.sites import SITE_ID_BITS, StandaloneSite
from aiket.timeline.scan import HEADER, RECORD, StandaloneScan
from tests.fixtures.cubin import SpliceTestCase


def _scan(report: dict[str, object], slots: list[tuple[int, int]]) -> StandaloneScan:
    buf = bytearray(cast(int, report['warp_slab_bytes']))
    HEADER.pack_into(buf, 0, 1000, 100, 0, 2000, 1100, 0)
    for i, (word, payload) in enumerate(slots):
        RECORD.pack_into(buf, HEADER.size + i * RECORD.size, word, payload)
    return StandaloneScan(buf, report, (1, 1, 1), (32, 1, 1))


class SharedEndStartTests(SpliceTestCase):
    def setUp(self) -> None:
        ctrl = Control(stall=1)
        self.body = [('NOP', encode_nop(ctrl))] * 4 + [('EXIT', encode_exit(7, False, ctrl))]
        self.sites = [
            StandaloneSite(0, 'a start', 'a', 'start', payload_register=3),
            StandaloneSite(16, 'a end', 'a', 'end'),
            StandaloneSite(16, 'b start', 'b', 'start', payload_ur=4, payload_addend=-1),
            StandaloneSite(32, 'b end', 'b', 'end'),
        ]
        self.slots = [(120 << SITE_ID_BITS | 1, 9), (150 << SITE_ID_BITS | 3, 1), (200 << SITE_ID_BITS | 4, 0)]

    def test_one_physical_probe_retains_two_endpoints_and_start_payload(self) -> None:
        for arch in (90, 120):
            for compact in (False, True):
                with self.subTest(arch=arch, compact=compact):
                    words, report = self.splice_kernel(arch, self.body, self.sites, capacity=3, force_compact=compact)
                    single, _ = self.splice_kernel(arch, self.body, [self.sites[0], *self.sites[2:]],
                                                   capacity=3, force_compact=compact)
                    self.assertEqual(len(words), len(single))
                    shared = {'physical_site_id': 3, 'logical_site_ids': [2, 3]}
                    self.assertEqual(report['record_encoding'], {
                        'version': 1, 'kind': 'shared_end_start', 'shared_boundaries': [shared],
                    })
                    schedule = cast(dict[str, object], report['probe_schedule'])
                    self.assertEqual(schedule['requested'], 'immediate')
                    self.assertEqual(schedule['shared_boundaries'], [dict(shared, original_pc=16)])
                    layout = cast(dict[str, dict[int, tuple[int, int]]], report['probe_layout'])
                    self.assertEqual(layout['spans'][2], layout['spans'][3])
                    self.assertEqual(layout['spans'][3], layout['insertions'][16])
                    warp = next(_scan(report, self.slots).warps(include_events=True, visit_order=True))
                    self.assertEqual([(e.site_id, e.clock, e.raw_payload, e.payload) for e in warp.events],
                                     [(1, 120, 9, 9), (2, 150, 0, 0), (3, 150, 1, 0), (4, 200, 0, 0)])
                    self.assertEqual([(r.name, r.cycles, r.payload) for r in warp.ranges], [('a', 30, 9), ('b', 50, 0)])
                    self.assertEqual(warp.ranges[0].end, warp.ranges[1].start)
                    self.assertEqual((warp.range_start_order, warp.range_end_order), ([1, 3], [2, 4]))
                    self.assertEqual((warp.event_count, warp.unmatched, warp.overflow), (4, 0, False))
                    overflow = _scan(report, [*self.slots, self.slots[0]])
                    self.assertTrue(next(overflow.warps()).overflow)

    def test_consecutive_ranges_keep_distinct_payloads_and_site_counts(self) -> None:
        sites = [*self.sites, StandaloneSite(32, 'c start', 'c', 'start', payload_addend=7),
                 StandaloneSite(48, 'c end', 'c', 'end')]
        _, report = self.splice_kernel(120, self.body, sites, capacity=4)
        self.assertIn('shared boundaries 2', describe_probe_schedule(report) or '')
        scan = _scan(report, [*self.slots[:2], (200 << SITE_ID_BITS | 5, 0), (290 << SITE_ID_BITS | 6, 0)])
        warp = next(scan.warps(include_events=True))
        self.assertEqual(warp.site_counts, dict.fromkeys(range(1, 7), 1))
        self.assertEqual([e.payload for e in warp.events], [9, 0, 0, 0, 7, 0])
        self.assertEqual([(r.name, r.cycles, r.payload) for r in warp.ranges],
                         [('a', 30, 9), ('b', 50, 0), ('c', 90, 7)])
        self.assertFalse(warp.overflow)

    def test_mixed_width_slots_and_gpr_payload(self) -> None:
        sites = [*self.sites, StandaloneSite(48, 'address', payload_register=2, payload_width=64),
                 StandaloneSite(64, 'anchor', phase='sync')]
        sites[2] = replace(sites[2], payload_register=5, payload_ur=None, payload_addend=6)
        _, report = self.splice_kernel(120, self.body, sites, capacity=7)
        scan = _scan(report, [*self.slots, (250 << SITE_ID_BITS | 5, 12), (7, 0),
                              (300 << SITE_ID_BITS | 6, 1200), (300, 0)])
        warp = next(scan.warps(include_events=True))
        self.assertEqual(scan.sync_count, 1)
        self.assertEqual([e.raw_payload for e in warp.events], [9, 0, 1, 0, (7 << 32) | 12])
        self.assertEqual(warp.ranges[1].payload, 7)
        self.assertFalse(warp.overflow)

    def test_start_without_payload_and_literal_zero_remain_distinct(self) -> None:
        for addend in (None, 0):
            with self.subTest(addend=addend):
                sites = self.sites.copy()
                sites[2] = replace(sites[2], payload_ur=None, payload_addend=addend)
                _, report = self.splice_kernel(90, self.body, sites)
                scan = _scan(report, [self.slots[0], (150 << SITE_ID_BITS | 3, 0), self.slots[2]])
                self.assertFalse(scan.sites[2].has_payload)
                self.assertEqual(scan.sites[3].has_payload, addend is not None)
                self.assertEqual(next(scan.warps()).unmatched, 0)

    def test_all_schedules_share_before_payload_fallback(self) -> None:
        for arch in (90, 120):
            for mode in PROBE_SCHEDULES:
                with self.subTest(arch=arch, mode=mode):
                    _, report = self.splice_kernel(arch, self.body, self.sites, capacity=3, probe_schedule=mode)
                    schedule = cast(dict[str, object], report['probe_schedule'])
                    self.assertEqual(schedule['requested'], mode)
                    self.assertNotIn(2, cast(dict[int, str], schedule['fallback']))
                    self.assertIn('shared boundaries 1', describe_probe_schedule(report) or '')
                    warp = next(_scan(report, self.slots).warps(include_events=True))
                    self.assertEqual([(e.site_id, e.clock, e.raw_payload, e.payload) for e in warp.events],
                                     [(1, 120, 9, 9), (2, 150, 0, 0), (3, 150, 1, 0), (4, 200, 0, 0)])

    def test_physical_shared_clock_can_participate_in_writeback(self) -> None:
        sites = [replace(s, payload_register=None, payload_ur=None, payload_addend=None) for s in self.sites]
        sites[-1] = replace(sites[-1], original_pc=48)
        body = [('FADD R0, R1, R2', Control(stall=4).apply(0))] * 4 + self.body[4:]
        for mode in ('sink', 'deferred', 'interleaved'):
            with self.subTest(mode=mode):
                _, report = self.splice_kernel(90, body, sites, probe_schedule=mode, register_count=32)
                layout = cast(dict[str, dict[int, tuple[int, int]]], report['probe_layout'])
                self.assertEqual(layout['spans'][2], layout['spans'][3])
                schedule = cast(dict[str, list[dict[str, object]]], report['probe_schedule'])
                if mode == 'sink':
                    self.assertEqual([item['site_id'] for item in schedule['sunk']], [3, 4])
                else:
                    self.assertEqual(schedule['pairs'][0]['site_ids'], [1, 3])
                warp = next(_scan(report, [(word, 0) for word, _ in self.slots]).warps(include_events=True))
                self.assertEqual([e.site_id for e in warp.events], [1, 2, 3, 4])

    def test_sm120_sink_moves_store_past_arithmetic_and_keeps_clock(self) -> None:
        ctrl = Control(stall=4)
        math = [('FFMA R4, R3, R4, R2', ctrl.apply(1)), ('MOV R2, R4', ctrl.apply(2))]
        body = [*math, ('EXIT', encode_exit(7, False, ctrl))]
        for compact in (True, False):
            with self.subTest(compact=compact):
                words, report = self.splice_kernel(120, body, [StandaloneSite(0, 'sample')],
                                                   register_count=20, probe_schedule='sink', force_compact=compact)
                schedule = cast(dict[str, list[dict[str, int]]], report['probe_schedule'])
                item, = schedule['sunk']
                self.assertEqual((item['sample_pc'], item['elect_pc'], item['writeback_pc']), (0, 16, 32))
                clock = item['clock_pc'] // 16
                store = item['store_pc'] // 16
                self.assertEqual(words[clock + 1], math[0][1])
                self.assertEqual(words[clock + 3], math[1][1])
                layout = cast(dict[str, dict[int, tuple[int, int]]], report['probe_layout'])
                self.assertEqual(layout['spans'][1], (clock * 16, 1))
                self.assertGreaterEqual(sum(Control.from_word(w).stall for w in words[clock + 2:store]), 14)
                sites = cast(list[dict[str, int]], report['sites'])
                self.assertEqual(Control.from_word(words[store]).read_barrier, sites[0]['scoreboard_slot'])
        blocked_body = [('STG.E [R6.64], R2', ctrl.apply(3)), *body]
        _, blocked = self.splice_kernel(120, blocked_body, [StandaloneSite(0, 'store')], register_count=20, probe_schedule='sink')
        self.assertFalse(cast(dict[str, object], blocked['probe_schedule'])['sunk'])

    def test_unsafe_boundaries_remain_separate(self) -> None:
        _, end, start, _ = self.sites
        for mode, sites in (
            ('ring', [end, start]),
            ('stop', [end, replace(start, original_pc=32)]),
            ('stop', [end, replace(start, payload_width=64)]),
            ('stop', [replace(end, payload_addend=0), start]),
            ('stop', [end, replace(start, name=end.name)]),
            ('stop', [start, end]),
            ('stop', [end, StandaloneSite(16, 'mark'), start]),
        ):
            with self.subTest(mode=mode, sites=sites):
                _, report = self.splice_kernel(90, self.body, sites, overflow_mode=mode)
                self.assertNotIn('record_encoding', report)

    def test_identically_shifted_sites_stay_separate(self) -> None:
        ctrl = Control(stall=1)
        moves = [(f'MOV R{r}, RZ', ctrl.apply(0)) for r in range(4)]
        # All four usable GPRs remain held at 0x60. The first MOV releases R0 at 0x70.
        body = [*moves, ('STS.128 [RZ], R0', ctrl.apply(0)), ('BAR.SYNC.DEFER_BLOCKING 0x0', ctrl.apply(0)),
                *moves, ('EXIT', encode_exit(7, False, ctrl))]
        sites = [replace(s, original_pc=pc, payload_register=None)
                 for s, pc in zip(self.sites, (0, 96, 96, 160), strict=True)]
        _, report = self.splice_kernel(90, body, sites, register_count=6, window_shift=1)
        self.assertEqual(report['window_shifted_sites'], 2)
        self.assertNotIn('record_encoding', report)

    def test_invalid_sharing_metadata_is_rejected(self) -> None:
        _, report = self.splice_kernel(120, self.body, self.sites)
        for leader, members in ((2, [2, 3]), (3, [1, 3]), (3, [2, 3, 4]), (3, [2, 61])):
            with self.subTest(leader=leader, members=members), self.assertRaises(ValueError):
                mapping = {'physical_site_id': leader, 'logical_site_ids': members}
                encoding = {'version': 1, 'kind': 'shared_end_start', 'shared_boundaries': [mapping]}
                _scan(dict(report, record_encoding=encoding), self.slots)
        scan = _scan(report, [(150 << SITE_ID_BITS | 2, 0)])
        with self.assertRaisesRegex(ValueError, 'Unexpected physical END'):
            next(scan.warps())
