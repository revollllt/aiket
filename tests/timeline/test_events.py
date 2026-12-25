from __future__ import annotations

import struct
import tempfile
import tracemalloc
import unittest
from mmap import mmap
from pathlib import Path

from aiket import load_trace, summarize_standalone_buffer
from aiket.analysis.decode import StandaloneScan, decode_standalone_buffer
from aiket.views.show import format_trace_summary
from aiket.views.pftrace import write_pftrace_from_buffer
from tests.fixtures.capture import GRID, save_capture, warp_slab
from tests.fixtures.perfetto import fields, messages


class EventsTests(unittest.TestCase):
    def test_decode_standalone_crossing_ranges_26bit_wrap_and_affine_payload(self) -> None:
        labels = [('softmax', 'start'), ('pv', 'start'), ('softmax', 'end'), ('pv', 'end')]
        sites = [dict(site_id=index, name=name, phase=phase, payload_register=223, payload_addend=-2)
                 for index, (name, phase) in enumerate(labels, 1)]
        report = dict(kernel='test_flashmla', capacity_per_warp=16, warp_header_bytes=32, warp_record_bytes=8,
                      warp_slab_bytes=160, sites=sites)
        # The first warp crosses the 26-bit wrap between its two start records.
        start = (1 << 26) - 100
        first = warp_slab(16, 3, (1_000_000, start), (1_001_000, start + 2000), [
            (1, start + 40, 7), (2, start + 240, 7), (3, start + 440, 7), (4, start + 1040, 7),
        ])
        second = warp_slab(16, 7, (1_000_000, 50_000_000), (1_002_000, 50_004_000),
                           [(1, 50_000_200, 10), (3, 50_001_000, 10)])

        decoded = decode_standalone_buffer(first + second, report, grid=(1, 1, 1), block=(64, 1, 1))
        self.assertEqual(decoded['active_warps'], 2)
        self.assertEqual(decoded['anchored_sms'], 2)
        self.assertEqual(decoded['total_events'], 6)
        self.assertEqual(decoded['total_ranges'], 3)
        self.assertEqual(decoded['unmatched_events'], 0)
        self.assertEqual(decoded['overflow_warps'], 0)
        self.assertAlmostEqual(float(decoded['effective_sm_clock_mhz']), 2000.0, places=2)

        ranges = decoded['ranges']
        assert isinstance(ranges, list)
        w0_sm = next(r for r in ranges if r['warp_index'] == 0 and r['name'] == 'softmax')
        w0_pv = next(r for r in ranges if r['warp_index'] == 0 and r['name'] == 'pv')
        w1_sm = next(r for r in ranges if r['warp_index'] == 1 and r['name'] == 'softmax')
        self.assertEqual((w0_sm['duration_sm_cycles'], w0_sm['duration_ns'], w0_sm['payload']), (400, 200, 5))
        self.assertEqual((w0_pv['duration_sm_cycles'], w0_pv['duration_ns'], w0_pv['payload']), (800, 400, 5))
        self.assertEqual((w1_sm['duration_sm_cycles'], w1_sm['duration_ns'], w1_sm['payload']), (800, 400, 8))
        self.assertEqual(w1_sm['start_ns'] - w0_sm['start_ns'], 80)

    def test_standalone_scan_rejects_non_warp_multiple_block(self) -> None:
        report = dict(kernel='k', warp_header_bytes=32, warp_record_bytes=8,
                      capacity_per_warp=4, warp_slab_bytes=64, sites=[])
        with self.assertRaises(ValueError):
            StandaloneScan(b'\x00' * 128, report, grid=(2, 1, 1), block=(16, 1, 1))

    def test_wrapped_ring_starts_at_the_oldest_surviving_pair(self) -> None:
        report = dict(kernel='ring_demo', warp_header_bytes=32, warp_record_bytes=8, capacity_per_warp=4,
                      overflow_mode='ring', warp_slab_bytes=64, sites=[
                          dict(site_id=1, name='iter', phase='start', payload_register=4, payload_addend=0),
                          dict(site_id=2, name='iter', phase='end', payload_register=4, payload_addend=0),
                      ])
        # The third pair overwrites slots 0 and 1. The head at byte 48 points to slot 2.
        raw = warp_slab(4, 7, (1_000_000, 1000), (1_006_000, 7000), [
            (1, 5000, 3), (2, 5300, 3), (1, 3000, 2), (2, 3200, 2),
        ], head=48)
        decoded = decode_standalone_buffer(raw, report, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(decoded['overflow_mode'], 'ring')
        self.assertEqual(decoded['ring_wrapped_warps'], 1)
        self.assertEqual(decoded['overflow_warps'], 0)
        self.assertEqual(decoded['unmatched_events'], 0)
        ranges = decoded['ranges']
        assert isinstance(ranges, list)
        self.assertEqual(len(ranges), 2)
        self.assertEqual([(r['payload'], r['duration_sm_cycles']) for r in ranges], [(2, 200), (3, 300)])
        summary = format_trace_summary(decoded)
        self.assertIn('NOTE: ring buffer wrapped on 1 warp(s)', summary)

    def test_sass_literal_and_omitted_payloads(self) -> None:
        sites = [dict(site_id=1, name='tile', payload_addend=3), dict(site_id=2, name='empty', payload_addend=0),
                 dict(site_id=3, name='zero', payload_addend=0, has_payload=True)]
        report = dict(kernel='slots', warp_header_bytes=32, warp_record_bytes=8,
                      capacity_per_warp=2, warp_slab_bytes=56, sites=sites)
        scan = StandaloneScan(bytes(56), report, (1, 1, 1), (32, 1, 1))
        self.assertEqual(scan.backend, 'unknown')
        self.assertEqual([site.has_payload for site in scan.sites.values()], [True, False, True])

    def test_device_calibration_and_record_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            full = load_trace(root)
            selected = load_trace(root, cta=[0, 0, 0], sm=[7], warps=[0])
            for key in ('events', 'ranges', 'warp_lifetimes'):
                self.assertEqual(selected[key], [r for r in full[key] if r['warp_index'] == 0])
            self.assertEqual(selected['inline_sync_anchors'], 4)
            self.assertEqual(selected['active_warps'], 1)
            self.assertEqual(selected['anchored_sms'], 2)
            self.assertNotIn('events', load_trace(root, warps=[], include_events=False))
            self.assertEqual(load_trace(root, cta=[2, 0, 0])['total_events'], 0)
            # Unknown site in another CTA proves pass 2 skips that slab.
            raw = bytearray((root / 'trace.bin').read_bytes())
            raw[2 * 160 + 32] |= 63
            (root / 'trace.bin').write_bytes(raw)
            self.assertEqual(load_trace(root, cta=[0, 0, 0], sm=7)['events'], selected['events'])
            with self.assertRaisesRegex(ValueError, 'Unknown site_id'):
                load_trace(root)

    def test_guard_slot_sync_and_empty_summary(self) -> None:
        report = dict(kernel='guard', capacity_per_warp=4, warp_slab_bytes=72, warp_header_bytes=32,
                      warp_record_bytes=8, overflow_mode='ring', sites=[
                          dict(site_id=1, name='loop', phase='start'), dict(site_id=2, name='loop', phase='end'),
                          dict(site_id=3, phase='mark'), dict(site_id=4, phase='sync')])
        raw = bytearray(72)
        empty = summarize_standalone_buffer(raw, report, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(empty['clock_bounds'], dict(min_ts_ns=None, max_ts_ns=None, kernel_span_ns=0))
        self.assertIsNone(empty['cta_summary']['median_cta'])
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 0, 1100, 200, 40)
        for slot, (word, payload) in enumerate([((150 << 6) | 2, 0), ((110 << 6) | 1, 0),
                                                ((120 << 6) | 3, 0), ((130 << 6) | 4, 1030), (130, 0)]):
            struct.pack_into('<II', raw, 32 + slot * 8, word, payload)
        summary = summarize_standalone_buffer(raw, report, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(summary['inline_sync_anchors'], 1)
        self.assertEqual(summary['total_events'], 3)
        self.assertEqual(summary['phase_stats']['loop']['p50_ns'], 40)
        self.assertEqual(summary['ring_wrapped_warps'], 1)

    def test_sync_free_ring_skips_empty_slots_after_wrapping(self) -> None:
        report = dict(kernel='ring', capacity_per_warp=4, warp_slab_bytes=64, warp_header_bytes=32,
                      warp_record_bytes=8, overflow_mode='ring', sites=[
                          dict(site_id=1, name='loop', phase='start'), dict(site_id=2, name='loop', phase='end')])
        raw = bytearray(64)
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 0, 1100, 200, 48)
        struct.pack_into('<II', raw, 48, (120 << 6) | 1, 0)
        struct.pack_into('<II', raw, 32, (150 << 6) | 2, 0)
        scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
        warp, = scan.warps()
        self.assertTrue(warp.wrapped)
        self.assertFalse(warp.overflow)
        self.assertEqual(warp.event_count, 2)
        self.assertEqual([(row.start, row.end, row.cycles) for row in warp.ranges], [(1020, 1050, 30)])

    def test_ring_longer_than_one_read_keeps_the_recorded_order(self) -> None:
        capacity, head = 1200, 700
        report = dict(kernel='ring', capacity_per_warp=capacity, warp_slab_bytes=32 + 8 * capacity,
                      warp_header_bytes=32, warp_record_bytes=8, overflow_mode='ring',
                      sites=[dict(site_id=1, phase='mark', name='tick', has_payload=True)])
        # Slots from the head onward are the oldest. One of them was never written.
        order = [slot for slot in (*range(head, capacity), *range(head)) if slot != 900]
        records = [(0, 0, 0)] * capacity
        for number, slot in enumerate(order):
            records[slot] = 1, 110 + number, number
        raw = warp_slab(capacity, 0, (1000, 100), (3000, 2100), records, head=32 + 8 * head)
        warp, = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1)).warps(include_events=True)
        self.assertTrue(warp.wrapped)
        self.assertEqual([event.payload for event in warp.events], list(range(len(order))))
        self.assertEqual([event.timestamp for event in warp.events], [1010 + n for n in range(len(order))])

    def test_sparse_mmap_warp_is_zero_copy_and_releases_view_before_yield(self) -> None:
        slab = 16 * 1024 * 1024
        report = dict(kernel='sparse', capacity_per_warp=(slab - 32) // 8, warp_slab_bytes=slab,
                      warp_header_bytes=32, warp_record_bytes=8, sites=[dict(site_id=1, phase='mark')])
        with mmap(-1, slab) as raw:
            struct.pack_into('<QIIQII', raw, 0, 1000, 100, 0, 1032, 132, 40)
            struct.pack_into('<II', raw, 32, (110 << 6) | 1, 0)
            scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
            warps = scan.warps(include_events=True)
            tracemalloc.start()
            try:
                for warp in warps:
                    self.assertEqual([event.timestamp for event in warp.events], [1010])
                    break
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 256 * 1024)
            struct.pack_into('<II', raw, 32, (110 << 6) | 63, 0)
            with self.assertRaisesRegex(ValueError, 'Unknown site_id 63'):
                next(scan.warps())
        # The iterator stays suspended until after the mmap closes.
        warps.close()

    def test_stop_sink_detects_dropped_events_and_preserves_neighbor(self) -> None:
        capacity = 4
        limit_bytes = 32 + 8 * capacity
        block = (32, 1, 1)
        epoch = (1 << 32) + 1000
        neighbor_header = (epoch + 500, 1000, 8, epoch + 700, 1200, 0)
        for layout, straddle, dropped, expected_overflow in (
            ('bounded', False, False, 0), ('bounded', False, True, 1),
            ('bounded', True, False, 0), ('bounded', True, True, 1),
            ('legacy', False, False, 1),
        ):
            with self.subTest(layout=layout, straddle=straddle, dropped=dropped):
                padding = (24 if straddle else 8) if layout == 'bounded' else 0
                slab = limit_bytes + padding
                sites = [dict(site_id=1, name='point', phase='mark', payload_register=5)]
                if straddle:
                    sites.append(dict(site_id=2, name='anchor', phase='sync'))
                report = dict(kernel='stop', capacity_per_warp=capacity, warp_slab_bytes=slab, warp_header_bytes=32,
                              warp_record_bytes=8, overflow_mode='stop', sites=sites)
                raw = bytearray(2 * slab)
                struct.pack_into('<QIIQII', raw, 0, epoch, 100, 7, epoch + 260, 200, 0)
                struct.pack_into('<QIIQII', raw, slab, *neighbor_header)
                retained_marks = capacity - int(straddle)
                for slot in range(retained_marks):
                    struct.pack_into('<II', raw, 32 + 8 * slot, ((110 + 10 * slot) << 6) | 1, slot + 10)
                if straddle:
                    sync_ts = epoch + 80
                    struct.pack_into('<IIII', raw, limit_bytes - 8, (140 << 6) | 2,
                                     sync_ts & 0xFFFFFFFF, 140, sync_ts >> 32)
                if dropped and straddle:
                    # A dropped sync fills the last two slots after the retained continuation.
                    struct.pack_into('<IIII', raw, limit_bytes + 8, (150 << 6) | 2, 1120, 150, 1)
                elif dropped:
                    # An unknown site ID in the sink must never be decoded as an event.
                    struct.pack_into('<I', raw, limit_bytes, (150 << 6) | 63)
                scan = StandaloneScan(raw, report, GRID, block)
                self.assertEqual(scan.headers[1], neighbor_header)
                full = decode_standalone_buffer(raw, report, grid=GRID, block=block)
                summary = summarize_standalone_buffer(raw, report, grid=GRID, block=block)
                self.assertEqual(full['overflow_warps'], expected_overflow)
                self.assertEqual(summary['overflow_warps'], expected_overflow)
                self.assertEqual(full['active_warps'], 2)
                self.assertEqual(full['total_events'], retained_marks)
                self.assertEqual([event['payload'] for event in full['events']], list(range(10, 10 + retained_marks)))
                self.assertEqual(full['inline_sync_anchors'], int(straddle))
                if straddle:
                    self.assertEqual(struct.unpack_from('<II', raw, limit_bytes), (140, sync_ts >> 32))
                    self.assertEqual([event['ts_ns'] for event in full['events']], [epoch + 20, epoch + 40, epoch + 60])
                if dropped:
                    with tempfile.TemporaryDirectory() as directory:
                        output = Path(directory) / 'stop.pftrace'
                        counts = write_pftrace_from_buffer(raw, report, output, grid=GRID, block=block)
                        self.assertEqual(len(messages(fields(output.read_bytes()), 1)), counts['packets'])

    def test_legacy_stop_final_sync_without_continuation_overflows(self) -> None:
        capacity = 2
        slab = 32 + 8 * capacity
        block = (32, 1, 1)
        raw = bytearray(2 * slab)
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 7, 1200, 300, 0)
        struct.pack_into('<IIII', raw, 32, (120 << 6) | 1, 0, (140 << 6) | 2, 1040)
        # The second warp starts exactly where the missing continuation would be.
        struct.pack_into('<QIIQII', raw, slab, 2000, 1000, 8, 2200, 1200, 0)
        report = dict(kernel='legacy', capacity_per_warp=capacity, warp_slab_bytes=slab,
                      warp_header_bytes=32, warp_record_bytes=8, overflow_mode='stop',
                      sites=[dict(site_id=1, phase='mark'), dict(site_id=2, phase='sync')])
        for decode in (decode_standalone_buffer, summarize_standalone_buffer):
            with self.subTest(decode=decode.__name__):
                result = decode(raw, report, grid=GRID, block=block)
                self.assertEqual(result['overflow_warps'], 1)
                self.assertEqual(result['inline_sync_anchors'], 0)
                self.assertEqual(result['active_warps'], 2)
                self.assertEqual(result['total_events'], 1)

    def test_range_retains_initial_uniform_value_across_increment(self) -> None:
        raw = warp_slab(4, 1, (1_000_000, 1000), (1_001_000, 2000), [(1, 1100, 7), (2, 1250, 8)])
        meta = dict(kernel='k', warp_header_bytes=32, warp_record_bytes=8, capacity_per_warp=4,
                    warp_slab_bytes=64, sites=[
                        dict(site_id=1, name='phase', phase='start', payload_ur=4, payload_addend=0),
                        dict(site_id=2, name='phase', phase='end', payload_ur=4, payload_addend=-1),
                    ])
        decoded = decode_standalone_buffer(raw, meta, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual([(event['raw_payload'], event['payload']) for event in decoded['events']],
                         [(7, 7), (8, 7)])
        self.assertEqual(decoded['ranges'][0]['payload'], 7)

    def test_literal_is_recovered_from_site_metadata(self) -> None:
        raw = warp_slab(2, 1, (1_000_000, 1000), (1_001_000, 2000), [(1, 1100, 0)])
        meta = dict(kernel='nested', warp_header_bytes=32, warp_record_bytes=8, capacity_per_warp=2,
                    warp_slab_bytes=48, sites=[dict(site_id=1, name='stage_id', phase='mark', payload_addend=3)])
        decoded = decode_standalone_buffer(raw, meta, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(decoded['events'][0]['payload'], 3)
