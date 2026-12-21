from __future__ import annotations

import json
import struct
import tempfile
import unittest
from itertools import accumulate
from pathlib import Path

from aiket.calibration import AnchorCalibrator, ClockAnchor
from aiket.decode import MASK26, StandaloneScan, collect_trace, decode_standalone_buffer
from aiket.views.pipeline import build_pipeline_view
from aiket.report import export_report
from aiket.site_format import SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES
from tests.fixtures.capture import GRID, report_json


class ClockTests(unittest.TestCase):
    def test_inline_sync_anchor_tracks_multi_wrap_and_dvfs_shift(self) -> None:
        """Verify 2-slot inline sync anchor calibrates DVFS shift + >67M-cycle wrap."""
        capacity = 16
        slab_bytes = WARP_HEADER_BYTES + capacity * WARP_RECORD_BYTES
        report: dict[str, object] = {
            'kernel': 'long_persistent',
            'capacity_per_warp': capacity,
            'warp_slab_bytes': slab_bytes,
            'warp_header_bytes': WARP_HEADER_BYTES,
            'warp_record_bytes': WARP_RECORD_BYTES,
            'sites': [
                {'site_id': 1, 'name': 'phase_a', 'phase': 'start', 'payload_register': None, 'payload_addend': 0},
                {'site_id': 2, 'name': 'phase_a', 'phase': 'end', 'payload_register': None, 'payload_addend': 0},
                {'site_id': 3, 'name': 'loop_sync', 'phase': 'sync', 'payload_register': None, 'payload_addend': 0},
            ],
        }
        buf = bytearray(slab_bytes)
        # Segment 1 (entry -> sync): 2000 MHz (0.5 ns/cyc), spans 40,000,000 cycles = 20,000,000 ns
        # Segment 2 (sync -> exit):  1000 MHz (1.0 ns/cyc), spans 40,000,000 cycles = 40,000,000 ns
        # Total span = 80,000,000 cycles (> 2^26 = 67,108,864 cycles!)
        entry_sm = 10_000_000
        entry_gt = 5_000_000_000
        sync_sm = entry_sm + 40_000_000
        sync_gt = entry_gt + 20_000_000
        exit_sm = sync_sm + 40_000_000
        exit_gt = sync_gt + 40_000_000
        struct.pack_into('<QIIQII', buf, 0, entry_gt, entry_sm, 3, exit_gt, exit_sm, 0)

        def pack_rec(slot: int, sid: int, sm32: int, pay: int = 0) -> None:
            word0 = (((sm32 & 0x03FFFFFF) << SITE_ID_BITS) | sid) & 0xFFFFFFFF
            struct.pack_into('<II', buf, WARP_HEADER_BYTES + slot * WARP_RECORD_BYTES, word0, pay)

        # Range 1 in 2000 MHz regime: 1000 cycles -> 500 ns
        pack_rec(0, 1, entry_sm + 5_000)
        pack_rec(1, 2, entry_sm + 6_000)
        # 2-slot inline sync anchor at slot 2..3
        sync_tag = (((sync_sm & 0x03FFFFFF) << SITE_ID_BITS) | 3) & 0xFFFFFFFF
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 2 * WARP_RECORD_BYTES, sync_tag, sync_gt & 0xFFFFFFFF)
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 3 * WARP_RECORD_BYTES, sync_sm & 0xFFFFFFFF, (sync_gt >> 32) & 0xFFFFFFFF)
        # Range 2 in 1000 MHz regime (after >67M total cycles): 1000 cycles -> 1000 ns
        pack_rec(4, 1, sync_sm + 35_000_000)
        pack_rec(5, 2, sync_sm + 35_001_000)

        decoded = decode_standalone_buffer(bytes(buf), report, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(decoded['inline_sync_anchors'], 1)
        self.assertEqual(decoded['total_ranges'], 2)
        self.assertEqual(decoded['unmatched_events'], 0)
        ranges = decoded['ranges']
        assert isinstance(ranges, list)
        self.assertEqual(ranges[0]['duration_sm_cycles'], 1000)
        self.assertAlmostEqual(ranges[0]['duration_ns'], 500, delta=2)
        self.assertEqual(ranges[1]['duration_sm_cycles'], 1000)
        self.assertAlmostEqual(ranges[1]['duration_ns'], 1000, delta=2)

    def test_clock_epoch_requires_each_gap_to_fit_and_report_refuses_ambiguous_ctas(self) -> None:
        # A single visit crosses both the 26-bit event clock and the 32-bit header clock.
        clock = 0xfffffff0
        duration = MASK26 + 100
        report = dict(kernel='epochs', backend='standalone_sm_clock', capacity_per_warp=5,
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=72,
                      sites=[dict(site_id=1, phase='start', name='visit'), dict(site_id=2, phase='end', name='visit'),
                             dict(site_id=3, phase='sync')])
        raw = bytearray(4 * 72)
        for index, sync in enumerate((0, 20, duration // 2, duration - 20)):
            base = index * 72
            struct.pack_into('<QIIQII', raw, base, 1000, clock, index, 1000 + duration // 6,
                             (clock + duration) & 0xffffffff, 64 if sync else 48)
            struct.pack_into('<II', raw, base + 32, ((clock + 2) & MASK26) << 6 | 1, 0)
            if sync:
                struct.pack_into('<IIII', raw, base + 40, ((clock + sync) & MASK26) << 6 | 3,
                                 1000 + sync // 6, (clock + sync) & 0xffffffff, 0)
            struct.pack_into('<II', raw, base + (56 if sync else 40), ((clock + duration - 2) & MASK26) << 6 | 2, 0)
        scan = StandaloneScan(raw, report, (4, 1, 1), (32, 1, 1))
        health = collect_trace(scan)['fidelity']
        self.assertEqual(health['ambiguous_clock_warps'], 3)
        self.assertEqual(health['status'], 'incomplete')
        for index in (0, 1, 3):
            with self.assertRaisesRegex(ValueError, 'ambiguous 26-bit'):
                build_pipeline_view(scan, (index, 0, 0))
        view = build_pipeline_view(scan, (2, 0, 0))
        self.assertEqual(view.lanes[0][0].end_cycle, duration - 4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'trace.bin').write_bytes(raw)
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'launch.json').write_text(json.dumps(dict(grid=scan.grid, block=scan.block)))
            export_report(root, root / 'report.html')
            html = (root / 'report.html').read_text()
            capture = json.loads(report_json(html, 'capture-data'))[0]
            self.assertEqual(health, capture['fidelity'])
            rows = [json.loads(report_json(html, b['id']))['rows'][0] for b in capture['blocks']]
            self.assertEqual([r['ambiguous_clock'] for r in rows], [True, True, False, True])

    def test_hidden_clocklo_wrap_rejects_plausible_rate(self) -> None:
        report = dict(kernel='wrap', backend='standalone_sm_clock', capacity_per_warp=0, sites=[],
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=32)
        elapsed = 3_000_000_000
        end_clock = (1000 + 2 * elapsed) & 0xffffffff
        raw = struct.pack('<QIIQII', 500, 1000, 2, 500 + elapsed, end_clock, 0)
        scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
        summary = collect_trace(scan)
        self.assertEqual(summary['fidelity']['status'], 'caution')
        self.assertEqual(summary['fidelity']['fallback_calibration_segments'], 1)
        self.assertEqual(summary['clock_summary']['fallback_sms'], 1)
        self.assertEqual(summary['launch_tail']['kernel_span_ns'], elapsed)
        self.assertIsNone(scan.calibrators[2].measured_ns_per_cycle)
        mixed = AnchorCalibrator([ClockAnchor(1000, 500), ClockAnchor(end_clock, 500 + elapsed),
                                  ClockAnchor(end_clock + 4000, 2500 + elapsed)])
        self.assertEqual(mixed.measured_rates, [0.5])
        self.assertEqual(mixed.measured_ns_per_cycle, 0.5)
        self.assertEqual(mixed.fallback_segments, 1)

    def test_hidden_full_wrap_and_unbounded_sync_history(self) -> None:
        report = dict(kernel='wrap', capacity_per_warp=2, warp_header_bytes=32, warp_record_bytes=8,
                      warp_slab_bytes=48, sites=[dict(site_id=1, phase='sync')])
        raw = bytearray(3 * 48)
        late = 1000 + (1 << 32) + 320
        for index, (sync_ns, end_ns) in enumerate(((1160, late), (late, late + 160), (late, 0))):
            struct.pack_into('<QIIQII', raw, index * 48, 1000, 100, index, end_ns, 420, 48)
            struct.pack_into('<IIII', raw, index * 48 + 32, 260 << 6 | 1, sync_ns & 0xffffffff, 260, sync_ns >> 32)
        scan = StandaloneScan(raw, report, (3, 1, 1), (32, 1, 1))
        self.assertEqual(scan.ambiguous_clock_warps, {0, 1, 2})

    def test_quantized_warp_headers_use_kernel_body_clock(self) -> None:
        report = dict(kernel='clock', capacity_per_warp=1, warp_slab_bytes=40,
                      warp_header_bytes=32, warp_record_bytes=8, sites=[])
        raw = bytearray(2 * 8 * 40)
        body_ns, body_cycles = 35_008, 63_294  # Whole 32 ns ticks at about 1808 MHz.
        entry_ns, entry_clock = 1_000_000, 1000
        first_exit_ns = entry_ns + 32 + body_ns
        first_exit_clock = entry_clock + 8 + body_cycles
        for warp in range(8):
            tick, warp_in_tick = divmod(warp, 4)
            # Reverse clock order within each tick to exercise same-tick sorting.
            clock_offset = 8 * tick + (3 - warp_in_tick)
            struct.pack_into('<QIIQII', raw, warp * 40, entry_ns + 32 * tick,
                             entry_clock + clock_offset, 0, first_exit_ns + 32 * tick,
                             first_exit_clock + clock_offset, 32)
        # A second SM has only an invalid rate (32 ns / 2 cycles).
        struct.pack_into('<QIIQII', raw, 8 * 40, entry_ns, 500, 1, entry_ns + 32, 502, 32)
        scan = StandaloneScan(raw, report, grid=(2, 1, 1), block=(256, 1, 1), sm_clock_mhz=1000)
        body_rate = body_ns / body_cycles
        cal = scan.calibrators[0]
        self.assertEqual(cal.measured_ns_per_cycle, body_rate)
        self.assertEqual(cal.fallback_segments, 0)
        self.assertEqual(cal.quantized_segments, 2)
        self.assertEqual(scan.mhz, round(1000 / body_rate, 3))
        self.assertEqual(cal.to_global_ns(entry_clock + 4), entry_ns + round(4 * body_rate))
        self.assertEqual(cal.to_global_ns(entry_clock + 8), entry_ns + 32)
        self.assertEqual(cal.to_global_ns(first_exit_clock + 4), first_exit_ns + round(4 * body_rate))
        self.assertEqual(cal.to_global_ns(first_exit_clock + 8), first_exit_ns + 32)
        self.assertIsNone(scan.calibrators[1].measured_ns_per_cycle)
        self.assertEqual(scan.calibrators[1].fallback_segments, 1)
        self.assertEqual(scan.calibrators[1].segments[0].ns_per_cycle, body_rate)

    def test_consecutive_tick_quantization_requires_consistent_elapsed_time(self) -> None:
        report = dict(kernel='clock', backend='standalone_sm_clock', capacity_per_warp=0, sites=[],
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=32)
        for entries, fallbacks, quantized, status in (
            ([(100, 1024), (102, 1056), (104, 1088)], 2, 0, 'caution'),  # 8 ns/cycle minimum.
            ([(100, 1024), (104, 1088)], 1, 0, 'caution'),  # Same endpoints, no intermediate anchor.
            ([(100, 1024), (102, 1056), (132, 1088)], 1, 0, 'caution'),  # Twice the body rate.
            ([(100, 1024), (104, 1056), (162, 1088)], 0, 2, 'ok'),
        ):
            with self.subTest(entries=entries):
                exit_clock = entries[-1][0] + 6400
                raw = b''.join(struct.pack('<QIIQII', ns, clock, 0, 4288, exit_clock, 0) for clock, ns in entries)
                scan = StandaloneScan(raw, report, (len(entries), 1, 1), (32, 1, 1))
                cal = scan.calibrators[0]
                self.assertEqual(cal.measured_ns_per_cycle, 0.5)
                self.assertEqual((cal.fallback_segments, cal.quantized_segments), (fallbacks, quantized))
                summary = collect_trace(scan)
                self.assertEqual(summary['clock_summary']['quantized_calibration_segments'], quantized)
                self.assertEqual(summary['fidelity']['status'], status)

    def test_tick_subwindows_and_exact_rate_limit(self) -> None:
        report = dict(kernel='clock', backend='standalone_sm_clock', capacity_per_warp=0, sites=[],
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=32)
        for gaps, body_cycles, fallbacks, quantized, status in (
            ([63, 2, 2, 63], 4096, 2, 0, 'caution'),
            ([2, 64, 2], 4096, 2, 0, 'caution'),
            ([32, 5, 32], 3312, 0, 3, 'ok'),  # Exactly 1.5 times the body rate.
            ([32, 4, 32], 3312, 1, 0, 'caution'),
        ):
            with self.subTest(gaps=gaps):
                clocks = list(accumulate(gaps, initial=100))
                exit_ns = 1024 + 32 * len(gaps) + 2048
                raw = b''.join(struct.pack('<QIIQII', 1024 + 32 * tick, clock, 0, exit_ns, clocks[-1] + body_cycles, 0)
                               for tick, clock in enumerate(clocks))
                scan = StandaloneScan(raw, report, (len(clocks), 1, 1), (32, 1, 1))
                cal = scan.calibrators[0]
                self.assertEqual(cal.measured_ns_per_cycle, 2048 / body_cycles)
                self.assertEqual((cal.fallback_segments, cal.quantized_segments), (fallbacks, quantized))
                self.assertEqual(collect_trace(scan)['fidelity']['status'], status)

    def test_weighted_median_midpoint_equals_single_tick_rate(self) -> None:
        # Equal weights give (1024/1760 + 1792/1760) / 2 = 32/40.
        cal = AnchorCalibrator([ClockAnchor(0, 1024), ClockAnchor(1760, 2048),
                                ClockAnchor(1800, 2080), ClockAnchor(3560, 3872)])
        self.assertEqual(cal.measured_ns_per_cycle, 4 / 5)
        self.assertEqual((cal.quantized_segments, cal.fallback_segments), (0, 0))

    def test_quantized_run_crosses_clocklo_wrap(self) -> None:
        report = dict(kernel='clock', backend='standalone_sm_clock', capacity_per_warp=0, sites=[],
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=32)
        raw = b''.join(struct.pack('<QIIQII', ns, clock, 0, 4288, 6458, 0)
                       for clock, ns in [(0xfffffffc, 1024), (0, 1056), (58, 1088)])
        scan = StandaloneScan(raw, report, (3, 1, 1), (32, 1, 1))
        cal = scan.calibrators[0]
        self.assertEqual((cal.quantized_segments, cal.fallback_segments), (2, 0))
        self.assertEqual(collect_trace(scan)['fidelity']['status'], 'ok')
        timestamps = [cal.to_global_ns(clock & 0xffffffff) for clock in range(-4, 59)]
        self.assertEqual((timestamps[0], timestamps[4], timestamps[-1]), (1024, 1056, 1088))
        self.assertEqual(timestamps, sorted(timestamps))

    def test_single_tick_equal_rate_and_clocklo_wrap(self) -> None:
        equal = AnchorCalibrator([ClockAnchor(100, 1024), ClockAnchor(149, 1056), ClockAnchor(1717, 2080)])
        self.assertEqual(equal.measured_ns_per_cycle, 32 / 49)
        self.assertEqual((equal.quantized_segments, equal.fallback_segments), (0, 0))
        wrapped = AnchorCalibrator([ClockAnchor(0xffffffff, 1024), ClockAnchor(0, 1056), ClockAnchor(6400, 4256)])
        self.assertEqual((wrapped.quantized_segments, wrapped.fallback_segments), (1, 0))
        self.assertEqual(wrapped.segments[0].sm_end, 1 << 32)
        self.assertEqual(wrapped.segments[0].ns_per_cycle, 0.5)

    def test_single_tick_invalid_rates_on_a_calibrated_sm(self) -> None:
        report = dict(kernel='clock', backend='standalone_sm_clock', capacity_per_warp=0, sites=[],
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=32)
        for gap_cycles, status in ((2, 'ok'), (400, 'caution')):
            with self.subTest(gap_cycles=gap_cycles):
                # SM 0 runs at 1400 MHz. SM 1 at 1800 MHz keeps the fallback below SM 0's rate.
                second_clock = 100 + gap_cycles
                raw = (struct.pack('<QIIQII', 1024, 100, 0, 4256, second_clock + 4480, 0)
                       + struct.pack('<QIIQII', 1056, second_clock, 0, 4256, second_clock + 4480, 0)
                       + struct.pack('<QIIQII', 1024, 92, 1, 4256, 5860, 0)
                       + struct.pack('<QIIQII', 1056, 100, 1, 4256, 5860, 0))
                scan = StandaloneScan(raw, report, (4, 1, 1), (32, 1, 1))
                cal = scan.calibrators[0]
                self.assertEqual(cal.measured_ns_per_cycle, 1000 / 1400)
                self.assertLess(cal.fallback_rate, 1000 / 1400)
                summary = collect_trace(scan)
                self.assertEqual(summary['clock_summary']['quantized_calibration_segments'], 1 + cal.quantized_segments)
                fidelity = summary['fidelity']
                self.assertEqual(fidelity['status'], status)
                if gap_cycles == 2:
                    self.assertEqual((cal.fallback_segments, cal.quantized_segments), (0, 1))
                    self.assertEqual(cal.segments[0].ns_per_cycle, cal.measured_ns_per_cycle)
                else:
                    self.assertEqual((cal.fallback_segments, cal.quantized_segments), (1, 0))
                    self.assertEqual(fidelity['issues'], ['1 calibration segments used fallback rates'])

    def test_skewed_clock_does_not_advance_the_wrap_epoch(self) -> None:
        cal = AnchorCalibrator([ClockAnchor(1000, 1024), ClockAnchor(990, 1056),
                                ClockAnchor(1000, 1088), ClockAnchor(1512, 1280)])
        self.assertEqual(cal.anchors, [(1000, 1024), (1512, 1280)])
        self.assertEqual(cal.to_global_ns(1256), 1152)
        # A genuine unsigned advance of more than half a counter is possible over a long gap.
        cycles = (1 << 31) + 64
        for elapsed, expected in ((cycles // 8, 0.125), (cycles // 2, None)):
            cal = AnchorCalibrator([ClockAnchor(0xffff_ff00, 1024),
                                    ClockAnchor(0x7fff_ff40, 1024 + elapsed)])
            self.assertEqual(cal.anchors[-1][0], 0xffff_ff00 + cycles)
            self.assertEqual(cal.measured_ns_per_cycle, expected)

    def test_rate_median_weights_cycles_in_long_kernels_and_coalesces_short_kernels(self) -> None:
        # At scale 1 the whole trace is 448 ns (< MIN_RATE_SPAN_NS), so adjacent
        # ticks coalesce into the full-span rate 448 / 736. At scale 32 each
        # segment exceeds MIN_RATE_SPAN_NS and the 640-cycle segment sets the median.
        for scale, expected_rate in ((1, 448 / 736), (32, 0.5)):
            with self.subTest(scale=scale):
                cal = AnchorCalibrator([ClockAnchor(clock * scale, ns * scale)
                                        for clock, ns in [(0, 0), (640, 320), (704, 384), (736, 448)]])
                self.assertEqual(cal.measured_ns_per_cycle, expected_rate)
                self.assertEqual(cal.to_global_ns(720 * scale), 416 * scale)

    def test_long_measurement_takes_priority_over_short_segment_cycles(self) -> None:
        cal = AnchorCalibrator([ClockAnchor(0, 0), ClockAnchor(2048, 512),
                                ClockAnchor(3072, 1536)])
        self.assertEqual(cal.measured_ns_per_cycle, 1.0)
        self.assertEqual(cal.to_global_ns(128), 32)
        self.assertLessEqual(cal.to_global_ns(2047), cal.to_global_ns(2049))

    def test_valid_short_segment_preserves_range_duration(self) -> None:
        cal = AnchorCalibrator([ClockAnchor(0, 1024), ClockAnchor(1536, 1792),
                                ClockAnchor(3584, 3840)])
        self.assertEqual(cal.calibrate_interval(800, 1400), (1424, 1724))

    def test_monotonic_calibration_matches_random_access_at_segment_boundaries(self) -> None:
        # The last pair has an invalid rate, so its fallback interpolation must clamp.
        anchors = [ClockAnchor(100, 1024), ClockAnchor(164, 1056), ClockAnchor(168, 1058),
                   ClockAnchor(1168, 1090)]
        for samples in (anchors, anchors[:1]):
            with self.subTest(anchors=len(samples)):
                cal = AnchorCalibrator(samples, fallback_ns_per_cycle=1.0)
                index, start, end, origin, cap, rate = cal.monotonic_segment(0)
                for clock in (0, 99, 100, 101, 163, 164, 164, 165, 167, 168, 220, 1167, 1168, 1169, 2000):
                    if end is not None and clock >= end:
                        index, start, end, origin, cap, rate = cal.monotonic_segment(clock, index)
                    else:
                        pass
                    result = origin + round((clock - start) * rate)
                    self.assertEqual(min(result, cap) if cap is not None else result, cal.unwrapped_to_ns(clock))

    def test_dense_timer_ticks_measure_two_ghz(self) -> None:
        for repetitions in (10, 32):  # 960 ns and 3072 ns at 2 GHz.
            with self.subTest(repetitions=repetitions):
                clock = 0
                anchors = [ClockAnchor(clock, 0)]
                for tick, cycle_gap in enumerate((8, 64, 120) * repetitions, start=1):
                    clock += cycle_gap
                    anchors.append(ClockAnchor(clock, tick * 32))
                self.assertEqual(AnchorCalibrator(anchors).measured_ns_per_cycle, 0.5)

    def test_foreign_cta_inline_anchor_changes_selected_timestamp(self) -> None:
        report = dict(kernel='anchor', capacity_per_warp=4, warp_slab_bytes=64, warp_header_bytes=32,
                      warp_record_bytes=8, sites=[dict(site_id=1, phase='mark'), dict(site_id=2, phase='sync')])
        raw = bytearray(128)
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 7, 1400, 300, 0)
        struct.pack_into('<II', raw, 32, (140 << 6) | 1, 0)
        struct.pack_into('<QIIQII', raw, 64, 1020, 120, 7, 1300, 250, 0)
        struct.pack_into('<IIII', raw, 96, (150 << 6) | 2, 1100, 150, 0)
        with_foreign = decode_standalone_buffer(raw, report, grid=GRID, block=(32, 1, 1), cta_filter=(0, 0, 0))
        isolated = decode_standalone_buffer(raw[:64], report, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(with_foreign['events'][0]['ts_ns'], 1073)
        self.assertEqual(isolated['events'][0]['ts_ns'], 1080)
