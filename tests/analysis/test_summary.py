from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiket import summarize_standalone_buffer
from aiket.analysis.decode import StandaloneScan, collect_trace, decode_standalone_buffer
from aiket.views.report import paired_timings, read_selection
from aiket.views.show import format_trace_summary
from tests.fixtures.capture import BLOCK, GRID, capture_bytes, cli, report_json, save_capture


class SummaryTests(unittest.TestCase):
    def test_paired_kernel_perturbation_and_reversed_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            pairs = root / 'pairs.csv'
            pairs.write_text('uninstrumented_us,instrumented_us,candidate_uninstrumented_us,candidate_instrumented_us\n'
                             '10,11,11,10\n20,24,21,23\n30,32,31,30\n')
            report = root / 'view.html'
            metrics = json.loads(cli('report', root, '--timings', pairs, '-o', report))['perturbation']
            capture = json.loads(report_json(report.read_text(), 'capture-data'))[0]
            self.assertEqual(capture['timings'], metrics)
            self.assertEqual((metrics['rounds'], metrics['delta_us'], metrics['delta_pct'], metrics['delta_mad_us']),
                             (3, 2, 10, 1))
            self.assertEqual((metrics['candidate_delta_us'], metrics['instrumented_candidate_delta_us']), (1, -1))
            self.assertTrue(metrics['ranking_reversed'])
            pairs.write_text('uninstrumented_us,instrumented_us\n10,9\n')
            self.assertEqual(paired_timings(pairs)['delta_pct'], -10)
            pairs.write_text('uninstrumented_us,instrumented_us\n10,\n')
            with self.assertRaisesRegex(ValueError, 'positive finite'):
                paired_timings(pairs)

    def test_peer_query_aligns_shifted_visits_and_unions_overlapping_phases(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            capacity = 16
            slab = 32 + 8 * capacity
            raw = bytearray(4 * slab)
            streams = [
                [(1, 20), (5, 60), (2, 100)],
                [(1, 3), (2, 6), (1, 10), (3, 40), (2, 50), (5, 55), (4, 65)],
                [(3, 30), (4, 38)],
            ]
            for warp, events in enumerate(streams):
                struct.pack_into('<QIIQII', raw, warp * slab, 5000, 1000, 7, 5200, 1200, 32 + len(events) * 8)
                for slot, (site, cycle) in enumerate(events):
                    struct.pack_into('<II', raw, warp * slab + 32 + slot * 8, ((1000 + cycle) << 6) | site, 0)
            labels = [('A', 'start'), ('A', 'end'), ('B', 'start'), ('B', 'end'), ('mid', 'mark')]
            report = dict(kernel='peer_test', capacity_per_warp=capacity, warp_slab_bytes=slab,
                          warp_header_bytes=32, warp_record_bytes=8,
                          sites=[dict(site_id=i, name=name, phase=phase)
                                 for i, (name, phase) in enumerate(labels, 1)])
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'trace.bin').write_bytes(raw)
            (root / 'launch.json').write_text(json.dumps(dict(grid=[1, 1, 1], block=[128, 1, 1])))
            token = 'aiket/0/5000/0,0,0/0,0/20,100'
            result = json.loads(cli('show', root, '--select', token, '--peers', '0'))
            self.assertEqual([row['warp'] for row in result['warps']], [0])
            reference, peer, other_phase, missing = result['peer_comparison']['peers']
            self.assertEqual(reference['covered_cycles'], 80)
            self.assertEqual(peer['aligned_visit']['observed_visit'], 2)
            self.assertEqual(peer['aligned_visit']['start_minus_reference_cycles'], -10)
            self.assertEqual(peer['covered_cycles'], 45)
            self.assertEqual(peer['unmarked_windows'], [[45, 80]])
            self.assertEqual(peer['marks'][0]['offset_cycles'], 35)
            self.assertIsNone(other_phase['aligned_visit'])
            self.assertEqual(other_phase['covered_cycles'], 8)
            self.assertEqual(missing['status'], 'no_warp_header')
            with self.assertRaisesRegex(ValueError, 'one complete interval'):
                read_selection(root, token.replace('/20,100', '/21,100'), peer_warp=0)

    def test_mixed_calibration_segments_warn_even_with_a_fitted_sm(self) -> None:
        report = dict(kernel='mixed', backend='standalone_sm_clock', capacity_per_warp=1,
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=40, sites=[])
        raw = bytearray(80)
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 0, 3000, 2100, 32)
        struct.pack_into('<QIIQII', raw, 40, 3000, 2100, 0, 3064, 2101, 32)
        scan = StandaloneScan(raw, report, (2, 1, 1), (32, 1, 1))
        self.assertEqual(scan.calibrators[0].fallback_segments, 1)
        health = collect_trace(scan)['fidelity']
        self.assertEqual((health['fallback_sms'], health['fallback_calibration_segments']), (0, 1))
        self.assertEqual(health['status'], 'caution')
        self.assertIn('calibration segments', health['issues'][0])

    def test_tied_exit_evidence_and_short_clock_range(self) -> None:
        capacity = 4
        slab = 32 + capacity * 8
        report = dict(kernel='example', capacity_per_warp=capacity, warp_slab_bytes=slab,
                      warp_header_bytes=32, warp_record_bytes=8, sites=[
                          dict(site_id=1, name='epilogue', phase='push'), dict(site_id=2, name='pop', phase='pop'),
                          dict(site_id=3, name='store', phase='push')])
        for records, phases, statuses, row_phase, label in (
            (([1, 2], [1, 2]), ['epilogue', 'epilogue'], ['recorded', 'recorded'], 'epilogue',
             'W0/W1 tied, last recorded phase: epilogue'),
            (([1, 2], [3, 2]), ['epilogue', 'store'], ['recorded', 'recorded'], None, 'W0: epilogue, W1: store'),
            (([], []), [None, None], ['no_recorded_range', 'no_recorded_range'], None, 'W0/W1 tied, no recorded range'),
            (([1, 2, 1], [1, 2]), [None, 'epilogue'], ['incomplete_history', 'recorded'], None,
             'W0: incomplete_history, W1: epilogue'),
        ):
            with self.subTest(label=label):
                raw = bytearray(2 * slab)
                for warp, sites in enumerate(records):
                    struct.pack_into('<QIIQII', raw, warp*slab, 1000, 0, 7, 2184, 2951, 32 + len(sites)*8)
                    for slot, site in enumerate(sites):
                        struct.pack_into('<II', raw, warp*slab + 32 + slot*8, ((slot+1)*64 << 6) | site, 0)
                decoded = summarize_standalone_buffer(raw, report, grid=(1, 1, 1), block=(64, 1, 1))
                clock = decoded['clock_summary']
                self.assertEqual((clock['anchored_sms'], clock['reported_mhz_sms'], clock['short_span_sms'],
                                  clock['fallback_sms']), (1, 0, 1, 0))
                for key in ('sm_mhz_min', 'sm_mhz_max', 'sm_mhz_p50', 'sm_mhz_spread_pct'):
                    self.assertIsNone(clock[key])
                row, = decoded['launch_tail']['tail_ctas']
                self.assertIsNone(row['last_warp_in_cta'])
                self.assertEqual(decoded['launch_tail']['last_exiting_warp_counts'], {'tied': 1})
                self.assertEqual(row['last_phase'], row_phase)
                self.assertEqual(row['last_warp_evidence'], [
                    dict(warp_in_cta=w, last_phase=phases[w], status=statuses[w]) for w in range(2)])
                rendered = format_trace_summary(decoded)
                self.assertIn(label, rendered)
                self.assertIn('insufficient span for MHz range (1 short-span excluded)', rendered)

    def test_visit_diagnostics_decode_start_order_and_header_coverage(self) -> None:
        capacity = 8
        raw = bytearray(32 + capacity * 8)
        report = dict(kernel='nested', capacity_per_warp=capacity, warp_slab_bytes=len(raw),
                      warp_header_bytes=32, warp_record_bytes=8, sites=[
                          dict(site_id=1, name='A', phase='push'), dict(site_id=2, name='pop', phase='pop')])
        for i, (site, cycle) in enumerate([(1, 10), (1, 15), (2, 20), (2, 40), (1, 45), (2, 52)]):
            struct.pack_into('<II', raw, 32 + i * 8, cycle << 6 | site, 0)
        for exit_ns in (1100, 0):
            struct.pack_into('<QIIQII', raw, 0, 1000, 0, 7, exit_ns, 100, 80)
            decoded = summarize_standalone_buffer(raw, report, grid=(1, 1, 1), block=(32, 1, 1))
            rendered = format_trace_summary(decoded)
            self.assertIn('Launch Tail & SM Balance', rendered)
            self.assertIn('Clock coverage (launch)', rendered)
            self.assertIn('Repeated-Visit Cycles', rendered)
            if exit_ns:
                phase = decoded['visit_dynamics']['phases']['A']
                self.assertEqual((phase['first_p50_cycles'], phase['steady_p50_cycles'], phase['last_p50_cycles']),
                                 (30, 5, 7))
            else:
                self.assertEqual(decoded['visit_dynamics']['excluded_truncated_warps'], 1)
                self.assertIn('Excluded truncated warps: 1', rendered)
            legacy = {k: v for k, v in decoded.items() if k not in ('launch_tail', 'clock_summary', 'visit_dynamics')}
            self.assertNotIn('Launch Tail & SM Balance', format_trace_summary(legacy))

    def test_summary_statistics_match_independent_reductions(self) -> None:
        for mode in ('stop', 'ring'):
            with self.subTest(mode=mode):
                raw, report, launch = capture_bytes(mode)
                full = decode_standalone_buffer(raw, report, grid=GRID, block=BLOCK)
                summary = summarize_standalone_buffer(raw, report, grid=GRID, block=BLOCK, launch_meta=launch, top_k=3)
                for key in ('total_events', 'total_ranges', 'unmatched_events', 'overflow_warps', 'ring_wrapped_warps',
                            'phase_stats', 'inline_sync_anchors', 'clock_bounds', 'effective_sm_clock_mhz'):
                    self.assertEqual(summary[key], full[key])
                self.assertEqual((summary['total_events'], summary['total_ranges'], summary['unmatched_events']), (56, 20, 8))
                self.assertEqual(summary['inline_sync_anchors'], 4)
                self.assertEqual(summary['fidelity']['mixed_sm_ctas'], 1)
                self.assertEqual(summary['cta_work']['active_sms'], 1)
                self.assertEqual(summary['cta_work']['active_ctas_per_sm'], dict(min=1, p50=1, max=1))
                self.assertIsNone(summary['cta_work']['co_residency_peaks'])
                self.assertEqual(summary['fidelity']['unmatched_events'], 8)
                self.assertEqual(summary['fidelity']['ring_wrapped_warps'], 4 if mode == 'ring' else 0)
                self.assertEqual(summary['visit_dynamics']['excluded_truncated_warps'], 4)
                self.assertEqual(summary['overflow_warps'], 4 if mode == 'stop' else 0)
                self.assertEqual(summary['ring_wrapped_warps'], 4 if mode == 'ring' else 0)
                for key in ('events', 'ranges', 'warp_lifetimes'):
                    self.assertNotIn(key, summary)
                ranges = full['ranges']
                slow = sorted(ranges, key=lambda r: r['duration_ns'], reverse=True)[:3]
                self.assertEqual(summary['top_slowest'], [
                    dict(name=r['name'], duration_ns=r['duration_ns'], cycles=r['duration_sm_cycles'],
                         sm_id=r['sm_id'], cta_id=r['cta_id'], warp_in_cta=r['warp_in_cta'], payload=r['payload'])
                    for r in slow])
                self.assertEqual([r['duration_sm_cycles'] for r in ranges[:5]], [4, 6, 1, 8, 0])
                payloads = [r['payload'] for r in ranges]
                self.assertEqual(summary['payload_summary'], dict(unique_count=len(set(payloads)), min=min(payloads),
                                                                  max=max(payloads), total=len(payloads)))
                for name, stats in summary['phase_stats'].items():
                    times = sorted(r['duration_ns'] for r in ranges if r['name'] == name)
                    self.assertEqual([stats[k] for k in ('min_ns', 'p50_ns', 'p95_ns', 'max_ns')],
                                     [times[0], times[len(times)//2], times[int(.95*len(times))], times[-1]])
                self.assertEqual(summary['cta_summary'], dict(cta_count=2, min_duration_ns=420, p50_duration_ns=460,
                                 p95_duration_ns=460, max_duration_ns=460, median_cta=[1, 0, 0], median_sm=7))
                self.assertEqual(summary['warp_lifetime_summary'], dict(min_ns=200, p50_ns=240, max_ns=260, kernel_span_ns=860))
                self.assertEqual(summary['launch_meta'], launch)
                self.assertIn(f"Payload summary: {len(set(payloads))} unique", format_trace_summary(summary))

    def test_work_reduction_is_single_pass_and_sync_only_is_idle(self) -> None:
        raw = bytearray(3 * 48)
        for index, (entry, exit_ns) in enumerate([(1000, 3000), (3000, 5000), (4000, 6000)]):
            struct.pack_into('<QIIQII', raw, index * 48, entry, entry, 0, exit_ns, exit_ns, 48)
        struct.pack_into('<IIII', raw, 32, (1100 << 6) | 1, 1100, 1100, 0)
        struct.pack_into('<II', raw, 80, (3200 << 6) | 2, 0)
        struct.pack_into('<IIII', raw, 128, (4100 << 6) | 2, 0, (4200 << 6) | 1, 4200)
        report = dict(kernel='anchors', capacity_per_warp=2, warp_slab_bytes=48, warp_header_bytes=32,
                      warp_record_bytes=8, backend='standalone_sm_clock',
                      sites=[dict(site_id=1, phase='sync'), dict(site_id=2, phase='mark')])
        scan = StandaloneScan(raw, report, (3, 1, 1), (32, 1, 1))
        headers = scan.headers
        with patch.object(scan, 'warps', wraps=scan.warps) as read, patch.object(scan, 'headers') as indexed:
            indexed.__getitem__.side_effect = headers.__getitem__
            summary = collect_trace(scan)
        read.assert_called_once()
        indexed.__iter__.assert_not_called()
        self.assertEqual(indexed.__getitem__.call_count, scan.num_warps)
        self.assertEqual(summary['schema_version'], 2)
        self.assertEqual(summary['fidelity']['truncated_sync_warps'], 1)
        self.assertEqual(summary['fidelity']['status'], 'incomplete')
        self.assertEqual(summary['cta_work']['idle_ctas'], 1)
        self.assertEqual(summary['cta_work']['co_residency_peaks'], {'2': 1})
        self.assertIsNone(collect_trace(scan, cta_filter=(0, 0, 0))['cta_work']['co_residency_peaks'])

    def test_agent_summary_trims_dips_surfaces_caller_and_handles_overflow_bubbles(self) -> None:
        from aiket.analysis.agent_summary import build_agent_summary, format_agent_summary

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            capacity = 4
            slab = 32 + 8 * capacity
            raw = bytearray(slab)
            # Entry at 1000 ns (clk 0), exit at 21000 ns (clk 20000 -> 1 ns/cyc),
            # recorded range only covers 1000..1500 ns, followed by overflowed tail.
            # Over full 20000 ns lifetime bubble_ratio would be 97.5%, whereas inside
            # the recorded window [1000..1500] it is 0.0%.
            struct.pack_into('<QIIQII', raw, 0, 1000, 0, 0, 21000, 20000, slab)
            struct.pack_into('<II', raw, 32, (0 << 6) | 1, 0)
            struct.pack_into('<II', raw, 40, (500 << 6) | 2, 0)
            struct.pack_into('<II', raw, 48, (500 << 6) | 1, 0)
            struct.pack_into('<II', raw, 56, (1000 << 6) | 2, 0)
            (root / 'trace.bin').write_bytes(raw)
            (root / 'launch.json').write_text(json.dumps(dict(grid=[1, 1, 1], block=[32, 1, 1])))
            report = dict(
                kernel='demo_moe',
                backend='standalone_sm_clock',
                capacity_per_warp=capacity,
                overflow_mode='stop',
                warp_header_bytes=32,
                warp_record_bytes=8,
                warp_slab_bytes=slab,
                sites=[
                    dict(site_id=1, name='wgmma_wait_0', phase='start', original_pc=0x100),
                    dict(site_id=2, name='wgmma_wait_0', phase='end', original_pc=0x110),
                ],
                sass=dict(
                    version=1,
                    files=['/repo/ptx/wgmma.cuh', '/repo/impls/sm90_fp8_mega_moe.cuh'],
                    file_lines={'256': [0, 22]},
                    caller_lines={'256': [1, 1780]},
                    lines={'256': 'wgmma.cuh:22'},
                    instructions={'256': 'WARPGROUP.DEPBAR.LE gsb0, 0x0'},
                ),
            )
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'pcsamp.json').write_text(json.dumps(dict(
                kernel='demo_moe',
                launches_sampled=1,
                sampling_period_cycles=1024,
                total_samples=100,
                stalled_samples=100,
                dropped_samples=0,
                pcs=[dict(pc=0x100, stalled_samples=100, dominant_reason='smsp__pcsamp_warps_issue_stalled_barrier')],
            )))
            # Build a saved summary with 25-metric PM dips to verify trimming keeps JSON < 4 KB.
            big_metrics = {f'extra_metric_{i}': float(i) for i in range(20)}
            big_metrics.update(dict(
                sm_active_pct=100.0, tensor_active_pct=20.5, sfu_pipe_pct=1.2,
                fma_pipe_pct=5.0, l2_throughput_pct=30.0, dram_throughput_pct=40.1,
                stall_long_scoreboard_pct=3.5, nvlink_tx_bps=1e9, nvlink_rx_bps=0.0,
            ))
            scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
            saved = collect_trace(scan)
            # Mark overflow_warps explicitly matching the 1024-capacity slab test.
            saved['overflow_warps'] = 1
            saved['capacity_per_warp'] = 1024
            saved['hardware_utilization'] = dict(
                requested_interval_ns=10000, samples_in_window=20, alignment='anchored',
                anchor_uncertainty_ns=500, primary_metric='dram_throughput_pct',
                metrics={k: dict(mean=v, p10=v, p95=v) for k, v in big_metrics.items()},
                dips=[
                    dict(offset_us=[1.0, 2.0], duration_us=1.0, mean_pct=40.1, min_pct=40.1,
                         metrics=big_metrics, top_active_phases=[dict(phase='wgmma_wait_0', warp_time_share_pct=100.0)]),
                    dict(offset_us=[3.0, 4.0], duration_us=1.0, mean_pct=40.2, min_pct=40.2,
                         metrics=big_metrics, top_active_phases=[]),
                    dict(offset_us=[5.0, 6.0], duration_us=1.0, mean_pct=40.3, min_pct=40.3,
                         metrics=big_metrics, top_active_phases=[]),
                ],
            )
            (root / 'summary.json').write_text(json.dumps(saved))

            brief = build_agent_summary(root)
            rendered = format_agent_summary(brief)
            self.assertLess(len(rendered), 4096)
            self.assertEqual(brief['suggested_capacity'], 4096)
            self.assertIn('--record-mode reg-sum', str(brief['overflow_guidance']))
            self.assertIn('--overflow-mode ring', str(brief['overflow_guidance']))

            dips = brief['hardware_utilization']['dips']
            for dip in dips:
                self.assertNotIn('extra_metric_0', dip['metrics'])
                self.assertIn('dram_throughput_pct', dip['metrics'])
                self.assertIn('nvlink_tx_bps', dip['metrics'])
                self.assertNotIn('nvlink_rx_bps', dip['metrics'])

            bn = brief['top_bottlenecks'][0]
            self.assertEqual(bn['context']['callsite'], '/repo/impls/sm90_fp8_mega_moe.cuh:1780')
            self.assertEqual(brief['pc_stalls']['top_pcs'][0]['caller'], 'sm90_fp8_mega_moe.cuh:1780')

            bubbles = brief['bubbles']
            self.assertEqual(bubbles['truncated_warps'], 1)
            self.assertEqual(bubbles['scope'], 'recorded_window_only')
            self.assertLess(bubbles['bubble_ratio_pct'], 10.0)
