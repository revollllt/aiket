"""Tests for CUPTI PM Sampling alignment, per-phase hardware mean, and dip attribution."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from aiket.analysis.agent_summary import build_agent_summary, format_agent_summary, select_target_capture
from aiket.analysis.async_trace import Analysis, Wait, Visit, WarpEvent, summarize_async_waits
from aiket.analysis.pm import (
    PmPhaseAccumulator, fit_pm_clock, metric_alias, metric_group, metric_unit, sample_windows, strip_pm_prefix,
)
from aiket.runtime.profile import _apply_pm_env
from aiket.views.show import format_trace_summary, load_decoded_or_raw
from aiket.site_format import SITE_ID_BITS, WARP_HEADER_BYTES
from aiket.timeline.capture import Capture


class PmAlignmentAndAgentSummaryTests(unittest.TestCase):
    def _sample_pm(self, base_cupti: int, offset_ns: int) -> dict[str, object]:
        # Kernel spans GPU [100_000 .. 200_000] ns (100 us).
        # Tensor Active is 92% normally, drops to 18% during [140_000 .. 160_000] ns (20 us dip).
        samples = []
        for i in range(100):
            g0 = 100_000 + i * 1000
            g1 = g0 + 1000
            in_dip = 140_000 <= g0 < 160_000
            samples.append({
                'start_ns': g0 - offset_ns,
                'end_ns': g1 - offset_ns,
                'values': {
                    'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': 18.0 if in_dip else 92.0,
                    'sm__cycles_active.avg.pct_of_peak_sustained_elapsed': 99.0,
                    'dram__throughput.avg.pct_of_peak_sustained_elapsed': 65.0 if in_dip else 12.0,
                },
            })
        return {
            'version': 1,
            'chip': 'GH100',
            'requested_interval_ns': 1000,
            'truncated': False,
            'metrics': {
                'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'},
                'sm__cycles_active.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'},
                'dram__throughput.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'dram'},
            },
            'clock_anchors': [
                {'globaltimer_ns': 90_000, 'cupti_before_ns': 90_000 - offset_ns - 200, 'cupti_after_ns': 90_000 - offset_ns + 200},
                {'globaltimer_ns': 210_000, 'cupti_before_ns': 210_000 - offset_ns - 200, 'cupti_after_ns': 210_000 - offset_ns + 200},
            ],
            'samples': samples,
        }

    def test_pm_clock_fit_phase_hardware_and_dip_attribution(self) -> None:
        pm = self._sample_pm(base_cupti=0, offset_ns=50_000)
        cmap = fit_pm_clock(pm)
        self.assertIsNotNone(cmap)
        assert cmap is not None
        self.assertEqual(cmap.anchor_count, 2)
        self.assertEqual(cmap.uncertainty_ns, 200)
        self.assertEqual(cmap.to_gpu_ns(50_000), 100_000)

        acc = PmPhaseAccumulator(pm, 100_000, 200_000)
        acc.observe_range('gemm_compute', 110_000, 138_000)
        acc.observe_range('tma_wait', 140_000, 160_000)
        acc.observe_range('gemm_compute', 162_000, 190_000)
        hw = acc.summarize()
        self.assertEqual(hw['alignment'], 'anchored')
        self.assertEqual(hw['samples_in_window'], 100)
        self.assertEqual(hw['primary_metric'], 'tensor_active_pct')
        self.assertAlmostEqual(hw['phase_hardware']['gemm_compute']['tensor_active_pct'], 92.0, places=1)
        self.assertAlmostEqual(hw['phase_hardware']['tma_wait']['tensor_active_pct'], 18.0, places=1)
        self.assertAlmostEqual(hw['phase_hardware']['tma_wait']['dram_throughput_pct'], 65.0, places=1)
        self.assertEqual(len(hw['dips']), 1)
        dip = hw['dips'][0]
        self.assertEqual(dip['offset_us'], [40.0, 60.0])
        self.assertEqual(dip['duration_us'], 20.0)
        self.assertEqual(dip['top_active_phases'][0]['phase'], 'tma_wait')
        self.assertEqual(dip['top_active_phases'][0]['warp_time_share_pct'], 100.0)

    def test_agent_summary_includes_pm_bubbles_and_source_snippet(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / 'demo.cu'
            src.write_text('\n'.join([
                '__global__ void demo() {',
                '  // line 2',
                '  // line 3',
                '  __syncthreads(); // wait here',
                '  // line 5',
                '  // line 6',
                '}',
            ]) + '\n')
            slab = 128
            raw = bytearray(slab)
            # 1 warp on SM 0: entry=100_000 ns (clk=100_000), exit=200_000 ns (clk=200_000) -> 1000 MHz
            struct.pack_into('<QIIQII', raw, 0, 100_000, 100_000, 0, 200_000, 200_000, 0)
            # Record 0..3: gemm_compute [110_000..135_000], tma_wait [140_000..160_000]
            recs = [
                ((110_000 << SITE_ID_BITS) | 1, 0),
                ((135_000 << SITE_ID_BITS) | 2, 0),
                ((140_000 << SITE_ID_BITS) | 3, 0),
                ((160_000 << SITE_ID_BITS) | 4, 0),
            ]
            for i, (w, p) in enumerate(recs):
                struct.pack_into('<II', raw, WARP_HEADER_BYTES + i * 8, w, p)
            report = {
                'backend': 'standalone_sm_clock',
                'kernel': 'demo',
                'original_register_count': 64,
                'candidate_register_count': 64,
                'warp_header_bytes': 32,
                'warp_record_bytes': 8,
                'warp_slab_bytes': slab,
                'capacity_per_warp': 10,
                'overflow_mode': 'stop',
                'sites': [
                    {'site_id': 1, 'name': 'gemm_compute', 'phase': 'start', 'original_pc': 0x10},
                    {'site_id': 2, 'name': 'gemm_compute', 'phase': 'end', 'original_pc': 0x20},
                    {'site_id': 3, 'name': 'tma_wait', 'phase': 'start', 'original_pc': 0x30},
                    {'site_id': 4, 'name': 'tma_wait', 'phase': 'end', 'original_pc': 0x40},
                ],
                'sass': {
                    'version': 1,
                    'instructions': {0x10: 'HGMMA', 0x20: 'NOP', 0x30: 'MBARRIER.WAIT', 0x40: 'EXIT'},
                    'lines': {0x30: 'demo.cu:4'},
                    'files': [str(src)],
                    'file_lines': {0x30: [0, 4]},
                },
            }
            (root / 'trace.bin').write_bytes(raw)
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'launch.json').write_text(json.dumps({'grid': [1, 1, 1], 'block': [32, 1, 1]}))
            (root / 'pm.json').write_text(json.dumps(self._sample_pm(0, 50_000)))

            decoded = load_decoded_or_raw(root)
            self.assertIn('hardware_utilization', decoded)
            self.assertIn('bubble_stats', decoded)
            text = format_trace_summary(decoded)
            self.assertIn('Hardware Utilization', text)
            self.assertIn('tma_wait (100.0%)', text)

            brief = build_agent_summary(root)
            self.assertEqual(brief['gpr_delta'], 0)
            self.assertEqual(brief['hardware_utilization']['dips'][0]['top_active_phases'][0]['phase'], 'tma_wait')
            self.assertEqual(brief['bubbles']['top_gaps'][0]['from_phase'], 'gemm_compute')
            self.assertEqual(brief['bubbles']['top_gaps'][0]['to_phase'], 'tma_wait')
            self.assertEqual(brief['bubbles']['top_gaps'][0]['gap_ns'], 5000)
            by_name = {b['phase']: b for b in brief['top_bottlenecks']}
            self.assertIn('__syncthreads(); // wait here', '\n'.join(by_name['tma_wait']['context']['snippet']))
            # Verify SASS fallback when file_lines has no mapping for gemm_compute (PC 0x10).
            self.assertIn('HGMMA', '\n'.join(by_name['gemm_compute']['context']['sass']))

            # Verify pcsamp.json surfaces compact pc_stalls in build_agent_summary when kernel matches,
            # and is omitted when pcsamp.json belongs to a different kernel (P1-07).
            (root / 'pcsamp.json').write_text(json.dumps({
                'version': 1,
                'kernel': 'other_kernel',
                'launches_sampled': 1,
                'sampling_period_cycles': 32,
                'total_samples': 1000,
                'stalled_samples': 800,
                'dropped_samples': 0,
                'pcs': [{'pc': 0x10, 'stalled_samples': 500, 'dominant_reason': 'long_scoreboard'}],
            }))
            self.assertNotIn('pc_stalls', build_agent_summary(root))

            (root / 'pcsamp.json').write_text(json.dumps({
                'version': 1,
                'kernel': 'demo',
                'launches_sampled': 1,
                'sampling_period_cycles': 32,
                'total_samples': 1000,
                'stalled_samples': 800,
                'dropped_samples': 0,
                'pcs': [
                    {'pc': 0x10, 'stalled_samples': 500, 'dominant_reason': 'long_scoreboard'},
                    {'pc': 0x40, 'stalled_samples': 300, 'dominant_reason': 'barrier'},
                ],
            }))
            brief_pc = build_agent_summary(root)
            self.assertEqual(brief_pc['pc_stalls']['stalled_samples'], 800)
            self.assertEqual(brief_pc['pc_stalls']['top_pcs'][0]['pc'], '0x10')
            self.assertEqual(brief_pc['pc_stalls']['top_pcs'][0]['reason'], 'long_scoreboard')
            self.assertIn('HGMMA', brief_pc['pc_stalls']['top_pcs'][0]['sass'])

    def test_pm_missing_sample_gap_does_not_fabricate_continuous_dip(self) -> None:
        # Two isolated 1 us low-utilization samples separated by a 69 us gap must NOT merge into a 71 us dip.
        pm = {
            'version': 1,
            'chip': 'GH100',
            'requested_interval_ns': 1000,
            'truncated': False,
            'metrics': {
                'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'},
            },
            'clock_anchors': [
                {'globaltimer_ns': 90_000, 'cupti_before_ns': 90_000, 'cupti_after_ns': 90_100},
                {'globaltimer_ns': 210_000, 'cupti_before_ns': 210_000, 'cupti_after_ns': 210_100},
            ],
            'samples': [
                {'start_ns': 100_000, 'end_ns': 101_000, 'values': {'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': 90.0}},
                {'start_ns': 120_000, 'end_ns': 121_000, 'values': {'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': 10.0}},
                {'start_ns': 190_000, 'end_ns': 191_000, 'values': {'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': 10.0}},
            ],
        }
        acc = PmPhaseAccumulator(pm, 100_000, 200_000)
        hw = acc.summarize(min_dip_ns=5_000)
        self.assertEqual(hw['dips'], [])

    def test_select_target_capture_respects_sparse_rank_ids(self) -> None:
        c0 = Capture(path=Path('a'), report={}, launch={'rank': 0})
        c2 = Capture(path=Path('b'), report={}, launch={'rank': 2})
        self.assertEqual(select_target_capture([c0, c2], rank=2)[0], 1)
        with self.assertRaisesRegex(ValueError, 'Rank 1 not found'):
            select_target_capture([c0, c2], rank=1)

    def test_wait_decomposition_normal_and_late_producer(self) -> None:
        # Case 1 (B >= I): I=100, B=160, E=200 -> hidden=60, pre_issue=0, post_issue=40, exposed=40, total=100 (40% exposed).
        v_normal = Visit(
            track='TMA_K',
            waits=[Wait(
                begin=WarpEvent(warp=4, order=1, site=2, cycle=160, ns=160, payload=0),
                end=WarpEvent(warp=4, order=2, site=3, cycle=200, ns=200, payload=0),
                cycles=40,
            )],
            confirmed=[[WarpEvent(warp=0, order=0, site=1, cycle=100, ns=100, payload=0x1000)]],
        )
        # Case 2 (B < I, late producer): B=80, I=100, E=150 -> hidden=0, pre_issue=20, post_issue=50, exposed=70, total=70 (100% exposed).
        v_late = Visit(
            track='TMA_V',
            waits=[Wait(
                begin=WarpEvent(warp=4, order=3, site=5, cycle=80, ns=80, payload=0),
                end=WarpEvent(warp=4, order=4, site=6, cycle=150, ns=150, payload=0),
                cycles=70,
            )],
            confirmed=[[WarpEvent(warp=0, order=1, site=4, cycle=100, ns=100, payload=0x2000)]],
        )
        analysis = Analysis(cta=(0, 0, 0), selection='test', origin='automatic', sites={}, roles={}, backend='standalone_sm_clock',
                            visits=[v_normal, v_late])
        rows = {r['track']: r for r in summarize_async_waits(analysis)}
        d_norm = rows['TMA_K']['decomposition']
        self.assertEqual((d_norm['total_span_p50'], d_norm['hidden_p50'], d_norm['pre_issue_wait_p50'],
                          d_norm['post_issue_wait_p50'], d_norm['exposed_p50'], d_norm['exposed_pct']),
                         (100, 60, 0, 40, 40, 40.0))
        d_late = rows['TMA_V']['decomposition']
        self.assertEqual((d_late['total_span_p50'], d_late['hidden_p50'], d_late['pre_issue_wait_p50'],
                          d_late['post_issue_wait_p50'], d_late['exposed_p50'], d_late['exposed_pct']),
                         (70, 0, 20, 50, 70, 100.0))

    def test_agent_summary_surfaces_tma_only_automatic_async_capture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            slab = 128
            raw = bytearray(slab * 2)  # 2 warps: W0 producer, W1 consumer
            # W0: entry=1000ns(clk=1000), exit=2000ns(clk=2000), issue site 1 at clk=1100 payload=0x4000
            struct.pack_into('<QIIQII', raw, 0, 1000, 1000, 0, 2000, 2000, 0)
            struct.pack_into('<II', raw, WARP_HEADER_BYTES, (1100 << SITE_ID_BITS) | 1, 0x4000)
            # W1: entry=1000ns(clk=1000), exit=2000ns(clk=2000), wait start site 2 at clk=1160 payload=0x4000, end site 3 at clk=1200
            struct.pack_into('<QIIQII', raw, slab, 1000, 1000, 0, 2000, 2000, 0)
            struct.pack_into('<II', raw, slab + WARP_HEADER_BYTES, (1160 << SITE_ID_BITS) | 2, 0x4000)
            struct.pack_into('<II', raw, slab + WARP_HEADER_BYTES + 8, (1200 << SITE_ID_BITS) | 3, 0x4000)
            report = {
                'backend': 'standalone_sm_clock',
                'kernel': 'tma_demo',
                'original_register_count': 64,
                'candidate_register_count': 64,
                'warp_header_bytes': 32,
                'warp_record_bytes': 8,
                'warp_slab_bytes': slab,
                'capacity_per_warp': 10,
                'overflow_mode': 'stop',
                'sites': [
                    {'site_id': 1, 'name': 'tma_issue_0', 'phase': 'mark', 'original_pc': 0x10, 'has_payload': True},
                    {'site_id': 2, 'name': 'tma_wait_0', 'phase': 'start', 'original_pc': 0x20, 'has_payload': True},
                    {'site_id': 3, 'name': 'tma_wait_0', 'phase': 'end', 'original_pc': 0x30, 'has_payload': True},
                ],
                'async_bindings': {
                    'version': 1,
                    'tma': {'issues': [1], 'waits': [[2, 3]]},
                    'unknown': [],
                },
            }
            (root / 'trace.bin').write_bytes(raw)
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'launch.json').write_text(json.dumps({'grid': [1, 1, 1], 'block': [64, 1, 1]}))

            decoded = load_decoded_or_raw(root)
            self.assertIn('async_summary', decoded)
            brief = build_agent_summary(root)
            self.assertIn('async_in_flight', brief)
            tracks = brief['async_in_flight']['tracks']
            self.assertEqual(len(tracks), 1)
            t = next(iter(tracks.values()))
            self.assertEqual(t['wait_decomposition']['total_span_p50'], 100)
            self.assertEqual(t['wait_decomposition']['hidden_p50'], 60)
            self.assertEqual(t['wait_decomposition']['exposed_p50'], 40)
            self.assertEqual(t['wait_decomposition']['exposed_pct'], 40.0)

    def test_format_agent_summary_compact_and_priority_ordered(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            slab = 128
            raw = bytearray(slab)
            struct.pack_into('<QIIQII', raw, 0, 1000, 1000, 0, 12_000, 12_000, 0)
            struct.pack_into('<II', raw, WARP_HEADER_BYTES, (2000 << SITE_ID_BITS) | 1, 0)
            struct.pack_into('<II', raw, WARP_HEADER_BYTES + 8, (10_000 << SITE_ID_BITS) | 2, 0)
            report = {
                'backend': 'standalone_sm_clock',
                'kernel': 'demo_kernel',
                'original_register_count': 64,
                'candidate_register_count': 64,
                'warp_header_bytes': 32,
                'warp_record_bytes': 8,
                'warp_slab_bytes': slab,
                'capacity_per_warp': 10,
                'overflow_mode': 'stop',
                'sites': [
                    {'site_id': 1, 'name': 'wait_k', 'phase': 'start', 'original_pc': 0x10},
                    {'site_id': 2, 'name': 'wait_k', 'phase': 'end', 'original_pc': 0x20},
                ],
                'sass': {
                    'instructions': {'0': 'NOP', '16': 'WARPGROUP.DEPBAR.LE gsb0, 0x0', '32': 'FADD R1, R2, R3', '48': 'EXIT'},
                },
            }
            pm = {
                'version': 1,
                'chip': 'GH100',
                'requested_interval_ns': 1000,
                'truncated': False,
                'metrics': {'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'}},
                'clock_anchors': [
                    {'globaltimer_ns': 1000, 'cupti_before_ns': 1000, 'cupti_after_ns': 1010},
                    {'globaltimer_ns': 12_000, 'cupti_before_ns': 12_000, 'cupti_after_ns': 12_010},
                ],
                'samples': [
                    {'start_ns': 2000 + i * 1000, 'end_ns': 3000 + i * 1000,
                     'values': {'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': 10.0}}
                    for i in range(8)
                ],
            }
            (root / 'trace.bin').write_bytes(raw)
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'launch.json').write_text(json.dumps({'grid': [1, 1, 1], 'block': [32, 1, 1]}))
            (root / 'pm.json').write_text(json.dumps(pm))

            brief = build_agent_summary(root)
            keys = list(brief.keys())
            self.assertLess(keys.index('hardware_utilization'), keys.index('top_bottlenecks'))
            self.assertLess(keys.index('top_bottlenecks'), keys.index('bubbles'))
            self.assertEqual(len(brief['top_bottlenecks'][0]['context']['sass']), 3)
            rendered = format_agent_summary(brief)
            self.assertEqual(json.loads(rendered), brief)
            self.assertLess(len(rendered), 1800)

    def test_hw_sol_four_pipe_primary_selection_timeline_and_compare_delta(self) -> None:
        from aiket.views.compare import compare_traces, format_comparison

        # Build a 100 us DRAM-bound trace:
        #   0..10 us: prologue ramp (dram 10%, l2 15%, tensor 5%)
        #  10..40 us: steady active (dram 80%, l2 55%, tensor 20%)
        #  40..50 us: mid dip (dram 15%, l2 10%, tensor 5%)
        #  50..90 us: steady active (dram 80%, l2 55%, tensor 20%)
        #  90..100 us: epilogue drain (dram 10%, l2 10%, tensor 5%)
        samples = []
        for i in range(100):
            g0, g1 = 100_000 + i * 1000, 101_000 + i * 1000
            if i < 10:
                t, l2, dr = 5.0, 15.0, 10.0
            elif 40 <= i < 50:
                t, l2, dr = 5.0, 10.0, 15.0
            elif i >= 90:
                t, l2, dr = 5.0, 10.0, 10.0
            else:
                t, l2, dr = 20.0, 55.0, 80.0
            samples.append({
                'start_ns': g0, 'end_ns': g1,
                'values': {
                    'sm__cycles_active.avg.pct_of_peak_sustained_elapsed': 99.0,
                    'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': t,
                    'lts__throughput.avg.pct_of_peak_sustained_elapsed': l2,
                    'dram__throughput.avg.pct_of_peak_sustained_elapsed': dr,
                },
            })
        pm_dram = {
            'version': 1, 'chip': 'GH100', 'requested_interval_ns': 1000, 'truncated': False,
            'metrics': {
                'sm__cycles_active.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'},
                'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'},
                'lts__throughput.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'lts'},
                'dram__throughput.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'dram'},
            },
            'clock_anchors': [
                {'globaltimer_ns': 90_000, 'cupti_before_ns': 89_995, 'cupti_after_ns': 90_005},
                {'globaltimer_ns': 210_000, 'cupti_before_ns': 209_995, 'cupti_after_ns': 210_005},
            ],
            'samples': samples,
        }
        acc = PmPhaseAccumulator(pm_dram, 100_000, 200_000)
        acc.observe_range('mbar_wait', 140_000, 150_000)
        hw = acc.summarize()
        self.assertEqual(hw['primary_metric'], 'dram_throughput_pct')
        self.assertIn('l2_throughput_pct', hw['metrics'])
        sol = hw['hw_sol']
        self.assertEqual(sol['primary_pipe'], 'dram_throughput_pct')
        self.assertEqual(sol['timeline_us'], {
            'prologue_ramp': 10.0, 'steady_active': 70.0, 'mid_dips': 10.0, 'epilogue_drain': 10.0,
        })
        lb = sol['loss_breakdown_us']
        # Ramp: 10*(1-0.15)=8.5, steady: 70*(1-0.80)=14.0, mid_dip: 10*(1-0.15)=8.5, drain: 10*(1-0.10)=9.0 -> 40.0 us
        self.assertAlmostEqual(lb['ramp'], 8.5, places=2)
        self.assertAlmostEqual(lb['steady_underutil'], 14.0, places=2)
        self.assertAlmostEqual(lb['mid_dips'], 8.5, places=2)
        self.assertAlmostEqual(lb['drain'], 9.0, places=2)
        self.assertAlmostEqual(sum(lb.values()), sol['hw_headroom_us'], places=2)
        self.assertEqual(len(hw['dips']), 1)
        self.assertEqual(hw['dips'][0]['offset_us'], [40.0, 50.0])

        # Verify L2-bound kernel picks l2_throughput_pct.
        pm_l2 = json.loads(json.dumps(pm_dram))
        for s in pm_l2['samples']:
            s['values']['lts__throughput.avg.pct_of_peak_sustained_elapsed'] = 88.0
            s['values']['dram__throughput.avg.pct_of_peak_sustained_elapsed'] = 15.0
        hw_l2 = PmPhaseAccumulator(pm_l2, 100_000, 200_000).summarize()
        self.assertEqual(hw_l2['primary_metric'], 'l2_throughput_pct')
        self.assertEqual(hw_l2['hw_sol']['primary_pipe'], 'l2_throughput_pct')

        # Verify compare_traces computes hw_sol_delta cleanly.
        base = {'phase_stats': {'w': {'count': 10, 'p50_cycles': 100, 'p50_ns': 100}}, 'hardware_utilization': hw}
        cand = {'phase_stats': {'w': {'count': 10, 'p50_cycles': 80, 'p50_ns': 80}}, 'hardware_utilization': hw_l2}
        diff = compare_traces(base, cand)
        self.assertIn('hw_sol_delta', diff)
        self.assertIn('l2_throughput_pct', diff['hw_sol_delta'])
        self.assertIn('hw_headroom_us', diff['hw_sol_delta'])
        self.assertIn('Hardware SOL & Timeline', format_comparison(diff))

    def test_warp_roles_and_device_metadata_in_agent_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            slab = 128
            # 1 CTA with 4 warps: W0-W1 hit tma_wait; W2-W3 hit wgmma_wait.
            raw = bytearray(slab * 4)
            for w in range(4):
                off = w * slab
                struct.pack_into('<QIIQII', raw, off, 100_000, 100_000, 0, 200_000, 200_000, 0)
                if w < 2:
                    recs = [((110_000 << SITE_ID_BITS) | 1, 0), ((140_000 << SITE_ID_BITS) | 2, 0)]
                else:
                    recs = [((120_000 << SITE_ID_BITS) | 3, 0), ((180_000 << SITE_ID_BITS) | 4, 0)]
                for i, (word, pay) in enumerate(recs):
                    struct.pack_into('<II', raw, off + WARP_HEADER_BYTES + i * 8, word, pay)
            report = {
                'backend': 'standalone_sm_clock',
                'kernel': 'role_demo',
                'original_register_count': 64,
                'candidate_register_count': 64,
                'warp_header_bytes': 32,
                'warp_record_bytes': 8,
                'warp_slab_bytes': slab,
                'capacity_per_warp': 10,
                'overflow_mode': 'stop',
                'sites': [
                    {'site_id': 1, 'name': 'tma_wait', 'phase': 'start', 'original_pc': 0x10},
                    {'site_id': 2, 'name': 'tma_wait', 'phase': 'end', 'original_pc': 0x20},
                    {'site_id': 3, 'name': 'wgmma_wait', 'phase': 'start', 'original_pc': 0x30},
                    {'site_id': 4, 'name': 'wgmma_wait', 'phase': 'end', 'original_pc': 0x40},
                ],
                'sass': {'instructions': {0x10: 'NOP', 0x20: 'NOP', 0x30: 'NOP', 0x40: 'EXIT'}},
            }
            (root / 'trace.bin').write_bytes(raw)
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'launch.json').write_text(json.dumps({
                'grid': [1, 1, 1], 'block': [128, 1, 1],
                'device_name': 'NVIDIA H20', 'sm_count': 78, 'hw_peak_bw_gbs': 4000.0,
            }))
            brief = build_agent_summary(root)
            self.assertEqual(brief['device'], {'name': 'NVIDIA H20', 'sm_count': 78, 'hw_peak_bw_gbs': 4000.0})
            self.assertEqual(len(brief['warp_roles']), 2)
            self.assertEqual(brief['warp_roles'][0]['warps'], '0-1')
            self.assertEqual(brief['warp_roles'][0]['top_phases'][0], {'phase': 'tma_wait', 'pct': 30.0})
            self.assertEqual(brief['warp_roles'][1]['warps'], '2-3')
            self.assertEqual(brief['warp_roles'][1]['top_phases'][0], {'phase': 'wgmma_wait', 'pct': 60.0})

    def test_below_threshold_pm_produces_no_fabricated_dips_and_caps_agent_warp_roles(self) -> None:
        from aiket.analysis.agent_summary import build_agent_summary, format_agent_summary
        from aiket.views.show import format_trace_summary

        pm_data = {
            'version': 1, 'chip': 'GH100', 'requested_interval_ns': 10_000, 'truncated': False,
            'metrics': {'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'}},
            'clock_anchors': [
                {'globaltimer_ns': 90_000, 'cupti_before_ns': 89_995, 'cupti_after_ns': 90_005},
                {'globaltimer_ns': 210_000, 'cupti_before_ns': 209_995, 'cupti_after_ns': 210_005},
            ],
            'samples': [
                {
                    'start_ns': 100_000 + i * 10_000, 'end_ns': 100_000 + (i + 1) * 10_000,
                    'values': {'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': 5.0},
                }
                for i in range(10)
            ],
        }
        acc = PmPhaseAccumulator(pm_data, 100_000, 200_000)
        res = acc.summarize()
        self.assertEqual(res['dips'], [])
        self.assertEqual(res['hw_sol']['timeline_us']['mid_dips'], 0.0)
        self.assertAlmostEqual(res['hw_sol']['timeline_us']['steady_active'], 100.0, places=1)
        rendered = format_trace_summary(dict(
            fidelity=dict(status='ok', backend='standalone_sm_clock', register_delta=0, window_shifted_sites=0, issues=[]),
            kernel='k', active_warps=1, anchored_sms=1, effective_sm_clock_mhz=1000.0,
            total_events=0, total_ranges=0, unmatched_events=0, overflow_warps=0,
            phase_stats={}, hardware_utilization=res,
        ))
        self.assertIn('Hardware SOL', rendered)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            many_roles = [
                dict(warps=str(w), warp_count=1, median_span_us=100.0 + w, recorded_pct=10.0,
                     top_phases=[dict(phase=f'p{w}', pct=10.0)])
                for w in range(32)
            ]
            (root / 'patched.json').write_text(json.dumps(dict(
                kernel='k', sites=[], capacity_per_warp=0, warp_slab_bytes=32, warp_header_bytes=32, warp_record_bytes=8)))
            (root / 'launch.json').write_text(json.dumps(dict(kernel='k', grid=[1, 1, 1], block=[1024, 1, 1])))
            (root / 'trace.bin').write_bytes(b'\0' * (32 * 32))
            (root / 'summary.json').write_text(json.dumps(dict(
                kernel='k', grid=[1, 1, 1], block=[1024, 1, 1],
                fidelity=dict(status='ok', backend='standalone_sm_clock', issues=[]),
                launch_tail=dict(kernel_span_ns=100_000, drain_tail_ns=0),
                clock_summary=dict(effective_sm_clock_mhz=1500.0, anchored_sms=1),
                phase_stats={}, bubble_stats=dict(warps_with_ranges=0, bubble_ratio_pct=0.0, top_gaps=[]),
                warp_roles=many_roles,
            )))
            brief = build_agent_summary(root)
            self.assertEqual(len(brief['warp_roles']), 6)
            self.assertLess(len(format_agent_summary(brief)), 2048)

    def test_triage_prefix_aliases_groups_and_multi_launch_pass_merge(self) -> None:
        self.assertEqual(
            strip_pm_prefix('TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed'),
            'sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed',
        )
        self.assertEqual(
            metric_alias('TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed'),
            'tensor_active_pct',
        )
        self.assertEqual(
            metric_alias('SM_A.TriageCompute.sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed'),
            'sfu_pipe_pct',
        )
        self.assertEqual(
            metric_alias('LTS.TriageCompute.lts__throughput.avg.pct_of_peak_sustained_elapsed'),
            'l2_throughput_pct',
        )
        self.assertEqual(
            metric_alias('FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed'),
            'dram_throughput_pct',
        )
        self.assertEqual(metric_group('sfu_pipe_pct'), 'compute')
        self.assertEqual(metric_group('l2_hit_rate_pct'), 'memory')
        self.assertEqual(metric_group('regs_allocated_pct'), 'resources')
        self.assertEqual(metric_group('stall_long_scoreboard_pct'), 'stalls')
        self.assertEqual(metric_group('nvlink_tx_bps'), 'interconnect')
        self.assertEqual(metric_unit('NVLTX.TriageCompute.nvltx__bytes_packet_request_data_user.sum.per_second'), 'bytes_per_sec')
        self.assertEqual(metric_unit('l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum.per_cycle_elapsed'), 'per_cycle')

        # Simulate a 2-pass multi-launch capture:
        # Pass 0 ran on launch 1 during GPU [10_000 .. 110_000] ns (100 us) with SM_B L1 hit rate + anchor warps.
        # Pass 1 ran on launch 2 (the published trace) during GPU [500_000 .. 600_000] ns (100 us) with Tensor + DRAM + SFU.
        pass0_samples = [
            {
                'start_ns': 10_000 + i * 10_000,
                'end_ns': 10_000 + (i + 1) * 10_000,
                'values': {
                    'TPC.TriageCompute.tpc__warps_active_shader_cs_realtime.avg.pct_of_peak_sustained_elapsed': 85.0,
                    'SM_B.TriageCompute.l1tex__t_sector_hit_rate.pct': 74.0 if i < 5 else 24.0,
                },
            }
            for i in range(10)
        ]
        pass1_samples = [
            {
                'start_ns': 500_000 + i * 10_000,
                'end_ns': 500_000 + (i + 1) * 10_000,
                'values': {
                    'TPC.TriageCompute.tpc__warps_active_shader_cs_realtime.avg.pct_of_peak_sustained_elapsed': 85.0,
                    'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': 88.0,
                    'SM_A.TriageCompute.sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed': 31.0,
                    'FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed': 22.0,
                },
            }
            for i in range(10)
        ]
        pm_multi = {
            'version': 1,
            'preset': 'full',
            'passes': 1,
            'passes_requested': 2,
            'passes_collected': 2,
            'active_pass_index': 1,
            'chip': 'GH100',
            'requested_interval_ns': 10_000,
            'truncated': False,
            'skipped_metrics': ['NVLTX.TriageCompute.nvltx__bytes_packet_request_data_user.sum.per_second'],
            'metrics': {
                'TPC.TriageCompute.tpc__warps_active_shader_cs_realtime.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'tpc'},
                'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'tpc'},
                'SM_A.TriageCompute.sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'},
                'FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'fbsp'},
            },
            'clock_anchors': [
                {'globaltimer_ns': 490_000, 'cupti_before_ns': 489_990, 'cupti_after_ns': 490_010},
                {'globaltimer_ns': 610_000, 'cupti_before_ns': 609_990, 'cupti_after_ns': 610_010},
            ],
            'samples': pass1_samples,
            'pass_captures': [
                {
                    'pass_index': 0,
                    'launch_generation': 1,
                    'truncated': False,
                    'metrics': {
                        'TPC.TriageCompute.tpc__warps_active_shader_cs_realtime.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'tpc'},
                        'SM_B.TriageCompute.l1tex__t_sector_hit_rate.pct': {'hw_unit': 'sm'},
                    },
                    'clock_anchors': [
                        {'globaltimer_ns': 5_000, 'cupti_before_ns': 4_990, 'cupti_after_ns': 5_010},
                        {'globaltimer_ns': 115_000, 'cupti_before_ns': 114_990, 'cupti_after_ns': 115_010},
                    ],
                    'samples': pass0_samples,
                },
                {
                    'pass_index': 1,
                    'launch_generation': 2,
                    'truncated': False,
                    'metrics': {
                        'TPC.TriageCompute.tpc__warps_active_shader_cs_realtime.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'tpc'},
                        'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'tpc'},
                        'SM_A.TriageCompute.sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'},
                        'FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'fbsp'},
                    },
                    'clock_anchors': [
                        {'globaltimer_ns': 490_000, 'cupti_before_ns': 489_990, 'cupti_after_ns': 490_010},
                        {'globaltimer_ns': 610_000, 'cupti_before_ns': 609_990, 'cupti_after_ns': 610_010},
                    ],
                    'samples': pass1_samples,
                },
            ],
        }
        clock = fit_pm_clock(pm_multi)
        windows = sample_windows(pm_multi, clock, 500_000, 600_000)
        self.assertEqual(len(windows), 10)
        self.assertAlmostEqual(windows[0].values['SM_B.TriageCompute.l1tex__t_sector_hit_rate.pct'], 74.0, places=1)
        self.assertAlmostEqual(windows[9].values['SM_B.TriageCompute.l1tex__t_sector_hit_rate.pct'], 24.0, places=1)

        acc = PmPhaseAccumulator(pm_multi, 500_000, 600_000)
        acc.observe_range('first_half', 500_000, 550_000)
        acc.observe_range('second_half', 550_000, 600_000)
        summary = acc.summarize()
        self.assertEqual(summary['preset'], 'full')
        self.assertEqual(summary['passes_requested'], 2)
        self.assertEqual(summary['passes_collected'], 2)
        self.assertEqual(summary['alignment'], 'anchored_multi_launch')
        self.assertEqual(summary['primary_metric'], 'tensor_active_pct')
        self.assertAlmostEqual(summary['metrics']['sfu_pipe_pct']['mean'], 31.0, places=1)
        self.assertEqual(summary['metrics']['l1_hit_rate_pct']['group'], 'memory')
        self.assertEqual(summary['metrics']['l1_hit_rate_pct']['source'], 'secondary_pass')
        self.assertAlmostEqual(summary['phase_hardware']['first_half']['l1_hit_rate_pct'], 74.0, places=1)
        self.assertAlmostEqual(summary['phase_hardware']['second_half']['l1_hit_rate_pct'], 24.0, places=1)

    def test_secondary_pass_rejects_truncated_unanchored_and_mismatched_duration_and_formats_units(self) -> None:
        from aiket.views.show import format_trace_summary

        # Primary launch spans [100_000 .. 120_000] ns (20 us).
        # Secondary passes:
        #   pass 1: truncated -> rejected
        #   pass 2: missing clock_anchors -> rejected
        #   pass 3: 1 us duration (mismatched vs 20 us primary) with 96% Tensor -> rejected (no fabricated stretch!)
        primary_samples = [
            {
                'start_ns': 100_000 + i * 2_000,
                'end_ns': 100_000 + (i + 1) * 2_000,
                'values': {
                    'TPC.TriageCompute.sm__cycles_active.avg.pct_of_peak_sustained_elapsed': 90.0,
                    'NVLTX.TriageCompute.nvltx__bytes_packet_request_data_user.sum.per_second': 58_200_000_000.0,
                },
            }
            for i in range(10)
        ]
        pm_bad_sec = {
            'version': 1, 'chip': 'GH100', 'requested_interval_ns': 2_000, 'truncated': False,
            'active_pass_index': 0, 'passes_requested': 4, 'passes_collected': 4,
            'metrics': {
                'TPC.TriageCompute.sm__cycles_active.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'tpc'},
                'NVLTX.TriageCompute.nvltx__bytes_packet_request_data_user.sum.per_second': {'hw_unit': 'nvltx'},
            },
            'clock_anchors': [
                {'globaltimer_ns': 95_000, 'cupti_before_ns': 94_995, 'cupti_after_ns': 95_005},
                {'globaltimer_ns': 125_000, 'cupti_before_ns': 124_995, 'cupti_after_ns': 125_005},
            ],
            'samples': primary_samples,
            'pass_captures': [
                {'pass_index': 0, 'truncated': False, 'metrics': {}, 'clock_anchors': [], 'samples': primary_samples},
                {
                    'pass_index': 1, 'truncated': True,
                    'metrics': {'SM_B.TriageCompute.l1tex__t_sector_hit_rate.pct': {'hw_unit': 'sm'}},
                    'clock_anchors': [{'globaltimer_ns': 10_000, 'cupti_before_ns': 9_995, 'cupti_after_ns': 10_005}],
                    'samples': [{'start_ns': 10_000, 'end_ns': 30_000, 'values': {'SM_B.TriageCompute.l1tex__t_sector_hit_rate.pct': 99.0}}],
                },
                {
                    'pass_index': 2, 'truncated': False,
                    'metrics': {'SM_B.TriageCompute.sm__ctas_active.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'}},
                    'clock_anchors': [],
                    'samples': [{'start_ns': 40_000, 'end_ns': 60_000, 'values': {'SM_B.TriageCompute.sm__ctas_active.avg.pct_of_peak_sustained_elapsed': 50.0}}],
                },
                {
                    'pass_index': 3, 'truncated': False,
                    'metrics': {'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'tpc'}},
                    'clock_anchors': [{'globaltimer_ns': 1_000, 'cupti_before_ns': 995, 'cupti_after_ns': 1_005}],
                    'samples': [
                        {'start_ns': 1_000, 'end_ns': 2_000, 'values': {
                            'TPC.TriageCompute.sm__cycles_active.avg.pct_of_peak_sustained_elapsed': 90.0,
                            'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': 96.0,
                        }},
                    ],
                },
            ],
        }
        acc = PmPhaseAccumulator(pm_bad_sec, 100_000, 120_000)
        acc.observe_range('tail', 110_000, 120_000)
        summary = acc.summarize()
        self.assertEqual(summary['alignment'], 'anchored')
        self.assertNotIn('tensor_active_pct', summary['metrics'])
        self.assertNotIn('l1_hit_rate_pct', summary['metrics'])
        self.assertEqual(len(summary['secondary_pass_warnings']), 3)
        self.assertNotIn('tensor_active_pct', summary['phase_hardware']['tail'])
        # Non-percentage NVLink metric formats as GB/s (never %) in terminal summary.
        rendered = format_trace_summary(dict(
            fidelity=dict(status='ok', backend='standalone_sm_clock', register_delta=0, window_shifted_sites=0, issues=[]),
            kernel='k', active_warps=1, anchored_sms=1, effective_sm_clock_mhz=1000.0,
            total_events=0, total_ranges=0, unmatched_events=0, overflow_warps=0,
            phase_stats={}, hardware_utilization=summary,
        ))
        self.assertIn('58.20 GB/s', rendered)
        self.assertNotIn('58200000000.0%', rendered)

    def test_apply_pm_env_presets_and_custom_override(self) -> None:
        env: dict[str, str] = {}
        out = Path('/tmp/aiket_pm_env_test')
        _apply_pm_env(env, out, pm_enabled=True, pm_interval_ns=2000, pm_metrics=None, pm_preset='default')
        self.assertEqual(env['AIKET_PM_PRESET'], 'default')
        self.assertEqual(env['AIKET_PM_ADAPTIVE'], '1')
        self.assertEqual(env['AIKET_PM_MAX_PASSES'], '1')
        self.assertIn('SM_A.TriageCompute.sm__inst_executed_pipe_xu_realtime', env['AIKET_PM_METRICS'])

        _apply_pm_env(env, out, pm_enabled=True, pm_interval_ns=1000, pm_metrics=None, pm_preset='full')
        self.assertEqual(env['AIKET_PM_PRESET'], 'full')
        self.assertEqual(env['AIKET_PM_MAX_PASSES'], '3')

        _apply_pm_env(env, out, pm_enabled=True, pm_interval_ns=1000, pm_metrics=['dram__throughput.avg.pct_of_peak_sustained_elapsed'], pm_preset='full')
        self.assertEqual(env['AIKET_PM_PRESET'], 'custom')
        self.assertEqual(env['AIKET_PM_ADAPTIVE'], '0')
        self.assertEqual(env['AIKET_PM_MAX_PASSES'], '1')

        with self.assertRaises(ValueError):
            _apply_pm_env(env, out, pm_enabled=True, pm_interval_ns=1000, pm_metrics=None, pm_preset='bogus')

    def test_agent_summary_trims_25_metric_phase_hw_and_surfaces_suggested_capacity(self) -> None:
        from typing import cast
        from aiket.analysis.agent_summary import build_agent_summary, format_agent_summary
        from aiket.timeline.scan import HEADER, RECORD

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            # 1 warp with capacity=4 and head=5 (overflow!)
            raw = bytearray(32 + 4 * 8)
            HEADER.pack_into(raw, 0, 1000, 0, 0, 11000, 10000, 5)
            RECORD.pack_into(raw, 32, (1000 << 6) | 1, 0)
            RECORD.pack_into(raw, 40, (5000 << 6) | 2, 0)
            RECORD.pack_into(raw, 48, (6000 << 6) | 1, 0)
            RECORD.pack_into(raw, 56, (9000 << 6) | 2, 0)
            report = {
                'backend': 'standalone_sm_clock',
                'kernel': 'demo_25pm',
                'capacity_per_warp': 4,
                'warp_header_bytes': 32,
                'warp_record_bytes': 8,
                'warp_slab_bytes': len(raw),
                'original_register_count': 64,
                'candidate_register_count': 64,
                'sites': [
                    {'site_id': 1, 'name': 'wait_0', 'phase': 'start', 'original_pc': 0x10},
                    {'site_id': 2, 'name': 'wait_0', 'phase': 'end', 'original_pc': 0x20},
                ],
                'sass': {'instructions': {'16': 'WARPGROUP.DEPBAR.LE gsb0, 0x0', '32': 'EXIT'}},
            }
            all_metrics = {
                'TPC.TriageCompute.sm__cycles_active.avg.pct_of_peak_sustained_elapsed': 99.0,
                'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': 92.0,
                'SM_A.TriageCompute.sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed': 24.0,
                'TPC.TriageCompute.sm__inst_executed_pipe_fma_realtime.avg.pct_of_peak_sustained_elapsed': 16.0,
                'TPC.TriageCompute.sm__inst_executed_pipe_alu_realtime.avg.pct_of_peak_sustained_elapsed': 15.0,
                'SM_A.TriageCompute.sm__inst_executed_pipe_uniform_realtime.avg.pct_of_peak_sustained_elapsed': 7.0,
                'LTS.TriageCompute.lts__throughput.avg.pct_of_peak_sustained_elapsed': 64.0,
                'FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed': 10.0,
                'SM_A.TriageCompute.l1tex__throughput.avg.pct_of_peak_sustained_elapsed': 70.0,
                'SM_A.TriageCompute.sm__warps_active.avg.pct_of_peak_sustained_elapsed': 14.0,
                'SM_C.TriageCompute.smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct': 0.9,
                'NVL.TriageCompute.nvlrx__bytes.sum.per_second': 0.0,
                'NVL.TriageCompute.nvltx__bytes.sum.per_second': 0.0,
            }
            pm = {
                'version': 1, 'chip': 'GH100', 'requested_interval_ns': 1000, 'truncated': False,
                'metrics': {k: {'hw_unit': 'sm'} for k in all_metrics},
                'clock_anchors': [
                    {'globaltimer_ns': 1000, 'cupti_before_ns': 1000, 'cupti_after_ns': 1010},
                    {'globaltimer_ns': 12000, 'cupti_before_ns': 12000, 'cupti_after_ns': 12010},
                ],
                'samples': [
                    {'start_ns': 2000 + i * 1000, 'end_ns': 3000 + i * 1000, 'values': dict(all_metrics)}
                    for i in range(8)
                ],
            }
            (root / 'trace.bin').write_bytes(raw)
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'launch.json').write_text(json.dumps({'grid': [1, 1, 1], 'block': [32, 1, 1]}))
            (root / 'pm.json').write_text(json.dumps(pm))

            brief = build_agent_summary(root)
            self.assertEqual(brief['suggested_capacity'], 256)
            phw = cast(dict[str, float], cast(list[dict[str, object]], brief['top_bottlenecks'])[0]['hardware_mean'])
            self.assertLessEqual(len(phw), 6)
            self.assertIn('tensor_active_pct', phw)
            self.assertNotIn('alu_pipe_pct', phw)
            self.assertNotIn('nvlink_tx_bps', phw)
            self.assertLess(len(format_agent_summary(brief)), 3200)

    def test_hw_sol_steady_means_excludes_idle_launch_skew_ramp(self) -> None:
        # Simulate MegaMoE-like 20 us idle launch-skew prologue followed by 20 us active steady phase.
        samples = []
        for i in range(40):
            g0, g1 = 100_000 + i * 1000, 101_000 + i * 1000
            idle = i < 20
            samples.append({
                'start_ns': g0, 'end_ns': g1,
                'values': {
                    'TPC.TriageCompute.sm__cycles_active.avg.pct_of_peak_sustained_elapsed': 100.0,
                    'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': 0.0 if idle else 24.0,
                    'FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed': 1.0 if idle else 54.0,
                    'NVL.TriageCompute.nvltx__bytes_packet_request_data_user.sum.per_second': 0.0 if idle else 12e9,
                },
            })
        pm = {
            'version': 1, 'chip': 'GH100', 'requested_interval_ns': 1000, 'truncated': False,
            'metrics': {k: {'hw_unit': 'sm'} for k in samples[0]['values']},
            'clock_anchors': [
                {'globaltimer_ns': 90_000, 'cupti_before_ns': 89_995, 'cupti_after_ns': 90_005},
                {'globaltimer_ns': 150_000, 'cupti_before_ns': 149_995, 'cupti_after_ns': 150_005},
            ],
            'samples': samples,
        }
        acc = PmPhaseAccumulator(pm, 100_000, 140_000)
        summary = acc.summarize()
        # Whole-window DRAM mean is diluted (~27.5%), whereas steady_means recovers exact steady ~54.0%.
        self.assertAlmostEqual(summary['metrics']['dram_throughput_pct']['mean'], 27.5, places=1)
        steady = summary['hw_sol']['steady_means']
        self.assertAlmostEqual(steady['dram_throughput_pct'], 54.0, places=1)
        self.assertAlmostEqual(steady['tensor_active_pct'], 24.0, places=1)
        self.assertAlmostEqual(steady['nvlink_tx_bps'], 12e9, places=0)
