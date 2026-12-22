"""Tests for CUPTI PM Sampling alignment, per-phase hardware mean, and dip attribution."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from aiket.analysis.agent_summary import build_agent_summary, select_target_capture
from aiket.analysis.pm import PmPhaseAccumulator, fit_pm_clock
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
