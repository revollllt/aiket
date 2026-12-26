"""Unit tests for offline post-mortem queries, overflow guidance, and CUPTI overview summary."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from aiket.__main__ import main as aiket_main
from aiket.analysis.agent_summary import (
    build_agent_summary, build_phases_query, build_pm_window_query, build_stalls_query, build_tail_query,
)
from aiket.analysis.overview import format_overview_agent, format_overview_table, summarize_overview
from aiket.placement.inspect import inspect_pc_window, parse_pc_range_spec
from aiket.site_format import WARP_HEADER_BYTES


def _write_minimal_capture(root: Path, *, overflow_warps: int = 0) -> None:
    slab = 128
    raw = bytearray(slab)
    # 1 warp on SM 0: entry=100_000 ns (clk=100_000), exit=200_000 ns (clk=200_000) -> 1000 MHz
    struct.pack_into('<QIIQII', raw, 0, 100_000, 100_000, 0, 200_000, 200_000, 0)
    rec_count = 0
    if overflow_warps > 0:
        # Fill header flags / overflow count so decoder reports overflow.
        struct.pack_into('<QIIQII', raw, 0, 100_000, 100_000, 0, 200_000, 200_000, 0x8000_0000)
    # Record 0: start site 1 at 110_000; Record 1: end site 2 at 150_000
    struct.pack_into('<Q', raw, WARP_HEADER_BYTES + 0, (1 << 52) | 110_000)
    struct.pack_into('<Q', raw, WARP_HEADER_BYTES + 8, (2 << 52) | 150_000)
    rec_count = 2
    (root / 'trace.bin').write_bytes(bytes(raw))
    (root / 'launch.json').write_text(json.dumps({
        'kernel': 'demo_kernel',
        'grid': [1, 1, 1],
        'block': [32, 1, 1],
        'device': 0,
        'rank': 0,
        'device_name': 'NVIDIA H100 80GB HBM3',
        'sm_count': 132,
        'hw_peak_bw_gbs': 3352.0,
    }))
    (root / 'patched.json').write_text(json.dumps({
        'kernel': 'demo_kernel',
        'backend': 'standalone_sm_clock',
        'warp_slab_bytes': slab,
        'capacity_per_warp': 12,
        'original_register_count': 64,
        'candidate_register_count': 64,
        'sites': [
            {'site_id': 1, 'name': 'mma_loop', 'phase': 'start', 'original_pc': 0x100},
            {'site_id': 2, 'name': 'mma_loop', 'phase': 'end', 'original_pc': 0x140},
        ],
        'sass': {
            'version': 1,
            'files': ['/src/demo.cu'],
            'file_lines': {'256': [0, 10], '288': [0, 11], '320': [0, 12]},
            'instructions': {
                '256': 'HGMMA.64x128x16.BF16 R0, desc',
                '288': 'MUFU.EX2 R4, R4',
                '320': 'WARPGROUP.DEPBAR.LE gsb0, 0x0',
            },
            'lines': {
                '256': 'demo.cu:10',
                '288': 'demo.cu:11',
                '320': 'demo.cu:12',
            },
        },
    }))
    (root / 'pcsamp.json').write_text(json.dumps({
        'version': 1,
        'kernel': 'demo_kernel',
        'sampling_period_cycles': 128,
        'collection_mode': 'kernel_serialized',
        'total_samples': 500,
        'stalled_samples': 200,
        'dropped_samples': 3,
        'pcs': [
            {
                'pc': 0x140, 'total_samples': 150, 'stalled_samples': 120,
                'dominant_reason': 'wait', 'reasons': {'wait': 100, 'long_scoreboard': 20},
            },
            {
                'pc': 0x120, 'total_samples': 100, 'stalled_samples': 80,
                'dominant_reason': 'math_pipe_throttle', 'reasons': {'math_pipe_throttle': 80},
            },
        ],
    }))
    samples = []
    for i in range(10):
        g0 = 100_000 + i * 10_000
        g1 = g0 + 10_000
        samples.append({
            'start_ns': g0,
            'end_ns': g1,
            'values': {
                'sm__cycles_active.avg.pct_of_peak_sustained_elapsed': 90.0 if i < 8 else 20.0,
                'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': 75.0 if i < 8 else 5.0,
                'dram__throughput.avg.pct_of_peak_sustained_elapsed': 40.0 if i < 8 else 10.0,
            },
        })
    (root / 'pm.json').write_text(json.dumps({
        'version': 1,
        'requested_interval_ns': 10_000,
        'clock_anchors': [
            {'globaltimer_ns': 90_000, 'cupti_before_ns': 90_000, 'cupti_after_ns': 90_000},
            {'globaltimer_ns': 210_000, 'cupti_before_ns': 210_000, 'cupti_after_ns': 210_000},
        ],
        'samples': samples,
    }))
    (root / 'summary.json').write_text(json.dumps({
        'kernel': 'demo_kernel',
        'grid': [1, 1, 1],
        'block': [32, 1, 1],
        'capacity_per_warp': 123,
        'overflow_warps': overflow_warps,
        'overflow_count': overflow_warps,
        'record_count': rec_count,
        'fidelity': {'status': 'incomplete' if overflow_warps else 'ok', 'register_delta': 0, 'issues': []},
        'clock_summary': {'drift_pct': 0.1},
        'launch_tail': {
            'kernel_span_ns': 100_000,
            'drain_tail_ns': 20_000,
            'observed_ctas': 1,
            'expected_ctas': 1,
            'exit_ctas': 1,
            'tail_ctas': [{'cta_id': [0, 0, 0], 'duration_ns': 100_000}],
        },
        'work_groups': {
            'version': 1,
            'coverage': {'launched': 1, 'observed': 1},
            'tail': [{'cta_id': [0, 0, 0]}],
            'last_exit_ctas': [{'cta_id': [0, 0, 0]}],
        },
        'phase_stats': {
            'mma_loop': {'count': 10, 'total_ns': 400_000, 'p50_ns': 40_000, 'p95_ns': 45_000, 'max_ns': 50_000, 'p50_cycles': 40_000},
            'epilogue': {'count': 2, 'total_ns': 50_000, 'p50_ns': 25_000, 'p95_ns': 28_000, 'max_ns': 30_000, 'p50_cycles': 25_000},
        },
        'hardware_utilization': {
            'alignment': 'anchored',
            'window_ns': [100_000, 200_000],
            'requested_interval_ns': 10_000,
            'samples_in_window': 10,
            'hw_sol': {'steady_means': {'tensor_active_pct': 75.0}},
            'metrics': {'tensor_active_pct': {'mean': 61.0, 'p10': 5.0, 'p95': 75.0}},
            'dips': [],
        },
        'bubble_stats': {'warps_with_ranges': 1, 'bubble_ratio_pct': 10.0, 'top_gaps': []},
        'warp_roles': [],
        'findings': {'version': 1, 'items': [], 'skipped': []},
    }))


class PostMortemAndOverviewTests(unittest.TestCase):
    def test_postmortem_queries_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_capture(root, overflow_warps=1)

            agent = build_agent_summary(root)
            # Tightened overflow_guidance fires even when suggested_capacity < 4096.
            self.assertIn('overflow_guidance', agent)
            self.assertIn('--overflow-mode ring', str(agent['overflow_guidance']))
            self.assertIn('--record-mode reg-sum', str(agent['overflow_guidance']))

            stalls = build_stalls_query(root, top=5)
            self.assertEqual(stalls['stalled_samples'], 200)
            hist = {r['reason']: r['samples'] for r in stalls['reason_histogram']}  # type: ignore[union-attr]
            self.assertEqual(hist, {'wait': 100, 'math_pipe_throttle': 80, 'long_scoreboard': 20})
            self.assertEqual(stalls['top_pcs'][0]['pc'], '0x140')  # type: ignore[index]

            phases = build_phases_query(root, top=0)
            self.assertEqual(phases['total_phases'], 2)
            self.assertEqual(phases['phases'][0]['phase'], 'mma_loop')  # type: ignore[index]

            tail = build_tail_query(root, top=5)
            self.assertEqual(tail['launch_tail']['drain_tail_ns'], 20_000)  # type: ignore[index]

            pm_win = build_pm_window_query(root, '80:100')
            self.assertEqual(pm_win['sample_count'], 2)
            self.assertAlmostEqual(pm_win['mean_metrics']['tensor_active_pct'], 5.0)  # type: ignore[index]

            pm_tail = build_pm_window_query(root, 'tail')
            self.assertEqual(pm_tail['sample_count'], 2)
            self.assertAlmostEqual(pm_tail['mean_metrics']['sm_active_pct'], 20.0)  # type: ignore[index]

            # Inspect PC range and --around
            self.assertEqual(parse_pc_range_spec('0x100-0x140'), (0x100, 0x140))
            win = inspect_pc_window(root, pc_range=(0x100, 0x140))
            self.assertEqual(win['count'], 3)
            self.assertEqual(win['instructions'][1]['pc'], '0x120')  # type: ignore[index]
            self.assertEqual(win['instructions'][1]['pc_stalls'], 80)  # type: ignore[index]
            around = inspect_pc_window(root, around_pc=0x120, window=1)
            self.assertEqual(around['count'], 3)

            for args, expected in (
                (['show', str(root), '--stalls', '--json'], '"reason_histogram"'),
                (['show', str(root), '--stalls'], 'Reason Histogram:'),
                (['show', str(root), '--phases', '--json'], '"total_phases": 2'),
                (['show', str(root), '--phases'], 'mma_loop'),
                (['show', str(root), '--tail', '--json'], '"drain_tail_ns": 20000'),
                (['show', str(root), '--tail'], 'Launch Tail:'),
                (['show', str(root), '--pm-window', 'tail', '--json'], '"window_spec": "tail"'),
                (['show', str(root), '--pm-window', '0:20'], 'PM Window:'),
                (['inspect', str(root), '--pc', '0x100-0x120', '--json'], '"count": 2'),
                (['inspect', str(root), '--around', '0x120', '--window', '1'], 'MUFU.EX2'),
            ):
                with self.subTest(args=args), redirect_stdout(StringIO()) as out:
                    aiket_main(args)
                self.assertIn(expected, out.getvalue())

    def test_overview_summary_and_cli_dispatch(self) -> None:
        raw = {
            'version': 1,
            'activity_kind': 'concurrent_kernel',
            'device': 0,
            'rank': 0,
            'total_launches': 5,
            'window_span_ns': 1_000_000,
            'busy_ns': 800_000,
            'inter_kernel_gap_ns': 200_000,
            'dropped_records': 0,
            'kernels': [
                {
                    'name': 'k_small', 'launches': 3, 'total_ns': 200_000, 'min_ns': 60_000, 'max_ns': 75_000,
                    'grid': [4, 1, 1], 'block': [128, 1, 1], 'registers_per_thread': 40,
                    'static_smem_bytes': 0, 'dynamic_smem_bytes': 0,
                },
                {
                    'name': 'k_hot', 'launches': 2, 'total_ns': 600_000, 'min_ns': 290_000, 'max_ns': 310_000,
                    'grid': [132, 1, 1], 'block': [256, 1, 1], 'registers_per_thread': 128,
                    'static_smem_bytes': 16384, 'dynamic_smem_bytes': 0,
                },
            ],
        }
        summary = summarize_overview(raw)
        self.assertEqual(summary['top_kernel'], 'k_hot')
        self.assertAlmostEqual(summary['inter_kernel_gap_pct'], 20.0)  # type: ignore[arg-type]
        self.assertAlmostEqual(summary['kernels'][0]['share_pct'], 75.0)  # type: ignore[index]
        self.assertIn('k_hot', format_overview_table(summary))
        agent_json = json.loads(format_overview_agent(summary))
        self.assertEqual(agent_json['top_kernel'], 'k_hot')

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'ov'
            fake_ov = Path(tmp) / 'overview.json'
            fake_ov.write_text(json.dumps(raw))
            with patch('aiket.__main__.run_overview_pass', return_value=fake_ov):
                with redirect_stdout(StringIO()) as out:
                    aiket_main(['trace', '--overview', '--agent', '-o', str(out_dir), '--', 'true'])
            parsed = json.loads(out.getvalue())
            self.assertEqual(parsed['mode'], 'overview')
            self.assertEqual(parsed['top_kernel'], 'k_hot')
            self.assertTrue((out_dir / 'overview_summary.json').is_file())


if __name__ == '__main__':
    unittest.main()
