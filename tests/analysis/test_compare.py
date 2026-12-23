"""Comparisons use measured medians and retain missing evidence."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from aiket.__main__ import main
from aiket.views.compare import compare_traces, format_comparison


class CompareTests(unittest.TestCase):
    def test_lifetime_only_omits_activity_even_for_legacy_zero_counts(self) -> None:
        launch = dict(kernel_span_ns=500, time_weighted_active_sm_pct=80, drain_tail_ns=30, median_to_last_exit_ns=60)
        first = dict(fidelity=dict(status='ok', backend='standalone_sm_clock'), capacity_per_warp=0,
                     cta_work=dict(launched_ctas=4, active_ctas=0, idle_ctas=4, active_sms=0),
                     phase_stats={}, launch_tail=launch)
        second = dict(first, capacity_per_warp=16, cta_work=dict(launched_ctas=6, active_ctas=5, idle_ctas=1, active_sms=2),
                      launch_tail={name: value + 2 for name, value in launch.items()})
        for left, right, sign in ((first, second, 1), (second, first, -1)):
            diff = compare_traces(left, right)
            self.assertIn('lifetime-only', format_comparison(diff))
            for key in ('active_ctas', 'idle_ctas', 'active_sms'):
                self.assertIsNone(diff['overview'][key]['a' if sign == 1 else 'b'])
                self.assertIsNone(diff['overview'][key]['delta'])
                self.assertIsNone(diff['overview'][key]['delta_pct'])
            for key in ('launched_ctas', *launch):
                self.assertEqual(diff['overview'][key]['delta'], sign * 2)
        both = compare_traces(first, first)
        self.assertFalse(both['fidelity_warnings'])
        self.assertIsNone(both['overview']['active_ctas']['delta'])

    def test_overview_tail_and_phase_deltas(self) -> None:
        health = dict(status='ok', backend='standalone_sm_clock', issues=[])
        phase = dict(count=20, p50_cycles=40, p50_ns=21, p95_ns=80)
        first = dict(fidelity=health, candidate_register_count=24, effective_sm_clock_mhz=1600,
                     launch_tail=dict(kernel_span_ns=200, drain_tail_ns=50, median_to_last_exit_ns=40,
                                      time_weighted_active_sm_pct=80),
                     cta_work=dict(launched_ctas=4, active_ctas=3, idle_ctas=1, active_sms=2,
                                   equal_work_tail=[dict(duration_ns=100, duration_vs_peer_p50_ns=20)]),
                     phase_stats={'alpha': phase, 'beta': phase, 'removed': phase})
        second = dict(first, launch_tail=dict(kernel_span_ns=150),
                      phase_stats={'alpha': dict(phase, p50_cycles=42), 'added': phase,
                                   'beta': dict(phase, count=10, p50_cycles=20, p95_ns=55)})
        diff = compare_traces(first, second, 'old', 'new')
        self.assertFalse(diff['fidelity_warnings'])
        self.assertEqual(diff['overview']['kernel_span_ns'], dict(a=200, b=150, delta=-50, delta_pct=-25))
        self.assertIsNone(diff['overview']['drain_tail_ns']['delta'])
        self.assertEqual(diff['tail_comparison']['duration_vs_peer_p50_ns']['b'], 20)
        self.assertEqual([p['name'] for p in diff['phases']], ['beta', 'alpha'])
        self.assertEqual(diff['phases'][0], dict(name='beta', count_a=20, count_b=10, p50_cycles_a=40,
                         p50_cycles_b=20, delta_cycles=-20, delta_cycles_pct=-50, p50_ns_a=21,
                         p50_ns_b=21, p95_ns_a=80, p95_ns_b=55))
        self.assertEqual((diff['only_in_a'], diff['only_in_b']), (['removed'], ['added']))
        report = format_comparison(diff)
        for label in ('old', 'new', '-50.00%', 'removed', 'added', '80/55'):
            self.assertIn(label, report)

    def test_warnings_zero_and_unknown(self) -> None:
        first = dict(fidelity=dict(status='incomplete', issues=['overflow'], backend='standalone_sm_clock'),
                     candidate_register_count=16, phase_stats=dict(load=dict(count=3, median_sm_cycles=0)))
        second = dict(fidelity=dict(status='caution', issues=['recompiled'], backend='source_sm_clock'),
                      candidate_register_count=24, phase_stats=dict(load=dict(count=5, p50_cycles=10)))
        diff = compare_traces(first, second)
        warnings = ' '.join(diff['fidelity_warnings'])
        for label in ('incomplete', 'overflow', 'caution', 'source_sm_clock', 'standalone_sm_clock', 'register'):
            self.assertIn(label, warnings)
        self.assertEqual(diff['overview']['candidate_register_count']['delta_pct'], 50)
        self.assertIsNone(diff['phases'][0]['delta_cycles_pct'])
        self.assertIsNone(diff['tail_comparison']['duration_ns']['a'])
        legacy = compare_traces(dict(grid=[2, 3, 4], clock_bounds=dict(kernel_span_ns=100), phase_stats={}), second)
        self.assertEqual(legacy['overview']['launched_ctas']['a'], 24)
        self.assertIn('unknown', format_comparison(legacy))
        with self.assertRaisesRegex(ValueError, 'single'):
            compare_traces(dict(kind='merged_multi_gpu_trace'), second)

    def test_filtered_side_omits_launch_and_tail_but_keeps_phases(self) -> None:
        full = dict(fidelity=dict(status='ok', backend='standalone_sm_clock'), grid=[4, 1, 1],
                    clock_bounds=dict(kernel_span_ns=900), launch_tail=dict(kernel_span_ns=800, drain_tail_ns=40),
                    cta_work=dict(active_ctas=4, active_sms=2, equal_work_tail=[dict(duration_ns=100)]),
                    phase_stats=dict(move=dict(count=12, p50_cycles=18)))
        for reason in ('cta_filtered', 'sm_filtered', 'warp_filtered'):
            subset = dict(full, launch_tail=dict(kernel_span_ns=40, partial_observation_reasons=[reason]))
            for left, right, label in ((full, subset, 'candidate'), (subset, full, 'baseline')):
                diff = compare_traces(left, right)
                self.assertIn(f'{label} filtered ({reason})', format_comparison(diff))
                for key in ('kernel_span_ns', 'active_ctas', 'active_sms', 'drain_tail_ns'):
                    self.assertIsNone(diff['overview'][key]['delta'])
                    self.assertIsNone(diff['overview'][key]['delta_pct'])
                self.assertIsNone(diff['tail_comparison']['duration_ns']['delta'])
                self.assertEqual(diff['phases'][0]['delta_cycles'], 0)

    def test_invalid_summary_rejected_even_for_unmatched_phases(self) -> None:
        for bad in (None, [], {}, dict(phase_stats=[]), dict(phase_stats={'A': None}),
                    dict(phase_stats={'A': dict(count=True, p50_cycles=10)}),
                    dict(phase_stats={'A': dict(count=1, p50_cycles='12')}),
                    dict(phase_stats={'A': dict(count=1, p50_cycles=10, p50_ns=-1)})):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'candidate.*(object|phase_stats)'):
                compare_traces(dict(phase_stats={}), bad)

    def test_multi_gpu_compare_auto_slowest_explicit_rank_and_pc_stalls(self) -> None:
        health = dict(status='ok', backend='standalone_sm_clock', issues=[])

        def make_rank(rank: int, span_ns: int, dram: float, headroom_us: float, phase_cyc: int) -> dict[str, object]:
            return dict(
                rank=rank,
                kernel='demo_moe',
                kernel_span_ns=span_ns,
                fidelity=health,
                launch_tail=dict(kernel_span_ns=span_ns, drain_tail_ns=10),
                cta_work=dict(launched_ctas=78, active_ctas=78, idle_ctas=0, active_sms=78),
                phase_stats={'wgmma_wait': dict(count=100, p50_cycles=phase_cyc, p50_ns=phase_cyc // 2, p95_ns=phase_cyc)},
                hardware_utilization=dict(
                    metrics=dict(dram_throughput_pct=dict(mean=dram), tensor_active_pct=dict(mean=22.0)),
                    hw_sol=dict(
                        hw_headroom_us=headroom_us,
                        timeline_us=dict(prologue_ramp=15.0, steady_active=1000.0, mid_dips=0.0, epilogue_drain=20.0),
                    ),
                ),
            )

        merged_a = dict(kind='merged_multi_gpu_trace', ranks=[
            make_rank(0, 2_000_000, 52.0, 950.0, 1200),
            make_rank(1, 2_060_000, 50.0, 980.0, 1300),
        ])
        merged_b = dict(kind='merged_multi_gpu_trace', ranks=[
            make_rank(0, 1_480_000, 76.0, 340.0, 540),
            make_rank(1, 1_500_000, 74.0, 360.0, 560),
        ])
        diff = compare_traces(merged_a, merged_b, 'before', 'after')
        self.assertEqual(diff['selected_ranks'], dict(a=1, b=1))
        self.assertEqual(diff['overview']['kernel_span_ns']['a'], 2_060_000)
        self.assertEqual(diff['overview']['kernel_span_ns']['b'], 1_500_000)
        self.assertAlmostEqual(float(diff['hw_sol_delta']['dram_throughput_pct']['delta']), 24.0)
        self.assertAlmostEqual(float(diff['hw_sol_delta']['hw_headroom_us']['delta']), -620.0)

        # Single-capture launch_meta.rank resolution
        single_r3 = dict(make_rank(0, 1_000_000, 60.0, 400.0, 500), launch_meta=dict(rank=3))
        single_r3.pop('rank')
        diff_single_r3 = compare_traces(single_r3, single_r3, rank=3)
        self.assertEqual(diff_single_r3['selected_ranks'], dict(a=3, b=3))
        with self.assertRaisesRegex(ValueError, 'rank 0 not found'):
            compare_traces(single_r3, single_r3, rank=0)

        # Multi-rank without rank env var matches pcsamp_ru_d<dev>_*.json by device and never leaks root pcsamp.json
        from aiket.analysis.agent_summary import summarize_pc_stalls
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'ranks').mkdir()
            (root / 'pcsamp.json').write_text(json.dumps(dict(
                version=1, kernel='demo_moe', device=0, total_samples=100, stalled_samples=100,
                pcs=[dict(pc=0x100, stalled_samples=100, dominant_reason='barrier')],
            )))
            (root / 'ranks' / 'pcsamp_ru_d1_p2.json').write_text(json.dumps(dict(
                version=1, kernel='demo_moe', device=1, total_samples=200, stalled_samples=200,
                pcs=[dict(pc=0x200, stalled_samples=200, dominant_reason='long_scoreboard')],
            )))
            stalls_d1 = summarize_pc_stalls(root, {}, expected_kernel='demo_moe', expected_rank=None,
                                            expected_device=1, is_multi_rank=True)
            self.assertIsNotNone(stalls_d1)
            self.assertEqual(stalls_d1['top_pcs'][0]['pc'], '0x200')
            stalls_d2 = summarize_pc_stalls(root, {}, expected_kernel='demo_moe', expected_rank=None,
                                            expected_device=2, is_multi_rank=True)
            self.assertIsNone(stalls_d2)

        diff_r0 = compare_traces(merged_a, merged_b, 'before', 'after', rank=0)
        self.assertEqual(diff_r0['selected_ranks'], dict(a=0, b=0))
        self.assertEqual(diff_r0['overview']['kernel_span_ns']['a'], 2_000_000)
        with self.assertRaisesRegex(ValueError, 'rank 3 not found'):
            compare_traces(merged_a, merged_b, rank=3)

        # CLI directory compare should pick matching rank pc_stalls from ranks/pcsamp_r*.json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, merged, line_no, reason, pct_samples in (
                ('cap_a', merged_a, 1474, 'smsp__pcsamp_warps_issue_stalled_barrier', 400),
                ('cap_b', merged_b, 1820, 'smsp__pcsamp_warps_issue_stalled_long_scoreboard', 300),
            ):
                d = root / name
                (d / 'ranks').mkdir(parents=True)
                (d / 'summary.json').write_text(json.dumps(merged))
                (d / 'patched.json').write_text(json.dumps(dict(
                    sass=dict(instructions={str(0x100): 'WARPGROUP.DEPBAR.LE gsb0, 0x0'},
                              lines={str(0x100): f'moe.cuh:{line_no}'})
                )))
                (d / 'ranks' / 'pcsamp_r1_d1_p99.json').write_text(json.dumps(dict(
                    version=1, kernel='demo_moe', rank=1, launches_sampled=1, sampling_period_cycles=1024,
                    total_samples=1000, stalled_samples=800, dropped_samples=0,
                    pcs=[dict(pc=0x100, stalled_samples=pct_samples, dominant_reason=reason)],
                )))
            buf = io.StringIO()
            with redirect_stdout(buf):
                main(['compare', str(root / 'cap_a'), str(root / 'cap_b'), '--label-a', 'v0', '--label-b', 'v1'])
            text = buf.getvalue()
            self.assertIn('[rank 1]', text)
            self.assertIn('Hardware SOL & Timeline', text)
            self.assertIn('Top PC Stalls', text)
            self.assertIn('moe.cuh:1474', text)
            self.assertIn('moe.cuh:1820', text)
            self.assertIn('long_scoreboard', text)
