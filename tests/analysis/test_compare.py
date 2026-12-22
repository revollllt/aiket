"""Comparisons use measured medians and retain missing evidence."""
import unittest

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
