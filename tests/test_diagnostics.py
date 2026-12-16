"""Diagnostics over recorded timestamps, site pairs and CTA geometry."""
import unittest

from aiket.calibration import AnchorCalibrator, ClockAnchor, MAX_NS_PER_CYCLE, MIN_NS_PER_CYCLE
from aiket.diagnostics import (
    MeasuredSpan, VisitDynamics, WarpLifetime, align_group_iterations, resolve_cluster,
    summarize_clock_coverage, summarize_launch_tail, summarize_visit_dynamics,
)
from aiket.trace_format import Interval


class LaunchDiagnosticsTests(unittest.TestCase):
    def test_tail_integrates_sm_union_and_preserves_exit_ties(self) -> None:
        epoch = 2**60
        rows = [WarpLifetime(epoch, epoch+32, 5, (0, 0, 0), 0, 'load', 'recorded'),
                WarpLifetime(epoch, epoch+64, 5, (0, 0, 0), 11, 'store', 'recorded'),
                WarpLifetime(epoch, epoch+32, 6, (1, 0, 0), 0, 'math', 'recorded'),
                WarpLifetime(epoch, epoch+32, 6, (1, 0, 0), 11, 'store', 'recorded')]
        tail = summarize_launch_tail(rows, 6, 1, (2, 1, 1), (2, 1, 1), ['warp_filtered'])
        self.assertEqual((tail['peak_active_sms'], tail['time_weighted_active_sms']), (2, 1.5))
        self.assertEqual((tail['time_since_last_peak_ns'], tail['time_since_last_peak_pct']), (32, 50))
        self.assertEqual((tail['post_last_entry_ns'], tail['drain_tail_ns']), (64, 32))
        self.assertEqual(tail['last_exiting_warp_counts'], {'11': 1, 'tied': 1})
        self.assertEqual(tail['partial_observation_reasons'], ['warp_filtered', 'missing_warp_lifetimes'])
        first, second = tail['tail_ctas']
        self.assertEqual((first['last_phase'], first['cluster_partner_exit_skew_ns'], first['cluster_observed_members']),
                         ('store', 32, 2))
        self.assertEqual((first['exit_lag_from_p50_ns'], second['exit_lag_from_p50_ns']), (16, -16))
        self.assertEqual(summarize_launch_tail([rows[0], rows[2]], 2, 0)['time_since_last_peak_ns'], 0)

    def test_early_cta_exits_and_long_plateau(self) -> None:
        origin = 2**60
        rows = [WarpLifetime(origin, origin + (1184 if sm < 6 else 139000 - (131-sm)*18),
                             sm, (sm, 0, 0), 0, None, 'no_recorded_range') for sm in range(132)]
        tail = summarize_launch_tail(rows, 132, 0)
        self.assertEqual(tail['time_weighted_active_sm_pct'], 94.7)
        self.assertEqual(tail['time_since_last_peak_pct'], 99.1)
        self.assertEqual(tail['drain_tail_ns'], 137816)
        self.assertEqual((tail['median_to_last_exit_ns'], tail['p90_to_last_exit_ns']), (1179, 234))

    def test_visit_pairing_and_role_heterogeneity(self) -> None:
        visits = VisitDynamics()
        for role, pair, cycles in [(0, 1, [50, 10, 20, 25]), (1, 1, [10, 30, 20]),
                                   (0, 3, [9, 8, 7]), (2, 5, [5, 6])]:
            visits.observe(role, [Interval('tile', 0, 0, n, 0, pair, pair+1) for n in cycles], False)
        visits.observe(1, [], True)
        summary = summarize_visit_dynamics(visits)
        self.assertEqual((summary['complete_warps'], summary['excluded_truncated_warps']), (4, 1))
        phases = summary['phases']
        self.assertEqual(set(phases), {'tile [1:2]', 'tile [3:4]'})
        mixed = phases['tile [1:2]']
        self.assertTrue(mixed['role_heterogeneous'])
        self.assertEqual(mixed['first_delta_p50_cycles'], 7.5)
        self.assertEqual(mixed['first_delta_p95_cycles'], 35)
        self.assertEqual(mixed['by_warp_in_cta']['0']['last_delta_p50_cycles'], 10)

    def test_invalid_clock_endpoints_are_excluded_even_with_a_fit(self) -> None:
        summary = summarize_clock_coverage(1800, {0: 1800, 1: 2000},
                                          {0: [(0, 1), (1, 20001)], 1: [(0, 1), (10**9, 10**9+1)]},
                                          0, (MIN_NS_PER_CYCLE, MAX_NS_PER_CYCLE))
        self.assertEqual((summary['anchored_sms'], summary['reported_mhz_sms'], summary['short_span_sms'],
                          summary['fallback_sms']), (2, 0, 2, 0))
        self.assertIsNone(summary['sm_mhz_spread_pct'])

    def test_clock_trend_uses_separated_real_anchors(self) -> None:
        clock = (1 << 32) - 50
        cal = AnchorCalibrator([ClockAnchor((clock+c) & 0xffffffff, t+1)
                                for c, t in [(0, 0), (40_000, 20_000), (70_000, 40_000)]])
        limits = (MIN_NS_PER_CYCLE, MAX_NS_PER_CYCLE)
        result = summarize_clock_coverage(1800, {0: 1800, 1: 2000},
                                          {0: cal.anchors, 1: [(0, 1), (40_000, 20_001)], 2: [(0, 1)]}, 1, limits)
        self.assertEqual((result['anchored_sms'], result['observed_sms'], result['fallback_sms']), (2, 3, 1))
        self.assertEqual((result['sm_mhz_min'], result['sm_mhz_p50'], result['sm_mhz_max']), (1750, 1875, 2000))
        self.assertEqual((result['reported_mhz_sms'], result['short_span_sms']), (2, 0))
        self.assertEqual((result['early_mhz'], result['late_mhz'], result['drift_pct']), (2000, 1500, -25))
        self.assertEqual((result['time_trend_status'], result['resolved_sms']), ('resolved', 1))
        for points in ([(0, 1), (20, 11), (40, 21)], [(0, 1), (20_000, 10001), (20_001, 20001)],
                       [(0, 1), (0, 300000001), (40000, 300020001)]):
            with self.subTest(points=points):
                short = summarize_clock_coverage(2000, {0: 2000}, {0: points}, 0, limits)
                self.assertEqual(short['time_trend_status'], 'insufficient_anchor_separation')
                self.assertIsNone(short['drift_pct'])


    def test_cluster_sources_must_agree_and_tile_the_grid(self) -> None:
        grid = (8, 2, 1)
        shape = (2, 1, 1)
        self.assertEqual(resolve_cluster(grid, launch=shape, static=shape), (shape, 'launch'))
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            resolve_cluster(grid, (4, 1, 1), launch=shape)
        with self.assertRaisesRegex(ValueError, 'not divisible'):
            resolve_cluster(grid, static=(3, 1, 1))

    def test_alignment_uses_shared_keys_or_time_for_shifted_visits(self) -> None:
        cta = (0, 0, 0)
        first = MeasuredSpan(7, cta, 0, 'tile', 10, 20, 20, 1)
        second = MeasuredSpan(7, cta, 0, 'tile', 50, 60, 20, 2)
        peer = MeasuredSpan(7, cta, 1, 'tile', 51, 61, 20, 2)
        visits = {0: [first, second], 1: [peer]}
        groups, mode, missing = align_group_iterations(visits)
        self.assertEqual((mode, missing), ('shared_payload', 1))
        self.assertEqual(groups, [(1, [first]), (2, [second, peer])])
        groups, mode, missing = align_group_iterations(visits, allow_payload=False)
        self.assertEqual((mode, missing), ('temporal_partial', 1))
        self.assertEqual([spans for _, spans in groups], [[first], [second, peer]])

    def test_adjacent_visits_stay_ordered_and_disjoint_histories_do_not_match(self) -> None:
        for starts, expected in [([1, 11, 21], [[0, 1], [10, 11], [20, 21]]),
                                 ([30, 40], [[0], [10], [20], [30], [40]]),
                                 ([1, 21], [[0, 1], [10], [20, 21]])]:
            with self.subTest(starts=starts):
                rows = {warp: [MeasuredSpan(7, (0, 0, 0), warp, 'tile', t, t + 10, 20, 0) for t in times]
                        for warp, times in enumerate(([0, 10, 20], starts))}
                groups, mode, missing = align_group_iterations(rows)
                self.assertEqual([[s.start_ns for s in spans] for _, spans in groups], expected)
                self.assertEqual(missing, sum(len(group) == 1 for group in expected))
                self.assertEqual(mode, 'temporal_partial' if missing else 'temporal_exact')
