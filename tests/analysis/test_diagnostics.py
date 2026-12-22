"""Diagnostics over recorded timestamps, site pairs and CTA geometry."""
import struct
import unittest

from aiket.timeline.calibration import MAX_NS_PER_CYCLE, MIN_NS_PER_CYCLE, AnchorCalibrator, ClockAnchor
from aiket.analysis.decode import StandaloneScan, collect_trace
from aiket.views.pipeline import build_pipeline_view
from aiket.analysis.diagnostics import (
    MeasuredSpan, VisitDynamics, WarpLifetime, align_group_iterations, resolve_cluster, summarize_clock_coverage,
    summarize_fidelity, summarize_launch_tail, summarize_visit_dynamics,
)
from aiket.views.show import brief_summary, format_pipeline_ascii
from aiket.timeline.trace_format import Interval
from tests.fixtures.capture import warp_slab


class LaunchDiagnosticsTests(unittest.TestCase):
    def test_point_only_tail_peers_use_site_and_local_warp_counts(self) -> None:
        report = dict(kernel='work', capacity_per_warp=4, warp_slab_bytes=64, warp_header_bytes=32,
                      warp_record_bytes=8, sites=[dict(site_id=1, name='work', phase='mark'),
                                                  dict(site_id=2, name='retry', phase='mark')])
        raw = b''.join(warp_slab(4, sm, (1000, 100), (1000 + duration, 100 + duration),
                                 [(site, 110 + i, 0) for i, site in enumerate(sites)])
                       for sm, (duration, sites) in enumerate([(100, [1]), (200, [1, 1]), (220, [1, 1])]))
        scan = StandaloneScan(raw, report, (3, 1, 1), (32, 1, 1))
        summary = collect_trace(scan)
        self.assertEqual(summary['cta_work']['equal_work_tail'][0]['duration_vs_peer_p50_ns'], 70)
        groups = summary['work_groups']
        self.assertEqual(groups['group_sizes'], {'1': 1, '2': 1})
        self.assertEqual(groups['sites'][0]['hits'], 5)
        self.assertEqual(groups['tail'][0]['duration_vs_peer_p50_ns'], 20)
        self.assertEqual(groups['tail'][0]['representative_cta'], [1, 0, 0])
        self.assertIsNone(groups['tail'][2]['duration_vs_peer_p50_ns'])
        self.assertEqual(collect_trace(scan, work_sites={2})['work_groups']['coverage']['unseen'], 3)
        self.assertNotIn('work_groups', collect_trace(scan, cta_filter=(0, 0, 0)))
        with self.assertRaisesRegex(ValueError, 'site IDs'):
            collect_trace(scan, work_sites={3})

    def test_ties_partial_hits_and_different_warp_roles(self) -> None:
        report = dict(kernel='work', capacity_per_warp=2, warp_slab_bytes=48, warp_header_bytes=32,
                      warp_record_bytes=8, sites=[dict(site_id=1, name='work', phase='mark')])
        hit = warp_slab(2, 0, (1000, 20), (1200, 220), [(1, 30, 0)])
        empty = warp_slab(2, 0, (1000, 20), (1200, 220), [])
        raw = (hit + empty) * 2 + empty + hit + hit + bytes(48) + bytes(96)
        scan = StandaloneScan(raw, report, (5, 1, 1), (64, 1, 1))
        groups = collect_trace(scan, top_k=1)['work_groups']
        self.assertEqual(groups['coverage'], dict(launched=5, hit=3, unseen=0, partial_hit=1, unknown=1))
        self.assertEqual(groups['last_exit_ties'], 3)
        self.assertEqual(groups['last_exit_ctas'], [[0, 0, 0]])
        self.assertEqual(groups['tail'][0]['peers'], 1)
        self.assertEqual(groups['tail'][0]['other_last_exit_peers'], 1)
        self.assertEqual(groups['group_sizes'], {'2': 1, '1': 1})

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
        self.assertIsNone(tail['largest_exit_gap'])
        first, second = tail['tail_ctas']
        self.assertEqual((first['last_phase'], first['cluster_partner_exit_skew_ns'], first['cluster_observed_members']),
                         ('store', 32, 2))
        self.assertEqual((first['exit_lag_from_p50_ns'], second['exit_lag_from_p50_ns']), (16, -16))
        self.assertEqual(summarize_launch_tail([rows[0], rows[2]], 2, 0)['time_since_last_peak_ns'], 0)

    def test_lifetime_exit_spacing_separates_unique_gaps_from_ties(self) -> None:
        epoch = 2**60
        rows = [WarpLifetime(epoch, epoch + offset, cta, (cta, 0, 0), 0, None, 'no_recorded_range')
                for cta, offset in enumerate((32, 64, 96, 320, 320))]
        tail = summarize_launch_tail(rows, 5, 0)
        self.assertEqual(tail['largest_exit_gap'], dict(ns=224, ties=1, later_ctas=2))
        self.assertEqual(summarize_launch_tail(rows[:3], 3, 0)['largest_exit_gap'],
                         dict(ns=32, ties=2, later_ctas=None))
        self.assertIsNone(summarize_launch_tail(rows[-2:], 2, 0)['largest_exit_gap'])

    def test_last_recorded_hit_can_precede_the_last_cta_exit(self) -> None:
        report = dict(kernel='marks', capacity_per_warp=2, warp_slab_bytes=48, warp_header_bytes=32,
                      warp_record_bytes=8, sites=[dict(site_id=3, name='entry', phase='mark')])
        hit = warp_slab(2, 0, (1000, 20), (1200, 220), [(3, 30, 0)])
        latest = warp_slab(2, 1, (1000, 20), (1300, 320), [])
        scan = StandaloneScan(hit + hit + latest, report, (3, 1, 1), (32, 1, 1))
        groups = collect_trace(scan)['work_groups']
        self.assertEqual((groups['last_exit_ctas'], groups['last_hit_ties']), ([[2, 0, 0]], 2))
        self.assertEqual(groups['tail'][0]['other_last_exit_peers'], 0)
        self.assertEqual(groups['equal_useful_work'], 'unknown')

    def test_incomplete_and_mixed_ctas_do_not_decide_the_last_exit(self) -> None:
        report = dict(kernel='lifetimes', capacity_per_warp=0, warp_slab_bytes=32, warp_header_bytes=32,
                      warp_record_bytes=8, sites=[])
        short = warp_slab(0, 1, (1000, 10), (1100, 110), [])
        late = warp_slab(0, 1, (1000, 10), (1200, 210), [])
        latest = warp_slab(0, 2, (1000, 10), (1400, 410), [])
        inverted = warp_slab(0, 2, (1000, 10), (0, 0), [])
        for invalid in (bytes(32), inverted, short):
            scan = StandaloneScan(short*2 + late*2 + latest + invalid, report, (3, 1, 1), (64, 1, 1))
            brief = brief_summary(collect_trace(scan), 3)
            self.assertEqual(brief['launch_tail']['observed_ctas'], 3)
            self.assertEqual(brief['launch_tail']['exit_ctas'], 2)
            self.assertEqual(brief['launch_tail']['median_to_last_exit_ns'], 50)
            self.assertIsNone(brief['launch_tail']['largest_exit_gap'])
            self.assertEqual(brief['latest_ctas'], [[1, 0, 0], [0, 0, 0]])
            self.assertEqual(brief['work_groups']['last_exit_ctas'], [[1, 0, 0]])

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


def pipeline_scan(rows: list[list[tuple[int, int]]], warps: int = 1) -> StandaloneScan:
    """Start close to a 26-bit rollover. Each subsequent CTA has a later exit."""
    capacity = max(map(len, rows)) + 1
    slab = 32 + 8 * capacity
    raw = bytearray(slab * len(rows))
    for index, row in enumerate(rows):
        clock = (1 << 26) - 8 + index
        entry = (1 << 60) + 11 * (index // warps)
        length = 10000 + 5 * (index // warps)
        struct.pack_into('<QIIQII', raw, slab * index, entry, clock, 7, entry + length, clock + length, 32 + 8*len(row))
        for slot, (site, cycle) in enumerate(row):
            word = ((clock + cycle) << 6) & 0xffffffff
            struct.pack_into('<II', raw, slab * index + 32 + 8 * slot, word | site, 0)
    names = ['copy', 'compute', 'acquire_buf']
    sites = [dict(site_id=i, phase='start' if i % 2 else 'end', name=names[(i-1)//2]) for i in range(1, 7)]
    sites.append(dict(site_id=7, phase='mark', name='checkpoint'))
    report = dict(kernel='sample', backend='standalone_sm_clock', capacity_per_warp=capacity,
                  warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=slab, sites=sites)
    return StandaloneScan(raw, report, (len(rows) // warps, 1, 1), (warps * 32, 1, 1))


class WorkAndCycleTests(unittest.TestCase):
    def test_possible_probe_wait_warns_without_marking_the_capture_incomplete(self) -> None:
        probes = {'16': dict(sample=1, store=None, pending=[0]),
                  '32': dict(sample=2, store=1, pending=[0]),
                  '48': dict(sample=3, store=3, pending=[])}
        report = dict(backend='standalone_sm_clock', probe_barriers=dict(version=1, boundaries=probes))
        health = summarize_fidelity(report, missing_warp_lifetimes=0, overflow_warps=0, ring_wrapped_warps=0,
                                    unmatched_events=0, truncated_sync_warps=0, fallback_sms=0)
        self.assertEqual(health['status'], 'caution')
        self.assertIn('samples 2, first stores 1', health['issues'][0])

    def test_fidelity_priority_all_reasons_and_missing_counts(self) -> None:
        clean = dict(missing_warp_lifetimes=0, overflow_warps=0, unmatched_events=0, ring_wrapped_warps=0,
                     fallback_sms=0, truncated_sync_warps=0)
        report = dict(backend='standalone_sm_clock', original_register_count=80, candidate_register_count=80)
        healthy = summarize_fidelity(report, **clean)
        self.assertEqual((healthy['status'], healthy['issues'], healthy['register_delta']), ('ok', [], 0))
        self.assertIsNone(summarize_fidelity({}, **clean)['register_delta'])
        legacy = dict(report, window_shifted_sites=3, sites=[dict(name='copy')])
        self.assertEqual(summarize_fidelity(legacy, **clean)['status'], 'caution')
        self.assertEqual(summarize_fidelity(legacy, **clean)['window_shifted_sites'], 3)
        detailed = dict(legacy, sites=[dict(window_shift_insns=0)])
        self.assertEqual(summarize_fidelity(detailed, **clean)['window_shifted_sites'], 0)
        for key in clean:
            expected = 'caution' if key == 'fallback_sms' else 'incomplete'
            self.assertEqual(summarize_fidelity(report, **{**clean, key: 1})['status'], expected)
        shifted = dict(report, backend='source_sm_clock', candidate_register_count=76,
                       sites=[{}, dict(window_shift_insns=-1), dict(window_shift_insns=0)])
        health = summarize_fidelity(shifted, **dict.fromkeys(clean, 2))
        self.assertEqual((health['status'], health['window_shifted_sites'], health['register_delta'],
                          len(health['issues'])), ('incomplete', 1, -4, 9))

    def test_equal_work_excludes_self_idle_and_other_counts(self) -> None:
        load = [(1, 2), (2, 7)]
        scan = pipeline_scan([[], load, load, [(7, 1)], load + [(3, 10), (4, 20)], load])
        work = collect_trace(scan)['cta_work']
        self.assertEqual([work[k] for k in ('launched_ctas', 'observed_ctas', 'active_ctas', 'idle_ctas',
                                           'active_sms')], [6, 6, 4, 2, 1])
        self.assertEqual(work['active_ctas_per_sm'], dict(min=4, p50=4, max=4))
        self.assertEqual(work['ranges_per_active_cta'], dict(min=1, p50=1, p95=2, max=2))
        self.assertEqual(work['co_residency_peaks'], {'6': 1})
        latest, unique, other = work['equal_work_tail']
        self.assertEqual(latest, dict(cta_id=[5, 0, 0], sm_id=7, range_count=1, duration_ns=10025,
                                      peer_count=2, peer_p50_duration_ns=10007.5,
                                      duration_vs_peer_p50_ns=17.5, entry_lag_vs_peer_p50_ns=38.5))
        self.assertEqual(unique['peer_count'], 0)
        self.assertIsNone(unique['duration_vs_peer_p50_ns'])
        self.assertEqual(other['cta_id'], [2, 0, 0])
        self.assertEqual(build_pipeline_view(scan).cta, (4, 0, 0))
        self.assertEqual(build_pipeline_view(scan, 'tail').cta, (5, 0, 0))

    def test_point_only_and_no_records(self) -> None:
        scan = pipeline_scan([[], [(7, 1)]])
        work = collect_trace(scan)['cta_work']
        self.assertEqual(work['active_ctas'], 1)
        self.assertEqual(work['ranges_per_active_cta']['max'], 0)
        with self.assertRaisesRegex(ValueError, 'no recorded ranges'):
            build_pipeline_view(scan)
        work = collect_trace(pipeline_scan([[]]))['cta_work']
        self.assertIsNone(work['ranges_per_active_cta'])
        self.assertIsNone(work['active_ctas_per_sm'])

    def test_cycle_origin_midpoints_and_groups(self) -> None:
        row = [(1, 5), (2, 9), (3, 13), (4, 17), (5, 17), (6, 21)]
        scan = pipeline_scan([row] * 12, 12)
        view = build_pipeline_view(scan)
        self.assertEqual(list(view.lanes), [0, 4, 8])
        self.assertEqual(view.lanes[4][0], ('copy', 4, 8, 1, 2))
        self.assertEqual(view.lanes[0][1], ('compute', 8, 12, 3, 4))
        self.assertEqual(len(set(view.glyphs.values())), 3)
        chosen = build_pipeline_view(scan, warps=[8, 0], window=(0, 16), width=8)
        self.assertEqual(list(chosen.lanes), [8, 0])
        self.assertEqual(chosen.cycles_per_col, 2)
        self.assertIn('W0   OO  CCAA│', format_pipeline_ascii(chosen))
        self.assertIn('Blank = unmarked', format_pipeline_ascii(chosen))
        self.assertEqual(len(build_pipeline_view(pipeline_scan([row] * 36, 36)).lanes), 8)

    def test_long_loop_auto_zoom_and_input_errors(self) -> None:
        loop = [(site, start + offset) for start in range(0, 8000, 80)
                for site, offset in ((1, 0), (2, 15), (3, 40), (4, 65))]
        scan = pipeline_scan([loop])
        view = build_pipeline_view(scan)
        start, end = view.window
        self.assertLess(abs((start + end) / 2 - 4000), 80)
        self.assertTrue(240 <= end - start <= 480)
        with self.assertRaisesRegex(ValueError, 'warp IDs'):
            build_pipeline_view(scan, warps=[1])
        with self.assertRaisesRegex(ValueError, 'window'):
            build_pipeline_view(scan, window=(5, 4))

    def test_invalid_warp_ranges_and_filtered_marks_are_not_work(self) -> None:
        visit = [(1, 1), (2, 9)]
        mark = [(7, 1)]
        source = pipeline_scan([mark, visit, visit, []], 2)
        raw = bytearray(source.raw)
        struct.pack_into('<Q', raw, source.slab + 16, 0)
        scan = StandaloneScan(raw, source.report, source.grid, source.block)
        summary = collect_trace(scan)
        self.assertEqual(summary['total_ranges'], 2)
        self.assertEqual(summary['fidelity']['ambiguous_clock_warps'], 1)
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            build_pipeline_view(scan, (0, 0, 0))
        work = summary['cta_work']
        self.assertEqual(work['active_ctas'], 1)
        self.assertEqual(work['equal_work_tail'][0]['peer_count'], 0)
        self.assertIsNone(work['co_residency_peaks'])
        selected = collect_trace(scan, cta_filter=(0, 0, 0), warp_filter={0})
        self.assertEqual(selected['total_ranges'], 0)
        self.assertEqual(selected['cta_work']['active_ctas'], 0)
        invalid_only = StandaloneScan(raw[:2*source.slab], source.report, (1, 1, 1), source.block)
        self.assertEqual(collect_trace(invalid_only)['cta_work']['active_ctas'], 0)

    def test_mixed_sm_excluded_even_with_complete_lifetimes(self) -> None:
        source = pipeline_scan([[(1, 1), (2, 5)]] * 2, 2)
        raw = bytearray(source.raw)
        struct.pack_into('<I', raw, source.slab + 12, 8)
        scan = StandaloneScan(raw, source.report, source.grid, source.block)
        summary = collect_trace(scan)
        self.assertEqual(summary['fidelity']['mixed_sm_ctas'], 1)
        self.assertNotEqual(summary['fidelity']['status'], 'ok')
        self.assertIn('multiple SMs', ' '.join(summary['fidelity']['issues']))
        work = summary['cta_work']
        self.assertEqual((work['active_ctas'], work['active_sms']), (1, 0))
        self.assertIsNone(work['active_ctas_per_sm'])
        self.assertIsNone(work['co_residency_peaks'])
        for subset in (collect_trace(scan, sm_filter={7}), collect_trace(scan, warp_filter={1})):
            self.assertEqual(subset['fidelity']['mixed_sm_ctas'], 1)
            self.assertEqual(subset['cta_work']['active_sms'], 0)
            self.assertIsNone(subset['cta_work']['equal_work_tail'][0]['sm_id'])
        with self.assertRaisesRegex(ValueError, 'multiple SMs'):
            build_pipeline_view(scan)

    def test_later_cta_reuses_an_earlier_raw_entry_clock(self) -> None:
        source = pipeline_scan([[], [], [(1, 2), (2, 9)], [(1, 2), (2, 9)]], 2)
        raw = bytearray(source.raw)
        for index, clock in enumerate((100, 101, 100, 112)):
            entry = (1 << 60) + (index // 2 << 32) + clock
            base = index * source.slab
            struct.pack_into('<QIIQII', raw, base, entry, clock, 7, entry + 50, clock + 50, 48)
            struct.pack_into('<IIII', raw, base + 32, (clock + 2) << 6 | 1, 0, (clock + 9) << 6 | 2, 0)
        scan = StandaloneScan(raw, source.report, source.grid, source.block)
        view = build_pipeline_view(scan, (1, 0, 0), warps=[0, 1])
        self.assertEqual(view.origin_clock, (1 << 32) + 102)
        self.assertEqual(view.lanes[1][0].start_cycle, 12)

    def test_isolated_subcolumn_bursts_still_show_a_sample(self) -> None:
        scan = pipeline_scan([[(1, 1), (2, 2), (1, 9001), (2, 9002)]])
        view = build_pipeline_view(scan)
        self.assertRegex(format_pipeline_ascii(view), r'W0 +C')

    def test_unique_glyphs_and_zoom_between_bursts(self) -> None:
        row = [(site, base + step) for base in [*range(0, 500, 50), *range(9000, 9500, 50)]
               for site, step in enumerate((1, 6, 8, 15, 20, 30), 1)]
        source = pipeline_scan([row])
        names = ['wait', 'wait_bar', 'wait_sync']
        sites = [dict(site, name=names[index // 2]) for index, site in enumerate(source.report['sites'][:6])]
        scan = StandaloneScan(source.raw, dict(source.report, sites=sites), source.grid, source.block)
        view = build_pipeline_view(scan)
        self.assertEqual(view.glyphs, {'wait': 'W', 'wait_bar': 'B', 'wait_sync': 'S'})
        self.assertEqual(view, build_pipeline_view(scan))
        self.assertTrue(view.window[1] <= 500 or view.window[0] >= 8900)
        self.assertRegex(format_pipeline_ascii(view), r'W0 +[WBS]')
