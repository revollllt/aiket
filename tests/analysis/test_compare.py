"""Comparisons use measured medians, retain missing evidence and refuse deltas between different kernels."""
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from aiket.__main__ import main
from aiket.analysis.trust import EndpointGrade, SiteTrust
from aiket.views.compare import compare_traces, format_comparison, kernel_name

VIEWS = Path(__file__).parents[2] / 'aiket' / 'views'
MATMUL_A = '_ZN4demo6matmulILi4EEEvPfS1_'
MATMUL_B = '_ZN4demo6matmulILi8EEEvPfS1_'
SOFTMAX = '_ZN4demo7softmaxEPf'
KERNEL_NAMES = {
    MATMUL_A: 'demo::matmul', SOFTMAX: 'demo::softmax', '_Z5scalePf': 'scale', 'example': 'example',
    '_ZN12_GLOBAL__N_1L4copyEv': '_GLOBAL__N_1::copy',
    # A launcher is the same for many kernels. S1_ repeats a namespace, and the third level is where the name ends.
    '_ZN7cutlass13device_kernelIN5flash11enable_sm90INS1_16FlashAttnFwdSm90INS1_25CollectiveMainloopFwdSm90ILi2EEEEEEEvv':
        'cutlass::device_kernel<enable_sm90<FlashAttnFwdSm90>>',
    '_ZN7kittens6kernelI17attn_fwd_templateILi128EEEEvv': 'kittens::kernel<attn_fwd_template>',
    # Two arguments in a row are not one nested name, and a value names no class.
    '_Z5applyI2Op5ShapeEvv': 'apply<Op>', '_ZN3lib4gemmILN4cute4UMMA5MajorE0ELj4EEEvv': 'lib::gemm',
}
SUNK = dict(sunk=[dict(site_id=1)])


def summary(kernel: str | None, phases: dict[str, int], **fields: object) -> dict[str, object]:
    return dict(fidelity=dict(status='ok', backend='standalone_sm_clock'), grid=[4, 1, 1], block=[256, 1, 1], cluster=[1, 1, 1],
                launch_tail=dict(kernel_span_ns=1000), **(dict(kernel=kernel) if kernel else {}),
                phase_stats={name: dict(count=8, p50_cycles=cycles) for name, cycles in phases.items()}) | fields


def patched(kernel: str, code: str, instructions: list[str], **fields: object) -> dict[str, object]:
    """One 'load' range over all instructions but the last."""
    return dict(kernel=kernel, arch=90, original_kernel_sha256=code, sites=[
        dict(site_id=1, name='load', phase='start', original_pc=0),
        dict(site_id=2, name='load', phase='end', original_pc=16 * (len(instructions) - 1)),
    ], sass=dict(version=1, instructions={str(16 * i): text for i, text in enumerate(instructions)})) | fields


class CompareTests(unittest.TestCase):
    def test_lifetime_only_omits_activity_even_for_legacy_zero_counts(self) -> None:
        launch = dict(kernel_span_ns=500, time_weighted_active_sm_pct=80, drain_tail_ns=30, median_to_last_exit_ns=60)
        first = dict(kernel='example', fidelity=dict(status='ok', backend='standalone_sm_clock'), capacity_per_warp=0,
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
        first = dict(kernel='example', fidelity=health, candidate_register_count=24, effective_sm_clock_mhz=1600,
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
                         p50_ns_b=21, p95_ns_a=80, p95_ns_b=55, grade_a=None, grade_b=None,
                         instructions='unknown'))
        self.assertEqual((diff['only_in_a'], diff['only_in_b']), (['removed'], ['added']))
        report = format_comparison(diff)
        for label in ('old', 'new', '-50.00%', 'removed', 'added', '80/55'):
            self.assertIn(label, report)

    def test_warnings_zero_and_unknown(self) -> None:
        first = dict(kernel='example', fidelity=dict(status='incomplete', issues=['overflow'], backend='standalone_sm_clock'),
                     candidate_register_count=16, phase_stats=dict(load=dict(count=3, median_sm_cycles=0)))
        second = dict(kernel='example', fidelity=dict(status='caution', issues=['recompiled'], backend='source_sm_clock'),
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
        full = dict(kernel='example', fidelity=dict(status='ok', backend='standalone_sm_clock'), grid=[4, 1, 1],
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
                    sites=[], sass=dict(instructions={str(0x100): 'WARPGROUP.DEPBAR.LE gsb0, 0x0'},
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


class ComparabilityTests(unittest.TestCase):
    def test_only_the_same_symbol_or_the_user_allows_deltas(self) -> None:
        fast, slow = dict(load=100), dict(load=150)
        same = compare_traces(summary(MATMUL_A, fast), summary(MATMUL_A, slow), 'old', 'new')
        self.assertEqual((same['comparability']['comparable'], same['comparability']['basis'], same['comparability']['reason']),
                         (True, 'same_symbol', None))
        self.assertIn('+50.00%', format_comparison(same))
        for other, reason in ((SOFTMAX, 'old ran demo::matmul and new ran demo::softmax'),
                              (MATMUL_B, 'Both name demo::matmul'), (None, 'No kernel symbol recorded for new')):
            with self.subTest(other=other):
                diff = compare_traces(summary(MATMUL_A, fast), summary(other, slow), 'old', 'new')
                self.assertEqual((diff['comparability']['comparable'], diff['comparability']['basis']), (False, 'none'))
                self.assertIn(reason, diff['comparability']['reason'] or '')
                text = format_comparison(diff)
                self.assertIn('NOT COMPARABLE', text)
                self.assertIn('--same-kernel', text)
                self.assertNotIn('%', text.replace('time_weighted_active_sm_pct', ''))
                self.assertNotIn('+50', text)
                self.assertIn('100/150', text)
                forced = compare_traces(summary(MATMUL_A, fast), summary(other, slow), 'old', 'new', same_kernel=True)
                self.assertEqual((forced['comparability']['comparable'], forced['comparability']['basis']), (True, 'user'))
                text = format_comparison(forced)
                self.assertIn('+50.00%', text)
                self.assertRegex(text, f'WARNING .*{reason}.*--same-kernel')

    def test_json_and_text_withhold_every_delta_but_keep_both_sides(self) -> None:
        def side(kernel: str, load: int, store: int, scale: float) -> dict[str, object]:
            return summary(
                kernel, dict(load=load, store=store), candidate_register_count=int(8 * scale),
                cta_work=dict(launched_ctas=4, active_ctas=4, idle_ctas=0, active_sms=2, equal_work_tail=[dict(duration_ns=int(90 * scale))]),
                hardware_utilization=dict(metrics=dict(tensor_active_pct=dict(mean=20 * scale)), hw_sol=dict(
                    hw_headroom_us=10 * scale, timeline_us=dict(steady_active=30 * scale), loss_breakdown_us=dict(drain=2 * scale))))

        def numbers(value: object, path: str = '') -> dict[str, object]:
            if isinstance(value, dict):
                return {name: item for key, child in value.items() for name, item in numbers(child, f'{path}/{key}').items()}
            if isinstance(value, list):
                return {name: item for i, child in enumerate(value) for name, item in numbers(child, f'{path}/{i}').items()}
            return {path: value} if type(value) in (int, float) else {}

        first, second = side(MATMUL_A, 100, 40, 1), side(SOFTMAX, 150, 400, 2)
        reports = dict(report_a=patched(MATMUL_A, 'aa', ['LDG R0, [R2]', 'EXIT']),
                       report_b=patched(SOFTMAX, 'bb', ['FADD R0, R0, R1', 'EXIT']))
        withheld, shown = (compare_traces(first, second, 'old', 'new', same_kernel=same, **reports) for same in (False, True))
        changed = {path for path in numbers(shown) if 'delta' in path.rsplit('/', 1)[1] or '/instruction_changes/' in path}
        self.assertEqual({path.split('/')[1] for path in changed}, {'overview', 'phases', 'tail_comparison', 'hw_sol_delta'})
        self.assertEqual({path for path in numbers(withheld) if 'delta' in path.rsplit('/', 1)[1] or 'changes' in path}, set())
        # The order of the phases must not reveal the largest change either.
        self.assertEqual([[row['name'] for row in diff['phases']] for diff in (shown, withheld)], [['store', 'load'], ['load', 'store']])
        load, = (row for row in withheld['phases'] if row['name'] == 'load')
        self.assertEqual((load['p50_cycles_a'], load['p50_cycles_b'], load['instructions'], load['instruction_changes']),
                         (100, 150, 'different', None))
        self.assertEqual(withheld['overview']['candidate_register_count'], dict(a=8, b=16, delta=None, delta_pct=None))
        self.assertEqual(withheld['fidelity_warnings'], shown['fidelity_warnings'])
        self.assertIn('B − A instructions', format_comparison(shown))
        self.assertNotIn('B − A instructions', format_comparison(withheld))

    def test_kernel_name_reads_the_function_and_the_class_it_launches(self) -> None:
        for symbol, name in KERNEL_NAMES.items():
            self.assertEqual(kernel_name(symbol), name)

    def test_launch_shape_code_and_probe_layout_are_flagged(self) -> None:
        first, second = summary(MATMUL_A, dict(load=100)), summary(MATMUL_A, dict(load=90), grid=[8, 1, 1])
        code = ['LDG R0, [R2]', 'FADD R0, R0, R1', 'EXIT']
        one, other = patched(MATMUL_A, 'aa', code), patched(MATMUL_A, 'bb', code, arch=120)
        diff = compare_traces(first, second, report_a=one, report_b=other)
        verdict = diff['comparability']
        self.assertTrue(verdict['comparable'])
        self.assertEqual(verdict['launch_differences'], [dict(field='arch', a=90, b=120), dict(field='grid', a=[4, 1, 1], b=[8, 1, 1])])
        self.assertEqual((verdict['same_code'], verdict['same_probes'], verdict['unrecorded']), (False, True, []))
        self.assertIn('Different launch shape — arch 90 vs 120, grid [4, 1, 1] vs [8, 1, 1]', format_comparison(diff))
        # Missing metadata is reported and never counts as a difference.
        verdict = compare_traces(first, summary(MATMUL_A, dict(load=90), cluster=None))['comparability']
        self.assertEqual((verdict['launch_differences'], verdict['same_code'], verdict['same_probes']), ([], None, None))
        self.assertEqual(verdict['unrecorded'], ['arch', 'cluster', 'code'])
        for report, probes in ((one, True), (one | dict(probe_schedule=SUNK), False),
                               (one | dict(sites=sites_of(one)[:1]), False)):
            diff = compare_traces(first, first, report_a=one, report_b=report)
            self.assertEqual((diff['comparability']['same_code'], diff['comparability']['same_probes']), (True, probes))
            self.assertEqual('with different probes' in format_comparison(diff), not probes)

    def test_phase_with_other_instructions_is_flagged_and_unproven_ones_are_unknown(self) -> None:
        stats = summary(MATMUL_A, dict(load=100))
        base = patched(MATMUL_A, 'aa', ['@P0 LDG.E.64 R0, [R2]', 'FADD R0, R0, R1', 'EXIT'])

        def compared(report: dict[str, object] | None) -> dict[str, object]:
            return dict(compare_traces(stats, stats, report_a=base, report_b=report)['phases'][0])

        self.assertEqual(compared(patched(MATMUL_A, 'bb', ['LDG.E.64 R7, [R9]', '@!P1 FADD R7, R7, R1', 'EXIT']))['instructions'], 'same')
        changed = patched(MATMUL_A, 'bb', ['FMUL R0, R0, R1', 'FMUL R0, R0, R1', 'FADD R0, R0, R1', 'EXIT'])
        row = compared(changed)
        self.assertEqual((row['instructions'], row['instruction_changes']), ('different', {'FMUL': 2, 'LDG.E.64': -1}))
        text = format_comparison(compare_traces(stats, stats, report_a=base, report_b=changed))
        self.assertIn('B − A instructions: +2 FMUL, -1 LDG.E.64', text)
        sites = sites_of(base)
        for unproven in (None, base | dict(sass=None), base | dict(sites=[]),
                         base | dict(sites=[*sites, dict(sites[0], site_id=3, original_pc=16)]),
                         base | dict(sites=[dict(sites[0], original_pc=16), dict(sites[1], original_pc=0)]),
                         base | dict(sites=[sites[0], dict(sites[1], original_pc=160)])):
            self.assertEqual(compared(unproven)['instructions'], 'unknown')

    def test_phase_rows_carry_the_weaker_grade_of_their_probes(self) -> None:
        stats, report = summary(MATMUL_A, dict(load=100)), patched(MATMUL_A, 'aa', ['FADD R0, R0, R1', 'EXIT'])
        ok, moved = EndpointGrade('measured', None), EndpointGrade('unknown', 'A wait moved')
        with mock.patch('aiket.views.compare.site_trust', side_effect=[
            {1: SiteTrust(ok, moved), 2: SiteTrust(moved, ok)}, {1: SiteTrust(ok, ok), 2: SiteTrust(ok, moved)}]):
            diff = compare_traces(stats, stats, report_a=report, report_b=report)
        self.assertEqual((diff['phases'][0]['grade_a'], diff['phases'][0]['grade_b']), ('measured', 'unknown'))
        self.assertIn('measured/unknown', format_comparison(diff))

    def test_no_matching_phase_is_explained_instead_of_an_empty_table(self) -> None:
        text = format_comparison(compare_traces(summary(MATMUL_A, dict(load=1)), summary(MATMUL_A, dict(store=1))))
        self.assertIn('No phases match', text)
        self.assertNotIn('p50 cyc A/B', text)
        self.assertIn('Neither capture has a named phase', format_comparison(compare_traces(summary(MATMUL_A, {}), summary(MATMUL_A, {}))))

    def test_cli_verdict_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for kernel in (MATMUL_A, MATMUL_B):
                path = Path(directory) / kernel
                path.mkdir()
                (path / 'summary.json').write_text(json.dumps(summary(kernel, dict(load=100))))
                (path / 'patched.json').write_text(json.dumps(patched(kernel, kernel, ['FADD R0, R0, R1', 'EXIT'])))
                paths.append(str(path))
            outputs = []
            for flags in (['--json'], ['--json', '--same-kernel'], []):
                with redirect_stdout(io.StringIO()) as output:
                    main(['compare', *paths, *flags])
                outputs.append(output.getvalue())
            self.assertEqual([json.loads(text)['comparability']['basis'] for text in outputs[:2]], ['none', 'user'])
            self.assertFalse(json.loads(outputs[0])['comparability']['same_code'])
            self.assertIn('NOT COMPARABLE', outputs[2])


def sites_of(report: dict[str, object]) -> list[dict[str, object]]:
    sites = report['sites']
    assert isinstance(sites, list)
    return sites


@unittest.skipUnless(shutil.which('node'), 'Node required to exercise the comparison page')
class ComparePageTests(unittest.TestCase):
    """The page and the command line must reach the same verdict."""

    def run_page(self, sides: list[dict[str, object]], script: str) -> str:
        scripts = [(VIEWS / name).read_text().split('<script>')[1].split('</script>')[0] for name in ('figure.html', 'compare_view.html')]
        prelude = """
const assert = require('node:assert/strict');
const document = {createElement:() => ({getContext:() => ({})})}, GRADES = [['measured'],['bounded'],['unknown']];
"""
        body = f'const sides = {json.dumps(sides)}.map(({{launch,code}}) => ({{launch,readBlock:() => code}}));\n'
        return subprocess.run(['node', '-e', prelude + '\n'.join(scripts) + body + script],
                              check=True, text=True, capture_output=True).stdout

    def side(self, stats: dict[str, object], report: dict[str, object]) -> dict[str, object]:
        sites = sites_of(report)
        phases = stats['phase_stats']
        assert isinstance(phases, dict)
        return dict(
            launch=dict(kernel=stats['kernel'], image=report['original_kernel_sha256'], arch=report['arch'], codeId='code',
                        **{field: stats[field] for field in ('grid', 'block', 'cluster')},
                        phases={name: [row['count'], row['p50_cycles'], row['p50_cycles']] for name, row in phases.items()},
                        sites={site['site_id']: [site['name'], site['phase'], site['name']] for site in sites}),
            code=dict(sites={site['site_id']: site for site in sites}, sass=report['sass'], schedule=report.get('probe_schedule')))

    def test_page_and_command_line_agree(self) -> None:
        code = ['@P0 LDG R0, [R2]', 'FADD R0, R0, R1', 'EXIT']
        base = summary(MATMUL_A, dict(load=100, old=5)), patched(MATMUL_A, 'aa', code)
        cases = [
            base,
            (summary(MATMUL_A, dict(load=150), grid=[8, 1, 1]), patched(MATMUL_A, 'bb', ['FMUL R0, R0, R1', *code], arch=120)),
            (summary(MATMUL_A, dict(load=90)), patched(MATMUL_A, 'aa', code, probe_schedule=SUNK)),
            (summary(MATMUL_B, dict(load=90)), patched(MATMUL_B, 'cc', code, sites=[])),
            (summary(SOFTMAX, dict(other=90)), patched(SOFTMAX, 'dd', code)),
        ]
        output = self.run_page([self.side(*case) for case in cases], """
console.log(JSON.stringify(sides.map(side => {
  const {same,sameCode,sameProbes,reason,shape} = compareIdentity(sides[0],side), {rows,onlyA,onlyB} = computePhaseDeltas(sides[0],side);
  return {same,sameCode,sameProbes,reason,shape,onlyA,onlyB,rows:rows.map(r => [r.name,r.delta,r.pct,r.changes && Object.fromEntries(r.changes)])};
})));
""")
        for case, page in zip(cases, json.loads(output)):
            diff = compare_traces(base[0], case[0], 'A', 'B', report_a=base[1], report_b=case[1])
            verdict = diff['comparability']
            with self.subTest(kernel=case[0]['kernel'], code=case[1]['original_kernel_sha256']):
                self.assertEqual((page['same'], page['sameCode']), (verdict['comparable'], verdict['same_code']))
                self.assertEqual(page['sameProbes'], bool(verdict['same_code'] and verdict['same_probes']))
                self.assertEqual(bool(page['reason']), bool(verdict['reason']))
                self.assertEqual([text.split()[0] for text in page['shape']], [item['field'] for item in verdict['launch_differences']])
                self.assertEqual((page['onlyA'], page['onlyB']), (diff['only_in_a'], diff['only_in_b']))
                # The page computes the rows of any pair and withholds the changes when it draws them.
                diff = compare_traces(base[0], case[0], report_a=base[1], report_b=case[1], same_kernel=True)
                self.assertEqual(page['rows'], [[
                    row['name'], row['delta_cycles'], row['delta_cycles_pct'],
                    None if row['instructions'] == 'unknown' else row.get('instruction_changes', {}),
                ] for row in diff['phases']])

    def test_page_leaves_kernel_times_out_when_a_side_is_partial(self) -> None:
        base = self.side(summary(MATMUL_A, dict(load=100)), patched(MATMUL_A, 'aa', []))
        self.run_page([base, base], """
const ui = {cmpSummary:{replaceChildren() {}}, cmpVerdict:{notes:[],replaceChildren() { this.notes = []; }, append(line) { this.notes.push(line.text); }}};
const shown = [], tail = span => ({kernel_span_ns:span,median_to_last_exit_ns:1});
document.createElement = () => ({classList:{toggle() {}},append(words) { this.text = words.textContent; }});
sides[0].launch.fidelity = {status:'ok',issues:[]};
sides[1].launch.fidelity = {status:'incomplete',issues:['2 warps overflowed']};
const check = (tails,times,notes) => {
  sides.forEach((side,i) => { side.launch.launch_tail = tails[i]; });
  cmpState = {srcA:sides[0],srcB:sides[1],pair:'',comparable:true,identity:{same:true,shape:[],sameCode:false}};
  renderCompareVerdict();
  assert.deepEqual(kernelTimes(cmpState.srcA,cmpState.srcB).map(([name,a,b]) => [name,a,b]),times);
  assert.deepEqual(ui.cmpVerdict.notes,notes);
};
const overflow = 'B fidelity: incomplete. 2 warps overflowed.';
check([tail(860),tail(420)],[['Kernel span',860,420],['Median to last CTA exit',1,1]],[overflow]);
// The export of one CTA ends early. That is not a faster kernel.
check([tail(860),null],[],['B does not hold the whole launch, so kernel times are left out. '+
  'Its phase times describe the exported CTAs only.',overflow]);
""")

    def test_page_draws_lifetimes_when_a_capture_has_no_probes(self) -> None:
        self.run_page([], """
const rows = [{warp:0,entry:10,exit:90,events:[],intervals:[]},{warp:1,entry:20,exit:null,events:[],intervals:[]}];
const taskSegments = () => [], launch = {sites:{},roles:{},warps_per_cta:12,blocks:[{id:'c',cta:[0,0,0],sm:0}]};
const data = extractCompareRows({launch,readBlock:() => ({rows})},false), [first,second] = selectCompareLanes(data,true);
assert.deepEqual([data.origin,data.span],[10,80]);
assert.deepEqual(first.intervals.map(({t0,t1,cycles,label}) => [t0,t1,cycles,label]),[[10,90,null,'Warp lifetime']]);
assert.deepEqual([first.label,second.intervals],['WG0 · W0',[]]);
""")

    def test_page_names_kernels_like_the_command_line(self) -> None:
        symbols = [*KERNEL_NAMES]
        names = json.loads(self.run_page([], f'console.log(JSON.stringify({json.dumps(symbols)}.map(kernelName)));'))
        self.assertEqual(names, [kernel_name(symbol) for symbol in symbols])

    def test_page_colors_only_changes_that_belong_to_the_phase(self) -> None:
        self.run_page([], """
const tone = (delta,gradeA,gradeB) => compareTone({delta,gradeA,gradeB});
assert.equal(tone(-5,'measured','bounded'),'shorter');
assert.equal(tone(5,null,null),'longer');
assert.equal(tone(0,'measured','measured'),'');
assert.equal(tone(1645,'measured','unknown'),'');
assert.deepEqual([compareWords(-12.34),compareWords(5),compareWords(0)],['12.3% shorter','5.0% longer','no change']);
const launch = {sites:{1:['load','start','load'],2:['load','end','load']},site_trust:{1:[['measured'],['unknown']],2:[['measured'],['bounded']]}};
assert.equal(compareGrade(launch,'load'),'bounded');
assert.equal(compareGrade(launch,'other'),'unknown');
assert.equal(compareGrade({sites:launch.sites},'load'),null);
""")
