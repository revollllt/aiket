"""Replay automatically selected sites through real per-warp buffers and CLI views."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import cast

from aiket.__main__ import main
from aiket.isa.wgmma import wgmma_work
from aiket.analysis.tensor import analyze_execution
from aiket.analysis.async_trace import Analysis, Plan, select_cta
from aiket.placement.auto_sites import discover_auto_sites_from_listing, omit_auto_sites
from aiket.analysis.decode import Capture
from aiket.views.report import export_report
from aiket.site_format import SITE_ID_BITS
from tests.fixtures.capture import report_json
from tests.fixtures.sass import assemble

mma = 'HGMMA.64x128x16.F32.BF16 R24, gdesc[UR4], R24, gsb0'
load = 'UTMALDG.4D [UR8], [UR26], desc[UR34]'
poll = 'SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR5+0x80], R9'


class AutomaticAsyncTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def replay(self, body: list[str], paths: list[list[int]], payloads: dict[int, int] | list[dict[int, int]],
               mode: str = 'async', budget: int = 8) -> Analysis:
        listing, text = assemble(body)
        report = discover_auto_sites_from_listing(listing, 'test', text, mode=mode, max_ranges=budget)
        sites = cast(list[dict[str, int]], report['sites'])
        slab = 32 + 33 * 8
        report.update(arch=90, sass=dict(version=1, instructions={str(i * 16): op for i, op in enumerate(body)}),
                      backend='standalone_sm_clock', capacity_per_warp=32, warp_header_bytes=32,
                      warp_slab_bytes=slab, warp_record_bytes=8)
        raw = bytearray(len(paths) * slab)
        for warp, path in enumerate(paths):
            values = payloads[warp] if isinstance(payloads, list) else payloads
            struct.pack_into('<QIIQII', raw, warp * slab, 1000, 100, 0, 1200, 500, 0)
            slot = 0
            for step, index in enumerate(path):
                for site in sites:
                    if site['original_pc'] != index * 16:
                        continue
                    word = ((110 + step * 10 + slot) << SITE_ID_BITS) | site['site_id']
                    struct.pack_into('<II', raw, warp * slab + 32 + 8 * slot, word, values.get(index, 0))
                    slot += 1
        (self.root / 'trace.bin').write_bytes(raw)
        (self.root / 'patched.json').write_text(json.dumps(report))
        (self.root / 'launch.json').write_text(json.dumps(dict(grid=[1, 1, 1], block=[32 * len(paths), 1, 1])))
        with Capture.from_dir(self.root).scan() as scan:
            return select_cta(scan, Plan(scan), None)

    def report_cta(self) -> str:
        output = self.root / 'report.html'
        export_report(self.root, output)
        return report_json(output.read_text(), 'cta-0-0')

    def test_wgmma_work_excludes_disabled_commit_and_rejects_unproven_paths(self) -> None:
        first = mma.removesuffix(', gsb0')
        commit = 'HGMMA.64x8x16.F16 RZ, gdesc[URZ], RZ, !UPT, gsb0'
        self.assertEqual(wgmma_work({0: first, 16: commit}, 0, 32), {0: 262144})
        for op in ('@P0 ' + first, 'BRA 0x20', mma, first.replace('.BF16', '')):
            self.assertFalse(wgmma_work({0: first, 16: op, 32: mma}, 0, 48))

    def test_report_accounts_for_work_due_at_partial_wait(self) -> None:
        body = [mma, 'NOP', mma, *['NOP'] * 7, 'WARPGROUP.DEPBAR.LE gsb0, 0x1',
                *['NOP'] * 8, 'WARPGROUP.DEPBAR.LE gsb0, 0x0', 'EXIT']
        paths = [list(range(len(body)))] * 4
        self.replay(body, paths, {})
        with Capture.from_dir(self.root).scan() as scan:
            _, tensor = analyze_execution(scan, Plan(scan), (0, 0, 0))
        assert tensor is not None
        bounds, missing = tensor
        self.assertFalse(missing)
        first, second = bounds
        self.assertEqual(first[:5], (0, 0, 1, 64, 174))
        # 128 cycles of work since 110. Only 115 fit by the partial return at 225.
        self.assertEqual(second, (1, 0, 1, 64, 238, 69, 317, 108, 225, 13, 64))
        analysis = json.loads(self.report_cta())['async']
        self.assertEqual(analysis['tensor']['bounds'], [list(first), list(second)])
        self.assertEqual(analysis['visits'][0]['pending'][0], analysis['visits'][1]['dependencies'][0][0])
        self.replay(body, paths, {}, 'skeleton', 3)
        sparse = json.loads(self.report_cta())['async']
        self.assertEqual(sparse['tensor'], dict(bounds=[], missing={'First MMA marker unavailable.': 2}))
        self.assertEqual(len(sparse['visits'][1]['dependencies']), 1)

    def test_report_links_repeated_groups_and_keeps_unknowns(self) -> None:
        wait = 'WARPGROUP.DEPBAR.LE gsb0, 0x0'
        body = [mma, 'NOP', mma, *['NOP'] * 13, wait, 'EXIT']
        self.replay(body, [list(range(len(body))) * 2] * 4, {})
        analysis = json.loads(self.report_cta())['async']
        self.assertEqual([g[:2] for g in analysis['tensor']['bounds']], [[0, 0], [0, 1], [1, 0], [1, 1]])
        self.assertEqual(analysis['visits'][1]['first_mma'][1], [[i, 8] for i in range(4)])
        # Two overlapping groups per iteration give two disjoint windows, not four SM lanes.
        page = (self.root / 'report.html').read_text()
        launch = json.loads(report_json(page, 'capture-data'))[0]
        self.assertEqual(launch['blocks'][0]['mma'], [[5, 92], [98, 186]])
        self.assertEqual(launch['blocks'][0]['before_end'], [[5, 48], [98, 141]])
        # The commit and wait share a PC. A 22-cycle span cannot contain 64 cycles of work.
        self.replay([mma, wait, 'EXIT'], [[0, 1, 2]] * 4, {})
        short = json.loads(self.report_cta())['async']
        self.assertFalse(short['tensor']['bounds'])
        self.assertIn('Largest shortfall 42 cycles', next(iter(short['tensor']['missing'])))
        self.assertEqual(short['visits'][0]['dependencies'][0][0], [[i, 1] for i in range(4)])
        self.replay(body, [list(range(len(body)))] * 3 + [[]], {})
        partial = json.loads(self.report_cta())['async']
        self.assertFalse(partial['tensor']['bounds'])
        self.assertFalse(partial['visits'])

    def test_pm_bins_count_collectives_once_and_exclude_cross_launch_samples(self) -> None:
        body = [mma, 'NOP', mma, *['NOP'] * 13, 'WARPGROUP.DEPBAR.LE gsb0, 0x0', 'EXIT']
        self.replay(body, [list(range(len(body))) * 2] * 4, {})
        metric = 'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed'
        anchors = [dict(globaltimer_ns=1000, cupti_before_ns=4998, cupti_after_ns=5002)]
        samples = [dict(start_ns=5000, end_ns=5095, values={metric: 72}),
                   dict(start_ns=5095, end_ns=5200, values={metric: 65})]
        output = self.root / 'report.html'
        for replay in ('none', 'multi_launch'):
            (self.root / 'pm.json').write_text(json.dumps(dict(clock_anchors=anchors, samples=samples, replay=replay)))
            export_report(self.root, output)
            pm = json.loads(report_json(output.read_text(), 'capture-data'))[0]['pm']
            self.assertEqual([window[2] for window in pm['windows']], [[72], [65]])
            if replay == 'none':
                self.assertEqual([(m['groups'], m['operations']) for m in pm['wgmma']], [(2, 2), (2, 2)])
            else:
                self.assertNotIn('wgmma', pm)

    def test_wgmma_partial_then_full_wait(self) -> None:
        body = [mma, 'NOP', mma, 'WARPGROUP.DEPBAR.LE gsb0, 0x1', 'NOP',
                'WARPGROUP.DEPBAR.LE gsb0, 0x0', 'EXIT']
        paths = [list(range(len(body)))] * 4
        for mode in ('skeleton', 'async'):
            analysis = self.replay(body, paths, {}, mode)
            self.assertEqual(analysis.inference['wgmma'], 'inferred')
            self.assertEqual(analysis.inference['wgmma_issue'], 'inferred')
            partial, drain = analysis.visits
            self.assertEqual([partial.keep, drain.keep], [1, 0])
            self.assertEqual(len(partial.confirmed), 1)
            self.assertEqual(partial.pending, drain.confirmed)
            edge, = partial.dependencies()
            self.assertEqual(list(edge.sources), partial.confirmed[0])
            self.assertEqual([event.warp for event in edge.targets], [0, 1, 2, 3])
        for invalid in (self.replay(body, paths[:3] + [[]], {}),
                        self.replay(body, paths, {}, 'skeleton', 1),
                        self.replay(['@P0 ' + mma, *body[1:]], paths, {})):
            self.assertEqual(invalid.inference['wgmma'], 'unknown')
            self.assertFalse(invalid.visits)

    def test_tma_retry_and_effective_address(self) -> None:
        body = ['@P1 BRA 5', 'UMOV UR17, UR9', load, load.replace('[UR8]', '[UR16]'), 'EXIT',
                'NOP', poll, '@!P0 BRA 6', 'EXIT']
        producer, consumer = [0, 1, 2, 3, 4], [0, 5, 6, 7, 6, 7, 8]
        analysis = self.replay(body, [consumer, producer, consumer], {2: 144, 5: 16})
        self.assertEqual(analysis.inference['tma'], 'inferred')
        self.assertEqual(analysis.inference['tma_reuse'], 'unknown')
        visit, = analysis.visits
        self.assertEqual((visit.slot, visit.confirmed[0][0].warp), (144, 1))
        self.assertEqual([w.begin.warp for w in visit.waits], [0, 2])
        self.assertEqual([w.cycles for w in visit.waits], [51, 51])
        args = [str(self.root), '--async']
        output = StringIO()
        with redirect_stdout(output):
            main(['show', *args])
        self.assertEqual(json.loads(output.getvalue())['inference'], analysis.inference)
        main(['report', str(self.root), '-o', str(self.root / 'report.html')])
        main(['export', *args, '--json', str(self.root / 'out.json'), '-o', str(self.root / 'out.pftrace')])
        html = (self.root / 'report.html').read_text()
        block = json.loads(html.split('id="cta-0-0" type="application/json">')[1].split('</script>')[0])
        self.assertEqual(block['async']['visits'][0]['dependencies'], [[[[1, 0]], [[0, 1], [2, 1]]]])
        self.assertEqual(block['rows'][0]['events'][0][3], 144)
        self.assertEqual(json.loads((self.root / 'out.json').read_text())['visits'][0]['slot'], 144)
        for invalid in (self.replay(body, [producer, producer, consumer], {2: 144, 5: 16}),
                        self.replay(body, [producer, consumer], {2: 145, 5: 16}),
                        self.replay(body, [producer, consumer[:-1]], {2: 144, 5: 16})):
            self.assertEqual(invalid.inference['tma'], 'unknown')
            self.assertFalse(invalid.depths)

    def test_shared_issue_site_independent_barriers(self) -> None:
        body = ['@P1 BRA 3', load, 'EXIT', 'NOP', poll, '@!P0 BRA 4', 'EXIT']
        issue, wait = [0, 1, 2], [0, 3, 4, 5, 6]
        addresses = [{1: 144}, {3: 16}, {1: 176}, {3: 48}]
        result = self.replay(body, [issue, wait, issue, wait], addresses)
        self.assertEqual(result.inference['tma'], 'inferred')
        self.assertEqual([(v.slot, v.confirmed[0][0].warp, v.waits[0].end.warp) for v in result.visits],
                         [(144, 0, 1), (176, 2, 3)])
        self.assertEqual(result.depths[0].peak, 2)
        # A conflicting issue on one address must not erase the independent edge.
        partial = self.replay(body, [issue, wait, issue, wait, issue], [*addresses, {1: 144}])
        self.assertEqual(partial.inference['tma'], 'unknown')
        self.assertEqual([v.slot for v in partial.visits], [176])
        self.assertFalse(partial.depths)

    def test_warp_can_wait_then_issue_and_peers_can_wait_at_different_sites(self) -> None:
        body = ['@P1 BRA 3', load, 'EXIT', '@P2 BRA 9', 'NOP', poll, '@!P0 BRA 5',
                '@P3 BRA 1', 'EXIT', 'NOP', poll, '@!P0 BRA 10', 'EXIT']
        paths = [[0, 1, 2], [0, 3, 4, 5, 6, 7, 1, 2], [0, 3, 9, 10, 11, 12],
                 [0, 3, 9, 10, 11, 10, 11, 10, 11, 12]]
        result = self.replay(body, paths, [{1: 144}, {4: 16, 1: 176}, {9: 16}, {9: 48}])
        self.assertEqual(result.inference['tma'], 'inferred')
        first, second = result.visits
        self.assertEqual([wait.begin.warp for wait in first.waits], [1, 2])
        self.assertEqual((second.confirmed[0][0].warp, second.waits[0].end.warp), (1, 3))
        self.assertEqual(result.roles[1].declared, '')
        self.assertEqual(len(result.roles[1].evidence), 2)
        output = StringIO()
        with redirect_stdout(output):
            main(['show', str(self.root), '--async', '--visit', '0'])
        edge, = json.loads(output.getvalue())['dependencies']
        self.assertEqual([event['warp'] for event in edge['sources']], [0])
        self.assertEqual([event['warp'] for event in edge['targets']], [1, 2])

    def test_participants_change_between_fills(self) -> None:
        body = ['@P2 BRA 0', '@P1 BRA 4', load, 'EXIT', 'NOP', poll, '@!P0 BRA 5', 'EXIT']
        issue, wait = [0, 1, 2, 3], [0, 1, 4, 5, 6, 7]
        # Different warps reach the same sites and barrier at different times.
        paths = [issue, wait, [0] * 6 + issue, [0] * 6 + wait]
        result = self.replay(body, paths, {2: 144, 4: 16})
        self.assertEqual(result.inference['tma'], 'inferred')
        self.assertEqual([(v.generation, v.confirmed[0][0].warp, v.waits[0].end.warp)
                          for v in result.visits], [(0, 0, 1), (1, 2, 3)])
        self.assertEqual(result.inference['tma_reuse'], 'unknown')

    def test_only_successful_retry_return_can_close_a_wait(self) -> None:
        body = ['@P1 BRA 3', load, 'EXIT', poll, '@!P0 BRA 6', 'EXIT',
                'IMAD.U32 R12, RZ, RZ, UR5', poll.replace('UR5', 'R12+URZ'),
                '@!P0 BRA 6', 'BRA 5']
        paths = [[0, 1, 2], [0, 3, 4, 6, 7, 8, 9, 5]]
        self.assertEqual(self.replay(body, paths, {1: 128}).inference['tma'], 'inferred')
        body[7] = body[7].replace('0x80', '0x90')
        self.assertEqual(self.replay(body, paths, {1: 128}).inference['tma'], 'unknown')

    def test_omissions_preserve_independent_async_histories(self) -> None:
        listing, text = assemble(['@P1 BRA 3', load, 'EXIT', 'NOP', poll, '@P0 BRA 7', 'BRA 4',
                                  mma, 'WARPGROUP.DEPBAR.LE gsb0, 0x0', 'EXIT'])
        plan = discover_auto_sites_from_listing(listing, 'test', text)
        no_start = omit_auto_sites(plan, {'wgmma_first_0'}, 'scratch')
        self.assertNotIn('starts', no_start['async_bindings']['wgmma'])
        self.assertEqual(no_start['async_bindings']['wgmma']['commits'], [1])
        no_wait = omit_auto_sites(plan, {'wgmma_wait_0'}, 'scratch')
        self.assertNotIn('wgmma', no_wait['async_bindings'])
        self.assertEqual(no_wait['async_bindings']['tma'], dict(issues=[3], waits=[[4, 5]]))
        self.assertEqual([site['site_id'] for site in no_wait['sites']], [3, 4, 5, 7, 8])
        no_tma = omit_auto_sites(plan, {'tma_issue_0'}, 'scratch')
        self.assertNotIn('tma', no_tma['async_bindings'])
        self.assertEqual(no_tma['async_bindings']['wgmma']['starts'], [6])
        self.assertEqual([site['site_id'] for site in no_tma['omitted']], [3, 4, 5])
        reversed_plan = dict(plan, sites=list(reversed(plan['sites'])))
        both = omit_auto_sites(reversed_plan, {'wgmma_first_0', 'wgmma_wait_0'}, 'scratch')
        self.assertEqual(both['async_bindings'], no_wait['async_bindings'])

    def test_combined_capture_and_legacy_unknown(self) -> None:
        body = ['@P1 BRA 3', load, 'EXIT', 'NOP', poll, '@P0 BRA 7', 'BRA 4',
                mma, 'WARPGROUP.DEPBAR.LE gsb0, 0x0', 'EXIT']
        consumers = [[0, 3, 4, 5, 7, 8, 9]] * 4
        result = self.replay(body, [[0, 1, 2], [], [], [], *consumers], {1: 128}, 'skeleton')
        self.assertEqual((result.inference['tma'], result.inference['wgmma']), ('inferred', 'inferred'))
        self.assertEqual(len(result.visits), 2)
        with Capture.from_dir(self.root).scan() as scan:
            untouched = select_cta(scan, Plan(scan), (0, 0, 0))
        self.assertEqual(untouched.depths, result.depths)
        metadata = self.root / 'patched.json'
        report = json.loads(metadata.read_text())
        del report['async_bindings']
        metadata.write_text(json.dumps(report))
        with Capture.from_dir(self.root).scan() as scan:
            legacy = select_cta(scan, Plan(scan), None)
        self.assertEqual(set(legacy.inference.values()), {'unknown'})
        self.assertFalse(legacy.visits)
        report['async_bindings'] = {'version': 2}
        metadata.write_text(json.dumps(report))
        with Capture.from_dir(self.root).scan() as scan:
            self.assertIn('version 2', Plan(scan).unknown[0])
        report['async_bindings'] = []
        metadata.write_text(json.dumps(report))
        with Capture.from_dir(self.root).scan() as scan, self.assertRaisesRegex(ValueError, 'async_bindings'):
            Plan(scan)

    def test_range_only_capture_preserves_commit_and_barrier_histories(self) -> None:
        body = ['@P1 BRA 3', load, 'EXIT', 'NOP', poll, '@P0 BRA 7', 'BRA 4',
                mma.removesuffix(', gsb0'), mma, 'WARPGROUP.DEPBAR.LE gsb0, 0x0', 'EXIT']
        consumers = [[0, 3, 4, 5, 7, 8, 9, 10]] * 4
        result = self.replay(body, [[0, 1, 2], [], [], [], *consumers], {1: 128}, 'ranges', 4)
        self.assertEqual(result.inference['tma'], 'inferred')
        self.assertEqual(result.inference['wgmma'], 'inferred')
        self.assertEqual(result.inference['wgmma_issue'], 'unknown')
        self.assertEqual(len(result.visits), 2)
        with Capture.from_dir(self.root).scan() as scan:
            warps = list(scan.warps(marks_only=True))
            self.assertFalse(any(w.events or w.unmatched for w in warps))
            self.assertEqual([r.name for r in warps[0].ranges], ['tma_issue_0'])
            self.assertEqual([r.name for r in warps[4].ranges],
                             ['tma_wait_0', 'wgmma_commit_issue_0', 'wgmma_wait_0'])

    def test_unsupported_forms_do_not_guess(self) -> None:
        for instruction in ('@P2 ' + load, load.replace('.4D', '.4D.MULTICAST')):
            body = ['@P1 BRA 3', instruction, 'EXIT', 'NOP', poll, '@!P0 BRA 4', 'EXIT']
            analysis = self.replay(body, [[0, 1, 2], [0, 3, 4, 5, 6]], {1: 128})
            self.assertFalse(analysis.visits)
            self.assertEqual(analysis.inference['tma'], 'unknown')
