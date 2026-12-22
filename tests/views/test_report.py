from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from aiket import load_trace
from aiket.views.report import export_report, read_selection
from tests.fixtures.capture import cli, report_json, save_capture


class ReportTests(unittest.TestCase):
    def test_report_subsets_and_coincident_events(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            html = root / 'detail.html'
            cli('report', root, '--cta', '1,0,0', '-o', html)
            capture = json.loads(report_json(html.read_text(), 'capture-data'))[0]
            self.assertEqual([b['cta'] for b in capture['blocks']], [[1, 0, 0]])
            self.assertIsNone(capture['launch_tail'])
            self.assertEqual(capture['peaks'], {})
            row = json.loads(report_json(html.read_text(), 'cta-0-0'))['rows'][0]
            start, end = row['intervals'][-1]
            self.assertNotEqual(start, end)
            ns = row['events'][start][0]
            self.assertEqual(ns, row['events'][end][0])
            selected = read_selection(root, f"aiket/0/{capture['origin']}/1,0,0/0,0/{ns},{ns}")
            orders = [point['order'] for point in selected['warps'][0]['events']]
            self.assertTrue({start, end}.issubset(orders))

    def test_source_provenance_nested_names_and_incomplete_peer(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            phases = [('copy', 'start'), ('copy_start', 'start'), ('copy_start', 'end'), ('copy', 'end')]
            sites = [dict(site_id=i, name=name, phase=phase) for i, (name, phase) in enumerate(phases, 1)]
            report = dict(kernel='nested', backend='source_sm_clock', warp_header_bytes=32,
                          warp_record_bytes=8, capacity_per_warp=6, warp_slab_bytes=96, sites=sites)
            raw = bytearray(3 * 96)
            for index, end in enumerate((1200, 0, 999)):
                struct.pack_into('<QIIQII', raw, index * 96, 1000, 100, 0, end, 300, 0)
                for slot in range(4):
                    struct.pack_into('<II', raw, index * 96 + 32 + 8 * slot, ((110 + slot * 10) << 6) | slot + 1, 0)
            (root / 'trace.bin').write_bytes(raw)
            (root / 'launch.json').write_text(json.dumps(dict(grid=[1, 1, 1], block=[96, 1, 1])))
            (root / 'patched.json').write_text(json.dumps(report))
            decoded = load_trace(root)
            self.assertEqual(decoded['backend'], 'source_sm_clock')
            self.assertEqual([(r['name'], r['duration_sm_cycles']) for r in decoded['ranges'][:2]],
                             [('copy_start', 10), ('copy', 30)])
            self.assertIn('source_sm_clock', cli('show', root).splitlines()[0])
            html = root / 'report.html'
            export_report(root, html)
            capture = json.loads(report_json(html.read_text(), 'capture-data'))[0]
            self.assertEqual((capture['backend'], capture['missing_headers']), ('source_sm_clock', 2))
            self.assertEqual(capture['fidelity']['ambiguous_clock_warps'], 2)
            self.assertEqual(capture['fidelity'], decoded['fidelity'])
            self.assertEqual(capture['cta_work'], decoded['cta_work'])
            row = json.loads(report_json(html.read_text(), 'cta-0-0'))['rows'][0]
            self.assertEqual(row['intervals'], [[1, 2], [0, 3]])
            self.assertEqual([(row['events'][a][2], row['events'][b][1])
                              for a, b in row['intervals']], [(120, 3), (110, 4)])
            self.assertIn('Real-Cycle Pipeline (SM Cycles)', html.read_text())
            self.assertIsNone(capture['cta_work']['co_residency_peaks'])
            begin, end = (row['events'][order][0] for order in row['intervals'][1])
            token = f'aiket/0/1000/0,0,0/0,0/{begin},{end}'
            comparison = read_selection(root, token, peer_warp=0)['peer_comparison']
            self.assertNotEqual(comparison['alignment'], 'shared_payload')
            self.assertEqual([p['status'] for p in comparison['peers']], ['recorded', 'partial_records', 'partial_records'])

    def test_report_window_matches_original_warp_events(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            save_capture(root)
            html = root / 'report.html'
            export_report(root, html)
            capture = json.loads(report_json(html.read_text(), 'capture-data'))[0]
            self.assertNotIn('rows', capture)
            self.assertEqual([(b['cta'][0], b['sm']) for b in capture['blocks']], [(0, None), (1, 7)])
            self.assertEqual(capture['launch_tail'], load_trace(root)['launch_tail'])
            self.assertIsNone(capture['timings'])
            row = json.loads(report_json(html.read_text(), 'cta-0-0'))['rows'][0]
            first, last = row['intervals'][0]
            start, site, clock, payload = row['events'][first]
            end, _, stop, _ = row['events'][last]
            token = f"aiket/0/{capture['origin']}/0,0,0/0,0/{start},{end}"
            selection = read_selection(root, token)
            (result,) = selection['warps']
            expected = [(i, e[0], e[1]) for i, e in enumerate(row['events']) if start <= e[0] <= end]
            self.assertEqual([(event['order'], event['time_ns'], event['site_id']) for event in result['events']], expected)
            self.assertTrue(any(span['start_site_id'] == site and span['duration_sm_cycles'] == stop - clock
                                and (span['start_order'], span['end_order'], span['payload']) == (first, last, payload)
                                and span['overlap_ns'] == end - start for span in result['ranges']))
            with self.assertRaisesRegex(ValueError, 'time origin'):
                read_selection(root, token.replace('/' + capture['origin'] + '/', '/1/'))

    @unittest.skipUnless(shutil.which('node'), 'Node required to exercise the HTML canvas')
    def test_lifetime_report_draws_staggered_clipped_warp_bars(self) -> None:
        html = (Path(__file__).parents[2] / 'aiket' / 'views' / 'report.html').read_text()
        draw = html[html.index('function draw()'):html.index('function drawAsync()')]
        script = """
const assert = require('node:assert/strict');
const window = {}, view = [100, 300], bounds = [0, 400], left = 10, right = 10, topPad = 20, rowHeight = 25;
const selection = null, capture = {sites: {}}, colors = ['teal'], bars = [];
const ctx = {scale() {}, fillText() {}, fillRect(...args) { if (this.fillStyle === 'teal') bars.push(args); }};
const ui = {plot: {clientWidth: 220, style: {}, getContext: () => ctx}, zoomIn: {}, zoomOut: {}};
const activeRows = () => [[50,160], [150,350], [300,390]].map(([entry,exit],warp) =>
    ({entry, exit, warp, intervals: [], events: []}));
draw();
assert.deepEqual(bars, [[10,23,60,16], [60,48,150,16]]);
"""
        subprocess.run(['node', '-e', draw + script], check=True)

    @unittest.skipUnless(shutil.which('node'), 'Node required to exercise the HTML pipeline panel')
    def test_html_pipeline_refuses_zero_length_and_ambiguous_rows(self) -> None:
        html = (Path(__file__).parents[2] / 'aiket' / 'views' / 'report.html').read_text()
        function = html[html.index('function displayPipeline('):html.index('function setCycles(')]
        script = """
const assert = require('node:assert/strict');
const ui = {cycleTip: {}, cyclePanel: {}, cycleInfo: {}, cycleNote: {}, cycleStart: {}, cycleEnd: {},
            legend: {children: []}, cycleLegend: {replaceChildren() {}}};
let cycleRows, cycleLimit, cycleOrigin;
function setCycles(begin, span) { assert.deepEqual([begin, span], [0, 225]); }
const row = {sm: 0, intervals: [[1,1,0,1],[2,2,0,1]], cycle_sites: [[100,2],[200,2]]};
displayPipeline([row]);
assert.equal(ui.cyclePanel.hidden, true);
assert.match(ui.cycleInfo.textContent, /positive-duration/);
displayPipeline([{...row, ambiguous_clock: true, intervals: [[1,2,1,1]]}]);
assert.equal(ui.cyclePanel.hidden, true);
assert.match(ui.cycleInfo.textContent, /26-bit/);
// Explicit WGMMA bindings may use only point markers, including across a clock wrap.
const tick = 2**32-50;
displayPipeline([{sm: 0, warp: 0, intervals: [], events: [[10,1,tick],[120,2,tick+225]]}], true);
assert.equal(ui.cyclePanel.hidden, false);
assert.equal(cycleOrigin, tick);
assert.equal(cycleLimit, 225);
"""
        subprocess.run(['node', '-e', function + script], check=True)
