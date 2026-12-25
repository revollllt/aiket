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
from tests.fixtures.capture import capture_bytes, cli, report_json, save_capture


class ReportTests(unittest.TestCase):
    def test_hardware_windows_keep_rank_time_and_counter_units(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ranks = root / 'ranks'
            ranks.mkdir()
            origin = 1 << 32
            host = 1_797_941_995_406_368_311
            tx = 'nvltx__bytes.avg.pct_of_peak_sustained_elapsed'
            rate = 'nvltx__bytes.sum.per_second'
            rx = 'nvlrx__bytes.avg.pct_of_peak_sustained_elapsed'
            for rank in (0, 1):
                raw, report, launch = capture_bytes('stop', rank=rank)
                (ranks / f'trace_{rank}.bin').write_bytes(raw)
                (ranks / f'launch_{rank}.json').write_text(json.dumps(launch))
            (root / 'patched.json').write_text(json.dumps(report))
            # Two TX counters share a base name. The second window has no RX reading.
            pm = dict(version=1, requested_interval_ns=250, truncated=True, clock_anchors=[
                dict(globaltimer_ns=origin + 10000, cupti_before_ns=host-9, cupti_after_ns=host+9)
            ], samples=[
                dict(start_ns=host-300, end_ns=host-50, values={tx: 99}),
                dict(start_ns=host-5, end_ns=host+245, values={tx: 12.5, rate: 4e9, rx: 8}),
                dict(start_ns=host+496, end_ns=host+746, values={tx: 27, rate: 7e9}),
            ])
            (ranks / 'pm_1.json').write_text(json.dumps(pm))
            output = root / 'ranks.html'
            cli('report', root, '--title', 'EP </script>', '-o', output)
            first, second = json.loads(report_json(output.read_text(), 'capture-data'))
            self.assertIsNone(first['pm'])
            self.assertEqual(second['title'], 'EP </script>')
            tracks = second['pm']
            self.assertEqual(tracks['names'], [tx, rate, rx])
            self.assertEqual(tracks['windows'], [[-5, 245, [12.5, 4e9, 8]], [496, 746, [27, 7e9, None]]])
            self.assertEqual((tracks['uncertainty'], tracks['truncated']), (9, True))

    def test_report_explains_unusable_device_samples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            launch = json.loads((root / 'launch.json').read_text())
            (root / 'launch.json').write_text(json.dumps(dict(launch, device_uuid='A')))
            for device, reason in [('A', 'No PM clock anchors'), ('B', 'different devices')]:
                (root / 'pm.json').write_text(json.dumps(dict(device_uuid=device, samples=[])))
                output = root / 'report.html'
                export_report(root, output)
                capture = json.loads(report_json(output.read_text(), 'capture-data'))[0]
                self.assertIn(reason, capture['pm']['reason'])
                self.assertNotIn('windows', capture['pm'])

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
        draw = (html[html.index('function plotSurface('):html.index('function timeTicks(')] +
                html[html.index('function timeTicks('):html.index('function metricTracks(')] +
                html[html.index('function draw()'):html.index('function drawAsync()')])
        script = """
const assert = require('node:assert/strict');
const window = {}, view = [100, 300], bounds = [0, 400], left = 10, right = 10, topPad = 20, rowHeight = 25;
const selection = null, dragStart = null, gap = null, capture = {sites: {}}, colors = ['teal'], bars = [], sampleTracks = [];
function drawLens() {}
const durationText = String;
const ctx = {setTransform() {}, clearRect() {}, fillText() {}, fillRect(...args) { if (this.fillStyle === 'teal') bars.push(args); }};
const ui = {plot: {clientWidth: 220, style: {}, getContext: () => ctx}, zoomIn: {}, zoomOut: {},
            nsPanel: {}, timeScale: {}, pmZoom: {}, pmWarning: {}, gapSummary: {}, legend: {}};
const activeRows = () => [[50,160], [150,350], [300,390]].map(([entry,exit],warp) =>
    ({entry, exit, warp, intervals: [], events: []}));
draw();
assert.deepEqual(bars, [[10,23,60,16], [60,48,150,16]]);
"""
        subprocess.run(['node', '-e', draw + script], check=True)

    @unittest.skipUnless(shutil.which('node'), 'Node required to exercise the HTML timeline')
    def test_timeline_hit_priority_at_coincident_and_nested_probes(self) -> None:
        html = (Path(__file__).parents[2] / 'aiket' / 'views' / 'report.html').read_text()
        lookup = (html[html.index('function timeIndex('):html.index('function drawTaskBand(')] +
                  html[html.index('function nearbyMarks('):html.index('ui.plot.onpointerleave')])
        script = """
const assert = require('node:assert/strict');
const view = [0,100], left = 10, right = 10, ui = {plot:{clientWidth:120}};
const capture = {sites:{1:['A','mark'],2:['B','point']}};
const row = {events:[[12,1],[70,2],[70,1],[72,1],[73,2]], intervals:[[1,90],[15,22],[70,70],[20,75]]};
row.paint = row.intervals;
// The last overlay starts before the preceding range. Both coincident probes survive.
assert.deepEqual(atCursor(row,70), [1,2,3,[20,75],[70,70],[1,90]]);
assert.deepEqual(atCursor(row,25), [[20,75],[1,90]]);
row.paint = [[12,70],[70,72]];
assert.deepEqual(atCursor(row,70), [[70,72],1,2,3]);
const ranges = [{clock:1,interval:[0,0,99]}, {clock:10,interval:[0,0,5]}, {clock:95,interval:[0,0,9]}];
assert.deepEqual(visibleSpans(ranges,80,84,true), [0,2]);
"""
        subprocess.run(['node', '-e', lookup + script], check=True)

    @unittest.skipUnless(shutil.which('node'), 'Node required to exercise the HTML timeline')
    def test_wheel_gestures_preserve_anchor_and_paint_once_per_frame(self) -> None:
        html = (Path(__file__).parents[2] / 'aiket' / 'views' / 'report.html').read_text()
        gestures = (html[html.index('let timelineFrame;'):html.index('function draw()')] +
                    html[html.index('function changeScale('):html.index('for (const canvas of [ui.map,ui.plot')])
        script = """
const assert = require('node:assert/strict');
const bounds = [0,1000], left = 10, right = 10, currentCTA = {}, mapDrag = null, dragStart = null;
const ui = {detail:{},nsPanel:{},cycleTip:{}}, activeRows = () => [{}];
let view = [100,900], frames = [], paints = [];
const requestAnimationFrame = callback => frames.push(callback);
const draw = () => paints.push(view);
const wheel = {currentTarget:{getBoundingClientRect:()=>({width:120,left:0})},
    clientX:35,deltaMode:0,deltaY:-3,deltaX:0,preventDefault(){}};
for (let i=0;i<20;i++) changeScale(wheel);
assert.equal(frames.length,1);
assert.equal(paints.length,0);
const span = view[1]-view[0];
assert.ok(Math.abs(span-800*Math.exp(-3*.003*20))<1e-8);
assert.ok(Math.abs(view[0]+span/4-300)<1e-8);
frames.shift()();
const first = view[0];
changeScale({...wheel, shiftKey:true, deltaY:10});
frames.shift()();
assert.equal(paints.length,2);
assert.ok(Math.abs(view[0]-first-span*.1)<1e-8);
"""
        subprocess.run(['node', '-e', gestures + script], check=True)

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

    @unittest.skipUnless(shutil.which('node'), 'Node required to verify HTML JS syntax and helpers')
    def test_label_formatting_semantic_styles_and_compare_report_export(self) -> None:
        from aiket.views.report import viewer_page

        # Verify all inline scripts in both offline and interactive viewer pages parse cleanly in Node.
        for interactive in (False, True):
            page = viewer_page(interactive=interactive)
            self.assertIn('data-theme="light"', page)
            self.assertIn('id="compareView"', page)
            self.assertIn('id="detailBar"', page)
            self.assertIn('id="treePM"', page)
            scripts = []
            pos = 0
            while True:
                start = page.find('<script>', pos)
                if start < 0:
                    break
                end = page.find('</script>', start)
                self.assertGreater(end, start)
                scripts.append(page[start + 8:end])
                pos = end + 9
            combined = '\n'.join(scripts)
            subprocess.run(['node', '--check'], input=combined, text=True, check=True)

        html = (Path(__file__).parents[2] / 'aiket' / 'views' / 'style.html').read_text()
        helpers = (html[html.index('function T()'):html.index('function formatPhaseLabel(')] +
                   html[html.index('function formatPhaseLabel('):html.index('function roundedBox(')])
        subprocess.run(['node', '-e', 'let _themeCache = null; const colors = [], palette = {};\n' + helpers + """
const assert = require('node:assert/strict');
const f1 = formatPhaseLabel('L1_mbar_0');
assert.equal(f1.display, 'Loop1 · mbarrier #0');
assert.equal(f1.short, 'mbar #0');
assert.equal(f1.raw, 'L1_mbar_0');
const f2 = formatPhaseLabel('L2_mma_1');
assert.equal(f2.display, 'Loop2 · WGMMA #1');
assert.equal(f2.short, 'MMA #1');
const f3 = formatPhaseLabel('loop0_wait_0');
assert.equal(f3.display, 'Loop1 · WG wait #0');
const f4 = formatPhaseLabel('PV_local');
assert.equal(f4.display, 'PV_local');
assert.equal(f4.short, 'PV_local');
assert.deepEqual(semanticStyle(null, 'L1_mbar_0').dash, [4, 2]);
assert.equal(semanticStyle(null, 'L1_mbar_0').styleType, 'dashed');
assert.equal(semanticStyle('tma', 'tma_load').dash, null);
assert.equal(semanticStyle('mma', 'L2_mma_1').dash, null);
"""], check=True)

        # Verify CLI `aiket report base --compare cand -o compare.html` embeds candidate blocks cleanly.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_dir = root / 'baseline'
            cand_dir = root / 'candidate'
            save_capture(base_dir)
            save_capture(cand_dir)
            out_html = root / 'compare.html'
            cli('report', base_dir, '--compare', cand_dir, '-o', out_html)
            content = out_html.read_text()
            base_idx = json.loads(report_json(content, 'capture-data'))
            cand_idx = json.loads(report_json(content, 'compare-data'))
            self.assertEqual(len(base_idx), 1)
            self.assertEqual(len(cand_idx), 1)
            self.assertEqual(cand_idx[0]['codeId'], 'cmp-code-data')
            self.assertTrue(cand_idx[0]['blocks'][0]['id'].startswith('cmp-cta-'))
            self.assertIn('rows', json.loads(report_json(content, cand_idx[0]['blocks'][0]['id'])))
            self.assertIn('sites', json.loads(report_json(content, 'cmp-code-data')))
