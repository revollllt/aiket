"""The live viewer and offline report must refer to the same original events."""
from __future__ import annotations

import gzip
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from aiket.views.report import export_report, viewer_page, wgmma_samples, write_report_data
from aiket.views.server import receive_capture
from tests.fixtures.capture import capture_bytes, cli, report_json
from tests.views.test_tasks import save_work_queue


class ViewerTests(unittest.TestCase):
    def test_upload_rank_buffers_and_stream_each_cta_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {}
            for rank in (1, 0):
                raw, report, launch = capture_bytes('stop', rank)
                files[f'ranks/launch_{rank}.json'] = json.dumps(launch).encode()
                files[f'ranks/trace_{rank}.bin.gz'] = gzip.compress(raw)
            files['patched.json'] = json.dumps(report).encode()
            header = json.dumps([(name, len(content)) for name, content in files.items()]).encode()
            body = header + b'\n' + b''.join(files.values())
            receive_capture(BytesIO(body), len(body), root)
            stream = StringIO()
            write_report_data(stream, root, json_lines=True)
            records = dict(map(json.loads, stream.getvalue().splitlines()))
            self.assertEqual([c['rank'] for c in records['capture-data']], [0, 1])
            self.assertEqual(len([name for name in records if name.startswith('cta-')]), 4)
            output = root / 'report.html'
            export_report(root, output)
            html = output.read_text()
            for name, content in records.items():
                self.assertEqual(content, json.loads(report_json(html, name)))
            self.assertNotIn('id="folderInput"', html)
            self.assertIn('id="folderInput"', viewer_page(interactive=True))

    def test_upload_rejects_paths_duplicate_inputs_and_incomplete_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for names, reason in [
                (['../patched.json'], 'Invalid'), (['ranks/trace_../file.bin'], 'Invalid'),
                (['trace.bin', 'trace.bin'], 'duplicate'), (['trace.bin', 'launch.json'], 'Missing patched'),
            ]:
                body = json.dumps([[name, 0] for name in names]).encode() + b'\n'
                with self.assertRaisesRegex(ValueError, reason):
                    receive_capture(BytesIO(body), len(body), root)
            self.assertFalse(list(root.iterdir()))

    def test_compressed_report_keeps_pass_local_clocks_and_work_indices(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_work_queue(root / 'coarse', (0, 80), detailed=False)
            save_work_queue(root / 'fine', (80, 0), detailed=True)
            output = root / 'run.aiket.jsonl.gz'
            cli('report', root / 'coarse', '--pass', root / 'fine', '--task-key', 'tile', '-o', output)
            with gzip.open(output, 'rt') as stream:
                records = dict(map(json.loads, stream))
            first, second = records['capture-data']
            self.assertEqual(first['markers'], {'5': 'tile'})
            self.assertEqual(first['taskKey']['index']['0/0'], [0, 0, 2])
            self.assertEqual(second['taskKey']['index']['0/0'], [1, 0, 3])
            self.assertEqual(records[second['blocks'][1]['id']]['rows'][0]['events'][0][1:], [1, 1110, 0])

    def test_group_starts_use_half_open_windows_and_one_outer_clock_error(self) -> None:
        # Uniform work in two adjacent windows. The same clock error applies at their shared edge.
        marks = [(t, 8, 2, i) for i, t in enumerate((8, 10, 12, 19, 20, 28, 30))]
        first, second = wgmma_samples(marks, [(10, 20), (20, 30)], uncertainty=2)
        self.assertEqual([first['operations'], second['operations']], [24, 16])
        self.assertEqual(first['example'], (2, 2))
        self.assertEqual(first['right'], second['left'])
        self.assertEqual(second['right'][0] - first['left'][1], 24)
        self.assertEqual(second['right'][1] - first['left'][0], 56)

    @unittest.skipUnless(shutil.which('node'), 'Node required for the viewer worker')
    def test_packed_events_and_reconstruction_keep_wide_work_ids_and_reject_duplicates(self) -> None:
        views = Path(__file__).parents[2] / 'aiket' / 'views'
        worker = (views / 'loader.js').read_text()
        workspace = (views / 'workspace.js').read_text()
        logic = (worker[:worker.index('async function loadTrace')] +
                 workspace[:workspace.index('function showTabs')] +
                 workspace[workspace.index('function mismatch('):workspace.index('let editing,')] +
                 workspace[workspace.index('function indexWork('):workspace.index('ui.joinPasses.onclick')])
        subprocess.run(['node', '-e', logic + """
const assert = require('node:assert/strict'), fmt = String;
const wide = '18446744073709551615';
const events = [[5,2,99,wide],[6,1,100],[6,4,104],[9,2,109,0],[10,1,110],[10,4,111]];
const raw = {rows:[{warp:3,events,intervals:[[0,1],[3,4]]}],async:null};
const records = new Map([['a',packCTA(raw,[])]]);
const reader = traceReader({records});
assert.deepEqual(reader.row('a',3).events,events);
reader.block('a').rows[0].intervals = [];
assert.deepEqual(reader.row('a',3).intervals,[[0,1],[3,4]]);
const launch = {image:'abc',rankIndex:0,markers:{2:'job'},pcs:{2:32,4:96},sites:{2:['job','mark']},
                blocks:[{id:'a',cta:[0,0,0]}],tasks:{},roles:{}};
const key = indexWork(launch,records,['32/mark'],[96]);
assert.deepEqual(key.index['3/'+wide],[0,0,2]);
assert.deepEqual(key.index['3/0'],[0,3,5]);
const repeated = {...launch,blocks:[...launch.blocks,...launch.blocks]};
assert.equal(indexWork(repeated,records,['32/mark'],[]).index['3/0'],null);
assert.equal(mismatch({index:[launch]},{index:[{...launch,image:'other'}]}),'image');
const peer = {...launch,blocks:[{id:'b',cta:[7,0,0]}]};
const source = {name:'coarse',events:6,index:[launch],records};
const other = {name:'fine',events:6,index:[peer],records:new Map([['b',records.get('a')]])};
const joint = reconstruct([source,other],{keys:['32/mark'],text:'',stop:'0x60'});
assert.match(joint.summary,/2 changed CTA/);
assert.equal(joint.records.get('a'),source.records.get('a'));
assert.equal(launch.taskKey,undefined);
"""], check=True)
