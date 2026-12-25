"""The live viewer and offline report must refer to the same original events."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import gzip
from hashlib import sha256
from http.client import HTTPConnection
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from aiket.views.decoded import DecodedCaptures, DecodeInputs, DecodeOptions
from aiket.views.report import export_report, viewer_page, wgmma_samples, write_report_data
from aiket.views.server import launch_sizes, receive_capture
from tests.fixtures.capture import capture_bytes, cli, report_json, save_capture
from tests.views.test_tasks import save_work_queue


@contextmanager
def running_viewer(cache: Path, *args: str | Path, log: Path | None = None) -> Iterator[str]:
    """Start `aiket ui` with its cache in a test folder and return its host. Its messages go to the log."""
    with (log or Path(os.devnull)).open('w') as messages:
        process = subprocess.Popen([sys.executable, '-u', '-m', 'aiket', 'ui', *args, '--no-open'], text=True,
                                   env={**os.environ, 'XDG_CACHE_HOME': str(cache)},
                                   stdout=subprocess.PIPE, stderr=messages)
    try:
        yield process.stdout.readline().split()[2].removeprefix('http://').rstrip('/')
    finally:
        process.terminate()
        process.communicate()


def post(host: str, path: str, body: bytes = b'') -> tuple[int, list[object], bytes]:
    """Return the status, the announced launches and the body, as the browser would read them."""
    connection = HTTPConnection(host)
    connection.request('POST', path, body, {'Origin': 'http://' + host, 'Content-Type': 'application/octet-stream'})
    response = connection.getresponse()
    content = response.read()
    if response.getheader('Content-Encoding') == 'gzip':
        content = gzip.decompress(content)
    return response.status, json.loads(response.getheader('X-Aiket-Launches', '[]')), content


def upload_body(files: dict[str, bytes]) -> bytes:
    header = json.dumps([(name, len(content)) for name, content in files.items()]).encode()
    return header + b'\n' + b''.join(files.values())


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
            body = upload_body(files)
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

    def test_child_processes_write_the_same_bytes_and_raise_the_same_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_work_queue(root / 'coarse', (0, 80), detailed=False)
            save_work_queue(root / 'fine', (80, 0), detailed=True)
            texts = []
            for processes in (0, 1, 2):
                stream = StringIO()
                write_report_data(stream, root / 'coarse', json_lines=True, passes=[root / 'fine'],
                                  task_keys=['tile'], processes=processes)
                texts.append(stream.getvalue())
            self.assertEqual(texts[0], texts[1])
            self.assertEqual(texts[0], texts[2])
            with self.assertRaisesRegex(ValueError, 'No recorded site at --task-end 0x90'):
                write_report_data(StringIO(), root / 'coarse', json_lines=True, passes=[root / 'fine'],
                                  task_keys=['tile'], task_ends=[0x90], processes=2)
            self.assertEqual(launch_sizes([root / 'coarse', root / 'fine']), [('coarse', 2), ('fine', 2)])

    def test_cache_key_follows_content_options_and_folder_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root / 'a' / 'run')
            shutil.copytree(root / 'a', root / 'b')
            base = DecodeInputs([root / 'a' / 'run'], DecodeOptions())
            self.assertEqual(DecodeInputs([root / 'b' / 'run'], DecodeOptions()).key, base.key)
            names = root / 'names.json'
            names.write_text('{"0": "first"}')
            keyed = DecodeOptions(task_keys=('point',), task_names=names)
            keys = {base.key, DecodeInputs([root / 'a' / 'run'], keyed).key,
                    DecodeInputs([root / 'a' / 'run', root / 'b' / 'run'], DecodeOptions()).key}
            names.write_text('{"0": "other"}')
            keys.add(DecodeInputs([root / 'a' / 'run'], keyed).key)
            # The decoder reads this optional file, so its arrival must change the key.
            (root / 'b' / 'run' / 'pcsamp.json').write_text('{}')
            keys.add(DecodeInputs([root / 'b' / 'run'], DecodeOptions()).key)
            (root / 'b' / 'run').rename(root / 'b' / 'renamed')
            keys.add(DecodeInputs([root / 'b' / 'renamed'], DecodeOptions()).key)
            self.assertEqual(len(keys), 6)
            self.assertTrue(any(name.endswith('scan.py') for name in base.files))
            self.assertFalse(any(name.endswith(('.html', '.js', '.pyc')) for name in base.files))
            self.assertTrue(base.unchanged())
            with (root / 'a' / 'run' / 'trace.bin').open('ab') as trace:
                trace.write(b'\0')
            self.assertFalse(base.unchanged())

    def test_cache_is_private_and_drops_the_least_recently_used(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = DecodedCaptures(Path(directory) / 'aiket' / 'decoded', limit=250)
            for age, key in enumerate(('old', 'used', 'new')):
                partial = cache.directory / '.partial-x'
                partial.write_bytes(key.encode().ljust(100))
                cache.store(key, partial)
                os.utime(next(cache.directory.glob(f'{key}.*')), (1000 + age, 1000 + age))
                if key == 'used':
                    with cache.open('old') as entry:
                        self.assertEqual(entry.read().strip(), b'old')
            # Reading `old` made it newer than `used`.
            self.assertIsNone(cache.open('used'))
            self.assertEqual(sorted(path.name.partition('.')[0] for path in cache.directory.iterdir()), ['new', 'old'])
            self.assertEqual(cache.directory.stat().st_mode & 0o777, 0o700)
            self.assertEqual({path.stat().st_mode & 0o777 for path in cache.directory.iterdir()}, {0o600})

    def test_viewer_caches_complete_decodes_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root / 'run')
            stream = StringIO()
            write_report_data(stream, root / 'run', json_lines=True)
            entries = root / 'cache' / 'aiket' / 'decoded'
            raw, report, launch = capture_bytes('stop')
            files = {'patched.json': json.dumps(report).encode(), 'launch.json': json.dumps(launch).encode(),
                     'trace.bin': raw}
            with running_viewer(root / 'cache', root / 'run') as host:
                first = post(host, '/initial/0')
                self.assertEqual(first, (200, [['', launch_sizes([root / 'run'])[0][1]]], stream.getvalue().encode()))
                stored, = entries.iterdir()
                self.assertEqual(gzip.decompress(stored.read_bytes()), first[2])
                # Only a cached response can return this other entry of the same key.
                other = gzip.compress(b'cached')
                stored.rename(stored.with_name(f"{stored.name.partition('.')[0]}.{sha256(other).hexdigest()}.aiket.jsonl.gz")
                              ).write_bytes(other)
                self.assertEqual(post(host, '/initial/0')[2], b'cached')
                # Uploads use the same cache, whatever temporary folder they arrive in.
                uploads = [post(host, '/decode', upload_body(files)) for _ in range(2)]
                self.assertEqual(uploads[0], uploads[1])
                self.assertEqual(len(list(entries.iterdir())), 2)
                files['trace.bin'] = raw[:40]
                status, _, content = post(host, '/decode', upload_body(files))
                self.assertEqual(status, 200)
                self.assertIn('Trace buffer too short', json.loads(content.splitlines()[-1])[1])
                self.assertEqual(json.loads(content.splitlines()[-1])[0], 'error')
                files['launch.json'] = b'{}'
                self.assertEqual(post(host, '/decode', upload_body(files))[::2],
                                 (400, b'Raw trace decoding requires launch grid and block dimensions'))
                self.assertEqual(len(list(entries.iterdir())), 2)
            with running_viewer(root / 'unused', root / 'run', '--no-cache') as host:
                self.assertEqual(post(host, '/initial/0'), first)
            self.assertFalse((root / 'unused').exists())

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
                 workspace[workspace.index('function progressText('):workspace.index('function importTrace(')] +
                 workspace[workspace.index('function mismatch('):workspace.index('let editing,')] +
                 workspace[workspace.index('function indexWork('):workspace.index('ui.joinPasses.onclick')])
        subprocess.run(['node', '-e', logic + """
const assert = require('node:assert/strict'), fmt = String;
const wide = '18446744073709551615';
const events = [[5,2,99,wide],[6,1,100],[6,4,104],[9,2,109,0],[10,1,110],[10,4,111]];
const rows = JSON.stringify([{warp:3,events,intervals:[[0,1],[3,4]]}]);
const analysis = {visits:[{track:'a "],\\"async\\":" b',waits:[]}]};
const records = new Map([['a',packCTA(`{"rows":${rows},"async":null}`,[])],
                         ['c',packCTA(`{"rows":${rows},"async":${JSON.stringify(analysis)}}`,[])]]);
const reader = traceReader({records});
assert.equal(reader.block('a').async,null);
assert.deepEqual(reader.block('c').async,analysis);
assert.throws(() => packCTA('{"rows":[]}',[]),/Unknown CTA block layout/);
const passes = [['coarse',2],['fine',132]];
assert.equal(progressText({launches:passes,launch:1,done:57,events:9}),'2 of 2 launches · fine · 57 of 132 CTAs · 9 events');
assert.equal(progressText({launches:[['',132]],launch:0,done:0,events:0}),'0 of 132 CTAs');
assert.equal(progressText({launches:[],launch:0,done:7,events:1,read:.429}),'42% · 1 events');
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
