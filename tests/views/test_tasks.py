"""Adjacent warp windows and independent profiling passes in offline reports."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from aiket.analysis.work_kind import WorkKinds
from aiket.views.report import export_report, task_windows
from tests.fixtures.capture import cli, report_json, warp_slab


def save_work_queue(folder: Path, tiles: tuple[int, int], *, detailed: bool) -> None:
    folder.mkdir()
    # Each CTA claims a tile. The second layout changes both site numbers and spacing.
    first, last = (1, 3) if detailed else (5, 4)
    sites = [dict(site_id=first, original_pc=16, name='tile', phase='mark', has_payload=True),
             dict(site_id=last, original_pc=64, name='done', phase='mark')]
    if detailed:
        sites.append(dict(site_id=2, original_pc=48, name='scale', phase='mark'))
    instructions = {16: 'MUFU.EX2 R0, R1', 32: 'FADD R3, R0, R1', 48: 'FMUL R1, R2, R3', 64: 'EXIT'}
    report = dict(kernel='queue', original_kernel_sha256='same-image', sites=sites, capacity_per_warp=8,
                  warp_slab_bytes=96, warp_header_bytes=32, warp_record_bytes=8, overflow_mode='stop',
                  sass=dict(version=1, instructions=instructions))
    (folder / 'patched.json').write_text(json.dumps(report))
    (folder / 'launch.json').write_text(json.dumps(dict(grid=[2, 1, 1], block=[32, 1, 1], rank=0)))
    with (folder / 'trace.bin').open('wb') as output:
        for cta, tile in enumerate(tiles):
            start = 1000 + 100 * cta
            records = [(first, start+10, tile)]
            if detailed:
                records.append((2, start+22, 0))
            records.append((last, start+(55 if detailed else 39), 0))
            output.write(warp_slab(8, 3+cta, (start, start), (start+80, start+80), records))


class TaskWindowTests(unittest.TestCase):
    def test_only_straight_line_sass_has_static_counts(self) -> None:
        report = dict(sites=[dict(site_id=i, original_pc=16*i) for i in (1, 3, 5)])
        table = dict(version=1, instructions={16: '@P0 MUFU.EX2 R2, R1', 32: 'FMUL R3, R2, R4',
                                              48: 'BRA 0x80', 64: 'MUFU.EX2 R2, R3', 80: 'NOP'})
        windows = task_windows(report, table, {(1, 3), (3, 5), (5, 1), (1, 1)}, {})
        self.assertEqual(windows['1:3'], dict(kind='sfu', name='EX2 + math', annotated=False, work_kind='compute',
                                               linear=True, counts={'MUFU.EX2': 1, 'FMUL': 1}, guarded=1))
        # This table has no encodings, so the target of the branch is not recorded.
        self.assertEqual(windows['3:5']['work_kind'], 'unknown')
        self.assertEqual([windows[k]['kind'] for k in ['3:5', '5:1', '1:1']], ['control', 'control', 'unknown'])
        self.assertEqual(windows['3:5']['counts'], {})
        unsupported = dict(version=1, instructions={16: 'UNKNOWN R2', 32: 'NOP', 48: 'NOP'})
        window = task_windows(report, unsupported, {(1, 3)}, {})['1:3']
        self.assertEqual((window['kind'], window['work_kind']), ('unknown', 'unknown'))

    def test_a_branching_region_is_named_after_its_kind_of_work(self) -> None:
        # Two bars with one name and two colors would contradict each other.
        report = dict(sites=[dict(site_id=1, original_pc=16), dict(site_id=2, original_pc=48)])
        table = dict(version=1, instructions={16: 'SYNCS.PHASECHK.TRYWAIT.ACQUIRE gsb0, R2, R3', 32: 'BRA 0x10', 48: 'NOP'})
        for kind, name in (('compute', 'Compute'), ('wait', 'Wait'), ('unknown', 'Between probes')):
            with patch.object(WorkKinds, 'adjacent', return_value=kind):
                windows = task_windows(report, table, {(1, 2), (2, 1)}, {})
            self.assertEqual([windows[key]['name'] for key in ('1:2', '2:1')], [name, name + ' across loop'])

    def test_kinds_and_grades_reach_both_sides_of_a_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('base', 'candidate'):
                save_work_queue(root/name, (80, 90), detailed=True)
                path = root/name/'patched.json'
                report = json.loads(path.read_text())
                # The names suggest a wait. The code between the sites is math.
                report['sites'] = [dict(site_id=1, original_pc=16, name='tma_wait', phase='start', has_payload=True),
                                   dict(site_id=2, original_pc=48, name='scale', phase='mark'),
                                   dict(site_id=3, original_pc=64, name='tma_wait', phase='end')]
                path.write_text(json.dumps(report))
            page = root/'report.html'
            cli('report', root/'base', '--compare', root/'candidate', '--task', 'Barrier wait=0x10-0x30', '-o', page)
            for block in ('capture-data', 'compare-data'):
                with self.subTest(block=block):
                    launch, = json.loads(report_json(page.read_text(), block))
                    self.assertEqual({key: task['work_kind'] for key, task in launch['tasks'].items()},
                                     {'1:2': 'compute', '2:3': 'compute'})
                    self.assertEqual(launch['phase_kinds'], {'tma_wait': 'compute'})
                    self.assertEqual(set(launch['site_trust']), {'1', '2', '3'})
                    (opens, reason), closes = launch['site_trust']['1']
                    self.assertEqual((opens, closes), ('unknown', [opens, reason]))
                    self.assertIn('No barrier audit', reason)
            self.assertEqual(launch['tasks']['1:2']['kind'], 'sfu')

    def test_pass_local_sites_and_cross_cta_work_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_work_queue(root/'detail', (80, 90), detailed=True)
            save_work_queue(root/'sparse', (90, 80), detailed=False)
            output = root/'report.html'
            roles = root/'plan.json'
            roles.write_text(json.dumps({'roles': {'0': 'Dispatch'}}))
            cli('report', root/'detail', '--pass', root/'sparse', '--task-key', 'tile',
                '--async-plan', roles, '--task', 'Rescale=0x30-0x40', '-o', output)
            page = output.read_text()
            detail, sparse = json.loads(report_json(page, 'capture-data'))
            self.assertEqual((detail['rankIndex'], sparse['rankIndex']), (0, 0))
            self.assertEqual(detail['roles'], {'0': 'Dispatch'})
            self.assertEqual(detail['roles'], sparse['roles'])
            self.assertEqual([run['taskKey']['index']['0/80'] for run in (detail, sparse)], [[0, 0, 3], [1, 0, 2]])
            self.assertEqual(detail['tasks']['2:3']['name'], 'Rescale')
            self.assertEqual(sparse['tasks']['5:4']['name'], 'EX2 + math')
            self.assertEqual(json.loads(report_json(page, sparse['codeId']))['sites']['5']['name'], 'tile')
            self.assertIn('id="hierarchy"', page)
            self.assertIn('id="passTracks"', page)

    def test_ambiguous_keys_unseen_tasks_and_incompatible_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_work_queue(root/'run', (12, 12), detailed=False)
            output = root/'report.html'
            with self.assertWarnsRegex(UserWarning, 'No adjacent recorded probes'):
                export_report(root/'run', output, task_keys=['tile'], tasks=['Rescale=0x30-0x40'])
            launch = json.loads(report_json(output.read_text(), 'capture-data'))[0]
            self.assertIsNone(launch['taskKey']['index']['0/12'])
            with self.assertRaisesRegex(ValueError, 'payload'):
                export_report(root/'run', output, task_keys=['done'])
            save_work_queue(root/'other', (90, 80), detailed=True)
            path = root/'other'/'patched.json'
            path.write_text(json.dumps(dict(json.loads(path.read_text()), original_kernel_sha256='other-image')))
            with self.assertRaisesRegex(ValueError, 'different original_kernel'):
                export_report(root/'run', output, passes=[root/'other'])

    def test_explicit_epilogue_keeps_the_exit_event_out_of_task_matching(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_work_queue(root/'run', (80, 90), detailed=True)
            names = root/'names.json'
            names.write_text(json.dumps({'80': 'FC2 </script>'}))
            page = root/'tasks.html'
            cli('report', root/'run', '--task-key', 'tile', '--task-end', '0x40',
                '--task-names', names, '-o', page)
            html = page.read_text()
            capture = json.loads(report_json(html, 'capture-data'))[0]
            self.assertEqual(capture['taskKey']['index']['0/80'], [0, 0, 2])
            self.assertEqual(capture['taskKey']['ends'], {'3': 64})
            self.assertEqual(json.loads(report_json(html, 'task-names'))['80'], 'FC2 </script>')
            self.assertEqual(len(json.loads(report_json(html, 'cta-0-0'))['rows'][0]['events']), 3)
            with self.assertRaisesRegex(ValueError, 'No recorded site'):
                export_report(root/'run', page, task_keys=['tile'], task_ends=[0x90])

    def test_skipped_start_points_to_the_actual_end_event(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_work_queue(root/'run', (80, 90), detailed=True)
            path = root/'run'/'patched.json'
            report = json.loads(path.read_text())
            report['sites'][1]['phase'] = 'end'
            path.write_text(json.dumps(report))
            page = root/'unpaired.html'
            export_report(root/'run', page)
            html = page.read_text()
            capture = json.loads(report_json(html, 'capture-data'))[0]
            block = capture['blocks'][0]
            warp = json.loads(report_json(html, block['id']))['rows'][0]
            self.assertEqual(warp['intervals'], [])
            self.assertEqual(block['unpaired'], [[0, 2, warp['events'][2][0]]])

    @unittest.skipUnless(shutil.which('node'), 'Node required for report interaction logic')
    def test_disjoint_costs_and_alignment_refusal(self) -> None:
        fragment = (Path(__file__).parents[2]/'aiket/views/tasks.html').read_text()
        script = fragment.split('<script>')[1].split('</script>')[0]
        subprocess.run(['node', '-e', script + """
const assert = require('node:assert/strict');
const launch = {image:'A', pcs:{1:16,2:32,3:48,4:64}, site_kinds:{},
  sites:{1:['outer','start','outer'],2:['inner','start','inner'],3:['inner','end'],4:['outer','end']},
  tasks:{'1:2':{kind:'other'},'2:3':{kind:'math'},'3:4':{kind:'other'}}};
const row = {events:[[10,1,5,10],[15,2,12],[17,3,18],[28,4,35]], intervals:[[0,3],[1,2]]};
assert.deepEqual(taskSegments(row,launch).map(t => [t.name,t.cycles]),[['outer',7],['inner',6],['outer',17]]);
const base = {launch,row,block:{sm:0}};
const peer = {launch:{...launch,pcs:{1:16,4:64}},row:{events:[row.events[0],row.events[3]]},block:{sm:3}};
assert.equal(sharedAnchors([base,peer],base).length,2);
assert.equal(peer.reason,'');
peer.row.events[0] = [10,1,15,11];
sharedAnchors([base,peer],base);
assert.match(peer.reason,/payload/);
peer.row.events.push(row.events[3]);
sharedAnchors([base,peer],base);
assert.match(peer.reason,/path/);
peer.block.partial = true;
sharedAnchors([base,peer],base);
assert.match(peer.reason,/Incomplete/);
"""], check=True)

    @unittest.skipUnless(shutil.which('node'), 'Node required for pass projection')
    def test_projection_follows_work_to_another_cta_without_retiming_the_source(self) -> None:
        fragment = (Path(__file__).parents[2]/'aiket/views/tasks.html').read_text()
        style = (Path(__file__).parents[2]/'aiket/views/style.html').read_text()
        script = ''.join(part.split('<script>')[1].split('</script>')[0] for part in (style,fragment))
        subprocess.run(['node', '-e', script + """
const assert = require('node:assert/strict');
const ui = {capture:{value:'0'}}, workNames = {23:'FC1'};
const capture = {rankIndex:0,image:'same',passName:'sparse',blocks:[{sm:7,cta:[0,0,0]}],
  pcs:{1:16,3:48},sites:{1:['job','mark'],3:['end','mark']},tasks:{'1:3':{name:'region',kind:'math'}},
  taskKey:{sites:{1:'job'},ends:{},index:{'4/23':[0,0,2]}}};
const peer = {...capture,passName:'fine',blocks:[{sm:3},{sm:9,id:'other',cta:[1,0,0]}],
  taskKey:{sites:{7:'job',10:'producer'},ends:{},index:{'4/23':[1,1,4]}},pcs:{7:16,8:32,9:48},
  sites:{7:['job','mark'],8:['extra','mark'],9:['end','mark']},
  tasks:{'9:7':{kind:'control'},'7:8':{kind:'sfu',name:'exp',work_kind:'compute'},
    '8:9':{kind:'math',name:'scale',work_kind:'move'}},
  site_trust:{7:[['measured',null],['measured',null]],8:[['unknown','Shared PC'],['measured',null]],
    9:[['measured',null],['measured',null]]}};
const captures = [capture,peer];
const row = {warp:4,events:[[2,1,10,23],[12,3,30]],intervals:[]};
row.tasks = taskSegments(row);
function readRow(block,warp) {
  assert.equal(block.id,'other');
  assert.equal(warp,4);
  return {warp:4,events:[[10,9,301],[85,7,402,23],[87,8,410],[95,9,434]],intervals:[]};
}
const parts = refineTasks(row,new Map()).get(0);
assert.deepEqual(parts.map(p=>[p.begin,p.end,p.task.cycles]),[[0,.25,8],[.25,1,24]]);
assert.deepEqual(parts[0].cta,[1,0,0]);
// A projected position is an estimate even when the source pass measured the interval.
assert.deepEqual(parts.map(p=>[p.kind,p.grade]),[['compute','bounded'],['move','unknown']]);
assert.equal(parts[0].task.work,'job 23 · FC1');
assert.equal(row.tasks[0].cycles,20);
peer.taskKey.index['4/23'] = null;
assert.equal(refineTasks(row,new Map()).size,0);
"""], check=True)
