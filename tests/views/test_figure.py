"""The exported figure is laid out from the capture and says how far it can be trusted."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from xml.etree import ElementTree

SVG = '{http://www.w3.org/2000/svg}'
SCRIPT = (Path(__file__).parents[2] / 'aiket' / 'views' / 'figure.html').read_text().split('<script>')[1].split('</script>')[0]
# Every character is as wide as half its font size.
PRELUDE = """
const assert = require('node:assert/strict');
const pen = {font:'',measureText(text) { return {width:text.length*parseFloat(this.font.match(/([\\d.]+)px/)[1])/2}; }};
const document = {createElement:() => ({getContext:() => pen})};
const WORK_KINDS = [['compute','Compute'],['move','Data movement'],['wait','Wait / sync'],['other','Other']];
const GRADES = [['measured','Measured'],['bounded','Bounded'],['unknown','Attribution unknown']];
const taskLabels = {}, workKind = task => task.kind, smName = sm => 'SM '+sm, formatPhaseLabel = name => ({short:name});
const intervalGrade = (row,start) => ({grade:row.tasks[start].grade});
const escapeHtml = text => text.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const theme = {panel:'#ffffff',lane:'#f1f5f9',fg:'#0f172a',muted:'#475569',border:'#cbd5e1',
  kinds:{compute:'#2563eb',move:'#0d9488',wait:'#d97706',other:'#475569'}};
// Consecutive tasks given as [name, kind, grade, length in ns].
const warpRow = (warp, parts, entry = 0) => {
  let at = entry;
  const tasks = parts.map(([name,kind,grade,ns],i) => ({name,kind,grade,startOrder:i,endOrder:i+1,begin:at,end:at += ns,info:{annotated:true}}));
  return {warp,entry,exit:at,intervals:[],events:[[entry],...tasks.map(task => [task.end])],tasks};
};
"""


@unittest.skipUnless(shutil.which('node'), 'Node required to exercise the figure export')
class FigureTests(unittest.TestCase):
    def run_figure(self, script: str) -> str:
        return subprocess.run(['node', '-e', PRELUDE + SCRIPT + script], check=True, text=True, capture_output=True).stdout

    def test_one_representative_per_warpgroup_and_role(self) -> None:
        self.run_figure("""
const rows = Array.from({length:12},(_,warp) => warpRow(warp,warp === 4 ? [] : [['a','compute','measured',9]]));
const launch = {warps_per_cta:12,roles:{}};
assert.deepEqual(representativeWarps(launch,rows),[0,5,8]);
assert.deepEqual(representativeWarps(launch,rows,[10]),[0,5,10]);
assert.deepEqual(representativeWarps({warps_per_cta:12,roles:{0:'A',1:'A',2:'B',3:'C'}},rows),[0,2,3,5,8]);
assert.deepEqual(representativeWarps({warps_per_cta:3,roles:{}},rows.slice(0,3)),[0,1,2]);
""")

    def test_narrow_intervals_merge_into_their_main_kind_without_losing_time(self) -> None:
        self.run_figure("""
const narrow = Array.from({length:200},(_,i) => i%2 ? ['load','move','measured',1] : ['mma','compute','measured',3]);
const row = warpRow(0,[['wait','wait','unknown',100],...narrow,['wait','wait','measured',100]]);
const blocks = figureBlocks(row,{},0,600,1/10);
assert.deepEqual(blocks.map(({from,to,kind,grade,merged}) => [from,to,kind,grade,merged]),
  [[0,100,'wait','unknown',0],[100,500,'compute','measured',200],[500,600,'wait','measured',0]]);
// The same data drawn wider keeps every interval.
assert.equal(figureBlocks(row,{},0,600,1).length,202);
assert.deepEqual(figureBlocks(row,{},50,120,1)[0],{from:50,to:100,kind:'wait',grade:'unknown',fine:false,merged:0});
""")

    def test_repeated_visits_share_a_name_only_when_they_fill_the_span(self) -> None:
        self.run_figure("""
const names = row => figureNames(row,{},0,row.exit,.01).filter(item => item.count > 1).map(({name,count}) => [name,count]);
assert.deepEqual(names(warpRow(0,Array.from({length:30},() => ['load','move','measured',10]))),[['load',30]]);
assert.deepEqual(names(warpRow(0,Array.from({length:30},(_,i) => i%2 ? ['load','move','measured',10] : ['mma','compute','measured',10]))),[]);
""")

    def test_ticks_cover_the_window_with_round_steps(self) -> None:
        self.run_figure("""
assert.deepEqual(figureTicks(211.4,224.1,6),{ticks:[215,220],digits:0});
assert.deepEqual(figureTicks(0,1,4).ticks.map(tick => tick.toFixed(1)),["0.0","0.5","1.0"]);
""")

    def draw(self, size: str, mark: bool = True) -> tuple[ElementTree.Element, float, float]:
        output = self.run_figure("""
const rows = [warpRow(0,[['copy <b>','move','bounded',4000],['wait','wait','measured',4000]]),
  warpRow(4,[['mainloop','compute','measured',6000],['tail','compute','unknown',2000]])];
const block = {sm:3,cta:[1,0,0],entry:0,exit:8000}, launch = {title:'A & B',arch:90,warps_per_cta:8,roles:{},
  blocks:[block,{sm:5,cta:[2,0,0],entry:0,exit:9000}],fidelity:{status:'caution',issues:['One clock was calibrated']}};
const spec = {launch,block,rows,recorded:[0,4,5],represents:true,size:SIZE,begin:0,end:8000,overview:true,zero:false,
  title:'A & B',theme,mark:MARK && {name:'Long wait',begin:4000,end:8000,ns:4000,warps:[0]}};
const evidence = figureCaption(spec,drawFigure({...spec,caption:'',evidence:''}));
const {width,height,svg} = drawFigure({...spec,evidence,caption:evidence});
console.log(JSON.stringify({width,height,svg}));
""".replace('SIZE', json.dumps(size)).replace('MARK', json.dumps(mark)))
        drawing = json.loads(output)
        for unsupported in ('var(', 'color-mix', 'rgba', 'class=', 'style=', '<pattern', 'NaN', 'undefined'):
            self.assertNotIn(unsupported, drawing['svg'])
        return ElementTree.fromstring(drawing['svg']), drawing['width'], drawing['height']

    def test_svg_is_real_text_and_shapes_with_a_legend_of_what_it_shows(self) -> None:
        root, _, _ = self.draw('double')
        texts = [''.join(node.itertext()) for node in root.iter(SVG + 'text')]
        self.assertIn('A & B', texts)
        self.assertEqual([texts.count(name) for name in ('Compute', 'Data movement', 'Wait / sync', 'Bounded', 'Attribution unknown', 'Other')],
                         [1, 1, 1, 1, 1, 0])
        for text in ('WG0', 'W0', 'WG1', 'W4', 'copy <b>  4 µs', 'mainloop  6 µs', 'Long wait  4 µs', '2 SMs', 'SM 3',
                     'Time after launch start (µs)'):
            self.assertIn(text, texts)
        description = root.findtext(SVG + 'desc') or ''
        for text in ('A & B on SM90, SM 3, CTA (1, 0, 0), 0–8 µs', 'Each row is one representative warp', 'Hatched time is a bound',
                     'Dashed time cannot be attributed', 'Capture trust: caution. One clock was calibrated.'):
            self.assertIn(text, description)
        self.assertEqual(root.get('width'), '7in')

    def test_capture_without_probes_shows_lifetimes_and_claims_no_kind(self) -> None:
        svg = self.run_figure("""
const block = {sm:0,cta:[0,0,0],entry:0,exit:900}, rows = [0,1].map(warp => ({...warpRow(warp,[]),exit:800,events:[]}));
const launch = {title:'bare',arch:null,warps_per_cta:2,roles:{},blocks:[block],fidelity:{status:'ok',issues:[]}};
const spec = {launch,block,rows,recorded:[0,1],size:'single',begin:0,end:900,overview:false,title:'',theme,mark:null,caption:'',evidence:''};
console.log(drawFigure({...spec,evidence:figureCaption(spec,drawFigure(spec))}).svg);
""")
        root = ElementTree.fromstring(svg)
        texts = [''.join(node.itertext()) for node in root.iter(SVG + 'text')]
        self.assertIn('Warp lifetime', texts)
        self.assertNotIn('No probe', texts)
        self.assertIn('bare on an unrecorded GPU architecture', root.findtext(SVG + 'desc') or '')
        self.assertIn('Bars are warp lifetimes. No probe recorded the work inside them.', root.findtext(SVG + 'desc') or '')

    def test_every_shape_stays_inside_each_size(self) -> None:
        for size, page_width, page_height in (('single', 240, None), ('double', 504, None), ('slide', 960, 540)):
            for mark in (True, False):
                with self.subTest(size=size, mark=mark):
                    root, width, height = self.draw(size, mark)
                    self.assertEqual((width, height), (page_width, page_height or height))
                    for node in root.iter(SVG + 'rect'):
                        x, y, w, h = (float(node.get(key, '0')) for key in ('x', 'y', 'width', 'height'))
                        self.assertGreaterEqual(min(x, y, w, h), 0)
                        self.assertLessEqual(x + w, width + .01)
                        self.assertLessEqual(y + h, height + .01)
                    for node in root.iter(SVG + 'text'):
                        self.assertLessEqual(float(node.get('y', '0')), height)


if __name__ == '__main__':
    unittest.main()
