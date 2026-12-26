"""Exercise the launch tree in Node with the real style, segment and lookup code and a minimal page."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import unittest

VIEWS = Path(__file__).parents[2] / 'aiket' / 'views'

PAGE = """
const assert = require('node:assert/strict');
class Node {
  constructor() { Object.assign(this,{children:[],listeners:{},attributes:{},dataset:{},parts:{},hidden:false,scrollTop:0,
    clientWidth:1100,clientHeight:240,offsetWidth:200,offsetHeight:400,value:'',
    classList:{toggle() {},contains() { return false; }},style:{setProperty() {}}}); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(name,value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  toggleAttribute(name,on) { if (on) this.attributes[name] = ''; else delete this.attributes[name]; }
  addEventListener(type,handler) { this.listeners[type] = handler; }
  querySelector(name) { return this.parts[name] ??= new Node(); }
  querySelectorAll() { return []; }
  contains() { return false; }
  setPointerCapture() {}
  setCustomValidity(text) { this.problem = text; }
  reportValidity() {}
  focus() {}
  getBoundingClientRect() { return {left:0,top:0}; }
  getContext() { return paper; }
  get text() { return this.textContent ?? this.children.map(c => typeof c === 'string' ? c : c.text).join(' '); }
}
// Records the area that every fill style covers. Everything else is a no-op.
const painted = [], clips = [];
const paper = new Proxy({}, {get: (target,name) => name in target ? target[name] :
  name === 'measureText' ? text => ({width:6*text.length}) :
  name === 'createPattern' ? () => ({setTransform() {}}) :
  name === 'clip' ? path => { clips.push(path.rects); } : () => {}, set: (target,name,value) => { target[name] = value; return true; }});
class Path2D { rects = []; rect(...box) { this.rects.push(box); } }
class DOMMatrix { scale() { return this; } }
class ResizeObserver { observe() {} disconnect() {} }
const getComputedStyle = () => ({getPropertyValue:() => ''});
const document = {documentElement:{dataset:{}},createElement: () => new Node(), createDocumentFragment: () => new Node()};
const ui = new Proxy({}, {get: (page,id) => page[id] ??= new Node()});
ui.treeGPU.children = [new Node(),new Node(),new Node()];
const innerHeight = 900, left = 128, right = 16, topPad = 26, sampleTracks = [], workNames = {};
let spaceHeld = false, selection = null, currentCTA, rows = [], reader = null, frames = [];
const requestAnimationFrame = f => frames.push(f), cancelAnimationFrame = () => {};
const flush = () => { while (frames.length) frames.shift()(); };
const fmt = String, smName = sm => 'SM '+sm, durationText = ns => Math.round(ns)+' ns';
const button = (label,action) => Object.assign(new Node(),{textContent:label || undefined,onclick:action});
const plotSurface = () => paper, timeTicks = () => {};
const canvasPoint = event => ({x:event.offsetX,y:event.offsetY}), showTip = (event,text) => { ui.cycleTip.textContent = text; };
const clearSelection = () => { selection = null; };
const calls = [];
function openCTA(block) { currentCTA = block; calls.push(['cta',block.id]); }
function openOccurrence(block,warp,start,end) {
  const row = readRows(block)[warp];
  currentCTA = block;
  selection = {first:warp,last:warp,begin:row.events[start][0],end:row.events[end][0]};
  calls.push(['interval',block.id,warp,start,end]);
}
function showFinding(item) { calls.push(['finding',item.title]); if (item.event) openOccurrence(blocks.get(item.cta.join(',')),...item.event); }
"""

LAUNCH = """
// Two SMs, one CTA each, eight warps. A 1 ns compute step alternates with a 3 ns wait, then one long wait.
const events = w => [...Array.from({length:201},(_,i) => [100+(i >> 1)*4+i%2,1+i%2,2*(100+(i >> 1)*4+i%2)]),[1900+w,2,3800+2*w]];
const block = (id,sm,x) => ({id,sm,cta:[x,0,0],entry:50,exit:2000,ranges:[[100,1900]],partial:false,warps:8,events:1616});
const capture = {device:0,warps_per_cta:8,roles:{},site_kinds:{},phases:{},taskKey:null,
  blocks:[block('a',3,0),block('b',7,1)],sites:{1:['x','point','x'],2:['y','point','y']},
  tasks:{'1:2':{name:'step',annotated:true,kind:'math',work_kind:'compute'},'2:1':{name:'hold',annotated:true,kind:'sync',work_kind:'wait'}},
  site_trust:{1:[['measured',null],['measured',null]],2:[['bounded','late read'],['measured',null]]}};
const blocks = new Map(capture.blocks.map(b => [b.cta.join(','),b])), limit = 2000;
const mapRows = capture.blocks.map(b => ({sm:b.sm,blocks:[b]}));
const readRows = b => capture.blocks.includes(b) && Array.from({length:8},(_,warp) => ({warp,entry:50,exit:2000,intervals:[],events:events(warp)}));
const readRow = (b,warp) => readRows(b)[warp];
const labels = pane => pane.querySelector('.treeNames').children.map(line => line.text.trim());
const canvas = pane => pane.querySelector('canvas');
const click = (pane,x,y) => {
  for (const type of ['pointerdown','pointerup']) canvas(pane).listeners[type]({button:0,offsetX:x,offsetY:y,pointerId:1});
};
const press = (key,shiftKey = false) => { treeView.key({key,shiftKey,target:{closest: () => null}}); flush(); };
const finding = {kind:'long_wait',title:'Long wait',detail:'W5 waits.',check:'Check it.',observed_ns:1405,typical_ns:3,excess_ns:1402,
  range:[500,1905],sm:7,cta:[1,0,0],warps:[5],event:[5,200,201],grade:'bounded',reason:'late read'};
"""


def run(script: str) -> None:
    style = (VIEWS / 'style.html').read_text().split('<script>')[1].split('</script>')[0]
    tasks = (VIEWS / 'tasks.html').read_text().split('<script>')[1].split('</script>')[0]
    report = (VIEWS / 'report.html').read_text()
    tree = (VIEWS / 'hierarchy.html').read_text().split('<script>')[1].split('</script>')[0]
    segments = tasks[tasks.index('function taskSegments('):tasks.index('const taskSpan')]
    lookup = report[report.index('function timeIndex('):report.index('const spanIndices')]
    subprocess.run(['node', '-e', '\n'.join([
        PAGE, LAUNCH, 'const taskLabels = {};',
        style.replace("'use strict';", ''), segments, lookup,
        tree.replace("'use strict';", ''), script])], check=True)


@unittest.skipUnless(shutil.which('node'), 'Node required to exercise the launch tree')
class HierarchyTest(unittest.TestCase):
    def test_load_lists_collapsed_sms_and_explains_findings(self) -> None:
        run("""
drawHierarchy();
assert.deepEqual(labels(ui.treeViewport),['SM 3 CTA 0','SM 7 CTA 1']);
assert.deepEqual(labels(ui.treeFindings),['Findings','Not in this file']);
capture.findings = {version:1,items:[],skipped:[{kind:'compute_gap',title:'WGMMA gap',checked:false,reason:'Not checked: no async bindings.'}]};
drawHierarchy(true);
assert.deepEqual(labels(ui.treeFindings),['Findings','WGMMA gap']);
capture.findings.skipped.push({kind:'late_cta',title:'Late CTA',checked:true,reason:'Checked 2 CTAs.'});
drawHierarchy(true);
assert.deepEqual(labels(ui.treeFindings),['Findings','WGMMA gap','Late CTA']);
capture.findings.incomplete = '1 of 8 warps filled their buffer.';
drawHierarchy(true);
assert.deepEqual(labels(ui.treeFindings),['Findings','Incomplete records','WGMMA gap','Late CTA']);
capture.findings.incomplete = null;
capture.findings.items = [finding];
drawHierarchy(true);
assert.deepEqual(labels(ui.treeFindings),['Findings 1 ‹ ›','1 Long wait SM 7 · W5','No finding / not checked']);
assert.deepEqual(labels(ui.treeViewport),['SM 3 CTA 0','SM 7 1 CTA 1']);
assert.match(ui.treeGPU.children[0].text,/GPU 0 · 2 SMs/);
""")

    def test_the_largest_costs_fill_in_when_nothing_is_unusual(self) -> None:
        run("""
const cost = {...finding,kind:'largest',title:'hold',share:.62,count:1600,mean_ns:3,mean_cycles:6,event:[5,200,201]};
capture.findings = {version:1,items:[],largest:[cost,{...cost,title:'step',share:.0004}],incomplete:null,
  skipped:[{kind:'late_cta',title:'Late CTA',checked:true,reason:'Checked 2 CTAs.'}]};
const texts = [];
paper.fillText = text => texts.push(text);
drawHierarchy();
assert.deepEqual(labels(ui.treeFindings),['Findings  ‹ ›','1 hold SM 7 · W5','2 step SM 7 · W5','Late CTA']);
// A cost of every CTA is no reason to look at one SM.
assert.deepEqual(labels(ui.treeViewport),['SM 3 CTA 0','SM 7 CTA 1']);
assert.ok(texts.includes('No CTA or SM stands out. This code takes the most warp time. Each bar is its longest interval.'));
assert.ok(texts.includes('62% of warp time') && texts.includes('<0.1% of warp time'));
press('n');
assert.deepEqual([calls[0],treeView.save().visited],[['finding','hold'],0]);
// A note above the ranked rows must not shift which of them scrolls into view.
capture.findings.incomplete = '1 of 8 warps filled their buffer.';
drawHierarchy(true);
ui.treeFindings.clientHeight = 48;
press('N',true);
assert.equal(ui.treeFindings.scrollTop,3*24+24-48);
Object.assign(ui.treeFindings,{clientHeight:240,scrollTop:0});
capture.findings.incomplete = null;
capture.findings.items = [finding];
drawHierarchy(true);
assert.deepEqual(labels(ui.treeFindings),['Findings 1 ‹ ›','1 Long wait SM 7 · W5','Most warp time','No finding']);
""")

    def test_collapsed_rows_show_the_mix_of_work(self) -> None:
        run("""
const area = (color,top,bottom) => filled.filter(([style]) => style === color).flatMap(([,rects]) => rects)
  .filter(([,y]) => y >= top && y < bottom).reduce((sum,[,,w,h]) => sum+w*h,0);
const filled = [], color = kind => barStyle(kind).color, bar = 18*(1100-200-right);
paper.fill = path => { if (path) filled.push([paper.fillStyle,path.rects]); };
const theme = T(); // Without a page every color is empty. Give each kind its own.
for (const [i,[kind]] of WORK_KINDS.entries()) Object.assign(theme.kinds[kind],{color:'#00000'+(i+1)}), barStyle(kind).color = '#00000'+(i+1);
// Slices of 500 ns. All warps of the first CTA compute for 1 us. Then half of them wait, and the others recorded nothing.
capture.mix_ns = 500;
const row = (compute,wait) => compute+'A'+wait+'AAA';
capture.blocks[0].mix = [0,row('+','A').replaceAll('+','-').repeat(2)+row('A','f').repeat(2)];
Object.assign(capture.blocks[0],{entry:0});
drawHierarchy();
assert.ok(Math.abs(area(color('compute'),0,24)/bar-.5) < .01);
assert.ok(Math.abs(area(color('wait'),0,24)/bar-.25) < .01);
// The second CTA has no summary, as in an older file.
assert.equal(area(color('compute'),24,48),0);
canvas(ui.treeViewport).listeners.pointermove({offsetX:1000,offsetY:12});
assert.match(ui.cycleTip.textContent,/Warp time 1500 ns – 2000 ns: 51% no probes, 49% wait/);
""")

    def test_many_ctas_at_once_share_one_stack(self) -> None:
        run("""
// Eight CTAs at once on SM 3. Four of them exit halfway.
const filled = [], bar = 18*(1100-200-right);
paper.fill = path => { if (path) filled.push(path.rects); };
capture.mix_ns = 100;
capture.blocks.splice(0,2,...Array.from({length:8},(_,i) => ({...block('c'+i,3,i),entry:0,exit:i < 4 ? 1000 : 2000,
  mix:[0,'-AAAAA'.repeat(i < 4 ? 10 : 20)]})));
mapRows.splice(0,2,{sm:3,blocks:capture.blocks});
drawHierarchy();
const covered = filled.flat().reduce((sum,[,,w,h]) => sum+w*h,0);
assert.ok(Math.abs(covered/bar-.75) < .01,covered/bar);
""")

    def test_selecting_an_interval_never_moves_the_tree(self) -> None:
        run("""
drawHierarchy();
const names = () => ui.treeViewport.querySelector('.treeNames').children.map(line => line.children[0]);
names()[1].onclick();
assert.deepEqual(labels(ui.treeViewport),['SM 3 CTA 0','SM 7 CTA 1','CTA (1,0,0) 1950 ns','WG0 · W0–W3','WG1 · W4–W7']);
press('w');
const place = () => { const {start,end,open,scroll} = treeView.save(); return {start,end,open,scroll}; };
ui.treeViewport.scrollTop = 0;
const before = place();
click(ui.treeViewport,700,4*24+12);
assert.deepEqual(calls,[['interval','b',4,200,201]]);
assert.deepEqual(place(),before);
click(ui.treeViewport,700,12);
assert.deepEqual([calls[1],treeView.save().matched],[['cta','a'],'sm:3']);
assert.deepEqual(place(),before);
names()[4].onclick();
assert.equal(labels(ui.treeViewport).length,9);
assert.deepEqual(place().scroll,0);
""")

    def test_finding_navigation_opens_its_track_with_context(self) -> None:
        run("""
capture.findings = {version:1,items:[finding,{...finding,kind:'uneven_sm',title:'Idle SM',sm:3,cta:[0,0,0],event:null}],skipped:[]};
drawHierarchy();
press('n');
assert.deepEqual(calls.map(c => c[0]),['finding','interval']);
let {start,end,range,open,visited} = treeView.save();
assert.deepEqual(range,finding.range);
assert.ok(start < 500 && end > 1905 && open.includes(7) && open.includes('b:wg1') && visited === 0);
assert.ok(labels(ui.treeViewport).some(text => text.startsWith('W5')));
press('n');
assert.equal(treeView.save().visited,1);
press('N',true);
assert.equal(treeView.save().visited,0);
const saved = JSON.parse(JSON.stringify(treeView.save()));
drawHierarchy(true,saved);
assert.deepEqual(JSON.parse(JSON.stringify(treeView.save())),saved);
press('Escape');
assert.equal(treeView.save().range,null);
""")

    def test_reveal_and_search_move_the_window_but_a_gpu_line_does_not(self) -> None:
        run("""
drawHierarchy();
treeView.reveal(capture.blocks[1],{warp:6,range:[600,700]});
let {start,end,matched} = treeView.save();
assert.equal(matched,'b:6');
assert.ok(start <= 600 && end >= 700 && end-start < 200);
ui.treeSMs.listeners.pointerdown({button:0,offsetX:700,offsetY:5,pointerId:1});
ui.treeSMs.listeners.pointerup({button:0,offsetX:700,offsetY:5,pointerId:1});
assert.deepEqual([treeView.save().matched,treeView.save().start,treeView.save().end],['sm:3',start,end]);
ui.treeFind.value = 'CTA 9';
ui.treeSearch.listeners.submit({preventDefault() {}});
assert.match(ui.treeFind.problem,/not found/);
""")

    def test_short_intervals_stack_the_exact_share_of_each_kind_and_grade(self) -> None:
        run("""
drawHierarchy();
clips.length = 0;
treeView.reveal(capture.blocks[0],{warp:0});
// 1 ns of measured compute and 3 ns of bounded wait per period, whatever the zoom hides.
const area = rects => rects.reduce((sum,[,,w,h]) => sum+w*h,0);
const [compute,wait] = [clips[0],clips[1]].map(area);
assert.ok(Math.abs(wait/compute-3) < .05,wait/compute);
""")


if __name__ == '__main__':
    unittest.main()
