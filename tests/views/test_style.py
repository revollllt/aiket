"""The shared visual language: color is the kind of work and texture is the evidence grade."""
from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from itertools import combinations
from pathlib import Path

VIEWS = Path(__file__).parents[2] / 'aiket' / 'views'
KINDS = ('compute', 'move', 'wait', 'control', 'other', 'unknown')
# Machado, Oliveira and Fernandes 2009, severity 1.0, on linear RGB.
VISION = {
    'normal': ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    'protan': ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
    'deutan': ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
}


def linear(color: str) -> tuple[float, ...]:
    values = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in values)


def contrast(first: str, second: str) -> float:
    high, low = sorted((sum(w * v for w, v in zip((0.2126, 0.7152, 0.0722), linear(color)))
                        for color in (first, second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def oklab(color: str, vision: str) -> tuple[float, float, float]:
    r, g, b = (min(1.0, max(0.0, sum(w * v for w, v in zip(row, linear(color))))) for row in VISION[vision])
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def distance(first: str, second: str, vision: str) -> float:
    return 100 * sum((a - b) ** 2 for a, b in zip(oklab(first, vision), oklab(second, vision))) ** 0.5


class StyleTests(unittest.TestCase):
    def test_kinds_stay_distinct_in_both_themes_and_for_color_blind_readers(self) -> None:
        light, dark = re.findall(r':root(?:\[[^]]+\])? \{(.*?)\n    \}', (VIEWS / 'report.html').read_text(), re.S)[:2]
        for block in (light, dark):
            theme = dict(re.findall(r'--([\w-]+): (#[0-9a-f]{6});', block))
            for kind in KINDS:
                color = theme['kind-' + kind]
                self.assertGreaterEqual(contrast(color, theme[f'kind-{kind}-ink']), 4.5, kind)
                self.assertGreaterEqual(contrast(color, theme['lane-bg']), 2 if kind == 'unknown' else 3, kind)
                for status in ('success', 'warning', 'error'):
                    self.assertGreaterEqual(distance(color, theme[status], 'normal'), 10, (kind, status))
            for first, second in combinations(KINDS, 2):
                for vision in VISION:
                    self.assertGreaterEqual(distance(theme['kind-' + first], theme['kind-' + second], vision),
                                            13 if vision == 'normal' else 8, (first, second, vision))

    @unittest.skipUnless(shutil.which('node'), 'Node required for the shared browser functions')
    def test_color_follows_the_kind_and_texture_follows_the_grade(self) -> None:
        script = (VIEWS / 'style.html').read_text().split('<script>')[1].split('</script>')[0]
        subprocess.run(['node', '-e', script + """
const assert = require('node:assert/strict');
const launch = {phase_kinds:{load_tma:'compute'}, site_trust:{
  1:[['measured',null],['bounded','Late clock']], 2:[['unknown','Shared PC'],['measured',null]]}};
// A name that sounds like a transfer has no say.
assert.equal(workKind('load_tma',launch),'compute');
assert.equal(workKind('wait_0',launch),'unknown');
assert.equal(workKind('load_tma',{}),'unknown');
assert.equal(workKind({phase:'',info:{work_kind:'wait'}},launch),'wait');
// A wait inside a compute range is still a wait.
assert.equal(workKind({phase:'load_tma',info:{work_kind:'wait'}},launch),'wait');
const row = {events:[[0,1],[5,2],[9,1]]};
assert.deepEqual(intervalGrade(row,0,1,launch),{grade:'measured',reason:null});
assert.deepEqual(intervalGrade(row,0,2,launch),{grade:'bounded',reason:'Late clock'});
assert.deepEqual(intervalGrade(row,1,2,launch),{grade:'unknown',reason:'Shared PC'});
assert.equal(intervalGrade({...row,overflow:true},0,1,launch).grade,'unknown');
assert.equal(intervalGrade(row,0,1,{}).grade,null);
for (const [kind] of WORK_KINDS) for (const grade of [null,'measured','bounded','unknown'])
  assert.equal(barStyle(kind,grade).color,barStyle(kind).color);
assert.equal(new Set(WORK_KINDS.map(([kind]) => barStyle(kind).color)).size,6);
assert.equal(barStyle('wait','bounded'),barStyle('wait','bounded'));
// Every grade keeps its own fill down to a bar two pixels wide.
for (const width of [2,40]) {
  const fills = [], tone = (shade,name) => name;
  barTile = tone;
  const ctx = {setLineDash(){}, strokeRect(){}, fillRect(x,y,w){ fills.push([this.fillStyle,w]); }};
  for (const grade of ['measured','bounded','unknown']) drawSemanticBar(ctx,0,0,width,19,barStyle('move',grade));
  assert.equal(new Set(fills.map(([fill]) => fill)).size,3);
  assert.deepEqual(fills.map(([,w]) => w),width === 2 ? [2,2,2] : [39,39,39]);
}
const node = () => ({style:{}, dataset:{}, children:[], replaceChildren(){ this.children = []; },
  append(...items){ this.children.push(...items); }});
globalThis.document = {createElement:node};
const text = item => item.textContent ?? item.children[1], legend = node();
drawWorkLegend(legend,['wait','compute'],['unknown','measured']);
assert.deepEqual(legend.children.map(text),['Compute','Wait / sync','Measured','Attribution unknown']);
drawWorkLegend(legend,new Set(['move']),new Set([null]));
assert.deepEqual(legend.children.map(text),['Data movement','Not graded']);
"""], check=True)


if __name__ == '__main__':
    unittest.main()
