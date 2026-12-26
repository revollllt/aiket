from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path

from aiket.views.report import viewer_page

VIEWS = Path(__file__).parents[2] / 'aiket' / 'views'


class Elements(HTMLParser):
    """Attributes of every element, in document order. Scripts and styles hold no elements."""

    def __init__(self, page: str) -> None:
        super().__init__()
        self.items: list[tuple[str, dict[str, str | None]]] = []
        self.feed(page)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.items.append((tag, dict(attrs)))


class LayoutTests(unittest.TestCase):
    def test_details_tabs_replace_the_old_pages(self) -> None:
        for interactive in (False, True):
            page = viewer_page(interactive=interactive)
            items = Elements(page).items
            ids = [attributes['id'] for _, attributes in items if 'id' in attributes]
            self.assertEqual(len(ids), len(set(ids)))
            tabs = [attributes for _, attributes in items if attributes.get('role') == 'tab']
            self.assertEqual([tab['id'] for tab in tabs],
                             ['clocksTab', 'sassTab', 'depsTab', 'ctaTab', 'mapTab', 'ctasTab', 'phasesTab'])
            for tab in tabs:
                self.assertIn(tab['aria-controls'], ids)
            # `ui` maps ids to elements, so a removed id would only fail when its code runs.
            scripts = ''.join(re.findall(r'<script>(.*?)</script>', page, re.S))
            # Only the local viewer has trace tabs, and their Compare button is checked before use.
            optional = set() if interactive else {'compareBtn'}
            self.assertLessEqual(set(re.findall(r'\bui\.([A-Za-z]\w*)', scripts)) - set(ids), optional)
            for removed in ('Save PNG', 'presenting', 'scrollIntoView', 'window.scrollTo'):
                self.assertNotIn(removed, page)

    def test_trace_values_cannot_become_markup_in_the_hover_text(self) -> None:
        # A prepared trace can hold a string where a number belongs.
        html = (VIEWS / 'report.html').read_text()
        hover = html[html.index('ui.plot.onpointermove ='):html.index('ui.plot.onpointerdown =')]
        values = re.findall(r'\$\{([^}]*)\}', hover)
        self.assertIn('escapeHtml(ev.payload)', values)
        self.assertEqual([value for value in values if not re.match(r'(escapeHtml|fmt|durationText)\(', value)], ['row.warp', 'hit'])

    @unittest.skipUnless(shutil.which('node'), 'Node required for the details panel')
    def test_selection_keeps_every_tab_that_can_show_it(self) -> None:
        html = (VIEWS / 'report.html').read_text()
        script = html[html.index('const detailTabs = {'):html.index('// A capture tab needs one loaded CTA.')]
        subprocess.run(['node', '-e', """
const assert = require('node:assert/strict');
const node = () => ({style:{},attributes:{},setAttribute(name,value) { this.attributes[name] = value; },
  after(){},before(){},classList:{contains:() => collapsed}});
let collapsed = false, drawn = 0;
const ui = new Proxy({},{get:(all,id) => all[id] ??= node()});
const drawDetails = () => drawn++, collapseDetails = value => { collapsed = value; };
""" + script + """
for (const tab of ['clocks','sass','deps']) {
  showDetails(tab);
  revealClocks();
  assert.equal(detailsTab,tab);
  assert.equal(ui.evidence.hidden,false);
}
for (const tab of ['cta','map','ctas','phases']) {
  showDetails(tab);
  assert.equal(ui.evidence.hidden,true);
  assert.equal(detailTabs[tab][1].hidden,false);
  revealClocks();
  // The CTA timeline and GPU map mark the selection. The two tables cannot, so they give way to its clocks.
  const kept = tab === 'cta' || tab === 'map' ? tab : 'clocks';
  assert.equal(detailsTab,kept);
  assert.equal(detailTabs[tab][1].hidden,kept !== tab);
  assert.deepEqual(Object.entries(detailTabs).filter(([,[button]]) => button.attributes['aria-selected'] &&
    button.tabIndex === 0).map(([name]) => name),[kept]);
}
// Selecting an interval must not reopen the panel, because that would resize the tree.
collapsed = true;
revealClocks();
assert.equal(collapsed,true);
showDetails('sass');
assert.equal(collapsed,false);
assert.equal(drawn,8);
"""], check=True)

    @unittest.skipUnless(shutil.which('node'), 'Node required for the selected span')
    def test_selected_span_names_a_task_a_range_or_the_probes_between(self) -> None:
        html = (VIEWS / 'tasks.html').read_text()
        script = html[html.index('function spanBetween('):html.index('// Selecting evidence only fills')]
        subprocess.run(['node', '-e', """
const assert = require('node:assert/strict');
const taskSpan = task => [task.name];
""" + script + """
const range = [10,30,40,1,0,2,'copy'];
const row = {events:[[10,1,100],[20,2,120],[30,3,140],[45,4,170]],tasks:[{name:'a'},{name:'b'},{name:'c'}],intervals:[range]};
assert.deepEqual(spanBetween(row,1,2),['b']);
assert.equal(spanBetween(row,0,2),range);
assert.deepEqual(spanBetween(row,1,3),[20,45,50,2,1,3,'Enclosing probes']);
// Without tasks, two adjacent probes still bound a span.
assert.deepEqual(spanBetween({...row,tasks:[],intervals:[]},0,1),[10,20,20,1,0,1,'Enclosing probes']);
"""], check=True)


if __name__ == '__main__':
    unittest.main()
