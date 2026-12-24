from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path
from typing import cast

from aiket.isa import Control, encode_nop
from aiket.isa.emit import encode_cs2r_clock32, encode_exit
from aiket.placement.sites import StandaloneSite
from tests.fixtures.cubin import SpliceTestCase


class ClockInspectorTests(SpliceTestCase):
    def test_relocated_site_spans_exclude_entry_code_and_sibling_clock_reads(self) -> None:
        control = Control(stall=2)
        body = [('NOP', encode_nop(control)), ('NOP', encode_nop(control)), ('EXIT', encode_exit(7, False, control))]
        sites = [StandaloneSite(0, 'begin'), StandaloneSite(0, 'sync', phase='sync'), StandaloneSite(16, 'end')]
        for arch in (90, 120):
            with self.subTest(arch=arch):
                words, report = self.splice_kernel(arch, body, sites, register_count=48)
                layout = cast(dict[str, object], report['probe_layout'])
                spans = cast(dict[int, tuple[int, int]], layout['spans'])
                insertions = cast(dict[int, tuple[int, int]], layout['insertions'])
                self.assertEqual(spans[1][0] // 16, report['init_instruction_count'])
                self.assertEqual(spans[1][0] + 16 * spans[1][1], spans[2][0])
                for pc in {site.original_pc for site in sites}:
                    entry, count = insertions[pc]
                    self.assertEqual(words[entry // 16 + count], body[pc // 16][1])
                emitted = cast(list[dict[str, object]], report['sites'])
                for site_id, (begin, count) in spans.items():
                    span = words[begin // 16:begin // 16 + count]
                    register = cast(int, emitted[site_id - 1]['scratch_gpr'])
                    clocks = [word for word in span if word == encode_cs2r_clock32(register, Control.from_word(word))]
                    self.assertEqual(len(clocks), 1)

    @unittest.skipUnless(shutil.which('node'), 'Node required for the offline SASS inspector')
    def test_probe_mapping_uses_saved_listing_and_physical_writeback_schedule(self) -> None:
        html = (Path(__file__).parents[2] / 'aiket' / 'views' / 'report.html').read_text()
        placement = html[html.index('function probePlacement('):html.index('function patchedInstruction(')]
        script = """
const assert = require('node:assert/strict'), hex = n => '0x' + n.toString(16);
const site = {site_id: 2, original_pc: 0};
const code = {layout: {version: 1, spans: {2: [32, 4]}, insertions: {0: [0, 6]},
  instructions: {32: 'ELECT P2, URZ, ~URZ', 48: 'CS2R R2, SR_GLOBALTIMERLO',
                 64: 'CS2R.32 R5, SR_CLOCKLO', 80: '@P2 STG.E.64 [RZ.U32+UR2], R4'}}};
const sync = probePlacement(site);
assert.deepEqual([sync.mode, sync.clock, sync.anchor, ...sync.stores], ['immediate', 64, 96, 80]);
code.layout.spans = {1: [64, 1]};
code.schedule = {version: 1, requested: 'packed', pairs: [{site_ids: [1, 3], clock_pcs: [64, 96],
  store_pcs: [192, 192]}], shared_boundaries: [{physical_site_id: 1, logical_site_ids: [1, 2]}]};
code.layout.instructions[192] = '@P2 STG.E.64 [RZ.U32+UR2], R4';
const shared = probePlacement(site);
assert.match(shared.mode, /packed.*shared/);
assert.deepEqual([shared.clock, ...shared.stores, shared.warning], [64, 192, '']);
code.layout.spans = {2: [64, 1]};
code.schedule = {version: 1, requested: 'sink', pairs: [],
                 sunk: [{site_id: 2, clock_pc: 64, store_pc: 192, writeback_pc: 48}]};
assert.match(probePlacement(site).mode, /sink.*0x30/);
assert.deepEqual(probePlacement(site).stores, [192]);
code.schedule.sunk[0].clock_pc = 48;
assert.match(probePlacement(site).warning, /different clock/);
code.layout = null;
assert.equal(probePlacement(site).clock, 48);
assert.match(probePlacement(site).warning, /unavailable/);
code.schedule = null;
assert.equal(probePlacement(site).clock, null);
assert.deepEqual(probePlacement(site).stores, []);
"""
        subprocess.run(['node', '-e', placement + script], check=True)
