"""CPU coverage for compact captures, calibrated selections and Perfetto wire output."""
from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout
from errno import EAGAIN
import gzip
from io import BytesIO, RawIOBase, StringIO
from itertools import accumulate
import json
from mmap import mmap
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from typing import BinaryIO, cast
from unittest.mock import patch

from aiket import load_trace, summarize_standalone_buffer
from aiket.report import export_report, paired_timings, read_selection
from aiket.calibration import AnchorCalibrator, ClockAnchor
from aiket.decode import MASK26, StandaloneScan, collect_trace, decode_standalone_buffer
from aiket.diagnostics import build_pipeline_view
from aiket.pftrace import TrackWriter, message, uint, varint, write_merged_pftrace, write_pftrace_from_buffer, write_pftrace_from_dir
from aiket.__main__ import collect_and_write_outputs
from aiket.profile import run_standalone_profile
from aiket.show import format_trace_summary
from test_injector_sha256 import spliced_fixture

GRID = (2, 1, 1)
BLOCK = (64, 1, 1)


class ShortTraceStream(RawIOBase):
    def __init__(self) -> None:
        super().__init__()
        self.received = BytesIO()

    def write(self, data: bytes | bytearray | memoryview) -> int:
        return self.received.write(data[:4096])


def capture_bytes(mode: str, rank: int = 0) -> tuple[bytes, dict[str, object], dict[str, object]]:
    capacity = 16
    slab = 32 + capacity * 8
    sites = [('A', 'start'), ('A', 'end'), ('B', 'push'), ('pop', 'pop'),
             ('point', 'mark'), ('anchor', 'sync')]
    report = dict(kernel='example', capacity_per_warp=capacity, warp_slab_bytes=slab,
                  warp_header_bytes=32, warp_record_bytes=8, overflow_mode=mode,
                  sites=[dict(site_id=i, name=name, phase=phase, payload_ur=3, payload_addend=1)
                         for i, (name, phase) in enumerate(sites, 1)])
    launch = dict(grid=list(GRID), block=list(BLOCK), rank=rank, hostname='node',
                  host_launch_monotonic_ns=100000 + 300 * rank, host_sync_monotonic_ns=101000 + 300 * rank)
    buf = bytearray(4 * slab)
    for i in range(4):
        clock = (1 << 26) - 10 + 50 * i
        entry = (1 << 32) + 200 * i + 10000 * rank
        # The selected CTA shares an SM with a later warp. Its first few
        # nanoseconds interpolate differently if those other anchors are dropped.
        sm = 7 if i != 1 else 8
        exit_ns = entry + 200 + 20 * i
        rotation = 3 if mode == 'ring' else 0
        struct.pack_into('<QIIQII', buf, i * slab, entry, clock, sm, exit_ns, clock + 120, 32 + 8 * rotation)
        timeline = [(1, 1), (1, 2), (3, 3), (5, 4), (2, 5), (6, 6), (0, 0), (2, 8),
                    (3, 9), (4, 10), (4, 11), (2, 12), (1, 13), (2, 13), (5, 14), (3, 15)]
        for position, (site, delta) in enumerate(timeline):
            slot = (position + rotation) % capacity
            word = (((clock + delta) & ((1 << 26) - 1)) << 6) | site
            if site == 6:
                payload = (entry + 15) & 0xffffffff
            elif site == 0:
                word, payload = clock + 6, (entry + 15) >> 32
            else:
                payload = position + 5 * i
            struct.pack_into('<II', buf, i * slab + 32 + 8 * slot, word, payload)
    return bytes(buf), report, launch


def save_capture(directory: Path, mode: str = 'stop', rank: int = 0) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    raw, report, launch = capture_bytes(mode, rank)
    (directory / 'trace.bin').write_bytes(raw)
    (directory / 'patched.json').write_text(json.dumps(report))
    (directory / 'launch.json').write_text(json.dumps(launch))


WireFields = dict[int, list[int | bytes]]


def fields(blob: bytes) -> WireFields:
    """Read the wire types emitted by the trace writer independently."""
    position = 0
    result: WireFields = defaultdict(list)

    def read_uint() -> int:
        nonlocal position
        value = shift = 0
        while True:
            octet = blob[position]
            position += 1
            value |= (octet & 127) << shift
            if octet < 128:
                return value
            else:
                shift += 7

    while position < len(blob):
        number, wire = divmod(read_uint(), 8)
        if wire == 0:
            result[number].append(read_uint())
        elif wire in (1, 2):
            length = 8 if wire == 1 else read_uint()
            end = position + length
            if end > len(blob):
                raise ValueError('Truncated protobuf field')
            result[number].append(blob[position:end])
            position = end
        else:
            raise ValueError(f'Unexpected protobuf wire type {wire}')
    return result


def messages(row: WireFields, field: int) -> list[WireFields]:
    return [fields(cast(bytes, v)) for v in row.get(field, [])]


def cli(*args: str | Path) -> str:
    return subprocess.run([sys.executable, '-m', 'aiket', *args], check=True, text=True, capture_output=True).stdout


def report_json(html: str, name: str) -> str:
    return html.split(f'id="{name}" type="application/json">')[1].split('</script>')[0]


class BinaryTraceTests(unittest.TestCase):
    def test_paired_kernel_perturbation_and_reversed_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            pairs = root / 'pairs.csv'
            pairs.write_text('uninstrumented_us,instrumented_us,candidate_uninstrumented_us,candidate_instrumented_us\n'
                             '10,11,11,10\n20,24,21,23\n30,32,31,30\n')
            report = root / 'view.html'
            metrics = json.loads(cli('report', root, '--timings', pairs, '-o', report))['perturbation']
            capture = json.loads(report_json(report.read_text(), 'capture-data'))[0]
            self.assertEqual(capture['timings'], metrics)
            self.assertEqual((metrics['rounds'], metrics['delta_us'], metrics['delta_pct'], metrics['delta_mad_us']),
                             (3, 2, 10, 1))
            self.assertEqual((metrics['candidate_delta_us'], metrics['instrumented_candidate_delta_us']), (1, -1))
            self.assertTrue(metrics['ranking_reversed'])
            pairs.write_text('uninstrumented_us,instrumented_us\n10,9\n')
            self.assertEqual(paired_timings(pairs)['delta_pct'], -10)
            pairs.write_text('uninstrumented_us,instrumented_us\n10,\n')
            with self.assertRaisesRegex(ValueError, 'positive finite'):
                paired_timings(pairs)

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

    def test_sass_literal_and_omitted_payloads(self) -> None:
        sites = [dict(site_id=1, name='tile', payload_addend=3), dict(site_id=2, name='empty', payload_addend=0),
                 dict(site_id=3, name='zero', payload_addend=0, has_payload=True)]
        report = dict(kernel='slots', warp_header_bytes=32, warp_record_bytes=8,
                      capacity_per_warp=2, warp_slab_bytes=56, sites=sites)
        scan = StandaloneScan(bytes(56), report, (1, 1, 1), (32, 1, 1))
        self.assertEqual(scan.backend, 'unknown')
        self.assertEqual([site.has_payload for site in scan.sites.values()], [True, False, True])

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

    def test_peer_query_aligns_shifted_visits_and_unions_overlapping_phases(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            capacity = 16
            slab = 32 + 8 * capacity
            raw = bytearray(4 * slab)
            streams = [
                [(1, 20), (5, 60), (2, 100)],
                [(1, 3), (2, 6), (1, 10), (3, 40), (2, 50), (5, 55), (4, 65)],
                [(3, 30), (4, 38)],
            ]
            for warp, events in enumerate(streams):
                struct.pack_into('<QIIQII', raw, warp * slab, 5000, 1000, 7, 5200, 1200, 32 + len(events) * 8)
                for slot, (site, cycle) in enumerate(events):
                    struct.pack_into('<II', raw, warp * slab + 32 + slot * 8, ((1000 + cycle) << 6) | site, 0)
            labels = [('A', 'start'), ('A', 'end'), ('B', 'start'), ('B', 'end'), ('mid', 'mark')]
            report = dict(kernel='peer_test', capacity_per_warp=capacity, warp_slab_bytes=slab,
                          warp_header_bytes=32, warp_record_bytes=8,
                          sites=[dict(site_id=i, name=name, phase=phase)
                                 for i, (name, phase) in enumerate(labels, 1)])
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'trace.bin').write_bytes(raw)
            (root / 'launch.json').write_text(json.dumps(dict(grid=[1, 1, 1], block=[128, 1, 1])))
            token = 'aiket/0/5000/0,0,0/0,0/20,100'
            result = json.loads(cli('show', root, '--select', token, '--peers', '0'))
            self.assertEqual([row['warp'] for row in result['warps']], [0])
            reference, peer, other_phase, missing = result['peer_comparison']['peers']
            self.assertEqual(reference['covered_cycles'], 80)
            self.assertEqual(peer['aligned_visit']['observed_visit'], 2)
            self.assertEqual(peer['aligned_visit']['start_minus_reference_cycles'], -10)
            self.assertEqual(peer['covered_cycles'], 45)
            self.assertEqual(peer['unmarked_windows'], [[45, 80]])
            self.assertEqual(peer['marks'][0]['offset_cycles'], 35)
            self.assertIsNone(other_phase['aligned_visit'])
            self.assertEqual(other_phase['covered_cycles'], 8)
            self.assertEqual(missing['status'], 'no_warp_header')
            with self.assertRaisesRegex(ValueError, 'one complete interval'):
                read_selection(root, token.replace('/20,100', '/21,100'), peer_warp=0)

    def test_clock_epoch_requires_each_gap_to_fit_and_report_refuses_ambiguous_ctas(self) -> None:
        # A single visit crosses both the 26-bit event clock and the 32-bit header clock.
        clock = 0xfffffff0
        duration = MASK26 + 100
        report = dict(kernel='epochs', backend='standalone_sm_clock', capacity_per_warp=5,
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=72,
                      sites=[dict(site_id=1, phase='start', name='visit'), dict(site_id=2, phase='end', name='visit'),
                             dict(site_id=3, phase='sync')])
        raw = bytearray(4 * 72)
        for index, sync in enumerate((0, 20, duration // 2, duration - 20)):
            base = index * 72
            struct.pack_into('<QIIQII', raw, base, 1000, clock, index, 1000 + duration // 6,
                             (clock + duration) & 0xffffffff, 64 if sync else 48)
            struct.pack_into('<II', raw, base + 32, ((clock + 2) & MASK26) << 6 | 1, 0)
            if sync:
                struct.pack_into('<IIII', raw, base + 40, ((clock + sync) & MASK26) << 6 | 3,
                                 1000 + sync // 6, (clock + sync) & 0xffffffff, 0)
            struct.pack_into('<II', raw, base + (56 if sync else 40), ((clock + duration - 2) & MASK26) << 6 | 2, 0)
        scan = StandaloneScan(raw, report, (4, 1, 1), (32, 1, 1))
        health = collect_trace(scan)['fidelity']
        self.assertEqual(health['ambiguous_clock_warps'], 3)
        self.assertEqual(health['status'], 'incomplete')
        for index in (0, 1, 3):
            with self.assertRaisesRegex(ValueError, 'ambiguous 26-bit'):
                build_pipeline_view(scan, (index, 0, 0))
        view = build_pipeline_view(scan, (2, 0, 0))
        self.assertEqual(view.lanes[0][0].end_cycle, duration - 4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'trace.bin').write_bytes(raw)
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'launch.json').write_text(json.dumps(dict(grid=scan.grid, block=scan.block)))
            export_report(root, root / 'report.html')
            html = (root / 'report.html').read_text()
            capture = json.loads(report_json(html, 'capture-data'))[0]
            self.assertEqual(health, capture['fidelity'])
            rows = [json.loads(report_json(html, b['id']))['rows'][0] for b in capture['blocks']]
            self.assertEqual([r['ambiguous_clock'] for r in rows], [True, True, False, True])

    def test_hidden_clocklo_wrap_rejects_plausible_rate(self) -> None:
        report = dict(kernel='wrap', backend='standalone_sm_clock', capacity_per_warp=0, sites=[],
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=32)
        elapsed = 3_000_000_000
        end_clock = (1000 + 2 * elapsed) & 0xffffffff
        raw = struct.pack('<QIIQII', 500, 1000, 2, 500 + elapsed, end_clock, 0)
        scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
        summary = collect_trace(scan)
        self.assertEqual(summary['fidelity']['status'], 'caution')
        self.assertEqual(summary['fidelity']['fallback_calibration_segments'], 1)
        self.assertEqual(summary['clock_summary']['fallback_sms'], 1)
        self.assertEqual(summary['launch_tail']['kernel_span_ns'], elapsed)
        self.assertIsNone(scan.calibrators[2].measured_ns_per_cycle)
        mixed = AnchorCalibrator([ClockAnchor(1000, 500), ClockAnchor(end_clock, 500 + elapsed),
                                  ClockAnchor(end_clock + 4000, 2500 + elapsed)])
        self.assertEqual(mixed.measured_rates, [0.5])
        self.assertEqual(mixed.measured_ns_per_cycle, 0.5)
        self.assertEqual(mixed.fallback_segments, 1)

    @unittest.skipUnless(shutil.which('node'), 'Node required to exercise the HTML canvas')
    def test_lifetime_report_draws_staggered_clipped_warp_bars(self) -> None:
        html = (Path(__file__).parents[1] / 'aiket' / 'report.html').read_text()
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

    def test_hidden_full_wrap_and_unbounded_sync_history(self) -> None:
        report = dict(kernel='wrap', capacity_per_warp=2, warp_header_bytes=32, warp_record_bytes=8,
                      warp_slab_bytes=48, sites=[dict(site_id=1, phase='sync')])
        raw = bytearray(3 * 48)
        late = 1000 + (1 << 32) + 320
        for index, (sync_ns, end_ns) in enumerate(((1160, late), (late, late + 160), (late, 0))):
            struct.pack_into('<QIIQII', raw, index * 48, 1000, 100, index, end_ns, 420, 48)
            struct.pack_into('<IIII', raw, index * 48 + 32, 260 << 6 | 1, sync_ns & 0xffffffff, 260, sync_ns >> 32)
        scan = StandaloneScan(raw, report, (3, 1, 1), (32, 1, 1))
        self.assertEqual(scan.ambiguous_clock_warps, {0, 1, 2})

    @unittest.skipUnless(shutil.which('node'), 'Node required to exercise the HTML pipeline panel')
    def test_html_pipeline_refuses_zero_length_and_ambiguous_rows(self) -> None:
        html = (Path(__file__).parents[1] / 'aiket' / 'report.html').read_text()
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

    def test_mixed_calibration_segments_warn_even_with_a_fitted_sm(self) -> None:
        report = dict(kernel='mixed', backend='standalone_sm_clock', capacity_per_warp=1,
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=40, sites=[])
        raw = bytearray(80)
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 0, 3000, 2100, 32)
        struct.pack_into('<QIIQII', raw, 40, 3000, 2100, 0, 3064, 2101, 32)
        scan = StandaloneScan(raw, report, (2, 1, 1), (32, 1, 1))
        self.assertEqual(scan.calibrators[0].fallback_segments, 1)
        health = collect_trace(scan)['fidelity']
        self.assertEqual((health['fallback_sms'], health['fallback_calibration_segments']), (0, 1))
        self.assertEqual(health['status'], 'caution')
        self.assertIn('calibration segments', health['issues'][0])

    def test_quantized_warp_headers_use_kernel_body_clock(self) -> None:
        report = dict(kernel='clock', capacity_per_warp=1, warp_slab_bytes=40,
                      warp_header_bytes=32, warp_record_bytes=8, sites=[])
        raw = bytearray(2 * 8 * 40)
        body_ns, body_cycles = 35_008, 63_294  # Whole 32 ns ticks at about 1808 MHz.
        entry_ns, entry_clock = 1_000_000, 1000
        first_exit_ns = entry_ns + 32 + body_ns
        first_exit_clock = entry_clock + 8 + body_cycles
        for warp in range(8):
            tick, warp_in_tick = divmod(warp, 4)
            # Reverse clock order within each tick to exercise same-tick sorting.
            clock_offset = 8 * tick + (3 - warp_in_tick)
            struct.pack_into('<QIIQII', raw, warp * 40, entry_ns + 32 * tick,
                             entry_clock + clock_offset, 0, first_exit_ns + 32 * tick,
                             first_exit_clock + clock_offset, 32)
        # A second SM has only an invalid rate (32 ns / 2 cycles).
        struct.pack_into('<QIIQII', raw, 8 * 40, entry_ns, 500, 1, entry_ns + 32, 502, 32)
        scan = StandaloneScan(raw, report, grid=(2, 1, 1), block=(256, 1, 1), sm_clock_mhz=1000)
        body_rate = body_ns / body_cycles
        cal = scan.calibrators[0]
        self.assertEqual(cal.measured_ns_per_cycle, body_rate)
        self.assertEqual(cal.fallback_segments, 0)
        self.assertEqual(cal.quantized_segments, 2)
        self.assertEqual(scan.mhz, round(1000 / body_rate, 3))
        self.assertEqual(cal.to_global_ns(entry_clock + 4), entry_ns + round(4 * body_rate))
        self.assertEqual(cal.to_global_ns(entry_clock + 8), entry_ns + 32)
        self.assertEqual(cal.to_global_ns(first_exit_clock + 4), first_exit_ns + round(4 * body_rate))
        self.assertEqual(cal.to_global_ns(first_exit_clock + 8), first_exit_ns + 32)
        self.assertIsNone(scan.calibrators[1].measured_ns_per_cycle)
        self.assertEqual(scan.calibrators[1].fallback_segments, 1)
        self.assertEqual(scan.calibrators[1].segments[0].ns_per_cycle, body_rate)

    def test_consecutive_tick_quantization_requires_consistent_elapsed_time(self) -> None:
        report = dict(kernel='clock', backend='standalone_sm_clock', capacity_per_warp=0, sites=[],
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=32)
        for entries, fallbacks, quantized, status in (
            ([(100, 1024), (102, 1056), (104, 1088)], 2, 0, 'caution'),  # 8 ns/cycle minimum.
            ([(100, 1024), (104, 1088)], 1, 0, 'caution'),  # Same endpoints, no intermediate anchor.
            ([(100, 1024), (102, 1056), (132, 1088)], 1, 0, 'caution'),  # Twice the body rate.
            ([(100, 1024), (104, 1056), (162, 1088)], 0, 2, 'ok'),
        ):
            with self.subTest(entries=entries):
                exit_clock = entries[-1][0] + 6400
                raw = b''.join(struct.pack('<QIIQII', ns, clock, 0, 4288, exit_clock, 0) for clock, ns in entries)
                scan = StandaloneScan(raw, report, (len(entries), 1, 1), (32, 1, 1))
                cal = scan.calibrators[0]
                self.assertEqual(cal.measured_ns_per_cycle, 0.5)
                self.assertEqual((cal.fallback_segments, cal.quantized_segments), (fallbacks, quantized))
                summary = collect_trace(scan)
                self.assertEqual(summary['clock_summary']['quantized_calibration_segments'], quantized)
                self.assertEqual(summary['fidelity']['status'], status)

    def test_tick_subwindows_and_exact_rate_limit(self) -> None:
        report = dict(kernel='clock', backend='standalone_sm_clock', capacity_per_warp=0, sites=[],
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=32)
        for gaps, body_cycles, fallbacks, quantized, status in (
            ([63, 2, 2, 63], 4096, 2, 0, 'caution'),
            ([2, 64, 2], 4096, 2, 0, 'caution'),
            ([32, 5, 32], 3312, 0, 3, 'ok'),  # Exactly 1.5 times the body rate.
            ([32, 4, 32], 3312, 1, 0, 'caution'),
        ):
            with self.subTest(gaps=gaps):
                clocks = list(accumulate(gaps, initial=100))
                exit_ns = 1024 + 32 * len(gaps) + 2048
                raw = b''.join(struct.pack('<QIIQII', 1024 + 32 * tick, clock, 0, exit_ns, clocks[-1] + body_cycles, 0)
                               for tick, clock in enumerate(clocks))
                scan = StandaloneScan(raw, report, (len(clocks), 1, 1), (32, 1, 1))
                cal = scan.calibrators[0]
                self.assertEqual(cal.measured_ns_per_cycle, 2048 / body_cycles)
                self.assertEqual((cal.fallback_segments, cal.quantized_segments), (fallbacks, quantized))
                self.assertEqual(collect_trace(scan)['fidelity']['status'], status)

    def test_weighted_median_midpoint_equals_single_tick_rate(self) -> None:
        # Equal weights give (1024/1760 + 1792/1760) / 2 = 32/40.
        cal = AnchorCalibrator([ClockAnchor(0, 1024), ClockAnchor(1760, 2048),
                                ClockAnchor(1800, 2080), ClockAnchor(3560, 3872)])
        self.assertEqual(cal.measured_ns_per_cycle, 4 / 5)
        self.assertEqual((cal.quantized_segments, cal.fallback_segments), (0, 0))

    def test_quantized_run_crosses_clocklo_wrap(self) -> None:
        report = dict(kernel='clock', backend='standalone_sm_clock', capacity_per_warp=0, sites=[],
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=32)
        raw = b''.join(struct.pack('<QIIQII', ns, clock, 0, 4288, 6458, 0)
                       for clock, ns in [(0xfffffffc, 1024), (0, 1056), (58, 1088)])
        scan = StandaloneScan(raw, report, (3, 1, 1), (32, 1, 1))
        cal = scan.calibrators[0]
        self.assertEqual((cal.quantized_segments, cal.fallback_segments), (2, 0))
        self.assertEqual(collect_trace(scan)['fidelity']['status'], 'ok')
        timestamps = [cal.to_global_ns(clock & 0xffffffff) for clock in range(-4, 59)]
        self.assertEqual((timestamps[0], timestamps[4], timestamps[-1]), (1024, 1056, 1088))
        self.assertEqual(timestamps, sorted(timestamps))

    def test_single_tick_equal_rate_and_clocklo_wrap(self) -> None:
        equal = AnchorCalibrator([ClockAnchor(100, 1024), ClockAnchor(149, 1056), ClockAnchor(1717, 2080)])
        self.assertEqual(equal.measured_ns_per_cycle, 32 / 49)
        self.assertEqual((equal.quantized_segments, equal.fallback_segments), (0, 0))
        wrapped = AnchorCalibrator([ClockAnchor(0xffffffff, 1024), ClockAnchor(0, 1056), ClockAnchor(6400, 4256)])
        self.assertEqual((wrapped.quantized_segments, wrapped.fallback_segments), (1, 0))
        self.assertEqual(wrapped.segments[0].sm_end, 1 << 32)
        self.assertEqual(wrapped.segments[0].ns_per_cycle, 0.5)

    def test_single_tick_invalid_rates_on_a_calibrated_sm(self) -> None:
        report = dict(kernel='clock', backend='standalone_sm_clock', capacity_per_warp=0, sites=[],
                      warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=32)
        for gap_cycles, status in ((2, 'ok'), (400, 'caution')):
            with self.subTest(gap_cycles=gap_cycles):
                # SM 0 runs at 1400 MHz. SM 1 at 1800 MHz keeps the fallback below SM 0's rate.
                second_clock = 100 + gap_cycles
                raw = (struct.pack('<QIIQII', 1024, 100, 0, 4256, second_clock + 4480, 0)
                       + struct.pack('<QIIQII', 1056, second_clock, 0, 4256, second_clock + 4480, 0)
                       + struct.pack('<QIIQII', 1024, 92, 1, 4256, 5860, 0)
                       + struct.pack('<QIIQII', 1056, 100, 1, 4256, 5860, 0))
                scan = StandaloneScan(raw, report, (4, 1, 1), (32, 1, 1))
                cal = scan.calibrators[0]
                self.assertEqual(cal.measured_ns_per_cycle, 1000 / 1400)
                self.assertLess(cal.fallback_rate, 1000 / 1400)
                summary = collect_trace(scan)
                self.assertEqual(summary['clock_summary']['quantized_calibration_segments'], 1 + cal.quantized_segments)
                fidelity = summary['fidelity']
                self.assertEqual(fidelity['status'], status)
                if gap_cycles == 2:
                    self.assertEqual((cal.fallback_segments, cal.quantized_segments), (0, 1))
                    self.assertEqual(cal.segments[0].ns_per_cycle, cal.measured_ns_per_cycle)
                else:
                    self.assertEqual((cal.fallback_segments, cal.quantized_segments), (1, 0))
                    self.assertEqual(fidelity['issues'], ['1 calibration segments used fallback rates'])

    def test_skewed_clock_does_not_advance_the_wrap_epoch(self) -> None:
        cal = AnchorCalibrator([ClockAnchor(1000, 1024), ClockAnchor(990, 1056),
                                ClockAnchor(1000, 1088), ClockAnchor(1512, 1280)])
        self.assertEqual(cal.anchors, [(1000, 1024), (1512, 1280)])
        self.assertEqual(cal.to_global_ns(1256), 1152)
        # A genuine unsigned advance of more than half a counter is possible over a long gap.
        cycles = (1 << 31) + 64
        for elapsed, expected in ((cycles // 8, 0.125), (cycles // 2, None)):
            cal = AnchorCalibrator([ClockAnchor(0xffff_ff00, 1024),
                                    ClockAnchor(0x7fff_ff40, 1024 + elapsed)])
            self.assertEqual(cal.anchors[-1][0], 0xffff_ff00 + cycles)
            self.assertEqual(cal.measured_ns_per_cycle, expected)

    def test_rate_median_weights_cycles_in_long_kernels_and_coalesces_short_kernels(self) -> None:
        # At scale 1 the whole trace is 448 ns (< MIN_RATE_SPAN_NS), so adjacent
        # ticks coalesce into the full-span rate 448 / 736. At scale 32 each
        # segment exceeds MIN_RATE_SPAN_NS and the 640-cycle segment sets the median.
        for scale, expected_rate in ((1, 448 / 736), (32, 0.5)):
            with self.subTest(scale=scale):
                cal = AnchorCalibrator([ClockAnchor(clock * scale, ns * scale)
                                        for clock, ns in [(0, 0), (640, 320), (704, 384), (736, 448)]])
                self.assertEqual(cal.measured_ns_per_cycle, expected_rate)
                self.assertEqual(cal.to_global_ns(720 * scale), 416 * scale)

    def test_long_measurement_takes_priority_over_short_segment_cycles(self) -> None:
        cal = AnchorCalibrator([ClockAnchor(0, 0), ClockAnchor(2048, 512),
                                ClockAnchor(3072, 1536)])
        self.assertEqual(cal.measured_ns_per_cycle, 1.0)
        self.assertEqual(cal.to_global_ns(128), 32)
        self.assertLessEqual(cal.to_global_ns(2047), cal.to_global_ns(2049))

    def test_valid_short_segment_preserves_range_duration(self) -> None:
        cal = AnchorCalibrator([ClockAnchor(0, 1024), ClockAnchor(1536, 1792),
                                ClockAnchor(3584, 3840)])
        self.assertEqual(cal.calibrate_interval(800, 1400), (1424, 1724))

    def test_monotonic_calibration_matches_random_access_at_segment_boundaries(self) -> None:
        # The last pair has an invalid rate, so its fallback interpolation must clamp.
        anchors = [ClockAnchor(100, 1024), ClockAnchor(164, 1056), ClockAnchor(168, 1058),
                   ClockAnchor(1168, 1090)]
        for samples in (anchors, anchors[:1]):
            with self.subTest(anchors=len(samples)):
                cal = AnchorCalibrator(samples, fallback_ns_per_cycle=1.0)
                index, start, end, origin, cap, rate = cal.monotonic_segment(0)
                for clock in (0, 99, 100, 101, 163, 164, 164, 165, 167, 168, 220, 1167, 1168, 1169, 2000):
                    if end is not None and clock >= end:
                        index, start, end, origin, cap, rate = cal.monotonic_segment(clock, index)
                    else:
                        pass
                    result = origin + round((clock - start) * rate)
                    self.assertEqual(min(result, cap) if cap is not None else result, cal.unwrapped_to_ns(clock))

    def test_dense_timer_ticks_measure_two_ghz(self) -> None:
        for repetitions in (10, 32):  # 960 ns and 3072 ns at 2 GHz.
            with self.subTest(repetitions=repetitions):
                clock = 0
                anchors = [ClockAnchor(clock, 0)]
                for tick, cycle_gap in enumerate((8, 64, 120) * repetitions, start=1):
                    clock += cycle_gap
                    anchors.append(ClockAnchor(clock, tick * 32))
                self.assertEqual(AnchorCalibrator(anchors).measured_ns_per_cycle, 0.5)

    def test_tied_exit_evidence_and_short_clock_range(self) -> None:
        capacity = 4
        slab = 32 + capacity * 8
        report = dict(kernel='example', capacity_per_warp=capacity, warp_slab_bytes=slab,
                      warp_header_bytes=32, warp_record_bytes=8, sites=[
                          dict(site_id=1, name='epilogue', phase='push'), dict(site_id=2, name='pop', phase='pop'),
                          dict(site_id=3, name='store', phase='push')])
        for records, phases, statuses, row_phase, label in (
            (([1, 2], [1, 2]), ['epilogue', 'epilogue'], ['recorded', 'recorded'], 'epilogue',
             'W0/W1 tied, last recorded phase: epilogue'),
            (([1, 2], [3, 2]), ['epilogue', 'store'], ['recorded', 'recorded'], None, 'W0: epilogue, W1: store'),
            (([], []), [None, None], ['no_recorded_range', 'no_recorded_range'], None, 'W0/W1 tied, no recorded range'),
            (([1, 2, 1], [1, 2]), [None, 'epilogue'], ['incomplete_history', 'recorded'], None,
             'W0: incomplete_history, W1: epilogue'),
        ):
            with self.subTest(label=label):
                raw = bytearray(2 * slab)
                for warp, sites in enumerate(records):
                    struct.pack_into('<QIIQII', raw, warp*slab, 1000, 0, 7, 2184, 2951, 32 + len(sites)*8)
                    for slot, site in enumerate(sites):
                        struct.pack_into('<II', raw, warp*slab + 32 + slot*8, ((slot+1)*64 << 6) | site, 0)
                decoded = summarize_standalone_buffer(raw, report, grid=(1, 1, 1), block=(64, 1, 1))
                clock = decoded['clock_summary']
                self.assertEqual((clock['anchored_sms'], clock['reported_mhz_sms'], clock['short_span_sms'],
                                  clock['fallback_sms']), (1, 0, 1, 0))
                for key in ('sm_mhz_min', 'sm_mhz_max', 'sm_mhz_p50', 'sm_mhz_spread_pct'):
                    self.assertIsNone(clock[key])
                row, = decoded['launch_tail']['tail_ctas']
                self.assertIsNone(row['last_warp_in_cta'])
                self.assertEqual(decoded['launch_tail']['last_exiting_warp_counts'], {'tied': 1})
                self.assertEqual(row['last_phase'], row_phase)
                self.assertEqual(row['last_warp_evidence'], [
                    dict(warp_in_cta=w, last_phase=phases[w], status=statuses[w]) for w in range(2)])
                rendered = format_trace_summary(decoded)
                self.assertIn(label, rendered)
                self.assertIn('insufficient span for MHz range (1 short-span excluded)', rendered)

    def test_visit_diagnostics_decode_start_order_and_header_coverage(self) -> None:
        capacity = 8
        raw = bytearray(32 + capacity * 8)
        report = dict(kernel='nested', capacity_per_warp=capacity, warp_slab_bytes=len(raw),
                      warp_header_bytes=32, warp_record_bytes=8, sites=[
                          dict(site_id=1, name='A', phase='push'), dict(site_id=2, name='pop', phase='pop')])
        for i, (site, cycle) in enumerate([(1, 10), (1, 15), (2, 20), (2, 40), (1, 45), (2, 52)]):
            struct.pack_into('<II', raw, 32 + i * 8, cycle << 6 | site, 0)
        for exit_ns in (1100, 0):
            struct.pack_into('<QIIQII', raw, 0, 1000, 0, 7, exit_ns, 100, 80)
            decoded = summarize_standalone_buffer(raw, report, grid=(1, 1, 1), block=(32, 1, 1))
            rendered = format_trace_summary(decoded)
            self.assertIn('Launch Tail & SM Balance', rendered)
            self.assertIn('Clock coverage (launch)', rendered)
            self.assertIn('Repeated-Visit Cycles', rendered)
            if exit_ns:
                phase = decoded['visit_dynamics']['phases']['A']
                self.assertEqual((phase['first_p50_cycles'], phase['steady_p50_cycles'], phase['last_p50_cycles']),
                                 (30, 5, 7))
            else:
                self.assertEqual(decoded['visit_dynamics']['excluded_truncated_warps'], 1)
                self.assertIn('Excluded truncated warps: 1', rendered)
            legacy = {k: v for k, v in decoded.items() if k not in ('launch_tail', 'clock_summary', 'visit_dynamics')}
            self.assertNotIn('Launch Tail & SM Balance', format_trace_summary(legacy))

    def test_summary_statistics_match_independent_reductions(self) -> None:
        for mode in ('stop', 'ring'):
            with self.subTest(mode=mode):
                raw, report, launch = capture_bytes(mode)
                full = decode_standalone_buffer(raw, report, grid=GRID, block=BLOCK)
                summary = summarize_standalone_buffer(raw, report, grid=GRID, block=BLOCK, launch_meta=launch, top_k=3)
                for key in ('total_events', 'total_ranges', 'unmatched_events', 'overflow_warps', 'ring_wrapped_warps',
                            'phase_stats', 'inline_sync_anchors', 'clock_bounds', 'effective_sm_clock_mhz'):
                    self.assertEqual(summary[key], full[key])
                self.assertEqual((summary['total_events'], summary['total_ranges'], summary['unmatched_events']), (56, 20, 8))
                self.assertEqual(summary['inline_sync_anchors'], 4)
                self.assertEqual(summary['fidelity']['mixed_sm_ctas'], 1)
                self.assertEqual(summary['cta_work']['active_sms'], 1)
                self.assertEqual(summary['cta_work']['active_ctas_per_sm'], dict(min=1, p50=1, max=1))
                self.assertIsNone(summary['cta_work']['co_residency_peaks'])
                self.assertEqual(summary['fidelity']['unmatched_events'], 8)
                self.assertEqual(summary['fidelity']['ring_wrapped_warps'], 4 if mode == 'ring' else 0)
                self.assertEqual(summary['visit_dynamics']['excluded_truncated_warps'], 4)
                self.assertEqual(summary['overflow_warps'], 4 if mode == 'stop' else 0)
                self.assertEqual(summary['ring_wrapped_warps'], 4 if mode == 'ring' else 0)
                for key in ('events', 'ranges', 'warp_lifetimes'):
                    self.assertNotIn(key, summary)
                ranges = full['ranges']
                slow = sorted(ranges, key=lambda r: r['duration_ns'], reverse=True)[:3]
                self.assertEqual(summary['top_slowest'], [
                    dict(name=r['name'], duration_ns=r['duration_ns'], cycles=r['duration_sm_cycles'],
                         sm_id=r['sm_id'], cta_id=r['cta_id'], warp_in_cta=r['warp_in_cta'], payload=r['payload'])
                    for r in slow])
                self.assertEqual([r['duration_sm_cycles'] for r in ranges[:5]], [4, 6, 1, 8, 0])
                payloads = [r['payload'] for r in ranges]
                self.assertEqual(summary['payload_summary'], dict(unique_count=len(set(payloads)), min=min(payloads),
                                                                  max=max(payloads), total=len(payloads)))
                for name, stats in summary['phase_stats'].items():
                    times = sorted(r['duration_ns'] for r in ranges if r['name'] == name)
                    self.assertEqual([stats[k] for k in ('min_ns', 'p50_ns', 'p95_ns', 'max_ns')],
                                     [times[0], times[len(times)//2], times[int(.95*len(times))], times[-1]])
                self.assertEqual(summary['cta_summary'], dict(cta_count=2, min_duration_ns=420, p50_duration_ns=460,
                                 p95_duration_ns=460, max_duration_ns=460, median_cta=[1, 0, 0], median_sm=7))
                self.assertEqual(summary['warp_lifetime_summary'], dict(min_ns=200, p50_ns=240, max_ns=260, kernel_span_ns=860))
                self.assertEqual(summary['launch_meta'], launch)
                self.assertIn(f"Payload summary: {len(set(payloads))} unique", format_trace_summary(summary))

    def test_device_calibration_and_record_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            full = load_trace(root)
            selected = load_trace(root, cta=[0, 0, 0], sm=[7], warps=[0])
            for key in ('events', 'ranges', 'warp_lifetimes'):
                self.assertEqual(selected[key], [r for r in full[key] if r['warp_index'] == 0])
            self.assertEqual(selected['inline_sync_anchors'], 4)
            self.assertEqual(selected['active_warps'], 1)
            self.assertEqual(selected['anchored_sms'], 2)
            self.assertNotIn('events', load_trace(root, warps=[], include_events=False))
            self.assertEqual(load_trace(root, cta=[2, 0, 0])['total_events'], 0)
            # Unknown site in another CTA proves pass 2 skips that slab.
            raw = bytearray((root / 'trace.bin').read_bytes())
            raw[2 * 160 + 32] |= 63
            (root / 'trace.bin').write_bytes(raw)
            self.assertEqual(load_trace(root, cta=[0, 0, 0], sm=7)['events'], selected['events'])
            with self.assertRaisesRegex(ValueError, 'Unknown site_id'):
                load_trace(root)

    def test_foreign_cta_inline_anchor_changes_selected_timestamp(self) -> None:
        report = dict(kernel='anchor', capacity_per_warp=4, warp_slab_bytes=64, warp_header_bytes=32,
                      warp_record_bytes=8, sites=[dict(site_id=1, phase='mark'), dict(site_id=2, phase='sync')])
        raw = bytearray(128)
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 7, 1400, 300, 0)
        struct.pack_into('<II', raw, 32, (140 << 6) | 1, 0)
        struct.pack_into('<QIIQII', raw, 64, 1020, 120, 7, 1300, 250, 0)
        struct.pack_into('<IIII', raw, 96, (150 << 6) | 2, 1100, 150, 0)
        with_foreign = decode_standalone_buffer(raw, report, grid=GRID, block=(32, 1, 1), cta_filter=(0, 0, 0))
        isolated = decode_standalone_buffer(raw[:64], report, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(with_foreign['events'][0]['ts_ns'], 1073)
        self.assertEqual(isolated['events'][0]['ts_ns'], 1080)

    def test_work_reduction_is_single_pass_and_sync_only_is_idle(self) -> None:
        raw = bytearray(3 * 48)
        for index, (entry, exit_ns) in enumerate([(1000, 3000), (3000, 5000), (4000, 6000)]):
            struct.pack_into('<QIIQII', raw, index * 48, entry, entry, 0, exit_ns, exit_ns, 48)
        struct.pack_into('<IIII', raw, 32, (1100 << 6) | 1, 1100, 1100, 0)
        struct.pack_into('<II', raw, 80, (3200 << 6) | 2, 0)
        struct.pack_into('<IIII', raw, 128, (4100 << 6) | 2, 0, (4200 << 6) | 1, 4200)
        report = dict(kernel='anchors', capacity_per_warp=2, warp_slab_bytes=48, warp_header_bytes=32,
                      warp_record_bytes=8, backend='standalone_sm_clock',
                      sites=[dict(site_id=1, phase='sync'), dict(site_id=2, phase='mark')])
        scan = StandaloneScan(raw, report, (3, 1, 1), (32, 1, 1))
        headers = scan.headers
        with patch.object(scan, 'warps', wraps=scan.warps) as read, patch.object(scan, 'headers') as indexed:
            indexed.__getitem__.side_effect = headers.__getitem__
            summary = collect_trace(scan)
        read.assert_called_once()
        indexed.__iter__.assert_not_called()
        self.assertEqual(indexed.__getitem__.call_count, scan.num_warps)
        self.assertEqual(summary['schema_version'], 2)
        self.assertEqual(summary['fidelity']['truncated_sync_warps'], 1)
        self.assertEqual(summary['fidelity']['status'], 'incomplete')
        self.assertEqual(summary['cta_work']['idle_ctas'], 1)
        self.assertEqual(summary['cta_work']['co_residency_peaks'], {'2': 1})
        self.assertIsNone(collect_trace(scan, cta_filter=(0, 0, 0))['cta_work']['co_residency_peaks'])

    def test_guard_slot_sync_and_empty_summary(self) -> None:
        report = dict(kernel='guard', capacity_per_warp=4, warp_slab_bytes=72, warp_header_bytes=32,
                      warp_record_bytes=8, overflow_mode='ring', sites=[
                          dict(site_id=1, name='loop', phase='start'), dict(site_id=2, name='loop', phase='end'),
                          dict(site_id=3, phase='mark'), dict(site_id=4, phase='sync')])
        raw = bytearray(72)
        empty = summarize_standalone_buffer(raw, report, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(empty['clock_bounds'], dict(min_ts_ns=None, max_ts_ns=None, kernel_span_ns=0))
        self.assertIsNone(empty['cta_summary']['median_cta'])
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 0, 1100, 200, 40)
        for slot, (word, payload) in enumerate([((150 << 6) | 2, 0), ((110 << 6) | 1, 0),
                                                ((120 << 6) | 3, 0), ((130 << 6) | 4, 1030), (130, 0)]):
            struct.pack_into('<II', raw, 32 + slot * 8, word, payload)
        summary = summarize_standalone_buffer(raw, report, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(summary['inline_sync_anchors'], 1)
        self.assertEqual(summary['total_events'], 3)
        self.assertEqual(summary['phase_stats']['loop']['p50_ns'], 40)
        self.assertEqual(summary['ring_wrapped_warps'], 1)

    def test_sync_free_ring_skips_empty_slots_after_wrapping(self) -> None:
        report = dict(kernel='ring', capacity_per_warp=4, warp_slab_bytes=64, warp_header_bytes=32,
                      warp_record_bytes=8, overflow_mode='ring', sites=[
                          dict(site_id=1, name='loop', phase='start'), dict(site_id=2, name='loop', phase='end')])
        raw = bytearray(64)
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 0, 1100, 200, 48)
        struct.pack_into('<II', raw, 48, (120 << 6) | 1, 0)
        struct.pack_into('<II', raw, 32, (150 << 6) | 2, 0)
        scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
        warp, = scan.warps()
        self.assertTrue(warp.wrapped)
        self.assertFalse(warp.overflow)
        self.assertEqual(warp.event_count, 2)
        self.assertEqual([(row.start, row.end, row.cycles) for row in warp.ranges], [(1020, 1050, 30)])

    def test_sparse_mmap_warp_is_zero_copy_and_releases_view_before_yield(self) -> None:
        slab = 16 * 1024 * 1024
        report = dict(kernel='sparse', capacity_per_warp=(slab - 32) // 8, warp_slab_bytes=slab,
                      warp_header_bytes=32, warp_record_bytes=8, sites=[dict(site_id=1, phase='mark')])
        with mmap(-1, slab) as raw:
            struct.pack_into('<QIIQII', raw, 0, 1000, 100, 0, 1032, 132, 40)
            struct.pack_into('<II', raw, 32, (110 << 6) | 1, 0)
            scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
            warps = scan.warps(include_events=True)
            tracemalloc.start()
            try:
                for warp in warps:
                    self.assertEqual([event.timestamp for event in warp.events], [1010])
                    break
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 256 * 1024)
            struct.pack_into('<II', raw, 32, (110 << 6) | 63, 0)
            with self.assertRaisesRegex(ValueError, 'Unknown site_id 63'):
                next(scan.warps())
        # The iterator stays suspended until after the mmap closes.
        warps.close()

    def test_stop_sink_detects_dropped_events_and_preserves_neighbor(self) -> None:
        capacity = 4
        limit_bytes = 32 + 8 * capacity
        block = (32, 1, 1)
        epoch = (1 << 32) + 1000
        neighbor_header = (epoch + 500, 1000, 8, epoch + 700, 1200, 0)
        for layout, straddle, dropped, expected_overflow in (
            ('bounded', False, False, 0), ('bounded', False, True, 1),
            ('bounded', True, False, 0), ('bounded', True, True, 1),
            ('legacy', False, False, 1),
        ):
            with self.subTest(layout=layout, straddle=straddle, dropped=dropped):
                padding = (24 if straddle else 8) if layout == 'bounded' else 0
                slab = limit_bytes + padding
                sites = [dict(site_id=1, name='point', phase='mark', payload_register=5)]
                if straddle:
                    sites.append(dict(site_id=2, name='anchor', phase='sync'))
                else:
                    pass
                report = dict(kernel='stop', capacity_per_warp=capacity, warp_slab_bytes=slab, warp_header_bytes=32,
                              warp_record_bytes=8, overflow_mode='stop', sites=sites)
                raw = bytearray(2 * slab)
                struct.pack_into('<QIIQII', raw, 0, epoch, 100, 7, epoch + 260, 200, 0)
                struct.pack_into('<QIIQII', raw, slab, *neighbor_header)
                retained_marks = capacity - int(straddle)
                for slot in range(retained_marks):
                    struct.pack_into('<II', raw, 32 + 8 * slot, ((110 + 10 * slot) << 6) | 1, slot + 10)
                if straddle:
                    sync_ts = epoch + 80
                    struct.pack_into('<IIII', raw, limit_bytes - 8, (140 << 6) | 2,
                                     sync_ts & 0xFFFFFFFF, 140, sync_ts >> 32)
                else:
                    pass
                if dropped and straddle:
                    # A dropped sync fills the last two slots after the retained continuation.
                    struct.pack_into('<IIII', raw, limit_bytes + 8, (150 << 6) | 2, 1120, 150, 1)
                elif dropped:
                    # An unknown site ID in the sink must never be decoded as an event.
                    struct.pack_into('<I', raw, limit_bytes, (150 << 6) | 63)
                else:
                    pass
                scan = StandaloneScan(raw, report, GRID, block)
                self.assertEqual(scan.headers[1], neighbor_header)
                full = decode_standalone_buffer(raw, report, grid=GRID, block=block)
                summary = summarize_standalone_buffer(raw, report, grid=GRID, block=block)
                self.assertEqual(full['overflow_warps'], expected_overflow)
                self.assertEqual(summary['overflow_warps'], expected_overflow)
                self.assertEqual(full['active_warps'], 2)
                self.assertEqual(full['total_events'], retained_marks)
                self.assertEqual([event['payload'] for event in full['events']], list(range(10, 10 + retained_marks)))
                self.assertEqual(full['inline_sync_anchors'], int(straddle))
                if straddle:
                    self.assertEqual(struct.unpack_from('<II', raw, limit_bytes), (140, sync_ts >> 32))
                    self.assertEqual([event['ts_ns'] for event in full['events']], [epoch + 20, epoch + 40, epoch + 60])
                else:
                    pass
                if dropped:
                    with tempfile.TemporaryDirectory() as directory:
                        output = Path(directory) / 'stop.pftrace'
                        counts = write_pftrace_from_buffer(raw, report, output, grid=GRID, block=block)
                        self.assertEqual(len(messages(fields(output.read_bytes()), 1)), counts['packets'])
                else:
                    pass

    def test_legacy_stop_final_sync_without_continuation_overflows(self) -> None:
        capacity = 2
        slab = 32 + 8 * capacity
        block = (32, 1, 1)
        raw = bytearray(2 * slab)
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 7, 1200, 300, 0)
        struct.pack_into('<IIII', raw, 32, (120 << 6) | 1, 0, (140 << 6) | 2, 1040)
        # The second warp starts exactly where the missing continuation would be.
        struct.pack_into('<QIIQII', raw, slab, 2000, 1000, 8, 2200, 1200, 0)
        report = dict(kernel='legacy', capacity_per_warp=capacity, warp_slab_bytes=slab,
                      warp_header_bytes=32, warp_record_bytes=8, overflow_mode='stop',
                      sites=[dict(site_id=1, phase='mark'), dict(site_id=2, phase='sync')])
        for decode in (decode_standalone_buffer, summarize_standalone_buffer):
            with self.subTest(decode=decode.__name__):
                result = decode(raw, report, grid=GRID, block=block)
                self.assertEqual(result['overflow_warps'], 1)
                self.assertEqual(result['inline_sync_anchors'], 0)
                self.assertEqual(result['active_warps'], 2)
                self.assertEqual(result['total_events'], 1)

    def test_pftrace_wire_slices_instants_and_hierarchy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root, 'ring')
            decoded = load_trace(root, cta=[0, 0, 0], sm=7)
            binary = root / 'out.pftrace'
            zipped = root / 'out.pftrace.gz'
            write_pftrace_from_dir(root, binary, cta=[0, 0, 0], sm=7)
            raw, report, _launch = capture_bytes('ring')
            counts = write_pftrace_from_buffer(raw, report, zipped, grid=GRID, block=BLOCK,
                                               cta_filter=(0, 0, 0), sm_filter={7})
            self.assertEqual(gzip.decompress(zipped.read_bytes()), binary.read_bytes())
            packets = messages(fields(binary.read_bytes()), 1)
            self.assertEqual(len(packets), counts['packets'])
            self.assertEqual(packets[0][13], [1])
            interning, = messages(packets[0], 12)
            tables = {kind: {r[1][0]: r[2][0].decode() for r in messages(interning, kind)} for kind in (1, 2, 3)}
            self.assertEqual(tables[1], {1: 'aiket'})
            self.assertTrue({'A', 'B', 'warp_lifetime', 'anchor', 'point'} <= set(tables[2].values()))
            self.assertEqual(tables[3], {1: 'payload', 2: 'cycles'})
            tracks: dict[int, str] = {}
            stacks: dict[int, list[tuple[str, int, int, int | None]]] = defaultdict(list)
            previous: dict[int, int] = defaultdict(int)
            slices = []
            instants = []
            for packet in packets:
                self.assertEqual(packet[10], [1])
                for desc in messages(packet, 60):
                    uuid = desc[1][0]
                    name = desc[2][0].decode()
                    if 3 in desc:
                        proc, = messages(desc, 3)
                        self.assertEqual(proc[6], [b'SM 7'])
                    elif 4 in desc:
                        thread, = messages(desc, 4)
                        self.assertEqual(thread[5], [b'CTA (0,0,0) W0'])
                        self.assertEqual(tracks[desc[5][0]], 'SM 7')
                        self.assertEqual(thread[1], desc[5])
                    else:
                        self.assertEqual(tracks[desc[5][0]], 'CTA (0,0,0) W0')
                    self.assertNotIn(uuid, tracks)
                    tracks[uuid] = name
                for event in messages(packet, 11):
                    self.assertEqual(packet[13], [2])
                    track, time, kind = event[11][0], packet[8][0], event[9][0]
                    self.assertIn(track, tracks)
                    self.assertGreaterEqual(time, previous[track])
                    previous[track] = time
                    if kind == 2:
                        name, start, payload, cycles = stacks[track].pop()
                        slices.append((name, start, time, payload, cycles))
                        continue
                    else:
                        self.assertEqual(event[3], [1])
                    name = tables[2][event[10][0]]
                    annotations = {tables[3][row[1][0]]: row[3][0] for row in messages(event, 4)}
                    if kind == 1:
                        stacks[track].append((name, time, annotations.get('payload', 0), annotations.get('cycles')))
                    else:
                        self.assertEqual(kind, 3)
                        instants.append((name, time, annotations['payload']))
            self.assertFalse(any(stacks.values()))
            self.assertGreater(len(tracks), 2)
            expected = [(r['name'], r['start_ns'], r['end_ns'], r['payload'], r['duration_sm_cycles']) for r in decoded['ranges']]
            expected.extend(('warp_lifetime', w['start_ns'], w['end_ns'], 0, None) for w in decoded['warp_lifetimes'])
            self.assertCountEqual(slices, expected)
            self.assertCountEqual(instants, [(e['name'], e['ts_ns'], e['payload']) for e in decoded['events'] if e['phase'] == 'mark'])

    def test_direct_track_writer_packets_are_immediately_visible(self) -> None:
        stream = BytesIO()
        writer = TrackWriter(stream)
        writer.begin_rank(['phase'], None)
        prefix = stream.getvalue()
        uuid, timestamp = 4096, 2**60

        def event_packet(kind: int, body: bytes) -> bytes:
            event = uint(9, kind) + uint(11, uuid) + body
            return message(1, uint(10, 1) + uint(8, timestamp) + uint(13, 2) + message(11, event))

        writer.event(uuid, timestamp, 1, 'phase', payload=4095, cycles=0)
        prefix += event_packet(1, uint(3, 1) + uint(10, 2)
                               + message(4, uint(1, 1) + uint(3, 4095)) + message(4, uint(1, 2) + uint(3, 0)))
        self.assertEqual(stream.getvalue(), prefix)
        writer.counter_event(uuid, timestamp, -1)
        prefix += event_packet(4, uint(30, 0))
        self.assertEqual(stream.getvalue(), prefix)
        writer.counter_event(uuid, timestamp, -0.0)
        prefix += event_packet(4, varint(44 << 3 | 1) + struct.pack('<d', -0.0))
        self.assertEqual(stream.getvalue(), prefix)
        writer.named_slice_event(uuid, timestamp, 1, 'λ' * 70)
        prefix += event_packet(1, uint(3, 1) + message(23, ('λ' * 70).encode()))
        self.assertEqual(stream.getvalue(), prefix)

    def test_buffer_export_and_short_writes_match_independent_wire_bytes(self) -> None:
        capacity = 6000
        slab = 32 + 8 * capacity
        report = dict(kernel='chunks', capacity_per_warp=capacity, warp_slab_bytes=slab,
                      warp_header_bytes=32, warp_record_bytes=8,
                      sites=[dict(site_id=1, name='phase', phase='start', payload_ur=0),
                             dict(site_id=2, name='phase', phase='end')])
        raw = bytearray(slab)
        struct.pack_into('<QIIQII', raw, 0, 100_000, 100, 7, 100_000 + capacity, 100 + capacity, slab)
        for i in range(capacity):
            struct.pack_into('<II', raw, 32 + i * 8, (100 + i) << 6 | (1 + i % 2), i + 4095)
        shape = (1, 1, 1), (32, 1, 1)
        scan = StandaloneScan(raw, report, *shape)

        def packet(body: bytes) -> bytes:
            return message(1, uint(10, 1) + body)

        def event(timestamp: int, kind: int, body: bytes = b'') -> bytes:
            return packet(uint(8, timestamp) + uint(13, 2) + message(11, uint(9, kind) + uint(11, 2) + body))

        entries = [(1, 1, b'aiket'), (3, 1, b'payload'), (3, 2, b'cycles'),
                   (2, 1, b'warp_lifetime'), (2, 2, b'phase')]
        names = b''.join(message(field, uint(1, iid) + message(2, name)) for field, iid, name in entries)
        expected = bytearray(packet(uint(13, 1) + message(12, names)))
        expected += packet(message(60, uint(1, 1) + message(2, b'SM 7')
                                   + message(3, uint(1, 1) + message(6, b'SM 7'))))
        thread = b'CTA (0,0,0) W0'
        expected += packet(message(60, uint(1, 2) + message(2, thread) + uint(5, 1)
                                   + message(4, uint(1, 1) + uint(2, 2) + message(5, thread))))
        expected += event(100_000, 1, uint(3, 1) + uint(10, 1))
        for i in range(0, capacity, 2):
            annotations = message(4, uint(1, 1) + uint(3, i + 4095)) + message(4, uint(1, 2) + uint(3, 1))
            expected += event(100_000 + i, 1, uint(3, 1) + uint(10, 2) + annotations)
            expected += event(100_001 + i, 2)
        expected += event(100_000 + capacity, 2)
        self.assertGreater(len(expected), 65536)
        short = ShortTraceStream()
        writer = TrackWriter(cast(BinaryIO, short))
        writer.scan(scan, None, None, None, 0, None)
        self.assertEqual(short.received.getvalue(), expected)
        counts = writer.counts()

        warp, = scan.warps()
        stream = BytesIO()
        writer = TrackWriter(stream)
        writer.begin_rank(['phase'], None)
        writer.warp(warp.sm, warp.cta, warp.local, (warp.entry, warp.exit), warp.ranges, [], 0)
        self.assertEqual(stream.getvalue(), expected)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'out.pftrace'
            self.assertEqual(write_pftrace_from_buffer(raw, report, output, grid=shape[0], block=shape[1]), counts)
            self.assertEqual(output.read_bytes(), expected)

    def test_writer_retains_only_unwritten_bytes_after_flush_error(self) -> None:
        payload = message(12, b'a' * 10000)
        expected = message(1, uint(10, 0) + payload)
        attr_blocking = BlockingIOError(EAGAIN, 'stream interrupted')
        attr_blocking.characters_written = 3
        for failure, partial in (
            (None, 0),
            (0, 0),
            (OSError('stream interrupted'), 0),
            (BlockingIOError(EAGAIN, 'stream interrupted'), 0),
            (BlockingIOError(EAGAIN, 'stream interrupted', 17), 17),
            (attr_blocking, 3),
        ):
            with self.subTest(failure=failure, partial=partial):
                short = ShortTraceStream()
                writer = TrackWriter(cast(BinaryIO, short))
                write = short.write

                def interrupted(data: bytes | bytearray | memoryview) -> int | None:
                    if not short.received.tell():
                        return write(data)
                    elif isinstance(failure, BlockingIOError):
                        if partial:
                            write(data[:partial])
                        else:
                            pass
                        raise failure
                    elif isinstance(failure, OSError):
                        raise failure
                    else:
                        return failure

                expected_exc = BlockingIOError if isinstance(failure, BlockingIOError) else OSError
                error = 'stream interrupted' if isinstance(failure, OSError) else 'Short write on trace stream'
                with patch.object(short, 'write', side_effect=interrupted), self.assertRaisesRegex(expected_exc, error):
                    writer.packet(payload)
                written = 4096 + partial
                self.assertEqual(short.received.getvalue(), expected[:written])
                writer.flush()
                self.assertEqual(short.received.getvalue(), expected)

        # Descriptor and event counts remain accurate when their immediate flush raises and later recovers.
        short = ShortTraceStream()
        writer = TrackWriter(cast(BinaryIO, short))
        orig_write = short.write
        fail_once = BlockingIOError(EAGAIN, 'stream interrupted')
        fail_once.characters_written = 3
        with patch.object(short, 'write', side_effect=lambda data: (orig_write(data[:3]), (_ for _ in ()).throw(fail_once))):
            with self.assertRaises(BlockingIOError):
                writer.descriptor(1, 'SM 0', b'')
        writer.flush()
        with patch.object(short, 'write', side_effect=lambda data: (orig_write(data[:3]), (_ for _ in ()).throw(fail_once))):
            with self.assertRaises(BlockingIOError):
                writer.counter_event(1, 1000, 42)
        writer.flush()
        self.assertEqual(writer.counts(), {'packets': 2, 'track_events': 1, 'tracks': 1})
        self.assertEqual(len(messages(fields(short.received.getvalue()), 1)), 2)

    def test_scan_flushes_complete_packets_after_decode_error(self) -> None:
        report = dict(kernel='broken', capacity_per_warp=2, warp_slab_bytes=48, warp_header_bytes=32,
                      warp_record_bytes=8, sites=[dict(site_id=1, phase='mark', name='point')])
        raw = bytearray(96)
        struct.pack_into('<QIIQII', raw, 0, 1000, 100, 0, 1032, 132, 40)
        struct.pack_into('<QIIQII', raw, 48, 2000, 200, 1, 2032, 232, 40)
        struct.pack_into('<II', raw, 32, (110 << 6) | 1, 0)
        struct.pack_into('<II', raw, 80, (210 << 6) | 63, 0)
        scan = StandaloneScan(raw, report, (2, 1, 1), (32, 1, 1))
        stream = BytesIO()
        writer = TrackWriter(stream)
        with self.assertRaisesRegex(ValueError, 'Unknown site_id 63 at warp 1'):
            writer.scan(scan, None, None, None, 0, None)
        prefix = stream.getvalue()
        packets = messages(fields(prefix), 1)
        self.assertEqual(len(packets), 6)
        self.assertEqual([packet[8][0] for packet in packets if 11 in packet], [1000, 1010, 1032])
        self.assertEqual([messages(packet, 11)[0][9][0] for packet in packets if 11 in packet], [1, 3, 2])
        writer.event(2, 1033, 2)
        last_event = uint(9, 2) + uint(11, 2)
        self.assertEqual(stream.getvalue(), prefix + message(1, uint(10, 1) + uint(8, 1033)
                                                             + uint(13, 2) + message(11, last_event)))

    def test_cli_and_direct_binary_merge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ranks = [root / 'rank0', root / 'rank1']
            for i, path in enumerate(ranks):
                save_capture(path, rank=i)
            summary_file = ranks[0] / 'summary.json'
            cli('decode', ranks[0] / 'trace.bin', '--meta', ranks[0] / 'patched.json',
                '--launch', ranks[0] / 'launch.json', '--summary', summary_file)
            for target in (ranks[0], summary_file, ranks[0] / 'trace.bin'):
                self.assertIn('56 / 20', cli('show', target))
            local = root / 'cta.pftrace'
            cli('export', ranks[0], '-o', local, '--cta', '0,0,0', '--sm', '7')
            self.assertTrue(local.read_bytes())
            out = root / 'merged.pftrace'
            summary_path = root / 'merged.json'
            self.assertIn('Multi-GPU', cli('merge', *ranks, '--pftrace', out, '--summary', summary_path))
            summary = json.loads(summary_path.read_text())
            for name, stats in summary['combined_phase_stats'].items():
                times = sorted(row['duration_ns'] for rank in ranks for row in load_trace(rank)['ranges']
                               if row['name'] == name)
                self.assertEqual((stats['count'], stats['median_ns']), (len(times), times[len(times) // 2]))
            self.assertNotIn('traces', summary)
            packets = messages(fields(out.read_bytes()), 1)
            names = [d[2][0] for p in packets for d in messages(p, 60) if 3 in d]
            self.assertCountEqual(names, [b'Rank 0 SM 7', b'Rank 1 SM 7', b'Rank 0 SM 8', b'Rank 1 SM 8'])
            starts = [min(p[8][0] for p in packets if 11 in p and p[10] == [seq]) for seq in (1, 2)]
            self.assertEqual(starts, [0, 300])
            # A saved summary suffices on its own.
            (ranks[0] / 'trace.bin').unlink()
            self.assertIn('56 / 20', cli('show', ranks[0]))

    def test_selected_json_and_binary_exports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            selected = root / 'selection.json'
            summary = root / 'summary.json'
            timeline = root / 'cta.pftrace.gz'
            cli('export', root, '--json', selected, '-o', timeline, '--cta', '0,0,0', '--sm', '7', '--include-events')
            self.assertEqual(json.loads(selected.read_text()), load_trace(root, cta=(0, 0, 0), sm=7))
            exported = gzip.decompress(timeline.read_bytes())
            raw = root / 'trace.bin.gz'
            raw.write_bytes(gzip.compress((root / 'trace.bin').read_bytes()))
            cli('decode', raw, '--pftrace', timeline, '--summary', summary, '--json', selected,
                '--cta', '0,0,0', '--sm', '7')
            self.assertEqual(gzip.decompress(timeline.read_bytes()), exported)
            rows = load_trace(root, cta=(0, 0, 0), sm=7, include_events=False)
            self.assertEqual(json.loads(selected.read_text()), rows)
            self.assertEqual(json.loads(summary.read_text()),
                             {k: v for k, v in rows.items() if k not in ('ranges', 'warp_lifetimes')})

    def test_decode_command_supports_raw_capture_options(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, report, launch = capture_bytes('stop')
            buffer = root / 'trace.bin'
            meta = root / 'sites.json'
            selection = root / 'selection.json'
            summary = root / 'summary.json'
            timeline = root / 'trace.pftrace'
            buffer.write_bytes(raw)
            meta.write_text(json.dumps(report))
            proc = subprocess.run([sys.executable, '-m', 'aiket', 'decode', buffer, meta, '--grid', *map(str, GRID),
                                   '--block', *map(str, BLOCK), '--sm-clock-mhz', '1980', '--sm', '8',
                                   '--summary', summary, '--json', selection, '--include-events', '--pftrace', timeline],
                                  capture_output=True, text=True, check=True)
            self.assertIn('Standalone Trace Summary', proc.stdout)
            self.assertEqual(json.loads(summary.read_text())['active_warps'], 1)
            expected = decode_standalone_buffer(raw, report, grid=GRID, block=BLOCK,
                                                sm_clock_mhz=1980, sm_filter={8})
            self.assertEqual(json.loads(selection.read_text())['events'], expected['events'])
            self.assertIn(b'SM 8', timeline.read_bytes())

    def test_profile_copies_external_report_and_keeps_original_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            out = root / 'output'
            raw, report, launch = capture_bytes('ring')
            patched, splice_report = spliced_fixture(capacity=cast(int, report['capacity_per_warp']), overflow_mode='ring')
            (root / 'patched.cubin').write_bytes(patched)
            report['kernel'] = splice_report['kernel']
            report['appended_param_ordinal'] = splice_report['appended_param_ordinal']
            external_meta = root / 'external.json'
            external_meta.write_text(json.dumps(report))

            def capture_command(command: list[str], *, env: dict[str, str], check: bool) -> None:
                self.assertEqual(env['AIKET_SLAB_BYTES'], str(report['warp_slab_bytes']))
                ranks = Path(env['AIKET_TRACE_DIR'])
                (ranks / 'trace_only.bin').write_bytes(raw)
                (ranks / 'launch_only.json').write_text(json.dumps(launch))

            with patch('aiket.profile.build_injector_library', return_value=root / 'inject.so'), patch(
                'aiket.profile.subprocess.run', side_effect=capture_command
            ):
                run_standalone_profile(root / 'patched.cubin', external_meta, ['demo'], out_dir=out)
                summary = collect_and_write_outputs(out)
            self.assertEqual((out / 'patched.json').read_bytes(), external_meta.read_bytes())
            self.assertEqual((out / 'trace.bin').read_bytes(), raw)
            self.assertEqual(load_trace(out)['phase_stats'], summary['phase_stats'])
            self.assertEqual(list((out / 'ranks').iterdir()), [])
            self.assertEqual({p.name for p in out.iterdir() if p.is_file()},
                             {'trace.bin', 'launch.json', 'patched.json', 'summary.json'})

    def test_profile_rejects_stale_slab_stride_before_launch(self) -> None:
        for arch, cta_dims in ((90, (32, 1, 1)), (120, None)):
            with self.subTest(arch=arch, cta_dims=cta_dims), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                cubin, meta = root / 'patched.cubin', root / 'patched.json'
                patched, report = spliced_fixture(arch, cta_dims)
                cubin.write_bytes(patched)
                self.assertEqual(report['warp_slab_bytes'], 552)
                meta.write_text(json.dumps({**report, 'warp_slab_bytes': 544}))
                with (patch('aiket.profile.build_injector_library') as build,
                      patch('aiket.profile.subprocess.run') as launch,
                      self.assertRaisesRegex(ValueError, 'INIT slab stride mismatch.*552.*544')):
                    run_standalone_profile(cubin, meta, ['demo'], out_dir=root / 'output')
                build.assert_not_called()
                launch.assert_not_called()

    def test_compact_profile_outputs_single_and_multi(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            out = Path(directory)
            save_capture(out)
            trace = out / 'trace.bin'
            ranks = out / 'ranks'
            ranks.mkdir()
            summary = collect_and_write_outputs(out)
            self.assertEqual(summary, json.loads((out / 'summary.json').read_text()))
            self.assertEqual({p.name for p in out.iterdir() if p.is_file()},
                             {'trace.bin', 'launch.json', 'patched.json', 'summary.json'})
            for i in range(2):
                raw, report, launch = capture_bytes('stop', i)
                (ranks / f'trace_{i}.bin').write_bytes(raw)
                (ranks / f'launch_{i}.json').write_text(json.dumps(launch))
            summary = collect_and_write_outputs(out, emit_pftrace=True)
            self.assertEqual(summary['rank_count'], 2)
            self.assertEqual(json.loads((out / 'summary.json').read_text()), summary)
            self.assertTrue(trace.samefile(ranks / 'trace_0.bin'))
            self.assertEqual({p.name for p in out.iterdir() if p.is_file()},
                             {'trace.bin', 'launch.json', 'patched.json', 'summary.json', 'trace.pftrace'})
            timeline = (out / 'trace.pftrace').read_bytes()
            packets = messages(fields(timeline), 1)
            self.assertEqual(sum(e[9] == [3] for p in packets for e in messages(p, 11)), 16)
            selected = out / 'cta.json'
            output = cli('export', out, '-o', out / 'all.pftrace', '--json', selected, '--include-events')
            self.assertIn('trace_0.bin', output)
            self.assertEqual(json.loads(selected.read_text()), load_trace(out))
            self.assertEqual(json.loads(selected.read_text())['launch_meta']['rank'], 0)
            self.assertEqual((out / 'all.pftrace').read_bytes(), timeline)
            self.assertEqual(write_merged_pftrace([out], out / 'api.pftrace'), summary)
            self.assertEqual((out / 'api.pftrace').read_bytes(), timeline)
            export_report(out, out / 'multi.html')
            html = (out / 'multi.html').read_text()
            captures = json.loads(report_json(html, 'capture-data'))
            self.assertEqual([c['rank'] for c in captures], [0, 1])
            self.assertNotEqual(captures[0]['origin'], captures[1]['origin'])
            self.assertEqual([c['blocks'][0]['id'] for c in captures], ['cta-0-0', 'cta-1-0'])
            with self.assertRaisesRegex(ValueError, 'single capture'):
                export_report(out, out / 'multi.html', timings={'rounds': 2})
