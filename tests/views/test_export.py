from __future__ import annotations

import gzip
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from errno import EAGAIN
from io import BytesIO, RawIOBase
from pathlib import Path
from typing import BinaryIO, cast
from unittest.mock import patch

from aiket import load_trace
from aiket.analysis.decode import StandaloneScan, decode_standalone_buffer
from aiket.views.pftrace import TrackWriter, message, uint, varint, write_pftrace_from_buffer, write_pftrace_from_dir
from tests.fixtures.capture import BLOCK, GRID, capture_bytes, cli, save_capture, warp_slab
from tests.fixtures.perfetto import fields, messages


class ShortTraceStream(RawIOBase):
    def __init__(self) -> None:
        super().__init__()
        self.received = BytesIO()

    def write(self, data: bytes | bytearray | memoryview) -> int:
        return self.received.write(data[:4096])


class ExportTests(unittest.TestCase):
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

    def test_zero_payload_and_adjacent_nested_ranges_on_the_wire(self) -> None:
        sites = [
            dict(site_id=1, name='Outer', phase='start', has_payload=True),
            dict(site_id=2, name='Outer', phase='end'),
            dict(site_id=3, name='Inner', phase='start'),
            dict(site_id=4, name='Inner', phase='end'),
            dict(site_id=5, name='Crossing', phase='start', has_payload=True),
            dict(site_id=6, name='Crossing', phase='end'),
            dict(site_id=7, name='Tile', phase='mark', has_payload=True),
            dict(site_id=8, name='Done', phase='mark'),
        ]
        raw = warp_slab(16, 7, (1000, 100), (1100, 200), [
            (1, 110, 0), (3, 110, 0), (5, 115, 3), (4, 120, 0), (3, 120, 0),
            (7, 120, 0), (8, 121, 0), (4, 125, 0), (2, 130, 0), (6, 140, 0),
            (1, 150, 1),  # No matching end. Do not close this range at warp exit.
        ])
        report = dict(kernel='events', capacity_per_warp=16, warp_slab_bytes=len(raw),
                      warp_header_bytes=32, warp_record_bytes=8, sites=sites)
        scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
        stream = BytesIO()
        TrackWriter(stream).scan(scan, None, None, None, 0, None)
        packets = messages(fields(stream.getvalue()), 1)
        interned, = messages(packets[0], 12)
        names = {row[1][0]: row[2][0] for row in messages(interned, 2)}
        keys = {row[1][0]: row[2][0] for row in messages(interned, 3)}
        tracks: dict[int, list[tuple[int, int, bytes | None, dict[bytes, int]]]] = defaultdict(list)
        for packet in packets:
            for event in messages(packet, 11):
                name = cast(bytes, names[event[10][0]]) if 10 in event else None
                args = {cast(bytes, keys[row[1][0]]): int(row[3][0]) for row in messages(event, 4)}
                tracks[int(event[11][0])].append((int(packet[8][0]), int(event[9][0]), name, args))
        self.assertEqual(list(tracks.values()), [
            [(1000, 1, b'warp_lifetime', {}),
             (1010, 1, b'Outer', {b'payload': 0, b'cycles': 20}),
             (1010, 1, b'Inner', {b'cycles': 10}),
             (1020, 2, None, {}),
             (1020, 1, b'Inner', {b'cycles': 5}),
             (1020, 3, b'Tile', {b'payload': 0}),
             (1021, 3, b'Done', {}),
             (1025, 2, None, {}),
             (1030, 2, None, {}),
             (1100, 2, None, {})],
            [(1015, 1, b'Crossing', {b'payload': 3, b'cycles': 25}), (1040, 2, None, {})],
        ])

    def test_dispatch_and_alternative_tasks_share_a_return_without_instants(self) -> None:
        sites = [('dispatch', 'push'), ('selected', 'pop'), ('load', 'push'),
                 ('compute', 'push'), ('return', 'pop')]
        raw = warp_slab(16, 7, (1000, 100), (1100, 200), [
            (1, 101, 0), (2, 105, 0), (3, 107, 0), (5, 127, 0),
            (1, 130, 0), (5, 135, 0),  # Padding goes straight to the shared return.
            (1, 140, 0), (2, 145, 0), (4, 147, 0), (5, 190, 0),
        ])
        report = dict(kernel='worker', capacity_per_warp=16, warp_slab_bytes=len(raw),
                      warp_header_bytes=32, warp_record_bytes=8,
                      sites=[dict(site_id=i, name=name, phase=phase) for i, (name, phase) in enumerate(sites, 1)])
        scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
        warp, = scan.warps()
        self.assertEqual(warp.unmatched, 0)
        self.assertEqual([(r.name, r.cycles) for r in warp.ranges],
                         [('dispatch', 4), ('load', 20), ('dispatch', 5), ('dispatch', 5), ('compute', 43)])
        stream = BytesIO()
        TrackWriter(stream).scan(scan, None, None, None, 0, None)
        packets = messages(fields(stream.getvalue()), 1)
        kinds = [e[9][0] for packet in packets for e in messages(packet, 11)]
        self.assertEqual(kinds, [1] + [1, 2] * 5 + [2])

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
