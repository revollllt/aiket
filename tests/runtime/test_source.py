"""Round-trip the nvcc source recorder layout without a CUDA dependency."""
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiket import SourceTrace
from aiket.__main__ import main
from aiket.analysis.decode import Capture
from aiket.placement.lines import scan_source_markers
from aiket.instrumentation.source import instrument_source, nvcc_build_command


class SourceTraceTests(unittest.TestCase):
    def test_scoped_event_lowering_keeps_distinct_boundaries_and_source_lines(self) -> None:
        source = '''// enum class Event { Other };
enum class Unrelated : int { Red = 1 };
enum class Event {
    Outer, Inner, /* Skip, */ Done,
};
extern "C" __global__ void k(int tile) {
    const char* name = R"(enum class Event { Bad }; AIKET_BEGIN(Event::Bad))";
    AIKET_BEGIN(Event::Outer, pack(tile, 0));
    AIKET_BEGIN(Event :: Inner);
    do_work();
    AIKET_END(Event::Inner);
    AIKET_END(Event::Outer);
    AIKET_BEGIN(Event::Outer,
                __LINE__);
    AIKET_INSTANT(Event::Done, 0);
    AIKET_END(Event::Outer);
    AIKET_POINT("legacy");
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'k.cu'
            path.write_text(source)
            shadow, markers = instrument_source(path, 'k')
            ranges, points = scan_source_markers([path])
            self.assertEqual(path.read_text(), source)
        self.assertEqual([(m.name, m.phase) for m in markers],
                         [('Outer', 'start'), ('Inner', 'start'), ('Inner', 'end'), ('Outer', 'end'),
                          ('Outer', 'start'), ('Done', 'mark'), ('Outer', 'end'), ('legacy', 'mark')])
        self.assertEqual([(r.name, r.start_line, r.end_line) for r in ranges],
                         [('Inner', 9, 11), ('Outer', 8, 12), ('Outer', 13, 16)])
        self.assertEqual([(p.name, p.phase, p.payload_expr) for p in points],
                         [('Done', 'mark', '0'), ('legacy', 'mark', None)])
        self.assertIn('AIKET_DECLARE_SITE(6, "mark", "Done");', shadow)
        self.assertIn('AIKET_DECLARE_PAYLOAD(6);', shadow)
        self.assertIn('AIKET_MARK_PAYLOAD(1, (pack(tile, 0)))', shadow)
        self.assertIn('boundary<4, 5>(\n\n__LINE__)', shadow)
        self.assertIn('AIKET_MARK_PAYLOAD(6, (0))', shadow)

    def test_scoped_event_diagnostics_are_shared(self) -> None:
        declaration = 'enum class Event { A, B };'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'k.cu'
            for enum, body, reason in [
                ('', 'AIKET_BEGIN(Event::A);', 'unknown event type'),
                (declaration, 'AIKET_INSTANT(Event::C);', 'unknown event Event::C'),
                (declaration * 2, 'AIKET_INSTANT(Event::A);', 'ambiguous event type'),
                ('enum class Event { A, A };', 'AIKET_INSTANT(Event::A);', 'duplicate event member'),
                ('enum class Event { A = 1 };', 'AIKET_INSTANT(Event::A);', 'plain member names'),
                ('enum class Event : int { A };', 'AIKET_INSTANT(Event::A);', 'simple enum class'),
                ('#if DEBUG\n' + declaration + '\n#endif', 'AIKET_INSTANT(Event::A);', 'conditional compilation'),
                ('#define DECLARE \\\n' + declaration, 'AIKET_INSTANT(Event::A);', 'cannot use macros'),
                (declaration + '\n#define MARK() AIKET_INSTANT(Event::A)', 'MARK();', 'preprocessor macros'),
                ('void other() { ' + declaration + ' }', 'AIKET_INSTANT(Event::A);', 'out of scope'),
                ('', 'AIKET_INSTANT(Event::A); ' + declaration, 'before its first event'),
                (declaration, 'AIKET_BEGIN(A);', 'qualified event'),
                (declaration, 'AIKET_INSTANT("A");', 'qualified event'),
                (declaration, 'AIKET_BEGIN(Event::A); AIKET_END(Event::B);', 'unmatched end'),
                (declaration, 'AIKET_BEGIN(Event::A);', 'unclosed start'),
                (declaration, 'AIKET_BEGIN(Event::A); AIKET_BEGIN(Event::A);', 'already started'),
                (declaration, 'AIKET_INSTANT(Event::A); AIKET_BEGIN(Event::A);', 'both a range and an instant'),
                (declaration, 'AIKET_INSTANT(Event::A); AIKET_POINT("A");', 'ambiguous event label'),
                (declaration, 'AIKET_INSTANT(Event::A, a, b);', 'one payload'),
                (declaration, 'AIKET_INSTANT(Event::A, AIKET_INSTANT(Event::B));', 'nested marker call'),
            ]:
                path.write_text(enum + '\nextern "C" __global__ void k() {\n' + body + '\n}')
                error = r'k\.cu:\d+: .*' + reason
                with self.subTest(enum=enum, body=body):
                    with self.assertRaisesRegex(ValueError, error):
                        scan_source_markers([path])
                    with self.assertRaisesRegex(ValueError, error):
                        instrument_source(path, 'k')

    def test_scoped_event_budget_counts_static_calls(self) -> None:
        source = '''enum class Event { Work, Ready };
extern "C" __global__ void k(int n) {
    for (int i = 0; i < n; ++i) {
        AIKET_BEGIN(Event::Work, i);
        AIKET_END(Event::Work);
    }
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'k.cu'
            path.write_text(source + 'AIKET_INSTANT(Event::Ready);\n' * 61 + '}')
            ranges, points = scan_source_markers([path])
            self.assertEqual((len(ranges), len(points)), (1, 61))
            _, markers = instrument_source(path, 'k')
            self.assertEqual(len(markers), 63)
            path.write_text(source + 'AIKET_INSTANT(Event::Ready);\n' * 62 + '}')
            with self.assertRaisesRegex(ValueError, '63 static sites'):
                scan_source_markers([path])
            with self.assertRaisesRegex(ValueError, '63 static sites'):
                instrument_source(path, 'k')

    def test_save_source_capture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / 'probe.cubin'
            image.write_bytes(b'AIKET_SOURCE_CAPACITY:3\0AIKET_PAYLOAD:1\0AIKET_SITE:1:start:tile\0'
                              b'AIKET_SITE:2:end:tile\0AIKET_SITE:3:sync:anchor\0')
            trace = SourceTrace(image, kernel='probe', grid=(1, 1, 1), block=(16, 4, 1))
            slab = 32 + 5 * 8
            self.assertEqual(trace.nbytes, 2 * slab)
            raw = bytearray(trace.nbytes)
            # A sync starting in the last logical slot leaves the following slot for overflow.
            for warp in range(2):
                offset = warp * slab
                struct.pack_into('<QIIQII', raw, offset, 1024, 100, 7, 3072, 4196, 0)
                struct.pack_into('<IIII', raw, offset + 32, 132 << 6 | 1, 0xffffffff, 260 << 6 | 2, 0)
                struct.pack_into('<IIII', raw, offset + 48, 2148 << 6 | 3, 2048, 2148, 0)
            struct.pack_into('<I', raw, slab - 8, 1)
            output = Path(directory) / 'capture'
            summary = trace.save(output, raw)
            self.assertEqual(summary['backend'], 'source_sm_clock')
            self.assertEqual([site['has_payload'] for site in trace.report['sites']], [True, False, False])
            self.assertEqual(summary['inline_sync_anchors'], 2)
            self.assertEqual(summary['overflow_warps'], 1)
            self.assertEqual(summary['unmatched_events'], 0)
            with Capture.from_dir(output).scan() as scan:
                warps = list(scan.warps())
            self.assertEqual([warp.overflow for warp in warps], [True, False])
            for warp in warps:
                interval, = warp.ranges
                self.assertEqual((interval.cycles, interval.end - interval.start), (128, 64))
                self.assertEqual(interval.payload, 0xffffffff)

    def test_reject_missing_anchors_and_partial_warps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / 'probe.cubin'
            image.write_bytes(b'AIKET_SOURCE_CAPACITY:8\0AIKET_SITE:1:point:tile\0')
            with self.assertRaisesRegex(ValueError, 'whole number of warps'):
                SourceTrace(image, kernel='probe', grid=(1, 1, 1), block=(33, 1, 1))
            trace = SourceTrace(image, kernel='probe', grid=(1, 1, 1), block=(32, 1, 1))
            with self.assertRaisesRegex(ValueError, 'warp anchors'):
                trace.save(Path(directory) / 'capture', bytes(trace.nbytes))

    def test_named_markers_share_source_boundaries(self) -> None:
        source = r'''
extern "C" __global__ void tile(unsigned *values) {
    // AIKET_END("ignored")
    const char* literal = R"txt(} AIKET_POINT("ignored"))txt";
    AIKET_START("a", pack(tile_id, (slot + 1)));
    AIKET_START("b");
    AIKET_END("a"); AIKET_END("b");
    AIKET_START("a"); AIKET_END("a");
    AIKET_POINT("release", (tile_id << 8) | slot);
    AIKET_SYNC("middle");
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tile.cu'
            path.write_text(source)
            shadow, markers = instrument_source(path, 'tile')
            ranges, points = scan_source_markers([path])
            self.assertEqual(path.read_text(), source)
        self.assertEqual([r.name for r in ranges], ['a', 'b', 'a'])
        self.assertEqual([p.name for p in points], ['release', 'middle'])
        self.assertEqual(ranges[0].start_payload_expr, markers[0].payload)
        self.assertEqual(len(markers), 8)
        self.assertIn('unsigned *values, void* aiketTraceBuffer', shadow)
        self.assertEqual(shadow.count('AIKET_TRACE_SCOPE('), 1)
        self.assertIn('AIKET_MARK_PAYLOAD(1, (pack(tile_id, (slot + 1))))', shadow)
        self.assertIn('AIKET_SYNC_ANCHOR(8)', shadow)

    def test_adjacent_end_start_keeps_both_ids_and_payload_line(self) -> None:
        source = '''extern "C" __global__ void tile(int i) {
    AIKET_START("a", i);
    AIKET_END("a");  // no work at this boundary
    AIKET_START("b", __LINE__);
    AIKET_END("b"); AIKET_START("c");
    AIKET_END("c");
}'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tile.cu'
            path.write_text(source)
            shadow, markers = instrument_source(path, 'tile')
        self.assertEqual([m.name for m in markers], ['a', 'a', 'b', 'b', 'c', 'c'])
        self.assertEqual(shadow.count('AIKET_DECLARE_SITE('), 6)
        self.assertEqual(shadow.count('AIKET_DECLARE_PAYLOAD('), 2)
        self.assertIn('AIKET_DECLARE_PAYLOAD(3)', shadow)
        self.assertIn('boundary<2, 3>(\n__LINE__)', shadow)
        self.assertIn('boundary<4, 5>(0u)', shadow)
        self.assertEqual(shadow.count('AIKET_MARK'), 2)

    def test_multiline_payloads_keep_their_lines(self) -> None:
        source = """extern "C" __global__ void k(
    void) {
    AIKET_START("a",
                __LINE__);
    AIKET_END("a");
    AIKET_START(
        "b",
        __LINE__);
    AIKET_POINT("point", (__LINE__ +
                           __LINE__));
    AIKET_END("b");
}"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'k.cu'
            path.write_text(source)
            shadow, _ = instrument_source(path, 'k')
        body = shadow[shadow.index('extern "C"'):]
        self.assertEqual([n for n, line in enumerate(body.splitlines(), 1) if '__LINE__' in line], [4, 8, 9, 10])

    def test_separate_clocks_across_control_flow_or_intervening_work(self) -> None:
        source = '''extern "C" __global__ void tile(int i) {
    AIKET_START("a"); if (i) AIKET_END("a");
    AIKET_START("b"); AIKET_END("b"); ++i;
    AIKET_START("c"); AIKET_END("c"); AIKET_SYNC("anchor");
    AIKET_START("d"); AIKET_END("d", i);
    AIKET_START("e"); AIKET_END("e");
    AIKET_START("f", pack(i)); AIKET_END("f");
}'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tile.cu'
            path.write_text(source)
            shadow, markers = instrument_source(path, 'tile')
        self.assertNotIn('boundary<', shadow)
        self.assertIn('if (i) AIKET_MARK(2);', shadow)
        self.assertEqual(len(markers), 13)

    def test_refuse_ambiguous_or_unrepresentable_sites(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'k.cu'
            for body, reason in [
                ('AIKET_START("tile");', 'unclosed start'),
                ('AIKET_END("tile");', 'unmatched end'),
                ('#if DEBUG\nAIKET_POINT("a");\n#endif', 'conditional compilation'),
                ('AIKET_POINT("a", i, j);', 'one payload'),
                ('AIKET_POINT("a");\n' * 64, '63 static sites'),
            ]:
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                    path.write_text('extern "C" __global__ void k(int* output) {\n' + body + '\n}')
                    instrument_source(path, 'k')

    def test_replay_build_in_original_directory_without_replacing_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / 'work' / 'k.cu'
            database = root / 'compile_commands.json'
            entry = dict(directory=str(root), file='work/k.cu',
                         command='nvcc -arch=sm_90a -I"local headers" -MD -MF old.d -c work/k.cu -o old.o')
            database.write_text(json.dumps([entry]))
            cwd, args = nvcc_build_command(source, root / 'shadow.cu', root / 'out.cubin', 49,
                                           nvcc_command=None, database=None)
            self.assertEqual(cwd, root)
            self.assertIn('-Ilocal headers', args)
            self.assertIn(str(root / 'shadow.cu'), args)
            self.assertNotIn('old.o', args)
            self.assertNotIn('old.d', args)
            self.assertIn('-DAIKET_SOURCE_CAPACITY=49', args)
            database.write_text(json.dumps([entry, entry]))
            with self.assertRaisesRegex(ValueError, 'found 2 commands'):
                nvcc_build_command(source, root / 'shadow.cu', root / 'out.cubin', 49,
                                   nvcc_command=None, database=database)

    def test_strip_long_dependency_flags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'k.cu'
            for separator in (' ', '='):
                flags = ' '.join(option + separator + 'project.d' for option in
                                 ('--dependency-output', '--dependency-target-name', '--dependency-file'))
                command = (f'nvcc --generate-dependencies --generate-dependencies-with-compile '
                           f'{flags} -O3 {source}')
                _, args = nvcc_build_command(source, root / 'copy.cu', root / 'out.cubin', 8,
                                             nvcc_command=command, database=None)
                self.assertIn('-O3', args)
                self.assertFalse(any('dependenc' in arg or 'project.d' in arg for arg in args))

    def test_source_dry_run_does_not_launch_or_splice(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with (patch('aiket.instrumentation.source.build_source_trace', return_value={'backend': 'source_sm_clock'}) as build,
                  patch('aiket.__main__.run_standalone_profile') as launch,
                  patch('aiket.__main__.splice_plan') as splice):
                main(['trace', '--backend', 'source', '--cubin', 'U.cubin', '--source', 'k.cu',
                      '--nvcc-command', 'nvcc -cubin k.cu', '--out-dir', directory, '--dry-run'])
                self.assertEqual(build.call_args.kwargs['nvcc_command'], 'nvcc -cubin k.cu')
                launch.assert_not_called()
                splice.assert_not_called()
