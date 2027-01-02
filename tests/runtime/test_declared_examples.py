"""Check declared library ranges without needing CUDA, torch or upstream source trees."""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

from aiket.instrumentation.standalone import _verify_range_pairing
from aiket.placement.lines import parse_range_spec, scan_source_markers
from examples.events import event_ranges
from examples.flashattention3.workload import DEFAULT_PROFILE as FA3
from examples.llama1b.workload import DEFAULT_PROFILE as LLAMA
from tests.runtime.test_extension_workloads import write_capture


class DeclaredExampleTests(unittest.TestCase):
    def test_default_event_names_and_compiled_copies(self) -> None:
        for options, expected in (
            (FA3, {'first_qk_gemm': 1, 'first_qk_wait': 1, 'first_softmax_pack': 1, 'qk_gemm': 2,
                   'rescale': 2, 'pv_gemm': 2, 'qk_wait': 2, 'softmax_pack': 2, 'pv_wait': 2,
                   'final_pv_gemm': 1, 'final_pv_wait': 1}),
            (LLAMA, {'MatvecTile': 5, 'StoreTile': 5, 'RmsInputPrep': 3, 'QkvStore': 1, 'QkvStoreWait': 1,
                     'LogitsSourceRelease': 1}),
        ):
            args = options.site_arguments()
            self.assertEqual(args[::2], ['--range'] * sum(expected.values()))
            specs = [parse_range_spec(s) for s in args[1::2]]
            self.assertEqual(Counter(s.name for s in specs), expected)
            self.assertTrue(all(s.start_total and s.end_total and s.file_hint for s in specs))
            self.assertEqual(len(set(specs)), len(specs))

    def test_full_source_patches_match_the_excerpts(self) -> None:
        # Reconstruct only the marked lines from the unified diffs, without a checkout.
        for options in (FA3, LLAMA):
            assert options.events is not None
            with tempfile.TemporaryDirectory() as temp:
                files: dict[str, dict[int, str]] = {}
                line = 0
                for row in options.events.with_suffix('.patch').read_text().splitlines():
                    if row.startswith('+++ '):
                        lines = files[Path(row[4:]).name] = {}
                    elif hunk := re.match(r'@@ .*?\+(\d+)', row):
                        line = int(hunk[1])
                    elif row.startswith('+'):
                        lines[line] = row[1:]
                        line += 1
                    elif not row or row.startswith(' '):
                        line += 1
                sources = []
                for name, rows in files.items():
                    source = Path(temp) / name
                    source.write_text('\n'.join(rows.get(i, '') for i in range(1, max(rows) + 1)))
                    sources.append(source)
                marked, points = scan_source_markers(sources)
                self.assertFalse(points)
                specs = [parse_range_spec(s) for s in event_ranges(options.events)]
                self.assertEqual({(s.name, s.file_hint, s.start_line, s.end_line) for s in marked},
                                 {(s.name, s.file_hint, s.start_line, s.end_line) for s in specs})
                self.assertEqual(replace(options, source=tuple(sources)).site_arguments(),
                                 [arg for path in sources for arg in ('--source', str(path))])

    def test_fa3_gemms_end_at_their_own_wait_in_each_copy(self) -> None:
        assert FA3.events is not None
        ranges, _ = scan_source_markers([FA3.events])
        lines = FA3.events.read_text().splitlines()
        for scope in ranges:
            if scope.name.endswith('_wait'):
                pending = 1 if scope.name == 'qk_wait' else 0
                self.assertIn(f'warpgroup_wait<{pending}>();', '\n'.join(lines[scope.start_line:scope.end_line - 1]))
        specs = [parse_range_spec(s) for s in FA3.site_arguments()[1::2]]
        for wait in (s for s in specs if s.name.endswith('_wait')):
            gemm = wait.name.removesuffix('_wait') + '_gemm'
            parent, = (s for s in specs if s.name == gemm and s.end_occ == wait.end_occ)
            self.assertEqual((wait.file_hint, wait.end_line, wait.end_total),
                             (parent.file_hint, parent.end_line, parent.end_total))
            self.assertLess(parent.start_line, wait.start_line)
            self.assertLess(specs.index(wait), specs.index(parent))
        # In the pipeline PV starts before QK is ready and drains after QK.
        for qk in (s for s in specs if s.name == 'qk_gemm'):
            pv, = (s for s in specs if s.name == 'pv_gemm' and s.end_occ == qk.end_occ)
            self.assertTrue(qk.start_line < pv.start_line < qk.end_line < pv.end_line)

    def test_llama_stores_cover_the_correct_completion_boundary(self) -> None:
        assert LLAMA.events is not None
        ranges, _ = scan_source_markers([LLAMA.events])
        lines = LLAMA.events.read_text().splitlines()
        bodies = {s.name: '\n'.join(lines[s.start_line:s.end_line - 1]) for s in ranges}
        qkv = bodies['QkvStore']
        self.assertLess(qkv.rindex('tma::store_async<'), qkv.index('tma::store_async_wait()'))
        self.assertLess(qkv.index('tma::store_async_wait()'), qkv.index('atomicAdd('))
        self.assertIn('tma::store_async_wait()', bodies['QkvStoreWait'])
        logits = bodies['LogitsSourceRelease']
        self.assertLess(logits.index('tma::store_async<'), logits.index('tma::store_async_read_wait()'))
        self.assertIn('kittens::wait(rms_scale_arrived', bodies['RmsInputPrep'])

    def test_reject_unmapped_or_unreviewed_excerpts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'events.cuh'
            for code, copies, error in (
                ('work();', {'Work': ['1/1-1/1']}, '#line'),
                ('#line 1 "a.cu"\nf();\n#line 2 "b.cu"\ng();', {'Work': ['1/1-1/1']}, 'one file'),
                ('#line 1 "a.cu"\nf();', {'Other': []}, 'names'),
                ('#line 1 "a.cu"\nf();', {'Work': []}, 'No compiled'),
                ('#line 1 "a.cu"\nf();', {'Work': ['1-1']}, 'checked occurrences'),
            ):
                source.write_text('enum class Event { Work };\nAIKET_BEGIN(Event::Work);\n'
                                  + code + '\nAIKET_END(Event::Work);\n')
                source.with_name('occurrences.json').write_text(json.dumps(copies))
                with self.subTest(code=code, copies=copies), self.assertRaisesRegex(ValueError, error):
                    event_ranges(source)

    def test_checked_capture_requires_declared_phases(self) -> None:
        for profile in (FA3, LLAMA):
            assert profile.events is not None
            ranges, _ = scan_source_markers([profile.events])
            for missing in (False, True):
                with self.subTest(kernel=profile.kernel, missing=missing), tempfile.TemporaryDirectory() as temp:
                    capture = Path(temp) / 'trace'
                    options = replace(profile, out_dir=capture)

                    phases = {r.name: {'min_ns': 1} for r in ranges[int(missing):]}
                    run = partial(write_capture, summary={
                        'phase_stats': phases, 'total_events': 2 * len(phases), 'total_ranges': len(phases),
                    })
                    with patch('examples.extension.subprocess.run', side_effect=run) as execute:
                        if missing:
                            with self.assertRaisesRegex(ValueError, 'missing'):
                                options.capture(Path('app.py'), [], 1)
                        else:
                            options.capture(Path('app.py'), [], 1)
                    command = execute.call_args.args[0]
                    self.assertNotIn('--auto', command)
                    self.assertNotIn('--use-profiler', command)
                    self.assertEqual(command[command.index('--range'):command.index('--')], options.site_arguments())

    def test_checked_timeline_pairing(self) -> None:
        valid = {0: {16, 48}, 16: {32}, 32: {16, 48}, 48: set()}
        _verify_range_pairing('loop', 16, 32, 0, [48], valid, 'timeline')
        for edge, message in [({0: {16, 32}}, 'without passing start'), ({16: {16, 32}}, 'execute twice'),
                              ({16: {32, 48}}, 'without passing end')]:
            with self.assertRaisesRegex(ValueError, message):
                _verify_range_pairing('loop', 16, 32, 0, [48], valid | edge, 'timeline')
