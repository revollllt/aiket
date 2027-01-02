"""Validate the example launch arguments in the absence of an installed GPU library."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections.abc import Mapping
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from examples.extension import ProfileOptions
from examples.flashattention3 import workload as fa3
from examples.llama1b import workload as llama


def write_capture(command: list[str], *, check: bool, summary: Mapping[str, object], trace: bytes = b'trace') -> None:
    assert check
    output = Path(command[command.index('-o') + 1])
    output.mkdir()
    (output / 'trace.pftrace').write_bytes(trace)
    (output / 'summary.json').write_text(json.dumps({
        'total_events': 20, 'total_ranges': 10, 'launch_meta': {'launch_count': 1},
        'phase_stats': {'task': {'min_ns': 7}}, 'fidelity': {'status': 'ok'}, **summary,
    }))


class ExternalTests(unittest.TestCase):
    def test_only_the_checked_launch_is_captured(self) -> None:
        for workload, args, warmup in [
            (fa3, ['--library', 'a b.so'], 3),
            (llama, ['--model-dir', 'weights', '--mk-dir', 'mk', '--position', '63', '--seed', '3'], 1),
        ]:
            with self.subTest(workload=workload.__name__), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'capture'
                plan = Path(tmp) / 'reviewed.json'
                plan.write_text(json.dumps({'kernel': 'kernel', 'sites': [
                    {'name': 'task', 'phase': 'push', 'original_pc': 0},
                    {'name': 'exit', 'phase': 'pop', 'original_pc': 16}]}))

                with patch.object(sys, 'argv', ['test', *args, '--use-profiler', '--out-dir', str(output),
                                                '--sites', str(plan)]), \
                     patch('examples.extension.subprocess.run', side_effect=partial(write_capture, summary={})) as execute:
                    workload.main()
                    execute.assert_called_once()
                    command = execute.call_args.args[0]
                    self.assertEqual(command[:5], [sys.executable, '-m', 'aiket', 'trace', '--pftrace'])
                    self.assertEqual(command[command.index('--skip-launches') + 1], str(warmup))
                    self.assertNotIn('--auto', command)
                    self.assertEqual(command[command.index('--sites') + 1], str(plan))
                    child = command[command.index('--') + 1:]
                    self.assertEqual(child, [sys.executable, workload.__file__, *args, '--warmup', str(warmup)])
                    with self.assertRaises(FileExistsError):
                        workload.main()

    def test_same_python_entry_and_inputs_in_both_modes(self) -> None:
        self.assertEqual(llama.DEFAULT_PROFILE.max_auto_ranges, 8)
        self.assertEqual(fa3.DEFAULT_PROFILE.max_auto_ranges, 12)
        for flag in ([], ['--use-profiler'], ['--use_profiler']):
            with self.subTest(flag=flag), patch.object(llama, 'run_decode') as decode, \
                 patch.object(sys, 'argv', ['test', '--model-dir', 'weights', '--mk-dir', 'mk', *flag]):
                llama.main()
                decode.assert_called_once_with(Path('weights'), Path('mk'), 19, 0, 1,
                                               use_profiler=bool(flag), profile=llama.DEFAULT_PROFILE)
            with self.subTest(flag=flag), patch.object(fa3, 'run_fa3') as forward, \
                 patch.object(sys, 'argv', ['test', '--library', 'fa3.so', *flag]):
                fa3.main()
                forward.assert_called_once_with(Path('fa3.so'), warmup=3, use_profiler=bool(flag),
                                                profile=fa3.DEFAULT_PROFILE)

    def test_python_flag_forwards_nondefault_arguments_before_cuda_imports(self) -> None:
        with patch.object(ProfileOptions, 'capture') as capture:
            fa3.run_fa3(warmup=0, use_profiler=True)
            capture.assert_called_once_with(Path(fa3.__file__), [], 0)
        with patch.object(ProfileOptions, 'capture') as capture:
            llama.run_decode(Path('weights'), Path('mk'), seed=42, position=1, warmup=2, use_profiler=True)
            capture.assert_called_once_with(Path(llama.__file__), [
                '--model-dir', 'weights', '--mk-dir', 'mk', '--position', '1', '--seed', '42'], 2)

    def test_incomplete_capture_rejected(self) -> None:
        for issue in ({'total_events': 0, 'total_ranges': 0}, {'total_events': 11},
                      {'total_ranges': 0}, {'phase_stats': {'work': {'min_ns': 0}}},
                      {'fidelity': {'status': 'incomplete'}},
                      {'launch_meta': {'launch_count': 2}}, {}):
            with self.subTest(issue=issue), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'failed'

                run = partial(write_capture, summary=issue, trace=b'trace' if issue else b'')
                with patch.object(sys, 'argv', ['test', '--auto-ranges', '--use-profiler', '--out-dir', str(output)]), \
                     patch('examples.extension.subprocess.run', side_effect=run) as execute, \
                     self.assertRaisesRegex(ValueError, 'Incomplete event capture|Expected one captured launch'):
                    fa3.main()
                command = execute.call_args.args[0]
                self.assertNotIn('--library', command)
                self.assertEqual(command[command.index('--auto') + 1], 'ranges')
                self.assertEqual(command[command.index('--max-auto-ranges') + 1], '12')

    def test_reject_points_before_starting_the_application(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch('examples.extension.subprocess.run') as execute:
            root = Path(tmp)
            source = root / 'events.cu'
            source.write_text('enum class Stage { Task };\nAIKET_INSTANT(Stage::Task);\n')
            plan = root / 'sites.json'
            plan.write_text(json.dumps({'kernel': 'kernel', 'sites': [
                {'name': 'Task', 'phase': 'mark', 'original_pc': 16}]}))
            for options in (ProfileOptions('kernel', root / 'out', 128, source=source),
                            ProfileOptions('kernel', root / 'out', 128, sites=plan)):
                with self.assertRaisesRegex(ValueError, 'Task'):
                    options.capture(Path('workload.py'), [], 0)
            execute.assert_not_called()

    def test_explicit_ranges_take_precedence_over_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch('examples.extension.subprocess.run') as execute:
            root = Path(tmp)
            source = root / 'events.cu'
            source.write_text('enum class Stage { Task };\nAIKET_BEGIN(Stage::Task);\nf();\nAIKET_END(Stage::Task);\n')
            options = ProfileOptions('kernel', root / 'out', 128, source=source)
            execute.side_effect = RuntimeError('launch')
            with self.assertRaisesRegex(RuntimeError, 'launch'):
                options.capture(Path('workload.py'), [], 0)
            command = execute.call_args.args[0]
            self.assertNotIn('--auto', command)
            self.assertEqual(command[command.index('--source') + 1], str(source))

    @unittest.skipUnless(find_spec('torch'), 'PyTorch required for the optional Llama example')
    def test_llama_error_gates(self) -> None:
        import torch

        reference = torch.arange(16, dtype=torch.float32)
        llama.compare_tensor('logits', reference, reference.clone())
        for delta in (1.0, float('nan')):
            with self.assertRaisesRegex(ValueError, 'PyVM comparison'):
                llama.compare_tensor('logits', reference, reference + delta)
        tied = 1 + reference / 1000
        with self.assertRaisesRegex(ValueError, 'top token'):
            llama.compare_tensor('logits', tied, tied.flip(0))
