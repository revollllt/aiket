"""Command discovery, capture arguments and terminal queries."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import aiket
from aiket.__main__ import main
from aiket.standalone import optimize_standalone
from tests.fixtures.capture import save_capture


class QueryTests(unittest.TestCase):
    def test_pipeline_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            for cta in ('tail', '1,0,0'):
                with redirect_stdout(StringIO()) as output:
                    main(['show', directory, '--pipeline', '--cta', cta, '--warps', '1,0',
                          '--window', '0:100', '--width', '50'])
                report = output.getvalue()
                self.assertIn('Fidelity & Health  incomplete', report)
                self.assertIn('CTA & SM Work Distribution', report)
                self.assertIn('CTA (1, 0, 0) / +2 SM cycles per col', report)
                self.assertLess(report.index('W1   '), report.index('W0   '))
            summary = root / 'saved.json'
            with redirect_stdout(StringIO()) as output:
                main(['decode', directory, '--summary', str(summary)])
            with redirect_stdout(StringIO()) as output:
                main(['compare', directory, str(summary), '--json', '--label-a', 'first', '--label-b', 'second'])
            diff = json.loads(output.getvalue())
            self.assertEqual((diff['label_a'], diff['label_b']), ('first', 'second'))
            self.assertEqual(diff['overview']['active_ctas']['delta'], 0)
            self.assertEqual([row['delta_cycles'] for row in diff['phases']], [0, 0])
            for flags in (['--warps', '0'], ['--pipeline', '--cta', '0,0,0'],
                          ['--pipeline', '--window', '1:1'], ['--pipeline', '--width', '0'],
                          ['--pipeline', '--select', 'token'], ['--cta', 'tail']):
                with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                    main(['show', directory, *flags])
                self.assertEqual(error.exception.code, 2)

    def test_pipeline_recomputes_filtered_cache_and_rejects_raw_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            saved = root / 'summary.json'
            with redirect_stdout(StringIO()):
                main(['decode', directory, '--cta', '0,0,0', '--summary', str(saved)])
            self.assertEqual(json.loads(saved.read_text())['cta_work']['median_active_cta'], [0, 0, 0])
            for selector in ([], ['--cta', 'tail']):
                with redirect_stdout(StringIO()) as output:
                    main(['show', directory, '--pipeline', *selector])
                self.assertIn('CTA (1, 0, 0)', output.getvalue())
            for flag in (['--meta', 'meta.json'], ['--grid', '2', '1', '1'], ['--block', '64', '1', '1']):
                with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as status:
                    main(['show', directory, '--pipeline', *flag])
                self.assertEqual(status.exception.code, 2)
                self.assertIn('cannot be combined', errors.getvalue())

    def test_legacy_summary_without_launch_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            saved = root / 'summary.json'
            with redirect_stdout(StringIO()):
                main(['decode', directory, '--summary', str(saved)])
            legacy = json.loads(saved.read_text())
            del legacy['fidelity'], legacy['cta_work']
            saved.write_text(json.dumps(legacy))
            (root / 'launch.json').unlink()
            for launch in (None, dict(block=[64, 1, 1]), dict(grid=[1], block=[64, 1, 1])):
                if launch is not None:
                    (root / 'launch.json').write_text(json.dumps(launch))
                with redirect_stdout(StringIO()) as output:
                    main(['show', directory])
                self.assertIn('unknown (legacy summary)', output.getvalue())
                self.assertIn('56 / 20', output.getvalue())
            (root / 'launch.json').write_text('{')
            with self.assertWarnsRegex(UserWarning, 'invalid'), redirect_stdout(StringIO()) as output:
                main(['show', directory])
            self.assertIn('unknown (legacy summary)', output.getvalue())

            # A corrupt splice report is independent of missing legacy launch dimensions.
            (root / 'launch.json').write_text('{"grid":[2,1,1],"block":[64,1,1]}')
            (root / 'patched.json').write_text('{')
            with self.assertRaises(json.JSONDecodeError):
                main(['show', directory])

    def test_compare_malformed_json_has_clean_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'summary.json'
            for bad in ([], {'phase_stats': {'copy': {'count': 'one'}}}):
                path.write_text(json.dumps(bad))
                with redirect_stderr(StringIO()) as errors, redirect_stdout(StringIO()) as output, self.assertRaises(SystemExit) as status:
                    main(['compare', str(path), str(path), '--json'])
                self.assertEqual(status.exception.code, 2)
                self.assertEqual(output.getvalue(), '')
                self.assertNotIn('Traceback', errors.getvalue())
                self.assertIn('baseline', errors.getvalue())


class CommandLineTests(unittest.TestCase):
    def test_root_help(self) -> None:
        for args in ([], ['--help'], ['-h']):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, '-m', 'aiket', *args], check=True,
                                        text=True, capture_output=True)
                for command in ('trace', 'splice', 'match', 'profile', 'decode', 'show', 'compare', 'merge', 'export', 'report'):
                    self.assertRegex(result.stdout, rf'(?m)^\s+{command}\s')
                self.assertNotIn('M.cubin sites.json', result.stdout)
                self.assertNotIn('_runtime_splice', result.stdout)

    def test_capture_cli_requests_only_the_optional_binary_timeline(self) -> None:
        for flags, enabled in (([], False), (['--pftrace'], True)):
            with (self.subTest(flags=flags), patch('aiket.__main__.run_standalone_profile') as profile,
                  patch('aiket.__main__.collect_and_write_outputs') as collect):
                main(['profile', '--cubin', 'kernel.cubin', '--meta', 'patched.json', *flags, '--', 'target'])
                profile.assert_called_once_with(Path('kernel.cubin'), Path('patched.json'), ['target'],
                                                out_dir=Path('aiket_profile_out'))
                collect.assert_called_once_with(Path('aiket_profile_out'), emit_pftrace=enabled)
            with (self.subTest(flags=flags), patch('aiket.__main__.run_runtime_trace') as trace,
                  patch('aiket.__main__.collect_and_write_outputs') as collect):
                main(['trace', '--kernel', 'demo', *flags, '--', 'target'])
                trace.assert_called_once()
                collect.assert_called_once_with(Path('aiket_trace_out'), emit_pftrace=enabled)

    def test_capture_output_aliases(self) -> None:
        for alias in ('--out', '-o'):
            with (self.subTest(alias=alias), patch('aiket.__main__.run_standalone_profile') as profile,
                  patch('aiket.__main__.run_runtime_trace') as trace, patch('aiket.__main__.collect_and_write_outputs'),
                  redirect_stdout(StringIO())):
                main(['profile', '--cubin', 'kernel.cubin', '--meta', 'patched.json', alias, 'out', '--', 'target'])
                main(['trace', '--kernel', 'demo', alias, 'out', '--', 'target'])
                self.assertEqual(profile.call_args.kwargs['out_dir'], Path('out'))
                self.assertEqual(trace.call_args.kwargs['out_dir'], Path('out'))

    def test_root_version(self) -> None:
        for flag, installed in (('--version', True), ('-V', False)):
            with self.subTest(flag=flag), patch('sys.argv', ['aiket', flag]), patch(
                'aiket.__main__.metadata.version', return_value='1.2.3',
                side_effect=None if installed else metadata.PackageNotFoundError('aiket'),
            ) as lookup, redirect_stdout(StringIO()) as output, self.assertRaises(SystemExit) as exit_status:
                main()
            self.assertEqual(exit_status.exception.code, 0)
            lookup.assert_called_once_with('aiket')
            self.assertEqual(output.getvalue().strip(), 'aiket 1.2.3' if installed else 'aiket 0.0.1')

    def test_removed_forms_are_rejected_by_parser(self) -> None:
        for args in (
            ['U.cubin', 'M.cubin', 'sites.json', '-o', 'A.cubin'],
            ['show', 'capture', '--hw'],
            ['splice', 'U.cubin', 'sites.json', '-o', 'patched.cubin', '--hw'],
            ['export', 'capture', '-o', 'trace.pftrace', '--hw-view'],
            ['decode', 'capture', '--expand-smsp'],
            ['show', 'capture', '--machine', 'sm90'],
            ['report', 'capture', '-o', 'report.html', '--counters', 'pm.json'],
        ):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code, 2)


class PythonInterfaceTests(unittest.TestCase):
    def test_decode_import_is_lightweight(self) -> None:
        script = """import sys
import aiket.decode
assert 'aiket.show' not in sys.modules
assert 'format_pipeline_ascii' not in vars(aiket.diagnostics)
assert not {'aiket.placement', 'aiket.auto_sites', 'aiket.lines', 'aiket.lineinfo', 'aiket.sites', 'aiket.markers', 'aiket.match',
            'aiket.standalone', 'aiket.source', 'aiket.profile', 'aiket.elf', 'aiket.isa',
            'aiket.operands', 'aiket.flow', 'aiket.hazards', 'aiket.roles'} & sys.modules.keys()
"""
        subprocess.run([sys.executable, '-c', script], check=True)
        result = subprocess.run([sys.executable, '-m', 'aiket.decode'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('python3 -m aiket decode', result.stderr)

    def test_standalone_api(self) -> None:
        self.assertIs(aiket.optimize_standalone, optimize_standalone)
        self.assertIn('optimize_standalone', aiket.__all__)
        for name in ('optimize', 'metadata_snapshot', 'read_plan'):
            self.assertNotIn(name, vars(aiket))
