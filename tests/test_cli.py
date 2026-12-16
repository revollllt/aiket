"""CPU coverage for the CLI entry point and runtime splice configuration."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from importlib import metadata
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import aiket
from aiket.__main__ import main
from aiket.standalone import optimize_standalone
from aiket.profile import run_standalone_profile
from test_injector_sha256 import spliced_fixture
from test_pftrace_and_summary import save_capture


class CliTests(unittest.TestCase):
    def test_profile_selects_original_cubin_digest_from_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            meta = root / 'patched.json'
            patched, splice_report = spliced_fixture()
            (root / 'patched.cubin').write_bytes(patched)
            report = {key: splice_report[key] for key in ('kernel', 'warp_slab_bytes', 'appended_param_ordinal')}
            source, kernel, pin = 'AB' * 32, 'CD' * 32, 'ef' * 32
            for fields, pinned, expected_kernel, expected_source in (
                ({}, None, None, None),
                ({'original_cubin_sha256': source}, None, None, source.lower()),
                ({'original_cubin_sha256': source, 'original_kernel_sha256': None}, None, None, source.lower()),
                ({'original_cubin_sha256': source, 'original_kernel_sha256': kernel}, None, kernel.lower(), None),
                ({'original_cubin_sha256': source, 'original_kernel_sha256': kernel}, pin, kernel.lower(), pin),
            ):
                inherited = {'AIKET_TARGET_CUBIN_SHA256': pinned} if pinned else {}
                with self.subTest(fields=fields, pinned=pinned):
                    meta.write_text(json.dumps({**report, **fields}))
                    with (patch.dict('os.environ', inherited, clear=True),
                          patch('aiket.profile.build_injector_library', return_value=root / 'inject.so'),
                          patch('aiket.profile.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'target')) as run,
                          self.assertRaises(subprocess.CalledProcessError)):
                        run_standalone_profile(root / 'patched.cubin', meta, ['target'], out_dir=root)
                    env = run.call_args.kwargs['env']
                    self.assertEqual(env.get('AIKET_TARGET_KERNEL_SHA256'), expected_kernel)
                    self.assertEqual(env.get('AIKET_TARGET_CUBIN_SHA256'), expected_source)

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

    def test_root_help(self) -> None:
        for args in ([], ['--help'], ['-h']):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, '-m', 'aiket', *args], check=True,
                                        text=True, capture_output=True)
                for command in ('trace', 'splice', 'match', 'profile', 'decode', 'show', 'compare', 'merge', 'export', 'report'):
                    self.assertRegex(result.stdout, rf'(?m)^\s+{command}\s')
                self.assertNotIn('M.cubin sites.json', result.stdout)
                self.assertNotIn('_runtime_splice', result.stdout)

    def test_decode_import_is_lightweight(self) -> None:
        script = """import sys
import aiket.decode
assert 'aiket.show' not in sys.modules
assert 'format_pipeline_ascii' not in vars(aiket.diagnostics)
assert not {'aiket.standalone', 'aiket.source', 'aiket.profile', 'aiket.elf', 'aiket.isa',
            'aiket.operands', 'aiket.flow', 'aiket.hazards', 'aiket.roles'} & sys.modules.keys()
"""
        subprocess.run([sys.executable, '-c', script], check=True)
        result = subprocess.run([sys.executable, '-m', 'aiket.decode'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('python3 -m aiket decode', result.stderr)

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

    def test_standalone_api(self) -> None:
        self.assertIs(aiket.optimize_standalone, optimize_standalone)
        self.assertIn('optimize_standalone', aiket.__all__)
        for name in ('optimize', 'metadata_snapshot', 'read_plan'):
            self.assertNotIn(name, vars(aiket))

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

    def test_runtime_config_tracks_file_contents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for flag, name in (('--source', 'kernel.cu'), ('--sites', 'sites.json')):
                with self.subTest(flag=flag):
                    input_path = root / name
                    command = ['aiket', 'trace', '--kernel', 'demo', flag, str(input_path),
                               '--out-dir', directory, '--cache-dir', directory, '--', 'target']
                    configs: list[str] = []
                    with patch('sys.argv', command), patch('aiket.profile.build_injector_library',
                                                           return_value=root / 'inject.so') as build:
                        with self.assertRaises(FileNotFoundError) as missing:
                            main()
                        self.assertEqual(missing.exception.filename, str(input_path.resolve()))
                        build.assert_not_called()
                        for contents in (b'first', b'first', b'other'):
                            input_path.write_bytes(contents)
                            # Stop at the launch boundary, after trace has written the real config.
                            launch_error = subprocess.CalledProcessError(1, 'target')
                            with (
                                patch('aiket.profile.subprocess.run', side_effect=launch_error),
                                self.assertRaises(subprocess.CalledProcessError),
                            ):
                                main()
                            config = (root / 'splice_config.json').read_text()
                            self.assertEqual(json.loads(config)['input_digests'],
                                             {str(input_path.resolve()): hashlib.sha256(contents).hexdigest()})
                            configs.append(config)
                    self.assertEqual(configs[0], configs[1])
                    self.assertNotEqual(configs[1], configs[2])
