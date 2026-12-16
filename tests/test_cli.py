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

    def test_root_help(self) -> None:
        for args in ([], ['--help'], ['-h']):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, '-m', 'aiket', *args], check=True,
                                        text=True, capture_output=True)
                for command in ('trace', 'splice', 'match', 'profile', 'decode', 'show', 'merge', 'export', 'report'):
                    self.assertRegex(result.stdout, rf'(?m)^\s+{command}\s')
                self.assertNotIn('M.cubin sites.json', result.stdout)
                self.assertNotIn('_runtime_splice', result.stdout)

    def test_decode_import_is_lightweight(self) -> None:
        script = """import sys
import aiket.decode
assert not {'aiket.standalone', 'aiket.isa', 'aiket.flow', 'aiket.hazards', 'aiket.roles'} & sys.modules.keys()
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
