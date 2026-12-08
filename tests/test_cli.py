"""CPU coverage for the CLI entry point and runtime splice configuration."""
from contextlib import redirect_stdout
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

from aiket.__main__ import main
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
                for command in ('trace', 'splice', 'match', 'profile', 'decode', 'show', 'merge', 'export'):
                    self.assertRegex(result.stdout, rf'(?m)^\s+{command}\s')
                self.assertIn('aiket U.cubin M.cubin sites.json -o A.cubin', result.stdout)
                self.assertNotIn('_runtime_splice', result.stdout)

    def test_clock_sync_module_help(self) -> None:
        command = [sys.executable, '-W', 'error::RuntimeWarning', '-m', 'aiket.clock_sync', '--help']
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        self.assertIn('--sm-clock-mhz', result.stdout)
        self.assertEqual(result.stderr, '')

    def test_decode_import_leaves_splicer_unloaded(self) -> None:
        subprocess.run([sys.executable, '-c', "import sys, aiket.decode\n"
                        "assert 'aiket.trace_format' in sys.modules\n"
                        "assert 'aiket.standalone' not in sys.modules"], check=True)

    def test_capture_cli_requests_only_the_optional_binary_timeline(self) -> None:
        for flags, enabled in (([], False), (['--pftrace'], True)):
            with self.subTest(flags=flags), patch('aiket.__main__.run_standalone_profile') as profile:
                main(['profile', '--cubin', 'kernel.cubin', '--meta', 'patched.json', *flags, '--', 'target'])
                profile.assert_called_once_with(Path('kernel.cubin'), Path('patched.json'), ['target'],
                                                out_dir=Path('aiket_profile_out'), emit_pftrace=enabled)
            with self.subTest(flags=flags), patch('aiket.__main__.run_runtime_trace') as trace:
                main(['trace', '--kernel', 'demo', *flags, '--', 'target'])
                self.assertIs(trace.call_args.kwargs['emit_pftrace'], enabled)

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

    def test_official_positional_dispatch(self) -> None:
        report = dict(original_slots=8, new_slots=10, official_metadata_preserved=True)
        with patch('sys.argv', ['aiket', 'U.cubin', 'M.cubin', 'sites.json', '-o', 'A.cubin']), patch(
            'aiket.__main__.optimize', return_value=report,
        ) as optimize, redirect_stdout(StringIO()):
            main()
        optimize.assert_called_once_with(Path('U.cubin'), Path('M.cubin'), Path('sites.json'), Path('A.cubin'))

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
