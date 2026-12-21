"""CPU coverage for the CLI entry point and runtime splice configuration."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from importlib import metadata
from io import StringIO
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import aiket
from aiket.__main__ import collect_and_write_outputs, main
from aiket.standalone import optimize_standalone
from aiket.profile import execute_runtime_splice, run_standalone_profile
from test_injector_sha256 import spliced_fixture
from test_pftrace_and_summary import report_json, save_capture


class CliTests(unittest.TestCase):
    def test_trace_site_source_and_target_errors(self) -> None:
        with self.assertRaises(SystemExit) as conflict:
            main(['trace', '--source', 'kernel.cu', '--range', 'work=10-20'])
        self.assertEqual(str(conflict.exception),
                         'Specify at most one site source: --source FILE (AIKET_* macros), '
                         '--range/--mark/--sync (e.g. --range NAME=FILE:START-END or --mark NAME=FILE:LINE), '
                         '--marked M.cubin, or --sites sites.json')
        with redirect_stdout(StringIO()), self.assertRaises(SystemExit) as missing:
            main(['trace', '--auto', '--', 'target'])
        self.assertEqual(str(missing.exception), 'Specify --cubin U.cubin (offline splice) or --kernel NAME '
                                                 '(exact or substring for runtime auto-splice)')

    def test_trace_capacity_defaults_and_overrides(self) -> None:
        for flags, default in [(['--auto'], 1024), (['--auto', 'async'], 1024), (['--auto', 'cta'], 128),
                               (['--range', 'work=10-20'], 128), (['--source', 'kernel.cu'], 128),
                               (['--mark', 'work=10'], 128), (['--sync', 'anchor=20'], 128)]:
            for override, expected in [([], default), (['--capacity', '256'], 256)]:
                with (self.subTest(flags=flags, override=override), patch('aiket.__main__.run_runtime_trace') as trace,
                      patch('aiket.__main__.collect_and_write_outputs'), redirect_stdout(StringIO())):
                    main(['trace', '--kernel', 'demo', *flags, *override, '--', 'target'])
                    self.assertEqual(trace.call_args.kwargs['splice_config']['capacity'], expected)

    def test_invalid_capacity_stops_before_dispatch(self) -> None:
        with (tempfile.TemporaryDirectory() as directory, patch('aiket.__main__.run_runtime_trace') as trace,
              patch('aiket.__main__.optimize_standalone') as splice):
            out = Path(directory) / 'out'
            for capacity in ('0', '-1'):
                for command in (
                    ['trace', '--kernel', 'demo', '--auto', '-o', str(out), '--capacity', capacity, '--', 'target'],
                    ['trace', '--cubin', 'U.cubin', '-o', str(out), '--capacity', capacity, '--dry-run'],
                    ['splice', 'U.cubin', 'sites.json', '-o', str(out / 'patched.cubin'), '--capacity', capacity],
                ):
                    with (self.subTest(command=command),
                          self.assertRaisesRegex(SystemExit, '^--capacity must be a positive integer$')):
                        main(command)
            self.assertFalse(out.exists())
            trace.assert_not_called()
            splice.assert_not_called()

    def test_auto_sources_and_budget_are_exclusive(self) -> None:
        for flag in ('--source', '--range', '--mark', '--sync', '--marked', '--sites', '--backend', '--payload'):
            with self.subTest(flag=flag), self.assertRaisesRegex(SystemExit, '--auto cannot be combined'):
                main(['trace', '--auto', flag, 'source'])
        with self.assertRaisesRegex(SystemExit, '--max-auto-ranges'):
            main(['trace', '--auto', '--max-auto-ranges', '32'])
        for mode in ([], ['--auto', 'cta']):
            with self.subTest(mode=mode), self.assertRaisesRegex(SystemExit, 'requires --auto skeleton'):
                main(['trace', *mode, '--max-auto-ranges', '8'])

    def test_auto_runtime_selection_and_splice(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for flags, mode, budget in [(['--auto'], 'skeleton', 8), (['--auto', 'cta'], 'cta', 8),
                                        (['--auto', 'async'], 'async', 8),
                                        (['--auto', 'skeleton', '--max-auto-ranges', '2'], 'skeleton', 2)]:
                with (self.subTest(flags=flags), patch('aiket.__main__.run_runtime_trace') as trace,
                      patch('aiket.__main__.collect_and_write_outputs'), redirect_stdout(StringIO())):
                    main(['trace', '--kernel', 'symbol', *flags, '--', 'target'])
                    self.assertEqual(trace.call_args.args, ('symbol', ['target']))
                    config = trace.call_args.kwargs['splice_config']
                    self.assertEqual((config['auto_mode'], config['max_auto_ranges']), (mode, budget))
                config_path = root / 'splice_config.json'
                config_path.write_text(json.dumps(config))
                cubin = root / 'u.cubin'
                with (patch('aiket.profile.discover_auto_sites', return_value={'kernel': 'symbol', 'sites': []}) as auto,
                      patch('aiket.profile.optimize_standalone', return_value={'sites': []}), redirect_stderr(StringIO())):
                    execute_runtime_splice(cubin, 'symbol', config_path, root / 'out.cubin', root / 'out.json')
                    auto.assert_called_once_with(cubin, kernel='symbol', mode=mode, max_ranges=budget)

    def auto_cubin(self) -> bytes:
        from dataclasses import replace
        from aiket.elf import Cubin
        from aiket.isa import Control, encode_nop
        from aiket.isa.emit import encode_exit
        from test_injector_sha256 import identity_fixture

        image = Cubin.parse(identity_fixture(0x47, 'sibling'), 'kernel')
        words = [encode_nop(Control()), encode_exit(7, False, Control())]
        image.sections[image.text_index] = replace(image.sections[image.text_index],
                                                  data=b''.join(w.to_bytes(16, 'little') for w in words))
        image.changed = True
        return image.to_bytes()

    def test_runtime_metadata_survives_cached_capture_finalization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'splice_config.json'
            config.write_text(json.dumps(dict(auto_mode='skeleton', max_auto_ranges=2)))
            cubin, meta = root / 'u.cubin', root / 'patched.json'
            cubin.write_bytes(self.auto_cubin())
            for opcode in ('MUFU.EX2 R0, R1', 'NOP'):
                with (self.subTest(opcode=opcode), patch('aiket.standalone.shutil.which', return_value='nvdisasm'),
                      patch('aiket.standalone.subprocess.run') as run, redirect_stderr(StringIO())):
                    run.return_value.stdout = ('.text.kernel:\n//## File "/src/sample.cu", line 17\n'
                                               f'/*0000*/ {opcode} ;\n/*0010*/ EXIT ;')
                    execute_runtime_splice(cubin, 'kernel', config, root / 'cached.cubin', meta)
                report = json.loads(meta.read_text())
                self.assertEqual(report['resolution_mode'], 'auto_skeleton')
                if opcode != 'NOP':
                    self.assertEqual(report['capacity_per_warp'], 1024)
                    self.assertEqual(report['warnings'], [])
                    self.assertEqual(report['range_audits'][0]['name'], 'body_sfu_0')
                    self.assertEqual(report['sass']['instructions'], {'0': opcode, '16': 'EXIT'})
                    encoding = report['sass']['encoding']
                    self.assertEqual(encoding['version'], 1)
                    word, form = encoding['words']['0']
                    self.assertEqual(len(word), 32)
                    self.assertEqual(encoding['forms'][form]['pipeline'], 'SFU')
                    self.assertEqual(report['sass']['lines']['0'], 'sample.cu:17')
                    self.assertEqual([site['auto_resolution']['source_hint'] for site in report['sites']],
                                     ['/src/sample.cu:17'] * 2)
                    # Recover the same table for an older capture. Never attach unrelated SASS.
                    table = report.pop('sass')
                    meta.write_text(json.dumps(report))
                    (root / 'launch.json').write_text(json.dumps(dict(grid=[1, 1, 1], block=[32, 1, 1])))
                    raw = bytearray(report['warp_slab_bytes'])
                    struct.pack_into('<QIIQIIIIII', raw, 0, 1000, 100, 2, 1100, 200, 48, 110 << 6 | 1, 0, 120 << 6 | 2, 0)
                    (root / 'trace.bin').write_bytes(raw)
                    html = root / 'view.html'
                    args = ['report', directory, '--cubin', str(cubin), '-o', str(html)]
                    with patch('aiket.standalone.line_info_listing', return_value=run.return_value.stdout):
                        main(args)
                    self.assertEqual(json.loads(report_json(html.read_text(), 'code-data'))['sass'], table)
                    cubin.write_bytes(b'wrong image')
                    with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                        main(args)
                    cubin.write_bytes(self.auto_cubin())
                    continue
                self.assertEqual(report['range_audits'], [])
                self.assertIn('CTA lifetimes only', report['warnings'][0])
                # Warm cache path only has patched.json, the launch and the buffer.
                (root / 'launch.json').write_text(json.dumps(dict(grid=[1, 1, 1], block=[32, 1, 1])))
                (root / 'trace.bin').write_bytes(struct.pack('<QIIQII', 1000, 100, 2, 3000, 4100, 0))
                stderr = StringIO()
                with redirect_stderr(stderr), redirect_stdout(StringIO()):
                    summary = collect_and_write_outputs(root)
                self.assertIn(report['warnings'][0], stderr.getvalue())
                self.assertIsNone(summary['cta_work']['active_ctas'])

    def test_cached_capture_surfaces_named_range_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_capture(root)
            meta = root / 'patched.json'
            report = json.loads(meta.read_text())
            report.update(warnings=['plan warning'], range_audits=[
                dict(name='copy', warnings=['issue without wait']), dict(name='compute', warnings=['barrier_line_leak'])])
            meta.write_text(json.dumps(report))
            stderr = StringIO()
            with redirect_stderr(stderr), redirect_stdout(StringIO()):
                collect_and_write_outputs(root)
            self.assertEqual(stderr.getvalue().splitlines(), [
                'WARNING: plan warning', 'WARNING: copy: issue without wait', 'WARNING: compute: barrier_line_leak'])

    def test_offline_empty_sass_line_exits_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / 'u.cubin'
            original.write_bytes(self.auto_cubin())
            listing = '.text.kernel:\n//## File "kernel.cu", line 10\n/*0000*/ NOP ;\n/*0010*/ EXIT ;'
            with (patch('aiket.lines.line_info_listing', return_value=listing), redirect_stdout(StringIO()),
                  self.assertRaisesRegex(SystemExit, 'No SASS instructions found.*kernel.cu:20') as failure):
                main(['trace', '--cubin', str(original), '--kernel', 'kernel', '--range', 'work=kernel.cu:20-21',
                      '--dry-run', '--out-dir', directory])
            self.assertIsInstance(failure.exception.__cause__, ValueError)

    def test_auto_offline_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'u.cubin'
            original.write_bytes(self.auto_cubin())
            for flags, expected in [(['--auto'], 2), (['--auto', 'cta'], 0)]:
                output = StringIO()
                with (self.subTest(flags=flags), patch('aiket.standalone.shutil.which', return_value='nvdisasm'),
                      patch('aiket.standalone.subprocess.run') as run, redirect_stdout(output)):
                    run.return_value.stdout = '.text.kernel:\n/*0000*/ MUFU.EX2 R0, R1 ;\n/*0010*/ EXIT ;'
                    main(['trace', '--cubin', str(original), '--kernel', 'kernel', *flags, '--dry-run',
                          '--out-dir', str(root)])
                report = json.loads((root / 'patched.json').read_text())
                plan = json.loads((root / 'sites.json').read_text())
                self.assertEqual(len(report['sites']), expected)
                if expected:
                    self.assertEqual(report['capacity_per_warp'], 1024)
                else:
                    self.assertEqual((report['capacity_per_warp'], report['warp_slab_bytes']), (0, 32))
                for key in ('resolution_mode', 'range_audits', 'warnings'):
                    self.assertEqual(report[key], plan[key])
                self.assertIn('body_sfu_0' if expected else 'CTA lifetimes only', output.getvalue())
                self.assertIn('GPR=31->31', output.getvalue())

    def test_probe_schedule_matches_offline_and_runtime_splice(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'u.cubin'
            original.write_bytes(self.auto_cubin())
            flags = ['--auto', '--probe-schedule', 'interleaved']
            listing = '.text.kernel:\n/*0000*/ MUFU.EX2 R0, R1 ;\n/*0010*/ EXIT ;'
            text = StringIO()
            with (patch('aiket.standalone.shutil.which', return_value='nvdisasm'),
                  patch('aiket.standalone.subprocess.run') as run, redirect_stdout(text), redirect_stderr(StringIO())):
                run.return_value.stdout = listing
                main(['trace', '--cubin', str(original), '--kernel', 'kernel', *flags, '--dry-run', '-o', directory])
                with patch('aiket.__main__.run_runtime_trace') as trace, patch('aiket.__main__.collect_and_write_outputs'):
                    main(['trace', '--kernel', 'kernel', *flags, '--', 'target'])
                config = root / 'splice_config.json'
                config.write_text(json.dumps(trace.call_args.kwargs['splice_config']))
                runtime = execute_runtime_splice(original, 'kernel', config, root / 'runtime.cubin', root / 'runtime.json')
            self.assertIn('scheduled pairs 1', text.getvalue())
            self.assertEqual(runtime['probe_schedule']['requested'], 'interleaved')
            self.assertEqual((root / 'runtime.cubin').read_bytes(), (root / 'patched.cubin').read_bytes())
            self.assertEqual(runtime['probe_schedule'], json.loads((root / 'patched.json').read_text())['probe_schedule'])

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
assert not {'aiket.auto_sites', 'aiket.lines', 'aiket.lineinfo', 'aiket.sites', 'aiket.markers', 'aiket.match',
            'aiket.standalone', 'aiket.source', 'aiket.profile', 'aiket.elf', 'aiket.isa',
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
                            parsed = json.loads(config)
                            self.assertEqual(parsed['site_resolution_version'], 6)
                            self.assertEqual(parsed['input_digests'],
                                             {str(input_path.resolve()): hashlib.sha256(contents).hexdigest()})
                            configs.append(config)
                    self.assertEqual(configs[0], configs[1])
                    self.assertNotEqual(configs[1], configs[2])
