"""Invocation of the runtime splicer, cached metadata and injector environment."""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock
from unittest.mock import patch

from aiket.__main__ import collect_and_write_outputs, main
from aiket.runtime.profile import SpliceConfig, execute_runtime_splice, run_runtime_trace
from tests.fixtures.capture import report_json, save_capture
from tests.fixtures.cubin import two_instruction_cubin


class RuntimeSpliceTests(unittest.TestCase):
    def test_jit_false_still_honors_native_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, sites, config = root / 'u.cubin', root / 'sites.json', root / 'config.json'
            original.write_bytes(two_instruction_cubin())
            sites.write_text('{"kernel":"kernel","native_effects":true,"sites":[]}')
            config.write_text(json.dumps(dict(sites=str(sites), native_effects=False)))
            with patch('shutil.which', return_value='nvdisasm'), patch('subprocess.run') as run:
                run.return_value = subprocess.CompletedProcess([], 0, stdout=(
                    '.section .text.kernel,\n// | GPR | PRED |\n// | # 0| # 0|\n'
                    '/*0000*/ NOP; // |    |    |\n/*0010*/ EXIT; // |    |    |'))
                report = execute_runtime_splice(original, 'kernel', config, root / 'p.cubin', root / 'p.json')
            self.assertEqual(report['analysis_mode'], 'native_effects')
            self.assertEqual([call.args[0][1] for call in run.call_args_list], ['--print-life-ranges', '--no-dataflow'])

    def test_missing_runtime_trace_points_to_injector_and_kernel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (mock.patch('aiket.runtime.profile.build_injector_library', return_value=root / 'inject.so'),
                  mock.patch('aiket.runtime.profile.subprocess.run'),
                  self.assertRaisesRegex(RuntimeError, "Check stderr for splicer or injector errors.*matching 'demo'")):
                run_runtime_trace('demo', ['target'], splice_config={}, out_dir=root / 'out', cache_dir=root)

    def test_default_discovers_markers_afresh_without_replaying_the_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (patch('aiket.runtime.profile.build_injector_library', return_value=root / 'inject.so'),
                  patch('aiket.runtime.profile.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'target')) as target):
                for invocation, payloads in enumerate(([], [], ['tag=R4'], ['tag=R4']), 1):
                    with self.assertRaises(subprocess.CalledProcessError):
                        run_runtime_trace('demo', ['target'], splice_config={'payloads': payloads},
                                          out_dir=root / 'out', cache_dir=root)
                    self.assertEqual(target.call_count, invocation)
                    self.assertNotIn('capacity', json.loads((root / 'out' / 'splice_config.json').read_text()))
            paths = [Path(call.kwargs['env']['AIKET_CACHE_DIR']) for call in target.call_args_list]
            self.assertEqual(len(set(paths)), 4)
            self.assertFalse(any(path.exists() for path in paths))

    def test_runtime_cache_config_materializes_skeleton_capacity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / 'out' / 'splice_config.json'
            with (mock.patch('aiket.runtime.profile.build_injector_library', return_value=root / 'inject.so'),
                  mock.patch('aiket.runtime.profile.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'target'))):
                with self.assertRaises(subprocess.CalledProcessError):
                    run_runtime_trace('demo', ['target'], splice_config={'auto_mode': 'skeleton'},
                                      out_dir=root / 'out', cache_dir=root)
                implicit = config_path.read_bytes()
                self.assertEqual(json.loads(implicit)['capacity'], 1024)
                with self.assertRaises(subprocess.CalledProcessError):
                    run_runtime_trace('demo', ['target'], splice_config={'auto_mode': 'skeleton', 'capacity': 1024},
                                      out_dir=root / 'out', cache_dir=root)
                self.assertEqual(config_path.read_bytes(), implicit)

    def test_runtime_config_tracks_file_contents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for flag, name in (('--source', 'kernel.cu'), ('--sites', 'sites.json')):
                with self.subTest(flag=flag):
                    input_path = root / name
                    command = ['aiket', 'trace', '--kernel', 'demo', flag, str(input_path),
                               '--out-dir', directory, '--cache-dir', directory, '--', 'target']
                    configs: list[str] = []
                    with patch('sys.argv', command), patch('aiket.runtime.profile.build_injector_library',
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
                                patch('aiket.runtime.profile.subprocess.run', side_effect=launch_error),
                                self.assertRaises(subprocess.CalledProcessError),
                            ):
                                main()
                            config = (root / 'splice_config.json').read_text()
                            parsed = json.loads(config)
                            self.assertEqual(parsed['site_resolution_version'], 10)
                            self.assertEqual(parsed['input_digests'],
                                             {str(input_path.resolve()): hashlib.sha256(contents).hexdigest()})
                            configs.append(config)
                    self.assertEqual(configs[0], configs[1])
                    self.assertNotEqual(configs[1], configs[2])


class CaptureMetadataTests(unittest.TestCase):
    def test_runtime_metadata_survives_cached_capture_finalization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'splice_config.json'
            config.write_text(json.dumps(dict(auto_mode='skeleton', max_auto_ranges=2)))
            cubin, meta = root / 'u.cubin', root / 'patched.json'
            cubin.write_bytes(two_instruction_cubin())
            for opcode in ('MUFU.EX2 R0, R1', 'NOP'):
                with (self.subTest(opcode=opcode), patch('aiket.instrumentation.standalone.shutil.which', return_value='nvdisasm'),
                      patch('aiket.instrumentation.standalone.subprocess.run') as run, redirect_stderr(StringIO())):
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
                    with patch('aiket.instrumentation.standalone.line_info_listing', return_value=run.return_value.stdout):
                        main(args)
                    self.assertEqual(json.loads(report_json(html.read_text(), 'code-data'))['sass'], table)
                    cubin.write_bytes(b'wrong image')
                    with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                        main(args)
                    cubin.write_bytes(two_instruction_cubin())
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


class RuntimeLaunchTests(unittest.TestCase):
    def test_runtime_trace_requires_kernel_and_rejects_dry_run(self) -> None:
        with self.assertRaises(SystemExit):
            main(['trace', '--out-dir', '/tmp/aiket_no_kernel', '--', 'echo', 'hi'])
        with self.assertRaises(SystemExit):
            main(['trace', '--kernel', 'foo', '--dry-run', '--', 'echo', 'hi'])

    def test_runtime_trace_preserves_loading_and_decodes_one_range(self) -> None:
        # Two records in one warp, 300 cycles apart. The low six bits encode the site ID.
        kernel = '_Z11demo_kernelPf'
        sites = [dict(site_id=1, name='p', phase='start'), dict(site_id=2, name='p', phase='end')]
        report = dict(kernel=kernel, warp_header_bytes=32, warp_record_bytes=8, capacity_per_warp=8,
                      warp_slab_bytes=96, site_id_bits=6, appended_param_ordinal=1, appended_param_offset=8, sites=sites)
        launch = dict(kernel=kernel, grid=[1, 1, 1], block=[32, 1, 1], slab_bytes=96, trace_bytes=96, launch_count=1)
        header = struct.pack('<QIIQII', 1_000_000, 1000, 3, 1_001_000, 2500, 2)
        records = struct.pack('<IIII', (1100 << 6) | 1, 0, (1400 << 6) | 2, 0)

        def write_capture(cmd: list[str], *, env: dict[str, str], check: bool) -> None:
            self.assertEqual(cmd, ['echo', 'ok'])
            self.assertTrue(check)
            Path(env['AIKET_PATCHED_META_OUT']).write_text(json.dumps(report))
            Path(env['AIKET_LAUNCH_META_OUT']).write_text(json.dumps(launch))
            Path(env['AIKET_TRACE_OUT']).write_bytes((header + records).ljust(96, b'\0'))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out, cache = root / 'out', root / 'cache'
            config: SpliceConfig = {'ranges': ['p=demo.cu:10-20'], 'capacity': 8}
            with (mock.patch('aiket.runtime.profile.build_injector_library', return_value=root / 'libaiket_inject_fake.so'),
                  mock.patch('aiket.runtime.profile.subprocess.run', side_effect=write_capture) as run):
                for mode in ({}, {'CUDA_MODULE_LOADING': 'LAZY'}, {'CUDA_MODULE_LOADING': 'EAGER'}):
                    with self.subTest(mode=mode), mock.patch.dict('os.environ', mode, clear=True):
                        run_runtime_trace('demo_kernel', ['echo', 'ok'], splice_config=config, out_dir=out,
                                          cache_dir=cache, target_cubin_sha256='AB' * 32)
                        env = run.call_args.kwargs['env']
                        self.assertEqual(env.get('CUDA_MODULE_LOADING'), mode.get('CUDA_MODULE_LOADING'))
                        self.assertEqual(env['AIKET_AUTO_SPLICE'], '1')
                        self.assertEqual(env['AIKET_TARGET_CUBIN_SHA256'], 'ab' * 32)
                        self.assertEqual(env['AIKET_TARGET_KERNEL'], 'demo_kernel')
                        self.assertEqual(env['AIKET_KERNEL_MATCH_SUBSTR'], '1')
                        self.assertEqual(Path(env['AIKET_CACHE_DIR']), (cache / 'spliced').resolve())
                        summary = collect_and_write_outputs(out, emit_pftrace=True)
                        for name in ('splice_config.json', 'summary.json', 'trace.pftrace'):
                            self.assertTrue((out / name).is_file(), name)
                        self.assertEqual(summary['total_events'], 2)
                        self.assertEqual(summary['total_ranges'], 1)
                        self.assertEqual(summary['unmatched_events'], 0)
                        self.assertEqual(summary['phase_stats']['p']['median_sm_cycles'], 300)

    def test_skip_launches_forwards_env_and_rejects_negative(self) -> None:
        with self.assertRaises(SystemExit):
            main(['trace', '--kernel', 'foo', '--skip-launches', '-1', '--', 'echo', 'hi'])

        seen_envs: list[dict[str, str]] = []

        def fake_run(cmd: list[str], *, env: dict[str, str], check: bool) -> None:
            seen_envs.append(dict(env))
            if env.get('AIKET_PCSAMP_ONLY') == '1':
                Path(env['AIKET_PCSAMP_OUT']).write_text(json.dumps({'version': 1, 'kernel': 'foo', 'rank': 0, 'pcs': []}))
                (Path(env['AIKET_TRACE_DIR']) / 'pcsamp_r2_d2_p1.json').write_text(
                    json.dumps({'version': 1, 'kernel': 'foo', 'rank': 2, 'pcs': []})
                )
            else:
                Path(env['AIKET_PATCHED_META_OUT']).write_text('{}')
                Path(env['AIKET_LAUNCH_META_OUT']).write_text('{}')
                Path(env['AIKET_TRACE_OUT']).write_bytes(b'\0' * 32)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stale_rank = root / 'out' / 'ranks' / 'launch_r9_d0_p0.json'
            stale_rank.parent.mkdir(parents=True, exist_ok=True)
            stale_rank.write_text('{}')
            with (mock.patch('aiket.runtime.profile.build_injector_library', return_value=root / 'inject.so'),
                  mock.patch('aiket.runtime.profile.subprocess.run', side_effect=fake_run)):
                run_runtime_trace('foo', ['echo', 'ok'], splice_config={}, out_dir=root / 'out',
                                  cache_dir=root / 'cache', pcsamp_enabled=True, skip_launches=2)
            self.assertEqual(len(seen_envs), 2)
            self.assertEqual(seen_envs[0]['AIKET_SKIP_LAUNCHES'], '2')
            self.assertEqual(seen_envs[0]['AIKET_TRACE_DIR'], str((root / 'out' / 'ranks').resolve()))
            self.assertEqual(seen_envs[1]['AIKET_SKIP_LAUNCHES'], '2')
            self.assertTrue((root / 'out' / 'ranks' / 'pcsamp_r2_d2_p1.json').is_file())
            self.assertFalse(stale_rank.exists())

            seen_envs.clear()
            with (mock.patch.dict('os.environ', {'AIKET_SKIP_LAUNCHES': '9'}),
                  mock.patch('aiket.runtime.profile.build_injector_library', return_value=root / 'inject.so'),
                  mock.patch('aiket.runtime.profile.subprocess.run', side_effect=fake_run)):
                run_runtime_trace('foo', ['echo', 'ok'], splice_config={}, out_dir=root / 'out',
                                  cache_dir=root / 'cache', pcsamp_enabled=False, skip_launches=0)
            self.assertEqual(len(seen_envs), 1)
            self.assertNotIn('AIKET_SKIP_LAUNCHES', seen_envs[0])
            self.assertFalse((root / 'out' / 'ranks' / 'pcsamp_r2_d2_p1.json').exists())

            # Reject symlinked ranks directory to prevent external deletion
            ext = root / 'external_dir'
            ext.mkdir()
            (ext / 'keep.txt').write_text('safe')
            out_sym = root / 'out_sym'
            out_sym.mkdir()
            (out_sym / 'ranks').symlink_to(ext)
            with (mock.patch('aiket.runtime.profile.build_injector_library', return_value=root / 'inject.so'),
                  self.assertRaisesRegex(ValueError, 'symlinked ranks')):
                run_runtime_trace('foo', ['echo', 'ok'], splice_config={}, out_dir=out_sym,
                                  cache_dir=root / 'cache', pcsamp_enabled=False)
            self.assertTrue((ext / 'keep.txt').is_file())

            # run_pcsamp_prepass must prepend toolkit libcupti.so to LD_PRELOAD on Linux.
            from aiket.runtime.profile import run_pcsamp_prepass
            fake_cupti_dir = root / 'cupti' / 'lib64'
            fake_cupti_dir.mkdir(parents=True)
            fake_cupti_so = fake_cupti_dir / 'libcupti.so'
            fake_cupti_so.write_bytes(b'\x7fELF')
            pcsamp_envs: list[dict[str, str]] = []
            def capture_env(_cmd: list[str], env: dict[str, str], check: bool = True) -> None:
                pcsamp_envs.append(dict(env))
            with (mock.patch('aiket.runtime.profile.sys.platform', 'linux'),
                  mock.patch('aiket.runtime.profile._locate_cuda_home', return_value=root),
                  mock.patch('aiket.runtime.profile._locate_cupti_paths', return_value=(root, fake_cupti_dir)),
                  mock.patch('aiket.runtime.profile.build_injector_library', return_value=root / 'inject.so'),
                  mock.patch('aiket.runtime.profile.subprocess.run', side_effect=capture_env)):
                run_pcsamp_prepass('foo', ['echo', 'ok'], out_dir=root / 'pc_out', cache_dir=root / 'cache')
            self.assertEqual(len(pcsamp_envs), 1)
            self.assertIn(str(fake_cupti_so.resolve()), pcsamp_envs[0].get('LD_PRELOAD', ''))

            # redirect_stdout_to_stderr keeps --agent stdout pure JSON, and preserved pcsamp.json is surfaced on splice refusal.
            captured_calls: list[dict[str, object]] = []
            def fake_refused_run(_cmd: list[str], **kwargs: object) -> None:
                captured_calls.append(dict(kwargs))
                env_map = kwargs.get('env')
                if isinstance(env_map, dict) and env_map.get('AIKET_PCSAMP_ONLY') == '1':
                    Path(env_map['AIKET_PCSAMP_OUT']).write_text('{"version":1,"pcs":[]}')
            out_ref = root / 'refused_out'
            with (mock.patch('aiket.runtime.profile.build_injector_library', return_value=root / 'inject.so'),
                  mock.patch('aiket.runtime.profile.subprocess.run', side_effect=fake_refused_run),
                  self.assertRaisesRegex(RuntimeError, r'CUPTI PC Sampling pre-pass succeeded and was preserved at .*pcsamp\.json')):
                run_runtime_trace('combine_k', ['echo', 'NOISE'], splice_config={}, out_dir=out_ref,
                                  cache_dir=root / 'cache', pcsamp_enabled=True, redirect_stdout_to_stderr=True)
            self.assertEqual(len(captured_calls), 2)
            import sys as _sys
            self.assertIs(captured_calls[0].get('stdout'), _sys.stderr)
            self.assertIs(captured_calls[1].get('stdout'), _sys.stderr)
