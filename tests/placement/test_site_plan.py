"""Offline and intercepted cubins must resolve the same probe requests."""
from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from aiket.__main__ import main
from aiket.runtime.profile import execute_runtime_splice
from tests.fixtures.cubin import two_instruction_cubin


class TraceOptionTests(unittest.TestCase):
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
              patch('aiket.__main__.splice_plan') as splice):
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


class SitePlanTests(unittest.TestCase):
    def test_implicit_sass_follows_readable_markers_or_discovers_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, original = root / 'kernel.cu', root / 'u.cubin'
            original.write_bytes(two_instruction_cubin())
            listing = f'.text.kernel:\n//## File "{source}", line 1\n/*0000*/ MUFU.EX2 R0, R1 ;\n/*0010*/ EXIT ;'
            with (patch('shutil.which', return_value='nvdisasm'), patch('subprocess.run') as disassemble,
                  redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                disassemble.return_value.stdout = listing
                command = ['trace', '--cubin', str(original), '--kernel', 'kernel', '--dry-run', '-o', directory]
                for contents, flags, mode, capacity in (
                    (None, [], 'auto_skeleton', 1019),
                    ('// AIKET_POINT(comment)', [], 'auto_skeleton', 1019),
                    ('int n;', ['--capacity', '47'], 'auto_skeleton', 47),
                    ('AIKET_POINT(math);', [], 'source_macro_lineinfo', 123),
                    ('enum class Step { math }; AIKET_INSTANT(Step::math);', [], 'source_macro_lineinfo', 123),
                    ('AIKET_POINT(math);', ['--auto'], 'auto_skeleton', 1019),
                    ('AIKET_POINT(math);', ['--auto', 'ranges', '--max-auto-ranges', '12'], 'auto_ranges', 1019),
                ):
                    if contents is None:
                        self.assertFalse(source.exists())
                    else:
                        source.write_text(contents)
                    with self.subTest(source=contents, flags=flags):
                        main([*command, *flags])
                        report = json.loads((root / 'patched.json').read_text())
                        self.assertEqual((report['resolution_mode'], report['capacity_per_warp']), (mode, capacity))
                        with patch('aiket.__main__.run_runtime_trace') as trace, patch('aiket.__main__.collect_and_write_outputs'):
                            main(['trace', '--kernel', 'kernel', *flags, '--', 'target'])
                        config = root / 'splice_config.json'
                        config.write_text(json.dumps(trace.call_args.kwargs['splice_config']))
                        runtime = execute_runtime_splice(original, 'kernel', config, root / 'jit.cubin', root / 'jit.json')
                        self.assertEqual((runtime['resolution_mode'], runtime['capacity_per_warp']), (mode, capacity))
                        self.assertEqual((root / 'jit.cubin').read_bytes(), (root / 'patched.cubin').read_bytes())
                source.write_text('AIKET_START(unclosed);')
                with self.assertRaisesRegex(SystemExit, 'Unclosed'):
                    main(command)
                source.write_text('enum class Step { math }; AIKET_INSTANT(Step::typo);')
                with self.assertRaisesRegex(SystemExit, 'unknown event Step::typo'):
                    main(command)
                source.write_text('int n;')
                for flags in (['--source', str(source)], ['--payload', 'tile=R11']):
                    with self.assertRaisesRegex(SystemExit, 'No AIKET'):
                        main([*command, *flags])

    def test_automatic_plans_match_across_offline_and_jit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, config_path = root / 'u.cubin', root / 'splice_config.json'
            original.write_bytes(two_instruction_cubin())
            for flags, mode, budget, pcs in [
                (['--auto'], 'skeleton', 8, [0, 16]), (['--auto', 'cta'], 'cta', 8, []),
                (['--auto', 'async'], 'async', 8, []),
                (['--auto', 'skeleton', '--max-auto-ranges', '2'], 'skeleton', 2, [0, 16]),
            ]:
                with (self.subTest(flags=flags), patch('shutil.which', return_value='nvdisasm'),
                      patch('subprocess.run') as disassemble, redirect_stdout(StringIO()) as output,
                      redirect_stderr(StringIO())):
                    disassemble.return_value.stdout = '.text.kernel:\n/*0000*/ MUFU.EX2 R0, R1 ;\n/*0010*/ EXIT ;'
                    main(['trace', '--cubin', str(original), '--kernel', 'kernel', *flags, '--dry-run', '-o', directory])
                    plan = json.loads((root / 'sites.json').read_text())
                    report = json.loads((root / 'patched.json').read_text())
                    self.assertEqual([site['original_pc'] for site in report['sites']], pcs)
                    self.assertEqual(report['resolution_mode'], 'auto_' + mode)
                    for key in ('resolution_mode', 'range_audits', 'warnings'):
                        self.assertEqual(report[key], plan[key])
                    self.assertIn('GPR=31->31', output.getvalue())
                    self.assertIn('body_sfu_0' if pcs else 'CTA lifetimes only', output.getvalue())
                    if pcs:
                        self.assertEqual(report['capacity_per_warp'], 1019)
                    else:
                        self.assertEqual((report['capacity_per_warp'], report['warp_slab_bytes']), (0, 32))

                    with patch('aiket.__main__.run_runtime_trace') as trace, patch('aiket.__main__.collect_and_write_outputs'):
                        main(['trace', '--kernel', 'kern', *flags, '--', 'target'])
                    self.assertEqual(trace.call_args.args, ('kern', ['target']))
                    config = trace.call_args.kwargs['splice_config']
                    self.assertEqual((config['auto_mode'], config['max_auto_ranges']), (mode, budget))
                    config_path.write_text(json.dumps(config))
                    execute_runtime_splice(original, 'kernel', config_path, root / 'jit.cubin', root / 'jit.json')
                    self.assertEqual([call.args[0][1] for call in disassemble.call_args_list],
                                     ['--print-line-info-inline', '--no-dataflow'] * 2)
                    for ext in ('json', 'cubin'):
                        self.assertEqual((root / f'jit.{ext}').read_bytes(), (root / f'patched.{ext}').read_bytes())

    def test_offline_empty_sass_line_exits_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / 'u.cubin'
            original.write_bytes(two_instruction_cubin())
            listing = '.text.kernel:\n//## File "kernel.cu", line 10\n/*0000*/ NOP ;\n/*0010*/ EXIT ;'
            with (patch('aiket.isa.lineinfo.line_info_listing', return_value=listing), redirect_stdout(StringIO()),
                  self.assertRaisesRegex(SystemExit, 'No SASS instructions found.*kernel.cu:20') as failure):
                main(['trace', '--cubin', str(original), '--kernel', 'kernel', '--range', 'work=kernel.cu:20-21',
                      '--dry-run', '--out-dir', directory])
            self.assertIsInstance(failure.exception.__cause__, ValueError)

    def test_probe_schedule_matches_offline_and_runtime_splice(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'u.cubin'
            original.write_bytes(two_instruction_cubin())
            flags = ['--auto', '--probe-schedule', 'interleaved']
            listing = '.text.kernel:\n/*0000*/ MUFU.EX2 R0, R1 ;\n/*0010*/ EXIT ;'
            text = StringIO()
            with (patch('shutil.which', return_value='nvdisasm'),
                  patch('subprocess.run') as run, redirect_stdout(text), redirect_stderr(StringIO())):
                run.return_value.stdout = listing
                main(['trace', '--cubin', str(original), '--kernel', 'kernel', *flags, '--dry-run', '-o', directory])
                with patch('aiket.__main__.run_runtime_trace') as trace, patch('aiket.__main__.collect_and_write_outputs'):
                    main(['trace', '--kernel', 'kernel', *flags, '--', 'target'])
                config = root / 'splice_config.json'
                config.write_text(json.dumps(trace.call_args.kwargs['splice_config']))
                # The injector publishes per-process files. .with_suffix() on the cubin would collide across PIDs.
                shared = root / 'runtime.cubin.tmp.json'
                shared.write_text('other process')
                runtime = execute_runtime_splice(original, 'kernel', config, root / 'runtime.cubin.tmp.42',
                                                 root / 'runtime.json.tmp.42')
            self.assertEqual(shared.read_text(), 'other process')
            self.assertEqual([call.args[0][1] for call in run.call_args_list],
                             ['--print-line-info-inline', '--no-dataflow'] * 2)
            self.assertIn('scheduled pairs 1', text.getvalue())
            self.assertEqual(runtime['probe_schedule']['requested'], 'interleaved')
            self.assertEqual((root / 'runtime.cubin.tmp.42').read_bytes(), (root / 'patched.cubin').read_bytes())
            self.assertEqual((root / 'runtime.json.tmp.42').read_bytes(), (root / 'patched.json').read_bytes())

    def test_mismatched_sites_rejected_before_disassembly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sites, config = root / 'sites.json', root / 'config.json'
            sites.write_text('{"kernel": "sibling", "sites": []}')
            config.write_text(json.dumps({'sites': str(sites)}))
            with self.assertRaisesRegex(ValueError, 'sibling.*target'):
                execute_runtime_splice(root / 'orig.cubin', 'target', config, root / 'p.cubin', root / 'p.json')
            with redirect_stdout(StringIO()), self.assertRaisesRegex(SystemExit, 'sibling.*target'):
                main(['trace', '--cubin', 'orig.cubin', '--kernel', 'target', '--sites', str(sites), '--dry-run'])

    def test_plan_symbol_is_used_without_a_selector_and_input_stays_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, sites = root / 'u.cubin', root / 'patched.json'
            original.write_bytes(two_instruction_cubin())
            text = '{"kernel":"kernel","sites":[]}'
            sites.write_text(text)
            with self.assertRaisesRegex(SystemExit, 'overwrite.*--sites'):
                main(['splice', str(original), str(sites), '-o', str(root / 'patched.cubin')])
            self.assertEqual(sites.read_text(), text)
            with patch('shutil.which', return_value='nvdisasm'), patch('subprocess.run') as run, redirect_stdout(StringIO()):
                run.return_value.stdout = '.text.kernel:\n/*0000*/ NOP ;\n/*0010*/ EXIT ;'
                main(['splice', str(original), str(sites), '-o', str(root / 'new.cubin')])
            self.assertEqual(json.loads((root / 'new.json').read_text())['kernel'], 'kernel')
            self.assertEqual(sites.read_text(), text)

    def test_payload_override_requires_a_resolved_source(self) -> None:
        for flags in (['--sites', 'plan.json'], ['--marked', 'M.cubin']):
            with self.subTest(flags=flags), self.assertRaisesRegex(SystemExit, f'--payload.*{flags[0]}'):
                main(['trace', '--cubin', 'U.cubin', *flags, '--payload', 'copy=R11', '--dry-run'])
        with self.assertRaisesRegex(SystemExit, '--payload.*--sites'):
            main(['trace', '--kernel', 'kern', '--sites', 'plan.json', '--payload', 'copy=R11', '--', 'target'])

    def test_macro_and_explicit_line_share_the_original_listing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, original = root / 'kernel.cu', root / 'U.cubin'
            source.write_text('AIKET_POINT(tile);\n')
            original.write_bytes(two_instruction_cubin())
            listing = f'.text.kernel:\n//## File "{source}", line 1\n/*0000*/ MUFU.EX2 R0, R1 ;\n/*0010*/ EXIT ;'
            for flags, mode in [(['--mark', 'tile=kernel.cu:1'], 'lineinfo'),
                                (['--source', str(source)], 'source_macro_lineinfo')]:
                with (self.subTest(mode=mode), patch('shutil.which', return_value='nvdisasm'),
                      patch('subprocess.run') as run, redirect_stdout(StringIO())):
                    run.return_value.stdout = listing
                    main(['trace', '--cubin', str(original), '--kernel', 'kernel', *flags, '--payload', 'tile=R11-1',
                          '--dry-run', '-o', directory])
                    report = json.loads((root / 'patched.json').read_text())
                    self.assertEqual(report['resolution_mode'], mode)
                    site, = report['sites']
                    self.assertEqual((site['original_pc'], site['payload_register'], site['payload_addend']), (0, 11, -1))
                    self.assertEqual([call.args[0][1] for call in run.call_args_list],
                                     ['--print-line-info-inline', '--no-dataflow'])

    def test_sites_and_marked_dry_run_preview_original_sass(self) -> None:
        listing = """
.text.kernel:
        //## File "kernel.cu", line 1
        /*0000*/ MOV R0, RZ ;
        //## File "kernel.cu", line 2
        /*0010*/ LDGSTS.E [R0], [R2] ;
        //## File "kernel.cu", line 3
        /*0020*/ EXIT ;
"""
        marked_listing = listing.replace('/*0010*/ LDGSTS', '/*0010*/ PMTRIG 0x101 ;\n        /*0020*/ LDGSTS')
        marked_listing = marked_listing.replace('/*0020*/ EXIT', '/*0030*/ PMTRIG 0x102 ;\n        /*0040*/ EXIT')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, marked, sites = root / 'U.cubin', root / 'M.cubin', root / 'input.json'
            original.write_bytes(two_instruction_cubin())
            marked.write_bytes(b'AIKET_SITE:1:start:copy\x00AIKET_SITE:2:end:copy\x00')
            plan = {'kernel': 'kernel', 'sites': [{'meaning': 'copy named start', 'original_pc': 16},
                                                  {'meaning': 'copy named end', 'original_pc': 32}],
                    'range_audits': [], 'warning_count': 0}
            sites.write_text(json.dumps(plan))
            report = dict(original_slots=2, new_slots=4, original_register_count=4,
                          candidate_register_count=4, warp_slab_bytes=64)
            command = ['trace', '--kernel', 'kernel', '--cubin', str(original), '--dry-run', '--out-dir', directory]
            with (patch('aiket.__main__.splice_plan', return_value=report),
                  patch('aiket.isa.lineinfo.line_info_listing', return_value=listing) as disassemble,
                  redirect_stdout(StringIO()) as sites_output):
                main([*command, '--sites', str(sites)])
            disassemble.assert_called_once_with(original)
            self.assertEqual(json.loads(sites.read_text())['range_audits'], [])
            self.assertIn('copy [0x10, 0x20)  instructions=1  LDGSTS=1', sites_output.getvalue())
            self.assertIn('only issue latency', sites_output.getvalue())

            with (patch('aiket.__main__.splice_plan', return_value=report),
                  patch('aiket.isa.elf.Cubin.parse') as parse,
                  patch('aiket.isa.lineinfo.line_info_listing', side_effect=[listing, marked_listing]),
                  redirect_stdout(StringIO()) as marked_output):
                parse.return_value.original = marked.read_bytes()
                main([*command, '--marked', str(marked)])
            sites_summary = sites_output.getvalue().split('Static SASS ranges', 1)[1].split('\nSpliced', 1)[0]
            marked_summary = marked_output.getvalue().split('Static SASS ranges', 1)[1].split('\nSpliced', 1)[0]
            self.assertEqual(sites_summary, marked_summary)
            self.assertEqual(json.loads((root / 'sites.json').read_text())['warning_count'], 1)
