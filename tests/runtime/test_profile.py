from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import cast
from unittest.mock import patch

from aiket import load_trace
from aiket.__main__ import collect_and_write_outputs
from aiket.views.pftrace import write_merged_pftrace
from aiket.runtime.profile import run_standalone_profile
from aiket.views.report import export_report
from tests.fixtures.capture import capture_bytes, cli, report_json, save_capture
from tests.fixtures.cubin import spliced_fixture
from tests.fixtures.perfetto import fields, messages


class ProfileTests(unittest.TestCase):
    def test_profile_copies_external_report_and_keeps_original_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            out = root / 'output'
            raw, report, launch = capture_bytes('ring')
            patched, splice_report = spliced_fixture(capacity=cast(int, report['capacity_per_warp']), overflow_mode='ring')
            (root / 'patched.cubin').write_bytes(patched)
            report['kernel'] = splice_report['kernel']
            report['appended_param_ordinal'] = splice_report['appended_param_ordinal']
            external_meta = root / 'external.json'
            external_meta.write_text(json.dumps(report))

            def capture_command(command: list[str], *, env: dict[str, str], check: bool) -> None:
                self.assertEqual(env['AIKET_SLAB_BYTES'], str(report['warp_slab_bytes']))
                ranks = Path(env['AIKET_TRACE_DIR'])
                (ranks / 'trace_only.bin').write_bytes(raw)
                (ranks / 'launch_only.json').write_text(json.dumps(launch))

            with patch('aiket.runtime.profile.build_injector_library', return_value=root / 'inject.so'), patch(
                'aiket.runtime.profile.subprocess.run', side_effect=capture_command
            ):
                run_standalone_profile(root / 'patched.cubin', external_meta, ['demo'], out_dir=out)
                summary = collect_and_write_outputs(out)
            self.assertEqual((out / 'patched.json').read_bytes(), external_meta.read_bytes())
            self.assertEqual((out / 'trace.bin').read_bytes(), raw)
            self.assertEqual(load_trace(out)['phase_stats'], summary['phase_stats'])
            self.assertEqual(list((out / 'ranks').iterdir()), [])
            self.assertEqual({p.name for p in out.iterdir() if p.is_file()},
                             {'trace.bin', 'launch.json', 'patched.json', 'summary.json'})

    def test_profile_rejects_stale_slab_stride_before_launch(self) -> None:
        for arch, cta_dims in ((90, (32, 1, 1)), (120, None)):
            with self.subTest(arch=arch, cta_dims=cta_dims), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                cubin, meta = root / 'patched.cubin', root / 'patched.json'
                patched, report = spliced_fixture(arch, cta_dims)
                cubin.write_bytes(patched)
                self.assertEqual(report['warp_slab_bytes'], 552)
                meta.write_text(json.dumps({**report, 'warp_slab_bytes': 544}))
                with (patch('aiket.runtime.profile.build_injector_library') as build,
                      patch('aiket.runtime.profile.subprocess.run') as launch,
                      self.assertRaisesRegex(ValueError, 'INIT slab stride mismatch.*552.*544')):
                    run_standalone_profile(cubin, meta, ['demo'], out_dir=root / 'output')
                build.assert_not_called()
                launch.assert_not_called()

    def test_compact_profile_outputs_single_and_multi(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            out = Path(directory)
            save_capture(out)
            trace = out / 'trace.bin'
            ranks = out / 'ranks'
            ranks.mkdir()
            summary = collect_and_write_outputs(out)
            self.assertEqual(summary, json.loads((out / 'summary.json').read_text()))
            self.assertEqual({p.name for p in out.iterdir() if p.is_file()},
                             {'trace.bin', 'launch.json', 'patched.json', 'summary.json'})
            for i in range(2):
                raw, report, launch = capture_bytes('stop', i)
                (ranks / f'trace_{i}.bin').write_bytes(raw)
                (ranks / f'launch_{i}.json').write_text(json.dumps(launch))
            summary = collect_and_write_outputs(out, emit_pftrace=True)
            self.assertEqual(summary['rank_count'], 2)
            self.assertEqual(json.loads((out / 'summary.json').read_text()), summary)
            self.assertTrue(trace.samefile(ranks / 'trace_0.bin'))
            self.assertEqual({p.name for p in out.iterdir() if p.is_file()},
                             {'trace.bin', 'launch.json', 'patched.json', 'summary.json', 'trace.pftrace'})
            timeline = (out / 'trace.pftrace').read_bytes()
            packets = messages(fields(timeline), 1)
            self.assertEqual(sum(e[9] == [3] for p in packets for e in messages(p, 11)), 16)
            selected = out / 'cta.json'
            output = cli('export', out, '-o', out / 'all.pftrace', '--json', selected, '--include-events')
            self.assertIn('trace_0.bin', output)
            self.assertEqual(json.loads(selected.read_text()), load_trace(out))
            self.assertEqual(json.loads(selected.read_text())['launch_meta']['rank'], 0)
            self.assertEqual((out / 'all.pftrace').read_bytes(), timeline)
            self.assertEqual(write_merged_pftrace([out], out / 'api.pftrace'), summary)
            self.assertEqual((out / 'api.pftrace').read_bytes(), timeline)
            export_report(out, out / 'multi.html')
            html = (out / 'multi.html').read_text()
            captures = json.loads(report_json(html, 'capture-data'))
            self.assertEqual([c['rank'] for c in captures], [0, 1])
            self.assertNotEqual(captures[0]['origin'], captures[1]['origin'])
            self.assertEqual([c['blocks'][0]['id'] for c in captures], ['cta-0-0', 'cta-1-0'])
            with self.assertRaisesRegex(ValueError, 'single capture'):
                export_report(out, out / 'multi.html', timings={'rounds': 2})
