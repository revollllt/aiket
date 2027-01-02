"""Tests for hierarchical Rank->SM(lanes)->CTA->Warp + SASS boundary + PM UI JSON export."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import cast

from aiket.__main__ import main as aiket_main
from aiket.site_format import SITE_ID_BITS, WARP_HEADER_BYTES
from aiket.views.ui_export import UI_TRACE_SCHEMA, UI_TRACE_VERSION, _extract_site_probe_details, build_ui_trace


class UiExportTests(unittest.TestCase):
    def _build_capture(self, root: Path, *, packed: bool) -> None:
        # 3 CTAs on SM 0 (1 warp each) to test non-persistent multi-wave resident lane packing:
        #   CTA 0: [100_000, 200_000] ns -> lane 0
        #   CTA 1: [120_000, 220_000] ns -> lane 1 (overlaps CTA 0)
        #   CTA 2: [205_000, 305_000] ns -> lane 0 (reuses lane 0 after CTA 0 exits!)
        slab = 128
        raw = bytearray(3 * slab)
        ctas = [
            (100_000, 200_000, 110_000, 140_000),
            (120_000, 220_000, 130_000, 160_000),
            (205_000, 305_000, 215_000, 245_000),
        ]
        for idx, (ent, ext, s0, s1) in enumerate(ctas):
            off = idx * slab
            # 1000 MHz (1 cycle = 1 ns)
            struct.pack_into('<QIIQII', raw, off, ent, ent, 0, ext, ext, 0)
            struct.pack_into('<II', raw, off + WARP_HEADER_BYTES + 0, (s0 << SITE_ID_BITS) | 1, 0)
            struct.pack_into('<II', raw, off + WARP_HEADER_BYTES + 8, (s1 << SITE_ID_BITS) | 2, 0)
            struct.pack_into('<II', raw, off + WARP_HEADER_BYTES + 16, ((s1 + 5000) << SITE_ID_BITS) | 3, 7)

        if packed:
            # Packed: CS2R(start) @ 0x100, MUFU.EX2 @ 0x110, CS2R(end) @ 0x120, STG @ 0x140 (OUTSIDE clock window)
            probe_layout = {
                'version': 1,
                'spans': {'1': [0x100, 1], '2': [0x120, 3], '3': [0x200, 2]},
                'insertions': {'16': [0x100, 1], '32': [0x120, 3], '48': [0x200, 2]},
                'instructions': {
                    '256': 'CS2R R6, SR_CLOCKLO',
                    '272': 'MUFU.EX2 R4, R4',
                    '288': 'CS2R R7, SR_CLOCKLO',
                    '304': 'ELECT P0, RZ, PT',
                    '320': '@P0 STG.E.64 [UR6], R6',
                    '512': 'CS2R R6, SR_CLOCKLO',
                    '528': '@P0 STG.E.64 [UR6], R6',
                },
            }
            sched = {'mode': 'packed', 'packed_pairs': 1}
        else:
            # Immediate: CS2R(start) @ 0x100, STG(start) @ 0x110 (INSIDE clock window!), MUFU.EX2 @ 0x120, CS2R(end) @ 0x130, STG(end) @ 0x140
            probe_layout = {
                'version': 1,
                'spans': {'1': [0x100, 2], '2': [0x130, 2], '3': [0x200, 2]},
                'insertions': {'16': [0x100, 2], '32': [0x130, 2], '48': [0x200, 2]},
                'instructions': {
                    '256': 'CS2R R6, SR_CLOCKLO',
                    '272': '@P0 STG.E.64 [UR6], R6',
                    '288': 'MUFU.EX2 R4, R4',
                    '304': 'CS2R R6, SR_CLOCKLO',
                    '320': '@P0 STG.E.64 [UR6], R6',
                    '512': 'CS2R R6, SR_CLOCKLO',
                    '528': '@P0 STG.E.64 [UR6], R6',
                },
            }
            sched = {'mode': 'immediate'}

        report = {
            'backend': 'standalone_sm_clock',
            'kernel': 'softmax_exp_kernel',
            'arch': 90,
            'slab_mode': 'standard',
            'probe_schedule': sched,
            'original_register_count': 64,
            'candidate_register_count': 64,
            'warp_header_bytes': WARP_HEADER_BYTES,
            'warp_record_bytes': 8,
            'warp_slab_bytes': slab,
            'capacity_per_warp': 12,
            'overflow_mode': 'stop',
            'sites': [
                {'site_id': 1, 'name': 'softmax_exp', 'phase': 'start', 'original_pc': 0x10},
                {'site_id': 2, 'name': 'softmax_exp', 'phase': 'end', 'original_pc': 0x20},
                {'site_id': 3, 'name': 'tile_idx', 'phase': 'mark', 'original_pc': 0x30, 'payload_register': 8},
            ],
            'sass': {
                'version': 1,
                'instructions': {
                    '16': 'MUFU.EX2 R4, R4',
                    '32': 'FMUL R4, R4, R5',
                    '48': 'IADD3 R8, R8, 0x1, RZ',
                },
                'lines': {
                    '16': 'flash.cu:820',
                    '32': 'flash.cu:821',
                    '48': 'flash.cu:830',
                },
            },
            'probe_layout': probe_layout,
        }
        launch = {
            'kernel': 'softmax_exp_kernel',
            'grid': [3, 1, 1],
            'block': [32, 1, 1],
            'rank': 0,
            'device': 0,
            'device_name': 'NVIDIA H100 80GB HBM3',
            'sm_count': 132,
            'hw_peak_bw_gbs': 3350.0,
        }
        pm = {
            'version': 1,
            'preset': 'default',
            'passes_requested': 1,
            'passes_collected': 1,
            'chip': 'GH100',
            'requested_interval_ns': 10_000,
            'truncated': False,
            'metrics': {
                'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'tpc'},
                'SM_A.TriageCompute.sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'sm'},
                'FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed': {'hw_unit': 'fbsp'},
            },
            'clock_anchors': [
                {'globaltimer_ns': 90_000, 'cupti_before_ns': 89_990, 'cupti_after_ns': 90_010},
                {'globaltimer_ns': 320_000, 'cupti_before_ns': 319_990, 'cupti_after_ns': 320_010},
            ],
            'samples': [
                {
                    'start_ns': 100_000 + i * 20_000,
                    'end_ns': 100_000 + (i + 1) * 20_000,
                    'values': {
                        'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': 78.0,
                        'SM_A.TriageCompute.sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed': 42.0,
                        'FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed': 15.0,
                    },
                }
                for i in range(10)
            ],
        }
        (root / 'trace.bin').write_bytes(raw)
        (root / 'patched.json').write_text(json.dumps(report))
        (root / 'launch.json').write_text(json.dumps(launch))
        (root / 'pm.json').write_text(json.dumps(pm))

    def test_packed_vs_immediate_sass_highlights_lanes_and_pm(self) -> None:
        with tempfile.TemporaryDirectory() as d_packed, tempfile.TemporaryDirectory() as d_imm:
            p_root = Path(d_packed)
            i_root = Path(d_imm)
            self._build_capture(p_root, packed=True)
            self._build_capture(i_root, packed=False)

            ui_packed = build_ui_trace(p_root)
            self.assertEqual(ui_packed['schema'], UI_TRACE_SCHEMA)
            self.assertEqual(ui_packed['version'], UI_TRACE_VERSION)
            self.assertEqual(ui_packed['probe_schedule'], 'packed')

            # Verify non-persistent CTA resident lane packing on SM 0
            ranks = cast(list[dict[str, object]], ui_packed['ranks'])
            self.assertEqual(len(ranks), 1)
            sms = cast(list[dict[str, object]], ranks[0]['sms'])
            self.assertEqual(len(sms), 1)
            self.assertEqual(sms[0]['sm_id'], 0)
            self.assertEqual(sms[0]['lane_count'], 2)
            ctas = cast(list[dict[str, object]], sms[0]['ctas'])
            self.assertEqual([c['resident_lane'] for c in ctas], [0, 1, 0])

            # Verify warp intervals and marks
            warp0 = cast(list[dict[str, object]], ctas[0]['warps'])[0]
            self.assertEqual(warp0['role'], 'softmax_exp')
            self.assertEqual(len(cast(list[object], warp0['intervals'])), 1)
            interval = cast(list[dict[str, object]], warp0['intervals'])[0]
            self.assertEqual(interval['sass_key'], '1:2')
            marks = cast(list[dict[str, object]], warp0['marks'])
            self.assertEqual(len(marks), 1)
            self.assertEqual(marks[0]['payload'], 7)

            # Verify packed SASS highlights: STG is OUTSIDE [start_clock_pc, end_clock_pc]
            sass_packed = cast(dict[str, dict[str, object]], ui_packed['interval_sass'])['1:2']
            self.assertEqual(sass_packed['kind'], 'sfu')
            self.assertEqual(sass_packed['start_clock_pc'], 0x100)
            self.assertEqual(sass_packed['end_clock_pc'], 0x120)
            self.assertEqual(sass_packed['store_pcs'], [0x140])
            self.assertFalse(sass_packed['store_inside_clock_window'])
            roles_packed = [row['role'] for row in cast(list[dict[str, object]], sass_packed['patched_sass'])]
            self.assertEqual(roles_packed, ['start_clock', 'measured', 'end_clock', 'probe_overhead', 'store'])

            # Verify immediate SASS highlights: STG is INSIDE [start_clock_pc, end_clock_pc]
            ui_imm = build_ui_trace(i_root)
            sass_imm = cast(dict[str, dict[str, object]], ui_imm['interval_sass'])['1:2']
            self.assertEqual(sass_imm['start_clock_pc'], 0x100)
            self.assertEqual(sass_imm['end_clock_pc'], 0x130)
            self.assertTrue(sass_imm['store_inside_clock_window'])
            roles_imm = [row['role'] for row in cast(list[dict[str, object]], sass_imm['patched_sass'])]
            self.assertEqual(roles_imm, ['start_clock', 'store', 'measured', 'end_clock', 'store'])

            # Verify grouped PM tracks
            pm = cast(dict[str, object], ranks[0]['pm'])
            groups = cast(dict[str, list[str]], pm['groups'])
            self.assertIn('tensor_active_pct', groups['compute'])
            self.assertIn('sfu_pipe_pct', groups['compute'])
            self.assertIn('dram_throughput_pct', groups['memory'])
            self.assertIn('hw_sol', pm)

            # Verify CLI `aiket export --ui-json` and effective_sm_clock_mhz
            self.assertAlmostEqual(cast(float, ranks[0]['effective_sm_clock_mhz']), 1000.0, places=1)
            out_file = p_root / 'ui_trace.json'
            aiket_main(['export', str(p_root), '--ui-json', str(out_file)])
            loaded = json.loads(out_file.read_text())
            self.assertEqual(loaded['schema'], UI_TRACE_SCHEMA)
            self.assertEqual(loaded['interval_sass']['1:2']['kind'], 'sfu')

    def test_shared_boundary_reports_the_physical_writeback_for_both_sites(self) -> None:
        sites, *_ = _extract_site_probe_details({
            'sites': [{'site_id': 2, 'phase': 'end'}, {'site_id': 3, 'phase': 'start'}],
            'probe_schedule': {
                'requested': 'sink', 'shared_boundaries': [{'physical_site_id': 3, 'logical_site_ids': [2, 3]}],
                'sunk': [{'site_id': 3, 'clock_pc': 0x100, 'store_pc': 0x170}],
            },
        })
        for entry in sites.values():
            self.assertEqual(entry['schedule_mode'], 'sink')
            self.assertEqual(entry['clock_pc'], 0x100)
            self.assertEqual(entry['store_pcs'], [0x170])

    def test_sunk_store_inside_window_and_missing_layout_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._build_capture(root, packed=False)
            # Rewrite patched.json to simulate a sunk writeback landing at 0x110 between CS2R(0x100) and CS2R(0x130)
            # while site 1's own span only covers 0x100 (1 word) — matching standalone.py's probe_schedule.sunk.
            report = json.loads((root / 'patched.json').read_text())
            report['probe_schedule'] = {
                'version': 1, 'requested': 'sink', 'pairs': [], 'fallback': {},
                'sunk': [{'site_id': 1, 'clock_pc': 0x100, 'store_pc': 0x110}],
            }
            report['probe_layout'] = {
                'version': 1,
                'spans': {'1': [0x100, 1], '2': [0x130, 2], '3': [0x200, 2]},
                'insertions': {'16': [0x100, 1], '20': [0x110, 1], '32': [0x130, 2], '48': [0x200, 2]},
                'instructions': {
                    '256': 'CS2R R6, SR_CLOCKLO',
                    '272': '@P0 STG.E.64 [UR6], R6',
                    '288': 'MUFU.EX2 R4, R4',
                    '304': 'CS2R R6, SR_CLOCKLO',
                    '320': '@P0 STG.E.64 [UR6], R6',
                },
            }
            (root / 'patched.json').write_text(json.dumps(report))
            ui = build_ui_trace(root)
            sass = cast(dict[str, dict[str, object]], ui['interval_sass'])['1:2']
            self.assertTrue(sass['store_inside_clock_window'])
            self.assertIn(0x110, cast(list[int], sass['store_pcs']))
            roles = [row['role'] for row in cast(list[dict[str, object]], sass['patched_sass'])]
            self.assertEqual(roles, ['start_clock', 'store', 'measured', 'end_clock', 'store'])

            # Without probe_layout instructions, store_inside_clock_window must be None (unknown), not False.
            report.pop('probe_layout')
            (root / 'patched.json').write_text(json.dumps(report))
            ui_no_layout = build_ui_trace(root)
            self.assertIsNone(cast(dict[str, dict[str, object]], ui_no_layout['interval_sass'])['1:2']['store_inside_clock_window'])


if __name__ == '__main__':
    unittest.main()
