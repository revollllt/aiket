"""Tests for `aiket inspect` source-SASS mapping and incremental `--sites + --range` merging."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import cast

from aiket.__main__ import main as aiket_main
from aiket.isa.lineinfo import SourceRow
from aiket.placement.inspect import (
    classify_instruction_kind, format_inspect_table, inspect_rows, inspect_target,
)
from aiket.placement.plan import merge_site_plans, validate_sources
from aiket.placement.sites import SpliceConfig


class InspectAndIncrementalTests(unittest.TestCase):
    def test_classify_and_inspect_rows_with_pcsamp_and_coverage(self) -> None:
        self.assertEqual(classify_instruction_kind('HGMMA.64x128x16.BF16'), 'wgmma')
        self.assertEqual(classify_instruction_kind('HMMA.16816.F32'), 'mma')
        self.assertEqual(classify_instruction_kind('UTMALDG.2D'), 'tma')
        self.assertEqual(classify_instruction_kind('LDGSTS.E.128'), 'memory')
        self.assertEqual(classify_instruction_kind('MUFU.EX2'), 'sfu')
        self.assertEqual(classify_instruction_kind('FFMA'), 'fp_math')
        self.assertEqual(classify_instruction_kind('SHFL.BFLY'), 'reduce')
        self.assertEqual(classify_instruction_kind('STS.128'), 'memory')
        self.assertEqual(classify_instruction_kind('WARPGROUP.DEPBAR.LE'), 'sync')
        self.assertEqual(classify_instruction_kind('BRA'), 'control')
        self.assertEqual(classify_instruction_kind('IADD3'), 'int_addr')

        rows = [
            # Covered WGMMA block at flash.cu:700-702
            SourceRow(0x100, 'HGMMA.64x128x16.BF16', None, 'R0, desc', (('/src/flash.cu', 700),)),
            SourceRow(0x110, 'WARPGROUP.DEPBAR.LE', None, 'gsb0, 0x0', (('/src/flash.cu', 702),)),
            # Uncovered SFU exp + rescale block at flash.cu:820-822 (2 non-contiguous PC islands -> inlined_copies=2)
            SourceRow(0x200, 'MUFU.EX2', None, 'R4, R4', (('/src/flash.cu', 820),)),
            SourceRow(0x210, 'MUFU.EX2', None, 'R5, R5', (('/src/flash.cu', 821),)),
            SourceRow(0x220, 'FMUL', None, 'R6, R6, R7', (('/src/flash.cu', 822),)),
            SourceRow(0x400, 'MUFU.EX2', None, 'R8, R8', (('/src/flash.cu', 820),)),
        ]
        report = {
            'kernel': 'fa3_demo',
            'sites': [
                {'site_id': 1, 'name': 'wgmma_wait', 'phase': 'start', 'original_pc': 0x100},
                {'site_id': 2, 'name': 'wgmma_wait', 'phase': 'end', 'original_pc': 0x110},
            ],
        }
        pcsamp = {0x200: (120, 'math_pipe_throttle'), 0x110: (40, 'wait')}
        res = inspect_rows(rows, 'fa3_demo', report=report, pcsamp_by_pc=pcsamp)
        blocks = cast(list[dict[str, object]], res['blocks'])
        self.assertEqual(len(blocks), 2)
        # Highest PC stalls block (SFU exp at L820-822) ranks first!
        sfu_blk = blocks[0]
        self.assertEqual(sfu_blk['dominant_kind'], 'sfu')
        self.assertEqual(sfu_blk['start_line'], 820)
        self.assertEqual(sfu_blk['end_line'], 822)
        self.assertEqual(sfu_blk['inlined_copies'], 2)
        self.assertEqual(sfu_blk['pc_stalls'], 120)
        self.assertEqual(sfu_blk['top_stall_reason'], 'math_pipe_throttle')
        self.assertEqual(sfu_blk['covered_by_sites'], [])
        self.assertEqual(sfu_blk['sfu_opcodes'], {'MUFU.EX2': 3})
        self.assertEqual(sfu_blk['suggested_flag'], '--range sfu_L820=flash.cu:820-822')

        # Half-open [start, end) coverage: instruction at 0x110 (end_pc) is NOT covered, so --uncovered keeps it!
        uncovered = inspect_rows(rows, 'fa3_demo', report=report, uncovered_only=True)
        unc_blocks = cast(list[dict[str, object]], uncovered['blocks'])
        self.assertEqual(len(unc_blocks), 2)
        self.assertEqual(unc_blocks[0]['dominant_kind'], 'sfu')
        self.assertEqual(unc_blocks[1]['pc_span'], ['0x110', '0x110'])
        table = format_inspect_table(res)
        self.assertIn('flash.cu:820-822', table)
        self.assertIn('--range sfu_L820=flash.cu:820-822', table)

    def test_inspect_capture_dir_offline_real_pcsamp_schema_and_full_paths(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'patched.json').write_text(json.dumps({
                'kernel': 'demo_softmax',
                'sites': [
                    {'site_id': 1, 'name': 'mma_0', 'phase': 'start', 'original_pc': 0x10},
                    {'site_id': 2, 'name': 'mma_0', 'phase': 'end', 'original_pc': 0x30},
                ],
                'sass': {
                    'version': 1,
                    'files': ['/repo/a/softmax.cu', '/repo/b/softmax.cu'],
                    'file_lines': {
                        '16': [0, 100],
                        '32': [0, 101],
                        '48': [1, 200],
                        '64': [1, 201],
                    },
                    'instructions': {
                        '16': 'HGMMA.64x128x16.BF16 R0, desc',
                        '32': 'WARPGROUP.DEPBAR.LE gsb0, 0x0',
                        '48': 'MUFU.EX2 R4, R4',
                        '64': 'FFMA R5, R4, R6, R7',
                    },
                    'lines': {
                        '16': 'softmax.cu:100',
                        '32': 'softmax.cu:101',
                        '48': 'softmax.cu:200',
                        '64': 'softmax.cu:201',
                    },
                },
            }))
            # Real pc_sampler.h schema: dominant_reason + reasons
            (root / 'pcsamp.json').write_text(json.dumps({
                'kernel': 'demo_softmax',
                'pcs': [{
                    'pc': 48, 'stalled_samples': 85,
                    'dominant_reason': 'math_pipe_throttle',
                    'reasons': {'math_pipe_throttle': 85},
                }],
            }))
            res = inspect_target(root, uncovered_only=True, kind_filter={'sfu'})
            blocks = cast(list[dict[str, object]], res['blocks'])
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0]['file'], '/repo/b/softmax.cu')
            self.assertEqual(blocks[0]['dominant_kind'], 'sfu')
            self.assertEqual(blocks[0]['pc_stalls'], 85)
            self.assertEqual(blocks[0]['top_stall_reason'], 'math_pipe_throttle')
            # Smoke CLI invocation
            aiket_main(['inspect', str(root), '--uncovered', '--kind', 'sfu', '--json'])

    def test_incremental_sites_validation_and_merge(self) -> None:
        # Allowed: --sites combined with --range/--mark/--sync
        cfg_ok: SpliceConfig = {'sites': '/tmp/base.json', 'ranges': ['exp=flash.cu:820-825']}
        validate_sources(cfg_ok)

        # Still forbidden: --auto combined with --sites, or --source combined with --sites
        with self.assertRaises(ValueError):
            validate_sources({'auto_mode': 'skeleton', 'sites': '/tmp/base.json'})
        with self.assertRaises(ValueError):
            validate_sources({'sites': '/tmp/base.json', 'sources': ['flash.cu']})

        base = {
            'kernel': 'fa3_k',
            'resolution_mode': 'auto_skeleton',
            'sites': [
                {'site_id': 1, 'name': 'wgmma_wait_0', 'phase': 'start', 'original_pc': 0x100},
                {'site_id': 2, 'name': 'wgmma_wait_0', 'phase': 'end', 'original_pc': 0x120},
            ],
            'warnings': ['base_warn'],
        }
        extra = {
            'kernel': 'fa3_k',
            'resolution_mode': 'line_ranges',
            'sites': [
                # Duplicate of site 1 (should be deduped!)
                {'site_id': 1, 'name': 'wgmma_wait_0', 'phase': 'start', 'original_pc': 0x100},
                {'site_id': 2, 'name': 'softmax_exp', 'phase': 'start', 'original_pc': 0x200},
                {'site_id': 3, 'name': 'softmax_exp', 'phase': 'end', 'original_pc': 0x240},
            ],
            'warnings': ['extra_warn'],
        }
        merged = merge_site_plans(base, extra)
        # Auto base mode preserves auto_* prefix so window_shift stays 0.
        self.assertEqual(merged['resolution_mode'], 'auto_skeleton_incremental')
        sites = cast(list[dict[str, object]], merged['sites'])
        self.assertEqual(len(sites), 4)
        self.assertEqual([s['site_id'] for s in sites], [1, 2, 3, 4])
        self.assertEqual([s['name'] for s in sites], ['wgmma_wait_0', 'wgmma_wait_0', 'softmax_exp', 'softmax_exp'])
        self.assertEqual(merged['warnings'], ['base_warn', 'extra_warn'])

        # Legacy meaning sites at same PC with distinct logical boundaries (A end vs B start) must not collapse.
        legacy_base = {
            'kernel': 'fa3_k',
            'sites': [{'site_id': 1, 'meaning': 'phase_a end', 'original_pc': 0x100}],
        }
        legacy_extra = {
            'kernel': 'fa3_k',
            'sites': [{'site_id': 1, 'meaning': 'phase_b start', 'original_pc': 0x100}],
        }
        legacy_merged = merge_site_plans(legacy_base, legacy_extra)
        self.assertEqual(len(cast(list[object], legacy_merged['sites'])), 2)

        # Conflicting payloads at the same site must fail explicitly rather than silently keeping the old one.
        with self.assertRaises(ValueError):
            merge_site_plans(
                {'kernel': 'fa3_k', 'sites': [{'site_id': 1, 'name': 'x', 'phase': 'mark', 'original_pc': 0x100, 'payload_register': 4}]},
                {'kernel': 'fa3_k', 'sites': [{'site_id': 1, 'name': 'x', 'phase': 'mark', 'original_pc': 0x100, 'payload_register': 7}]},
            )

        with self.assertRaises(ValueError):
            merge_site_plans(base, {'kernel': 'other_k', 'sites': []})


if __name__ == '__main__':
    unittest.main()
