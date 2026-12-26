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
from aiket.placement.lines import parse_range_spec, resolve_line_sites_from_listing
from aiket.placement.plan import (
    extract_site_plan, infer_sites_default_capacity, merge_site_plans, resolve_sites_path, validate_sources,
)
from aiket.placement.ranges import format_loop_nest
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

    def test_hex_pc_range_spec_and_hot_copies_and_dir_sites_resolution(self) -> None:
        # 1. --range NAME=0xSTART-0xEND parsing and resolution
        spec = parse_range_spec('max_exp=0x0020-0x0040')
        self.assertEqual((spec.name, spec.start_pc, spec.end_pc), ('max_exp', 0x20, 0x40))
        with self.assertRaises(ValueError):
            parse_range_spec('bad=0x40-0x20')
        with self.assertRaises(ValueError):
            parse_range_spec('bad=0x28-0x40')

        listing = (
            '\t.section\t.text.demo_k,"ax",@progbits\n'
            '\t.global\tdemo_k\n'
            'demo_k:\n'
            '/*0000*/ NOP ;\n'
            '/*0010*/ NOP ;\n'
            '/*0020*/ MUFU.EX2 R4, R4 ;\n'
            '/*0030*/ FMUL R5, R4, R6 ;\n'
            '/*0040*/ EXIT ;\n'
        )
        plan = resolve_line_sites_from_listing(listing, 'demo_k', b'\x00' * 80, ranges=[spec])
        sites = cast(list[dict[str, object]], plan['sites'])
        self.assertEqual([(s['name'], s['phase'], s['original_pc']) for s in sites],
                         [('max_exp', 'start', 0x20), ('max_exp', 'end', 0x40)])

        # 2. Single-line multi-copy hotspot in inspect_rows surfaces hot_copies and half-open PC --range flag
        rows = [
            SourceRow(0x100, 'MUFU.EX2', None, 'R1, R1', (('/src/softmax.h', 85),)),
            SourceRow(0x110, 'NOP', None, '', (('/src/softmax.h', 90),)),
            SourceRow(0x200, 'MUFU.EX2', None, 'R4, R4', (('/src/softmax.h', 85),)),
            SourceRow(0x210, 'MUFU.EX2', None, 'R5, R5', (('/src/softmax.h', 85),)),
            SourceRow(0x220, 'FADD', None, 'R6, R5, R4', (('/src/softmax.h', 91),)),
        ]
        insp = inspect_rows(rows, 'demo_k', pcsamp_by_pc={0x200: (500, 'math_pipe_throttle'), 0x100: (10, 'wait')}, gap_lines=0)
        sfu_blk = cast(list[dict[str, object]], insp['blocks'])[0]
        self.assertEqual(sfu_blk['inlined_copies'], 2)
        self.assertEqual(sfu_blk['suggested_flag'], '--range sfu_L85=0x200-0x220')
        hot_copies = cast(list[dict[str, object]], sfu_blk['hot_copies'])
        self.assertEqual(hot_copies[0], {'start_pc': '0x200', 'end_pc': '0x220', 'insns': 2, 'stalls': 500})

        # 3. resolve_sites_path accepts a capture directory (preferring sites.json, falling back to patched.json)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            patched = {
                'kernel': 'demo_k',
                'backend': 'standalone_sm_clock',
                'resolution_mode': 'auto_skeleton',
                'async_bindings': {'version': 1},
                'sites': [
                    {'site_id': 1, 'name': 'w0', 'phase': 'start', 'original_pc': 0x20,
                     'payload_register': None, 'payload_addend': 0, 'has_payload': False},
                    {'site_id': 2, 'name': 'w0', 'phase': 'end', 'original_pc': 0x40},
                ],
                'sass': {'instructions': {}},
            }
            (root / 'patched.json').write_text(json.dumps(patched))
            self.assertEqual(resolve_sites_path(root), root / 'patched.json')
            extracted = extract_site_plan(patched)
            self.assertEqual(extracted['async_bindings'], {'version': 1})
            self.assertNotIn('sass', extracted)
            ex_sites = cast(list[dict[str, object]], extracted['sites'])
            self.assertEqual(ex_sites[1]['meaning'], 'w0 end')
            self.assertNotIn('payload_addend', ex_sites[0])
            (root / 'sites.json').write_text(json.dumps(extracted))
            self.assertEqual(resolve_sites_path(root), root / 'sites.json')

    def test_no_lineinfo_sass_block_fallback_capacity_inheritance_and_loop_nest(self) -> None:
        # 1. Stripped cubin (0 lineinfo frames) falls back to contiguous SASS semantic blocks.
        self.assertEqual(classify_instruction_kind('LDG.E.STRONG.SYS'), 'sys_mem')
        self.assertEqual(classify_instruction_kind('ATOMG.SYS.ADD'), 'sys_mem')
        rows = [
            SourceRow(0x100, 'WARPGROUP.DEPBAR.LE', None, 'gsb0, 0x0', ()),
            SourceRow(0x110, 'NOP', None, '', ()),
            SourceRow(0x200, 'LDG.E.STRONG.SYS', None, 'R2, [R4.64]', ()),
            SourceRow(0x210, 'IADD3', None, 'R3, R2, 0x1, RZ', ()),
            SourceRow(0x220, 'LDG.E.STRONG.SYS', None, 'R5, [R4.64+0x4]', ()),
            SourceRow(0x230, 'EXIT', None, '', ()),
        ]
        report = {
            'kernel': 'stripped_moe',
            'sites': [
                {'site_id': 1, 'name': 'w0', 'phase': 'start', 'original_pc': 0x100},
                {'site_id': 2, 'name': 'w0', 'phase': 'end', 'original_pc': 0x110},
            ],
        }
        insp = inspect_rows(rows, 'stripped_moe', report=report, uncovered_only=True)
        self.assertEqual(insp['grouping'], 'sass_blocks')
        self.assertEqual(insp['mapped_instructions'], 0)
        blocks = cast(list[dict[str, object]], insp['blocks'])
        self.assertEqual(len(blocks), 1)
        blk = blocks[0]
        self.assertEqual(blk['dominant_kind'], 'sys_mem')
        self.assertEqual(blk['pc_span'], ['0x200', '0x220'])
        self.assertEqual(blk['suggested_flag'], '--range sys_mem_200=0x200-0x230')
        self.assertIn('LDG.E.STRONG.SYS', cast(list[str], blk['sample_opcodes']))
        table = format_inspect_table(insp)
        self.assertIn('SASS semantic blocks', table)
        self.assertIn('0x200-0x220', table)
        self.assertIn('--range sys_mem_200=0x200-0x230', table)

        # 2. Incremental --sites capacity inheritance preserves >=1024 for auto_* plans.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            auto_p = root / 'auto_sites.json'
            auto_p.write_text(json.dumps({'kernel': 'k', 'resolution_mode': 'auto_pcsamp', 'sites': []}))
            self.assertEqual(infer_sites_default_capacity(auto_p), 1024)
            custom_p = root / 'custom_sites.json'
            custom_p.write_text(json.dumps({'kernel': 'k', 'resolution_mode': 'line_ranges', 'sites': []}))
            self.assertEqual(infer_sites_default_capacity(custom_p), 128)
            big_p = root / 'patched.json'
            big_p.write_text(json.dumps({'kernel': 'k', 'capacity_per_warp': 4096, 'sites': []}))
            self.assertEqual(infer_sites_default_capacity(big_p), 4096)

        # 3. Deeply nested loops format concisely in hex.
        deep = [[0x100 * i, 0x100 * i + 0x80] for i in range(1, 8)]
        self.assertEqual(format_loop_nest(deep), '0x600..0x680, 0x700..0x780 (+5 outer)')
        self.assertEqual(format_loop_nest([]), 'outside loop')

    def test_caller_frame_selection_and_inspect_top_callers(self) -> None:
        from aiket.isa.lineinfo import pick_caller_frame

        frames = (
            ('/repo/deep_gemm/ptx/wgmma.cuh', 22),
            ('/repo/cutlass/include/cutlass/arch/barrier.h', 434),
            ('/repo/deep_gemm/impls/sm90_fp8_mega_moe.cuh', 1780),
            ('/repo/deep_gemm/impls/sm90_fp8_mega_moe.cuh', 2634),
        )
        self.assertEqual(pick_caller_frame(frames), ('/repo/deep_gemm/impls/sm90_fp8_mega_moe.cuh', 1780))
        all_wrappers = (
            ('/usr/local/cuda/include/sm_70_rt.hpp', 169),
            ('/repo/deep_gemm/ptx/ld_st.cuh', 151),
        )
        self.assertEqual(pick_caller_frame(all_wrappers), ('/repo/deep_gemm/ptx/ld_st.cuh', 151))
        self.assertIsNone(pick_caller_frame((('/repo/a.cu', 10),)))

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'patched.json').write_text(json.dumps({
                'kernel': 'moe_k',
                'sites': [],
                'sass': {
                    'version': 1,
                    'files': ['/repo/ptx/ld_st.cuh', '/repo/impls/sm90_fp8_mega_moe.cuh'],
                    'file_lines': {'16': [0, 151], '32': [0, 151]},
                    'caller_lines': {'16': [1, 1780], '32': [1, 1780]},
                    'instructions': {'16': 'LDS R2, [R4]', '32': 'STS [R4], R2'},
                    'lines': {'16': 'ld_st.cuh:151', '32': 'ld_st.cuh:151'},
                },
            }))
            insp = inspect_target(root, uncovered_only=True)
            blk = cast(list[dict[str, object]], insp['blocks'])[0]
            self.assertEqual(blk['top_callers'], ['sm90_fp8_mega_moe.cuh:1780'])


if __name__ == '__main__':
    unittest.main()
