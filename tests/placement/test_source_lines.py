"""Map source lines and CUDA markers to the original SASS."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.fixtures.sass import loop_text, source_listing
from aiket.isa import Control, encode_nop
from aiket.isa.emit import encode_bra
from aiket.placement.lines import (
    LineRangeSpec, format_line_site_preview, parse_point_spec, parse_range_spec, resolve_line_sites_from_listing,
    scan_source_markers,
)


class SourceLocationTests(unittest.TestCase):
    def test_parse_source_rows_wgmma_lowercase_shape_and_uniform_predicates(self) -> None:
        from aiket.isa.lineinfo import parse_source_rows

        listing = """
        .section .text.wgmma_kernel,"ax",@progbits
wgmma_kernel:
        //## File "/work/fa3.cu", line 42
        /*0000*/                   HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0 ;
        /*0010*/                   QGMMA.64x128x32.F32.E4M3.E4M3 R32, desc[UR6], desc[UR8] ;
        /*0020*/              @UP0 UMOV UR4, 0x1 ;
        /*0030*/             @!UP1 UBRA `(.L_x_1) ;
        /*0040*/              @!P0 EXIT ;
//---------------------
"""
        rows = parse_source_rows(listing, 'wgmma_kernel')
        self.assertEqual([r.pc for r in rows], [0x0, 0x10, 0x20, 0x30, 0x40])
        self.assertEqual(rows[0].opcode, 'HGMMA.64x64x16.F32.BF16')
        self.assertIsNone(rows[0].predicate)
        self.assertEqual(rows[1].opcode, 'QGMMA.64x128x32.F32.E4M3.E4M3')
        self.assertEqual((rows[2].predicate, rows[2].opcode), ('@UP0', 'UMOV'))
        self.assertEqual((rows[3].predicate, rows[3].opcode), ('@!UP1', 'UBRA'))
        self.assertEqual((rows[4].predicate, rows[4].opcode), ('@!P0', 'EXIT'))

    def test_same_basename_requires_disambiguation(self) -> None:
        listing = """.text.k:
        //## File "/a/kernel.cu", line 12 inlined at "/b/kernel.cu", line 12
        /*0000*/ MOV ;
        /*0010*/ EXIT ;"""
        with self.assertRaisesRegex(ValueError, '/a/kernel.cu.*?/b/kernel.cu'):
            resolve_line_sites_from_listing(listing, 'k', b'', points=[parse_point_spec('p=kernel.cu:12', 'mark')])
        plan = resolve_line_sites_from_listing(listing, 'k', b'', points=[parse_point_spec('p=b/kernel.cu:12', 'mark')])
        self.assertEqual(plan['sites'][0]['source_resolution']['resolved_file'], '/b/kernel.cu')

    def test_parse_range_and_point_specs(self) -> None:
        r1 = parse_range_spec('softmax=tiled_softmax.cu:24-31')
        self.assertEqual((r1.name, r1.file_hint, r1.start_line, r1.end_line, r1.start_occ, r1.end_occ),
                         ('softmax', 'tiled_softmax.cu', 24, 31, 1, 1))
        r2 = parse_range_spec('inner=42@2-50@2')
        self.assertEqual((r2.name, r2.file_hint, r2.start_line, r2.end_line, r2.start_occ, r2.end_occ),
                         ('inner', None, 42, 50, 2, 2))
        p1 = parse_point_spec('mid=kernel.cu:60@1', 'sync')
        self.assertEqual((p1.name, p1.phase, p1.file_hint, p1.line, p1.occ),
                         ('mid', 'sync', 'kernel.cu', 60, 1))
        with self.assertRaises(ValueError):
            parse_range_spec('bad=kernel.cu:50-40')
        with self.assertRaises(ValueError):
            parse_point_spec('missing_eq:10', 'mark')

    def test_checked_occurrences_require_explicit_in_bounds_indices(self) -> None:
        spec = parse_range_spec('proj=dir/op.cuh:10@1/3-20@2/4')
        self.assertEqual((spec.file_hint, spec.start_occ, spec.start_total, spec.end_occ, spec.end_total),
                         ('dir/op.cuh', 1, 3, 2, 4))
        for value in ('10/1-20', '10-20/2', '10@2/1-20', '10-20@0/1', '10-20@1/0', '10@1/-20'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_range_spec(f'proj={value}')
        with self.assertRaisesRegex(ValueError, 'proj start requires explicit'):
            LineRangeSpec('proj', None, 10, 20, start_total=2)

    def test_resolve_line_sites_detects_loops_occurrences_and_renders_preview(self) -> None:
        listing = source_listing('/tmp/demo.cu', [
            (10, 'MOV R0, RZ'), (20, 'LDG.E R1, [R2.64]'), (21, 'FFMA R3, R1, R1, R3'),
            (21, 'FADD R3, R3, R1'), (25, 'IADD3 R0, R0, 0x1, RZ'), (25, '@!P0 BRA loop'),
            (20, 'LDG.E R4, [R2.64]'), (30, 'STG.E [R2.64], R3'), (30, 'EXIT'),
        ], 'demo_kernel')
        text_bytes = loop_text(9, (0, 0x50, 0x10))
        plan = resolve_line_sites_from_listing(
            listing, 'demo_kernel', text_bytes, ranges=[parse_range_spec('compute=demo.cu:20-21')],
            points=[parse_point_spec('epilogue=demo.cu:30', 'mark')],
        )
        sites = plan['sites']
        self.assertEqual([(s['phase'], s['original_pc']) for s in sites],
                         [('start', 0x10), ('end', 0x40), ('mark', 0x70)])
        start_res = sites[0]['source_resolution']
        assert isinstance(start_res, dict)
        self.assertEqual(start_res['enclosing_loops'], [[0x10, 0x50]])
        self.assertEqual(start_res['total_occurrences'], 2)
        self.assertTrue(any('2 code regions' in str(w) for w in start_res['warnings']))

        mismatch = resolve_line_sites_from_listing(
            listing, 'demo_kernel', text_bytes, ranges=[parse_range_spec('cross=demo.cu:10-21')],
        )
        warnings = mismatch['sites'][1]['source_resolution']['warnings']
        self.assertTrue(any('loop_mismatch' in warning for warning in warnings))

        preview = format_line_site_preview(plan)
        self.assertIn('AIKET Site Placement Preview (Source <-> SASS)', preview)
        self.assertIn('/*0010*/ LDG.E R1, [R2.64]', preview)
        self.assertIn('<-- probe inserted BEFORE this', preview)
        self.assertIn('loop: 0x10..0x50', preview)


class RangeBoundaryTests(unittest.TestCase):
    def test_checked_occurrences_count_regions_and_pin_each_boundary(self) -> None:
        listing = source_listing('op.cuh', [
            (10, 'MOV'), (10, 'MOV'), (11, 'FFMA'), (8, 'BAR.SYNC'),
            (10, 'LDSM'), (11, 'HMMA'), (12, 'EXIT'),
        ])
        for value, expected in [('10@2/2-11@2/2', [64, 96]), ('10@2/2-11', [64, 96]),
                                ('10@1/2-11@1', [0, 48]), ('10-11@2/2', [64, 96])]:
            with self.subTest(value=value):
                spec = parse_range_spec(f'proj=op.cuh:{value}')
                plan = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[spec])
                self.assertEqual([s['original_pc'] for s in plan['sites']], expected)
                self.assertEqual([s['source_resolution']['total_occurrences'] for s in plan['sites']], [2, 2])
        for value, expected in [('10@1/1-11', 'start at line 10 expected a region count of 1, found 2'),
                                ('10-11@3/3', 'end at line 11 expected a region count of 3, found 2')]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, f'proj {expected}'):
                resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec(f'proj={value}')])

    def test_checked_boundaries_reject_missing_lines_and_non_increasing_pcs(self) -> None:
        listing = source_listing('k.cu', [(12, 'MOV'), (10, 'FFMA'), (14, 'EXIT')])
        for value, expected in [('9@1/1-10', 'start at line 9 expected a region count of 1, found 0'),
                                ('10-11@1/1', 'end at line 11 expected a region count of 1, found 0'),
                                ('10@1/1-12@1', 'expected end PC after start PC 0x10, found 0x10'),
                                ('14-14@1/1', 'expected end PC after start PC 0x20, found 0x20')]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, f'proj {expected}'):
                resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec(f'proj={value}')])
        # Endpoints without a count retain legacy snapping.
        plan = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec('proj=9@1-10@1/1')])
        self.assertEqual([s['original_pc'] for s in plan['sites']], [16, 32])

    def test_default_end_follows_relocated_start_even_across_source_lines(self) -> None:
        listing = source_listing('k.cu', [
            (20, 'S2UR'), (21, 'UMOV'), (10, 'BAR.SYNC'), (20, 'LDSM'),
            (21, 'HMMA'), (30, 'MEMBAR'), (21, 'MOV'), (21, 'EXIT'),
        ])
        plan = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec('work=20-21')])
        self.assertEqual([s['original_pc'] for s in plan['sites']], [48, 80])
        self.assertEqual(plan['sites'][1]['source_resolution']['occurrence'], 2)
        self.assertIn('before later-line barrier', format_line_site_preview(plan))
        pinned = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec('work=20-21@1')])
        self.assertEqual([s['original_pc'] for s in pinned['sites']], [48, 32])
        self.assertTrue(pinned['range_audits'][0]['non_increasing'])
        with self.assertRaisesRegex(ValueError, 'work expected end PC after start PC 0x30, found 0x20'):
            resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec('work=20-21@1/3')])
        with self.assertRaisesRegex(ValueError, 'no target after start PC 0x30.*@OCC'):
            resolve_line_sites_from_listing(listing.split('/*0030*/')[0] + '/*0030*/ EXIT ;', 'k', b'',
                                            ranges=[parse_range_spec('work=20-21')])

    def test_control_flow_and_side_entry_block_hoisting(self) -> None:
        for before, middle, target in [('NOP', '@P0 BRA label', 80), ('NOP', '@P0 EXIT', None),
                                       ('@P0 BRA label', 'NOP', 48), ('NOP', 'CALL.REL.NOINC label', None)]:
            with self.subTest(before=before, middle=middle):
                listing = f""".text.k:
                /*0000*/ {before} ;
                //## File "k.cu", line 20
                /*0010*/ MOV ;
                //## File "k.cu", line 10
                /*0020*/ {middle} ;
                /*0030*/ BAR.SYNC ;
                //## File "k.cu", line 20
                /*0040*/ LDSM ;
                /*0050*/ EXIT ;"""
                words = [encode_nop(Control())] * 6
                if target is not None:
                    pc = 0 if before.startswith('@') else 32
                    words[pc // 16] = encode_bra(0, False, pc, target, Control())
                text = b''.join(word.to_bytes(16, 'little') for word in words)
                plan = resolve_line_sites_from_listing(listing, 'k', text, points=[parse_point_spec('p=20', 'mark')])
                self.assertEqual(plan['sites'][0]['original_pc'], 16)
                self.assertRegex(format_line_site_preview(plan), 'ambiguous control flow.*@OCC')

    def test_hoisted_setup_and_explicit_occurrence(self) -> None:
        for line, cuts in [(109, [(95, 'BAR.SYNC')]), (111, [(94, 'DEPBAR.LE'), (96, 'BAR.SYNC')])]:
            body = [(line, 'S2UR')]
            for cut in cuts:
                body.extend([cut, (line, 'UMOV')])
            body[-1] = (line, 'LDSM.16.M88.2')
            body.extend([(line + 1, 'HMMA'), (line + 2, '@P0 BRA loop')])
            listing = source_listing('kernel.cu', body)
            tail = (len(body) - 1) * 16
            text = bytes(tail) + encode_bra(0, False, tail, 0, Control()).to_bytes(16, 'little')
            with self.subTest(line=line):
                plan = resolve_line_sites_from_listing(
                    listing, 'k', text, ranges=[parse_range_spec(f'work=kernel.cu:{line}-{line}')],
                    points=[parse_point_spec(f'point=kernel.cu:{line}', 'mark')])
                start, end, point = plan['sites']
                self.assertEqual((start['original_pc'], end['original_pc'], point['original_pc']),
                                 (tail - 32, tail - 16, tail - 32))
                resolution = start['source_resolution']
                self.assertFalse(resolution['explicit_occ'])
                self.assertEqual(resolution['barrier_hoisted_from_pc'], 0)
                self.assertEqual([b['line'] for b in resolution['skipped_barriers']], [n for n, op in cuts])
                self.assertIn('anchored post-barrier', format_line_site_preview(plan))
                pinned = resolve_line_sites_from_listing(
                    listing, 'k', text, ranges=[parse_range_spec(f'work=kernel.cu:{line}@1-{line+1}')],
                    points=[parse_point_spec(f'point=kernel.cu:{line}@1', 'sync')])
                start, end, point = pinned['sites']
                self.assertTrue(start['source_resolution']['explicit_occ'])
                self.assertEqual((start['original_pc'], point['original_pc']), (0, 0))
                self.assertIn('explicit @1', format_line_site_preview(pinned))
                self.assertNotIn('Use @OCC to pin a region', format_line_site_preview(pinned))
                warnings = pinned['range_audits'][0]['warnings']
                self.assertIn(f'barrier_line_leak: 0x10 {cuts[0][1]} at kernel.cu:L{cuts[0][0]}', warnings[0])

    def test_macro_snap_before_trailing_barrier_and_missing_line_hints(self) -> None:
        listing = """.text.k:
        //## File "kernel.cu", line 109
        /*0000*/ S2UR ;
        //## File "kernel.cu", line 95
        /*0010*/ BAR.SYNC ;
        //## File "kernel.cu", line 109
        /*0020*/ LDSM.16.M88.2 ;
        /*0030*/ LDSM.16.M88.2 ;
        //## File "kernel.cu", line 112
        /*0040*/ WARPGROUP.DEPBAR.LE ;
        //## File "kernel.cu", line 109
        /*0050*/ LDSM.16.M88.2 ;
        //## File "kernel.cu", line 113
        /*0060*/ EXIT ;"""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'kernel.cu'
            source.write_text('\n' * 107 + 'AIKET_START("work");\nwork();\nAIKET_END("work");\n')
            ranges, points = scan_source_markers([source])
            plan = resolve_line_sites_from_listing(listing, 'k', b'', ranges=ranges, points=points)
        self.assertEqual([s['original_pc'] for s in plan['sites']], [32, 64])
        self.assertIn('before later-line barrier 0x40 WARPGROUP.DEPBAR.LE', format_line_site_preview(plan))
        self.assertFalse(plan['range_audits'][0]['warnings'])
        forced = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec('work=109-109@3')])
        self.assertEqual(forced['sites'][1]['original_pc'], 96)
        self.assertIn('barrier_line_leak', forced['range_audits'][0]['warnings'][0])
        with self.assertRaisesRegex(ValueError, r'L109: LDSM.16.M88.2 \(4 insns, 3 regions\)'):
            resolve_line_sites_from_listing(listing, 'k', b'', points=[parse_point_spec('probe=kernel.cu:107', 'mark')])

    def test_end_snap_skips_lines_with_only_earlier_pcs(self) -> None:
        # Requesting 20-25 where line 25 has no SASS and line 24 was scheduled before line 20
        # should keep snapping downward to line 23 (after start PC) instead of failing on line 24.
        listing = source_listing('k.cu', [
            (24, 'MOV R1, R2'),
            (20, 'LDG.E R3, [R4.64]'),
            (23, 'FFMA R3, R3, R3, R3'),
            (30, 'EXIT'),
        ])
        plan = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec('work=20-25')])
        self.assertEqual([s['original_pc'] for s in plan['sites']], [0x10, 0x30])
        self.assertEqual(plan['sites'][1]['source_resolution']['matched_line'], 23)

        # P2-06: Implicit end snapping must never cross into a different source file.
        cross_file = """.text.k:
        //## File "kernel.cu", line 24
        /*0000*/ MOV R1, R2 ;
        //## File "kernel.cu", line 20
        /*0010*/ LDG.E R3, [R4.64] ;
        //## File "inline.h", line 23
        /*0020*/ FFMA R3, R3, R3, R3 ;
        //## File "kernel.cu", line 30
        /*0030*/ EXIT ;"""
        cross_plan = resolve_line_sites_from_listing(cross_file, 'k', b'', ranges=[parse_range_spec('work=20-25')])
        self.assertEqual([s['original_pc'] for s in cross_plan['sites']], [0x10, 0x20])
        self.assertEqual(cross_plan['sites'][1]['source_resolution']['resolved_file'], 'kernel.cu')
        self.assertEqual(cross_plan['sites'][1]['source_resolution']['matched_line'], 20)

    def test_hoisting_never_crosses_files_or_loops(self) -> None:
        listing = """.text.k:
        //## File "kernel.cu", line 20
        /*0000*/ MOV ;
        //## File "other.cu", line 10
        /*0010*/ MEMBAR.ALL.CTA ;
        //## File "kernel.cu", line 20
        /*0020*/ LDS ;
        /*0030*/ @P0 BRA loop ;"""
        for alternate, head in [(listing, 0), (listing.replace('other.cu', 'kernel.cu'), 32)]:
            text = bytes(48) + encode_bra(0, False, 48, head, Control()).to_bytes(16, 'little')
            plan = resolve_line_sites_from_listing(alternate, 'k', text, points=[parse_point_spec('p=20', 'mark')])
            self.assertEqual(plan['sites'][0]['original_pc'], 0)
            self.assertEqual(plan['sites'][0]['source_resolution']['total_occurrences'], 2)


class SourceMarkerTests(unittest.TestCase):
    def test_scoped_events_resolve_to_existing_sites_and_payloads(self) -> None:
        source = """enum class Step { Compute, Ready };
__global__ void k(float* x, int tiles) {
    for (int t = 0; t < tiles; ++t) {
        AIKET_BEGIN(Step::Compute, t);
        x[t] *= 2.0f;
        AIKET_END(Step::Compute);
    }
    AIKET_INSTANT(Step::Ready, 0u);
    x[0] = 0;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'k.cu'
            path.write_text(source)
            ranges, points = scan_source_markers([path])
            listing = source_listing(path, [
                (3, 'UMOV UR4, URZ'), (5, 'LDG.E R1, [R2.64]'), (5, 'FMUL R1, R1, 2.0'),
                (5, 'STG.E [R2.64], R1'), (3, 'UIADD3 UR4, UR4, 0x1, URZ'), (3, '@!P0 BRA loop'),
                (9, 'STG.E [R2.64], RZ'), (10, 'EXIT'),
            ])
            plan = resolve_line_sites_from_listing(listing, 'k', loop_text(8, (0, 0x50, 0x10)),
                                                   ranges=ranges, points=points)
            with self.assertRaisesRegex(ValueError, 'No SASS instructions found for Compute'):
                resolve_line_sites_from_listing(source_listing(path, [(9, 'EXIT')]), 'k', b'', ranges=ranges)
            with self.assertRaisesRegex(ValueError, 'cannot bind payload'):
                resolve_line_sites_from_listing(listing, 'k', b'', ranges=ranges)
        start, end, mark = plan['sites']
        self.assertEqual([(s['site_id'], s['name'], s['phase'], s['original_pc']) for s in plan['sites']],
                         [(1, 'Compute', 'start', 0x10), (2, 'Compute', 'end', 0x40), (3, 'Ready', 'mark', 0x60)])
        self.assertEqual((start['payload_ur'], start['payload_addend']), (4, 0))
        self.assertFalse(end['has_payload'])
        self.assertEqual((mark['has_payload'], mark['payload_addend']), (True, 0))
        self.assertIn('k.cu:macro L4 -> L5', format_line_site_preview(plan))
        self.assertIn('k.cu:macro L8 -> L9', format_line_site_preview(plan))

    def test_scoped_events_do_not_resolve_across_files_or_merge_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / 'a.cuh'
            second = Path(directory) / 'b.cu'
            first.write_text('enum class Step { ready };\nAIKET_INSTANT(Step::ready);')
            for body, reason in [
                ('AIKET_INSTANT(Step::other);', 'unknown event type'),
                ('enum class Next { ready }; AIKET_INSTANT(Next::ready);', 'ambiguous event label'),
                ('AIKET_POINT("ready");', 'ambiguous event label'),
                ('AIKET_DECLARE_POINT(3, "ready"); AIKET_EVENT_POINT(3);', 'ambiguous event label'),
            ]:
                second.write_text(body)
                with self.subTest(body=body), self.assertRaisesRegex(ValueError, f'b.cu:1: {reason}'):
                    scan_source_markers([first, second])

    def test_scan_named_and_numbered_markers_ignores_comments(self) -> None:
        source = """// AIKET_START(commented_out)
/* AIKET_START(block_comment) */
AIKET_DECLARE_RANGE(1, 2, "smem_load");
AIKET_DECLARE_RANGE(10, 11, "vec_scale");
AIKET_DECLARE_SYNC(12, "mid_sync");

__global__ void k(float* x) {
    AIKET_START(fast_phase);
    x[0] = 1.0f;
    AIKET_END(fast_phase);
    AIKET_RANGE_START_PAYLOAD(1, 0);
    x[1] = 2.0f;
    AIKET_RANGE_END_PAYLOAD(2, 0);
    AIKET_RANGE_START(10);
    x[2] = 3.0f;
    AIKET_RANGE_END(11);
    AIKET_SYNC_ANCHOR(12);
    AIKET_POINT(done_mark);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            cu_path = Path(tmp) / 'sample.cu'
            cu_path.write_text(source)
            ranges, points = scan_source_markers([cu_path])
            self.assertEqual(
                [(r.name, r.start_line, r.end_line, r.origin) for r in ranges],
                [
                    ('fast_phase', 8, 10, 'source_macro'),
                    ('smem_load', 11, 13, 'source_macro'),
                    ('vec_scale', 14, 16, 'source_macro'),
                ],
            )
            self.assertEqual(
                [(p.name, p.phase, p.line, p.origin) for p in points],
                [
                    ('mid_sync', 'sync', 17, 'source_macro'),
                    ('done_mark', 'mark', 18, 'source_macro'),
                ],
            )

            bad_path = Path(tmp) / 'bad.cu'
            bad_path.write_text('AIKET_START(unclosed);\n')
            with self.assertRaises(ValueError):
                scan_source_markers([bad_path])

    def test_numbered_markers_ignore_literal_text_and_keep_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'k.cu'
            path.write_text('const char *text = "AIKET_MARK(9)"; AIKET_MARK_PAYLOAD(3, 0u);\n')
            _, points = scan_source_markers([path])
        self.assertEqual([(point.name, point.payload_expr) for point in points], [('site_3', '0')])
