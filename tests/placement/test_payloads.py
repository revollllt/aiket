"""Source expression and register bindings at original SASS boundaries."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import cast

from tests.fixtures.sass import loop_text, source_listing
from aiket.placement.lines import (
    format_line_site_preview, parse_payload_override, resolve_line_sites_from_listing, scan_source_markers,
)


class PayloadOverrideTests(unittest.TestCase):
    def test_uniform_register_with_signed_offset(self) -> None:
        ov = parse_payload_override('smem_load=UR4-1')
        self.assertEqual((ov.name, ov.reg_kind, ov.reg_num, ov.addend), ('smem_load', 'UR', 4, -1))
        with self.assertRaises(ValueError):
            parse_payload_override('bad=UR99')


class LoopCounterTests(unittest.TestCase):
    def test_loop_counter_tracks_increment_before_range_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cu_path = Path(tmp) / 'loop_demo.cu'
            cu_path.write_text(
                '__global__ void k(float* x, int tiles) {\n'
                '    for (int t = 0; t < tiles; ++t) {\n'
                '        AIKET_START(phase, t);\n'
                '        float v = x[t];\n'
                '        x[t] = v * 2.0f;\n'
                '        AIKET_END(phase, t);\n'
                '    }\n'
                '}\n'
            )
            ranges, points = scan_source_markers([cu_path])
            self.assertEqual(len(ranges), 1)
            self.assertEqual((ranges[0].start_payload_expr, ranges[0].end_payload_expr), ('t', 't'))

            listing = source_listing(cu_path, [
                (2, 'UMOV UR4, URZ'), (4, 'LDG.E R1, [R2.64]'), (2, 'UIADD3 UR4, UR4, 0x1, URZ'),
                (5, 'FMUL R1, R1, 2.0'), (5, 'STG.E [R2.64], R1'), (2, '@!P0 BRA loop'), (2, 'EXIT'),
            ])
            text_bytes = loop_text(7, (0, 0x50, 0x10))
            plan = resolve_line_sites_from_listing(listing, 'k', text_bytes, ranges=ranges, points=points)
            # The counter advances at 0x20, between the two observations.
            sites = cast(list[dict[str, object]], plan['sites'])
            self.assertEqual([(s['original_pc'], s['payload_ur'], s['payload_addend']) for s in sites],
                             [(0x10, 4, 0), (0x50, 4, -1)])
            preview = format_line_site_preview(plan)
            self.assertIn("Payload : UR4 (inferred from loop 't'", preview)
            self.assertIn("Payload : UR4 -1 (inferred from loop 't'", preview)

            # nvcc can initialize a counter in the upper half of a 64-bit zero.
            paired = listing.replace('UMOV UR4, URZ', 'CS2R R10, SRZ').replace(
                'UIADD3 UR4, UR4, 0x1, URZ', 'VIADD R11, R11, 0x1')
            plan = resolve_line_sites_from_listing(paired, 'k', text_bytes, ranges=ranges)
            preview = format_line_site_preview(plan)
            self.assertIn("Payload : R11 (inferred from loop 't'", preview)
            self.assertIn("Payload : R11 -1 (inferred from loop 't'", preview)
            for instruction, replacement in [('CS2R ', 'CS2R.32 '), ('LDG.E R1, [R2.64]', 'MOV R11, R8'),
                                             ('FMUL R1, R1, 2.0', 'MOV.64 R10, R8')]:
                with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, 'cannot bind payload'):
                    resolve_line_sites_from_listing(paired.replace(instruction, replacement), 'k', text_bytes, ranges=ranges)

            scalar = paired.replace('VIADD ', 'IADD ')
            plan = resolve_line_sites_from_listing(scalar, 'k', text_bytes, ranges=ranges)
            sites = cast(list[dict[str, object]], plan['sites'])
            self.assertEqual([(s['payload_register'], s['payload_addend']) for s in sites],
                             [(11, 0), (11, -1)])
            for update in ('@P0 IADD ', 'IADD.64 '):
                with self.subTest(update=update), self.assertRaisesRegex(ValueError, 'cannot bind payload'):
                    resolve_line_sites_from_listing(scalar.replace('IADD ', update), 'k', text_bytes, ranges=ranges)

            # Both backedges target 0x10. The longer path clobbers the induction register.
            shared = paired.replace('EXIT ;', 'MOV R11, R8 ;\n/*0070*/ @!P1 BRA `(.L_loop) ;\n/*0080*/ EXIT ;')
            extended = loop_text(9, (0, 0x50, 0x10), (1, 0x70, 0x10))
            with self.assertRaisesRegex(ValueError, 'cannot bind payload'):
                resolve_line_sites_from_listing(shared, 'k', extended, ranges=ranges)

            # Move the loop one instruction later to insert a preheader clobber.
            overwritten = paired
            for pc in range(0x60, 0, -16):
                overwritten = overwritten.replace(f'/*{pc:04x}*/', f'/*{pc + 16:04x}*/')
            overwritten = overwritten.replace('CS2R R10, SRZ ;', 'CS2R R10, SRZ ;\n        /*0010*/ MOV R11, R8 ;')
            words = loop_text(8, (0, 0x60, 0x20))
            with self.assertRaisesRegex(ValueError, 'cannot bind payload'):
                resolve_line_sites_from_listing(overwritten, 'k', words, ranges=ranges)

    def test_nested_loop_outer_payload_and_constant_literal_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cu_path = Path(tmp) / 'nested.cu'
            cu_path.write_text(
                '__global__ void nested(float* x, int M, int K) {\n'
                '    for (int outer = 0; outer < M; ++outer) {\n'
                '        for (int inner = 0; inner < K; ++inner) {\n'
                '            AIKET_START(outer_tag, outer);\n'
                '            AIKET_POINT(stage_id, 3);\n'
                '            x[outer * K + inner] *= 2.0f;\n'
                '            AIKET_END(outer_tag, outer);\n'
                '        }\n'
                '    }\n'
                '}\n'
            )
            ranges, points = scan_source_markers([cu_path])
            listing = source_listing(cu_path, [
                (2, 'UMOV UR4, URZ'), (3, 'UMOV UR5, URZ'), (6, 'LDG.E R1, [R2.64]'), (6, 'FMUL R1, R1, 2.0'),
                (3, 'UIADD3 UR5, UR5, 0x1, URZ'), (3, '@!P0 BRA inner'),
                (2, 'UIADD3 UR4, UR4, 0x1, URZ'), (2, '@!P1 BRA outer'), (2, 'EXIT'),
            ], 'nested')
            text_bytes = loop_text(9, (0, 0x50, 0x20), (1, 0x70, 0x10))
            plan = resolve_line_sites_from_listing(listing, 'nested', text_bytes, ranges=ranges, points=points)
            resolved = cast(list[dict[str, object]], plan['sites'])
            sites = {f'{s["name"]}:{s["phase"]}': s for s in resolved}
            self.assertEqual((sites['outer_tag:start']['payload_ur'], sites['outer_tag:start']['payload_addend']), (4, 0))
            self.assertEqual((sites['outer_tag:end']['payload_ur'], sites['outer_tag:end']['payload_addend']), (4, 0))
            self.assertIsNone(sites['stage_id:mark']['payload_register'])
            self.assertIsNone(sites['stage_id:mark']['payload_ur'])
            self.assertEqual(sites['stage_id:mark']['payload_addend'], 3)

    def test_sm120_uiadd3_carry_predicate_preserves_induction_counter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cu_path = Path(tmp) / 'sm120_loop.cu'
            cu_path.write_text(
                '__global__ void sm120_loop(float* out, int n) {\n'
                '    for (int kv = 0; kv < n; ++kv) {\n'
                '        AIKET_START("qk_gemm", kv);\n'
                '        out[kv] = (float)kv;\n'
                '        AIKET_END("qk_gemm", kv);\n'
                '    }\n'
                '}\n'
            )
            ranges, points = scan_source_markers([cu_path])
            listing = source_listing(cu_path, [
                (2, 'UMOV UR4, URZ'), (4, 'UI2FP.F32.U32 UR5, UR4'), (4, 'UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ'),
                (4, 'STG.E [R2.64], R5'), (2, '@!P0 BRA loop'), (2, 'EXIT'),
            ], 'sm120_loop')
            text_bytes = loop_text(6, (0, 0x40, 0x10))
            for arch in (90, 120):
                with self.subTest(arch=arch):
                    plan = resolve_line_sites_from_listing(
                        listing, 'sm120_loop', text_bytes, ranges=ranges, points=points, arch=arch,
                    )
                    sites = cast(list[dict[str, object]], plan['sites'])
                    self.assertEqual([(s['name'], s['phase'], s['payload_ur'], s['payload_addend']) for s in sites],
                                     [('qk_gemm', 'start', 4, 0), ('qk_gemm', 'end', 4, -1)])
