"""CPU unit tests for -lineinfo site resolution, preview rendering, and overflow advice."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import os
import struct
import subprocess
import tempfile
import unittest
from typing import cast
from unittest import mock

from aiket import optimize_standalone
from aiket.isa import UnsupportedStaticDecodeError
from aiket.operands import decode_register_instruction
from aiket.__main__ import collect_and_write_outputs, main
from aiket.lineinfo import SourceRow
from aiket.lines import (
    RangeAudit,
    audit_site_ranges,
    format_line_site_preview,
    parse_payload_override,
    parse_point_spec,
    parse_range_spec,
    resolve_line_sites_from_listing,
    scan_source_markers,
)
from aiket.profile import build_injector_library, execute_runtime_splice, run_runtime_trace, run_standalone_profile
from aiket.show import format_trace_summary
from aiket.isa.sm90 import Control, encode_nop
from aiket.isa.emit import encode_bra


class LinesAndTraceTests(unittest.TestCase):
    def test_default_end_follows_relocated_start_even_across_source_lines(self) -> None:
        listing = """.text.k:
        //## File "k.cu", line 20
        /*0000*/ S2UR ;
        //## File "k.cu", line 21
        /*0010*/ UMOV ;
        //## File "k.cu", line 10
        /*0020*/ BAR.SYNC ;
        //## File "k.cu", line 20
        /*0030*/ LDSM ;
        //## File "k.cu", line 21
        /*0040*/ HMMA ;
        //## File "k.cu", line 30
        /*0050*/ MEMBAR ;
        //## File "k.cu", line 21
        /*0060*/ MOV ;
        /*0070*/ EXIT ;"""
        plan = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec('work=20-21')])
        self.assertEqual([s['original_pc'] for s in plan['sites']], [48, 80])
        self.assertEqual(plan['sites'][1]['source_resolution']['occurrence'], 2)
        self.assertIn('before later-line barrier', format_line_site_preview(plan))
        pinned = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec('work=20-21@1')])
        self.assertEqual([s['original_pc'] for s in pinned['sites']], [48, 32])
        self.assertTrue(pinned['range_audits'][0]['non_increasing'])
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

    def test_barrier_classification_and_foreign_frames(self) -> None:
        for opcode in ('BSYNC B0', 'FENCE.VIEW.ASYNC.S', 'BAR.SYNC'):
            for guard in ('', '@!PT ', '@!UPT '):
                with self.subTest(opcode=opcode, guard=guard):
                    listing = f""".text.k:
                    //## File "k.cu", line 20
                    /*0000*/ MOV ;
                    //## File "other.cuh", line 10
                    /*0010*/ {guard}{opcode} ;
                    //## File "k.cu", line 20
                    /*0020*/ LDSM ;
                    //## File "k.cu", line 21
                    /*0030*/ HMMA ;
                    /*0040*/ EXIT ;"""
                    plan = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec('work=k.cu:20-21')])
                    self.assertEqual(plan['sites'][0]['source_resolution']['total_occurrences'], 1 if guard else 2)
                    warnings = plan['range_audits'][0]['warnings']
                    if guard:
                        self.assertEqual(warnings, [])
                        self.assertNotIn(opcode.split('.')[0], plan['range_audits'][0]['opcode_counts'])
                    else:
                        self.assertEqual(len(warnings), 1)
                        self.assertIn('barrier_line_unresolved: 0x10', warnings[0])
                        self.assertNotIn('leak', warnings[0])
                    same = resolve_line_sites_from_listing(listing.replace('other.cuh', 'k.cu'), 'k', b'',
                                                           ranges=[parse_range_spec('work=k.cu:20@1-21')])
                    self.assertEqual('barrier_line_leak' in format_line_site_preview(same), not guard)

    def test_barrier_leak_considers_inline_caller(self) -> None:
        listing = """.text.k:
        //## File "kernel.cu", line 259
        /*0000*/ LDG ;
        //## File "kernel.cu", line 16 inlined at "kernel.cu", line 259
        /*0010*/ BAR.SYNC ;
        //## File "kernel.cu", line 17
        /*0020*/ BAR.SYNC ;
        //## File "kernel.cu", line 262
        /*0030*/ HMMA ;
        /*0040*/ EXIT ;"""
        plan = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[parse_range_spec('work=259-262')])
        audit, = cast(list[RangeAudit], plan['range_audits'])
        self.assertEqual(len(audit['warnings']), 1)
        self.assertIn('barrier_line_leak: 0x20 BAR.SYNC at kernel.cu:L17', audit['warnings'][0])

    def test_deferred_wait_depends_on_last_active_instruction(self) -> None:
        listing = """.text.k:
        //## File "kernel.cu", line 10
        /*0000*/ BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0010*/ @!PT MOV R0, R1 ;
        //## File "kernel.cu", line 11
        /*0020*/ LDS R2, [R3] ;
        /*0030*/ EXIT ;"""
        plan = resolve_line_sites_from_listing(listing, 'k', b'', ranges=[
            parse_range_spec('bar=10-10'), parse_range_spec('work=10-11')])
        barrier, work = cast(list[RangeAudit], plan['range_audits'])
        self.assertEqual(barrier['warnings'], [
            'Static range ends on BAR.SYNC.DEFER_BLOCKING; actual barrier wait may occur at the next '
            'dependent instruction outside this range.'])
        self.assertEqual(work['warnings'], [])

    def test_same_basename_requires_disambiguation(self) -> None:
        listing = """.text.k:
        //## File "/a/kernel.cu", line 12 inlined at "/b/kernel.cu", line 12
        /*0000*/ MOV ;
        /*0010*/ EXIT ;"""
        with self.assertRaisesRegex(ValueError, '/a/kernel.cu.*?/b/kernel.cu'):
            resolve_line_sites_from_listing(listing, 'k', b'', points=[parse_point_spec('p=kernel.cu:12', 'mark')])
        plan = resolve_line_sites_from_listing(listing, 'k', b'', points=[parse_point_spec('p=b/kernel.cu:12', 'mark')])
        self.assertEqual(plan['sites'][0]['source_resolution']['resolved_file'], '/b/kernel.cu')

    def test_range_audit_counts_static_instructions_at_half_open_pcs(self) -> None:
        listing = """
.text.kernel:
        /*0000*/ BAR.SYNC 0x0 ;
        //## File "demo.cu", line 10
        /*0010*/ @P0 HGMMA.64x64x16.F32.BF16 R4, gdesc[UR4], RZ, !UPT, gsb0 ;
        /*0020*/ QGMMA.64x128x32.F32.E4M3.E4M3 R4, desc[UR4], desc[UR8] ;
        /*0030*/ QMMA.16832.F32.E4M3.E4M3 R0, R4, R8, R0 ;
        /*0040*/ HMMA.16816.F32 R0, R4, R8, R0 ;
        /*0050*/ MUFU.EX2 R0, R0 ;
        /*0060*/ MUFU.RCP R1, R1 ;
        /*0070*/ MUFU.EX2 R2, R2 ;
        /*0080*/ WARPGROUP.ARRIVE ;
        //## File "demo.cu", line 11
        /*0090*/ WARPGROUP.DEPBAR.LE gsb0, 0x0 ;
        /*00a0*/ EXIT ;
"""
        plan = resolve_line_sites_from_listing(listing, 'kernel', b'', ranges=[parse_range_spec('work=9-10')])
        audit, = cast(list[RangeAudit], plan['range_audits'])
        self.assertEqual((audit['start_pc'], audit['end_pc'], audit['instruction_count']), (0x10, 0x90, 8))
        self.assertEqual(audit['opcode_counts'],
                         {'HGMMA': 1, 'QGMMA': 1, 'QMMA': 1, 'HMMA': 1, 'MUFU.EX2': 2, 'MUFU.RCP': 1})
        self.assertEqual((len(audit['warnings']), plan['warning_count']), (1, 2))  # line 9 also snaps to line 10
        preview = format_line_site_preview(plan)
        self.assertIn('work [0x10, 0x90)  instructions=8', preview)
        self.assertIn('MUFU.EX2=2', preview)
        self.assertIn('only issue latency', preview)

    def test_range_audit_async_issue_and_wait_families(self) -> None:
        plan: dict[str, object] = {'sites': [
            {'name': 'work', 'phase': 'start', 'original_pc': 0},
            {'name': 'work', 'phase': 'end', 'original_pc': 48},
        ]}
        for issue in ('HGMMA', 'QGMMA', 'UTMALDG.5D', 'UTMASTG.2D', 'UTMAREDG.4D.ADD',
                      'UBLKCP.G.S', 'UBLKRED.G.S.ADD.F32.RN', 'LDGSTS.E'):
            with self.subTest(issue=issue):
                audit_site_ranges(plan, [SourceRow(0, issue, None, '', ())])
                audit, = cast(list[RangeAudit], plan['range_audits'])
                self.assertEqual(audit['opcode_counts'], {issue.partition('.')[0]: 1})
                self.assertEqual(len(audit['warnings']), 1)
        for wait in ('WARPGROUP.DEPBAR.LE', 'BAR.SYNC', 'BSYNC', 'WARPSYNC', 'SYNCS.PHASECHK.TRANS64.TRYWAIT',
                     'DEPBAR.LE', 'LDGDEPBAR', 'MEMBAR.CTA', 'FENCE.VIEW.ASYNC.S', 'UCGABAR_WAIT', 'ACQBULK'):
            with self.subTest(wait=wait):
                audit_site_ranges(plan, [SourceRow(0, 'LDGSTS', None, '', ()), SourceRow(16, wait, None, '', ())])
                audit, = cast(list[RangeAudit], plan['range_audits'])
                key = wait if wait == 'WARPGROUP.DEPBAR.LE' else wait.partition('.')[0]
                self.assertEqual(audit['opcode_counts'], {'LDGSTS': 1, key: 1})
                self.assertEqual((len(audit['warnings']), plan['warning_count']), (1, 1))
        for keep, warnings in ((2, 1), (0, 0)):
            rows = [SourceRow(0, 'LDGSTS.E.BYPASS.128', None, '', ()), SourceRow(16, 'LDGDEPBAR', None, '', ()),
                    SourceRow(32, 'DEPBAR.LE', None, f'SB0, {keep}', ())]
            audit_site_ranges(plan, rows)
            self.assertEqual(plan['warning_count'], warnings)
        commit = SourceRow(0, 'LDGDEPBAR', None, '', ())
        new_copy = SourceRow(16, 'LDGSTS.E.BYPASS.128', None, '', ())
        drain = SourceRow(32, 'DEPBAR.LE', None, 'SB0, 0x0', ())
        audit_site_ranges(plan, [commit, new_copy, drain])
        self.assertEqual(plan['warning_count'], 1)
        for issue in ('HGMMA', 'UTMALDG.4D'):
            audit_site_ranges(plan, [SourceRow(0, issue, None, '', ()), SourceRow(16, 'BAR.SYNC', None, '', ())])
            self.assertEqual(plan['warning_count'], 0)
        audit_site_ranges(plan, [SourceRow(0, 'QMMA', None, '', ()), SourceRow(16, 'HMMA', None, '', ())])
        self.assertEqual(plan['warning_count'], 0)

    def test_copy_drain_audit_with_bypass(self) -> None:
        plan: dict[str, object] = {'sites': [
            {'name': 'copy', 'phase': 'start', 'original_pc': 0},
            {'name': 'copy', 'phase': 'end', 'original_pc': 64},
        ]}
        for guard, warnings in (('@P0', 1), ('@!PT', 0)):
            with self.subTest(guard=guard):
                rows = [SourceRow(0, 'LDGSTS.E.BYPASS.128', None, '', ()),
                        SourceRow(16, 'LDGDEPBAR', None, '', ()),
                        SourceRow(32, 'BRA', guard, '0x40', ()),
                        SourceRow(48, 'DEPBAR.LE', None, 'SB0, 0x0', ()),
                        SourceRow(64, 'NOP', None, '', ())]
                audit_site_ranges(plan, rows)
                self.assertEqual(plan['warning_count'], warnings)

    def test_range_audit_pairing_order_and_non_increasing_pcs(self) -> None:
        markers = [('work', 'start', 64), ('outer', 'push', 0), ('work', 'start', 16), ('inner', 'push', 32),
                   ('point', 'mark', 48), ('work', 'end', 48), ('', 'pop', 32), ('work', 'end', 64), ('', 'pop', 80)]
        plan: dict[str, object] = {'sites': [{'name': name, 'phase': phase, 'original_pc': pc}
                                              for name, phase, pc in markers]}
        audit_site_ranges(plan, [SourceRow(pc, 'NOP', None, '', ()) for pc in range(0, 96, 16)])
        audits = cast(list[RangeAudit], plan['range_audits'])
        self.assertEqual([(audit['name'], audit['start_pc'], audit['end_pc'],
                           audit['instruction_count'], audit['non_increasing']) for audit in audits],
                         [('work', 64, 48, 0, True), ('inner', 32, 32, 0, True),
                          ('work', 16, 64, 3, False), ('outer', 0, 80, 5, False)])
        self.assertEqual(format_line_site_preview(plan).count('(non-increasing, empty)'), 2)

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
            original.touch()
            marked.write_bytes(b'AIKET_SITE:1:start:copy\x00AIKET_SITE:2:end:copy\x00')
            plan = {'kernel': 'kernel', 'sites': [{'meaning': 'copy named start', 'original_pc': 16},
                                                  {'meaning': 'copy named end', 'original_pc': 32}],
                    'range_audits': [], 'warning_count': 0}
            sites.write_text(json.dumps(plan))
            report = dict(original_slots=2, new_slots=4, original_register_count=4,
                          candidate_register_count=4, warp_slab_bytes=64)
            command = ['trace', '--kernel', 'kernel', '--cubin', str(original), '--dry-run', '--out-dir', directory]
            with (mock.patch('aiket.__main__.optimize_standalone', return_value=report),
                  mock.patch('aiket.__main__.line_info_listing', return_value=listing) as disassemble,
                  redirect_stdout(StringIO()) as sites_output):
                main([*command, '--sites', str(sites)])
            disassemble.assert_called_once_with(original)
            self.assertEqual(json.loads(sites.read_text())['range_audits'], [])
            self.assertIn('copy [0x10, 0x20)  instructions=1  LDGSTS=1', sites_output.getvalue())
            self.assertIn('only issue latency', sites_output.getvalue())

            with (mock.patch('aiket.__main__.optimize_standalone', return_value=report),
                  mock.patch('aiket.match.Cubin.parse'),
                  mock.patch('aiket.match.line_info_listing', side_effect=[listing, marked_listing]),
                  redirect_stdout(StringIO()) as marked_output):
                main([*command, '--marked', str(marked)])
            sites_summary = sites_output.getvalue().split('Static SASS ranges', 1)[1].split('\nSpliced', 1)[0]
            marked_summary = marked_output.getvalue().split('Static SASS ranges', 1)[1].split('\nSpliced', 1)[0]
            self.assertEqual(sites_summary, marked_summary)
            self.assertEqual(json.loads((root / 'sites.json').read_text())['warning_count'], 1)
            for option, argument, resolver in (
                ('--range', 'copy=kernel.cu:2-3', 'resolve_line_sites'),
                ('--source', 'kernel.cu', 'resolve_source_marker_sites'),
            ):
                with (self.subTest(option=option),
                      mock.patch(f'aiket.__main__.{resolver}', return_value=plan),
                      mock.patch('aiket.__main__.optimize_standalone', return_value=report),
                      redirect_stdout(StringIO()) as output):
                    main([*command, option, argument])
                    self.assertIn('Spliced', output.getvalue())

    def test_hoisted_setup_and_explicit_occurrence(self) -> None:
        for line, cuts in [(109, [(95, 'BAR.SYNC')]), (111, [(94, 'DEPBAR.LE'), (96, 'BAR.SYNC')])]:
            body = [(line, 'S2UR')]
            for cut in cuts:
                body.extend([cut, (line, 'UMOV')])
            body[-1] = (line, 'LDSM.16.M88.2')
            body.extend([(line + 1, 'HMMA'), (line + 2, '@P0 BRA loop')])
            listing = '.text.k:\n' + '\n'.join(
                f'//## File "kernel.cu", line {number}\n/*{16*i:04x}*/ {opcode} ;'
                for i, (number, opcode) in enumerate(body))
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

    def test_resolve_line_sites_detects_loops_occurrences_and_renders_preview(self) -> None:
        listing = """
.text.demo_kernel:
        //## File "/tmp/demo.cu", line 10
        /*0000*/                   MOV R0, RZ ;
        //## File "/tmp/demo.cu", line 20
        /*0010*/                   LDG.E R1, [R2.64] ;
        //## File "/tmp/demo.cu", line 21
        /*0020*/                   FFMA R3, R1, R1, R3 ;
        /*0030*/                   FADD R3, R3, R1 ;
        //## File "/tmp/demo.cu", line 25
        /*0040*/                   IADD3 R0, R0, 0x1, RZ ;
        /*0050*/              @!P0 BRA `(.L_loop) ;
        //## File "/tmp/demo.cu", line 20
        /*0060*/                   LDG.E R4, [R2.64] ;
        //## File "/tmp/demo.cu", line 30
        /*0070*/                   STG.E [R2.64], R3 ;
        /*0080*/                   EXIT ;
//---------------------
"""
        nop = encode_nop(Control(stall=1, yield_flag=False))
        bra_back = encode_bra(0, True, 0x50, 0x10, Control(stall=1, yield_flag=False))
        words = [nop, nop, nop, nop, nop, bra_back, nop, nop, nop]
        text_bytes = b''.join(w.to_bytes(16, 'little') for w in words)

        # Range 20-21 inside loop (0x10..0x50): line 20 appears twice (@1=0x10, @2=0x60).
        # End line 21 spans 0x20..0x30 -> probe placed after 0x30 = at 0x40!
        plan = resolve_line_sites_from_listing(
            listing,
            'demo_kernel',
            text_bytes,
            ranges=[parse_range_spec('compute=demo.cu:20-21')],
            points=[parse_point_spec('epilogue=demo.cu:30', 'mark')],
        )
        sites = plan['sites']
        assert isinstance(sites, list)
        self.assertEqual(len(sites), 3)
        self.assertEqual(sites[0]['original_pc'], 0x10)
        self.assertEqual(sites[0]['phase'], 'start')
        self.assertEqual(sites[1]['original_pc'], 0x40)
        self.assertEqual(sites[1]['phase'], 'end')
        self.assertEqual(sites[2]['original_pc'], 0x70)
        self.assertEqual(sites[2]['phase'], 'mark')

        start_res = sites[0]['source_resolution']
        assert isinstance(start_res, dict)
        self.assertEqual(start_res['enclosing_loops'], [[0x10, 0x50]])
        self.assertEqual(start_res['total_occurrences'], 2)
        self.assertTrue(any('2 code regions' in str(w) for w in start_res['warnings']))

        # Loop mismatch check: start at line 10 (outside loop) -> end at line 21 (inside loop)
        mismatch_plan = resolve_line_sites_from_listing(
            listing,
            'demo_kernel',
            text_bytes,
            ranges=[parse_range_spec('cross=demo.cu:10-21')],
        )
        mismatch_sites = mismatch_plan['sites']
        assert isinstance(mismatch_sites, list)
        end_res = mismatch_sites[1]['source_resolution']
        assert isinstance(end_res, dict)
        self.assertTrue(any('loop_mismatch' in str(w) for w in end_res['warnings']))

        preview = format_line_site_preview(plan)
        self.assertIn('AIKET Site Placement Preview (Source <-> SASS)', preview)
        self.assertIn('/*0010*/ LDG.E R1, [R2.64]', preview)
        self.assertIn('<-- probe inserted BEFORE this', preview)
        self.assertIn('loop: 0x10..0x50', preview)

    def test_show_overflow_warning_and_native_effects_fallback_predicate(self) -> None:
        decoded = {
            'kernel': 'dense_loop',
            'active_warps': 128,
            'anchored_sms': 16,
            'effective_sm_clock_mhz': 1800.0,
            'total_events': 8192,
            'total_ranges': 4096,
            'unmatched_events': 0,
            'overflow_warps': 64,
            'capacity_per_warp': 256,
            'phase_stats': {},
            'ranges': [],
        }
        summary = format_trace_summary(decoded)
        self.assertIn('WARNING: 64 warp(s) hit slab capacity (256 slots)', summary)
        self.assertIn('--capacity 1024', summary)

        for opcode in ('UTMALDG.5D [UR8], [UR16]', 'LD.E R0, [R2]'):
            with self.subTest(opcode=opcode), self.assertRaises(UnsupportedStaticDecodeError):
                decode_register_instruction(0, 0, opcode)

    def test_native_retry_only_for_static_decode_errors_in_auto_mode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, sites, output = root / 'U.cubin', root / 'sites.json', root / 'A.cubin'
            original.touch()
            sites.write_text('{"kernel": "demo", "sites": []}')
            with (mock.patch('aiket.standalone.Cubin.parse'), mock.patch('aiket.standalone.subprocess.run', return_value=mock.Mock(returncode=0, stdout='')),
                  mock.patch('aiket.standalone.shutil.which', return_value='nvdisasm'),
                  mock.patch('aiket.standalone.splice_standalone_sm_clock') as splice):
                splice.side_effect = [UnsupportedStaticDecodeError('unknown form'), (b'A', {})]
                report = optimize_standalone(original, sites, output)
                self.assertEqual(report['analysis_mode'], 'native_effects')
                self.assertEqual([call.kwargs['native_effects'] for call in splice.call_args_list],
                                 [False, True])

                for error, mode in ((ValueError('Unqualified register-effects instruction'), None),
                                    (ValueError('No physically free even GPR pair below R17'), None),
                                    (ValueError('Standalone splicer refuses unmodeled indirect/call control flow'), None),
                                    (UnsupportedStaticDecodeError('unknown form'), False)):
                    splice.reset_mock()
                    splice.side_effect = error
                    with self.subTest(error=error, mode=mode), self.assertRaises(ValueError) as raised:
                        optimize_standalone(original, sites, output, native_effects=mode)
                    self.assertIs(raised.exception, error)
                    splice.assert_called_once()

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

    def test_runtime_splice_rejects_sibling_sites(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sites, config = root / 'sites.json', root / 'config.json'
            sites.write_text('{"kernel": "sibling", "sites": []}')
            config.write_text(json.dumps({'sites': str(sites)}))
            with (mock.patch('aiket.profile.optimize_standalone') as splice,
                  self.assertRaisesRegex(ValueError, 'sibling.*target')):
                execute_runtime_splice(root / 'orig.cubin', 'target', config, root / 'p.cubin', root / 'p.json')
            splice.assert_not_called()

    def test_conflicting_pin_preserves_existing_capture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'ranks').mkdir()
            capture_files = [root / name for name in ('ranks/trace_r0.bin', 'trace.bin', 'launch.json', 'patched.json')]
            for path in capture_files:
                path.write_bytes(b'previous capture')
            meta = root / 'incoming.json'
            for kind in ('kernel', 'cubin'):
                meta.write_text(json.dumps({'kernel': 'demo', 'warp_slab_bytes': 96, 'appended_param_ordinal': 1,
                                            f'original_{kind}_sha256': 'ab' * 32}))
                with (self.subTest(kind=kind),
                      mock.patch.dict('os.environ', {f'AIKET_TARGET_{kind.upper()}_SHA256': 'cd' * 32}, clear=True),
                      self.assertRaisesRegex(ValueError, f'Explicit {kind} SHA-256')):
                    run_standalone_profile(root / 'p.cubin', meta, ['demo'], out_dir=root)
                self.assertTrue(all(path.read_bytes() == b'previous capture' for path in capture_files))

    def test_injector_link_flags_and_cache(self) -> None:
        version_script = Path(__file__).resolve().parents[1] / 'aiket/runtime/aiket_inject.map'
        static_flags = {'-static-libstdc++', '-static-libgcc', '-Wl,--exclude-libs,ALL'}
        with (tempfile.TemporaryDirectory() as directory,
              mock.patch('aiket.profile._locate_cuda_home') as home,
              mock.patch('aiket.profile._locate_cupti_paths') as cupti,
              mock.patch('aiket.profile.shutil.which') as compiler,
              mock.patch('aiket.profile.os.replace', wraps=os.replace) as publish,
              mock.patch('aiket.profile.subprocess.run') as run):
            cache = Path(directory).resolve()
            toolkit = cache / 'cuda-12.9'
            toolkit.mkdir()
            cuda = cache / 'cuda'
            cuda.symlink_to(toolkit, target_is_directory=True)
            home.return_value = cuda
            cupti.return_value = (cuda / 'extras/CUPTI/include', cuda / 'extras/CUPTI/lib64')
            wrapper = cache / 'ccache'
            wrapper.touch(mode=0o755)
            cxx_link = cache / 'g++'
            cxx_link.symlink_to(wrapper)
            compiler.return_value = str(cxx_link)
            first_archive = cache / 'gcc11.a'
            first_archive.touch()
            archive = cache / 'libstdc++.a'
            archive.symlink_to(first_archive)

            def compile_injector(cmd: list[str], *, check: bool, capture_output: bool = False,
                                 text: bool = False) -> subprocess.CompletedProcess[str]:
                if capture_output:
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{archive}\n')
                Path(cmd[cmd.index('-o') + 1]).write_bytes(b'injector')
                return subprocess.CompletedProcess(cmd, 0)

            run.side_effect = compile_injector
            static_library = build_injector_library(cache)
            cxx = str(cxx_link)
            probe = mock.call([cxx, '-print-file-name=libstdc++.a'], capture_output=True, text=True, check=True)
            self.assertEqual(run.call_args_list[0], probe)
            static_cmd = run.call_args.args[0]
            self.assertEqual(static_cmd[0], cxx)
            self.assertEqual([arg for arg in static_cmd if arg.startswith(('-I', '-L', '-Wl,-rpath,'))], [
                f'-I{toolkit}/include', f'-I{toolkit}/extras/CUPTI/include',
                f'-L{toolkit}/extras/CUPTI/lib64', f'-Wl,-rpath,{toolkit}/extras/CUPTI/lib64', f'-L{toolkit}/lib64',
            ])
            self.assertIn(f'-Wl,--version-script={version_script}', static_cmd)
            self.assertTrue(static_flags.issubset(static_cmd))
            staging = Path(static_cmd[-1])
            self.assertEqual(staging.parent, cache)
            self.assertTrue(staging.match(f'.{static_library.name}.*.tmp'))
            publish.assert_called_once_with(staging, static_library)
            self.assertFalse(staging.exists())
            self.assertEqual(static_library.read_bytes(), b'injector')

            run.reset_mock()
            home.return_value = toolkit
            self.assertEqual(build_injector_library(cache), static_library)
            self.assertEqual(run.call_args_list, [probe])
            static_library.unlink()
            self.assertEqual(build_injector_library(cache), static_library)
            self.assertNotEqual(publish.call_args.args[0], staging)

            home.return_value = cache / 'cuda-13'
            self.assertNotEqual(build_injector_library(cache), static_library)
            home.return_value = cuda
            cupti.return_value = (cuda / 'include', cuda / 'extras/CUPTI/lib64')
            self.assertNotEqual(build_injector_library(cache), static_library)
            cupti.return_value = (cuda / 'extras/CUPTI/include', cuda / 'extras/CUPTI/lib64')
            second_archive = cache / 'gcc12.a'
            second_archive.touch()
            archive.unlink()
            archive.symlink_to(second_archive)
            self.assertNotEqual(build_injector_library(cache), static_library)

            archive.unlink()
            dynamic_library = build_injector_library(cache)
            self.assertNotEqual(dynamic_library.name, static_library.name)
            dynamic_cmd = run.call_args.args[0]
            self.assertIn(f'-Wl,--version-script={version_script}', dynamic_cmd)
            self.assertTrue(static_flags.isdisjoint(dynamic_cmd))

            compiler.return_value = str(wrapper)
            self.assertNotEqual(build_injector_library(cache), dynamic_library)
            compiler.return_value = cxx
            other_wrapper = cache / 'sccache'
            other_wrapper.touch(mode=0o755)
            cxx_link.unlink()
            cxx_link.symlink_to(other_wrapper)
            self.assertNotEqual(build_injector_library(cache), dynamic_library)

    def test_failed_injector_build_removes_partial_output(self) -> None:
        cuda = Path('/opt/cuda')

        def fail_compile(cmd: list[str], *, check: bool, capture_output: bool = False,
                         text: bool = False) -> subprocess.CompletedProcess[str]:
            if capture_output:
                return subprocess.CompletedProcess(cmd, 0, stdout='libstdc++.a\n')
            Path(cmd[cmd.index('-o') + 1]).write_bytes(b'partial')
            raise subprocess.CalledProcessError(1, cmd)

        with (tempfile.TemporaryDirectory() as directory,
              mock.patch('aiket.profile._locate_cuda_home', return_value=cuda),
              mock.patch('aiket.profile._locate_cupti_paths', return_value=(cuda / 'include', cuda / 'lib64')),
              mock.patch('aiket.profile.shutil.which', return_value='/usr/bin/g++'),
              mock.patch('aiket.profile.subprocess.run', side_effect=fail_compile)):
            cache = Path(directory)
            with self.assertRaises(subprocess.CalledProcessError):
                build_injector_library(cache)
            self.assertEqual(list(cache.iterdir()), [])

    def test_missing_runtime_trace_points_to_injector_and_kernel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (mock.patch('aiket.profile.build_injector_library', return_value=root / 'inject.so'),
                  mock.patch('aiket.profile.subprocess.run'),
                  self.assertRaisesRegex(RuntimeError, "Check stderr for splicer or injector errors.*matching 'demo'")):
                run_runtime_trace('demo', ['target'], splice_config={}, out_dir=root / 'out', cache_dir=root)

    def test_runtime_cache_config_materializes_skeleton_capacity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / 'out' / 'splice_config.json'
            with (mock.patch('aiket.profile.build_injector_library', return_value=root / 'inject.so'),
                  mock.patch('aiket.profile.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'target'))):
                with self.assertRaises(subprocess.CalledProcessError):
                    run_runtime_trace('demo', ['target'], splice_config={'auto_mode': 'skeleton'},
                                      out_dir=root / 'out', cache_dir=root)
                implicit = config_path.read_bytes()
                self.assertEqual(json.loads(implicit)['capacity'], 1024)
                with self.assertRaises(subprocess.CalledProcessError):
                    run_runtime_trace('demo', ['target'], splice_config={'auto_mode': 'skeleton', 'capacity': 1024},
                                      out_dir=root / 'out', cache_dir=root)
                self.assertEqual(config_path.read_bytes(), implicit)

    def test_runtime_auto_profile_contract_and_cli_validation(self) -> None:
        with self.assertRaises(SystemExit):
            main(['trace', '--out-dir', '/tmp/aiket_no_kernel', '--', 'echo', 'hi'])
        with self.assertRaises(SystemExit):
            main(['trace', '--kernel', 'foo', '--dry-run', '--', 'echo', 'hi'])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / 'out'
            cache_dir = root / 'cache'
            fake_so = root / 'libaiket_inject_fake.so'
            fake_so.write_bytes(b'fake')
            captured_env: dict[str, str] = {}

            def fake_run(cmd: list[str], *, env: dict[str, str], check: bool) -> None:
                self.assertEqual(cmd, ['echo', 'ok'])
                self.assertTrue(check)
                captured_env.update(env)
                # Write a valid 1-warp standalone trace buffer (32B header + 2*8B records)
                # Header: entry_gt64, entry_sm32, exit_gt64, exit_sm32, smid(u32), count(u32)
                # wait: decode.py expects WARP_HEADER_BYTES=32: <QIIQII? Let's write 0-event valid header
                meta_obj = {
                    'kernel': '_Z11demo_kernelPf',
                    'warp_header_bytes': 32,
                    'warp_record_bytes': 8,
                    'capacity_per_warp': 8,
                    'warp_slab_bytes': 96,
                    'site_id_bits': 8,
                    'appended_param_ordinal': 1,
                    'appended_param_offset': 8,
                    'sites': [
                        {'site_id': 1, 'name': 'p', 'phase': 'start'},
                        {'site_id': 2, 'name': 'p', 'phase': 'end'},
                    ],
                }
                Path(env['AIKET_PATCHED_META_OUT']).write_text(json.dumps(meta_obj))
                Path(env['AIKET_LAUNCH_META_OUT']).write_text(json.dumps({
                    'kernel': '_Z11demo_kernelPf',
                    'grid': [1, 1, 1],
                    'block': [32, 1, 1],
                    'slab_bytes': 96,
                    'trace_bytes': 96,
                    'launch_count': 1,
                }))
                header = struct.pack('<QIIQII', 1_000_000, 1000, 3, 1_001_000, 2500, 2)
                rec1 = struct.pack('<II', (1100 << 8) | 1, 0)
                rec2 = struct.pack('<II', (1400 << 8) | 2, 0)
                buf = header + rec1 + rec2 + bytes(96 - 32 - 16)
                Path(env['AIKET_TRACE_OUT']).write_bytes(buf)

            with mock.patch('aiket.profile.build_injector_library', return_value=fake_so), \
                 mock.patch('aiket.profile.subprocess.run', side_effect=fake_run):
                for loading_env in ({}, {'CUDA_MODULE_LOADING': 'LAZY'}, {'CUDA_MODULE_LOADING': 'EAGER'}):
                    with self.subTest(loading_env=loading_env), mock.patch.dict('os.environ', loading_env, clear=True):
                        captured_env.clear()
                        run_runtime_trace(
                            'demo_kernel',
                            ['echo', 'ok'],
                            splice_config={'ranges': ['p=demo.cu:10-20'], 'capacity': 8},
                            out_dir=out_dir,
                            cache_dir=cache_dir,
                            target_cubin_sha256='AB' * 32,
                        )
                        decoded = collect_and_write_outputs(out_dir, emit_pftrace=True)
                        self.assertEqual(captured_env.get('CUDA_MODULE_LOADING'), loading_env.get('CUDA_MODULE_LOADING'))

            self.assertEqual(captured_env['AIKET_AUTO_SPLICE'], '1')
            self.assertEqual(captured_env['AIKET_TARGET_CUBIN_SHA256'], 'ab' * 32)
            self.assertEqual(captured_env['AIKET_TARGET_KERNEL'], 'demo_kernel')
            self.assertEqual(captured_env['AIKET_KERNEL_MATCH_SUBSTR'], '1')
            self.assertEqual(Path(captured_env['AIKET_CACHE_DIR']), (cache_dir / 'spliced').resolve())
            self.assertTrue((out_dir / 'splice_config.json').is_file())
            self.assertTrue((out_dir / 'summary.json').is_file())
            self.assertTrue((out_dir / 'trace.pftrace').is_file())
            self.assertEqual(decoded['total_events'], 2)
            self.assertEqual(decoded['total_ranges'], 1)
            self.assertEqual(decoded['unmatched_events'], 0)

    def test_loop_induction_payload_inference_and_ur_payload_decode(self) -> None:
        from aiket.decode import decode_standalone_buffer
        from aiket.standalone import SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES, _build_record_words

        ov = parse_payload_override('smem_load=UR4-1')
        self.assertEqual((ov.name, ov.reg_kind, ov.reg_num, ov.addend), ('smem_load', 'UR', 4, -1))
        with self.assertRaises(ValueError):
            parse_payload_override('bad=UR99')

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

            listing = f"""
.text.k:
        //## File "{cu_path}", line 2
        /*0000*/                   UMOV UR4, URZ ;
        //## File "{cu_path}", line 4
        /*0010*/                   LDG.E R1, [R2.64] ;
        //## File "{cu_path}", line 2
        /*0020*/                   UIADD3 UR4, UR4, 0x1, URZ ;
        //## File "{cu_path}", line 5
        /*0030*/                   FMUL R1, R1, 2.0 ;
        /*0040*/                   STG.E [R2.64], R1 ;
        //## File "{cu_path}", line 2
        /*0050*/              @!P0 BRA `(.L_loop) ;
        /*0060*/                   EXIT ;
//---------------------
"""
            nop = encode_nop(Control(stall=1, yield_flag=False))
            bra_back = encode_bra(0, True, 0x50, 0x10, Control(stall=1, yield_flag=False))
            text_bytes = b''.join(w.to_bytes(16, 'little') for w in [nop, nop, nop, nop, nop, bra_back, nop])
            plan = resolve_line_sites_from_listing(listing, 'k', text_bytes, ranges=ranges, points=points)
            sites = plan['sites']
            assert isinstance(sites, list)
            # start at 0x10 (before UIADD3@0x20) -> UR4 + 0; end at 0x50 (after UIADD3@0x20) -> UR4 - 1!
            self.assertEqual((sites[0]['payload_ur'], sites[0]['payload_addend']), (4, 0))
            self.assertEqual((sites[1]['payload_ur'], sites[1]['payload_addend']), (4, -1))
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
            with self.assertRaisesRegex(ValueError, 'cannot bind payload'):
                resolve_line_sites_from_listing(paired.replace('CS2R ', 'CS2R.32 '), 'k', text_bytes, ranges=ranges)

            for source, clobber in [('LDG.E R1, [R2.64]', 'MOV R11, R8'), ('FMUL R1, R1, 2.0', 'MOV.64 R10, R8')]:
                with self.subTest(clobber=clobber), self.assertRaisesRegex(ValueError, 'cannot bind payload'):
                    resolve_line_sites_from_listing(paired.replace(source, clobber), 'k', text_bytes, ranges=ranges)

            # Both backedges target 0x10. The longer path clobbers the induction register.
            shared = paired.replace('EXIT ;', 'MOV R11, R8 ;\n/*0070*/ @!P1 BRA `(.L_loop) ;\n/*0080*/ EXIT ;')
            later = encode_bra(1, True, 0x70, 0x10, Control(stall=1, yield_flag=False))
            extended = text_bytes + later.to_bytes(16, 'little') + nop.to_bytes(16, 'little')
            with self.assertRaisesRegex(ValueError, 'cannot bind payload'):
                resolve_line_sites_from_listing(shared, 'k', extended, ranges=ranges)

            # Move the loop one instruction later to insert a preheader clobber.
            overwritten = paired
            for pc in range(0x60, 0, -16):
                overwritten = overwritten.replace(f'/*{pc:04x}*/', f'/*{pc + 16:04x}*/')
            overwritten = overwritten.replace('CS2R R10, SRZ ;', 'CS2R R10, SRZ ;\n        /*0010*/ MOV R11, R8 ;')
            branch = encode_bra(0, True, 0x60, 0x20, Control(stall=1, yield_flag=False))
            words = b''.join(word.to_bytes(16, 'little') for word in [nop] * 6 + [branch, nop])
            with self.assertRaisesRegex(ValueError, 'cannot bind payload'):
                resolve_line_sites_from_listing(overwritten, 'k', words, ranges=ranges)

        # Verify UR payload record probe builds 7 words (+0 extra GPR) and decodes with addend:
        rec_words = _build_record_words(1, 0, 4, 255, 0, 0, payload_ur=4)
        self.assertEqual(len(rec_words), 7)
        slab = WARP_HEADER_BYTES + 4 * WARP_RECORD_BYTES
        buf = bytearray(slab)
        struct.pack_into('<QIIQII', buf, 0, 1_000_000, 1000, 1, 1_001_000, 2000, 0)
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 0, (1100 << SITE_ID_BITS) | 1, 7)
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 8, (1250 << SITE_ID_BITS) | 2, 8)
        meta = {
            'kernel': 'k',
            'warp_header_bytes': WARP_HEADER_BYTES,
            'warp_record_bytes': WARP_RECORD_BYTES,
            'capacity_per_warp': 4,
            'warp_slab_bytes': slab,
            'sites': [
                {'site_id': 1, 'name': 'phase', 'phase': 'start', 'payload_register': None, 'payload_ur': 4, 'payload_addend': 0},
                {'site_id': 2, 'name': 'phase', 'phase': 'end', 'payload_register': None, 'payload_ur': 4, 'payload_addend': -1},
            ],
        }
        decoded = decode_standalone_buffer(bytes(buf), meta, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(decoded['ranges'][0]['payload'], 7)

    def test_nested_loop_outer_payload_and_constant_literal_payload(self) -> None:
        from aiket.decode import decode_standalone_buffer
        from aiket.standalone import SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES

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
            listing = f"""
.text.nested:
        //## File "{cu_path}", line 2
        /*0000*/                   UMOV UR4, URZ ;
        //## File "{cu_path}", line 3
        /*0010*/                   UMOV UR5, URZ ;
        //## File "{cu_path}", line 6
        /*0020*/                   LDG.E R1, [R2.64] ;
        /*0030*/                   FMUL R1, R1, 2.0 ;
        //## File "{cu_path}", line 3
        /*0040*/                   UIADD3 UR5, UR5, 0x1, URZ ;
        /*0050*/              @!P0 BRA `(.L_inner) ;
        //## File "{cu_path}", line 2
        /*0060*/                   UIADD3 UR4, UR4, 0x1, URZ ;
        /*0070*/              @!P1 BRA `(.L_outer) ;
        /*0080*/                   EXIT ;
//---------------------
"""
            nop = encode_nop(Control(stall=1, yield_flag=False))
            bra_inner = encode_bra(0, True, 0x50, 0x20, Control(stall=1, yield_flag=False))
            bra_outer = encode_bra(1, True, 0x70, 0x10, Control(stall=1, yield_flag=False))
            text_bytes = b''.join(
                w.to_bytes(16, 'little')
                for w in [nop, nop, nop, nop, nop, bra_inner, nop, bra_outer, nop]
            )
            plan = resolve_line_sites_from_listing(listing, 'nested', text_bytes, ranges=ranges, points=points)
            resolved = cast(list[dict[str, object]], plan['sites'])
            sites = {f'{s["name"]}:{s["phase"]}': s for s in resolved}
            # outer_tag inside inner loop resolves to outer loop UR4 (not inner loop UR5)!
            self.assertEqual((sites['outer_tag:start']['payload_ur'], sites['outer_tag:start']['payload_addend']), (4, 0))
            self.assertEqual((sites['outer_tag:end']['payload_ur'], sites['outer_tag:end']['payload_addend']), (4, 0))
            # stage_id literal 3 binds zero-overhead constant addend=3!
            self.assertIsNone(sites['stage_id:mark']['payload_register'])
            self.assertIsNone(sites['stage_id:mark']['payload_ur'])
            self.assertEqual(sites['stage_id:mark']['payload_addend'], 3)

        slab = WARP_HEADER_BYTES + 2 * WARP_RECORD_BYTES
        buf = bytearray(slab)
        struct.pack_into('<QIIQII', buf, 0, 1_000_000, 1000, 1, 1_001_000, 2000, 0)
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 0, (1100 << SITE_ID_BITS) | 1, 0)
        meta = {
            'kernel': 'nested',
            'warp_header_bytes': WARP_HEADER_BYTES,
            'warp_record_bytes': WARP_RECORD_BYTES,
            'capacity_per_warp': 2,
            'warp_slab_bytes': slab,
            'sites': [
                {'site_id': 1, 'name': 'stage_id', 'phase': 'mark', 'payload_register': None, 'payload_ur': None, 'payload_addend': 3},
            ],
        }
        decoded = decode_standalone_buffer(bytes(buf), meta, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(decoded['events'][0]['payload'], 3)

    def test_sm120_carry_predicate_uiadd3_payload_inference_and_ui2fp_qualification(self) -> None:
        from aiket.hazards import pending_register_holds
        from aiket.isa.sm90 import Instruction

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
            listing = f"""
.text.sm120_loop:
        //## File "{cu_path}", line 2
        /*0000*/                   UMOV UR4, URZ ;
        //## File "{cu_path}", line 4
        /*0010*/                   UI2FP.F32.U32 UR5, UR4 ;
        /*0020*/                   UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ ;
        /*0030*/                   STG.E [R2.64], R5 ;
        //## File "{cu_path}", line 2
        /*0040*/              @!P0 BRA `(.L_loop) ;
        /*0050*/                   EXIT ;
//---------------------
"""
            nop = encode_nop(Control(stall=1, yield_flag=False))
            bra_back = encode_bra(0, True, 0x40, 0x10, Control(stall=1, yield_flag=False))
            text_bytes = b''.join(w.to_bytes(16, 'little') for w in [nop, nop, nop, nop, bra_back, nop])
            plan = resolve_line_sites_from_listing(listing, 'sm120_loop', text_bytes, ranges=ranges, points=points)
            resolved = cast(list[dict[str, object]], plan['sites'])
            sites = {f'{s["name"]}:{s["phase"]}': s for s in resolved}
            # Start is before UIADD3@0x20 -> UR4+0; end is after UIADD3@0x20 -> UR4-1.
            self.assertEqual((sites['qk_gemm:start']['payload_ur'], sites['qk_gemm:start']['payload_addend']), (4, 0))
            self.assertEqual((sites['qk_gemm:end']['payload_ur'], sites['qk_gemm:end']['payload_addend']), (4, -1))

        # Verify UI2FP is qualified in hazards.pending_register_holds:
        ui2fp_inst = Instruction(
            pc=0x0,
            word=encode_nop(Control(stall=1, yield_flag=False)),
            text='UI2FP.F32.U32 UR5, UR4',
            reads=frozenset({'UR4'}),
            writes=frozenset({'UR5'}),
            predicate=None,
            target=None,
            flow='next',
            opcode='UI2FP.F32.U32',
        )
        holds = pending_register_holds([ui2fp_inst])
        self.assertIn(0x0, holds)

    def test_parse_source_rows_wgmma_lowercase_shape_and_uniform_predicates(self) -> None:
        from aiket.lineinfo import parse_source_rows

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


if __name__ == '__main__':
    unittest.main()
else:
    pass
