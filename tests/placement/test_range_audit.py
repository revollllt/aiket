"""Static instruction coverage and waits that cross range boundaries."""
from __future__ import annotations

import unittest
from typing import cast

from aiket.isa.lineinfo import SourceRow
from aiket.placement.lines import (
    RangeAudit, audit_site_ranges, format_line_site_preview, parse_range_spec, resolve_line_sites_from_listing,
)


class BarrierCoverageTests(unittest.TestCase):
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


class RangeAuditTests(unittest.TestCase):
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
