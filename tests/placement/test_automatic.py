"""Automatic SASS probe candidates, selection budgets and fallbacks."""
from __future__ import annotations

import struct
import unittest
from typing import cast

from aiket.placement.auto_sites import discover_auto_sites_from_listing, loop_control_flow
from aiket.analysis.decode import decode_standalone_buffer
from aiket.isa.flow import control_flow, register_liveness
from aiket.isa import decode_predicate_instruction
from aiket.placement.lines import RangeAudit, format_line_site_preview
from aiket.isa.operands import decode_register_instruction
from aiket.placement.sites import SITE_ID_BITS
from tests.fixtures.sass import assemble


def predicate_cfg(body: list[str], text: bytes) -> dict[int, set[int]]:
    return control_flow([decode_predicate_instruction(pc, int.from_bytes(text[pc:pc + 16], 'little'), asm)
                         for pc, asm in zip(range(0, len(text), 16), body)])


def discover(body: list[str], *, max_ranges: int = 8, arch: int = 90, mode: str = 'skeleton') -> dict[str, object]:
    listing, text = assemble(body)
    return discover_auto_sites_from_listing(listing, 'test', text, max_ranges=max_ranges, arch=arch, mode=mode)


class LoopDiscoveryTests(unittest.TestCase):
    def test_shared_exit_only_helper_falls_through_only_if_predicated(self) -> None:
        body = ['@P0 BRA 3', 'CALL.REL.NOINC 5', 'NOP', '@P0 CALL.REL.NOINC 5', 'EXIT', 'EXIT']
        text = assemble(body)[1]
        instructions = [decode_predicate_instruction(pc, int.from_bytes(text[pc:pc + 16], 'little'), asm)
                        for pc, asm in zip(range(0, len(text), 16), body)]
        cfg = loop_control_flow(instructions, control_flow(instructions))
        self.assertEqual((cfg[0x10], cfg[0x30]), (set(), {0x40}))

    def test_dead_second_call_preserves_helper_loop(self) -> None:
        for second in ('NOP', 'CALL.REL.NOINC 5'):
            with self.subTest(second=second):
                plan = discover(['CALL.REL.NOINC 5', 'EXIT', 'CALL.REL.NOINC 5', second, 'EXIT',
                                 'LDG', '@P0 BRA 5', 'RET.REL.NODEC R10 `(test)'])
                sites = cast(list[dict[str, object]], plan['sites'])
                self.assertEqual([site['original_pc'] for site in sites], [0x50, 0x60])
                self.assertEqual(sites[0]['name'], 'loop0_mem_0')

    def test_bsync_exposing_shared_ret_drops_stale_backedge(self) -> None:
        body = ['BSSY B0, 2', 'CALL.REL.NOINC 5', 'CALL.REL.NOINC 8', 'BSYNC B0', 'EXIT',
                'BSSY B1, 9', 'BSYNC B1', 'EXIT', 'BSSY B0, 4', 'RET.REL.NODEC R10 `(test)']
        cfg = predicate_cfg(body, assemble(body)[1])
        self.assertEqual(cfg[0x60], {0x70, 0x90})
        self.assertEqual(cfg[0x90], {0x20, 0x30})
        self.assertEqual(cfg[0x30], {0x40})

    def test_shared_ret_filters_barriers_per_continuation(self) -> None:
        body = ['BSSY B0, 3', 'CALL.REL.NOINC 7', 'BSYNC B0',
                'BSSY B1, 6', 'CALL.REL.NOINC 9', 'BSYNC B1', 'EXIT',
                'BSSY B1, 3', 'BRA 10', 'BSSY B0, 6', 'RET.REL.NODEC R10 `(test)']
        cfg = predicate_cfg(body, assemble(body)[1])
        self.assertEqual(cfg[0xa0], {0x20, 0x50})
        self.assertEqual((cfg[0x20], cfg[0x50]), ({0x30}, {0x60}))

    def test_bsync_reaches_shared_return_for_liveness(self) -> None:
        body = ['CALL.REL.NOINC 5', 'MOV R2, R7', 'CALL.REL.NOINC 8', 'MOV R4, R9', 'EXIT',
                'BSSY B1, 8', 'BSYNC B1', 'EXIT', 'RET.REL.NODEC R10 `(test)']
        text = assemble(body)[1]
        instructions = [decode_register_instruction(pc, int.from_bytes(text[pc:pc + 16], 'little'), asm)
                        for pc, asm in zip(range(0, len(text), 16), body)]
        cfg = control_flow(instructions)
        self.assertEqual(cfg[0x60], {0x70, 0x80})
        self.assertEqual(cfg[0x80], {0x10, 0x30})
        self.assertIn('R7', register_liveness(instructions, successors=cfg)[0])

    def test_helper_side_entry_skips_unbalanced_end_probe(self) -> None:
        plan = discover(['CALL.REL.NOINC 4', 'CALL.REL.NOINC 4', 'LDG', 'EXIT',
                         '@P0 RET.REL.NODEC R10 `(test)', 'BRA 3'])
        self.assertEqual(plan['sites'], [])
        self.assertIn('No safe substantive SASS ranges', format_line_site_preview(plan))

    def test_exit_only_helper_does_not_reach_call_continuation(self) -> None:
        body = ['@P0 BRA 3', 'BSSY B0, 6', 'BRA 4', 'CALL.REL.NOINC 7',
                'BSYNC B0', 'NOP', 'EXIT', 'EXIT']
        cfg = predicate_cfg(body, assemble(body)[1])
        self.assertEqual(cfg[0x30], {0x70})
        self.assertEqual(cfg[0x40], {0x50, 0x60})

    def test_single_caller_helper_loop_is_discovered(self) -> None:
        plan = discover(['CALL.REL.NOINC 2', 'EXIT', 'LDG', '@P0 BRA 2', 'RET.REL.NODEC R10 `(test)'])
        sites = cast(list[dict[str, object]], plan['sites'])
        self.assertEqual([site['original_pc'] for site in sites], [0x20, 0x30])
        self.assertEqual(sites[0]['name'], 'loop0_mem_0')

    def test_shared_b1_helper_keeps_callers_b0_separate(self) -> None:
        for fallthrough in ('NOP', 'EXIT'):
            with self.subTest(fallthrough=fallthrough):
                body = ['BSSY B0, 3', 'CALL.REL.NOINC 10', 'BSYNC B0',
                        'BSSY B0, 6', 'CALL.REL.NOINC 10', 'BSYNC B0',
                        'NOP', 'LDG', '@P0 BRA 7', 'EXIT',
                        'BSSY B1, 13', 'BSYNC B1', fallthrough, 'RET.REL.NODEC R10 `(test)']
                listing, text = assemble(body)
                cfg = predicate_cfg(body, text)
                self.assertEqual(cfg[0xb0], {0xc0, 0xd0})
                self.assertEqual(cfg[0xd0], {0x20, 0x50})
                self.assertEqual((cfg[0x20], cfg[0x50]), ({0x30}, {0x60}))
                plan = discover_auto_sites_from_listing(listing, 'test', text, arch=120)
                self.assertEqual(plan['warnings'], [])
                self.assertIn('loop0_mem_0', format_line_site_preview(plan))

    def test_shared_helper_preserves_each_callers_barrier_binding(self) -> None:
        caller = ['BSSY B0, 3', 'CALL.REL.NOINC 10', 'BSYNC B0',
                  'BSSY B0, 6', 'CALL.REL.NOINC 10', 'BSYNC B0',
                  'NOP', 'LDG', '@P0 BRA 7', 'EXIT']
        for helper in (['MUFU.RCP', 'RET.REL.NODEC R10 `(test)'],
                       ['CALL.REL.NOINC 12', 'RET.REL.NODEC R10 `(test)',
                        '@!PT BSYNC B1', 'RET.REL.NODEC R12 `(test)']):
            with self.subTest(helper=helper):
                body = caller + helper
                listing, text = assemble(body)
                cfg = predicate_cfg(body, text)
                self.assertEqual((cfg[0x10], cfg[0x40]), ({0xa0}, {0xa0}))
                self.assertEqual(cfg[0xb0], {0x20, 0x50})
                self.assertEqual((cfg[0x20], cfg[0x50]), ({0x30}, {0x60}))
                plan = discover_auto_sites_from_listing(listing, 'test', text, arch=120)
                self.assertEqual(plan['warnings'], [])
                sites = cast(list[dict[str, object]], plan['sites'])
                self.assertEqual([site['name'] for site in sites], ['loop0_mem_0', 'loop0_mem_0'])

    def test_nested_barrier_binding_reaches_caller(self) -> None:
        plan = discover(['CALL.REL.NOINC 5', 'BSYNC B0', 'NOP', 'LDG', 'EXIT',
                         'CALL.REL.NOINC 7', 'RET.REL.NODEC R10 `(test)',
                         'BSSY B0, 2', 'RET.REL.NODEC R12 `(test)'])
        self.assertEqual(plan['warnings'], [])

    def test_shared_helper_does_not_join_caller_loops(self) -> None:
        for latch, prefix, bounds in [('@P0 BRA 1', 'loop0', [16, 80]), ('NOP', 'body', [])]:
            with self.subTest(latch=latch):
                plan = discover(['NOP', 'LDG', 'CALL.REL.NOINC 7', 'HMMA', 'CALL.REL.NOINC 7',
                                 latch, 'EXIT', 'MUFU.RCP', 'RET.REL.NODEC R10 `(test)'])
                self.assertEqual(plan['warnings'], [])
                sites = cast(list[dict[str, object]], plan['sites'])
                self.assertEqual([site['original_pc'] for site in sites], [16, 32, 48, 64])
                self.assertEqual([site['name'] for site in sites[::2]], [f'{prefix}_mem_0', f'{prefix}_mma_0'])
                resolution = cast(dict[str, object], sites[0]['auto_resolution'])
                self.assertEqual(resolution['loop_bounds'], bounds)

    def test_calls_preserve_cfg_validation_and_cycle_fallback(self) -> None:
        with self.assertRaisesRegex(ValueError, 'Unresolved BSYNC'):
            discover(['CALL.REL.NOINC 2', 'EXIT', 'BSYNC B0', 'RET.REL.NODEC R10 `(test)'])
        with self.assertRaisesRegex(ValueError, 'Unresolved RET.REL'):
            discover(['LDG', 'EXIT', 'RET.REL.NODEC R10 `(test)'])
        for body in (['CALL.REL.NOINC 7', '@P0 BRA 4', 'LDG', 'BRA 4', 'HMMA', '@P0 BRA 2',
                      'EXIT', 'RET.REL.NODEC R10 `(test)'],
                     ['LDG', 'CALL.REL.NOINC 3', 'EXIT', '@P0 CALL.REL.NOINC 3', 'RET.REL.NODEC R10 `(test)']):
            with self.subTest(body=body):
                plan = discover(body)
                self.assertEqual(plan['sites'], [])
                self.assertIn('No proven loop structure', format_line_site_preview(plan))


class RangeOnlyTests(unittest.TestCase):
    commit = 'HGMMA.64x128x16.F32.BF16 R24, gdesc[UR4], R24, gsb0'
    wait = 'WARPGROUP.DEPBAR.LE gsb0, 0x0'
    load = 'UTMALDG.4D [UR8], [UR26], desc[UR34]'
    poll = 'SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR5+0x80], R9'

    def test_commit_interval_is_one_instruction_even_at_a_shared_wait(self) -> None:
        body = [self.commit.removesuffix(', gsb0'), self.commit, self.wait,
                self.commit, 'NOP', self.wait, 'EXIT']
        plan = discover(body, mode='ranges', max_ranges=4)
        self.assertEqual(plan['resolution_mode'], 'auto_ranges')
        sites = cast(list[dict[str, object]], plan['sites'])
        self.assertEqual([s['phase'] for s in sites], ['start', 'end'] * 4)
        self.assertEqual([s['original_pc'] for s in sites], [16, 32, 32, 48, 48, 64, 80, 96])
        self.assertEqual([s['name'] for s in sites[::2]],
                         ['wgmma_commit_issue_0', 'wgmma_wait_0', 'wgmma_commit_issue_1', 'wgmma_wait_1'])
        self.assertEqual(plan['async_bindings']['wgmma'], {
            'commits': [2, 6], 'waits': [{'begin': 3, 'end': 4, 'keep': 0}, {'begin': 7, 'end': 8, 'keep': 0}]})
        for audit in plan['range_audits'][::2]:
            self.assertEqual(audit['opcode_counts'], {'HGMMA': 1})
            self.assertIn('before the operations complete', audit['warnings'][0])

        # The ordinary skeleton retains its shared commit/wait site and optional marks.
        legacy = discover(body)
        self.assertEqual(legacy['async_bindings']['wgmma']['commits'], [1, 5])
        self.assertEqual([s['name'] for s in legacy['sites'] if s['phase'] == 'mark'],
                         ['wgmma_commit_1', 'wgmma_first_0', 'wgmma_first_1'])

    def test_range_budget_never_emits_a_partial_binding_or_a_mark(self) -> None:
        body = [self.commit, self.wait] * 15 + ['EXIT']
        exact = discover(body, mode='ranges', max_ranges=30)
        self.assertEqual(len(exact['sites']), 60)
        self.assertEqual(len(exact['async_bindings']['wgmma']['commits']), 15)
        limited = discover(body, mode='ranges', max_ranges=29)
        self.assertNotIn('wgmma', limited['async_bindings'])
        self.assertIn('WGMMA: probe budget exceeded', limited['async_bindings']['unknown'])
        self.assertLessEqual(len(limited['sites']), 58)
        self.assertEqual([s['phase'] for s in limited['sites']], ['start', 'end'] * len(limited['range_audits']))

    def test_ambiguous_issue_edges_cannot_supply_async_evidence(self) -> None:
        for family, body in [
            ('wgmma', ['@P0 ' + self.commit, self.wait, 'EXIT']),
            ('wgmma', ['@P1 BRA 2', self.commit, self.wait, 'EXIT']),
            ('tma', ['@P1 BRA 2', self.load, 'NOP', self.poll, '@!P0 BRA 3', 'EXIT']),
        ]:
            with self.subTest(body=body):
                plan = discover(body, mode='ranges')
                self.assertNotIn(family, plan['async_bindings'])
                self.assertTrue(plan['async_bindings']['unknown'])
                self.assertFalse(any('issue' in s['name'] or s['phase'] == 'mark' for s in plan['sites']))

    def test_tma_ranges_keep_the_issue_address_and_successful_return(self) -> None:
        body = ['@P1 BRA 3', self.load, 'EXIT', 'NOP', self.poll, '@!P0 BRA 4', 'EXIT']
        plan = discover(body, mode='ranges', max_ranges=2)
        self.assertEqual(plan['async_bindings']['tma'], {'issues': [1], 'waits': [[3, 4]]})
        self.assertEqual([(s['phase'], s['original_pc'], s['payload_ur'], s['payload_addend']) for s in plan['sites']],
                         [('start', 16, 9, 0), ('end', 32, None, 0),
                          ('start', 48, 5, 128), ('end', 96, None, 0)])
        limited = discover(body, mode='ranges', max_ranges=1)
        self.assertNotIn('tma', limited['async_bindings'])
        self.assertIn('TMA: probe budget exceeded', limited['async_bindings']['unknown'])


class RangeSelectionTests(unittest.TestCase):
    def test_sm120_scaled_mma_forms_share_a_synchronous_range(self) -> None:
        plan = discover(['OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.2X', 'IADD3',
                         'MXQMMA.SF.16832.F32.E4M3.E4M3.E8M0.1X', 'EXIT'], arch=120)
        sites = cast(list[dict[str, object]], plan['sites'])
        self.assertEqual([(site['name'], site['original_pc']) for site in sites],
                         [('body_mma_0', 0), ('body_mma_0', 48)])
        audit, = cast(list[RangeAudit], plan['range_audits'])
        self.assertEqual(audit['opcode_counts'], {'OMMA': 1, 'MXQMMA': 1})
        self.assertEqual(audit['warnings'], [])

    def test_budget_keeps_pc_identity_of_later_heavy_span(self) -> None:
        for suffix, prefix in [(['EXIT'], 'body'), (['@P0 BRA 0', 'EXIT'], 'loop0')]:
            body = ['HMMA', 'BAR.SYNC', 'HMMA', 'HMMA', *suffix]
            small = discover(body, max_ranges=1)
            full = discover(body)
            self.assertEqual(small['sites'][0]['name'], f'{prefix}_mma_1')
            self.assertEqual([s['original_pc'] for s in small['sites']], [32, 64])
            self.assertEqual([s['name'] for s in full['sites'][::2]],
                             [f'{prefix}_mma_0', f'{prefix}_bar_0', f'{prefix}_mma_1'])

    def test_nested_roles_outrank_polling_loop(self) -> None:
        body = ['NOP', 'SYNCS.PHASECHK', '@P0 BRA 1', 'UTMALDG', '@P0 BRA 3',
                'HGMMA', 'HGMMA', '@P0 BRA 5', '@P0 BRA 0', 'EXIT']
        plan = discover(body, max_ranges=2)
        self.assertEqual([s['auto_resolution']['loop_bounds'] for s in plan['sites'][::2]],
                         [[48, 64], [80, 112]])
        self.assertEqual(discover(body, max_ranges=1)['sites'][0]['name'], 'loop0_mma_0')
        self.assertEqual(len(discover(body)['sites']), 6)

    def test_warp_roles_replay_disjoint_loops(self) -> None:
        body = ['@P0 BRA 5', 'UTMALDG.4D', 'SYNCS.PHASECHK.TRANS64', '@P0 BRA 1', 'BRA 8',
                'HGMMA.64x128x16.F32', 'WARPGROUP.DEPBAR.LE', '@P0 BRA 5', 'EXIT']
        plan = discover(body)
        sites = cast(list[dict[str, object]], plan['sites'])
        self.assertEqual([s['name'] for s in sites[::2]], ['loop0_tma_0', 'loop0_bar_0', 'loop1_mma_0', 'loop1_wait_0'])
        self.assertEqual([s['original_pc'] for s in sites], [16, 32, 32, 48, 80, 96, 96, 112])
        limited = discover(body, max_ranges=2)
        self.assertEqual({s['name'].split('_')[0] for s in limited['sites']}, {'loop0', 'loop1'})
        self.assertEqual(len(limited['sites']), 4)

        # Collect records in execution order (including coincident end/start PCs).
        paths = [[0] + [1, 2, 3] * 3 + [4, 8], [0] + [5, 6, 7] * 2 + [8]]
        slab = 32 + 16 * 8
        raw = bytearray(len(paths) * slab)
        for warp, path in enumerate(paths):
            struct.pack_into('<QIIQII', raw, warp * slab, 1000, 2000, 1, 21000, 42000, 0)
            events = [site['site_id'] for index in path for site in sites if site['original_pc'] == 16 * index]
            for slot, site_id in enumerate(events):
                word = ((3000 + 100 * slot) << SITE_ID_BITS) | cast(int, site_id)
                struct.pack_into('<II', raw, warp * slab + 32 + 8 * slot, word, 0)
        report = dict(plan, capacity_per_warp=16, warp_header_bytes=32, warp_record_bytes=8, warp_slab_bytes=slab)
        trace = decode_standalone_buffer(raw, report, grid=(1, 1, 1), block=(64, 1, 1))
        self.assertEqual(trace['unmatched_events'], 0)
        self.assertEqual(len(trace['ranges']), 10)

    def test_three_loops_and_dead_padding(self) -> None:
        plan = discover(['NOP', 'LDGSTS.E', '@P0 BRA 1', 'LDSM', '@P0 BRA 3',
                         'MUFU.EX2', '@P0 BRA 5', 'EXIT', 'HMMA', 'BRA 8'])
        self.assertEqual([s['name'] for s in plan['sites'][::2]], ['loop0_copy_0', 'loop1_ldsm_0', 'loop2_sfu_0'])
        self.assertEqual(plan['sites'][2]['auto_resolution']['loop_bounds'], [48, 64])

    def test_loop_free_work_and_source_hints(self) -> None:
        listing = """.text.test:
        /*0000*/ LDG.E R2, [R4.64] ;
        //## File "/src/kernel.cu", line 42
        /*0010*/ HMMA.16816.F32 R0, R4, R8, R0 ;
        /*0020*/ HMMA.16816.F32 R0, R4, R8, R0 ;
        /*0030*/ DEPBAR.LE SB0, 0 ;
        /*0040*/ EXIT ;"""
        plan = discover_auto_sites_from_listing(listing, 'test', bytes(80), max_ranges=2, arch=120)
        self.assertEqual([s['name'] for s in plan['sites'][::2]], ['body_mma_0', 'body_wait_0'])
        self.assertEqual(plan['sites'][0]['auto_resolution']['opcode_counts'], {'HMMA.16816.F32': 2})
        self.assertIn('kernel.cu:42', format_line_site_preview(plan))
        self.assertEqual(plan['range_audits'][0]['instruction_count'], 2)
        full = discover_auto_sites_from_listing(listing, 'test', bytes(80))
        self.assertEqual(full['sites'][0]['auto_resolution']['source_hint'], '/src/kernel.cu:42')
        self.assertEqual(full['sites'][0]['name'], 'body_mem_0')

    def test_loop_free_arithmetic_work_is_discovered(self) -> None:
        plan = discover(['FADD', 'FFMA', 'IADD3', 'EXIT', 'HMMA', 'EXIT'], arch=120)
        sites = cast(list[dict[str, object]], plan['sites'])
        self.assertEqual([site['name'] for site in sites], ['body_arith_0', 'body_arith_0'])
        self.assertEqual([site['original_pc'] for site in sites], [0, 48])
        resolution = cast(dict[str, object], sites[0]['auto_resolution'])
        self.assertEqual(resolution['family'], 'arith')
        self.assertEqual(resolution['opcode_counts'], {'FADD': 1, 'FFMA': 1, 'IADD3': 1})
        self.assertIn('instructions=3  FADD=1 FFMA=1 IADD3=1', format_line_site_preview(plan))

    def test_arithmetic_runs_respect_gaps_and_range_budget(self) -> None:
        body = ['IMAD.MOV.U32', 'LDG.E', 'FMUL', 'MOV', 'FFMA.FTZ', 'FADD', 'IMAD', 'STG.E', '@P0 BRA 1', 'EXIT']
        plan = discover(body)
        sites = cast(list[dict[str, object]], plan['sites'])
        self.assertEqual([site['name'] for site in sites[::2]], ['loop0_mem_0', 'loop0_arith_0', 'loop0_arith_1', 'loop0_mem_1'])
        self.assertEqual([site['original_pc'] for site in sites], [16, 32, 32, 48, 64, 112, 112, 128])
        limited = cast(list[dict[str, object]], discover(body, max_ranges=1)['sites'])
        self.assertEqual([site['name'] for site in limited], ['loop0_arith_1', 'loop0_arith_1'])

    def test_arithmetic_preserves_pipeline_spans(self) -> None:
        body = ['LDGSTS', 'IADD3', 'LDGSTS', 'HMMA', 'FFMA', 'HMMA', 'DEPBAR.LE', 'EXIT']
        sites = cast(list[dict[str, object]], discover(body, max_ranges=3)['sites'])
        self.assertEqual([site['name'] for site in sites[::2]], ['body_copy_0', 'body_mma_0', 'body_wait_0'])
        self.assertEqual([site['original_pc'] for site in sites], [0, 48, 48, 96, 96, 112])

    def test_skeleton_wraps_full_out_of_line_mbarrier_wait_and_skips_arrives(self) -> None:
        # Mirror FlashMLA's hot-path trywait + out-of-line MOV-aliased retry loop
        # (both when back-edge targets MOV and when MOV is hoisted out of the retry loop),
        # ensuring BAR.ARV / WARPSYNC do not crowd out real blocking mbarrier waits.
        for back_target in (9, 10):
            with self.subTest(back_target=back_target):
                body = [
                    'NOP',
                    'BAR.ARV 0x8, 0x100',
                    'WARPSYNC.ALL',
                    'SYNCS.PHASECHK.TRANS64.TRYWAIT P3, [UR32+0x38570], R11',
                    '@!P3 BRA 9',
                    'MUFU.EX2 R10, R11',
                    'WARPGROUP.DEPBAR.LE gsb0, 0x0',
                    '@P0 BRA 1',
                    'EXIT',
                    'MOV R14, UR32',
                    'SYNCS.PHASECHK.TRANS64.TRYWAIT P3, [R14+URZ+0x38570], R11',
                    '@!P3 NANOSLEEP.SYNCS 0x989680',
                    '@!P3 SYNCS.PHASECHK.TRANS64 P3, [R14+URZ+0x38570], R11',
                    f'@!P3 BRA {back_target}',
                    'BRA 5',
                ]
                plan = discover(body, max_ranges=2)
                sites = cast(list[dict[str, object]], plan['sites'])
                names = [s['name'] for s in sites[::2]]
                self.assertIn('loop0_mbar_0', names)
                mbar_pcs = [s['original_pc'] for s in sites if s['name'] == 'loop0_mbar_0']
                self.assertEqual(mbar_pcs, [0x30, 0x50])
                self.assertNotIn('loop0_bar_0', names)

    def test_pcsamp_weights_prioritize_hot_mbarrier_retry_loop_and_fallback_when_sparse(self) -> None:
        # Two mbarrier waits in the same loop: mbar_0 (cold, 0x10..0x30, retry at 0x80..0xb0)
        # and mbar_1 (hot, 0x30..0x50, retry at 0xc0..0xf0). PC stall samples inside mbar_1's
        # out-of-line retry block must promote mbar_1 ahead of mbar_0 under max_ranges=1.
        body = [
            'NOP',
            'SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR32+0x100], R11',
            '@!P0 BRA 8',
            'SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [UR32+0x200], R11',
            '@!P1 BRA 12',
            'MUFU.EX2 R10, R11',
            '@P2 BRA 1',
            'EXIT',
            # cold retry for mbar_0 (pcs 0x80..0xb0)
            'MOV R14, UR32',
            'SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [R14+URZ+0x100], R11',
            '@!P0 BRA 9',
            'BRA 3',
            # hot retry for mbar_1 (pcs 0xc0..0xf0)
            'MOV R14, UR32',
            'SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [R14+URZ+0x200], R11',
            '@!P1 BRA 13',
            'BRA 5',
        ]
        listing, text = assemble(body)
        # Credit 400 stall samples inside mbar_1's cold retry block (0xd0) and 100 on its hot BRA (0x40).
        plan = discover_auto_sites_from_listing(
            listing, 'test', text, mode='pcsamp', max_ranges=1, arch=90,
            pc_stall_weights={0x10: 5, 0x40: 100, 0xd0: 400, 0x50: 20},
        )
        sites = cast(list[dict[str, object]], plan['sites'])
        self.assertEqual([s['name'] for s in sites], ['loop0_mbar_1', 'loop0_mbar_1'])
        self.assertEqual([s['original_pc'] for s in sites], [0x30, 0x50])
        self.assertEqual(sites[0]['auto_resolution']['pc_stall_samples'], 500)

        # Sparse samples (< 50 total) must fall back cleanly to static skeleton ranking with a warning,
        # and retry PCs must not be double-counted as a separate bar span (P2-04).
        sparse = discover_auto_sites_from_listing(
            listing, 'test', text, mode='pcsamp', max_ranges=1, arch=90,
            pc_stall_weights={0xd0: 26},
        )
        self.assertTrue(any('fell back to static' in str(w) for w in sparse['warnings']))
        self.assertEqual([s['name'] for s in sparse['sites']], ['loop0_sfu_0', 'loop0_sfu_0'])

        # P1-08: Changing PC stall weights between two loops must NOT swap loop0/loop1 phase identities.
        two_loops = [
            'NOP',
            'MUFU.EX2 R0, R1', 'MUFU.EX2 R2, R3', '@P0 BRA 1',
            'MUFU.EX2 R4, R5', '@P1 BRA 4',
            'EXIT',
        ]
        l2_listing, l2_text = assemble(two_loops)
        p_a = discover_auto_sites_from_listing(
            l2_listing, 'test', l2_text, mode='pcsamp', max_ranges=2, arch=90,
            pc_stall_weights={0x10: 500, 0x40: 100},
        )
        p_b = discover_auto_sites_from_listing(
            l2_listing, 'test', l2_text, mode='pcsamp', max_ranges=2, arch=90,
            pc_stall_weights={0x10: 100, 0x40: 500},
        )
        self.assertEqual(
            [(s['name'], s['original_pc']) for s in p_a['sites']],
            [(s['name'], s['original_pc']) for s in p_b['sites']],
        )

    def test_side_entry_predicated_exit_and_convergence(self) -> None:
        plan = discover(['@P0 BRA 2', 'LDG', 'HMMA', '@P0 EXIT', 'HMMA', 'EXIT', 'LDSM', 'EXIT'])
        self.assertEqual([s['original_pc'] for s in plan['sites']], [32, 48, 64, 80])
        plan = discover(['BSSY B0, 4', 'MUFU.EX2', 'LDSM', 'BSYNC B0', 'LDG', 'STG', 'EXIT'])
        self.assertEqual([s['original_pc'] for s in plan['sites']], [16, 32, 80, 96])


class LifetimeFallbackTests(unittest.TestCase):
    def test_irreducible_and_no_work_fall_back(self) -> None:
        for body in (['@P0 BRA 3', 'LDG', 'BRA 3', 'HMMA', '@P0 BRA 1', 'EXIT'],
                     ['NOP', 'EXIT', 'HMMA', 'EXIT'], ['@!PT LDG', 'EXIT'], ['IMAD.MOV.U32', '@!PT FFMA', 'EXIT']):
            with self.subTest(body=body):
                plan = discover(body)
                self.assertEqual(plan['sites'], [])
                self.assertTrue(plan['warnings'])
                self.assertIn('CTA lifetimes only', format_line_site_preview(plan))
                self.assertIn('NCU', format_line_site_preview(plan))
                self.assertEqual(plan['warning_count'], 1)

    def test_cta_needs_no_listing(self) -> None:
        plan = discover_auto_sites_from_listing('', 'test', b'', mode='cta')
        self.assertEqual((plan['resolution_mode'], plan['sites'], plan['range_audits']), ('auto_cta', [], []))
        self.assertIn('INIT + EXIT', format_line_site_preview(plan))
        for budget in (0, 32):
            with self.assertRaisesRegex(ValueError, 'max-auto-ranges'):
                discover(['LDG', 'EXIT'], max_ranges=budget)
