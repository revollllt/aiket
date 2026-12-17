"""Exercise automatic placement against encoded control flow and replay its probes."""
from __future__ import annotations

import struct
import unittest
from typing import cast

from aiket.auto_sites import discover_auto_sites_from_listing
from aiket.decode import decode_standalone_buffer
from aiket.isa import Control, encode_nop, relocate_branch
from aiket.isa.emit import encode_bra
from aiket.lines import format_line_site_preview
from aiket.sites import SITE_ID_BITS


def discover(body: list[str], *, max_ranges: int = 8, arch: int = 90) -> dict[str, object]:
    """Assemble control transfers with targets given as instruction indices."""
    listing = ['.text.test:']
    text = bytearray()
    for index, instruction in enumerate(body):
        pc = index * 16
        listing.append(f'/*{pc:04x}*/ {instruction} ;')
        if 'BRA ' in instruction:
            word = encode_bra(0 if instruction.startswith('@') else 7, False, pc,
                              int(instruction.split()[-1]) * 16, Control())
        elif instruction.startswith('BSSY'):
            word = relocate_branch(0x945, pc, pc, int(instruction.split()[-1]) * 16)
        else:
            word = encode_nop(Control())
        text.extend(word.to_bytes(16, 'little'))
    return discover_auto_sites_from_listing('\n'.join(listing), 'test', bytes(text), max_ranges=max_ranges, arch=arch)


class AutoSiteTests(unittest.TestCase):
    def test_budget_keeps_pc_identity_of_later_heavy_span(self) -> None:
        for suffix, prefix in [(['EXIT'], 'body'), (['@P0 BRA 0', 'EXIT'], 'L0')]:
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
        self.assertEqual(discover(body, max_ranges=1)['sites'][0]['name'], 'L0_mma_0')
        self.assertEqual(len(discover(body)['sites']), 6)

    def test_warp_roles_replay_disjoint_loops(self) -> None:
        body = ['@P0 BRA 5', 'UTMALDG.4D', 'SYNCS.PHASECHK.TRANS64', '@P0 BRA 1', 'BRA 8',
                'HGMMA.64x128x16.F32', 'WARPGROUP.DEPBAR.LE', '@P0 BRA 5', 'EXIT']
        plan = discover(body)
        sites = cast(list[dict[str, object]], plan['sites'])
        self.assertEqual([s['name'] for s in sites[::2]], ['L0_tma_0', 'L0_bar_0', 'L1_mma_0', 'L1_wait_0'])
        self.assertEqual([s['original_pc'] for s in sites], [16, 32, 32, 48, 80, 96, 96, 112])
        limited = discover(body, max_ranges=2)
        self.assertEqual({s['name'].split('_')[0] for s in limited['sites']}, {'L0', 'L1'})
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
        self.assertEqual([s['name'] for s in plan['sites'][::2]], ['L0_copy_0', 'L1_ldsm_0', 'L2_sfu_0'])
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

    def test_side_entry_predicated_exit_and_convergence(self) -> None:
        plan = discover(['@P0 BRA 2', 'LDG', 'HMMA', '@P0 EXIT', 'HMMA', 'EXIT', 'LDSM', 'EXIT'])
        self.assertEqual([s['original_pc'] for s in plan['sites']], [32, 48, 64, 80])
        plan = discover(['BSSY B0, 4', 'MUFU.EX2', 'LDSM', 'BSYNC B0', 'LDG', 'STG', 'EXIT'])
        self.assertEqual([s['original_pc'] for s in plan['sites']], [16, 32, 80, 96])

    def test_irreducible_and_no_work_fall_back(self) -> None:
        for body in (['@P0 BRA 3', 'LDG', 'BRA 3', 'HMMA', '@P0 BRA 1', 'EXIT'],
                     ['NOP', 'EXIT', 'HMMA', 'EXIT'], ['@!PT LDG', 'EXIT']):
            with self.subTest(body=body):
                plan = discover(body)
                self.assertEqual(plan['sites'], [])
                self.assertTrue(plan['warnings'])
                self.assertIn('CTA lifetimes only', format_line_site_preview(plan))
                self.assertEqual(plan['warning_count'], 1)

    def test_cta_needs_no_listing(self) -> None:
        plan = discover_auto_sites_from_listing('', 'test', b'', mode='cta')
        self.assertEqual((plan['resolution_mode'], plan['sites'], plan['range_audits']), ('auto_cta', [], []))
        self.assertIn('INIT + EXIT', format_line_site_preview(plan))
        for budget in (0, 32):
            with self.assertRaisesRegex(ValueError, 'max-auto-ranges'):
                discover(['LDG', 'EXIT'], max_ranges=budget)
