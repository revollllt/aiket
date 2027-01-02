"""Tests for SASS 64-bit register pair and mem_addr payload capture and decoding."""
from __future__ import annotations

import random
import struct
import unittest
from typing import cast

from aiket.isa import Control, encode_nop
from aiket.isa.emit import encode_exit, encode_stg_ur
from aiket.placement.lines import parse_point_spec, resolve_line_sites_from_listing
from aiket.placement.payload import parse_payload_override, resolve_mem_addr_operand
from aiket.site_format import SITE_ID_BITS, WARP_HEADER_BYTES
from aiket.placement.sites import StandaloneSite
from aiket.timeline.scan import StandaloneScan
from tests.fixtures.capture import warp_slab
from tests.fixtures.cubin import SpliceTestCase


class WidePayloadTests(SpliceTestCase):
    def test_emitted_stores_round_trip_when_sites_differ_in_payload(self) -> None:
        """Replay every store of a spliced kernel into a cleared buffer, also past its end, and decode the result."""
        nop = encode_nop(Control())
        sites = [
            StandaloneSite(0, 'plain'), StandaloneSite(16, 'pair', payload_register=7, payload_addend=3),
            StandaloneSite(32, 'plain too', payload_addend=9), StandaloneSite(48, 'scalar', payload_register=4),
            StandaloneSite(64, 'uniform', payload_ur=12), StandaloneSite(80, 'zero register', payload_register=255),
            StandaloneSite(96, 'address', payload_register=2, payload_width=64), StandaloneSite(112, 'anchor', phase='sync'),
        ]
        body = [*[('NOP', nop)] * len(sites), ('EXIT', encode_exit(7, False, Control()))]
        rng = random.Random(1)
        for arch, compact in ((90, False), (90, True), (120, False)):
            for narrow in (True, False):
                plan = sites[:6] if narrow else sites
                capacity = 7
                words, report = self.splice_kernel(arch, body, plan, capacity=capacity, register_count=16,
                                                   force_compact=compact)
                self.assertEqual(report['elided_zero_payload_sites'], 3)
                slab = cast(int, report['warp_slab_bytes'])
                spans = cast(dict[str, dict[int, tuple[int, int]]], report['probe_layout'])['spans']
                stores: dict[int, list[tuple[int, int]]] = {}
                for site_id, (pc, count) in spans.items():
                    probe = [word for word in words[pc // 16:pc // 16 + count] if word & 0xFFF == 0x986]
                    width_map = {4: 4, 5: 8, 6: 16}
                    stores[site_id] = [(word >> 40 & 0xFFFFFF, width_map[(word >> 73) & 7]) for word in probe]
                self.assertEqual([len(stores[i]) for i in range(1, 7)], [1, 1, 1, 2, 1, 1])
                if not narrow:
                    # Mixed 8B + 16B stream can put cursor at 8 mod 16, so 16B records fail closed to 2x STG.E.64.
                    self.assertEqual(stores[7], [(0, 8), (8, 8)])
                    self.assertEqual(stores[8], [(0, 8), (8, 8)])
                for visit in range(60):
                    clock, cursor, overflow = 1000, WARP_HEADER_BYTES, False
                    limit = WARP_HEADER_BYTES + capacity * 8
                    raw = bytearray(warp_slab(capacity, 3, (10_000, 1000), (20_000, 21_000), []).ljust(slab, b'\0'))
                    expected: list[tuple[int, int, int]] = []
                    for site_id in rng.choices(range(1, len(plan) + 1), k=rng.randrange(3, 14)):
                        site = plan[site_id - 1]
                        clock += rng.randrange(1, 900)
                        payload = rng.getrandbits(site.payload_width) | 1 if site.payload_names else 0
                        low = (payload & 0xFFFFFFFF, payload >> 32, 0)
                        record = struct.pack('<4I', (clock << SITE_ID_BITS | site_id) & 0xFFFFFFFF,
                                             *((10_000 + (clock - 1000) // 2, clock, 0) if site.phase == 'sync' else low))
                        for offset, width in stores[site_id]:
                            at = cursor + offset
                            self.assertLessEqual(at + width, slab)
                            raw[at:at + width] = record[offset:offset + width]
                        if cursor >= limit:
                            overflow = True
                            continue
                        cursor += 16 if site.phase == 'sync' or site.payload_width == 64 else 8
                        if site.phase != 'sync':
                            expected.append((site_id, clock, payload))
                    with self.subTest(arch=arch, compact=compact, narrow=narrow, visit=visit):
                        warp, = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1)).warps(include_events=True)
                        self.assertEqual([(e.site_id, e.clock, e.raw_payload) for e in warp.events], expected)
                        addends = [plan[i - 1].payload_addend or 0 for i, *_ in expected]
                        self.assertEqual([e.payload - e.raw_payload for e in warp.events], addends)
                        self.assertEqual(warp.overflow, overflow)

    def test_parse_64bit_register_pair_and_mem_addr(self) -> None:
        ov_gpr = parse_payload_override('ptr=R12:R13+0x10')
        self.assertEqual((ov_gpr.reg_kind, ov_gpr.reg_num, ov_gpr.width, ov_gpr.addend), ('R', 12, 64, 16))
        ov_ur = parse_payload_override('desc=UR8:UR9')
        self.assertEqual((ov_ur.reg_kind, ov_ur.reg_num, ov_ur.width, ov_ur.addend), ('UR', 8, 64, 0))
        ov_mem = parse_payload_override('ld=mem_addr')
        self.assertEqual(ov_mem.reg_kind, 'MEM_ADDR')
        with self.assertRaisesRegex(ValueError, 'consecutive even:odd'):
            parse_payload_override('bad=R13:R14')

        self.assertEqual(resolve_mem_addr_operand('LDG.E R0, desc[UR6][R2.64+0x20]'), ('R', 2, 0x20, 64))
        self.assertEqual(resolve_mem_addr_operand('STS.128 [R18+0x600], R60'), ('R', 18, 0x600, 32))
        with self.assertRaisesRegex(ValueError, 'Unsupported instruction'):
            resolve_mem_addr_operand('FADD R1, R2, R3')
        with self.assertRaisesRegex(ValueError, 'Unsupported instruction'):
            resolve_mem_addr_operand('HGMMA.64x80x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0')
        with self.assertRaisesRegex(ValueError, 'Unsupported compound'):
            resolve_mem_addr_operand('LDG.E R0, [R2.64+UR4]')

    def test_wide_payload_rejects_out_of_quota_wgmma_and_mixed_ring(self) -> None:
        ctrl = Control(stall=6, yield_flag=False)
        body = [
            ('STG.E [RZ.U32+UR8], R2', encode_stg_ur(2, 8, 0, 7, 32, ctrl)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        # C1: payload GPR exceeding guaranteed kernel register allocation must be rejected.
        with self.assertRaisesRegex(ValueError, 'exceeds guaranteed GPR allocation'):
            self.splice_kernel(
                90, body,
                [StandaloneSite(0, 'oob', 'oob', 'mark', payload_register=240, payload_width=64)],
                capacity=4, overflow_mode='stop', register_count=12,
            )
        # C2: payload reading a live WGMMA accumulator before DEPBAR must be rejected.
        no_sb = ctrl.apply(0)
        wgmma_body = [
            ('WARPGROUP.ARRIVE', no_sb),
            ('HGMMA.64x80x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0', no_sb),
            ('NOP', no_sb),
            ('WARPGROUP.DEPBAR.LE gsb0, 0x0', no_sb),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        with self.assertRaisesRegex(ValueError, 'pending WGMMA'):
            self.splice_kernel(
                90, wgmma_body,
                [StandaloneSite(0x20, 'acc', 'acc', 'mark', payload_register=24, payload_width=64)],
                capacity=4, overflow_mode='stop', register_count=96,
            )
        # H5: mixed 32/64-bit ring mode and odd-capacity wide ring mode must be rejected.
        with self.assertRaisesRegex(ValueError, 'uniform 2-slot records and even capacity'):
            self.splice_kernel(
                90, body,
                [
                    StandaloneSite(0, 'wide', 'wide', 'mark', payload_register=2, payload_width=64),
                    StandaloneSite(0x10, 'narrow', 'narrow', 'mark'),
                ],
                capacity=4, overflow_mode='ring', register_count=16,
            )
        with self.assertRaisesRegex(ValueError, 'uniform 2-slot records and even capacity'):
            self.splice_kernel(
                90, body,
                [StandaloneSite(0, 'wide', 'wide', 'mark', payload_register=2, payload_width=64)],
                capacity=5, overflow_mode='ring', register_count=16,
            )

    def test_compact_conditional_exit_restores_cursor(self) -> None:
        ctrl = Control(stall=6, yield_flag=False)
        body = [
            ('NOP', 0),
            ('@P0 EXIT', encode_exit(0, False, ctrl)),
            ('NOP', 0),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        # Force compact 2-UR mode by marking UR2..UR61 as used in the body.
        no_sb = ctrl.apply(0)
        used_urs = [(f'UMOV UR{u}, URZ', no_sb) for u in range(2, 62)]
        body = [
            ('NOP', no_sb),
            ('@P0 EXIT', encode_exit(0, False, ctrl)),
            ('NOP', no_sb),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        full_body = used_urs + body
        cond_exit_pc = (len(used_urs) + 1) * 16
        words, report = self.splice_kernel(
            90, full_body,
            [StandaloneSite(0, 'm', 'm', 'mark')],
            capacity=4, overflow_mode='stop', register_count=16,
        )
        self.assertEqual(report['ur_base_pair'], report['ur_cursor_pair'])
        self.assertEqual(report['cold_exit_stub_count'], 1)
        self.assertTrue(any(e['original_pc'] == cond_exit_pc and e['kind'] == 'conditional_cold_stub'
                            for e in cast(list[dict[str, object]], report['exits'])))
        self.assertGreater(len(words), 0)

    def test_mark_pc_and_addr_shorthand_resolution(self) -> None:
        pt = parse_point_spec('ld_ptr=0x0010@addr', 'mark')
        self.assertEqual((pt.name, pt.pc, pt.payload_expr), ('ld_ptr', 0x10, 'mem_addr'))
        pt_reg = parse_point_spec('val=kernel.cu:42@reg=R6:R7', 'mark')
        self.assertEqual((pt_reg.file_hint, pt_reg.line, pt_reg.payload_expr), ('kernel.cu', 42, 'R6:R7'))

        listing = (
            '.text.k:\n'
            '/*0000*/ MOV R0, RZ ;\n'
            '/*0010*/ LDG.E R4, desc[UR6][R2.64+0x80] ;\n'
            '/*0020*/ EXIT ;\n'
        )
        plan = resolve_line_sites_from_listing(listing, 'k', bytes(48), points=[pt], arch=90)
        site = cast(list[dict[str, object]], plan['sites'])[0]
        self.assertEqual(site['original_pc'], 0x10)
        self.assertEqual(site['payload_register'], 2)
        self.assertEqual(site['payload_width'], 64)
        self.assertEqual(site['payload_addend'], 0x80)

    def test_64bit_gpr_and_ur_payload_splice_and_decode(self) -> None:
        ctrl = Control(stall=6, yield_flag=False)
        body = [
            ('STG.E [RZ.U32+UR8], R2', encode_stg_ur(2, 8, 0, 7, 32, ctrl)),
            ('STG.E [RZ.U32+UR8], R3', encode_stg_ur(3, 8, 4, 7, 32, ctrl)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        for arch in (90, 120):
            for mode in ('stop', 'ring'):
                for site in (
                    StandaloneSite(0, 'gpr64', 'gpr64', 'mark', payload_register=2, payload_width=64, payload_addend=0x20),
                    StandaloneSite(0, 'ur64', 'ur64', 'mark', payload_ur=8, payload_width=64, payload_addend=0),
                ):
                    with self.subTest(arch=arch, mode=mode, name=site.name):
                        words, report = self.splice_kernel(arch, body, [site], capacity=4, overflow_mode=mode,
                                                           register_count=12)
                        srep = cast(list[dict[str, object]], report['sites'])[0]
                        self.assertEqual(srep['payload_width'], 64)
                        # Verify both halves are protected from scratch allocation.
                        if site.payload_register is not None:
                            self.assertNotIn(srep['scratch_gpr'], (2, 3))
                        self.assertGreater(len(words), 0)

        # Decode a synthetic 64-bit 2-slot trace record and verify exact 64-bit reassembly + addend.
        slab = 96
        raw = bytearray(slab)
        struct.pack_into('<QIIQII', raw, 0, 1000, 1000, 0, 2000, 2000, 0)
        addr = 0x7F1234560000
        struct.pack_into('<II', raw, WARP_HEADER_BYTES, (1200 << SITE_ID_BITS) | 1, addr & 0xFFFFFFFF)
        struct.pack_into('<II', raw, WARP_HEADER_BYTES + 8, addr >> 32, 0)
        report = {
            'backend': 'standalone_sm_clock',
            'kernel': 'k',
            'warp_header_bytes': 32,
            'warp_record_bytes': 8,
            'warp_slab_bytes': slab,
            'capacity_per_warp': 6,
            'overflow_mode': 'stop',
            'sites': [{
                'site_id': 1, 'name': 'ld_ptr', 'phase': 'mark', 'has_payload': True,
                'payload_register': 2, 'payload_width': 64, 'payload_addend': 0x40,
            }],
        }
        scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
        warps = list(scan.warps(include_events=True))
        self.assertEqual(len(warps), 1)
        self.assertEqual(len(warps[0].events), 1)
        self.assertEqual(warps[0].events[0].raw_payload, addr)
        self.assertEqual(warps[0].events[0].payload, addr + 0x40)
