"""CPU tests for STG.E.128 coalescing (16B records/headers/flushes) and packed128 scheduling."""
from __future__ import annotations

import struct
import unittest
from typing import cast

from aiket.analysis.decode import collect_trace
from aiket.analysis.fidelity import describe_probe_schedule
from aiket.instrumentation.probes import (
    build_packed_payload_pair_words, build_packed_quad_words, build_reg_exit_flush_words,
)
from aiket.instrumentation.scratch import CursorBounds
from aiket.isa import Control
from aiket.isa.emit import encode_bra, encode_exit
from aiket.placement.sites import SITE_ID_BITS, StandaloneSite
from aiket.timeline.scan import HEADER, StandaloneScan
from tests.fixtures.cubin import SpliceTestCase


def _tag(clock: int, sid: int) -> int:
    return ((clock & 0x03FFFFFF) << SITE_ID_BITS) | sid


def _stg_widths(words: list[int]) -> list[int]:
    width_map = {4: 4, 5: 8, 6: 16}
    return [width_map[(w >> 73) & 7] for w in words if (w & 0xFFF) == 0x986]


class Stg128EmitterTests(unittest.TestCase):
    def test_packed_quad_and_payload_pair_instruction_counts_and_stalls(self) -> None:
        std_bounds = CursorBounds(base_pair=4, offset_ur=6, limit_predicate=0, limit_bytes=8168)
        cmp_bounds = CursorBounds(base_pair=4, offset_ur=None, limit_predicate=None, limit_bytes=8168, slab_bytes=8192)
        for arch in (90, 100, 103, 120):
            for label, bounds, exp_quad, exp_pp in (
                ('standard', std_bounds, 13, 11),
                ('compact', cmp_bounds, 16, 14),
            ):
                with self.subTest(arch=arch, mode=label):
                    wa, wb, wc, wd = build_packed_quad_words((1, 2, 3, 4), 2, 8, 3, 1, stop_clamp=bounds, arch=arch)
                    self.assertEqual(len(wa) + len(wb) + len(wc) + len(wd), exp_quad)
                    self.assertEqual(_stg_widths(wd), [16])
                    stg_idx = next(i for i, w in enumerate(wd) if Control.from_word(w).read_barrier == 1)
                    self.assertGreaterEqual(sum(Control.from_word(w).stall for w in wd[:stg_idx]), 14)
                    last_lea = stg_idx - (2 if label == 'standard' else 1)
                    self.assertEqual(sum(Control.from_word(w).stall for w in wd[last_lea:stg_idx]), 6)

                    pa, pb = build_packed_payload_pair_words(
                        1, 2, 2, 8, 3, 1, payload_a_gpr=14, payload_a_ur=None,
                        payload_b_gpr=None, payload_b_ur=10, stop_clamp=bounds, arch=arch,
                    )
                    self.assertEqual(len(pa) + len(pb), exp_pp)
                    self.assertEqual(_stg_widths(pb), [16])
                    p_stg = next(i for i, w in enumerate(pb) if Control.from_word(w).read_barrier == 1)
                    self.assertEqual(sum(Control.from_word(w).stall for w in pb[:p_stg]), 15)
                    p_last_lea = p_stg - (2 if label == 'standard' else 1)
                    self.assertEqual(sum(Control.from_word(w).stall for w in pb[p_last_lea:p_stg]), 6)

    def test_reg_exit_flush_coalesces_aligned_quad_for_unconditional_exits(self) -> None:
        uncond = build_reg_exit_flush_words(4, 0, None, 1, [(32, 8, 9), (40, 10, 11)],
                                            conditional_exit=False, slab_bytes=64)
        self.assertEqual(_stg_widths(uncond), [16])
        self.assertEqual(len(uncond), 1)
        unaligned = build_reg_exit_flush_words(4, 0, None, 1, [(32, 8, 9), (40, 10, 11)],
                                               conditional_exit=False, slab_bytes=56)
        self.assertEqual(_stg_widths(unaligned), [8, 8])
        cond = build_reg_exit_flush_words(4, 0, 1, 1, [(32, 8, 9), (40, 10, 11)],
                                          conditional_exit=True, slab_bytes=64)
        self.assertEqual(_stg_widths(cond), [8, 8])


class Packed128ScheduleTests(SpliceTestCase):
    def test_packed128_tag_quad_and_degradation_chain(self) -> None:
        ctrl = Control(stall=1)
        # Pure 4-site straight-line stream on SM90 uses 1x STG.E.128 quad (saves 15 insns vs immediate).
        straight = [
            ('FADD R32, R32, R33', ctrl.apply(0)),
            ('FADD R32, R32, R33', ctrl.apply(1)),
            ('FADD R32, R32, R33', ctrl.apply(2)),
            ('FADD R32, R32, R33', ctrl.apply(3)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        quad_sites = [
            StandaloneSite(0x00, 'a_s', name='a', phase='start'),
            StandaloneSite(0x10, 'a_e', name='a', phase='end'),
            StandaloneSite(0x20, 'b_s', name='b', phase='start'),
            StandaloneSite(0x30, 'b_e', name='b', phase='end'),
        ]
        imm_q, _ = self.splice_kernel(90, straight, quad_sites, register_count=48, probe_schedule='immediate')
        words_q, report_q = self.splice_kernel(90, straight, quad_sites, register_count=48, probe_schedule='packed128')
        # 15 insns saved across 4-site quad + 1 insn saved from 16B-aligned INIT STG.E.128 header.
        self.assertEqual(len(imm_q) - len(words_q), 16)
        self.assertEqual(report_q['warp_slab_bytes'] % 16, 0)
        self.assertEqual(report_q['record_encoding']['kind'], 'tag32_pairs')
        self.assertEqual(report_q['record_encoding']['quads'], [[1, 2, 3, 4]])
        self.assertEqual(report_q['probe_schedule']['stg128_groups'], 1)
        self.assertIn('packed quads 1', describe_probe_schedule(report_q) or '')

        # Mixed WGMMA wait (8B pair) + 4 straight-line sites must fail closed to Tier 2 (STG.E.64 pairs)
        # rather than mixing 8B and 16B cursor strides (which would misalign STG.E.128).
        body = [
            ('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], gdesc[UR6], R0, gsb0', ctrl.apply(0)),
            ('WARPGROUP.DEPBAR.LE gsb0, 0x1', ctrl.apply(1)),
            ('FADD R32, R32, R33', ctrl.apply(2)),
            ('FADD R32, R32, R33', ctrl.apply(3)),
            ('FADD R32, R32, R33', ctrl.apply(4)),
            ('FADD R32, R32, R33', ctrl.apply(5)),
            ('FADD R32, R32, R33', ctrl.apply(6)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [
            StandaloneSite(0x10, 'w_s', name='w', phase='start'),
            StandaloneSite(0x20, 'w_e', name='w', phase='end'),
            StandaloneSite(0x30, 'a_s', name='a', phase='start'),
            StandaloneSite(0x40, 'a_e', name='a', phase='end'),
            StandaloneSite(0x50, 'b_s', name='b', phase='start'),
            StandaloneSite(0x60, 'b_e', name='b', phase='end'),
        ]
        words, report = self.splice_kernel(90, body, sites, register_count=48, probe_schedule='packed128')
        enc = report['record_encoding']
        self.assertEqual(enc['kind'], 'tag32_pairs')
        self.assertEqual(enc['pairs'], [[1, 2]])
        self.assertEqual(enc.get('quads', []), [])
        sched = report['probe_schedule']
        self.assertEqual(sched['requested'], 'packed128')
        self.assertEqual(sched['stg128_groups'], 0)
        self.assertEqual(len(sched['pairs']), 1)

    def test_pure_16b_wide_payload_and_sync_use_stg128_when_slab_aligned(self) -> None:
        ctrl = Control(stall=1)
        body = [
            ('FADD R10, R10, R11', ctrl.apply(0)),
            ('FADD R10, R10, R11', ctrl.apply(1)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [
            StandaloneSite(0x00, 'addr', name='addr', phase='mark', payload_register=10, payload_width=64),
            StandaloneSite(0x10, 'anchor', name='anchor', phase='sync'),
        ]
        # capacity=5 with has_wide=True => limit=72, padding=24, slab=96 (16B aligned).
        for arch in (90, 100, 103, 120):
            with self.subTest(arch=arch):
                words, report = self.splice_kernel(arch, body, sites, capacity=5, register_count=32)
                self.assertEqual(report['warp_slab_bytes'], 96)
                spans = cast(dict[str, dict[int, tuple[int, int]]], report['probe_layout'])['spans']
                for sid in (1, 2):
                    pc, count = spans[sid]
                    self.assertEqual(_stg_widths(words[pc // 16:pc // 16 + count]), [16])
                # capacity=4 => slab=88 (8B aligned only) must fail closed to 2x STG.E.64.
                words88, report88 = self.splice_kernel(arch, body, sites, capacity=4, register_count=32)
                self.assertEqual(report88['warp_slab_bytes'], 88)
                spans88 = cast(dict[str, dict[int, tuple[int, int]]], report88['probe_layout'])['spans']
                for sid in (1, 2):
                    pc, count = spans88[sid]
                    self.assertEqual(_stg_widths(words88[pc // 16:pc // 16 + count]), [8, 8])

    def test_packed128_works_on_sm120_and_rejects_pending_wait_or_branch(self) -> None:
        ctrl = Control(stall=1)
        straight = [
            ('FADD R10, R10, R11', ctrl.apply(0)),
            ('FADD R10, R10, R11', ctrl.apply(1)),
            ('FADD R10, R10, R11', ctrl.apply(2)),
            ('FADD R10, R10, R11', ctrl.apply(3)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [StandaloneSite(16 * i, f's{i}', name=f's{i}', phase='mark') for i in range(4)]
        for arch in (100, 103, 120):
            with self.subTest(arch=arch):
                imm, _ = self.splice_kernel(arch, straight, sites, register_count=32, probe_schedule='immediate')
                pck, rep = self.splice_kernel(arch, straight, sites, register_count=32, probe_schedule='packed128')
                # 15 insns saved across 4-site quad + 1 insn saved from 16B-aligned INIT STG.E.128 header.
                self.assertEqual(len(imm) - len(pck), 16)
                self.assertEqual(rep['record_encoding']['quads'], [[1, 2, 3, 4]])

        # SM100 FMNMX3.FTZ (3-input float min/max) must decode statically as scalar arithmetic.
        sm100_fmnmx3 = [
            ('FMNMX3.FTZ R11, R5, R6, R2, !PT', ctrl.apply(0)),
            ('FADD R10, R10, R11', ctrl.apply(1)),
            ('FADD R10, R10, R11', ctrl.apply(2)),
            ('FADD R10, R10, R11', ctrl.apply(3)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        _, fmnmx_rep = self.splice_kernel(100, sm100_fmnmx3, sites, register_count=32, probe_schedule='packed128')
        self.assertEqual(fmnmx_rep['record_encoding']['quads'], [[1, 2, 3, 4]])

        # Crossing a branch must fail closed cleanly back to immediate.
        branched = [
            ('FADD R10, R10, R11', ctrl.apply(0)),
            ('@P0 BRA 0x40', encode_bra(0, False, 0x10, 0x40, ctrl)),
            ('FADD R10, R10, R11', ctrl.apply(2)),
            ('FADD R10, R10, R11', ctrl.apply(3)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        _, br_rep = self.splice_kernel(90, branched, sites, register_count=32, probe_schedule='packed128')
        self.assertEqual(br_rep['probe_schedule']['quads'], [])
        self.assertNotIn('record_encoding', br_rep)

    def test_packed128_payload_pairs_and_reg_only_quad_flush(self) -> None:
        ctrl = Control(stall=1)
        body = [
            ('FADD R10, R10, R11', ctrl.apply(0)),
            ('FADD R10, R10, R11', ctrl.apply(1)),
            ('FADD R10, R10, R11', ctrl.apply(2)),
            ('FADD R10, R10, R11', ctrl.apply(3)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [
            StandaloneSite(0x00, 'a', name='a', phase='start', payload_register=10),
            StandaloneSite(0x10, 'a', name='a', phase='end', payload_ur=12),
        ]
        for arch in (90, 100, 103, 120):
            with self.subTest(arch=arch):
                imm, _ = self.splice_kernel(arch, body, sites, register_count=32, probe_schedule='immediate')
                pck, rep = self.splice_kernel(arch, body, sites, register_count=32, probe_schedule='packed128')
                self.assertEqual(rep['record_encoding'], {'version': 1, 'kind': 'payload_pairs_128', 'pairs': [[1, 2]]})
                self.assertEqual(rep['probe_schedule']['stg128_groups'], 1)
                self.assertLess(len(pck), len(imm))
                # Verify 2-range reg-sum EXIT flush coalesces into one STG.E.128 and init_slab_bytes recognizes INIT.
                reg_sites = [
                    StandaloneSite(0x00, 'r0 start', name='r0', phase='start'),
                    StandaloneSite(0x10, 'r0 end', name='r0', phase='end'),
                    StandaloneSite(0x20, 'r1 start', name='r1', phase='start'),
                    StandaloneSite(0x30, 'r1 end', name='r1', phase='end'),
                ]
                reg_words, reg_rep = self.splice_kernel(arch, body, reg_sites, register_count=32, record_mode='reg-sum')
                # EXIT section (after INIT) should contain one 16-byte STG.E.128 for the two ranges.
                tail_stores = _stg_widths(reg_words[cast(int, reg_rep['init_instruction_count']):])
                self.assertIn(16, tail_stores)


class Packed128DecoderTests(unittest.TestCase):
    def test_tag32_quad_decode_straddle_overflow_and_shared_boundary(self) -> None:
        # capacity=1 with 3-slot overflow headroom => slab = 32 + 4*8 = 64 bytes.
        rep = {
            'backend': 'standalone_sm_clock',
            'kernel': 'demo',
            'warp_header_bytes': 32,
            'warp_record_bytes': 8,
            'capacity_per_warp': 1,
            'overflow_mode': 'stop',
            'warp_slab_bytes': 64,
            'sites': [
                {'site_id': 1, 'name': 'a', 'phase': 'start', 'has_payload': False},
                {'site_id': 2, 'name': 'a', 'phase': 'end', 'has_payload': False},
                {'site_id': 3, 'name': 'b', 'phase': 'start', 'has_payload': False},
                {'site_id': 4, 'name': 'b', 'phase': 'end', 'has_payload': False},
            ],
            'record_encoding': {
                'version': 1, 'kind': 'tag32_pairs', 'pairs': [], 'quads': [[1, 2, 3, 4]], 'shared_boundaries': [],
            },
        }
        for has_ovf in (False, True):
            buf = bytearray(64)
            HEADER.pack_into(buf, 0, 1000, 100, 0, 2000, 1100, 0)
            struct.pack_into('<4I', buf, 32, _tag(120, 1), _tag(140, 2), _tag(160, 3), _tag(190, 4))
            if has_ovf:
                struct.pack_into('<4I', buf, 48, _tag(210, 1), _tag(220, 2), _tag(230, 3), _tag(240, 4))
            scan = StandaloneScan(bytes(buf), rep, (1, 1, 1), (32, 1, 1))
            warp = next(scan.warps(include_events=True))
            self.assertEqual([e.site_id for e in warp.events], [1, 2, 3, 4])
            self.assertEqual(len(warp.ranges), 2)
            self.assertEqual(warp.overflow, has_ovf)
            self.assertEqual(collect_trace(scan)['overflow_warps'], int(has_ovf))

    def test_payload_pairs_128_decode_odd_capacity_straddle_and_overflow(self) -> None:
        rep = {
            'backend': 'standalone_sm_clock',
            'kernel': 'demo',
            'warp_header_bytes': 32,
            'warp_record_bytes': 8,
            'capacity_per_warp': 1,
            'overflow_mode': 'stop',
            'warp_slab_bytes': 64,
            'sites': [
                {'site_id': 1, 'name': 'a', 'phase': 'start', 'has_payload': True, 'payload_register': 4},
                {'site_id': 2, 'name': 'a', 'phase': 'end', 'has_payload': True, 'payload_ur': 8},
            ],
            'record_encoding': {'version': 1, 'kind': 'payload_pairs_128', 'pairs': [[1, 2]]},
        }
        for has_ovf in (False, True):
            buf = bytearray(64)
            HEADER.pack_into(buf, 0, 1000, 100, 0, 2000, 1100, 0)
            struct.pack_into('<4I', buf, 32, _tag(120, 1), 0xCAFE, _tag(180, 2), 0xBEEF)
            if has_ovf:
                struct.pack_into('<4I', buf, 48, _tag(210, 1), 1, _tag(220, 2), 2)
            scan = StandaloneScan(bytes(buf), rep, (1, 1, 1), (32, 1, 1))
            warp = next(scan.warps(include_events=True))
            self.assertEqual([(e.site_id, e.raw_payload) for e in warp.events], [(1, 0xCAFE), (2, 0xBEEF)])
            self.assertEqual(len(warp.ranges), 1)
            self.assertEqual(warp.overflow, has_ovf)
