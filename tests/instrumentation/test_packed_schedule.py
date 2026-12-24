"""CPU tests for Milestone A shared boundaries, Milestone B SM90 packed pairs, and tag32_pairs decoding."""
from __future__ import annotations

import struct
import unittest

from aiket.analysis.decode import collect_trace
from aiket.analysis.fidelity import describe_probe_schedule
from aiket.instrumentation.probes import build_packed_pair_words, build_uniform64_single_words
from aiket.instrumentation.schedule import encode_records, place_records, schedule_packed
from aiket.instrumentation.scratch import CursorBounds, Scratch, WarpSlab
from aiket.isa import Control
from aiket.isa.emit import encode_exit
from aiket.isa.flow import control_flow
from aiket.isa.operands import parse_listing
from aiket.placement.sites import SITE_ID_BITS, StandaloneSite
from aiket.timeline.scan import HEADER, RECORD, StandaloneScan
from tests.fixtures.cubin import SpliceTestCase


def _tag(clock: int, sid: int) -> int:
    return ((clock & 0x03FFFFFF) << SITE_ID_BITS) | sid


def _make_listing(lines: list[tuple[int, str, str]]) -> str:
    """Build a minimal nvdisasm-style listing accepted by parse_listing."""
    out = ['code for sm_90', '\tFunction : _Z4demoPv']
    for pc, text, life in lines:
        out.append(f'/*{pc:04x}*/   {text} ; /* 0x000fe20000000000 */  // {life}')
    return '\n'.join(out) + '\n'


def _build_slab(capacity: int, slots: list[tuple[int, int]], *, sink: tuple[int, int] = (0, 0),
                entry_gt: int = 1000, entry_clk: int = 100, exit_gt: int = 2000, exit_clk: int = 1100) -> bytes:
    slab_bytes = HEADER.size + (capacity + 1) * RECORD.size
    buf = bytearray(slab_bytes)
    HEADER.pack_into(buf, 0, entry_gt, entry_clk, 0, exit_gt, exit_clk, 0)
    for idx, (w0, w1) in enumerate(slots):
        RECORD.pack_into(buf, HEADER.size + idx * RECORD.size, w0, w1)
    RECORD.pack_into(buf, HEADER.size + capacity * RECORD.size, sink[0], sink[1])
    return bytes(buf)


class PackedEmitterStallTests(unittest.TestCase):
    def test_packed_pair_and_uniform64_single_instruction_counts_and_stalls(self) -> None:
        std_bounds = CursorBounds(base_pair=4, offset_ur=6, limit_predicate=0, limit_bytes=8184)
        cmp_bounds = CursorBounds(base_pair=4, offset_ur=None, limit_predicate=None, limit_bytes=8184, slab_bytes=8192)

        for label, bounds, exp_pair_len, exp_single_len in (
            ('standard', std_bounds, 9, 8),
            ('compact', cmp_bounds, 12, 11),
        ):
            with self.subTest(mode=label):
                wa, wb = build_packed_pair_words(1, 2, 2, 10, 3, 1, stop_clamp=bounds, arch=90)
                self.assertEqual(len(wa) + len(wb), exp_pair_len)
                self.assertEqual(Control.from_word(wa[0]).stall, 6)
                stg_idx = next(i for i, w in enumerate(wb) if Control.from_word(w).read_barrier == 1)
                # ELECT -> STG must be >= 14 cycles (exact 15 cycles in locked template)
                elect_to_stg = sum(Control.from_word(w).stall for w in wb[:stg_idx])
                self.assertEqual(elect_to_stg, 15)
                # Last LEA -> STG must be 6 cycles (1+5 standard, 6 compact)
                last_lea_idx = stg_idx - (2 if label == 'standard' else 1)
                last_lea_to_stg = sum(Control.from_word(w).stall for w in wb[last_lea_idx:stg_idx])
                self.assertEqual(last_lea_to_stg, 6)
                self.assertEqual(Control.from_word(wb[stg_idx]).stall, 4)

                ws = build_uniform64_single_words(5, 2, 10, 3, 1, stop_clamp=bounds, arch=90)
                self.assertEqual(len(ws), exp_single_len)
                s_stg = next(i for i, w in enumerate(ws) if Control.from_word(w).read_barrier == 1)
                self.assertEqual(sum(Control.from_word(w).stall for w in ws[:s_stg]), 15)


class PackedScheduleAndWitnessTests(SpliceTestCase):
    def test_milestone_a_shared_boundary_and_milestone_b_wgmma_pair_end_to_end(self) -> None:
        ctrl = Control(stall=1)
        body = [
            ('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], gdesc[UR6], R0, gsb0', ctrl.apply(0)),
            ('BAR.ARV 0x0, 0x80', ctrl.apply(1)),
            ('WARPGROUP.DEPBAR.LE gsb0, 0x1', ctrl.apply(2)),
            ('FFMA R2, R4, R6, R2', ctrl.apply(3)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [
            StandaloneSite(0x20, 'prev_end', 'end', 'prev'),
            StandaloneSite(0x20, 'wait_start', 'start', 'wait'),
            StandaloneSite(0x30, 'wait_end', 'end', 'wait'),
        ]
        ordinary, _ = self.splice_kernel(90, body, sites, register_count=48, probe_schedule='immediate')
        words, report = self.splice_kernel(90, body, sites, register_count=48, probe_schedule='packed')
        # 3 immediate probes = 21 insns; packed = 1 shared boundary + 1 packed pair = 9 insns (12 fewer insns!)
        self.assertEqual(len(ordinary) - len(words), 12)
        enc = report['record_encoding']
        self.assertEqual(enc['version'], 1)
        self.assertEqual(enc['kind'], 'tag32_pairs')
        self.assertEqual(enc['pairs'], [[1, 3]])
        self.assertEqual(enc['shared_boundaries'], [{'physical_site_id': 1, 'logical_site_ids': [1, 2]}])
        sched = report['probe_schedule']
        self.assertEqual(sched['requested'], 'packed')
        self.assertTrue(sched['uniform_64bit_stores'])
        self.assertEqual(len(sched['pairs']), 1)
        pair = sched['pairs'][0]
        self.assertEqual(pair['site_ids'], [1, 3])
        self.assertEqual(pair['store_pcs'][0], pair['store_pcs'][1])
        self.assertLess(pair['clock_pcs'][0], pair['clock_pcs'][1])
        self.assertLess(pair['clock_pcs'][1], pair['store_pcs'][0])

        # Also verify compact 2-UR/0-UP stop mode packs cleanly (20 -> 12 insns for pair, +7 saved from shared = 15 fewer!)
        cmp_imm, _ = self.splice_kernel(90, body, sites, register_count=48, probe_schedule='immediate', force_compact=True)
        cmp_pck, cmp_rep = self.splice_kernel(90, body, sites, register_count=48, probe_schedule='packed', force_compact=True)
        self.assertEqual(cmp_rep['slab_mode'], 'compact')
        self.assertEqual(cmp_rep['record_encoding']['pairs'], [[1, 3]])
        self.assertEqual(len(cmp_imm) - len(cmp_pck), 18)

    def test_wgmma_pair_rejected_without_backward_witness(self) -> None:
        ctrl = Control(stall=1)
        body = [
            ('NOP', ctrl.apply(0)),
            ('WARPGROUP.DEPBAR.LE gsb0, 0x0', ctrl.apply(1)),
            ('FFMA R2, R4, R6, R2', ctrl.apply(2)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [
            StandaloneSite(0x10, 'w_s', 'start', 'w'),
            StandaloneSite(0x20, 'w_e', 'end', 'w'),
        ]
        _, report = self.splice_kernel(90, body, sites, probe_schedule='packed')
        self.assertEqual(report['probe_schedule']['pairs'], [])
        self.assertNotIn('record_encoding', report)
        self.assertIn('witness', report['probe_schedule']['fallback'][1])

    def test_uniform64_fallback_single_lacks_even_pair_demotes_pairs_keeps_shared(self) -> None:
        # Mirror FlashMLA 0x11440 end-to-end: usable cap=36 (R0..R35); HGMMA holds R0..R31 while R32/R34 are live
        # across 0x40, leaving only odd registers R33 and R35 (no even GPR pair) at fallback single 0x40!
        ctrl = Control(stall=1)
        body = [
            ('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], gdesc[UR6], R0, gsb0', ctrl.apply(0)),
            ('WARPGROUP.DEPBAR.LE gsb0, 0x1', ctrl.apply(1)),
            ('FADD R32, RZ, RZ', ctrl.apply(2)),
            ('FADD R34, RZ, RZ', ctrl.apply(3)),
            ('NOP', ctrl.apply(4)),
            ('FADD R32, R32, R34', ctrl.apply(5)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [
            StandaloneSite(0x10, 'w_s', 'start', 'w'),
            StandaloneSite(0x20, 'w_e', 'end', 'w'),
            StandaloneSite(0x40, 'm1', 'mark', 'm1'),
            StandaloneSite(0x40, 'm2', 'mark', 'm2'),
        ]
        _, report = self.splice_kernel(90, body, sites, register_count=38, probe_schedule='packed')
        sched = report['probe_schedule']
        self.assertEqual(sched['pairs'], [])
        self.assertFalse(sched['uniform_64bit_stores'])
        self.assertEqual(len(sched['shared_boundaries']), 1)
        self.assertEqual(sched['shared_boundaries'][0]['logical_site_ids'], [3, 4])
        self.assertIn('lacks even GPR pair', sched['fallback'][1])
        self.assertEqual(report['record_encoding']['pairs'], [])
        self.assertEqual(report['record_encoding']['shared_boundaries'],
                         [{'physical_site_id': 3, 'logical_site_ids': [3, 4]}])

    def test_profitability_gate_demotes_when_fallback_singles_exceed_pair_savings(self) -> None:
        # 1 packed pair + 6 isolated fallback singles (separated by NOPs so they cannot pair):
        # - Standard stop: 1*5 = 5 < 6 -> demotes pairs cleanly (zero net instruction bloat)
        # - Compact stop:  1*8 = 8 >= 6 -> keeps packed pair (net -2 insns + 1 fewer STG)
        ctrl = Control(stall=1)
        body = [
            ('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], gdesc[UR6], R0, gsb0', ctrl.apply(0)),
            ('WARPGROUP.DEPBAR.LE gsb0, 0x0', ctrl.apply(1)),
            ('NOP', ctrl.apply(2)),
            *[('NOP', ctrl.apply(3 + i)) for i in range(12)],
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [
            StandaloneSite(0x10, 'w_s', 'start', 'w'),
            StandaloneSite(0x20, 'w_e', 'end', 'w'),
            *[StandaloneSite(0x40 + 0x20 * i, f'm{i}', 'mark', f'm{i}') for i in range(6)],
        ]
        imm_std, _ = self.splice_kernel(90, body, sites, register_count=48, probe_schedule='immediate')
        pck_std, rep_std = self.splice_kernel(90, body, sites, register_count=48, probe_schedule='packed')
        self.assertEqual(rep_std['probe_schedule']['pairs'], [])
        self.assertFalse(rep_std['probe_schedule']['uniform_64bit_stores'])
        self.assertIn('exceeds', rep_std['probe_schedule']['fallback'][1])
        self.assertEqual(len(pck_std), len(imm_std))

        imm_cmp, _ = self.splice_kernel(90, body, sites, register_count=48, probe_schedule='immediate', force_compact=True)
        pck_cmp, rep_cmp = self.splice_kernel(90, body, sites, register_count=48, probe_schedule='packed', force_compact=True)
        self.assertEqual(len(rep_cmp['probe_schedule']['pairs']), 1)
        self.assertTrue(rep_cmp['probe_schedule']['uniform_64bit_stores'])
        self.assertLess(len(pck_cmp), len(imm_cmp))


class Tag32PairsDecoderTests(unittest.TestCase):
    def _base_report(self, capacity: int, *, pairs: list[list[int]] = (), shared: list[dict[str, object]] = ()) -> dict[str, object]:
        return {
            'backend': 'standalone_sm_clock',
            'kernel': 'demo',
            'warp_header_bytes': 32,
            'warp_record_bytes': 8,
            'capacity_per_warp': capacity,
            'overflow_mode': 'stop',
            'warp_slab_bytes': 32 + (capacity + 1) * 8,
            'sites': [
                {'site_id': 1, 'name': 'wait', 'phase': 'start', 'has_payload': False},
                {'site_id': 2, 'name': 'wait', 'phase': 'end', 'has_payload': False},
                {'site_id': 3, 'name': 'other', 'phase': 'mark', 'has_payload': False},
                {'site_id': 4, 'name': 'next', 'phase': 'start', 'has_payload': False},
            ],
            'record_encoding': {
                'version': 1,
                'kind': 'tag32_pairs',
                'pairs': list(pairs),
                'shared_boundaries': list(shared),
            },
            'probe_schedule': {
                'version': 1, 'requested': 'packed', 'pairs': [{} for _ in pairs],
                'shared_boundaries': list(shared), 'fallback': {},
            },
        }

    def test_capacity_one_matrix_and_clock_wrap(self) -> None:
        # Matrix: single, pair, pair+overflow, single+overflow, shared boundary, clock wrap across pair.
        cases = [
            ('single', [(_tag(120, 3), 0)], (0, 0), 1, False, 0),
            ('pair', [(_tag(120, 1), _tag(180, 2))], (0, 0), 2, False, 1),
            ('pair_overflow', [(_tag(120, 1), _tag(180, 2))], (_tag(200, 3), _tag(210, 2)), 2, True, 1),
            ('single_overflow', [(_tag(120, 3), 0)], (_tag(200, 1), _tag(210, 2)), 1, True, 0),
        ]
        for name, slots, sink, exp_events, exp_ovf, exp_ranges in cases:
            with self.subTest(case=name):
                rep = self._base_report(1, pairs=[[1, 2]])
                raw = _build_slab(1, slots, sink=sink)
                scan = StandaloneScan(raw, rep, (1, 1, 1), (32, 1, 1))
                w = next(scan.warps(include_events=True))
                self.assertEqual(w.event_count, exp_events)
                self.assertEqual(w.overflow, exp_ovf)
                self.assertEqual(len(w.ranges), exp_ranges)
                summary = collect_trace(scan)
                self.assertEqual(summary['total_events'], exp_events)
                self.assertEqual(summary['overflow_warps'], int(exp_ovf))
                self.assertIn('packed pairs 1', describe_probe_schedule(rep) or '')

        # Shared boundary (2 -> [2, 4]) inside a packed pair (1, 2) => 3 logical events in 1 physical slot!
        rep_shared = self._base_report(
            1, pairs=[[1, 2]], shared=[{'physical_site_id': 2, 'logical_site_ids': [2, 4]}],
        )
        raw_shared = _build_slab(1, [(_tag(120, 1), _tag(180, 2))])
        w_sh = next(StandaloneScan(raw_shared, rep_shared, (1, 1, 1), (32, 1, 1)).warps(include_events=True))
        self.assertEqual(w_sh.event_count, 3)
        self.assertEqual([e.site_id for e in w_sh.events], [1, 2, 4])
        self.assertFalse(w_sh.overflow)
        self.assertEqual(len(w_sh.ranges), 1)
        self.assertEqual(w_sh.ranges[0].cycles, 60)

        # 26-bit clock wrap across a packed pair
        rep_wrap = self._base_report(1, pairs=[[1, 2]])
        c_start = (1 << 26) - 10
        c_end = 15
        raw_wrap = _build_slab(1, [(_tag(c_start, 1), _tag(c_end, 2))],
                               entry_clk=c_start - 5, exit_clk=c_start + 50)
        w_wrap = next(StandaloneScan(raw_wrap, rep_wrap, (1, 1, 1), (32, 1, 1)).warps())
        self.assertEqual(len(w_wrap.ranges), 1)
        self.assertEqual(w_wrap.ranges[0].cycles, 25)

    def test_malformed_packed_records_and_mixed_payloads_rejected(self) -> None:
        # Incomplete pair (w1 == 0)
        rep = self._base_report(1, pairs=[[1, 2]])
        raw_inc = _build_slab(1, [(_tag(120, 1), 0)])
        with self.assertRaisesRegex(ValueError, 'Incomplete packed pair'):
            list(StandaloneScan(raw_inc, rep, (1, 1, 1), (32, 1, 1)).warps())

        # Unexpected partner ID
        raw_bad = _build_slab(1, [(_tag(120, 1), _tag(150, 3))])
        with self.assertRaisesRegex(ValueError, 'Unexpected packed pair'):
            list(StandaloneScan(raw_bad, rep, (1, 1, 1), (32, 1, 1)).warps())

        # Non-zero word1 on single event
        raw_extra = _build_slab(1, [(_tag(120, 3), _tag(150, 2))])
        with self.assertRaisesRegex(ValueError, 'Unexpected non-zero second word'):
            list(StandaloneScan(raw_extra, rep, (1, 1, 1), (32, 1, 1)).warps())

        # Mixed payload site rejected
        rep_payload = self._base_report(1, pairs=[[1, 2]])
        rep_payload['sites'][2]['has_payload'] = True  # type: ignore[index]
        with self.assertRaisesRegex(ValueError, 'tag32_pairs rejects site'):
            StandaloneScan(_build_slab(1, []), rep_payload, (1, 1, 1), (32, 1, 1))
