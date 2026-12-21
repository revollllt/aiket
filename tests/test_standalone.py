"""CPU unit tests for standalone SM90 and SM120 encoders, binary decoding, and SM-clock calibration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from typing import cast

from aiket.decode import decode_standalone_buffer
from aiket.flow import control_flow, register_definitions
from aiket.operands import decode_register_instruction
from aiket.elf import Cubin, NvAttribute, Section, encode_attributes
from aiket.isa import (
    Control, Instruction, branch_target, brx_base, call_rel_target, decode_predicate_instruction, encode_nop,
    relocate_branch, relocate_brx, relocate_call_rel, relocate_mov_imm32, relocate_ret_rel, ret_rel_base,
)
from aiket.isa.emit import (
    SR_CTAID_X,
    SR_CTAID_Y,
    SR_CTAID_Z,
    SR_TID_X,
    SR_TID_Y,
    SR_TID_Z,
    SR_VIRTUALSMID,
    SR_VIRTID,
    encode_bra,
    encode_cs2r_clock32,
    encode_cs2r_globaltimer64,
    encode_elect,
    encode_exit,
    encode_imad_ru,
    encode_isetp_pred_from_gpr,
    encode_lea_imm,
    encode_lea_rr,
    encode_lop3_and_imm,
    encode_mov_r_ur,
    encode_r2ur,
    encode_s2r,
    encode_sel_save_pred,
    encode_shf_r_u32_hi,
    encode_stg_ur,
    encode_uiadd3_64_imm,
    encode_uiadd3_sub_ur,
    encode_uimad_wide_u32_imm,
    encode_uisetp_ge_u32_imm,
    encode_uldc_u32,
    encode_uldc_u64,
)
from aiket.standalone import (
    _build_init_words, _unbarriered_async_reads, C0_DIM_OFFSETS, SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES,
    StandaloneSite, optimize_standalone, splice_standalone_sm_clock,
)


class StandaloneTests(unittest.TestCase):
    def test_local_register_links_stop_at_conditional_writes_and_control_flow(self) -> None:
        body = ['MOV R1, R0', 'FADD R2, R1, R1', '@P0 MOV R1, R3', 'FADD R4, R1, R2',
                'NOP', 'FADD R5, R2, R4', 'EXIT']
        rows = [decode_register_instruction(16 * i, 0, asm) for i, asm in enumerate(body)]
        cfg = control_flow(rows)
        cfg[48].add(80)
        self.assertEqual(register_definitions(rows, cfg), {16: {'R1': 0}, 48: {'R2': 16}})

    def splice_kernel(
        self, arch: int, body: list[tuple[str, int]], sites: list[StandaloneSite], *,
        attributes: tuple[NvAttribute, ...] = (), register_count: int = 10, overflow_mode: str = 'stop', window_shift: int = 0,
        native_listing: str | None = None, capacity: int = 64, site_plan: dict[str, object] | None = None,
        probe_schedule: str = 'immediate',
    ) -> tuple[list[int], dict[str, object]]:
        """Splice a small ELF with real parameter metadata and reparse its emitted text."""
        names = b'\0.strtab\0.symtab\0.text.k\0.nv.info.k\0.nv.constant0.k\0.nv.info\0k\0'
        text = b''.join(word.to_bytes(16, 'little') for _, word in body)
        param_base = 0x380 if arch == 120 else 0x210
        info = encode_attributes([
            NvAttribute(4, 0x17, struct.pack('<IHHI', 0, 0, 0, 0x21F000)),
            NvAttribute(4, 0x0A, struct.pack('<IHH', 2, param_base, 8)),
            NvAttribute(3, 0x19, 8), *attributes,
        ])
        symbols = (bytes(24) + struct.pack('<IBBHQQ', names.rindex(b'k\0'), 0x12, 0, 3, 0, len(text))
                   + struct.pack('<IBBHQQ', 0, 3, 0, 5, 0, param_base + 8))
        sections = [
            Section(names.index(name.encode() + b'\0'), kind, 0, 0, 0, len(content), link, 0,
                    alignment, entry_size, content, name)
            for name, kind, content, link, alignment, entry_size in [
                ('', 0, b'', 0, 1, 0), ('.strtab', 3, names, 0, 1, 0), ('.symtab', 2, symbols, 1, 8, 24),
                ('.text.k', 1, text, 2, 16, 0), ('.nv.info.k', 0x70000000, info, 0, 4, 0),
                ('.nv.constant0.k', 1, bytes(param_base + 8), 0, 8, 0),
                ('.nv.info', 0x70000000, encode_attributes([
                    NvAttribute(4, 0x2F, struct.pack('<II', 1, register_count)),
                ]), 0, 4, 0),
            ]
        ]
        header = struct.pack('<16sHHIQQQIHHHHHH', b'\x7fELF\x02\x01\x01\x33\x07', 2, 190, 1, 0, 0, 0,
                             arch, 64, 0, 0, 64, len(sections), 1)
        image = Cubin(header, 'k', sections, 3, 4, 5, 2, 1, arch, register_count, param_base, 8, 0, changed=True)
        listing = '.text.k:\n' + '\n'.join(f'/*{16 * i:04x}*/ {asm} ;' for i, (asm, _) in enumerate(body))
        original = Cubin.parse(image.to_bytes(), 'k')
        candidate, report = splice_standalone_sm_clock(
            original, listing if native_listing is None else native_listing, sites,
            window_shift=window_shift, overflow_mode=overflow_mode, native_effects=native_listing is not None,
            capacity=capacity, site_plan=site_plan, probe_schedule=probe_schedule,
        )
        self.assertEqual(report['original_cubin_sha256'], hashlib.sha256(original.original).hexdigest())
        emitted = Cubin.parse(candidate, 'k')
        self.assertEqual(emitted.register_count, register_count)
        if window_shift == 0:
            self.assertEqual(report['window_shifted_sites'], 0)
        else:
            pass
        return [int.from_bytes(emitted.text[i:i + 16], 'little') for i in range(0, len(emitted.text), 16)], report

    def test_deferred_samples_survive_the_original_arithmetic(self) -> None:
        ctrl = Control(stall=1)
        math = [('FADD R0, R1, R2', ctrl.apply(0)), ('FFMA R4, R1, R0, R2', ctrl.apply(1))]
        body = [*math, ('EXIT', encode_exit(7, False, ctrl))]
        sites = [StandaloneSite(32, 'end'), StandaloneSite(0, 'begin')]
        ordinary, _ = self.splice_kernel(90, body, sites)
        words, report = self.splice_kernel(90, body, sites, probe_schedule='deferred')
        self.assertEqual(len(words), len(ordinary))
        pair, = report['probe_schedule']['pairs']
        self.assertEqual(pair['site_ids'], [2, 1])
        begin, end = (pc // 16 for pc in pair['clock_pcs'])
        self.assertEqual(words[begin + 1:end - 1], [w for _, w in math])
        self.assertEqual(begin, report['init_instruction_count'] + 1)
        for pc, site in zip(pair['clock_pcs'], reversed(report['sites']), strict=True):
            self.assertNotIn(site['scratch_gpr'], (0, 1, 2, 4))
            self.assertEqual(words[pc // 16], encode_cs2r_clock32(site['scratch_gpr'], Control(stall=6, yield_flag=False)))
        self.assertEqual(len({s['scratch_gpr'] for s in report['sites']}), 2)
        self.assertEqual(len({s['guard_predicate'] for s in report['sites']}), 2)
        self.assertGreater(pair['store_pcs'][0], pair['clock_pcs'][1])
        self.assertLess(*pair['store_pcs'])
        interleaved, schedule = self.splice_kernel(90, body, sites, probe_schedule='interleaved')
        self.assertEqual(schedule['probe_schedule']['pairs'], [pair])
        first_store, second_store = (pc // 16 for pc in pair['store_pcs'])
        # Only B's tag moves. A's retire and cursor advance still precede B's offset.
        expected = words.copy()
        expected.insert(first_store + 1, expected.pop(first_store + 3))
        self.assertEqual(interleaved, expected)
        self.assertEqual(interleaved[first_store + 1], encode_lea_imm(
            report['sites'][0]['scratch_gpr'], report['sites'][0]['scratch_gpr'], 1, SITE_ID_BITS,
            Control(stall=1, yield_flag=False)))
        for store, wait in ((first_store, first_store + 2), (second_store, second_store + 1)):
            slot = Control.from_word(interleaved[store]).read_barrier
            self.assertEqual(Control.from_word(interleaved[wait]).wait_mask, 1 << slot)

    def test_hgmma_clocks_survive_both_accumulators_until_the_commit(self) -> None:
        ctrl = Control(stall=2)
        body = [
            ('WARPGROUP.ARRIVE', ctrl.apply(0)),
            ('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], RZ, !UPT', ctrl.apply(1)),
            ('NOP', encode_nop(ctrl)),
            ('HGMMA.64x64x16.F32.BF16 R32, gdesc[UR4], RZ, !UPT, gsb0', ctrl.apply(2)),
            ('WARPGROUP.DEPBAR.LE gsb0, 0x0', ctrl.apply(3)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [StandaloneSite(16, 'first'), StandaloneSite(64, 'commit')]
        for schedule in ('deferred', 'interleaved'):
            words, report = self.splice_kernel(90, body, sites, register_count=68, probe_schedule=schedule)
            pair, = report['probe_schedule']['pairs']
            first, second = [pc // 16 for pc in pair['clock_pcs']]
            self.assertEqual(words[first + 1:second - 1], [word for _, word in body[1:4]])
            self.assertEqual([site['scratch_gpr'] for site in report['sites']], [64, 65])
            self.assertEqual(len({site['guard_predicate'] for site in report['sites']}), 2)
            self.assertTrue(16 * second < min(pair['store_pcs']) < max(pair['store_pcs']))
            self.assertEqual(words[second + 11], body[4][1])
        _, rejected = self.splice_kernel(90, body, sites, register_count=67, probe_schedule='deferred')
        self.assertIn('scratch', rejected['probe_schedule']['fallback'][1])

    def test_two_pre_hgmma_clocks_write_after_the_last_instruction_without_a_new_site(self) -> None:
        ctrl = Control(stall=2)
        body = [
            ('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], RZ, !UPT', ctrl.apply(1)),
            ('HGMMA.64x64x16.F32.BF16 R32, gdesc[UR4], RZ, !UPT, gsb0', ctrl.apply(2)),
            ('WARPGROUP.DEPBAR.LE gsb0, 0x0', Control(stall=2, wait_mask=1).apply(3)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [StandaloneSite(0, 'first'), StandaloneSite(16, 'last'), StandaloneSite(48, 'return')]
        for schedule in ('deferred', 'interleaved'):
            words, report = self.splice_kernel(90, body, sites, register_count=68, probe_schedule=schedule)
            pair, = report['probe_schedule']['pairs']
            self.assertEqual(pair['site_ids'], [1, 2])
            self.assertEqual([s['original_pc'] for s in report['sites']], [0, 16, 48])
            first, last = (pc // 16 for pc in pair['clock_pcs'])
            self.assertEqual(last, first + 3)
            self.assertEqual([words[first + 1], words[last + 1], words[last + 12]], [w for _, w in body[:3]])
            for pc, site in zip(pair['store_pcs'], report['sites'][:2], strict=True):
                self.assertTrue(last + 1 < pc // 16 < last + 12)
                self.assertGreaterEqual(site['scratch_gpr'], 64)
                self.assertEqual(site['scoreboard_slot'], 1)
                self.assertEqual(words[pc // 16], encode_stg_ur(
                    site['scratch_gpr'], report['ur_cursor_pair'][0], 0, site['guard_predicate'], 32,
                    Control(stall=4, yield_flag=False, read_barrier=1)))

    def test_hgmma_writeback_skips_an_interior_observation(self) -> None:
        ctrl = Control(stall=2)
        mma = 'HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], R0'
        sites = [StandaloneSite(0, 'first'), StandaloneSite(16, 'second'), StandaloneSite(32, 'commit')]
        for suffix in ('', ', gsb0'):
            body = [(mma + suffix, ctrl.apply(1)), (mma + ', gsb0', ctrl.apply(2)),
                    ('WARPGROUP.DEPBAR.LE gsb0, 0x0', ctrl.apply(3)), ('EXIT', encode_exit(7, False, ctrl))]
            words, report = self.splice_kernel(90, body, sites, register_count=48, probe_schedule='deferred')
            pair, = report['probe_schedule']['pairs']
            self.assertEqual(pair['site_ids'], [2, 3])
            self.assertEqual(words[pair['clock_pcs'][0] // 16 + 1], body[1][1])
            self.assertIn(1, report['probe_schedule']['fallback'])

    def test_hgmma_pair_respects_partial_wait_and_live_predicate(self) -> None:
        ctrl = Control(stall=2)
        body = [
            ('WARPGROUP.ARRIVE', ctrl.apply(0)),
            ('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], RZ, !UPT, gsb0', ctrl.apply(1)),
            ('WARPGROUP.DEPBAR.LE gsb0, 0x1', ctrl.apply(2)),
            ('HGMMA.64x64x16.F32.BF16 R32, gdesc[UR4], RZ, !UPT, gsb0', ctrl.apply(3)),
            ('WARPGROUP.DEPBAR.LE gsb0, 0x0', ctrl.apply(4)),
            ('@P0 MOV R66, RZ', ctrl.apply(5)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [StandaloneSite(48, 'last'), StandaloneSite(64, 'drain')]
        _, report = self.splice_kernel(90, body, sites, register_count=72, probe_schedule='deferred')
        self.assertEqual(report['probe_schedule']['pairs'][0]['site_ids'], [1, 2])
        self.assertEqual([s['scratch_gpr'] for s in report['sites']], [64, 65])
        self.assertEqual([s['guard_predicate'] for s in report['sites']], [1, 2])

    def test_hgmma_commit_with_padding_is_not_a_writeback_gap(self) -> None:
        ctrl = Control(stall=2)
        mma = 'HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], R0, gsb0'
        body = [(mma, ctrl.apply(1)), ('NOP', encode_nop(ctrl)), ('FADD R32, R32, R33', ctrl.apply(2)),
                (mma, ctrl.apply(3)), ('WARPGROUP.DEPBAR.LE gsb0, 0x0', ctrl.apply(4)),
                ('EXIT', encode_exit(7, False, ctrl))]
        first = StandaloneSite(0, 'first')
        _, skipped = self.splice_kernel(90, body, [first, StandaloneSite(16, 'commit1')],
                                        register_count=48, probe_schedule='deferred')
        self.assertIn('another MMA', skipped['probe_schedule']['fallback'][1])
        words, report = self.splice_kernel(90, body, [first, StandaloneSite(64, 'commit2')],
                                           register_count=48, probe_schedule='deferred')
        pair, = report['probe_schedule']['pairs']
        start, end = [pc // 16 for pc in pair['clock_pcs']]
        self.assertEqual(words[start + 1:end - 1], [op for _, op in body[:4]])
        self.assertTrue(all(s['scratch_gpr'] >= 34 for s in report['sites']))

    def test_unsupported_hgmma_spans_keep_immediate_records(self) -> None:
        ctrl = Control(stall=2)
        mma = 'HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], R0, gsb0'
        wait = 'WARPGROUP.DEPBAR.LE gsb0, 0x0'
        for sequence in [
            ['@P0 ' + mma], [mma.replace('gdesc', 'R32, gdesc')], [mma.removesuffix(', gsb0')],
            [mma.replace('.BF16', '')], [mma, 'WARPGROUP.DEPBAR.LE gsb0, 0x1', mma],
            [mma.removesuffix(', gsb0'), 'LDS R40, [R42]', mma],
        ]:
            body = [(op, ctrl.apply(i)) for i, op in enumerate([*sequence, wait])]
            body.append(('EXIT', encode_exit(7, False, ctrl)))
            sites = [StandaloneSite(0, 'begin'), StandaloneSite(len(sequence) * 16, 'end')]
            ordinary, _ = self.splice_kernel(90, body, sites, register_count=64)
            deferred, report = self.splice_kernel(90, body, sites, register_count=64, probe_schedule='deferred')
            self.assertEqual(report['probe_schedule']['pairs'], [], sequence)
            self.assertEqual(deferred, ordinary)

    def test_deferred_fallback_keeps_the_immediate_binary(self) -> None:
        ctrl = Control(stall=1)
        add = ('FADD R0, R1, R2', ctrl.apply(0))
        mma = ('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], R0, gsb0', ctrl.apply(1))
        end = ('EXIT', encode_exit(7, False, ctrl))
        sites = [StandaloneSite(16, 'a'), StandaloneSite(32, 'b')]
        for body, options in [
            ([('@P0 BRA 0x20', encode_bra(0, False, 0, 32, ctrl)), add, end], {}),
            # A branch to the unmarked writeback PC would store two unsampled clocks.
            ([('@P0 BRA 0x30', encode_bra(0, False, 0, 48, ctrl)), mma, mma,
              ('WARPGROUP.DEPBAR.LE gsb0, 0x0', ctrl.apply(2)), end], {'register_count': 48}),
            ([add, ('@P0 FADD R0, R1, R2', ctrl.apply(0)), end], {}),
            ([add, ('BAR.SYNC.DEFER_BLOCKING 0x0', ctrl.apply(0)), end], {}),
            ([add, add, end], {'overflow_mode': 'ring'}),
        ]:
            expected, _ = self.splice_kernel(90, body, sites, **options)
            actual, meta = self.splice_kernel(90, body, sites, probe_schedule='deferred', **options)
            self.assertEqual(actual, expected)
            self.assertEqual(meta['probe_schedule']['pairs'], [])
            self.assertTrue(meta['probe_schedule']['fallback'][1])

    def test_pair_requires_resources_across_the_whole_span(self) -> None:
        ctrl = Control(stall=1)
        end = ('EXIT', encode_exit(7, False, ctrl))
        sites = [StandaloneSite(0, 'first'), StandaloneSite(48, 'second')]
        # Each endpoint has room, but the interval touches R0:R3.
        body = [('FADD R0, R1, R1', ctrl.apply(0)), ('FADD R2, R0, R0', ctrl.apply(0)),
                ('FADD R3, R2, R2', ctrl.apply(0)), end]
        _, meta = self.splice_kernel(90, body, sites, register_count=7, probe_schedule='interleaved')
        self.assertIn('scratch', meta['probe_schedule']['fallback'][1])
        producers = [(f'MUFU.EX2 R{i}, R6', Control(write_barrier=i).apply(0)) for i in range(6)]
        _, meta = self.splice_kernel(90, [*producers, end], [sites[0], StandaloneSite(96, 'last')],
                                     register_count=14, probe_schedule='deferred')
        self.assertIn('barrier', meta['probe_schedule']['fallback'][1])
        self.assertTrue(meta['sites'][1]['reclaimed_scoreboard'])

    def test_schedule_skips_ineligible_sites_and_whole_plan_payload(self) -> None:
        ctrl = Control(stall=1)
        body = [('NOP', encode_nop(ctrl)), ('FADD R1, R2, R3', ctrl.apply(0)),
                ('EXIT', encode_exit(7, False, ctrl))]
        sites = [StandaloneSite(0, 'outer'), StandaloneSite(16, 'begin'), StandaloneSite(32, 'end')]
        _, meta = self.splice_kernel(90, body, sites, probe_schedule='deferred')
        self.assertEqual(meta['probe_schedule']['pairs'][0]['site_ids'], [2, 3])
        for arch, plan in [(120, sites), (90, [StandaloneSite(0, 'outer', payload_ur=3), *sites[1:]])]:
            ordinary, _ = self.splice_kernel(arch, body, plan)
            actual, meta = self.splice_kernel(arch, body, plan, probe_schedule='interleaved')
            self.assertEqual(ordinary, actual)
            self.assertFalse(meta['probe_schedule']['pairs'])

    def test_adjacent_boundaries_keep_event_order_and_relocated_pcs(self) -> None:
        ctrl = Control(stall=1)
        body = [('FADD R1, R2, R3', ctrl.apply(0)), ('EXIT', encode_exit(7, False, ctrl))]
        sites = [StandaloneSite(0, 'outer'), StandaloneSite(16, 'end'),
                 StandaloneSite(0, 'begin'), StandaloneSite(16, 'after')]
        words, meta = self.splice_kernel(90, body, sites, probe_schedule='interleaved')
        pair, = meta['probe_schedule']['pairs']
        self.assertEqual(pair['site_ids'], [3, 2])
        self.assertEqual(pair['clock_pcs'][0] // 16, meta['init_instruction_count'] + 7 + 1)
        self.assertEqual([site['probe_instruction_count'] for site in meta['sites']], [7, 12, 2, 7])
        for sid, pc in zip(pair['site_ids'], pair['store_pcs'], strict=True):
            site = meta['sites'][sid - 1]
            self.assertEqual(words[pc // 16], encode_stg_ur(
                site['scratch_gpr'], meta['ur_cursor_pair'][0], 0, site['guard_predicate'], 32,
                Control(stall=4, yield_flag=False, read_barrier=site['scoreboard_slot'])))

    def test_unreachable_allocation_path_rejects_manual_and_drops_auto_pair(self) -> None:
        from aiket.auto_sites import discover_auto_sites_from_listing

        control = Control()
        nop = encode_nop(control)
        body = [('USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xa0', nop),
                ('PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0', nop),
                ('@!P0 BRA 0x0', encode_bra(0, True, 32, 0, control)),
                ('@P0 BRA 0x60', encode_bra(0, False, 48, 96, control)),
                ('MUFU.EX2 R0, R1', nop), ('NOP', nop),
                ('EXIT', encode_exit(7, False, control))]
        with self.assertRaisesRegex(ValueError, '0x40.*unreachable.*register-budget'):
            self.splice_kernel(90, body, [StandaloneSite(64, 'probe')], register_count=128)
        for with_work in (False, True):
            if with_work:
                body.insert(-1, ('LDG.E R4, desc[UR2][R2.64]', nop))
            listing = '.text.k:\n' + '\n'.join(f'/*{i*16:04x}*/ {asm} ;' for i, (asm, _) in enumerate(body))
            text = b''.join(word.to_bytes(16, 'little') for _, word in body)
            plan = discover_auto_sites_from_listing(listing, 'k', text)
            sites = [StandaloneSite(s['original_pc'], s['meaning'], s['name'], s['phase']) for s in plan['sites']]
            _, report = self.splice_kernel(90, body, sites, site_plan=plan, register_count=128)
            self.assertIn('unreachable', report['warnings'][0])
            self.assertEqual([s['site_id'] for s in report['sites']], [1, 2] if with_work else [])
            self.assertEqual([a['name'] for a in report['range_audits']], ['body_mem_0'] if with_work else [])
            if with_work:
                self.assertEqual(report['sites'][0]['auto_resolution']['family'], 'mem')
            else:
                self.assertEqual(report['warp_slab_bytes'], WARP_HEADER_BYTES)
                self.assertIn('CTA lifetimes only', report['warnings'][0])

    def test_cta_lifetimes_only_splice_and_views(self) -> None:
        from aiket.__main__ import collect_and_write_outputs
        from aiket.report import export_report
        from aiket.show import format_trace_summary
        from contextlib import redirect_stdout
        from io import StringIO

        body = [('@P0 EXIT', encode_exit(0, False, Control())), ('EXIT', encode_exit(7, False, Control()))]
        for arch, mode in ((90, 'stop'), (120, 'ring')):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as directory:
                emitted, report = self.splice_kernel(arch, body, [], overflow_mode=mode)
                self.assertEqual(report['capacity_per_warp'], 0)
                self.assertEqual(report['warp_slab_bytes'], WARP_HEADER_BYTES)
                self.assertEqual(report['sites'], [])
                self.assertEqual(len(report['exits']), 2)
                self.assertEqual(report['cold_exit_stub_count'], 1)
                self.assertGreater(len(emitted), report['init_instruction_count'])
                slab = cast(int, report['warp_slab_bytes'])
                raw = bytearray(3 * slab)
                for index, (sm, start, end) in enumerate([(2, 1000, 21000), (2, 2000, 22000), (3, 1000, 40001000)]):
                    struct.pack_into('<QIIQII', raw, index * slab, start, start * 2, sm, end, end * 2, 0)
                root = Path(directory)
                (root / 'trace.bin').write_bytes(raw)
                (root / 'patched.json').write_text(json.dumps(report))
                (root / 'launch.json').write_text(json.dumps(dict(grid=[3, 1, 1], block=[32, 1, 1])))
                with redirect_stdout(StringIO()):
                    summary = collect_and_write_outputs(root, emit_pftrace=True)
                self.assertEqual(summary['total_events'], 0)
                for metric in ('active_ctas', 'idle_ctas', 'active_sms', 'active_ctas_per_sm', 'ranges_per_active_cta'):
                    self.assertIsNone(summary['cta_work'][metric])
                self.assertEqual(summary['cta_work']['co_residency_peaks'], {'2': 1, '1': 1})
                self.assertEqual(summary['launch_tail']['peak_active_sms'], 2)
                self.assertEqual(summary['launch_tail']['drain_tail_ns'], 39980000)
                self.assertEqual(summary['fidelity']['status'], 'ok')
                terminal = format_trace_summary(summary)
                self.assertIn('Observed warp lifetimes: 3/3', terminal)
                self.assertEqual(terminal.count('Lifetimes only'), 1)
                self.assertNotIn('point-only', terminal)
                self.assertNotIn('3 idle', terminal)
                self.assertIn(b'warp_lifetime', (root / 'trace.pftrace').read_bytes())
                export_report(root, root / 'trace.html')
                html = (root / 'trace.html').read_text()
                self.assertIn('"sites":{}', html)
                self.assertIn('"exit":40000000', html)
                self.assertIn('"intervals":[]', html)

    def test_plan_distinguishes_unbound_zero_from_literal_zero(self) -> None:
        from dataclasses import replace
        from test_injector_sha256 import identity_fixture

        image = Cubin.parse(identity_fixture(0x47, 'sibling'), 'kernel')
        image.sections[image.text_index] = replace(
            image.sections[image.text_index], data=encode_exit(7, False, Control()).to_bytes(16, 'little'))
        image.changed = True
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, sites = root / 'u.cubin', root / 'sites.json'
            original.write_bytes(image.to_bytes())
            for fields, expected in [({}, False), ({'has_payload': True}, True), ({'payload_addend': 3}, True)]:
                entry = {'original_pc': 0, 'meaning': 'slot', 'payload_addend': 0, **fields}
                sites.write_text(json.dumps({'kernel': 'kernel', 'sites': [entry]}))
                with (self.subTest(fields=fields), patch('aiket.standalone.shutil.which', return_value='nvdisasm'),
                      patch('aiket.standalone.subprocess.run') as run):
                    run.return_value.stdout = '.text.kernel:\n/*0000*/ EXIT ;'
                    report = optimize_standalone(original, sites, root / 'patched.cubin')
                    site, = cast(list[dict[str, object]], report['sites'])
                    self.assertIs(site['has_payload'], expected)

    def test_sm90_warpid_encoders_and_init_packing(self) -> None:
        # Exact bit-level match against observed CUDA 13.1 H100 nvdisasm output.
        s2r_word = encode_s2r(2, SR_VIRTID, Control(stall=1, yield_flag=False))
        self.assertEqual(s2r_word & ((1 << 64) - 1), 0x0000000000027919)
        self.assertEqual((s2r_word >> 64) & 0xFFFFFFFF, 0x00000300)

        lop3_word = encode_lop3_and_imm(2, 2, 0xFF, Control(stall=1, yield_flag=False))
        self.assertEqual(lop3_word & ((1 << 64) - 1), 0x000000FF02027812)
        self.assertEqual((lop3_word >> 64) & 0xFFFFFFFF, 0x078EC0FF)

        lea_word = encode_lea_rr(3, 4, 3, 0x18, Control(stall=1, yield_flag=False))
        self.assertEqual(lea_word & ((1 << 64) - 1), 0x0000000304037211)
        self.assertEqual((lea_word >> 64) & 0xFFFFFFFF, 0x078EC0FF)

        base_init = _build_init_words(0x160, 544, 4, 6, 8, 0, 2, 3, 0, arch=90, pack_entry_warpid=False)
        packed_init = _build_init_words(0x160, 544, 4, 6, 8, 0, 2, 3, 0, arch=90, pack_entry_warpid=True)
        self.assertEqual(len(packed_init), len(base_init) + 3)
        # Verify the 3 inserted instructions reuse R0 (r_gt_pair) and update R3 (r_tmp).
        low64 = [w & ((1 << 64) - 1) for w in packed_init]
        self.assertIn(0x0000000000007919, low64)          # S2R R0, SR_VIRTID
        self.assertIn(0x00007F0000007812, low64)          # LOP3.LUT R0, R0, 0x7F00, RZ, 0xC0, !PT
        self.assertIn(0x0000000300037211, low64)          # LEA R3, R0, R3, 0x8

        # SM120 must fail closed until SR_VIRTID encoding is silicon-verified there.
        with self.assertRaises(ValueError):
            _build_init_words(0x160, 544, 4, 6, 8, 0, 2, 3, 0, arch=120, pack_entry_warpid=True)

    def test_native_warpsync_all_is_fallthrough(self) -> None:
        body = [('WARPSYNC.ALL', encode_nop(Control())), ('EXIT', encode_exit(7, False, Control()))]
        listing = ('\n.section .text.k,\n// | GPR | PRED |\n// | # 0| # 0|\n'
                   '/*0000*/ WARPSYNC.ALL; // |    |    |\n/*0010*/ EXIT; // |    |    |')
        _, report = self.splice_kernel(90, body, [], native_listing=listing)
        self.assertEqual(report['exits'][0]['original_pc'], 16)

    def test_native_record_preserves_predicate_until_masked_bank_read(self) -> None:
        ctrl = Control(stall=1)
        body = [('ISETP.NE.AND P0, PT, R0, RZ, PT', encode_isetp_pred_from_gpr(0, 0, ctrl)),
                ('NOP', encode_nop(ctrl)), ('P2R R1, PR, RZ, 0x1', ctrl.apply(0)),
                ('EXIT', encode_exit(7, False, ctrl))]
        # Native table gives the ISETP definition but omits P2R's implicit P0 read.
        listing = '\n.section .text.k,\n// | GPR | PRED |\n// | # 0 1| # 0|\n'
        annotations = ('|   v  |   ^|', '|      |    |', '|     ^|    |', '|      |    |')
        listing += '\n'.join(f'/*{16*i:04x}*/ {asm}; // {banks}'
                             for i, ((asm, _), banks) in enumerate(zip(body, annotations, strict=True)))
        _, report = self.splice_kernel(90, body, [StandaloneSite(16, 'mark')], native_listing=listing)
        site, = cast(list[dict[str, object]], report['sites'])
        self.assertEqual((site['guard_predicate'], site['preserved_predicate']), (1, None))

    def test_cross_module_digest_requires_covered_constant_banks(self) -> None:
        # Real SM90 LDC.64 R24, c[0x4][RZ] from the CUTLASS BlockForEach kernel.
        load = 0x000e2a0000000a0001000000ff187b82
        exit_word = encode_exit(7, False, Control(stall=1, yield_flag=False))
        for bank, guard, eligible in (('0x4', '', False), ('3', '', False), ('0x0', '', True),
                                      ('0', '', True), ('0x4', '@!PT ', True)):
            with self.subTest(bank=bank, guard=guard):
                word = (load & ~(0x1f << 54)) | (int(bank, 0) << 54)
                body = [(f'{guard}LDC.64 R24, c[{bank}][RZ]', word | (int(bool(guard)) << 15)),
                        ('EXIT', exit_word)]
                _, report = self.splice_kernel(90, body, [StandaloneSite(0, 'mark')], register_count=32)
                self.assertEqual(report['original_kernel_sha256'] is not None, eligible)

    def test_disabled_branch_relocated_and_disabled_exit_has_no_anchor(self) -> None:
        ctrl = Control(stall=1, yield_flag=False)
        body = [('@!PT BRA 0x20', encode_bra(7, True, 0, 32, ctrl)),
                ('@!PT EXIT', encode_exit(7, True, ctrl)), ('@PT EXIT', encode_exit(7, False, ctrl))]
        words, report = self.splice_kernel(90, body, [StandaloneSite(16, 'mark')])
        exits = cast(list[dict[str, object]], report['exits'])
        self.assertEqual([entry['original_pc'] for entry in exits], [32])
        self.assertEqual(report['cold_exit_stub_count'], 0)
        branch_pc = 16 * cast(int, report['init_instruction_count'])
        target = branch_target(words[branch_pc//16], branch_pc)
        dead_exit_pc = words.index(body[1][1]) * 16
        self.assertEqual(target, dead_exit_pc + 16)

    def test_constant_true_branch_skips_unreachable_exit_anchor(self) -> None:
        ctrl = Control(stall=1, yield_flag=False)
        dead_exit = encode_exit(7, False, Control(stall=3, yield_flag=False))
        body = [('@PT BRA 0x20', encode_bra(7, False, 0, 32, ctrl)),
                ('EXIT', dead_exit), ('EXIT', encode_exit(7, False, ctrl))]
        words, report = self.splice_kernel(90, body, [StandaloneSite(32, 'mark')])
        exits = cast(list[dict[str, object]], report['exits'])
        self.assertEqual([entry['original_pc'] for entry in exits], [32])
        self.assertEqual(report['cold_exit_stub_count'], 0)
        branch_index = cast(int, report['init_instruction_count'])
        self.assertEqual(words[branch_index + 1], dead_exit)
        self.assertEqual(branch_target(words[branch_index], branch_index * 16), (branch_index + 2) * 16)

    def test_splice_reports_static_cluster_geometry(self) -> None:
        body = [('EXIT', encode_exit(7, False, Control(stall=1, yield_flag=False)))]
        attrs = (NvAttribute(4, 0x3d, struct.pack('<III', 2, 3, 1)), NvAttribute(1, 0x3e, 0))
        _, report = self.splice_kernel(90, body, [StandaloneSite(0, 'entry')], attributes=attrs)
        self.assertEqual(report['static_cluster'], [2, 3, 1])
        self.assertIs(report['explicit_cluster'], True)
        for invalid in ((NvAttribute(4, 0x3d, bytes(4)),), (NvAttribute(1, 0x3e, 1),), (attrs[0], attrs[0])):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'EIATTR'):
                self.splice_kernel(90, body, [StandaloneSite(0, 'entry')], attributes=invalid)

    def test_sm90_encodings_match_observed_nvcc_words(self) -> None:
        """Verify exact 128-bit bitfields against observed CUDA 13.1 SM90a words."""
        # ULDC UR62, c[0x0][0x10]
        w_uldc = encode_uldc_u32(62, 0x10, Control(stall=1, yield_flag=False))
        self.assertEqual(w_uldc, 0x000FE2000000080000000400003E7AB9)

        # ULDC.64 UR54, c[0x0][0x780]
        w_uldc64 = encode_uldc_u64(54, 0x780, Control(stall=1, yield_flag=False))
        self.assertEqual(w_uldc64, 0x000FE20000000A000001E00000367AB9)

        # S2R R45, SR_VIRTUALSMID
        w_s2r = encode_s2r(45, SR_VIRTUALSMID, Control(stall=1, yield_flag=False, write_barrier=0, read_barrier=1))
        self.assertEqual(w_s2r, 0x000222000000430000000000002D7919)

        # S2R R212, SR_CTAID.Z
        w_ctaidz = encode_s2r(212, SR_CTAID_Z, Control(stall=1, yield_flag=False, write_barrier=0, read_barrier=1))
        self.assertEqual(w_ctaidz, 0x00022200000027000000000000D47919)

        # IMAD R27, R212, UR62, R236 (wait_mask=5)
        w_imad = encode_imad_ru(27, 212, 62, 236, Control(stall=1, yield_flag=False, wait_mask=5))
        self.assertEqual(w_imad, 0x005FE2000F8E02EC0000003ED41B7C24)

        # SHF.R.U32.HI R40, RZ, 0x5, R39 (stall=6, yield=False)
        w_shf = encode_shf_r_u32_hi(40, 39, 5, Control(stall=6, yield_flag=False))
        self.assertEqual(w_shf, 0x000FEC000001162700000005FF287819)

        # R2UR UR56, R40
        w_r2ur = encode_r2ur(56, 40, Control(stall=1, yield_flag=False))
        self.assertEqual(w_r2ur, 0x000FE200000E000000000000283872CA)

        # UIMAD.WIDE.U32 UR2, UR56, 0x240, UR54
        w_uimad = encode_uimad_wide_u32_imm(2, 56, 0x240, 54, Control(stall=1, yield_flag=False))
        self.assertEqual(w_uimad, 0x000FE2000F8E003600000240380278A5)

        # UIADD3.64 UR0, UR2, 0x28, URZ (stall=7, yield=False)
        w_uiadd = encode_uiadd3_64_imm(0, 2, 0x28, Control(stall=7, yield_flag=False))
        self.assertEqual(w_uiadd, 0x000FEE000FFFE03F0000002802007897)

        # ELECT P3, URZ, ~URZ
        w_elect = encode_elect(3, Control(stall=1, yield_flag=False))
        self.assertEqual(w_elect, 0x000FE20008060100000000003F3F782F)

        # CS2R R42, SR_GLOBALTIMERLO (stall=2, yield=False)
        w_gt = encode_cs2r_globaltimer64(42, Control(stall=2, yield_flag=False))
        self.assertEqual(w_gt, 0x000FE4000001520000000000002A7805)

        # CS2R.32 R44, SR_CLOCKLO
        w_clk = encode_cs2r_clock32(44, Control(stall=1, yield_flag=False))
        self.assertEqual(w_clk, 0x000FE2000000500000000000002C7805)

        # LEA R8, R8, 0x15, 0x6
        w_lea = encode_lea_imm(8, 8, 0x15, 6, Control(stall=1, yield_flag=False))
        self.assertEqual(w_lea, 0x000FE200078E30FF0000001508087811)

        # @P3 STG.E.64 [RZ.U32+UR2], R42 (read_barrier=1)
        w_stg64 = encode_stg_ur(42, 2, 0, 3, 64, Control(stall=1, yield_flag=False, read_barrier=1))
        self.assertEqual(w_stg64, 0x0003E20008100B020000002AFF003986)

        # @P4 STG.E [RZ.U32+UR0+0x4], R222 (read_barrier=2)
        w_stg32 = encode_stg_ur(222, 0, 4, 4, 32, Control(stall=1, yield_flag=False, read_barrier=2))
        self.assertEqual(w_stg32, 0x0005E20008100900000004DEFF004986)

        # SEL R11, RZ, 0x1, !P3 (observed @ 0x02a40)
        w_sel = encode_sel_save_pred(11, 3, Control(stall=4, yield_flag=True))
        self.assertEqual(w_sel, 0x000FC8000580000000000001FF0B7807)

        # ISETP.NE.AND P1, PT, R0, RZ, PT (observed @ 0x000a0 with wait_mask=2)
        w_isetp = encode_isetp_pred_from_gpr(1, 0, Control(stall=1, yield_flag=False, wait_mask=2))
        self.assertEqual(w_isetp, 0x002FE20003F25270000000FF0000720C)

        # @P0 EXIT (observed @ 0x00590)
        w_exit = encode_exit(0, False, Control(stall=5, yield_flag=False))
        self.assertEqual(w_exit, 0x000FEA0003800000000000000000094D)

        # @P0 BRA forward by +0x1d0 bytes (target = pc + 0x1e0)
        w_bra = encode_bra(0, False, 0xF40, 0x1120, Control(stall=6, yield_flag=False))
        self.assertEqual(w_bra & 0xFFFF, 0x0947)

    def test_decode_standalone_crossing_ranges_26bit_wrap_and_affine_payload(self) -> None:
        """Verify 26-bit SM clock unwrap, multi-SM calibration, offline affine payload, and crossing ranges."""
        capacity = 16
        slab_bytes = WARP_HEADER_BYTES + capacity * WARP_RECORD_BYTES
        report = {
            'kernel': 'test_flashmla',
            'capacity_per_warp': capacity,
            'warp_header_bytes': WARP_HEADER_BYTES,
            'warp_record_bytes': WARP_RECORD_BYTES,
            'warp_slab_bytes': slab_bytes,
            'sites': [
                {'site_id': 1, 'name': 'wg0_softmax', 'phase': 'start', 'payload_register': 223, 'payload_addend': -2},
                {'site_id': 2, 'name': 'wg0_pv', 'phase': 'start', 'payload_register': 223, 'payload_addend': -2},
                {'site_id': 3, 'name': 'wg0_softmax', 'phase': 'end', 'payload_register': 223, 'payload_addend': -2},
                {'site_id': 4, 'name': 'wg0_pv', 'phase': 'end', 'payload_register': 223, 'payload_addend': -2},
            ],
        }
        buf = bytearray(2 * slab_bytes)
        w0_entry_sm = (1 << 26) - 100
        w0_entry_gt = 1_000_000
        w0_exit_sm = w0_entry_sm + 2000
        w0_exit_gt = w0_entry_gt + 1000
        struct.pack_into('<QIIQII', buf, 0, w0_entry_gt, w0_entry_sm, 3, w0_exit_gt, w0_exit_sm, 0)
        raw_events = [
            (1, (w0_entry_sm + 40) & 0x03FFFFFF, 7),
            (2, (w0_entry_sm + 240) & 0x03FFFFFF, 7),
            (3, (w0_entry_sm + 440) & 0x03FFFFFF, 7),
            (4, (w0_entry_sm + 1040) & 0x03FFFFFF, 7),
        ]
        for slot, (sid, sm26, raw_pay) in enumerate(raw_events):
            word0 = ((sm26 << SITE_ID_BITS) | sid) & 0xFFFFFFFF
            struct.pack_into('<II', buf, WARP_HEADER_BYTES + slot * WARP_RECORD_BYTES, word0, raw_pay)

        w1_entry_sm = 50_000_000
        w1_entry_gt = 1_000_000
        w1_exit_sm = w1_entry_sm + 4000
        w1_exit_gt = w1_entry_gt + 2000
        struct.pack_into('<QIIQII', buf, slab_bytes, w1_entry_gt, w1_entry_sm, 7, w1_exit_gt, w1_exit_sm, 0)
        for slot, (sid, sm26, raw_pay) in enumerate([
            (1, (w1_entry_sm + 200) & 0x03FFFFFF, 10),
            (3, (w1_entry_sm + 1000) & 0x03FFFFFF, 10),
        ]):
            word0 = ((sm26 << SITE_ID_BITS) | sid) & 0xFFFFFFFF
            struct.pack_into('<II', buf, slab_bytes + WARP_HEADER_BYTES + slot * WARP_RECORD_BYTES, word0, raw_pay)

        decoded = decode_standalone_buffer(bytes(buf), report, grid=(1, 1, 1), block=(64, 1, 1))
        self.assertEqual(decoded['active_warps'], 2)
        self.assertEqual(decoded['anchored_sms'], 2)
        self.assertEqual(decoded['total_events'], 6)
        self.assertEqual(decoded['total_ranges'], 3)
        self.assertEqual(decoded['unmatched_events'], 0)
        self.assertEqual(decoded['overflow_warps'], 0)
        self.assertAlmostEqual(float(decoded['effective_sm_clock_mhz']), 2000.0, places=2)

        ranges = decoded['ranges']
        assert isinstance(ranges, list)
        w0_sm = next(r for r in ranges if r['warp_index'] == 0 and r['name'] == 'wg0_softmax')
        w0_pv = next(r for r in ranges if r['warp_index'] == 0 and r['name'] == 'wg0_pv')
        w1_sm = next(r for r in ranges if r['warp_index'] == 1 and r['name'] == 'wg0_softmax')
        self.assertEqual((w0_sm['duration_sm_cycles'], w0_sm['duration_ns'], w0_sm['payload']), (400, 200, 5))
        self.assertEqual((w0_pv['duration_sm_cycles'], w0_pv['duration_ns'], w0_pv['payload']), (800, 400, 5))
        self.assertEqual((w1_sm['duration_sm_cycles'], w1_sm['duration_ns'], w1_sm['payload']), (800, 400, 8))
        self.assertEqual(w1_sm['start_ns'] - w0_sm['start_ns'], 80)

    def test_inline_sync_anchor_tracks_multi_wrap_and_dvfs_shift(self) -> None:
        """Verify 2-slot inline sync anchor calibrates DVFS shift + >67M-cycle wrap."""
        capacity = 16
        slab_bytes = WARP_HEADER_BYTES + capacity * WARP_RECORD_BYTES
        report: dict[str, object] = {
            'kernel': 'long_persistent',
            'capacity_per_warp': capacity,
            'warp_slab_bytes': slab_bytes,
            'warp_header_bytes': WARP_HEADER_BYTES,
            'warp_record_bytes': WARP_RECORD_BYTES,
            'sites': [
                {'site_id': 1, 'name': 'phase_a', 'phase': 'start', 'payload_register': None, 'payload_addend': 0},
                {'site_id': 2, 'name': 'phase_a', 'phase': 'end', 'payload_register': None, 'payload_addend': 0},
                {'site_id': 3, 'name': 'loop_sync', 'phase': 'sync', 'payload_register': None, 'payload_addend': 0},
            ],
        }
        buf = bytearray(slab_bytes)
        # Segment 1 (entry -> sync): 2000 MHz (0.5 ns/cyc), spans 40,000,000 cycles = 20,000,000 ns
        # Segment 2 (sync -> exit):  1000 MHz (1.0 ns/cyc), spans 40,000,000 cycles = 40,000,000 ns
        # Total span = 80,000,000 cycles (> 2^26 = 67,108,864 cycles!)
        entry_sm = 10_000_000
        entry_gt = 5_000_000_000
        sync_sm = entry_sm + 40_000_000
        sync_gt = entry_gt + 20_000_000
        exit_sm = sync_sm + 40_000_000
        exit_gt = sync_gt + 40_000_000
        struct.pack_into('<QIIQII', buf, 0, entry_gt, entry_sm, 3, exit_gt, exit_sm, 0)

        def pack_rec(slot: int, sid: int, sm32: int, pay: int = 0) -> None:
            word0 = (((sm32 & 0x03FFFFFF) << SITE_ID_BITS) | sid) & 0xFFFFFFFF
            struct.pack_into('<II', buf, WARP_HEADER_BYTES + slot * WARP_RECORD_BYTES, word0, pay)

        # Range 1 in 2000 MHz regime: 1000 cycles -> 500 ns
        pack_rec(0, 1, entry_sm + 5_000)
        pack_rec(1, 2, entry_sm + 6_000)
        # 2-slot inline sync anchor at slot 2..3
        sync_tag = (((sync_sm & 0x03FFFFFF) << SITE_ID_BITS) | 3) & 0xFFFFFFFF
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 2 * WARP_RECORD_BYTES, sync_tag, sync_gt & 0xFFFFFFFF)
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 3 * WARP_RECORD_BYTES, sync_sm & 0xFFFFFFFF, (sync_gt >> 32) & 0xFFFFFFFF)
        # Range 2 in 1000 MHz regime (after >67M total cycles): 1000 cycles -> 1000 ns
        pack_rec(4, 1, sync_sm + 35_000_000)
        pack_rec(5, 2, sync_sm + 35_001_000)

        decoded = decode_standalone_buffer(bytes(buf), report, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(decoded['inline_sync_anchors'], 1)
        self.assertEqual(decoded['total_ranges'], 2)
        self.assertEqual(decoded['unmatched_events'], 0)
        ranges = decoded['ranges']
        assert isinstance(ranges, list)
        self.assertEqual(ranges[0]['duration_sm_cycles'], 1000)
        self.assertAlmostEqual(ranges[0]['duration_ns'], 500, delta=2)
        self.assertEqual(ranges[1]['duration_sm_cycles'], 1000)
        self.assertAlmostEqual(ranges[1]['duration_ns'], 1000, delta=2)

    def test_negated_bra_encoding(self) -> None:
        bra_neg = encode_bra(0, True, 0x100, 0x200, Control(stall=5, yield_flag=False))
        # Negated P0 sets guard nibble (bits 12..15) to 0x8.
        self.assertEqual((bra_neg >> 12) & 0xF, 0x8)
        bra_pos = encode_bra(0, False, 0x100, 0x200, Control(stall=5, yield_flag=False))
        self.assertEqual((bra_pos >> 12) & 0xF, 0x0)

    def test_usable_gpr_cap_reserves_sm90_tail_registers(self) -> None:
        """SM90 reserves the top two registers of nominal allocation (witnessed on H100)."""
        from aiket.standalone import _pick_free_gprs, _usable_gpr_cap
        self.assertEqual(_usable_gpr_cap(19), 17)
        self.assertEqual(_usable_gpr_cap(240), 238)
        # With R0..R15 unavailable (only R16 free below cap=17), even-pair R16:R17 must be rejected.
        unavailable = {f'R{i}' for i in range(16)}
        with self.assertRaises(ValueError):
            _pick_free_gprs(unavailable, _usable_gpr_cap(19), 2, need_even_pair=True)
        # Bumping static regcount 19 -> 21 opens R16:R17 safely below usable cap 19.
        self.assertEqual(_pick_free_gprs(unavailable, _usable_gpr_cap(21), 2, need_even_pair=True), [16, 17])

    def test_slotless_memory_read_transfers(self) -> None:
        ctrl = Control(stall=1)
        listing = [
            ('@P0 STS.128 [R3], R40', ctrl),
            ('@!PT STS [R1], R2', ctrl),
            ('STG.E desc[UR6][R2.64], R7', Control(read_barrier=2)),
            ('BAR.SYNC.DEFER_BLOCKING 0x0', ctrl),
            ('@P1 MOV R3, RZ', ctrl),
            ('MOV R3, RZ, 0x1', ctrl),  # Masked move is not a full definition.
            ('MUFU.EX2 R3, R4', ctrl),  # Slotless variable-latency result.
            ('FMNMX.FTZ R3, R24, -50000, !PT', Control(wait_mask=2)),
            ('LDGSTS.E.BYPASS.128 [R47], desc[UR14][R32.64], P1', Control(read_barrier=6)),
            ('ATOMS.CAST.SPIN R40, [RZ], RZ, R40', ctrl),
            ('EXIT', ctrl),
        ]
        rows = [decode_register_instruction(16 * i, control.apply(0), text)
                for i, (text, control) in enumerate(listing)]
        pending = _unbarriered_async_reads(rows, control_flow(rows))
        store_regs = {'P0', 'R3', 'R40', 'R41', 'R42', 'R43'}
        self.assertFalse(pending[0])
        for i in range(1, 8):
            self.assertEqual(pending[16 * i], store_regs)
        self.assertEqual(pending[128], store_regs - {'R3'})
        copy_and_store = (store_regs - {'R3'}) | {'R47', 'UR14', 'UR15', 'R32', 'R33', 'P1'}
        self.assertEqual(pending[144], copy_and_store)
        self.assertEqual(pending[160], copy_and_store)  # Atomic reads its own destination again.

    def test_slotless_matrix_load_and_store_sources(self) -> None:
        ctrl = Control(stall=1)
        listing = ('STSM.16.M88.4 [R1], R4', 'LDSM.16.M88.4 R16, [R2]', 'EXIT')
        rows = [decode_register_instruction(16 * i, ctrl.apply(0), text) for i, text in enumerate(listing)]
        pending = _unbarriered_async_reads(rows, control_flow(rows))
        self.assertEqual(pending[32], {'R1', 'R2', 'R4', 'R5', 'R6', 'R7'})

    def test_slotless_read_join_and_entry_backedge(self) -> None:
        ctrl = Control(stall=1)
        body = [('STS [RZ], R0', ctrl.apply(0)),
                ('@P0 BRA 0x30', encode_bra(0, False, 16, 48, ctrl)),
                ('MOV R0, RZ', ctrl.apply(0)), ('NOP', encode_nop(ctrl)),
                ('MOV R0, RZ', ctrl.apply(0)), ('@P1 BRA 0x0', encode_bra(1, False, 80, 0, ctrl)),
                ('EXIT', encode_exit(7, False, ctrl))]
        rows = [decode_register_instruction(i * 16, word, text) for i, (text, word) in enumerate(body)]
        pending = _unbarriered_async_reads(rows, control_flow(rows))
        self.assertEqual(pending[48], {'R0'})
        self.assertFalse(pending[80])
        self.assertFalse(pending[0])
        # Move the store to the backedge. At PC 0 R0 is logically dead (MOV overwrites it).
        body[0], body[4] = body[4], body[0]
        _, report = self.splice_kernel(90, body, [StandaloneSite(0, 'record')])
        self.assertEqual(cast(list[dict[str, object]], report['sites'])[0]['scratch_gpr'], 1)

    def test_late_store_operands_excluded_from_record_sync_and_exit(self) -> None:
        ctrl = Control(stall=1)
        body = [('@P0 STS.128 [R0], R4', ctrl.apply(0)), ('BAR.SYNC.DEFER_BLOCKING 0x0', ctrl.apply(0)),
                *[('NOP', encode_nop(ctrl)) for _ in range(18)], ('EXIT', encode_exit(7, False, ctrl))]
        for phase in ('mark', 'sync'):
            with self.subTest(phase=phase):
                _, report = self.splice_kernel(90, body, [StandaloneSite(304, phase, phase=phase)],
                                              register_count=16)
                site = cast(list[dict[str, object]], report['sites'])[0]
                self.assertEqual(site['scratch_gpr'], 1)
                self.assertEqual(site['guard_predicate'], 1)
                anchor = cast(list[dict[str, object]], report['exits'])[0]
                self.assertEqual((anchor['gt_pair'], anchor['clk_gpr'], anchor['guard_predicate']), ([2, 3], 1, 1))

    def test_shift_rejects_collapsed_ranges_and_audits_actual_pcs(self) -> None:
        ctrl = Control(stall=1)
        moves = [(f'MOV R{r}, RZ', ctrl.apply(0)) for r in range(4)]
        barrier = ('BAR.SYNC.DEFER_BLOCKING 0x0', ctrl.apply(0))
        # R1:R3 remain held. R0 is free between the two MOVs at 0x80.
        body = [*moves, ('STS.128 [RZ], R0', ctrl.apply(0)), barrier, ('MUFU.EX2 R0, RZ', ctrl.apply(0)),
                moves[0], moves[0], ('STS [RZ], R0', ctrl.apply(0)), barrier, *moves, ('EXIT', encode_exit(7, False, ctrl))]
        for begin, finish in (('start', 'end'), ('push', 'pop')):
            sites = [StandaloneSite(96, 'work', 'work', begin), StandaloneSite(144, 'work', 'work', finish)]
            with self.assertRaisesRegex(ValueError, 'collapsed or inverted range work.*0x80, 0x80'):
                self.splice_kernel(90, body, sites, register_count=6, window_shift=2)
        sites = [StandaloneSite(96, 'work', 'work', 'start'), StandaloneSite(192, 'work', 'work', 'end')]
        plan = dict(sites=[dict(name='work')] * 2, range_audits=[dict(start_pc=96, opcode_counts={'MUFU.EX2': 1})])
        _, report = self.splice_kernel(90, body, sites, site_plan=plan, register_count=6, window_shift=2)
        audit, = report['range_audits']
        self.assertEqual((audit['start_pc'], audit['end_pc'], audit['instruction_count']), (128, 192, 4))
        self.assertEqual(audit['opcode_counts'], {'STS': 1, 'BAR': 1})

    def test_shift_uses_read_holds_at_candidate_pc(self) -> None:
        ctrl = Control(stall=1)
        # Six allocatable GPRs. After the store only R4:R5 are available;
        # two full writes release R0:R1 for the four-register sync probe.
        body = [(f'MOV R{r}, RZ', ctrl.apply(0)) for r in range(4)]
        body.extend([('STS.128 [RZ], R0', ctrl.apply(0)), ('BAR.SYNC.DEFER_BLOCKING 0x0', ctrl.apply(0)),
                     ('MOV R0, RZ', ctrl.apply(0)), ('MOV R1, RZ', ctrl.apply(0)), ('EXIT', encode_exit(7, False, ctrl))])
        site = StandaloneSite(96, 'sync', phase='sync')
        with self.assertRaisesRegex(ValueError, 'Need 4 free GPRs'):
            self.splice_kernel(90, body, [site], register_count=8)
        _, report = self.splice_kernel(90, body, [site], register_count=8, window_shift=2)
        shifted = cast(list[dict[str, object]], report['sites'])[0]
        self.assertEqual((shifted['original_pc'], shifted['window_shift_insns']), (128, 2))
        self.assertEqual(shifted['requested_pc'], 96)
        instructions = report['sass']['instructions']
        self.assertEqual((instructions[96], instructions[128]), ('MOV R0, RZ', 'EXIT'))

    def test_async_overwrite_stays_unavailable_until_ready(self) -> None:
        ctrl = Control(stall=1)
        for wb in (1, 7):
            with self.subTest(wb=wb):
                body = [('STS [RZ], R0', ctrl.apply(0)), ('LDS R0, [RZ]', Control(write_barrier=wb).apply(0)),
                        ('NOP', encode_nop(ctrl)), ('IADD3 R3, R0, RZ, RZ', Control(wait_mask=2).apply(0)),
                        ('EXIT', encode_exit(7, False, ctrl))]
                sites = [StandaloneSite(32, 'pending'), StandaloneSite(64, 'retired')]
                _, report = self.splice_kernel(90, body, sites)
                self.assertEqual([s['scratch_gpr'] for s in cast(list[dict[str, object]], report['sites'])], [1, 0])

    def test_predicate_save_excludes_slotless_holds(self) -> None:
        ctrl = Control(stall=1)
        body = [(f'ELECT P{p}, URZ, PT', encode_elect(p, ctrl)) for p in range(7)]
        body.extend([('@P6 STS [RZ], R0', ctrl.apply(0)),
                     ('ATOMG.E.ADD.STRONG.GPU P5, RZ, desc[UR8][R6.64], R0', ctrl.apply(0))])
        pc = len(body) * 16
        body += [(f'@P{p} EXIT', encode_exit(p, False, ctrl)) for p in range(7)]
        body.append(('EXIT', encode_exit(7, False, ctrl)))
        for phase in ('mark', 'sync'):
            site = StandaloneSite(pc, phase, phase=phase)
            _, report = self.splice_kernel(90, body, [site], register_count=20)
            record = cast(list[dict[str, object]], report['sites'])[0]
            self.assertEqual(record['preserved_predicate'], 4)
            self.assertNotEqual(record['predicate_save_gpr'], 0)
            for held in (5, 6):
                site = StandaloneSite(pc, phase, phase=phase, preserve_predicate=held)
                with self.subTest(phase=phase, held=held), self.assertRaisesRegex(ValueError, f'P{held} has pending hold'):
                    self.splice_kernel(90, body, [site], register_count=20)

    def test_break_decode_and_brx_relocation_round_trip(self) -> None:
        """Verify SM90 BREAK fallthrough decode and plain BRX base relocation."""

        brk = decode_predicate_instruction(0x14A80, 0, '@P0 BREAK B4 ;')
        self.assertEqual((brk.opcode, brk.flow, brk.predicate, brk.barrier), ('BREAK', 'fallthrough', 'P0', 4))
        self.assertEqual(brk.reads, frozenset({'P0'}))
        self.assertEqual(brk.writes, frozenset())
        with self.assertRaises(ValueError):
            decode_predicate_instruction(0x100, 0, 'BREAK R4 ;')

        # Real observed CUDA 13.1 SM90a word for `/*08a0*/ BRX R4 -0x8b0 ;`
        k02_brx = (0x000FEA000383FFFF << 64) | 0xFFFFFFF404D47949
        self.assertEqual(brx_base(k02_brx, 0x8A0), 0)
        relocated = relocate_brx(k02_brx, 0x8A0, 0xA70, 0)
        self.assertEqual(brx_base(relocated, 0xA70), 0)
        self.assertEqual((relocated >> 24) & 255, 4)
        self.assertEqual(Control.from_word(relocated), Control.from_word(k02_brx))

    def test_brx_jump_table_plan_and_constant2_rewrite(self) -> None:
        """Verify strict c[0x2] jump-table qualification and int32 rewrite."""
        from aiket.elf import Cubin, NvAttribute, Section, encode_attributes
        from aiket.standalone import _plan_brx_jump_tables

        k02_brx = (0x000FEA000383FFFF << 64) | 0xFFFFFFF404D47949
        # EIATTR 0x34: pc=0x8a0, flags=0, count=3, targets=[0x41f0, 0x08b0, 0xab70]
        attr34 = struct.pack('<6I', 0x8A0, 0, 3, 0x41F0, 0x08B0, 0xAB70)
        info_data = encode_attributes([NvAttribute(4, 0x34, attr34)])
        c2_data = struct.pack('<3i', 0x41F0, 0x08B0, 0xAB70)
        sections = [
            Section(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b'', ''),
            Section(0, 0x70000000, 0, 0, 0, len(info_data), 0, 0, 4, 0, info_data, '.nv.info.k'),
            Section(0, 1, 2, 0, 0, len(c2_data), 0, 0, 4, 0, c2_data, '.nv.constant2.k'),
        ]
        cubin = Cubin(b'', 'k', sections, 0, 1, 0, 0, 0, 90, 168, 0x210, 0x10, 0)
        rows = [
            Instruction(0x880, 0, 'LDC R4, c[0x2][R3]', frozenset({'R3'}), frozenset({'R4'}), None, None, 'fallthrough', 'LDC'),
            Instruction(0x890, 0, 'SHF.R.S32.HI R5, RZ, 0x1f, R4', frozenset({'R4'}), frozenset({'R5'}), None, None, 'fallthrough', 'SHF.R.S32.HI'),
            Instruction(0x8A0, k02_brx, 'BRX R4 -0x8b0', frozenset({'R4', 'R5'}), frozenset(), None, None, 'branch', 'BRX', None, (0x41F0, 0x08B0, 0xAB70)),
        ]
        plans = _plan_brx_jump_tables(cubin, rows, {0x880: {0x890}, 0x890: {0x8A0}, 0x8A0: {0x41F0, 0x08B0, 0xAB70}})
        self.assertIn(0x8A0, plans)
        plan = plans[0x8A0]
        self.assertEqual((plan.old_base, plan.constant2_index, plan.table_byte_offset), (0, 2, 0))
        self.assertEqual(plan.table_targets, (0x41F0, 0x08B0, 0xAB70))
        cubin.rewrite_constant2_words(2, {0: 0x4410, 4: 0x0A80, 8: 0xAEA0})
        self.assertEqual(struct.unpack('<3i', cubin.sections[2].data), (0x4410, 0x0A80, 0xAEA0))

        # Tampering with a constant2 word must cause fail-closed rejection.
        cubin.rewrite_constant2_words(2, {4: 0xDEAD0})
        with self.assertRaises(ValueError):
            _plan_brx_jump_tables(cubin, rows, {0x880: {0x890}, 0x890: {0x8A0}, 0x8A0: {0x41F0, 0x08B0, 0xAB70}})

    def test_call_rel_ret_rel_and_return_pc_mov_relocation(self) -> None:
        """Verify K08-observed SM90 CALL.REL.NOINC / RET.REL.NODEC / MOV imm32 relocation."""
        from aiket.flow import control_flow
        from aiket.standalone import _plan_call_rel_returns

        k08_mov = (0x000FCE0000000F00 << 64) | 0x00003910000E7802
        k08_call = (0x000FEA0003C00000 << 64) | 0x0000013800247944
        k08_ret = (0x002FEA0003C3FFFF << 64) | 0xFFFFFE880AC07950

        self.assertEqual(call_rel_target(k08_call, 0x3900), 0x171A0)
        self.assertEqual(ret_rel_base(k08_ret, 0x174F0), 0x0)

        rel_call = relocate_call_rel(k08_call, 0x3900, 0x3A20, 0x17310)
        self.assertEqual(call_rel_target(rel_call, 0x3A20), 0x17310)
        self.assertEqual(Control.from_word(rel_call), Control.from_word(k08_call))

        rel_ret = relocate_ret_rel(k08_ret, 0x174F0, 0x17660, 0x0)
        self.assertEqual(ret_rel_base(rel_ret, 0x17660), 0x0)
        self.assertEqual(Control.from_word(rel_ret), Control.from_word(k08_ret))

        rel_mov = relocate_mov_imm32(k08_mov, 0x3910, 0x3A30)
        self.assertEqual((rel_mov >> 32) & 0xFFFFFFFF, 0x3A30)
        self.assertEqual(rel_mov & 0xFFFFFFFF, k08_mov & 0xFFFFFFFF)

        p_call = decode_predicate_instruction(0x3900, k08_call, 'CALL.REL.NOINC `(slowpath) ;')
        p_ret = decode_predicate_instruction(0x174F0, k08_ret, 'RET.REL.NODEC R10 `(base) ;')
        from aiket.operands import decode_register_instruction
        self.assertEqual(decode_register_instruction(0x174F0, k08_ret, p_ret.text).reads, {'R10', 'R11'})
        self.assertEqual(decode_register_instruction(0x3900, k08_call, p_call.text).reads, set())
        self.assertEqual((p_call.flow, p_call.target), ('call_rel', 0x171A0))
        self.assertEqual((p_ret.flow, p_ret.target), ('ret_rel', None))

        mov_ret = relocate_mov_imm32(k08_mov, 0x3910, 0x20)
        call_30 = relocate_call_rel(k08_call, 0x3900, 0x10, 0x30)
        ret_40 = relocate_ret_rel(k08_ret, 0x174F0, 0x40, 0x0)
        rows = [
            Instruction(0x00, mov_ret, 'MOV R14, 0x20', frozenset(), frozenset({'R14'}), None, None, 'fallthrough', 'MOV'),
            Instruction(0x10, call_30, 'CALL.REL.NOINC `(sub)', frozenset(), frozenset(), None, 0x30, 'call_rel', 'CALL.REL.NOINC'),
            Instruction(0x20, 0, 'EXIT', frozenset(), frozenset(), None, None, 'exit', 'EXIT'),
            Instruction(0x30, 0, 'MOV R10, R14', frozenset({'R14'}), frozenset({'R10'}), None, None, 'fallthrough', 'MOV'),
            Instruction(0x40, ret_40, 'RET.REL.NODEC R10 `(k)', frozenset({'R10', 'R11'}), frozenset(), None, None, 'ret_rel', 'RET.REL.NODEC'),
        ]
        succ = control_flow(rows)
        self.assertEqual(succ[0x10], {0x30})
        self.assertEqual(succ[0x40], {0x20})
        self.assertEqual(_plan_call_rel_returns(rows, succ), {0x00: 0x20})

        rows_missing = [
            Instruction(0x00, 0, 'NOP', frozenset(), frozenset(), None, None, 'fallthrough', 'NOP'),
            *rows[1:],
        ]
        with self.assertRaises(ValueError):
            _plan_call_rel_returns(rows_missing, succ)

    def test_observation_safe_window_respects_cuts_targets_and_payload_writes(self) -> None:
        """M3 window shift stays within same BB and never crosses barriers, TMA/WGMMA, or payload writes."""
        from aiket.standalone import _observation_safe_window_pcs

        by_pc = {
            0x00: Instruction(0x00, 0, 'BAR.SYNC 0x0', frozenset(), frozenset(), None, None, 'fallthrough', 'BAR.SYNC'),
            0x10: Instruction(0x10, 0, 'FFMA R1, R2, R3, R4', frozenset({'R2', 'R3', 'R4'}), frozenset({'R1'}), None, None, 'fallthrough', 'FFMA'),
            0x20: Instruction(0x20, 0, 'FADD R5, R1, R2', frozenset({'R1', 'R2'}), frozenset({'R5'}), None, None, 'fallthrough', 'FADD'),
            0x30: Instruction(0x30, 0, 'IADD3 R6, R6, 0x1, RZ', frozenset({'R6'}), frozenset({'R6'}), None, None, 'fallthrough', 'IADD3'),
            0x40: Instruction(0x40, 0, 'HGMMA.64x64x16.F32 R8, desc[UR4], desc[UR6]', frozenset(), frozenset({'R8'}), None, None, 'fallthrough', 'HGMMA.64x64x16.F32'),
            0x50: Instruction(0x50, 0, 'EXIT', frozenset(), frozenset(), None, None, 'exit', 'EXIT'),
        }
        # From 0x20: backward stops before BAR.SYNC at 0x00 (so 0x10 is ok, 0x00 is not);
        # forward crosses FADD@0x20 -> 0x30, IADD3@0x30 -> 0x40, then stops before crossing HGMMA@0x40 -> 0x50!
        self.assertEqual(
            _observation_safe_window_pcs(0x20, by_pc, set(), set(), None, 3),
            [0x20, 0x30, 0x10, 0x40],
        )
        # If payload is R6, forward cannot cross IADD3@0x30 which writes R6 -> stops at 0x30!
        self.assertEqual(
            _observation_safe_window_pcs(0x20, by_pc, set(), set(), 'R6', 3),
            [0x20, 0x30, 0x10],
        )
        # If 0x30 is a branch target or another site PC, forward stops at 0x20!
        self.assertEqual(
            _observation_safe_window_pcs(0x20, by_pc, {0x30}, set(), None, 3),
            [0x20, 0x10],
        )
        # max_shift=0 disables shifting completely.
        self.assertEqual(
            _observation_safe_window_pcs(0x20, by_pc, set(), set(), None, 0),
            [0x20],
        )

    def test_window_shift_ignores_sequential_fallthrough_edges(self) -> None:
        """Non-branch fallthrough edges must not populate branch_targets and block ±window_shift."""
        from aiket.flow import control_flow
        from aiket.standalone import _non_fallthrough_targets, _observation_safe_window_pcs

        rows = [
            Instruction(0x00, 0, 'NOP', frozenset(), frozenset(), None, None, 'fallthrough', 'NOP'),
            Instruction(0x10, 0, 'FADD R2, R2, R3', frozenset({'R2', 'R3'}), frozenset({'R2'}), None, None, 'fallthrough', 'FADD'),
            Instruction(0x20, 0, 'NOP', frozenset(), frozenset(), None, None, 'fallthrough', 'NOP'),
            Instruction(0x30, 0, 'EXIT', frozenset(), frozenset(), None, None, 'exit', 'EXIT'),
        ]
        by_pc = {r.pc: r for r in rows}
        successors = control_flow(rows)
        branch_targets = _non_fallthrough_targets(by_pc, successors)
        self.assertEqual(branch_targets, set())
        self.assertEqual(_observation_safe_window_pcs(0x10, by_pc, branch_targets, set(), None, 3), [0x10, 0x20, 0x00, 0x30])

    def test_original_sass_keeps_distinct_words_with_identical_text(self) -> None:
        plain = 0x000fc800000000000000000000007918
        exempt = 0x140fc800000000000000000000007918
        body = [('BAR.SYNC.DEFER_BLOCKING 0x2, 0x100', 0x000fe200000100000084000000007b1d),
                ('NOP', exempt), ('NOP', plain), ('EXIT', encode_exit(7, False, Control()))]
        _, report = self.splice_kernel(90, body, [StandaloneSite(16, 'first'), StandaloneSite(32, 'second')])
        table = report['sass']
        self.assertEqual(table['instructions'][16], table['instructions'][32])
        encoding = table['encoding']
        self.assertEqual(encoding['version'], 1)
        self.assertEqual(encoding['pending'], {16: [0], 32: [0]})
        # The first probe's STG can absorb the wait even on an EXEMPT NOP.
        probes = report['probe_barriers']['boundaries']
        self.assertEqual(probes[16], dict(pending=[0], sample=1, store=1))
        self.assertEqual(probes[32]['pending'], [])
        for pc, word, mark in [(16, exempt, 'EXEMPT'), (32, plain, None)]:
            raw, index = encoding['words'][pc]
            self.assertEqual(raw, f'{word:032x}')
            self.assertEqual(encoding['forms'][index]['scheduling_mark'], mark)

    def test_first_hgmma_probe_exposes_only_stores_before_the_barrier_drains(self) -> None:
        ctrl = Control(stall=2)
        body = [('BAR.SYNC.DEFER_BLOCKING 0x2, 0x100', 0x000fe200000100000084000000007b1d),
                ('WARPGROUP.ARRIVE', ctrl.apply(0)),
                ('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], RZ, !UPT, gsb0', ctrl.apply(1)),
                ('WARPGROUP.DEPBAR.LE gsb0, 0x0', ctrl.apply(2)),
                ('EXIT', encode_exit(7, False, ctrl))]
        sites = [StandaloneSite(32, 'mma'), StandaloneSite(48, 'committed')]
        for mode, store in [('immediate', 1), ('deferred', None), ('interleaved', None)]:
            words, report = self.splice_kernel(90, body, sites, register_count=40, probe_schedule=mode)
            encoding = report['sass']['encoding']
            probes = report['probe_barriers']['boundaries']
            self.assertEqual(probes[32], dict(pending=[0], sample=1, store=store))
            self.assertEqual(probes[48]['pending'], [])
            self.assertEqual(encoding['group_waits'], {48: 0})
            prefix = words[words.index(body[1][1]) + 1:words.index(body[2][1])]
            self.assertEqual([word & 0xfff for word in prefix].count(0x986), int(store is not None))

    def test_wait_links_keep_source_reads_separate_from_result_writes(self) -> None:
        body = [('MUFU.EX2 R0, R1', Control(write_barrier=1, read_barrier=2).apply(0)),
                ('FADD R1, R0, R2', Control(wait_mask=6).apply(0)),
                ('EXIT', encode_exit(7, False, Control()))]
        _, report = self.splice_kernel(90, body, [StandaloneSite(16, 'consume')])
        encoding = report['sass']['encoding']
        self.assertEqual(encoding['waits'], {16: {1: dict(reads=[], writes=['R0']),
                                                  2: dict(reads=['R1'], writes=[])}})
        self.assertNotIn('probe_barriers', report)

    def test_adjacent_ranges_expose_only_the_first_store_at_the_shared_pc(self) -> None:
        ctrl = Control(stall=4)
        body = [('BAR.SYNC.DEFER_BLOCKING 0x2, 0x100', 0x000fe200000100000084000000007b1d),
                ('FADD R0, R1, R2', ctrl.apply(0)), ('NOP', encode_nop(ctrl)), ('EXIT', encode_exit(7, False, ctrl))]
        sites = [StandaloneSite(32, 'end'), StandaloneSite(16, 'begin'), StandaloneSite(32, 'next')]
        _, report = self.splice_kernel(90, body, sites, probe_schedule='deferred')
        probes = report['probe_barriers']['boundaries']
        self.assertEqual(probes[16], dict(pending=[0], sample=2, store=None))
        self.assertEqual(probes[32], dict(pending=[0], sample=1, store=2))

    def test_paired_writes_follow_the_original_blocking_nop_with_unchanged_clocks(self) -> None:
        barrier = ('BAR.SYNC.DEFER_BLOCKING 0x2, 0x100', 0x000fe200000100000084000000007b1d)
        blocking = ('BAR.SYNC 0x2, 0x100', barrier[1] & ~(1 << 80))
        read = ('CS2R.32 R7, SR_CLOCKLO', encode_cs2r_clock32(7, Control(6, False)))
        nop = ('NOP', encode_nop(Control(2, False)))
        add = ('FADD R4, R5, 0.03125', Control(4).apply(0x3d00000005047421))
        body = [barrier, add, read, nop, add, ('EXIT', encode_exit(7, False, Control()))]
        sites = [StandaloneSite(16, 'A'), StandaloneSite(32, 'B')]
        for mode in ('deferred', 'interleaved'):
            control, plain = self.splice_kernel(90, [blocking, *body[1:]], sites, probe_schedule=mode)
            words, shifted = self.splice_kernel(90, body, sites, probe_schedule=mode)
            before, = plain['probe_schedule']['pairs']
            after, = shifted['probe_schedule']['pairs']
            self.assertEqual(after['clock_pcs'], before['clock_pcs'])
            self.assertEqual(after['store_pcs'], [pc + 32 for pc in before['store_pcs']])
            start = after['clock_pcs'][1] // 16 + 1
            self.assertEqual(words[start:start+12], [read[1], nop[1], *control[start:start+10]])
            boundaries = shifted['probe_barriers']['boundaries']
            self.assertEqual(boundaries[32], dict(pending=[0], sample=2, store=None))
            self.assertEqual(boundaries[64], dict(pending=[], sample=None, store=1))

        # An EXEMPT NOP, a clock clobbering A's GPR, or an intervening
        # observation preserves the ordinary schedule at B.
        exempt = ('NOP', encode_nop(Control(4, reuse=5)))
        clobber = ('CS2R.32 R0, SR_CLOCKLO', encode_cs2r_clock32(0, Control(6, False)))
        for clock, stop, plan in ((read, exempt, sites), (clobber, nop, sites),
                                  (read, nop, [*sites, StandaloneSite(64, 'C')])):
            _, report = self.splice_kernel(90, [barrier, add, clock, stop, *body[4:]], plan, probe_schedule='deferred')
            self.assertEqual(report['probe_barriers']['boundaries'][32]['store'], 1)

    def test_conditional_exit_preserves_high_bits_when_redirected(self) -> None:
        control = Control(stall=4, reuse=1)
        conditional = encode_exit(0, False, control) | (5 << 125)
        body = [('@P0 EXIT', conditional), ('EXIT', encode_exit(7, False, Control()))]
        words, _ = self.splice_kernel(90, body, [StandaloneSite(0, 'before')])
        branch, = [word for word in words if word & 0xfff == 0x947]
        self.assertEqual(branch >> 105, conditional >> 105)

    def test_control_apply_rejects_out_of_range_opex_fields(self) -> None:
        """Control.apply must reject out-of-range OPEX bitfields instead of spilling into neighbors."""

        for bad in (
            Control(stall=16, yield_flag=True),
            Control(stall=-1, yield_flag=True),
            Control(stall=1, yield_flag=True, write_barrier=8),
            Control(stall=1, yield_flag=True, read_barrier=8),
            Control(stall=1, yield_flag=True, wait_mask=64),
            Control(stall=1, yield_flag=True, reuse=16),
        ):
            with self.assertRaises(ValueError):
                bad.apply(0)

    def test_standalone_scan_rejects_non_warp_multiple_block(self) -> None:
        """StandaloneScan must require threads per CTA to be a positive multiple of 32."""
        from aiket.decode import StandaloneScan

        report = {
            'kernel': 'k',
            'warp_header_bytes': 32,
            'warp_record_bytes': 8,
            'capacity_per_warp': 4,
            'warp_slab_bytes': 64,
            'sites': [],
        }
        with self.assertRaises(ValueError):
            StandaloneScan(b'\x00' * 128, report, grid=(2, 1, 1), block=(16, 1, 1))

    def test_ring_buffer_encoders_and_wrapped_decode(self) -> None:
        """Verify M4 ring-buffer SM90 encoders and chronological circular unrolling in decode."""
        from aiket.show import format_trace_summary
        from aiket.isa.emit import (
            encode_mov_r_ur,
            encode_uiadd3_64_imm,
            encode_uiadd3_sub_ur,
            encode_uisetp_ge_u32_imm,
        )
        from aiket.standalone import _build_exit_anchor_words, _build_record_words

        ctrl = Control(stall=2, yield_flag=False)
        self.assertEqual(
            encode_uiadd3_sub_ur(10, 8, 6, ctrl),
            ctrl.apply((0x000000000FFFE03F << 64) | (1 << 63) | (6 << 32) | (8 << 24) | (10 << 16) | 0x7290),
        )
        self.assertEqual(
            encode_uisetp_ge_u32_imm(2, 10, 0x420, ctrl),
            ctrl.apply((0x000000000BF06070 << 64) | (2 << (64 + 17)) | (0x420 << 32) | (10 << 24) | 0x788C),
        )
        self.assertEqual(
            encode_uiadd3_64_imm(8, 6, 0x20, ctrl, up_guard=2),
            ctrl.apply((0x000000000FFFE03F << 64) | (0x20 << 32) | (6 << 24) | (8 << 16) | (2 << 12) | 0x897),
        )
        self.assertEqual(
            encode_mov_r_ur(5, 10, ctrl),
            ctrl.apply((0x0000000008000F00 << 64) | (10 << 32) | (5 << 16) | 0x7C02),
        )

        rec_ring = _build_record_words(1, 8, 4, 255, 0, 0, ring_wrap=(6, 10, 2, 0x420))
        self.assertEqual(len(rec_ring), 9)  # 6 base + 3 ring wrap words
        exit_ring = _build_exit_anchor_words(6, 4, 2, 0, 0, ring_head=(8, 10))
        self.assertEqual(len(exit_ring), 8)  # 5 base + 3 ring head store words

        # Simulate a 4-slot ring buffer that wrote 3 pairs (6 events):
        #   slots [0,1] were overwritten by pair #3 (payload=3, sm=5000..5300)
        #   slots [2,3] hold pair #2 (payload=2, sm=3000..3200)
        #   ring_head_off = 32 + 2*8 = 48 (pointing at slot 2, the oldest surviving slot).
        capacity = 4
        slab_bytes = WARP_HEADER_BYTES + capacity * WARP_RECORD_BYTES
        report = {
            'kernel': 'ring_demo',
            'warp_header_bytes': WARP_HEADER_BYTES,
            'warp_record_bytes': WARP_RECORD_BYTES,
            'capacity_per_warp': capacity,
            'overflow_mode': 'ring',
            'warp_slab_bytes': slab_bytes,
            'sites': [
                {'site_id': 1, 'name': 'iter', 'phase': 'start', 'payload_register': 4, 'payload_addend': 0},
                {'site_id': 2, 'name': 'iter', 'phase': 'end', 'payload_register': 4, 'payload_addend': 0},
            ],
        }
        buf = bytearray(slab_bytes)
        struct.pack_into('<QIIQII', buf, 0, 1_000_000, 1000, 7, 1_006_000, 7000, WARP_HEADER_BYTES + 2 * WARP_RECORD_BYTES)
        # Slot 0..1 = newest pair (iter 3: 5000..5300 -> 300 cyc = 300 ns at 1 GHz)
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 0 * 8, (5000 << SITE_ID_BITS) | 1, 3)
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 1 * 8, (5300 << SITE_ID_BITS) | 2, 3)
        # Slot 2..3 = older surviving pair (iter 2: 3000..3200 -> 200 cyc = 200 ns at 1 GHz)
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 2 * 8, (3000 << SITE_ID_BITS) | 1, 2)
        struct.pack_into('<II', buf, WARP_HEADER_BYTES + 3 * 8, (3200 << SITE_ID_BITS) | 2, 2)

        decoded = decode_standalone_buffer(bytes(buf), report, grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(decoded['overflow_mode'], 'ring')
        self.assertEqual(decoded['ring_wrapped_warps'], 1)
        self.assertEqual(decoded['overflow_warps'], 0)
        self.assertEqual(decoded['unmatched_events'], 0)
        ranges = decoded['ranges']
        assert isinstance(ranges, list)
        self.assertEqual(len(ranges), 2)
        # Chronological order must be iter 2 (200 cyc) THEN iter 3 (300 cyc)!
        self.assertEqual([(r['payload'], r['duration_sm_cycles']) for r in ranges], [(2, 200), (3, 300)])
        summary = format_trace_summary(decoded)
        self.assertIn('NOTE: ring buffer wrapped on 1 warp(s)', summary)

    def test_init_dims_header_and_barriers(self) -> None:
        control = Control(stall=1, yield_flag=False)
        for arch in (90, 120):
            for dims in (None, (128, 1, 1), (128, 2, 1), (128, 1, 2), (0, 1, 1)):
                for two_pairs in (False, True):
                    with self.subTest(arch=arch, required=dims, two_pairs=two_pairs):
                        # An exact requirement may specialize INIT. MAX_THREADS alone cannot.
                        attrs = (NvAttribute(4, 0x05, struct.pack('<III', 128, 1, 1)),)
                        if dims is not None:
                            attrs += (NvAttribute(4, 0x10, struct.pack('<III', *dims)),)
                        else:
                            pass
                        # R3 and R5 are live. R2 is an isolated free single before the second pair R6:R7.
                        live_regs = (3, 5) if two_pairs else (3, 5, 7)
                        body = [(f'STG.E [RZ.U32+UR8], R{reg}', encode_stg_ur(reg, 8, 0, 7, 32, control, arch=arch))
                                for reg in live_regs]
                        body.append(('EXIT', encode_exit(7, False, control)))
                        words, report = self.splice_kernel(arch, body, [StandaloneSite(0, 'entry')], attributes=attrs)
                        one_dim = dims == (128, 1, 1)
                        count = 29 - int(two_pairs) - 6 * int(one_dim)
                        self.assertEqual(report['init_instruction_count'], count)
                        self.assertIs(report['init_1d_cta'], one_dim)
                        self.assertIs(report['init_coalesced_header_store'], two_pairs)
                        init = words[:count]
                        bdim_x, bdim_y, bdim_z, gdim_x, gdim_y = C0_DIM_OFFSETS[arch]
                        load_opcode, shift = (0x77AC, 39) if arch == 120 else (0x7AB9, 40)
                        loads = [i for i, word in enumerate(init) if word & 0xFFFF == load_opcode]
                        offsets = [((init[i] >> shift) & 0x3FFF) * 4 for i in loads]
                        self.assertEqual(offsets, [gdim_y, gdim_x, *([] if one_dim else [bdim_z, bdim_y]),
                                                   bdim_x, report['appended_param_c0_offset']])
                        special_regs = [(word >> 72) & 255 for word in init if word & 0xFFFF == 0x7919]
                        self.assertEqual(special_regs, [SR_CTAID_Z, SR_CTAID_Y, SR_CTAID_X,
                                                        *([] if one_dim else [SR_TID_Z, SR_TID_Y]), SR_TID_X, SR_VIRTUALSMID])
                        for index in loads:
                            producer = Control.from_word(init[index])
                            if arch == 90:
                                self.assertEqual(producer, Control(stall=2, yield_flag=False, write_barrier=7))
                                continue
                            self.assertLess(producer.write_barrier, 6)
                            wait = next(j for j in range(index + 1, count)
                                        if Control.from_word(init[j]).wait_mask & (1 << producer.write_barrier))
                            self.assertEqual(init[wait] & 0xFFFF, 0x78A5 if index == loads[-1] else 0x7C24)
                            self.assertGreaterEqual(sum(Control.from_word(w).stall for w in init[index:wait]), 6)
                        clk, smid = (6, 7) if two_pairs else (2, 4)
                        stores = [word for word in init if word & 0xFFF == 0x986]
                        hold = Control(stall=1, yield_flag=False, read_barrier=2)
                        ready = Control(stall=4, yield_flag=False, read_barrier=2, wait_mask=2)
                        expected = [encode_stg_ur(0, 2, 0, 0, 64, hold, arch=arch)]
                        if two_pairs:
                            expected.append(encode_stg_ur(clk, 2, 8, 0, 64, ready, arch=arch))
                        else:
                            expected.extend([encode_stg_ur(clk, 2, 8, 0, 32, hold, arch=arch),
                                             encode_stg_ur(smid, 2, 12, 0, 32, ready, arch=arch)])
                        self.assertEqual(stores, expected)
                        self.assertEqual(init[-len(stores)-3], encode_cs2r_clock32(clk, Control(stall=6, yield_flag=False)))
                        self.assertEqual(init[-len(stores)-2], encode_s2r(smid, SR_VIRTUALSMID,
                                                                         Control(stall=1, yield_flag=False, write_barrier=1)))
                        self.assertEqual(init[-1], encode_nop(Control(stall=1, yield_flag=False, wait_mask=4)))

    def test_malformed_required_dims(self) -> None:
        body = [('EXIT', encode_exit(7, False, Control()))]
        for malformed in (NvAttribute(4, 0x10, bytes(8)), NvAttribute(4, 0x10, bytes(16)), NvAttribute(3, 0x10, 12)):
            with self.subTest(attribute=malformed), self.assertRaisesRegex(ValueError, 'EIATTR_REQNTID'):
                self.splice_kernel(120, body, [StandaloneSite(0, 'entry')], attributes=(malformed,))

    def test_shared_exit_targets_and_controls(self) -> None:
        ctrl = Control(stall=4, yield_flag=False)
        guards = [(4, False, ctrl), (3, True, Control(stall=7, yield_flag=False, wait_mask=4)),
                  (2, True, Control(stall=9, yield_flag=True)), (1, False, ctrl), (1, True, ctrl)]
        for arch in (90, 120):
            for mode in ('stop', 'ring'):
                with self.subTest(arch=arch, mode=mode):
                    exits = [(f'@{"!" if negated else ""}P{p} EXIT', encode_exit(p, negated, control))
                             for p, negated, control in guards]
                    bssy = relocate_branch(ctrl.apply(0x7945), 0, 0, 0x20)
                    pending = [(f'S2R R{8 + slot}, SR_TID.X', encode_s2r(8 + slot, SR_TID_X,
                                Control(stall=6, yield_flag=False, write_barrier=slot))) for slot in range(6)]
                    body = [('BSSY B0, 0x20', bssy), *exits[:2],
                            ('@P0 STG.E [RZ.U32+UR8], R0', encode_stg_ur(0, 8, 0, 0, 32, ctrl, arch=arch)),
                            exits[2], pending[0], exits[3], *pending[1:], exits[4], ('EXIT', encode_exit(7, False, ctrl))]
                    words, report = self.splice_kernel(arch, body, [StandaloneSite(0, 'entry')],
                                                       register_count=18, overflow_mode=mode)
                    self.assertEqual((report['cold_exit_stub_count'], report['deduplicated_cold_exit_stubs']), (2, 3))
                    branches = [(i * 16, word) for i, word in enumerate(words) if word & 0xFFF == 0x947]
                    targets = [branch_target(word, pc) for pc, word in branches]
                    self.assertEqual(len(branches), len(guards))
                    for (pc, word), target, (p, negated, control) in zip(branches, targets, guards):
                        self.assertEqual(word, encode_bra(p, negated, pc, target, control))
                    # Exits 0..3 share one common stub (gt_pair=R2:R3 avoiding R0, sb=1 avoiding slot 0);
                    # exit 4 has all 6 scoreboard slots occupied and keeps its own reclaim-wait stub.
                    for anchor in cast(list[dict[str, object]], report['exits']):
                        self.assertNotEqual(anchor['guard_predicate'], 0)
                        self.assertNotEqual(anchor['clk_gpr'], 0)
                    self.assertEqual(len(set(targets[:4])), 1)
                    self.assertNotEqual(targets[0], targets[4])
                    stub_size = 6 if mode == 'stop' else 9
                    self.assertEqual([targets[0], targets[4]], list(range(targets[0], 16 * len(words), 16 * stub_size)))
                    self.assertEqual([(words[t // 16 + 1] >> 16) & 255 for t in targets], [2, 2, 2, 2, 2])
                    self.assertEqual([Control.from_word(words[t // 16 + 3]).read_barrier for t in targets], [1, 1, 1, 1, 0])
                    self.assertEqual([Control.from_word(words[t // 16]).wait_mask for t in targets], [0, 0, 0, 0, 1])
                    self.assertEqual(words[targets[0] // 16 - 1] & 0xFFFF, 0x794D)
                    bssy_pc = next(i * 16 for i, word in enumerate(words) if word & 0xFFF == 0x945)
                    self.assertEqual(branch_target(words[bssy_pc // 16], bssy_pc), branches[1][0])

    def test_shared_exit_separates_disjoint_register_budgets(self) -> None:
        """Conditional EXITs with no common free even GPR pair cleanly emit separate stubs."""
        ctrl = Control(stall=4, yield_flag=False)
        for arch in (90, 120):
            with self.subTest(arch=arch):
                # register_count=8 -> usable cap=6 (R0..R5). Define R0, R2, R4 after PC 0
                # so INIT has all 6 GPRs free, while Exit 0 protects R0,R2 (only R4:R5 free)
                # and Exit 1 protects R4 (only R0:R1 or R2:R3 free) -> no common even pair!
                body = [
                    ('S2R R0, SR_TID.X', encode_s2r(0, SR_TID_X, ctrl)),
                    ('S2R R2, SR_TID.X', encode_s2r(2, SR_TID_X, ctrl)),
                    ('S2R R4, SR_TID.X', encode_s2r(4, SR_TID_X, ctrl)),
                    ('STG.E [RZ.U32+UR8], R0', encode_stg_ur(0, 8, 0, 7, 32, ctrl, arch=arch)),
                    ('STG.E [RZ.U32+UR8], R2', encode_stg_ur(2, 8, 0, 7, 32, ctrl, arch=arch)),
                    ('@P0 EXIT', encode_exit(0, False, ctrl)),
                    ('MOV R0, RZ', ctrl.apply(0)), ('MOV R2, RZ', ctrl.apply(0)),
                    ('STG.E [RZ.U32+UR8], R4', encode_stg_ur(4, 8, 0, 7, 32, ctrl, arch=arch)),
                    ('@P1 EXIT', encode_exit(1, False, ctrl)),
                    ('EXIT', encode_exit(7, False, ctrl)),
                ]
                _, report = self.splice_kernel(arch, body, [StandaloneSite(0, 'entry')], register_count=8)
                self.assertEqual((report['cold_exit_stub_count'], report['deduplicated_cold_exit_stubs']), (2, 0))
                cond_exits = [e for e in report['exits'] if e['kind'] == 'conditional_cold_stub']
                self.assertEqual(cond_exits[0]['gt_pair'], [4, 5])
                self.assertEqual(cond_exits[1]['gt_pair'], [0, 1])

    def test_record_store_selection_under_register_pressure(self) -> None:
        control = Control(stall=6, yield_flag=False)
        limit_bytes = WARP_HEADER_BYTES + 64 * WARP_RECORD_BYTES
        for arch in (90, 120):
            uniform = 68 if arch == 120 else 62
            # GPR, UR, pending writes, all predicates live, expected tag GPR, paired store
            for gpr, ur, held, preserve, clk, paired in [
                (5, None, (), False, 4, True), (5, None, (), True, 4, True),
                (5, None, (4,), False, 0, False), (4, None, (), False, 0, False),
                (None, uniform, (0,), False, 2, True), (None, uniform, (), True, 0, True),
                (None, uniform, (1, 3, 5), False, 0, False),
                (None, uniform, (1, 2, 3, 4, 5), False, 0, False),
                (None, uniform, (2, 3, 4, 5), True, 0, False),
            ]:
                with self.subTest(arch=arch, gpr=gpr, ur=ur, held=held, preserve=preserve):
                    preds = range(7) if preserve else range(0)
                    body = [(f'ELECT P{p}, URZ, PT', encode_elect(p, control, arch=arch)) for p in preds]
                    pending = Control(stall=6, yield_flag=False, write_barrier=0)
                    body.extend((f'S2R R{reg}, SR_TID.X', encode_s2r(reg, SR_TID_X, pending)) for reg in held)
                    pc = 16 * len(body)
                    body.append(('NOP', encode_nop(Control(stall=1, yield_flag=False, wait_mask=1))))
                    body.extend((f'@P{p} EXIT', encode_exit(p, False, control)) for p in preds)
                    body.append(('EXIT', encode_exit(7, False, control)))
                    site = StandaloneSite(pc, 'record', payload_register=gpr, payload_ur=ur)
                    words, report = self.splice_kernel(arch, body, [site], register_count=8)
                    init_count, sites = report['init_instruction_count'], report['sites']
                    assert isinstance(init_count, int) and isinstance(sites, list)
                    site_report = sites[0]
                    self.assertEqual(report['coalesced_record_sites'], int(paired))
                    self.assertEqual(report['elided_zero_payload_sites'], 0)
                    self.assertEqual((site_report['original_pc'], site_report['scratch_gpr']), (pc, clk))
                    count = 8 + int(ur is not None) - int(paired) + 2 * int(preserve)
                    self.assertEqual(site_report['probe_instruction_count'], count)
                    start = init_count + pc // 16
                    probe = words[start:start + count]
                    slot = 1 if held else 0
                    guard = 6 if preserve else 0
                    hold = Control(stall=1, yield_flag=False, read_barrier=slot)
                    wait_hold = Control(stall=4, yield_flag=False, read_barrier=slot)
                    if preserve:
                        saved = site_report['predicate_save_gpr']
                        self.assertNotIn(saved, (clk, gpr, *held))
                        if paired:
                            self.assertNotEqual(saved, clk + 1)
                        else:
                            pass
                        self.assertEqual(probe[0], encode_sel_save_pred(saved, guard, Control(stall=2, yield_flag=False)))
                        self.assertEqual(probe[-1], encode_isetp_pred_from_gpr(guard, saved, Control()))
                        probe = probe[1:-1]
                    else:
                        self.assertIsNone(site_report['predicate_save_gpr'])
                    ur_tmp = 61 if ur == 62 else 62
                    self.assertEqual(probe[:4], [
                        encode_elect(guard, Control(stall=2, yield_flag=False), arch=arch),
                        encode_cs2r_clock32(clk, control),
                        encode_lea_imm(clk, clk, 1, SITE_ID_BITS, Control(stall=1, yield_flag=False)),
                        encode_uiadd3_sub_ur(ur_tmp, 0, 2, Control(stall=5, yield_flag=False), arch=arch),
                    ])
                    self.assertEqual(probe[-2:], [
                        encode_uisetp_ge_u32_imm(6, ur_tmp, limit_bytes, Control(wait_mask=1 << slot), arch=arch),
                        encode_uiadd3_64_imm(0, 0, WARP_RECORD_BYTES, control, up_guard=6, negated=True, arch=arch),
                    ])
                    if paired:
                        moves = [] if ur is None else [encode_mov_r_ur(clk + 1, ur, control, arch=arch)]
                        self.assertEqual(probe[4:-2], [*moves, encode_stg_ur(clk, 0, 0, guard, 64, wait_hold, arch=arch)])
                    else:
                        moves = [] if ur is None else [encode_mov_r_ur(clk, ur,
                            Control(stall=6, yield_flag=False, wait_mask=1 << slot), arch=arch)]
                        first_hold = wait_hold if ur is not None else hold
                        self.assertEqual(probe[4:-2], [encode_stg_ur(clk, 0, 0, guard, 32, first_hold, arch=arch), *moves,
                                                      encode_stg_ur(clk if gpr is None else gpr, 0, 4, guard, 32, wait_hold, arch=arch)])

    def test_unretired_odd_payload_rejected_at_exact_pc(self) -> None:
        pending = Control(stall=6, yield_flag=False, write_barrier=0)
        body = [('S2R R3, SR_TID.X', encode_s2r(3, SR_TID_X, pending)), ('EXIT', encode_exit(7, False, Control()))]
        for arch in (90, 120):
            with self.subTest(arch=arch), self.assertRaisesRegex(ValueError, 'Payload R3 at 0x10 has an unretired'):
                self.splice_kernel(arch, body, [StandaloneSite(16, 'record', payload_register=3)])

    def test_zero_payload_elision_requires_whole_stop_plan(self) -> None:
        first = StandaloneSite(0, 'first')
        for arch in (90, 120):
            for mode, second, elide in [
                ('stop', StandaloneSite(16, 'zero', payload_addend=7), True),
                ('ring', StandaloneSite(16, 'zero'), False),
                ('stop', StandaloneSite(16, 'sync', phase='sync'), False),
                ('stop', StandaloneSite(16, 'gpr', payload_register=5), False),
                ('stop', StandaloneSite(16, 'ur', payload_ur=12), False),
                ('stop', StandaloneSite(16, 'explicit RZ', payload_register=255), False),
            ]:
                with self.subTest(arch=arch, mode=mode, second=second.meaning):
                    nop = encode_nop(Control())
                    body = [('NOP', nop), ('NOP', nop), ('EXIT', encode_exit(7, False, Control()))]
                    words, report = self.splice_kernel(arch, body, [first, second], overflow_mode=mode)
                    self.assertEqual(report['elided_zero_payload_sites'], 2 if elide else 0)
                    init_count, sites = report['init_instruction_count'], report['sites']
                    assert isinstance(init_count, int) and isinstance(sites, list)
                    start = init_count
                    for site in sites:
                        count = site['probe_instruction_count']
                        probe = words[start:start + count]
                        if site['site_id'] == 1 or elide:
                            self.assertEqual(count, 9 if mode == 'ring' else 8 - int(elide))
                            stores = [word for word in probe if word & 0xFFF == 0x986]
                            hold = Control(stall=1, yield_flag=False, read_barrier=0)
                            wait_hold = Control(stall=4, yield_flag=False, read_barrier=0)
                            expected = [encode_stg_ur(site['scratch_gpr'], 0, 0, 0, 32, wait_hold if elide else hold, arch=arch)]
                            if not elide:
                                expected.append(encode_stg_ur(255, 0, 4, 0, 32, wait_hold, arch=arch))
                            else:
                                pass
                            self.assertEqual(stores, expected)
                            if mode == 'stop':
                                clk = site['scratch_gpr']
                                limit_bytes = WARP_HEADER_BYTES + 64 * WARP_RECORD_BYTES
                                self.assertEqual(probe, [
                                    encode_elect(0, Control(stall=2, yield_flag=False), arch=arch),
                                    encode_cs2r_clock32(clk, Control(stall=6, yield_flag=False)),
                                    encode_lea_imm(clk, clk, site['site_id'], SITE_ID_BITS, Control(stall=1, yield_flag=False)),
                                    encode_uiadd3_sub_ur(62, 0, 2, Control(stall=5, yield_flag=False), arch=arch),
                                    *expected,
                                    encode_uisetp_ge_u32_imm(6, 62, limit_bytes, Control(wait_mask=1), arch=arch),
                                    encode_uiadd3_64_imm(0, 0, WARP_RECORD_BYTES, Control(stall=6, yield_flag=False),
                                                         up_guard=6, negated=True, arch=arch),
                                ])
                            else:
                                self.assertEqual(Control.from_word(probe[-4]).wait_mask, 1)
                                self.assertEqual((probe[-4] >> 32) & 0xFFFFFFFF, WARP_RECORD_BYTES)
                        else:
                            pass
                        self.assertEqual(words[start + count], nop)
                        start += count + 1

    def test_stop_sync_schedule_with_optional_predicate_save(self) -> None:
        from aiket.standalone import _build_sync_anchor_words

        limit_bytes = WARP_HEADER_BYTES + 4 * WARP_RECORD_BYTES
        short = Control(stall=1, yield_flag=False, read_barrier=1)
        for arch in (90, 120):
            for saved in (None, 14):
                with self.subTest(arch=arch, saved=saved):
                    probe = _build_sync_anchor_words(5, 0, 10, 12, 13, 2, 1, r_save_pred=saved,
                                                     reclaim_entry_wait=2, stop_clamp=(2, 62, 6, limit_bytes), arch=arch)
                    self.assertEqual(len(probe), 11 if saved is None else 13)
                    prefix = [] if saved is None else [encode_sel_save_pred(saved, 2, Control(stall=2, yield_flag=False, wait_mask=2))]
                    suffix = [] if saved is None else [encode_isetp_pred_from_gpr(2, saved, Control())]
                    self.assertEqual(probe, [
                        *prefix,
                        encode_elect(2, Control(stall=2, yield_flag=False, wait_mask=2 if saved is None else 0), arch=arch),
                        encode_cs2r_globaltimer64(10, Control()),
                        encode_cs2r_clock32(12, Control(stall=6, yield_flag=False)),
                        encode_lea_imm(13, 12, 5, SITE_ID_BITS, Control(stall=1, yield_flag=False)),
                        encode_uiadd3_sub_ur(62, 0, 2, Control(stall=5, yield_flag=False), arch=arch),
                        encode_stg_ur(13, 0, 0, 2, 32, short, arch=arch),
                        encode_stg_ur(10, 0, 4, 2, 32, short, arch=arch),
                        encode_stg_ur(12, 0, 8, 2, 32, short, arch=arch),
                        encode_stg_ur(11, 0, 12, 2, 32, Control(stall=4, yield_flag=False, read_barrier=1), arch=arch),
                        encode_uisetp_ge_u32_imm(6, 62, limit_bytes, Control(wait_mask=2), arch=arch),
                        encode_uiadd3_64_imm(0, 0, 2 * WARP_RECORD_BYTES, Control(stall=6, yield_flag=False),
                                             up_guard=6, negated=True, arch=arch),
                        *suffix,
                    ])

    def test_slab_stride_and_signed_immediate_limit(self) -> None:
        body = [('EXIT', encode_exit(7, False, Control()))]
        for arch in (90, 120):
            for mode, phase, padding in (('stop', 'mark', 8), ('stop', 'sync', 24),
                                         ('ring', 'mark', 0), ('ring', 'sync', 8)):
                with self.subTest(arch=arch, mode=mode, phase=phase):
                    site = StandaloneSite(0, phase, phase=phase)
                    capacity = 4
                    limit_bytes = WARP_HEADER_BYTES + capacity * WARP_RECORD_BYTES
                    words, report = self.splice_kernel(arch, body, [site], capacity=capacity, overflow_mode=mode)
                    self.assertEqual(report['warp_slab_bytes'], limit_bytes + padding)
                    init_count = cast(int, report['init_instruction_count'])
                    stride_word, = (word for word in words[:init_count] if word & 0xFFFF == 0x78A5)
                    self.assertEqual((stride_word >> 32) & 0xFFFFFFFF, limit_bytes + padding)
                    if mode == 'stop' and phase == 'sync':
                        probe = cast(list[dict[str, object]], report['sites'])[0]
                        self.assertEqual(probe['probe_instruction_count'], 11)
                        self.assertEqual(words[init_count + 9:init_count + 11], [
                            encode_uisetp_ge_u32_imm(6, 62, limit_bytes, Control(wait_mask=1), arch=arch),
                            encode_uiadd3_64_imm(0, 0, 2 * WARP_RECORD_BYTES, Control(stall=6, yield_flag=False),
                                                 up_guard=6, negated=True, arch=arch),
                        ])
                    else:
                        pass
                    first_invalid = ((1 << 31) - WARP_HEADER_BYTES - padding) // WARP_RECORD_BYTES
                    _, largest = self.splice_kernel(arch, body, [site], capacity=first_invalid - 1, overflow_mode=mode)
                    self.assertEqual(largest['warp_slab_bytes'], (1 << 31) - WARP_RECORD_BYTES)
                    for invalid in (first_invalid, first_invalid + 1):
                        with self.assertRaisesRegex(ValueError, rf'{mode} mode warp slab size must be less than 2\^31'):
                            self.splice_kernel(arch, body, [site], capacity=invalid, overflow_mode=mode)

    def test_bounds_temps_require_untouched_ur_and_up(self) -> None:
        control = Control()
        exit_row = ('EXIT', encode_exit(7, False, control))
        for mode in ('stop', 'ring'):
            with self.subTest(mode=mode, exhausted='UR'):
                # Only UR0..UR3 are eligible for the two pairs, and the site uses UR62.
                body = [(f'ULDC UR{reg}, c[0x0][0x10]', encode_uldc_u32(reg, 0x10, control)) for reg in range(4, 62)]
                site = StandaloneSite(16 * len(body), 'record', payload_ur=62)
                with self.assertRaisesRegex(ValueError, f'^{mode} mode requires one untouched UR outside the slab base and cursor pairs$'):
                    self.splice_kernel(90, [*body, exit_row], [site], overflow_mode=mode)
            with self.subTest(mode=mode, exhausted='UP'):
                body = [(f'UISETP.GE.U32.AND UP{pred}, UPT, UR8, 0x20, UPT',
                         encode_uisetp_ge_u32_imm(pred, 8, 32, control)) for pred in range(7)]
                with self.assertRaisesRegex(ValueError, rf'^{mode} mode requires one untouched UP0\.\.UP6$'):
                    self.splice_kernel(90, [*body, exit_row], [StandaloneSite(0, 'record')], overflow_mode=mode)

    def test_sm90_init_schedules_uniform_slab_address_dependencies(self) -> None:
        from aiket.standalone import _build_init_words

        load = Control(stall=2, yield_flag=False, write_barrier=7)
        coordinate = Control(stall=4, yield_flag=False, write_barrier=0)
        multiply = Control(stall=5, yield_flag=False, wait_mask=1)
        for init_1d_cta in (False, True):
            with self.subTest(init_1d_cta=init_1d_cta):
                words = _build_init_words(0x160, 544, 2, 0, 62, 4, 6, 7, 0, init_1d_cta=init_1d_cta, arch=90)
                expected = [
                    encode_uldc_u32(62, 0x10, load),
                    encode_s2r(6, SR_CTAID_Z, Control(stall=1, yield_flag=False, write_barrier=0)),
                    encode_s2r(7, SR_CTAID_Y, coordinate),
                    encode_imad_ru(6, 6, 62, 7, multiply),
                ]
                block_yz = () if init_1d_cta else ((0x08, SR_TID_Z), (0x04, SR_TID_Y))
                for offset, sr in ((0x0C, SR_CTAID_X), *block_yz, (0x00, SR_TID_X)):
                    expected.extend([encode_uldc_u32(62, offset, load), encode_s2r(7, sr, coordinate),
                                     encode_imad_ru(6, 6, 62, 7, multiply)])
                expected.extend([
                    encode_shf_r_u32_hi(6, 6, 5, Control(stall=6, yield_flag=False)),
                    encode_uldc_u64(0, 0x160, load),
                    encode_r2ur(62, 6, Control(stall=13, yield_flag=True, write_barrier=7)),
                    encode_uimad_wide_u32_imm(2, 62, 544, 0, Control(stall=6, yield_flag=False, wait_mask=0)),
                ])
                self.assertEqual(words[:len(expected)], expected)

    def test_sm120_encoders_and_init_offsets(self) -> None:
        """Verify SM120 Blackwell ISA deltas: LDCU, ELECT, URZ=0xFF, UR>62, and c[0x0] dim offsets."""
        from aiket.isa.emit import (
            encode_elect,
            encode_mov_r_ur,
            encode_uiadd3_64_imm,
            encode_uiadd3_sub_ur,
            encode_uldc_u32,
            encode_uldc_u64,
        )
        from aiket.standalone import C0_DIM_OFFSETS, _build_init_words, _build_record_words

        ctrl = Control(stall=2, yield_flag=False)
        # LDCU UR6, c[0x0][0x388] and LDCU.64 UR6, c[0x0][0x380] match CUDA 13.2 nvdisasm -b SM120.
        self.assertEqual(
            encode_uldc_u32(6, 0x388, ctrl, arch=120),
            ctrl.apply((0x0000000008000800 << 64) | 0x00007100FF0677AC),
        )
        self.assertEqual(
            encode_uldc_u64(6, 0x380, ctrl, arch=120),
            ctrl.apply((0x0000000008000A00 << 64) | 0x00007000FF0677AC),
        )
        # ELECT P3, URZ, PT uses SM120 URZ=0xFF and PT field.
        self.assertEqual(
            encode_elect(3, ctrl, arch=120),
            ctrl.apply(((0x0000000003800000 | (3 << 17)) << 64) | 0x0000000000FF782F),
        )
        # UIADD3.64 and UIADD3 sub encode URZ=0xFF instead of SM90 0x3F.
        self.assertEqual(
            encode_uiadd3_64_imm(0, 2, 0x20, ctrl, up_guard=4, arch=120),
            ctrl.apply((0x000000000FFFE0FF << 64) | (0x20 << 32) | (2 << 24) | (0 << 16) | (4 << 12) | 0x897),
        )
        self.assertEqual(
            encode_uiadd3_sub_ur(6, 0, 4, ctrl, arch=120),
            ctrl.apply((0x000000000FFFE0FF << 64) | (1 << 63) | (4 << 32) | (0 << 24) | (6 << 16) | 0x7290),
        )
        # SM120 permits high UR payload indices (>= 63) while SM90 rejects them.
        self.assertEqual(
            encode_mov_r_ur(5, 68, ctrl, arch=120),
            ctrl.apply((0x0000000008000F00 << 64) | (68 << 32) | (5 << 16) | 0x7C02),
        )
        with self.assertRaises(ValueError):
            encode_mov_r_ur(5, 68, ctrl, arch=90)
        # SM120 INIT loads blockDim/gridDim from c[0x0][0x360..0x374] via LDCU (0x77AC),
        # and keeps >= 6 stall cycles from every LDCU write_barrier to its first wait_mask
        # consumer (SM120 LDCU write_barrier arming latency hazard).
        init120 = _build_init_words(0x390, 544, 2, 0, 62, 4, 6, 7, 0, arch=120)
        self.assertEqual(len(init120), 28)
        self.assertEqual(init120[0] & 0xFFFF, 0x77AC)
        self.assertEqual((init120[0] >> 39) & 0x3FFF, C0_DIM_OFFSETS[120][4] >> 2)
        for idx, word in enumerate(init120):
            if (word & 0xFFFF) != 0x77AC:
                continue
            ctrl_ldcu = Control.from_word(word)
            self.assertLess(ctrl_ldcu.write_barrier, 6)
            cycles = ctrl_ldcu.stall
            for consumer in init120[idx + 1:]:
                ctrl_c = Control.from_word(consumer)
                if ctrl_c.wait_mask & (1 << ctrl_ldcu.write_barrier):
                    self.assertGreaterEqual(cycles, 6)
                    break
                else:
                    cycles += ctrl_c.stall
        rec120 = _build_record_words(1, 0, 4, 255, 0, 0, payload_ur=68, arch=120)
        self.assertEqual(len(rec120), 7)
        # Negated explicit-UP branch (`BRA.U !UP0, ...`, 13-bit opcode 0x1547) decodes cleanly.
        bra_u_word = (0x000FE2000B800000 << 64) | 0x547
        proj = decode_predicate_instruction(0x60, bra_u_word, 'BRA.U !UP0, `(.L_x_0)')
        self.assertEqual(proj.flow, 'branch')
        self.assertEqual(proj.predicate, '!UP0')

    def test_stg_read_barrier_wait_stall(self) -> None:
        """Every recorder store has enough spacing before an unconditional wait."""
        from aiket.standalone import (
            _build_exit_anchor_words,
            _build_init_words,
            _build_record_words,
            _build_sync_anchor_words,
        )

        def assert_stg_wait_spacing(words: list[int]) -> None:
            for idx, word in enumerate(words):
                ctrl = Control.from_word(word)
                if ctrl.read_barrier >= 6:
                    continue
                cycles = ctrl.stall
                for consumer in words[idx + 1:]:
                    c_ctrl = Control.from_word(consumer)
                    if c_ctrl.wait_mask & (1 << ctrl.read_barrier):
                        self.assertEqual((consumer >> 12) & 0xF, 7)
                        self.assertGreaterEqual(cycles, 4)
                        break
                    else:
                        cycles += c_ctrl.stall
                else:
                    self.fail(f'Store at instruction {idx} has no wait on SB{ctrl.read_barrier}')

        for arch in (90, 120):
            assert_stg_wait_spacing(_build_init_words(0x390 if arch == 120 else 0x160, 544, 2, 0, 62, 4, 6, 7, 0, arch=arch))
            bounds = (2, 62, 6, 544)
            for mode in ('stop', 'ring'):
                ring_wrap = bounds if mode == 'ring' else None
                stop_clamp = bounds if mode == 'stop' else None
                for saved in (None, 8):
                    probes = [_build_sync_anchor_words(1, 0, 4, 6, 7, 0, 1, r_save_pred=saved,
                                                       ring_wrap=ring_wrap, stop_clamp=stop_clamp, arch=arch)]
                    for payload_gpr, payload_ur, coalesced, elided in (
                        (255, None, False, mode == 'stop'), (5, None, True, False), (7, None, False, False),
                        (255, 10, True, False), (255, 10, False, False),
                    ):
                        probes.append(_build_record_words(1, 0, 4, payload_gpr, 0, 1, payload_ur=payload_ur,
                                                          coalesced=coalesced, elide_zero_payload=elided,
                                                          r_save_pred=saved, reclaim_entry_wait=2, ring_wrap=ring_wrap,
                                                          stop_clamp=stop_clamp, arch=arch))
                        self.assertEqual(Control.from_word(probes[-1][0]), Control(stall=2, yield_flag=False, wait_mask=2))
                        if saved is not None:
                            self.assertEqual(Control.from_word(probes[-1][1]), Control(stall=2, yield_flag=False))
                        else:
                            pass
                    for probe in probes:
                        assert_stg_wait_spacing(probe)
                        if mode == 'stop':
                            compare, advance = probe[-3:-1] if saved is not None else probe[-2:]
                            self.assertEqual(compare & 0xFFFF, 0x788C)
                            self.assertEqual(Control.from_word(compare), Control(stall=13, yield_flag=True, wait_mask=2))
                            self.assertEqual(advance & 0xFFFF, 0xE897)
                            self.assertEqual(Control.from_word(advance), Control(stall=6, yield_flag=False))
                        else:
                            pass
            exit_words = _build_exit_anchor_words(2, 4, 6, 0, 1, arch=arch)
            assert_stg_wait_spacing([*exit_words, encode_exit(7, False, Control(wait_mask=2))])

    def test_unbarriered_dead_ldc_register_excluded_from_record_and_exit_scratch(self) -> None:
        """Dead prologue LDC with write_barrier=7 stays excluded from RECORD/EXIT scratch GPRs."""
        ldc_r1_wb7 = Control(stall=8, yield_flag=False, write_barrier=7).apply(0x7B82 | (1 << 16))
        control = Control(stall=6, yield_flag=False)
        for arch in (90, 120):
            with self.subTest(arch=arch):
                body = [
                    ('LDC R1, c[0x0][0x37c]', ldc_r1_wb7),
                    ('STG.E [RZ.U32+UR8], R0', encode_stg_ur(0, 8, 0, 7, 32, control, arch=arch)),
                    ('EXIT', encode_exit(7, False, control)),
                ]
                _, rep = self.splice_kernel(arch, body, [StandaloneSite(0x10, 'mid')], register_count=8)
                sites = rep['sites']
                exits = rep['exits']
                assert isinstance(sites, list) and isinstance(exits, list)
                # R0 is live (read by STG at 0x10) and R1 is an unbarriered dead LDC write -> picks R2!
                self.assertEqual(sites[0]['scratch_gpr'], 2)
                self.assertNotIn(1, exits[0]['gt_pair'])
                self.assertNotEqual(exits[0]['clk_gpr'], 1)
