from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path
from typing import cast
from unittest import mock
from unittest.mock import patch

from aiket.isa.elf import Cubin, NvAttribute
from aiket.instrumentation.probes import (
    C0_DIM_OFFSETS, build_exit_anchor_words, build_init_words, build_record_words, build_sync_anchor_words,
)
from aiket.instrumentation.scratch import CursorBounds
from aiket.isa import Control, Instruction, UnsupportedStaticDecodeError, branch_target, encode_nop, relocate_branch
from aiket.isa.emit import (
    SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z, SR_TID_X, SR_TID_Y, SR_TID_Z, SR_VIRTID, SR_VIRTUALSMID, encode_bra,
    encode_cs2r_clock32, encode_cs2r_globaltimer64, encode_elect, encode_exit, encode_imad_ru,
    encode_isetp_pred_from_gpr, encode_lea_imm, encode_lea_rr, encode_lop3_and_imm, encode_mov_r_ur, encode_r2ur,
    encode_s2r, encode_sel_save_pred, encode_shf_r_u32_hi, encode_stg_ur, encode_uiadd3_64_imm,
    encode_uiadd3_sub_ur, encode_uimad_wide_u32_imm, encode_uisetp_ge_u32_imm, encode_uldc_u32, encode_uldc_u64,
)
from aiket.site_format import SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES
from aiket.placement.sites import StandaloneSite
from aiket.instrumentation.standalone import optimize_standalone
from tests.fixtures.cubin import SpliceTestCase


class ProbesTests(SpliceTestCase):
    def test_encoding_failure_does_not_shift_the_sample(self) -> None:
        control = Control(stall=1)
        body = [('NOP', encode_nop(control)), ('NOP', encode_nop(control)), ('EXIT', encode_exit(7, False, control))]
        for phase, encoder in (('mark', 'build_record_words'), ('sync', 'build_sync_anchor_words')):
            site = StandaloneSite(0, 'sample', phase=phase)
            with self.subTest(phase=phase), patch(f'aiket.instrumentation.schedule.{encoder}') as encode:
                encode.side_effect = ValueError('invalid encoding')
                with self.assertRaisesRegex(ValueError, 'invalid encoding'):
                    self.splice_kernel(90, body, [site], window_shift=1)
                encode.assert_called_once()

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

    def test_cta_lifetimes_only_splice_and_views(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        from aiket.__main__ import collect_and_write_outputs
        from aiket.views.report import export_report
        from aiket.views.show import format_trace_summary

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
                self.assertIn('no work sites for peer comparison', terminal)
                self.assertEqual(summary['work_groups']['coverage']['unknown'], 3)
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

        from tests.fixtures.cubin import identity_fixture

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
                with (self.subTest(fields=fields), patch('aiket.instrumentation.standalone.shutil.which', return_value='nvdisasm'),
                      patch('aiket.instrumentation.standalone.subprocess.run') as run):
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

        base_init = build_init_words(0x160, 544, 4, 6, 8, 0, 2, 3, 0, arch=90, pack_entry_warpid=False)
        packed_init = build_init_words(0x160, 544, 4, 6, 8, 0, 2, 3, 0, arch=90, pack_entry_warpid=True)
        # Base INIT coalesces R0..R3 into one STG.E.128; warpid packing splits the 2 stores (+1) plus 3 bit-pack insns.
        self.assertEqual(len(packed_init), len(base_init) + 4)
        base_stores = [w for w in base_init if w & 0xFFF == 0x986]
        self.assertEqual(len(base_stores), 1)
        self.assertEqual((base_stores[0] >> 73) & 7, 6)
        # Verify the 3 inserted instructions reuse R0 (r_gt_pair) and update R3 (r_tmp).
        low64 = [w & ((1 << 64) - 1) for w in packed_init]
        self.assertIn(0x0000000000007919, low64)          # S2R R0, SR_VIRTID
        self.assertIn(0x00007F0000007812, low64)          # LOP3.LUT R0, R0, 0x7F00, RZ, 0xC0, !PT
        self.assertIn(0x0000000300037211, low64)          # LEA R3, R0, R3, 0x8

        # SM120 must fail closed until SR_VIRTID encoding is silicon-verified there.
        with self.assertRaises(ValueError):
            build_init_words(0x160, 544, 4, 6, 8, 0, 2, 3, 0, arch=120, pack_entry_warpid=True)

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

    def test_splice_reports_static_cluster_geometry(self) -> None:
        body = [('EXIT', encode_exit(7, False, Control(stall=1, yield_flag=False)))]
        attrs = (NvAttribute(4, 0x3d, struct.pack('<III', 2, 3, 1)), NvAttribute(1, 0x3e, 0))
        _, report = self.splice_kernel(90, body, [StandaloneSite(0, 'entry')], attributes=attrs)
        self.assertEqual(report['static_cluster'], [2, 3, 1])
        self.assertIs(report['explicit_cluster'], True)
        for invalid in ((NvAttribute(4, 0x3d, bytes(4)),), (NvAttribute(1, 0x3e, 1),), (attrs[0], attrs[0])):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'EIATTR'):
                self.splice_kernel(90, body, [StandaloneSite(0, 'entry')], attributes=invalid)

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

    def test_observation_safe_window_respects_cuts_targets_and_payload_writes(self) -> None:
        """M3 window shift stays within same BB and never crosses barriers, TMA/WGMMA, or payload writes."""
        from aiket.instrumentation.scratch import observation_safe_window_pcs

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
            observation_safe_window_pcs(0x20, by_pc, set(), set(), None, 3),
            [0x20, 0x30, 0x10, 0x40],
        )
        # If payload is R6, forward cannot cross IADD3@0x30 which writes R6 -> stops at 0x30!
        self.assertEqual(
            observation_safe_window_pcs(0x20, by_pc, set(), set(), 'R6', 3),
            [0x20, 0x30, 0x10],
        )
        # If 0x30 is a branch target or another site PC, forward stops at 0x20!
        self.assertEqual(
            observation_safe_window_pcs(0x20, by_pc, {0x30}, set(), None, 3),
            [0x20, 0x10],
        )
        # max_shift=0 disables shifting completely.
        self.assertEqual(
            observation_safe_window_pcs(0x20, by_pc, set(), set(), None, 0),
            [0x20],
        )

    def test_window_shift_ignores_sequential_fallthrough_edges(self) -> None:
        """Non-branch fallthrough edges must not populate branch_targets and block ±window_shift."""
        from aiket.isa.flow import control_flow
        from aiket.instrumentation.scratch import non_fallthrough_targets, observation_safe_window_pcs

        rows = [
            Instruction(0x00, 0, 'NOP', frozenset(), frozenset(), None, None, 'fallthrough', 'NOP'),
            Instruction(0x10, 0, 'FADD R2, R2, R3', frozenset({'R2', 'R3'}), frozenset({'R2'}), None, None, 'fallthrough', 'FADD'),
            Instruction(0x20, 0, 'NOP', frozenset(), frozenset(), None, None, 'fallthrough', 'NOP'),
            Instruction(0x30, 0, 'EXIT', frozenset(), frozenset(), None, None, 'exit', 'EXIT'),
        ]
        by_pc = {r.pc: r for r in rows}
        successors = control_flow(rows)
        branch_targets = non_fallthrough_targets(by_pc, successors)
        self.assertEqual(branch_targets, set())
        self.assertEqual(observation_safe_window_pcs(0x10, by_pc, branch_targets, set(), None, 3), [0x10, 0x20, 0x00, 0x30])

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

    def test_each_stop_probe_without_a_payload_stores_once(self) -> None:
        first = StandaloneSite(0, 'first')
        for arch in (90, 120):
            for mode, second, second_elided in [
                ('stop', StandaloneSite(16, 'zero', payload_addend=7), True),
                ('ring', StandaloneSite(16, 'zero'), False),
                ('stop', StandaloneSite(16, 'sync', phase='sync'), False),
                ('stop', StandaloneSite(16, 'gpr', payload_register=5), False),
                ('stop', StandaloneSite(16, 'ur', payload_ur=12), False),
                ('stop', StandaloneSite(16, 'explicit RZ', payload_register=255), True),
            ]:
                elide = mode == 'stop'
                with self.subTest(arch=arch, mode=mode, second=second.meaning):
                    nop = encode_nop(Control())
                    body = [('NOP', nop), ('NOP', nop), ('EXIT', encode_exit(7, False, Control()))]
                    words, report = self.splice_kernel(arch, body, [first, second], overflow_mode=mode)
                    self.assertEqual(report['elided_zero_payload_sites'], int(elide) + int(second_elided))
                    init_count, sites = report['init_instruction_count'], report['sites']
                    assert isinstance(init_count, int) and isinstance(sites, list)
                    start = init_count
                    for site in sites:
                        count = site['probe_instruction_count']
                        probe = words[start:start + count]
                        if site['site_id'] == 1 or second_elided:
                            self.assertEqual(count, 9 if mode == 'ring' else 8 - int(elide))
                            stores = [word for word in probe if word & 0xFFF == 0x986]
                            hold = Control(stall=1, yield_flag=False, read_barrier=0)
                            wait_hold = Control(stall=4, yield_flag=False, read_barrier=0)
                            expected = [encode_stg_ur(site['scratch_gpr'], 0, 0, 0, 32, wait_hold if elide else hold, arch=arch)]
                            if not elide:
                                expected.append(encode_stg_ur(255, 0, 4, 0, 32, wait_hold, arch=arch))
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
                        self.assertEqual(words[start + count], nop)
                        start += count + 1

    def test_stop_sync_schedule_with_optional_predicate_save(self) -> None:
        limit_bytes = WARP_HEADER_BYTES + 4 * WARP_RECORD_BYTES
        bounds = CursorBounds(2, 62, 6, limit_bytes)
        short = Control(stall=1, yield_flag=False, read_barrier=1)
        for arch in (90, 120):
            for saved in (None, 14):
                with self.subTest(arch=arch, saved=saved):
                    probe = build_sync_anchor_words(5, 0, 10, 12, 13, 2, 1, r_save_pred=saved,
                                                     reclaim_entry_wait=2, stop_clamp=bounds, arch=arch)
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
                    first_invalid = ((1 << 31) - WARP_HEADER_BYTES - padding) // WARP_RECORD_BYTES
                    _, largest = self.splice_kernel(arch, body, [site], capacity=first_invalid - 1, overflow_mode=mode)
                    self.assertEqual(largest['warp_slab_bytes'], (1 << 31) - WARP_RECORD_BYTES)
                    for invalid in (first_invalid, first_invalid + 1):
                        with self.assertRaisesRegex(ValueError, rf'{mode} mode warp slab size must be less than 2\^31'):
                            self.splice_kernel(arch, body, [site], capacity=invalid, overflow_mode=mode)

    def test_sm90_init_schedules_uniform_slab_address_dependencies(self) -> None:
        load = Control(stall=2, yield_flag=False, write_barrier=7)
        coordinate = Control(stall=4, yield_flag=False, write_barrier=0)
        multiply = Control(stall=5, yield_flag=False, wait_mask=1)
        for init_1d_cta in (False, True):
            with self.subTest(init_1d_cta=init_1d_cta):
                words = build_init_words(0x160, 544, 2, 0, 62, 4, 6, 7, 0, init_1d_cta=init_1d_cta, arch=90)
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

    def test_uniform_register_probe_uses_seven_instructions(self) -> None:
        for arch, payload in ((90, 4), (120, 68)):
            words = build_record_words(1, 0, 4, 255, 0, 0, payload_ur=payload, arch=arch)
            self.assertEqual(len(words), 7, arch)

    def test_native_retry_only_for_static_decode_errors_in_auto_mode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, sites, output = root / 'U.cubin', root / 'sites.json', root / 'A.cubin'
            original.touch()
            sites.write_text('{"kernel": "demo", "sites": []}')
            with (mock.patch('aiket.instrumentation.standalone.Cubin.parse'), mock.patch('aiket.instrumentation.standalone.subprocess.run', return_value=mock.Mock(returncode=0, stdout='')),
                  mock.patch('aiket.instrumentation.standalone.shutil.which', return_value='nvdisasm'),
                  mock.patch('aiket.instrumentation.standalone.splice_standalone_sm_clock') as splice):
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

    def test_ring_wrap_and_exit_store_lengths(self) -> None:
        rec_ring = build_record_words(1, 8, 4, 255, 0, 0, ring_wrap=CursorBounds(6, 10, 2, 0x420))
        self.assertEqual(len(rec_ring), 9)  # 6 base + 3 ring wrap words
        exit_ring = build_exit_anchor_words(6, 4, 2, 0, 0, ring_head=(8, 10))
        self.assertEqual(len(exit_ring), 8)  # 5 base + 3 ring head store words
