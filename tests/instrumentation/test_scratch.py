from __future__ import annotations

from typing import cast

from aiket.placement.auto_sites import discover_auto_sites_from_listing
from aiket.isa.flow import control_flow, register_definitions
from aiket.isa.hazards import unbarriered_async_reads
from aiket.instrumentation.scratch import CursorBounds, pick_free_gprs, usable_gpr_cap
from aiket.isa import Control, encode_nop
from aiket.isa.emit import (
    SR_TID_X, encode_bra, encode_elect, encode_exit, encode_isetp_pred_from_gpr, encode_s2r, encode_stg_ur,
    encode_uisetp_ge_u32_imm, encode_uldc_u32,
)
from aiket.isa.operands import decode_register_instruction
from aiket.site_format import WARP_HEADER_BYTES
from aiket.placement.sites import StandaloneSite
from tests.fixtures.cubin import SpliceTestCase


def skeleton(body: list[tuple[str, int]]) -> tuple[dict[str, object], list[StandaloneSite]]:
    listing = '.text.k:\n' + '\n'.join(f'/*{i*16:04x}*/ {asm} ;' for i, (asm, _) in enumerate(body))
    text = b''.join(word.to_bytes(16, 'little') for _, word in body)
    plan = discover_auto_sites_from_listing(listing, 'k', text)
    entries = cast(list[dict[str, int | str]], plan['sites'])
    return plan, [StandaloneSite(int(s['original_pc']), str(s['meaning']), str(s['name']), str(s['phase']))
                  for s in entries]


class ScratchTests(SpliceTestCase):
    def test_local_register_links_stop_at_conditional_writes_and_control_flow(self) -> None:
        body = ['MOV R1, R0', 'FADD R2, R1, R1', '@P0 MOV R1, R3', 'FADD R4, R1, R2',
                'NOP', 'FADD R5, R2, R4', 'EXIT']
        rows = [decode_register_instruction(16 * i, 0, asm) for i, asm in enumerate(body)]
        cfg = control_flow(rows)
        cfg[48].add(80)
        self.assertEqual(register_definitions(rows, cfg), {16: {'R1': 0}, 48: {'R2': 16}})

    def test_unreachable_allocation_path_rejects_manual_and_drops_auto_pair(self) -> None:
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
            plan, sites = skeleton(body)
            with self.assertRaisesRegex(ValueError, 'unreachable'):
                self.splice_kernel(90, body, sites, site_plan=plan, register_count=128, site_policy='explicit')
            _, report = self.splice_kernel(90, body, sites, site_plan=plan, register_count=128)
            self.assertIn('unreachable', report['warnings'][0])
            self.assertEqual([s['site_id'] for s in report['sites']], [1, 2] if with_work else [])
            self.assertEqual([a['name'] for a in report['range_audits']], ['body_mem_0'] if with_work else [])
            if with_work:
                self.assertEqual(report['sites'][0]['auto_resolution']['family'], 'mem')
            else:
                self.assertEqual(report['warp_slab_bytes'], WARP_HEADER_BYTES)
                self.assertIn('CTA lifetimes only', report['warnings'][0])

    def test_only_implicit_placement_reduces_a_register_starved_plan(self) -> None:
        control = Control(stall=1)
        clears = [(f'MOV R{reg}, RZ', control.apply(0)) for reg in range(4)]
        body = [*clears, ('STS.128 [RZ], R0', control.apply(0)), *clears,
                ('MUFU.EX2 R1, R0', control.apply(0)), ('EXIT', encode_exit(7, False, control))]
        plan, sites = skeleton(body)
        for policy in ('explicit', 'auto'):
            with self.assertRaisesRegex(ValueError, '0x40.*physically free GPRs'):
                self.splice_kernel(90, body, sites, site_plan=plan, register_count=6, site_policy=policy)
        _, report = self.splice_kernel(90, body, sites, site_plan=plan, register_count=6, site_policy='implicit')
        self.assertEqual([s['site_id'] for s in report['sites']], [3, 4])
        self.assertEqual([s['site_id'] for s in report['auto_selection']['omitted']], [1, 2])
        self.assertEqual([audit['name'] for audit in report['range_audits']], ['body_sfu_0'])
        self.assertEqual([s['site_id'] for s in plan['sites']], [1, 2, 3, 4])

    def test_compact_slab_handles_single_ur_pair_and_zero_ups_and_rejects_zero_pairs(self) -> None:
        control = Control()
        # Saturate UR4..UR62 and all 7 UP0..UP6 (matching MegaMoE register pressure).
        body = [(f'ULDC UR{reg}, c[0x0][0x10]', encode_uldc_u32(reg, 0x10, control)) for reg in range(4, 63)]
        body.extend((f'UISETP.GE.U32.AND UP{pred}, UPT, UR8, 0x20, UPT',
                     encode_uisetp_ge_u32_imm(pred, 8, 32, control)) for pred in range(7))
        body.extend([('MUFU.EX2 R0, R1', control.apply(0)), ('EXIT', encode_exit(7, False, control))])
        plan, sites = skeleton(body)
        _, report = self.splice_kernel(90, body, sites, site_plan=plan, site_policy='implicit')
        self.assertEqual(report['slab_mode'], 'compact')
        self.assertEqual(report['ur_base_pair'], report['ur_cursor_pair'])
        self.assertEqual(len(cast(list[object], report['sites'])), 2)
        slab = cast(int, report['warp_slab_bytes'])
        self.assertEqual(slab & (slab - 1), 0)
        self.assertEqual(report['slab_alignment_bytes'], slab)
        # Even with UR2..UR62 all used (only UR0:UR1 untouched, UR2 dead at entry), compact mode still succeeds.
        body.insert(0, ('ULDC UR3, c[0x0][0x10]', encode_uldc_u32(3, 0x10, control)))
        body.insert(0, ('ULDC UR2, c[0x0][0x10]', encode_uldc_u32(2, 0x10, control)))
        plan, sites = skeleton(body)
        _, report = self.splice_kernel(90, body, sites, site_plan=plan, site_policy='implicit')
        self.assertEqual(report['slab_mode'], 'compact')
        self.assertEqual(report['ur_cursor_pair'], [0, 1])
        self.assertEqual(len(cast(list[object], report['sites'])), 2)
        # With zero untouched even UR pairs left (UR0 also used), splicing must fail explicitly.
        body.insert(0, ('ULDC UR0, c[0x0][0x10]', encode_uldc_u32(0, 0x10, control)))
        plan, sites = skeleton(body)
        with self.assertRaisesRegex(ValueError, 'at least one untouched even UR pair'):
            self.splice_kernel(90, body, sites, site_plan=plan, site_policy='implicit')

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

    def test_usable_gpr_cap_reserves_sm90_tail_registers(self) -> None:
        """SM90 reserves the top two registers of nominal allocation (witnessed on H100)."""
        self.assertEqual(usable_gpr_cap(19), 17)
        self.assertEqual(usable_gpr_cap(240), 238)
        # With R0..R15 unavailable (only R16 free below cap=17), even-pair R16:R17 must be rejected.
        unavailable = {f'R{i}' for i in range(16)}
        with self.assertRaises(ValueError):
            pick_free_gprs(unavailable, usable_gpr_cap(19), 2)
        # Bumping static regcount 19 -> 21 opens R16:R17 safely below usable cap 19.
        self.assertEqual(pick_free_gprs(unavailable, usable_gpr_cap(21), 2), [16, 17])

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
        pending = unbarriered_async_reads(rows, control_flow(rows))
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
        pending = unbarriered_async_reads(rows, control_flow(rows))
        self.assertEqual(pending[32], {'R1', 'R2', 'R4', 'R5', 'R6', 'R7'})

    def test_slotless_read_join_and_entry_backedge(self) -> None:
        ctrl = Control(stall=1)
        body = [('STS [RZ], R0', ctrl.apply(0)),
                ('@P0 BRA 0x30', encode_bra(0, False, 16, 48, ctrl)),
                ('MOV R0, RZ', ctrl.apply(0)), ('NOP', encode_nop(ctrl)),
                ('MOV R0, RZ', ctrl.apply(0)), ('@P1 BRA 0x0', encode_bra(1, False, 80, 0, ctrl)),
                ('EXIT', encode_exit(7, False, ctrl))]
        rows = [decode_register_instruction(i * 16, word, text) for i, (text, word) in enumerate(body)]
        pending = unbarriered_async_reads(rows, control_flow(rows))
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
                self.assertEqual(site['scratch_gpr'], 1 if phase == 'mark' else 8)
                self.assertEqual(site['guard_predicate'], 1)
                anchor = cast(list[dict[str, object]], report['exits'])[0]
                self.assertEqual((anchor['gt_pair'], anchor['clk_gpr'], anchor['guard_predicate']), ([2, 3], 1, 1))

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

    def test_wait_links_keep_source_reads_separate_from_result_writes(self) -> None:
        body = [('MUFU.EX2 R0, R1', Control(write_barrier=1, read_barrier=2).apply(0)),
                ('FADD R1, R0, R2', Control(wait_mask=6).apply(0)),
                ('EXIT', encode_exit(7, False, Control()))]
        _, report = self.splice_kernel(90, body, [StandaloneSite(16, 'consume')])
        encoding = report['sass']['encoding']
        self.assertEqual(encoding['waits'], {16: {1: dict(reads=[], writes=['R0']),
                                                  2: dict(reads=['R1'], writes=[])}})
        self.assertNotIn('probe_barriers', report)

    def test_unretired_odd_payload_rejected_at_exact_pc(self) -> None:
        pending = Control(stall=6, yield_flag=False, write_barrier=0)
        body = [('S2R R3, SR_TID.X', encode_s2r(3, SR_TID_X, pending)), ('EXIT', encode_exit(7, False, Control()))]
        for arch in (90, 120):
            with self.subTest(arch=arch), self.assertRaisesRegex(ValueError, 'Payload R3 at 0x10 has an unretired'):
                self.splice_kernel(arch, body, [StandaloneSite(16, 'record', payload_register=3)])

    def test_bounds_temps_fallback_to_compact_mode_when_ur_or_up_exhausted(self) -> None:
        control = Control()
        exit_row = ('EXIT', encode_exit(7, False, control))
        for arch in (90, 120):
            for mode in ('stop', 'ring'):
                with self.subTest(arch=arch, mode=mode, exhausted='UR'):
                    # Use UR4..UR61 (and UR62..UR68 on SM120) so no untouched 5th UR exists outside 2 pairs.
                    top = 69 if arch == 120 else 62
                    body = [(f'ULDC UR{reg}, c[0x0][0x10]', encode_uldc_u32(reg, 0x10, control, arch=arch))
                            for reg in range(4, top)]
                    site = StandaloneSite(16 * len(body), 'record', payload_ur=top)
                    _, report = self.splice_kernel(arch, [*body, exit_row], [site], capacity=1020, overflow_mode=mode)
                    self.assertEqual(report['slab_mode'], 'compact')
                    self.assertEqual(report['ur_base_pair'], report['ur_cursor_pair'])
                    # capacity=1020 -> limit=8192. Ring raw_size=8192 must round strictly > 8192 -> 16384.
                    # Stop raw_size=8200 also rounds to 16384.
                    self.assertEqual(report['warp_slab_bytes'], 16384)
                with self.subTest(arch=arch, mode=mode, exhausted='UP'):
                    body = [(f'UISETP.GE.U32.AND UP{pred}, UPT, UR8, 0x20, UPT',
                             encode_uisetp_ge_u32_imm(pred, 8, 32, control, arch=arch)) for pred in range(7)]
                    # capacity=1019 -> limit=8184. Stop raw_size=8192 fits in 8192; ring raw_size=8184 fits in 8192.
                    _, report = self.splice_kernel(arch, [*body, exit_row], [StandaloneSite(0, 'record')],
                                                   capacity=1019, overflow_mode=mode)
                    self.assertEqual(report['slab_mode'], 'compact')
                    self.assertEqual(report['warp_slab_bytes'], 8192)
                    # capacity=1020 -> ring raw_size=8192 must round strictly up to 16384 so new_offset < slab.
                    _, ring_edge = self.splice_kernel(arch, [*body, exit_row], [StandaloneSite(0, 'record')],
                                                      capacity=1020, overflow_mode='ring')
                    self.assertEqual(ring_edge['warp_slab_bytes'], 16384)
                    # auto_capacity trims power-of-two defaults (1024 -> 1019, 128 -> 123) to avoid doubling slab bytes.
                    for default_cap, expected_cap, expected_slab in ((1024, 1019, 8192), (128, 123, 1024)):
                        _, auto_rep = self.splice_kernel(arch, [*body, exit_row], [StandaloneSite(0, 'record')],
                                                         capacity=default_cap, overflow_mode=mode, auto_capacity=True)
                        self.assertEqual(auto_rep['slab_mode'], 'compact')
                        self.assertEqual(auto_rep['capacity_per_warp'], expected_cap)
                        self.assertEqual(auto_rep['warp_slab_bytes'], expected_slab)
                    # Explicit --capacity (auto_capacity=False) is never trimmed.
                    _, explicit_rep = self.splice_kernel(arch, [*body, exit_row], [StandaloneSite(0, 'record')],
                                                         capacity=1024, overflow_mode=mode, auto_capacity=False)
                    self.assertEqual(explicit_rep['capacity_per_warp'], 1024)
                    self.assertEqual(explicit_rep['warp_slab_bytes'], 16384)

    def test_stg_read_barrier_wait_stall(self) -> None:
        """Every recorder store has enough spacing before an unconditional wait."""
        from aiket.instrumentation.probes import (
            build_exit_anchor_words, build_init_words, build_record_words, build_sync_anchor_words,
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
            assert_stg_wait_spacing(build_init_words(0x390 if arch == 120 else 0x160, 544, 2, 0, 62, 4, 6, 7, 0, arch=arch))
            bounds = CursorBounds(2, 62, 6, 544)
            for mode in ('stop', 'ring'):
                ring_wrap = bounds if mode == 'ring' else None
                stop_clamp = bounds if mode == 'stop' else None
                for saved in (None, 8):
                    probes = [build_sync_anchor_words(1, 0, 4, 6, 7, 0, 1, r_save_pred=saved,
                                                       ring_wrap=ring_wrap, stop_clamp=stop_clamp, arch=arch)]
                    for payload_gpr, payload_ur, coalesced, elided in (
                        (255, None, False, mode == 'stop'), (5, None, True, False), (7, None, False, False),
                        (255, 10, True, False), (255, 10, False, False),
                    ):
                        probes.append(build_record_words(1, 0, 4, payload_gpr, 0, 1, payload_ur=payload_ur,
                                                          coalesced=coalesced, elide_zero_payload=elided,
                                                          r_save_pred=saved, reclaim_entry_wait=2, ring_wrap=ring_wrap,
                                                          stop_clamp=stop_clamp, arch=arch))
                        self.assertEqual(Control.from_word(probes[-1][0]), Control(stall=2, yield_flag=False, wait_mask=2))
                        if saved is not None:
                            self.assertEqual(Control.from_word(probes[-1][1]), Control(stall=2, yield_flag=False))
                    for probe in probes:
                        assert_stg_wait_spacing(probe)
                        if mode == 'stop':
                            compare, advance = probe[-3:-1] if saved is not None else probe[-2:]
                            self.assertEqual(compare & 0xFFFF, 0x788C)
                            self.assertEqual(Control.from_word(compare), Control(stall=13, yield_flag=True, wait_mask=2))
                            self.assertEqual(advance & 0xFFFF, 0xE897)
                            self.assertEqual(Control.from_word(advance), Control(stall=6, yield_flag=False))
            exit_words = build_exit_anchor_words(2, 4, 6, 0, 1, arch=arch)
            assert_stg_wait_spacing([*exit_words, encode_exit(7, False, Control(wait_mask=2))])
            # Verify compact 2-UR, 0-UP INIT, RECORD, SYNC, and EXIT STG wait spacing too.
            assert_stg_wait_spacing(build_init_words(0x390 if arch == 120 else 0x160, 1024, 0, 0, 2, 4, 6, 7, 0, arch=arch))
            assert_stg_wait_spacing(build_init_words(0x390 if arch == 120 else 0x160, 32, 0, 0, 2, 4, 6, 7, 0, arch=arch))
            cbounds = CursorBounds(0, None, None, 544, 1024)
            for mode in ('stop', 'ring'):
                c_ring = cbounds if mode == 'ring' else None
                c_stop = cbounds if mode == 'stop' else None
                for saved in (None, 8):
                    for probe in (
                        build_sync_anchor_words(1, 0, 4, 6, 7, 0, 1, r_save_pred=saved,
                                                ring_wrap=c_ring, stop_clamp=c_stop, arch=arch),
                        build_record_words(1, 0, 4, 255, 0, 1, elide_zero_payload=(mode == 'stop'),
                                           r_save_pred=saved, reclaim_entry_wait=2,
                                           ring_wrap=c_ring, stop_clamp=c_stop, arch=arch),
                        build_record_words(1, 0, 4, 5, 0, 1, coalesced=True,
                                           r_save_pred=saved, ring_wrap=c_ring, stop_clamp=c_stop, arch=arch),
                    ):
                        assert_stg_wait_spacing(probe)
                c_exit = build_exit_anchor_words(0, 4, 6, 0, 1, compact_slab_bytes=1024,
                                                 compact_ring=(mode == 'ring'), arch=arch)
                assert_stg_wait_spacing([*c_exit, encode_exit(7, False, Control(wait_mask=2))])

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
