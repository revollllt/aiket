from __future__ import annotations

from aiket.isa.elf import NvAttribute
from aiket.isa import Control, encode_nop
from aiket.isa.emit import encode_bra, encode_cs2r_clock32, encode_exit, encode_lea_imm, encode_stg_ur
from aiket.site_format import SITE_ID_BITS
from aiket.placement.sites import StandaloneSite
from tests.fixtures.cubin import SpliceTestCase


class WritebackTests(SpliceTestCase):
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

    def test_single_probe_sink_leaves_only_cs2r_and_supports_compact_mode(self) -> None:
        ctrl = Control(stall=2)
        math = [
            ('FADD R0, R1, R2', ctrl.apply(0)),
            ('FFMA R4, R1, R0, R2', ctrl.apply(1)),
            ('FMUL R5, R4, R2', ctrl.apply(2)),
            ('FADD R6, R5, R1', ctrl.apply(3)),
        ]
        body = [*math, ('EXIT', encode_exit(7, False, ctrl))]
        for compact in (False, True):
            with self.subTest(compact=compact):
                words, report = self.splice_kernel(
                    90, body, [StandaloneSite(0, 'end_wait')],
                    register_count=16, probe_schedule='sink', force_compact=compact,
                )
                self.assertEqual(report['slab_mode'], 'compact' if compact else 'standard')
                sunk_rows = report['probe_schedule']['sunk']
                self.assertEqual(len(sunk_rows), 1)
                row = sunk_rows[0]
                self.assertEqual(row['sample_pc'], 0)
                self.assertGreater(row['writeback_pc'], 0)
                self.assertGreater(row['sink_insns'], 0)
                # At sample PC, ONLY a single CS2R.32 instruction is emitted (immediately followed by math[0]).
                clk_slot = row['clock_pc'] // 16
                self.assertEqual(clk_slot, report['init_instruction_count'])
                self.assertEqual(words[clk_slot + 1], math[0][1])
                r_clk = report['sites'][0]['scratch_gpr']
                # Sample stall reduced from 6 because intervening instructions absorb latency.
                self.assertEqual(words[clk_slot], encode_cs2r_clock32(r_clk, Control(stall=1, yield_flag=False)))
                self.assertGreater(row['store_pc'], row['clock_pc'] + 16 * row['sink_insns'])
                # ELECT was hoisted ahead of writeback_pc so its latency hides behind original instructions.
                self.assertLess(row['elect_pc'], row['writeback_pc'])
                stg_slot = row['store_pc'] // 16
                elect_slots = [i for i in range(clk_slot + 1, stg_slot) if (words[i] & 0xFFF) == 0x82F]
                self.assertEqual(len(elect_slots), 1)
                self.assertEqual(Control.from_word(words[elect_slots[0]]).stall, 2)
                elect_to_stg = sum(Control.from_word(w).stall for w in words[elect_slots[0]:stg_slot])
                self.assertGreaterEqual(elect_to_stg, 14)

    def test_single_probe_sink_preserves_unconditional_stg_wait_when_elect_cannot_hoist(self) -> None:
        # Only 1 instruction before EXIT -> elect_pc == writeback_pc; keep ELECT stall=8
        # and preserve the unconditional UISETP (guard=7, wait_mask>0) after STG.
        ctrl = Control(stall=2)
        body = [
            ('FADD R0, R1, R2', ctrl.apply(0)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        words, report = self.splice_kernel(
            90, body, [StandaloneSite(0, 'end_wait')],
            register_count=16, probe_schedule='sink',
        )
        row = report['probe_schedule']['sunk'][0]
        self.assertEqual(row['elect_pc'], row['writeback_pc'])
        clk_slot = row['clock_pc'] // 16
        stg_slot = row['store_pc'] // 16
        elect_slots = [i for i in range(clk_slot + 1, stg_slot) if (words[i] & 0xFFF) == 0x82F]
        self.assertEqual(len(elect_slots), 1)
        self.assertEqual(Control.from_word(words[elect_slots[0]]).stall, 8)
        self.assertGreaterEqual(sum(Control.from_word(w).stall for w in words[elect_slots[0]:stg_slot]), 14)
        # Instruction immediately after STG must be unconditional (guard=7) and carry wait_mask > 0.
        wait_word = words[stg_slot + 1]
        self.assertEqual((wait_word >> 12) & 0xF, 7)
        self.assertGreater(Control.from_word(wait_word).wait_mask, 0)

    def test_single_probe_sink_zero_stall_instructions_get_zero_credit(self) -> None:
        # Zero-stall original instructions must not reduce ELECT or CS2R stall below hardware minimums.
        ctrl0 = Control(stall=0)
        body = [
            ('FADD R0, R1, R2', ctrl0.apply(0)),
            ('FFMA R4, R1, R0, R2', ctrl0.apply(1)),
            ('FMUL R5, R4, R2', ctrl0.apply(2)),
            ('FADD R6, R5, R1', ctrl0.apply(3)),
            ('EXIT', encode_exit(7, False, Control(stall=1))),
        ]
        words, report = self.splice_kernel(
            90, body, [StandaloneSite(0, 'end_wait')],
            register_count=16, probe_schedule='sink',
        )
        row = report['probe_schedule']['sunk'][0]
        clk_slot = row['clock_pc'] // 16
        stg_slot = row['store_pc'] // 16
        self.assertEqual(Control.from_word(words[clk_slot]).stall, 6)
        elect_slots = [i for i in range(clk_slot + 1, stg_slot) if (words[i] & 0xFFF) == 0x82F]
        self.assertEqual(len(elect_slots), 1)
        self.assertGreaterEqual(sum(Control.from_word(w).stall for w in words[elect_slots[0]:stg_slot]), 14)

    def test_single_probe_sink_does_not_hold_predicate_across_window(self) -> None:
        # All predicates P0..P6 are clobbered in the middle of the window, yet P0 is free at writeback PC!
        # Moving ELECT to writeback PC must allow sinking cleanly without holding any predicate across the span.
        ctrl = Control(stall=2)
        body = [
            ('ISETP.GE.U32.AND P0, PT, R1, R2, PT', ctrl.apply(0)),
            ('ISETP.GE.U32.AND P1, PT, R1, R2, PT', ctrl.apply(1)),
            ('ISETP.GE.U32.AND P2, PT, R1, R2, PT', ctrl.apply(2)),
            ('ISETP.GE.U32.AND P3, PT, R1, R2, PT', ctrl.apply(3)),
            ('ISETP.GE.U32.AND P4, PT, R1, R2, PT', ctrl.apply(4)),
            ('ISETP.GE.U32.AND P5, PT, R1, R2, PT', ctrl.apply(5)),
            ('ISETP.GE.U32.AND P6, PT, R1, R2, PT', ctrl.apply(6)),
            ('FADD R0, R1, R2', ctrl.apply(7)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        _, report = self.splice_kernel(90, body, [StandaloneSite(0, 'mark')], register_count=16, probe_schedule='sink')
        self.assertEqual(len(report['probe_schedule']['sunk']), 1)
        self.assertEqual(report['probe_schedule']['sunk'][0]['writeback_pc'], 0x80)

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

    def test_second_clock_can_borrow_a_register_after_its_last_use(self) -> None:
        ctrl = Control(stall=1)
        end = ('EXIT', encode_exit(7, False, ctrl))
        sites = [StandaloneSite(0, 'first'), StandaloneSite(48, 'second')]
        # Only R4 survives the whole interval. R0 is dead by the second sample.
        body = [('FADD R0, R1, R1', ctrl.apply(0)), ('FADD R2, R0, R0', ctrl.apply(0)),
                ('FADD R3, R2, R2', ctrl.apply(0)), end]
        _, meta = self.splice_kernel(90, body, sites, register_count=7, probe_schedule='interleaved')
        self.assertEqual([s['scratch_gpr'] for s in meta['sites']], [4, 0])
        self.assertEqual(meta['probe_schedule']['pairs'][0]['site_ids'], [1, 2])

        # A pending hardware read of R0 still prevents borrowing that register.
        body[1] = ('FADD R2, R0, R0', Control(read_barrier=2).apply(0))
        _, held = self.splice_kernel(90, body, sites, register_count=7, probe_schedule='deferred')
        self.assertEqual([s['scratch_gpr'] for s in held['sites']], [4, 1])
        self.assertEqual(held['probe_schedule']['pairs'][0]['site_ids'], [1, 2])

    def test_first_clock_still_needs_a_register_through_writeback(self) -> None:
        ctrl = Control(stall=1)
        body = [(f'FADD R{i}, RZ, RZ', ctrl.apply(i)) for i in range(5)]
        body.append(('EXIT', encode_exit(7, False, ctrl)))
        sites = [StandaloneSite(0, 'first'), StandaloneSite(80, 'second')]
        _, report = self.splice_kernel(90, body, sites, register_count=7, probe_schedule='deferred')
        self.assertIn('GPR', report['probe_schedule']['fallback'][1])
        self.assertEqual(report['probe_schedule']['pairs'], [])

    def test_second_predicate_can_die_between_samples(self) -> None:
        ctrl = Control(stall=1)
        body = [(f'IADD3 R0, P{i}, RZ, RZ, RZ', ctrl.apply(i)) for i in range(6)]
        body.append(('EXIT', encode_exit(7, False, ctrl)))
        sites = [StandaloneSite(0, 'first'), StandaloneSite(96, 'second')]
        _, report = self.splice_kernel(90, body, sites, probe_schedule='deferred')
        self.assertEqual(report['probe_schedule']['pairs'][0]['site_ids'], [1, 2])
        self.assertEqual([s['guard_predicate'] for s in report['sites']], [6, 0])

    def test_reusing_dead_registers_keeps_an_existing_pair(self) -> None:
        ctrl = Control(stall=1)
        body = [(f'FADD R{i}, RZ, RZ', ctrl.apply(i)) for i in range(5)]
        body.append(('EXIT', encode_exit(7, False, ctrl)))
        # Only R4 crosses the first interval. The last two clocks already pair using R0 and R1.
        sites = [StandaloneSite(pc, 'mark') for pc in (0, 64, 80)]
        _, report = self.splice_kernel(90, body, sites, register_count=7, probe_schedule='deferred')
        self.assertEqual([p['site_ids'] for p in report['probe_schedule']['pairs']], [[2, 3]])
        self.assertEqual([s['scratch_gpr'] for s in report['sites'][1:]], [0, 1])

    def test_pair_needs_a_free_store_barrier(self) -> None:
        end = ('EXIT', encode_exit(7, False, Control(stall=1)))
        sites = [StandaloneSite(0, 'first'), StandaloneSite(96, 'last')]
        producers = [(f'MUFU.EX2 R{i}, R6', Control(write_barrier=i).apply(0)) for i in range(6)]
        for growth in (0, 4):
            with self.subTest(extra_registers=growth):
                _, meta = self.splice_kernel(90, [*producers, end], sites, register_count=14,
                                             attributes=(NvAttribute(3, 0x1B, 18),),
                                             extra_registers=growth, probe_schedule='deferred')
                self.assertIn('barrier', meta['probe_schedule']['fallback'][1])
                self.assertTrue(meta['sites'][1]['reclaimed_scoreboard'])

    def test_schedule_skips_ineligible_sites_and_whole_plan_payload(self) -> None:
        ctrl = Control(stall=1)
        body = [('NOP', encode_nop(ctrl)), ('FADD R1, R2, R3', ctrl.apply(0)),
                ('EXIT', encode_exit(7, False, ctrl))]
        sites = [StandaloneSite(0, 'outer'), StandaloneSite(16, 'begin'), StandaloneSite(32, 'end')]
        _, meta = self.splice_kernel(90, body, sites, probe_schedule='deferred')
        self.assertEqual(meta['probe_schedule']['pairs'][0]['site_ids'], [2, 3])
        for arch, plan in [(120, sites), (90, [StandaloneSite(0, 'outer', payload_ur=3), *sites[1:]]),
                           (90, [StandaloneSite(0, 'outer', phase='sync'), *sites[1:]])]:
            ordinary, _ = self.splice_kernel(arch, body, plan)
            actual, meta = self.splice_kernel(arch, body, plan, probe_schedule='interleaved')
            self.assertEqual(ordinary, actual)
            self.assertFalse(meta['probe_schedule']['pairs'])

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
