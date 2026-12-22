"""Fixed-site register choices under the resource limits of one launch."""
from __future__ import annotations

from aiket.isa.elf import Cubin, NvAttribute
from aiket.instrumentation.occupancy import LaunchResources, OccupancyUnavailable
from aiket.isa import Control, encode_nop
from aiket.isa.emit import encode_exit
from aiket.placement.sites import StandaloneSite
from tests.fixtures.cubin import SpliceTestCase


class OccupancyTests(SpliceTestCase):
    def test_auto_keeps_the_most_pairs_at_equal_occupancy_with_minimal_growth(self) -> None:
        ctrl = Control(stall=1)
        pressure = [(f'FADD R{i}, RZ, RZ', ctrl.apply(i)) for i in range(6)]
        body = [*pressure[:5], ('NOP', encode_nop(ctrl)), *pressure, ('EXIT', encode_exit(7, False, ctrl))]
        sites = [StandaloneSite(pc, 'mark') for pc in (0, 80, 96, 192)]

        # Two GPRs are reserved at the top. R5 can hold the first A clock at +1.
        # The second interval writes R5, so its A clock needs R6 at +2.
        for ceiling, growth, pairs in ((8, 1, [[1, 2]]), (11, 2, [[1, 2], [3, 4]])):
            def occupancy(image: Cubin) -> LaunchResources:
                blocks = 8 if image.register_count <= ceiling else 7
                return LaunchResources(blocks, image.register_count, 0, 0)

            with self.subTest(ceiling=ceiling):
                _, report = self.splice_kernel(90, body, sites, register_count=7, attributes=(NvAttribute(3, 0x1B, 16),),
                                               probe_schedule='deferred', extra_registers='auto', occupancy=occupancy)
                self.assertEqual(report['extra_registers'], growth)
                self.assertEqual([p['site_ids'] for p in report['probe_schedule']['pairs']], pairs)
                self.assertEqual([s['scratch_gpr'] for s in report['sites'][:2]], [5, 0])

    def test_new_pair_does_not_steal_a_clock_from_an_existing_pair(self) -> None:
        ctrl = Control(stall=1)
        pressure = [(f'FADD R{i}, RZ, RZ', ctrl.apply(i)) for i in range(5)]
        body = [*pressure, pressure[0], ('NOP', encode_nop(ctrl)), *pressure,
                ('EXIT', encode_exit(7, False, ctrl))]
        sites = [StandaloneSite(pc, 'mark') for pc in (0, 80, 96, 112, 192)]

        def occupancy(image: Cubin) -> LaunchResources:
            return LaunchResources(8, image.register_count, 0, 0)

        _, report = self.splice_kernel(90, body, sites, register_count=7, attributes=(NvAttribute(3, 0x1B, 8),),
                                       probe_schedule='deferred', extra_registers='auto', occupancy=occupancy)
        self.assertEqual([p['site_ids'] for p in report['probe_schedule']['pairs']], [[2, 3], [4, 5]])
        self.assertIn(1, report['probe_schedule']['fallback'])

    def test_auto_rejects_a_candidate_and_emits_the_original_zero_growth_plan(self) -> None:
        ctrl = Control(stall=1)
        body = [(f'FADD R{i}, RZ, RZ', ctrl.apply(i)) for i in range(5)]
        body.append(('EXIT', encode_exit(7, False, ctrl)))
        sites = [StandaloneSite(0, 'first'), StandaloneSite(80, 'second')]
        attrs = (NvAttribute(3, 0x1B, 8),)
        original, base = self.splice_kernel(90, body, sites, register_count=7, attributes=attrs,
                                            probe_schedule='deferred')
        for candidate in (LaunchResources(7, 8, 0, 0), LaunchResources(8, 8, 0, 8), LaunchResources(8, 8, 128, 0),
                          LaunchResources(8, 7, 0, 0), None, OccupancyUnavailable('context changed')):
            def occupancy(image: Cubin) -> LaunchResources | None:
                if image.register_count == 7:
                    return LaunchResources(8, 7, 0, 0)
                if isinstance(candidate, OccupancyUnavailable):
                    raise candidate
                return candidate

            with self.subTest(candidate=candidate):
                words, report = self.splice_kernel(90, body, sites, register_count=7, attributes=attrs,
                                                   probe_schedule='deferred', extra_registers='auto', occupancy=occupancy)
                self.assertEqual(words, original)
                self.assertEqual(report['extra_registers'], 0)
                self.assertEqual(report['probe_schedule'], base['probe_schedule'])
                self.assertEqual(report['sites'], base['sites'])

    def test_auto_does_not_move_a_store_past_a_pending_load_wait(self) -> None:
        ctrl = Control(stall=1)
        sites = [StandaloneSite(32, 'first'), StandaloneSite(112, 'second')]
        attrs = (NvAttribute(3, 0x1B, 11),)
        # The first FADD waits for the LDS result. An immediate store can overlap that wait.
        body = [('LDS R0, [RZ]', Control(write_barrier=2).apply(0)), ('NOP', encode_nop(ctrl)),
                ('FADD R0, R0, RZ', Control(wait_mask=4).apply(1))]
        body += [(f'FADD R{i}, RZ, RZ', ctrl.apply(i)) for i in range(1, 5)]
        body.append(('EXIT', encode_exit(7, False, ctrl)))

        def occupancy(image: Cubin) -> LaunchResources:
            return LaunchResources(8, image.register_count, 0, 0)

        # Seven registers need +1, eight need separate lifetimes, nine already fit.
        cases = [(7, 0, 0, 0), (7, 4, 1, 1), (8, 0, 0, 0), (8, 4, 0, 1), (9, 0, 0, 1)]
        for count, earlier_wait, growth, pairs in cases:
            with self.subTest(count=count, earlier_wait=earlier_wait):
                body[1] = ('NOP', encode_nop(Control(wait_mask=earlier_wait)))
                _, report = self.splice_kernel(90, body, sites, register_count=count, attributes=attrs,
                                               probe_schedule='deferred', extra_registers='auto', occupancy=occupancy)
                self.assertEqual(report['extra_registers'], growth)
                self.assertEqual(len(report['probe_schedule']['pairs']), pairs)
                if growth:
                    self.assertEqual(report['register_selection']['candidate_blocks_per_sm'], 8)
                elif not pairs:
                    self.assertIn('scoreboard wait', report['register_selection']['reason'])
                else:
                    self.assertNotIn('tested_extra_registers', report['register_selection'])
        # An explicit experiment can still isolate the effect of moving this store.
        body[1] = ('NOP', encode_nop(ctrl))
        for count, growth in ((7, 1), (8, 0)):
            _, manual = self.splice_kernel(90, body, sites, register_count=count, attributes=attrs,
                                           probe_schedule='deferred', extra_registers=growth)
            self.assertEqual(len(manual['probe_schedule']['pairs']), 1)
            self.assertNotIn('register_selection', manual)

    def test_auto_keeps_zero_without_verified_static_headroom(self) -> None:
        ctrl = Control(stall=1)
        body = [(f'FADD R{i}, RZ, RZ', ctrl.apply(i)) for i in range(5)]
        body.append(('EXIT', encode_exit(7, False, ctrl)))
        sites = [StandaloneSite(0, 'first'), StandaloneSite(80, 'second')]
        limit = NvAttribute(3, 0x1B, 16)
        for attrs, reason in (((), 'no static register headroom'), ((limit,), 'launch occupancy unknown'),
                              ((limit, NvAttribute(1, 0x3E, 0)), 'cluster launch')):
            with self.subTest(reason=reason):
                _, report = self.splice_kernel(90, body, sites, register_count=7, attributes=attrs,
                                               probe_schedule='deferred', extra_registers='auto')
                self.assertEqual(report['extra_registers'], 0)
                self.assertEqual(report['register_selection']['reason'], reason)

    def test_dynamic_register_allocations_keep_their_original_entry_budget(self) -> None:
        ctrl = Control(stall=1)
        body = [('USETMAXREG.DEALLOC.CTAPOOL 0x18', ctrl.apply(1)),
                ('FADD R0, RZ, RZ', ctrl.apply(2)), ('EXIT', encode_exit(7, False, ctrl))]
        sites = [StandaloneSite(16, 'first'), StandaloneSite(32, 'second')]
        attrs = (NvAttribute(3, 0x1B, 64),)
        _, report = self.splice_kernel(90, body, sites, register_count=32, attributes=attrs,
                                       probe_schedule='deferred', extra_registers='auto')
        self.assertEqual(report['extra_registers'], 0)
        self.assertIn('USETMAXREG', report['register_selection']['reason'])
        with self.assertRaisesRegex(ValueError, 'USETMAXREG'):
            self.splice_kernel(90, body, sites, register_count=32, attributes=attrs, extra_registers=1)

    def test_more_gprs_do_not_resolve_a_shortage_of_predicates(self) -> None:
        ctrl = Control(stall=1)
        body = [(f'IADD3 R0, P{i}, RZ, RZ, RZ', ctrl.apply(i)) for i in range(7)]
        body.append(('EXIT', encode_exit(7, False, ctrl)))
        sites = [StandaloneSite(0, 'first'), StandaloneSite(112, 'second')]

        def occupancy(image: Cubin) -> LaunchResources:
            raise AssertionError('No additional pair is eligible')

        _, report = self.splice_kernel(90, body, sites, attributes=(NvAttribute(3, 0x1B, 20),),
                                       probe_schedule='deferred', extra_registers='auto', occupancy=occupancy)
        self.assertEqual(report['extra_registers'], 0)
        self.assertIn('predicates', report['probe_schedule']['fallback'][1])

    def test_auto_cannot_borrow_an_accumulator_at_the_second_clock(self) -> None:
        ctrl = Control(stall=2)
        body = [('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], RZ, !UPT', ctrl.apply(1)),
                ('HGMMA.64x64x16.F32.BF16 R32, gdesc[UR4], RZ, !UPT, gsb0', ctrl.apply(2)),
                ('WARPGROUP.DEPBAR.LE gsb0, 0x0', ctrl.apply(3)), ('EXIT', encode_exit(7, False, ctrl))]
        sites = [StandaloneSite(0, 'first'), StandaloneSite(16, 'second')]

        def occupancy(image: Cubin) -> LaunchResources:
            return LaunchResources(2, image.register_count, 0, 0)

        # R0..R63 hold the two accumulators at writeback. The clocks need R64 and R65.
        for limit, growth in ((67, 0), (68, 1)):
            with self.subTest(limit=limit):
                _, report = self.splice_kernel(90, body, sites, register_count=67, attributes=(NvAttribute(3, 0x1B, limit),),
                                               probe_schedule='deferred', extra_registers='auto', occupancy=occupancy)
                self.assertEqual(report['extra_registers'], growth)
                self.assertEqual(len(report['probe_schedule']['pairs']), int(growth > 0))
