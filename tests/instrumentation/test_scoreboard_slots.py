"""Probes keep away from scoreboard slots that an original instruction can still hold."""
from __future__ import annotations

from typing import cast

from aiket.instrumentation.schedule import PENDING_WAIT
from aiket.isa import Control
from aiket.isa.emit import encode_bra, encode_exit
from aiket.isa.hazards import held_slots, pending_register_holds
from aiket.isa.operands import decode_register_instruction
from aiket.placement.sites import StandaloneSite
from tests.fixtures.cubin import SpliceTestCase

Body = list[tuple[str, int]]

CTRL = Control(stall=4)
GUARD_P0 = 7 << 12  # Clearing the guard index selects P0.
ADD = ('FADD R4, R5, 0.03125', CTRL.apply(0x3d00000005047421))
ADD_WAITS = (ADD[0], Control(stall=4, wait_mask=1).apply(ADD[1]))
# The flush holds scoreboard 0 and names no register. The DEPBAR waits until the slot is empty.
FLUSH = ('UTMACMDFLUSH', Control(stall=2, read_barrier=0).apply(0x79b7))
DEPBAR = ('DEPBAR.LE SB0, 0x0', 0x000fc80000000000000080000000791a)
EXIT = ('EXIT', encode_exit(7, False, CTRL))
FLUSHED = [FLUSH, ADD, ADD, ADD, DEPBAR, ADD, EXIT]
A, B = StandaloneSite(16, 'A'), StandaloneSite(32, 'B')


def guarded(instruction: tuple[str, int]) -> tuple[str, int]:
    text, word = instruction
    return f'@P0 {text}', word & ~GUARD_P0


class ScoreboardSlotTests(SpliceTestCase):
    def probe_slots(self, body: Body, sites: list[StandaloneSite], *, arch: int = 90, schedule: str = 'immediate',
                    register_count: int = 10) -> tuple[set[int], dict[str, object]]:
        """Every slot that an inserted instruction holds or waits for, except in INIT at PC 0 and before an EXIT."""
        words, report = self.splice_kernel(arch, body, sites, probe_schedule=schedule, register_count=register_count)
        layout = cast(dict[str, dict[int, tuple[int, int]]], report['probe_layout'])
        controls = [Control.from_word(words[start // 16 + i]) for pc, (start, count) in layout['insertions'].items()
                    if pc and not body[pc // 16][0].endswith('EXIT') for i in range(count)]
        used = {slot for control in controls
                for slot in (control.read_barrier, control.write_barrier, *control.wait_slots) if slot < 6}
        return used, report

    def test_no_schedule_shares_the_slot_of_a_flush(self) -> None:
        commit = ('HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], gdesc[UR6], R0, gsb0', Control(stall=1).apply(0))
        wait_pair = [FLUSH, commit, ('WARPGROUP.DEPBAR.LE gsb0, 0x1', Control(stall=1).apply(2)), ADD, DEPBAR, EXIT]
        pair_sites = [StandaloneSite(32, 'wait', phase='start'), StandaloneSite(48, 'wait', phase='end')]
        for schedule, body, sites, placed in [
            ('immediate', FLUSHED, [A], None), ('deferred', FLUSHED, [A, B], 'pairs'),
            ('interleaved', FLUSHED, [A, B], 'pairs'), ('sink', FLUSHED, [A], 'sunk'),
            ('packed', wait_pair, pair_sites, 'pairs'),
        ]:
            with self.subTest(schedule=schedule):
                used, report = self.probe_slots(body, sites, schedule=schedule, register_count=48)
                self.assertEqual(used, {1})
                for site in cast(list[dict[str, object]], report['sites']):
                    self.assertEqual((site['scoreboard_slot'], site['reclaimed_scoreboard']), (1, False))
                if placed is not None:
                    # The schedule itself must apply. An immediate fallback would not test it.
                    self.assertEqual(len(cast(dict[str, list[object]], report['probe_schedule'])[placed]), 1)

    def test_a_clock_anchor_and_sm120_avoid_the_slot(self) -> None:
        for arch, site in [(90, StandaloneSite(16, 'anchor', phase='sync')), (120, A)]:
            with self.subTest(arch=arch):
                self.assertEqual(self.probe_slots(FLUSHED, [site], arch=arch)[0], {1})

    def test_only_an_unguarded_wait_releases_the_slot(self) -> None:
        for wait in (ADD_WAITS, DEPBAR):
            with self.subTest(wait=wait[0]):
                body = [FLUSH, guarded(wait), ADD, wait, ADD, EXIT]
                self.assertEqual(self.probe_slots(body, [B])[0], {1})
                self.assertEqual(self.probe_slots(body, [StandaloneSite(64, 'released')])[0], {0})
        # A nonzero count lets the wait pass while the flush still holds the slot.
        partial = [FLUSH, ('DEPBAR.LE SB0, 0x1', DEPBAR[1] | 1 << 32), ADD, DEPBAR, EXIT]
        self.assertEqual(self.probe_slots(partial, [B])[0], {1})

    def test_a_slot_held_on_one_path_is_occupied_after_the_join(self) -> None:
        skip = ('@P0 BRA 0x20', encode_bra(0, False, 0, 32, CTRL))
        self.assertEqual(self.probe_slots([skip, FLUSH, ADD, ADD, DEPBAR, EXIT], [StandaloneSite(48, 'join')])[0], {1})
        # The flush of one iteration can still be pending at the start of the next.
        loop = [ADD, ADD, FLUSH, ('@P0 BRA 0x10', encode_bra(0, False, 48, 16, CTRL)), DEPBAR, EXIT]
        self.assertEqual(self.probe_slots(loop, [A])[0], {1})

    def test_both_kinds_of_exit_avoid_the_slot(self) -> None:
        body = [FLUSH, ADD, ('@P0 EXIT', encode_exit(0, False, CTRL)), ADD, EXIT]
        _, report = self.probe_slots(body, [A])
        exits = cast(list[dict[str, object]], report['exits'])
        self.assertEqual([(row['kind'], row['scoreboard_slot']) for row in exits],
                         [('conditional_cold_stub', 1), ('unconditional_inline', 1)])

    def test_a_probe_reclaims_a_slot_only_when_all_six_are_held(self) -> None:
        producers = [(f'MUFU.EX2 R{slot}, R6', Control(write_barrier=slot).apply(0)) for slot in range(1, 6)]
        for held, expected in [(producers[:4], (5, False)), (producers, (0, True))]:
            with self.subTest(held=len(held) + 1):
                body = [FLUSH, *held, ADD, EXIT]
                words, report = self.splice_kernel(90, body, [StandaloneSite(16 * (len(held) + 1), 'mark')],
                                                   register_count=14)
                site = cast(list[dict[str, object]], report['sites'])[0]
                self.assertEqual((site['scoreboard_slot'], site['reclaimed_scoreboard']), expected)
                layout = cast(dict[str, dict[int, tuple[int, int]]], report['probe_layout'])
                start, _ = layout['insertions'][16 * (len(held) + 1)]
                self.assertEqual(Control.from_word(words[start // 16]).wait_mask, int(expected[1]))

    def test_a_sunk_store_does_not_pass_the_wait_for_a_flush(self) -> None:
        body = [FLUSH, ADD, ADD_WAITS, ADD, ADD, EXIT]
        _, report = self.probe_slots(body, [B], schedule='sink', register_count=16)
        schedule = cast(dict[str, dict[int, str]], report['probe_schedule'])
        self.assertEqual(schedule['fallback'], {1: PENDING_WAIT})
        self.assertFalse(schedule['sunk'])

    def test_a_depbar_empties_the_slot_and_keeps_its_registers_reserved(self) -> None:
        load = ('LDG.E R2, desc[UR4][R8.64]', Control(write_barrier=0).apply(0))
        rows = [decode_register_instruction(16 * i, word, text) for i, (text, word) in enumerate([load, DEPBAR, EXIT])]
        successors = {0: {16}, 16: {32}, 32: set()}
        self.assertEqual(held_slots(rows, successors), {0: frozenset(), 16: {(0, 0)}, 32: frozenset()})
        self.assertIn((0, 'R2'), pending_register_holds(rows)[32].writes)
