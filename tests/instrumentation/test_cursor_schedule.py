"""Post-store scheduling must preserve source holds and both cursor dependencies."""
from typing import cast

from aiket.isa import Control
from aiket.isa.emit import encode_bra, encode_exit
from aiket.placement.sites import StandaloneSite
from tests.fixtures.cubin import SpliceTestCase

ADD = ('FADD R0, R1, R2', Control(stall=4).apply(1))
END = ('EXIT', encode_exit(7, False, Control(stall=2)))
SITE = StandaloneSite(0, 'index', payload_ur=4)
PREFIX = [ADD] * 16


def first_sink(report: dict[str, object]) -> dict[str, int]:
    return cast(dict[str, list[dict[str, int]]], report['probe_schedule'])['sunk'][0]


class CursorScheduleTests(SpliceTestCase):
    def test_distances_and_controls_in_emitted_code(self) -> None:
        for arch in (90, 120):
            for site in (SITE, StandaloneSite(0, 'bits', payload_register=0), StandaloneSite(0, 'tag')):
                for stalls in ([4] * 7 + [1], [1, 5, 0, 2, 7, 4, 6, 3], [2, 1, 1]):
                    with self.subTest(arch=arch, site=site.meaning, stalls=stalls):
                        tail = [('IADD3 R0, PT, PT, R1, R2, RZ', Control(stall=s).apply(2)) for s in stalls]
                        words, report = self.splice_kernel(arch, [*PREFIX, *tail, END], [site],
                                                           register_count=24, probe_schedule='sink')
                        row = first_sink(report)
                        layout = cast(dict[str, dict[int, tuple[int, int]]], report['probe_layout'])['insertions']
                        store = row['store_pc'] // 16
                        slot = Control.from_word(words[store]).read_barrier
                        wait = layout[row['wait_before_pc']][0] // 16
                        if row['wait_before_pc'] == row['writeback_pc']:
                            wait = store + 1
                        advance = layout[row['advance_before_pc']][0] // 16
                        if row['advance_before_pc'] == row['wait_before_pc']:
                            advance = wait + 1
                        self.assertEqual(Control.from_word(words[wait]).wait_mask, 1 << slot)
                        self.assertEqual((words[wait] >> 12) & 15, 7)
                        self.assertEqual((words[advance] >> 12) & 15, 8 | ((words[wait] >> 81) & 7))
                        self.assertEqual(Control.from_word(words[wait]).stall, row['compare_stall'])
                        self.assertEqual(Control.from_word(words[advance]).stall, row['advance_stall'])
                        self.assertGreaterEqual(sum(Control.from_word(w).stall for w in words[wait:advance]), 13)
                        end = store + 3 + len(tail)
                        self.assertGreaterEqual(sum(Control.from_word(w).stall for w in words[advance:end]), 6)
                        if sum(stalls) == 29:
                            self.assertEqual((wait - store, advance - wait), (4, 4))
                            self.assertEqual((row['compare_stall'], row['advance_stall']), (1, 1))

    def test_wait_precedes_source_clobber_and_slot_reuse(self) -> None:
        for arch in (90, 120):
            _, ref = self.splice_kernel(arch, [*PREFIX, *([ADD] * 12), END], [SITE],
                                        register_count=24, probe_schedule='sink')
            meta, = cast(list[dict[str, int]], ref['sites'])
            low, slot = meta['scratch_gpr'], meta['scoreboard_slot']
            for hazard in [
                (f'MOV R{low}, RZ', Control(stall=4).apply(2)),
                (f'MOV R{low + 1}, RZ', Control(stall=4).apply(2)),
                (f'MOV.64 R{low}, R8', Control(stall=4).apply(2)),
                (ADD[0], Control(stall=4, wait_mask=1 << slot).apply(2)),
                ('LDS R12, [R8]', Control(stall=4, write_barrier=slot).apply(2)),
                ('LDS R12, [R8]', Control(stall=4, read_barrier=slot).apply(2)),
            ]:
                with self.subTest(arch=arch, hazard=hazard):
                    body = [*PREFIX, ADD, hazard, *([ADD] * 10), END]
                    _, report = self.splice_kernel(arch, body, [SITE], register_count=24, probe_schedule='sink')
                    row = first_sink(report)
                    self.assertEqual(row['wait_before_pc'], row['writeback_pc'] + 16)
                    self.assertGreater(row['advance_before_pc'], row['wait_before_pc'])

    def test_cut_before_other_probe_or_side_entry(self) -> None:
        for arch in (90, 120):
            for side in (False, True):
                body = [*PREFIX, *([ADD] * 12)]
                boundary = 19 * 16
                sites = [SITE]
                if side:
                    body.append(('@P1 BRA 0x130', encode_bra(1, False, len(body) * 16, boundary, Control(stall=5))))
                else:
                    sites.append(StandaloneSite(boundary, 'next'))
                _, report = self.splice_kernel(arch, [*body, END], sites, register_count=24, probe_schedule='sink')
                row = first_sink(report)
                self.assertLess(row['advance_before_pc'], boundary)
                self.assertLessEqual(row['wait_before_pc'], row['advance_before_pc'])
                self.assertGreaterEqual(row['compare_stall'] + row['advance_stall'], 19 - 12)

    def test_zero_credit_or_unsupported_suffix_keeps_original_controls(self) -> None:
        for arch in (90, 120):
            for compact, first in [(True, ADD), (False, ('BAR.SYNC 0x0', Control(stall=6).apply(2))),
                                   (False, ('@P2 FADD R0, R1, R2', ADD[1])), (False, END)]:
                body = [*PREFIX, first, *([ADD] * 8), END] if first != END else [*PREFIX, END]
                words, report = self.splice_kernel(arch, body, [SITE], register_count=24,
                                                   probe_schedule='sink', force_compact=compact)
                row = first_sink(report)
                self.assertNotIn('wait_before_pc', row)
                store = row['store_pc'] // 16
                ctrl = Control.from_word(words[store + 1])
                self.assertEqual(ctrl.wait_mask, 1 << Control.from_word(words[store]).read_barrier)
                if not compact:
                    self.assertEqual((ctrl.stall, Control.from_word(words[store + 2]).stall), (13, 6))
