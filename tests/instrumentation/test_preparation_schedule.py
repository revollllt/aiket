"""Check the pre-store dependency distances in emitted single-site sinks."""
from typing import cast

from aiket.isa import Control
from aiket.isa.emit import encode_exit
from aiket.placement.sites import StandaloneSite
from tests.fixtures.cubin import SpliceTestCase

ADD = ('FADD R0, R1, R2', Control(stall=4).apply(1))
END = ('EXIT', encode_exit(7, False, Control(stall=2)))
UNIFORM = StandaloneSite(0, 'index', payload_ur=4)


def first_sink(report: dict[str, object]) -> dict[str, int]:
    return cast(dict[str, list[dict[str, int]]], report['probe_schedule'])['sunk'][0]


class PreparationScheduleTests(SpliceTestCase):
    def test_emitted_distances_across_payload_paths(self) -> None:
        for arch in (90, 120):
            for site, copy in (
                (UNIFORM, True), (StandaloneSite(0, 'late', payload_register=6), True),
                (StandaloneSite(0, 'direct', payload_register=5), False),
                (StandaloneSite(0, 'snapshot', payload_register=0), False),
                (StandaloneSite(0, 'tag'), False),
            ):
                for stalls in ([4] * 16, [0, 1, 3, 5, 0, 4, 2, 1], [0] * 8, [1]):
                    with self.subTest(arch=arch, site=site.meaning, stalls=stalls):
                        body = [(ADD[0], Control(stall=s).apply(1)) for s in stalls]
                        words, report = self.splice_kernel(arch, [*body, END], [site], register_count=24,
                                                           probe_schedule='sink')
                        row = first_sink(report)
                        layout = cast(dict[str, dict[int, tuple[int, int]]], report['probe_layout'])['insertions']
                        clock, store = row['clock_pc'] // 16, row['store_pc'] // 16
                        elect = layout[row['elect_pc']][0] // 16
                        prep = row.get('prepare_before_pc', row['writeback_pc'])
                        start = layout[prep][0] // 16 + int(prep == row['elect_pc'])
                        tag = start + int(copy)
                        spacing = [Control.from_word(w).stall for w in words]
                        self.assertEqual(words[elect] & 0xfff, 0x82f)
                        self.assertEqual(words[store] & 0xfff, 0x986)
                        self.assertEqual(spacing[elect], row['elect_stall'])
                        self.assertEqual(spacing[tag:tag + 2], [1, row.get('offset_stall', 5)])
                        self.assertGreaterEqual(sum(spacing[clock:start]), 8 if copy else 6)
                        self.assertGreaterEqual(sum(spacing[elect:store]), 14)
                        self.assertGreaterEqual(sum(spacing[tag:store]), 6)
                        if len(stalls) == 16:
                            self.assertEqual((spacing[elect], spacing[tag + 1]), (1, 1))
                            self.assertLess(row['elect_pc'], prep)
                            self.assertLess(prep, row['writeback_pc'])
                        if sum(stalls) == 0:
                            self.assertNotIn('prepare_before_pc', row)
                            self.assertEqual(spacing[elect], 7 if copy else 8)

    def test_upper_register_reuse_blocks_early_copy_only(self) -> None:
        for arch in (90, 120):
            for site in (UNIFORM, StandaloneSite(0, 'late', payload_register=6)):
                _, ref = self.splice_kernel(arch, [ADD] * 16 + [END], [site], register_count=24,
                                            probe_schedule='sink')
                low = cast(list[dict[str, int]], ref['sites'])[0]['scratch_gpr']
                reuse = (f'MOV R{low + 1}, RZ', Control(stall=4).apply(2))
                _, report = self.splice_kernel(arch, [ADD] * 15 + [reuse, END], [site], register_count=24,
                                               probe_schedule='sink')
                row = first_sink(report)
                self.assertEqual(row['writeback_pc'], 16 * 16)
                self.assertNotIn('prepare_before_pc', row)
                self.assertEqual(row['elect_stall'], 1)

    def test_election_does_not_cross_original_predicate_access(self) -> None:
        for arch in (90, 120):
            for op in ('IADD3 R0, P0, PT, R1, R2, RZ', 'IADD3.X R0, PT, PT, R1, R2, RZ, P0, !PT'):
                body = [ADD] * 13 + [(op, Control(stall=1).apply(2)), ADD, ADD, END]
                _, report = self.splice_kernel(arch, body, [UNIFORM], register_count=24, probe_schedule='sink')
                row = first_sink(report)
                self.assertEqual(cast(list[dict[str, int]], report['sites'])[0]['guard_predicate'], 0)
                self.assertEqual(row['elect_pc'], 14 * 16)
                self.assertEqual(row['prepare_before_pc'], 15 * 16)
                self.assertEqual((row['elect_stall'], row['offset_stall']), (3, 1))

    def test_compact_retains_election_and_single_tag(self) -> None:
        for arch in (90, 120):
            _, report = self.splice_kernel(arch, [ADD] * 16 + [END], [UNIFORM], register_count=24,
                                           probe_schedule='sink', force_compact=True)
            row = first_sink(report)
            self.assertNotIn('prepare_before_pc', row)
            self.assertNotIn('offset_stall', row)
            self.assertEqual(row['elect_stall'], 2)
