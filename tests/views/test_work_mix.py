"""Compare the summary of every CTA with the intervals that the same export holds."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import cast
import unittest

from aiket.analysis.work_kind import WorkKinds
from aiket.timeline.capture import captures_from_dir
from aiket.views.report import export_report
from aiket.views.work_mix import KINDS, LEVELS, MAX_SLICES, WorkMix
from tests.analysis.test_findings import BARRIER, CAPACITY, EPOCH, sass_table
from tests.fixtures.capture import warp_slab

BODY = ['FADD R1, R1, R2', 'STG.E [R4], R1', BARRIER, 'MOV R1, R2', 'EXIT']
Warp = tuple[int, int, list[tuple[int, int]]]


class WorkMixTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def save(self, warps: list[Warp], per_cta: int) -> None:
        """Every warp is an entry, an exit and (site ID, time) events, all in launch-relative ns. Exit 0 means none."""
        raw = b''.join(warp_slab(CAPACITY, number // per_cta, (EPOCH + entry, 100 + entry),
                                 (EPOCH + exit, 100 + exit) if exit else (0, 0), [(site, 100 + ns, 0) for site, ns in events])
                       for number, (entry, exit, events) in enumerate(warps))
        sites = [dict(site_id=n, name=f's{n}', phase='mark', original_pc=16 * (n - 1)) for n in range(1, 5)]
        (self.root / 'trace.bin').write_bytes(raw)
        (self.root / 'patched.json').write_text(json.dumps(dict(
            sites=sites, sass=sass_table(BODY), kernel='k', backend='standalone_sm_clock', capacity_per_warp=CAPACITY,
            warp_slab_bytes=32 + 8 * CAPACITY, warp_header_bytes=32, warp_record_bytes=8)))
        (self.root / 'launch.json').write_text(json.dumps(dict(grid=[len(warps) // per_cta, 1, 1], block=[32 * per_cta, 1, 1])))

    def exported(self) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
        output = self.root / 'view.aiket.jsonl.gz'
        export_report(self.root, output)
        with gzip.open(output, 'rt', encoding='utf-8') as stream:
            found = dict(json.loads(line) for line in stream if line.startswith('["'))
        return cast(list[dict[str, object]], found['capture-data'])[0], found

    def test_shares_match_the_recorded_intervals(self) -> None:
        # The second CTA starts later, and its second warp exits before the first. The third never exits.
        self.save([(0, 9007, [(1, 107), (2, 2300), (3, 2311), (4, 9003)]), (40, 9000, [(1, 50), (2, 5000)]),
                   (3007, 20_000, [(3, 3009), (4, 19_000)]), (3007, 10_000, [(2, 3500), (3, 3507), (4, 9000)]),
                   (0, 0, [(1, 100), (2, 2300)]), (0, 0, [])], 2)
        launch, found = self.exported()
        width, tasks = cast(int, launch['mix_ns']), cast(dict[str, dict[str, str]], launch['tasks'])
        self.assertEqual({task['work_kind'] for task in tasks.values()}, {'compute', 'move', 'wait'})
        self.assertLess(20_000 // width, MAX_SLICES)
        blocks = cast(list[dict[str, object]], launch['blocks'])
        self.assertIsNone(blocks[2]['mix'])
        for block in blocks[:2]:
            entry, exit = cast(int, block['entry']), cast(int, block['exit'])
            first, text = cast(tuple[int, str], block['mix'])
            slices = range(first, first + len(text) // len(KINDS))
            spent = {(number, kind): 0 for number in slices for kind in KINDS}
            for row in cast(dict[str, list[dict[str, list[list[int]]]]], found[cast(str, block['id'])])['rows']:
                for (begin, start, *_), (end, stop, *_) in zip(row['events'], row['events'][1:]):
                    for number in range(begin // width, (end - 1) // width + 1):
                        spent[number, tasks[f'{start}:{stop}']['work_kind']] += (
                            min(end, (number + 1) * width) - max(begin, number * width))
            levels = iter(text)
            for (number, kind), ns in spent.items():
                alive = 2 * (min((number + 1) * width, exit) - max(number * width, entry))
                self.assertEqual(LEVELS.index(next(levels)), round(63 * ns / alive), (number, kind))

    def test_the_page_reads_the_same_kinds_and_levels(self) -> None:
        views = Path(__file__).parents[2] / 'aiket' / 'views'
        kinds = (views / 'style.html').read_text().split('const WORK_KINDS = [')[1].split('];')[0]
        self.assertEqual(tuple(re.findall(r"\['(\w+)'", kinds)), KINDS)
        self.assertEqual((views / 'hierarchy.html').read_text().count(f"[...'{LEVELS}']"), 1)

    def test_many_ctas_at_once_get_longer_slices(self) -> None:
        for number, slices in ((1, MAX_SLICES), (1024, 512)):
            self.save([(0, 1_000_000, [(1, 100), (2, 2300)])] * number, 1)
            with captures_from_dir(self.root)[0].scan() as scan:
                mix = WorkMix(scan, WorkKinds(scan.report, None, set()))
                self.assertAlmostEqual(1_000_000 / mix.slice_ns, slices, delta=2)

    def test_a_launch_without_exits_has_no_summary(self) -> None:
        self.save([(0, 0, [(1, 100), (2, 900_000)])], 1)
        launch, _ = self.exported()
        self.assertIsNone(cast(list[dict[str, object]], launch['blocks'])[0]['mix'])


if __name__ == '__main__':
    unittest.main()
