"""Rank unusual intervals of synthetic launches read through the real slab decoder."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple, cast
import unittest

from aiket.__main__ import collect_and_write_outputs
from aiket.analysis.agent_summary import build_agent_summary
from aiket.analysis.findings import summarize_findings
from aiket.placement.auto_sites import discover_auto_sites_from_listing
from aiket.timeline.capture import captures_from_dir
from aiket.views.report import export_report
from tests.fixtures.capture import warp_slab
from tests.fixtures.sass import assemble

# A present-day GLOBALTIMER value. A float cannot hold it to the nanosecond.
EPOCH = 1_780_000_000_000_000_000
CAPACITY = 16
BARRIER = 'BAR.SYNC.DEFER_BLOCKING 0x0'
POLL = 'SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR5+0x80], R9'
TEST = 'SYNCS.PHASECHK.TRANS64 P0, [UR5+0x80], R9'
LOAD = 'UTMALDG.4D [UR8], [UR26], desc[UR34]'
MMA = 'HGMMA.64x128x16.F32.BF16 R24, gdesc[UR4], R24, gsb0'

Item = dict[str, object]


class Cta(NamedTuple):
    """One CTA in launch-relative ns. Each warp is a list of (site ID, ns) events, or None if it was not recorded."""

    warps: Sequence[Sequence[tuple[int, int]] | None] = ((),)
    entry: int = 0
    exit: int = 100_000


def sass_table(body: list[str]) -> dict[str, object]:
    _, text = assemble(body)
    words = {str(pc): [f'{int.from_bytes(text[pc:pc + 16], "little"):032x}', 0] for pc in range(0, len(text), 16)}
    return dict(version=1, instructions={str(i * 16): row for i, row in enumerate(body)},
                encoding=dict(version=1, words=words, pending={}, forms=[dict(
                    fields=[], pipeline='', asynchronous=False, deferred_barrier='pass',
                    reuse_mask=None, scheduling_mark=None)]))


def pair_report(*names: str) -> dict[str, object]:
    """Two sites around one barrier for each name, with math between the pairs."""
    body: list[str] = []
    sites = []
    for name in names:
        for phase in ('start', 'end'):
            sites.append(dict(site_id=len(sites) + 1, name=name, phase=phase, original_pc=len(body) * 16))
            body.append(BARRIER if phase == 'start' else 'FADD R1, R1, R2')
    return dict(sites=sites, sass=sass_table([*body, 'EXIT']))


def between(body: list[str]) -> dict[str, object]:
    """Sites 1 and 2 enclose the body. Its branch targets are instruction indices."""
    body = [*body, 'MOV R1, R2', 'EXIT']
    return dict(sites=[dict(site_id=1, name='load', phase='start', original_pc=0),
                       dict(site_id=2, name='load', phase='end', original_pc=16 * (len(body) - 2))], sass=sass_table(body))


class FindingsTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def save(self, ctas: Sequence[Cta], report: Mapping[str, object], *, sms: Sequence[int] | None = None,
             tag: str = '', capacity: int = CAPACITY, rate: int = 1) -> None:
        """Write a launch whose SM clocks advance ``rate`` cycles per ns."""
        width = len(ctas[0].warps)
        raw = b''.join(
            bytes(32 + 8 * capacity) if events is None else warp_slab(
                capacity, sm, (EPOCH + cta.entry, 100 + rate * cta.entry), (EPOCH + cta.exit, 100 + rate * cta.exit),
                [(site, 100 + rate * ns, 0) for site, ns in events])
            for sm, cta in zip(sms or range(len(ctas)), ctas) for events in cta.warps)
        launch = dict(grid=[len(ctas), 1, 1], block=[32 * width, 1, 1], **({'rank': int(tag)} if tag else {}))
        folder = self.root / 'ranks' if tag else self.root
        folder.mkdir(exist_ok=True)
        (self.root / 'patched.json').write_text(json.dumps(dict(
            report, kernel='k', backend='standalone_sm_clock', capacity_per_warp=capacity,
            warp_slab_bytes=32 + 8 * capacity, warp_header_bytes=32, warp_record_bytes=8)))
        (folder / f'trace{"_" * bool(tag)}{tag}.bin').write_bytes(raw)
        (folder / f'launch{"_" * bool(tag)}{tag}.json').write_text(json.dumps(launch))

    def findings(self, ctas: Sequence[Cta], report: Mapping[str, object], *, sms: Sequence[int] | None = None,
                 capacity: int = CAPACITY, rate: int = 1) -> tuple[list[Item], dict[str, str]]:
        self.save(ctas, report, sms=sms, capacity=capacity, rate=rate)
        with captures_from_dir(self.root)[0].scan() as scan:
            found = summarize_findings(scan)
        self.assertEqual(found['version'], 1)
        items = cast(list[Item], found['items'])
        for row in cast(list[dict[str, object]], found['skipped']):
            self.assertEqual(row['checked'], not str(row['reason']).startswith('Not checked: '))
        skipped = {row['kind']: row['reason'] for row in cast(list[dict[str, str]], found['skipped'])}
        kinds = {item['kind'] for item in items} | skipped.keys()
        self.assertLessEqual({'late_cta', 'uneven_sm'}, kinds)
        self.assertLessEqual(kinds, {'late_cta', 'compute_gap', 'long_wait', 'uneven_sm'})
        self.assertFalse({item['kind'] for item in items} & skipped.keys())
        return items, skipped

    def archived(self, **options: object) -> list[dict[str, object]]:
        """The findings of every launch in an exported archive."""
        output = self.root / 'view.aiket.jsonl.gz'
        export_report(self.root, output, **options)
        found: list[dict[str, object]] = []

        def collect(value: object) -> None:
            if isinstance(value, dict):
                # The async analysis of a CTA has its own list with this name.
                if isinstance(value.get('findings'), dict):
                    found.append(value['findings'])
                for child in value.values():
                    collect(child)
            elif isinstance(value, list):
                for child in value:
                    collect(child)

        with gzip.open(output, 'rt', encoding='utf-8') as stream:
            for line in stream:
                collect(json.loads(line))
        return found

    def test_wait_in_every_cta_is_not_a_finding_but_one_unusual_wait_is(self) -> None:
        # W0 waits 60 us in every CTA by design. W1 usually waits 200 ns.
        ctas = [Cta([[(1, 1000), (2, 61_000)], [(3, 2000), (4, 2200)]]) for _ in range(8)]
        ctas[5] = Cta([[(1, 1000), (2, 61_000)], [(3, 2000), (4, 2200), (3, 70_000), (4, 73_000)]])
        items, skipped = self.findings(ctas, pair_report('dispatch', 'ready'))
        item, = items
        self.assertEqual({key: item[key] for key in item if key not in ('detail', 'check', 'reason', 'grade')}, dict(
            kind='long_wait', title='Long wait', observed_ns=3000, observed_cycles=3000, typical_ns=200, excess_ns=2800,
            exit_lag_ns=0,
            range=[70_000, 73_000], sm=5, cta=[5, 0, 0], warps=[1], event=[1, 2, 3]))
        self.assertIn('W1 of CTA 5,0,0 waits 3.00 µs (3,000 cycles) in ready', item['detail'])
        self.assertIn('the median CTA is 200 ns', item['detail'])
        self.assertEqual(skipped['late_cta'], 'Checked 8 CTAs. The last exit is within their usual spread.')

    def test_a_kind_that_the_code_can_never_show_is_left_out(self) -> None:
        ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(8)]
        for body, kinds in ((['FADD R1, R1, R2'], set()), (['FADD R1, R1, R2', BARRIER], {'long_wait'}),
                            # A loop could poll this address.
                            (['LDG.E R3, [R4]'], {'long_wait'}), ([MMA], {'compute_gap'}),
                            ([MMA, BARRIER], {'compute_gap', 'long_wait'}),
                            # An SM120 MMA is synchronous, so it has no window that could leave a gap.
                            (['QMMA.16816.F32 R24, R4, R8, R24', BARRIER], {'long_wait'})):
            with self.subTest(body=body):
                _, skipped = self.findings(ctas, between(body))
                self.assertEqual(skipped.keys() - {'late_cta', 'uneven_sm'}, kinds)
        # Without recorded code, nothing proves that the kernel has no WGMMA and no wait.
        _, skipped = self.findings(ctas, dict(between(['FADD R1, R1, R2']), sass=None))
        self.assertIn('no async bindings', skipped['compute_gap'])
        self.assertIn('long_wait', skipped)

    def test_the_largest_costs_are_ranked_when_every_cta_is_alike(self) -> None:
        # Each warp lives 100 us. It spends 30 us in ready, 10 us in drain and 20 us between them.
        ctas = [Cta([[(1, 0), (2, 30_000), (3, 50_000), (4, 60_000)]] * 2) for _ in range(8)]
        ctas[6] = Cta([[(1, 0), (2, 30_000), (3, 50_000), (4, 60_000)], [(1, 0), (2, 30_008), (3, 50_000), (4, 60_000)]])
        self.save(ctas, pair_report('ready', 'drain'), rate=2)
        with captures_from_dir(self.root)[0].scan() as scan:
            found = summarize_findings(scan)
        self.assertEqual((found['items'], found['incomplete']), ([], None))
        rows = cast(list[Item], found['largest'])
        self.assertEqual([(row['title'], row['share'], row['count'], row['mean_ns'], row['mean_cycles']) for row in rows],
                         [('ready', 0.3, 16, 30_000, 60_001), ('ready → drain', 0.2, 16, 20_000, 39_999),
                          ('drain', 0.1, 16, 10_000, 20_000)])
        self.assertEqual(rows[0]['detail'], '16 intervals in ready, 60,001 cycles on average.')
        self.assertEqual((rows[0]['check'], rows[0]['cta'], rows[0]['sm'], rows[0]['event'], rows[0]['range']),
                         ('The longest is on W1 of CTA 6,0,0.', [6, 0, 0], 6, [1, 0, 1], [0, 30_008]))
        self.assertIn('between ready and drain', rows[1]['detail'])

    def test_spread_and_clock_resolution_drop_trivial_waits(self) -> None:
        def waits(*lengths: int) -> list[Cta]:
            return [Cta([[(1, 1000), (2, 1000 + ns)]]) for ns in lengths]

        report = pair_report('ready')
        # Two timer ticks separate nothing, even when every other CTA agrees exactly.
        items, skipped = self.findings(waits(*[200] * 7, 264), report)
        self.assertEqual(items, [])
        self.assertEqual(skipped['long_wait'], 'Checked the longest waits of 8 CTAs. None is unusually long.')
        self.assertEqual(len(self.findings(waits(*[200] * 7, 265), report)[0]), 1)
        # The longest wait of a widely spread group is not unusual.
        self.assertEqual(self.findings(waits(*range(200, 1800, 200)), report)[0], [])

    def test_late_cta_and_idle_sm(self) -> None:
        ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(8)]
        ctas[3] = Cta([[(1, 1000), (2, 1200), (3, 100_500), (4, 106_000)]], exit=107_008)
        ctas[6] = Cta([[(1, 1000), (2, 1200)]], exit=96_000)
        items, _ = self.findings(ctas, pair_report('ready', 'drain'))
        late, idle = items
        self.assertEqual((late['kind'], late['cta'], late['sm'], late['range'], late['observed_ns'], late['typical_ns'],
                          late['observed_cycles'], late['event']),
                         ('late_cta', [3, 0, 0], 3, [100_000, 107_008], 7008, 0, None, [0, 2, 3]))
        self.assertIn('W0 spends 5.50 µs of that time in drain', late['check'])
        self.assertEqual((idle['kind'], idle['cta'], idle['sm'], idle['range'], idle['observed_ns'], idle['event']),
                         ('uneven_sm', [6, 0, 0], 6, [96_000, 100_000], 4000, None))

    def test_one_stretch_of_time_is_listed_once(self) -> None:
        # The wait makes its CTA late, so the shorter late exit repeats it.
        ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(8)]
        ctas[2] = Cta([[(1, 98_000), (2, 106_000)]], exit=106_016)
        items, skipped = self.findings(ctas, pair_report('ready'))
        self.assertEqual([(item['kind'], item['excess_ns']) for item in items], [('long_wait', 7800)])
        self.assertIn('repeat the same time', skipped['late_cta'])
        # SM 3 waits for its second CTA, which therefore exits last.
        ctas = [Cta() for _ in range(9)]
        ctas[3], ctas[8] = Cta(exit=40_000), Cta(entry=60_000, exit=107_008)
        items, skipped = self.findings(ctas, dict(sites=[]), sms=[0, 1, 2, 3, 4, 5, 6, 7, 3])
        self.assertEqual([(item['kind'], item['sm'], item['cta'], item['range']) for item in items],
                         [('uneven_sm', 3, [3, 0, 0], [40_000, 60_000])])
        self.assertIn('repeat the same time', skipped['late_cta'])
        # Peers stalled together at the same sites are one event. The text counts them.
        ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(12)]
        ctas[4] = Cta([[(1, 5000), (2, 9000)]])
        ctas[7] = Cta([[(1, 5100), (2, 8900)]])
        items, _ = self.findings(ctas, pair_report('ready'))
        self.assertEqual([item['cta'] for item in items], [[4, 0, 0]])
        self.assertIn('compare it with CTA 7,0,0, unusually long at the same time', items[0]['check'])

    def test_a_wait_says_whether_its_cta_finished_late(self) -> None:
        for end, lag in ((100_000, 0), (104_000, 4000)):
            ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(8)]
            ctas[5] = Cta([[(1, 1000), (2, 9000)]], exit=end)
            items, _ = self.findings(ctas, pair_report('ready'))
            self.assertEqual({item['kind']: item['exit_lag_ns'] for item in items}['long_wait'], lag)
            self.assertTrue(all(item['exit_lag_ns'] is None for item in items if item['kind'] != 'long_wait'))

    def test_limits_distinct_ctas_and_ties(self) -> None:
        ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(16)]
        # Three equal waits at different times. The same CTA also holds a second, shorter one elsewhere.
        for index, start in ((9, 20_000), (4, 40_000), (12, 60_000)):
            ctas[index] = Cta([[(1, start), (2, start + 5000), (3, 80_000), (4, 84_000)]])
        ctas[13] = Cta([[(1, 1000), (2, 1200)]], exit=103_008)
        ctas[14] = Cta([[(1, 1000), (2, 1200)]], exit=95_008)
        report = pair_report('ready', 'drain')
        items, _ = self.findings(ctas, report)
        self.assertEqual([(item['kind'], item['cta']) for item in items], [
            ('uneven_sm', [14, 0, 0]), ('long_wait', [4, 0, 0]), ('long_wait', [9, 0, 0]), ('late_cta', [13, 0, 0])])
        excess = [cast(int, item['excess_ns']) for item in items]
        self.assertEqual(excess, sorted(excess, reverse=True))
        self.assertEqual(items, self.findings(ctas, report)[0])

    def test_too_few_peers(self) -> None:
        for number in (1, 3):
            with self.subTest(number=number):
                ctas = [Cta([[(1, 1000), (2, 1200 + 5000 * index)]], exit=100_000 + 5000 * index)
                        for index in range(number)]
                items, skipped = self.findings(ctas, pair_report('ready'))
                self.assertEqual(items, [])
                noun = 'CTA' if number == 1 else 'CTAs'
                for kind in ('late_cta', 'long_wait'):
                    self.assertIn(f'Not checked: {number} {noun} ', skipped[kind])
                    self.assertIn('needs 4', skipped[kind])
        # Several CTAs on one SM still leave no other SM to compare with.
        ctas = [Cta([[]], entry=1000 * index, exit=100_000 + 1000 * index) for index in range(6)]
        _, skipped = self.findings(ctas, pair_report('ready'), sms=[7] * 6)
        self.assertEqual(skipped['uneven_sm'], 'Not checked: 1 SM ran CTAs, and a comparison needs 4.')

    def test_partial_captures_lower_the_claim(self) -> None:
        ctas = [Cta([[(1, 1000), (2, 1200)], []]) for _ in range(8)]
        ctas[1] = Cta([[(1, 1000), (2, 1200)], None])
        ctas[3] = Cta([[(1, 1000), (2, 1200)], []], exit=107_008)
        items, skipped = self.findings(ctas, pair_report('ready'))
        late, = items
        self.assertEqual((late['kind'], late['grade'], late['reason']),
                         ('late_cta', 'bounded', 'The lifetimes of 1 CTA are incomplete, so a later exit is possible'))
        self.assertIn('the lifetimes of 1 CTA are incomplete', skipped['uneven_sm'])

    def test_overflowed_warps_are_not_compared(self) -> None:
        ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(8)]
        self.save(ctas, pair_report('ready'))
        path = self.root / 'trace.bin'
        slab = 32 + 8 * CAPACITY
        raw = bytearray(path.read_bytes())
        full = [(1 + order % 2, 100 + 1000 * (order + 1), 0) for order in range(CAPACITY)]
        raw[5 * slab:6 * slab] = warp_slab(CAPACITY, 5, (EPOCH, 100), (EPOCH + 100_000, 100_100), full)
        path.write_bytes(raw)
        with captures_from_dir(self.root)[0].scan() as scan:
            overflowed = [warp.cta for warp in scan.warps(include_events=True) if warp.overflow or warp.unmatched]
            skipped = {row['kind']: row['reason'] for row in cast(list[dict[str, str]], summarize_findings(scan)['skipped'])}
            found = summarize_findings(scan)
        self.assertEqual(found['incomplete'], '1 of 8 warps filled their buffer, so part of what they did was not recorded. '
                                              'Try a larger --capacity.')
        # The other seven warps recorded one interval each.
        self.assertEqual([row['count'] for row in cast(list[Item], found['largest'])], [7])
        self.assertEqual(overflowed, [(5, 0, 0)])
        self.assertEqual(skipped['long_wait'], 'Checked the longest waits of 7 CTAs. None of those is unusually long. '
                                               'Incomplete records from 1 of 8 warps were not compared.')

    def test_every_wait_is_compared_even_next_to_loads(self) -> None:
        ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(8)]
        ctas[5] = Cta([[(1, 1000), (2, 51_000)]])
        for body, title in [(['NOP', POLL, '@!P0 BRA 1', 'LDS R3, [R4]'], 'Long wait'),
                            ([POLL, LOAD, 'STS [R4], R3'], 'Long wait or TMA')]:
            with self.subTest(body=body):
                item, = self.findings(ctas, between(body))[0]
                self.assertEqual((item['title'], item['cta'], item['observed_ns']), (title, [5, 0, 0], 50_000))
        # One test of a phase returns at once. The loads after it are the work.
        items, skipped = self.findings(ctas, between([TEST, 'LDS R3, [R4]']))
        self.assertEqual(items, [])
        self.assertIn('no two adjacent probes hold only a wait', skipped['long_wait'])

    def test_waits_that_cannot_be_compared_are_counted(self) -> None:
        # Two CTAs also wait in drain, on two warps. Nothing says whether those waits are unusual.
        ctas = [Cta([[(1, 1000), (2, 1200)]] * 2) for _ in range(8)]
        ctas[2] = ctas[3] = Cta([[(1, 1000), (2, 1200), (3, 2000), (4, 60_000)]] * 2)
        _, skipped = self.findings(ctas, pair_report('ready', 'drain'))
        self.assertEqual(skipped['long_wait'],
                         'Checked the longest waits of 8 CTAs. None of those is unusually long. 2 of 4 waits were not '
                         'compared, because fewer than 4 CTAs recorded the same probes on the same warp.')
        # The code from site 2 back to site 1 is not on any recorded path.
        ctas = [Cta([[(1, 1000), (2, 1200), (1, 2000), (2, 2200)]]) for _ in range(8)]
        _, skipped = self.findings(ctas, pair_report('ready'))
        self.assertIn('None of those is unusually long. 1 more pair of adjacent probes may hold a wait',
                      skipped['long_wait'])
        report = dict(pair_report('ready'), sass=None)
        self.assertIn('Not checked: the code between 2 pairs of adjacent probes is not known',
                      self.findings(ctas, report)[1]['long_wait'])

    def test_an_interval_gives_its_cycles_beside_the_converted_time(self) -> None:
        ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(8)]
        ctas[5] = Cta([[(1, 1000), (2, 4000)]])
        item, = self.findings(ctas, pair_report('ready'), rate=2)[0]
        self.assertEqual((item['observed_ns'], item['observed_cycles']), (3000, 6000))
        self.assertIn('3.00 µs (6,000 cycles)', item['detail'])

    def test_a_late_cta_is_no_better_than_the_interval_it_names(self) -> None:
        ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(8)]
        ctas[3] = Cta([[(1, 100_500), (2, 106_000)]], exit=107_008)
        report = pair_report('ready')
        late = next(item for item in self.findings(ctas, report)[0] if item['kind'] == 'late_cta')
        self.assertEqual(late['grade'], 'unknown')
        self.assertIn('the interval of W0 is unknown. No barrier audit for this probe', cast(str, late['reason']))
        audited = dict(report, arch=90, sites=[dict(site, window_shift_insns=0) for site in cast(list[Item], report['sites'])])
        late = next(item for item in self.findings(ctas, audited)[0] if item['kind'] == 'late_cta')
        self.assertEqual((late['grade'], late['reason']), ('measured', None))

    def wgmma_report(self) -> dict[str, object]:
        body = [MMA, 'WARPGROUP.DEPBAR.LE gsb0, 0x0', 'NOP', '@P0 BRA 0', 'EXIT']
        listing, text = assemble(body)
        report = discover_auto_sites_from_listing(listing, 'test', text, mode='async', max_ranges=8)
        self.assertEqual([(site['site_id'], site['name']) for site in cast(list[dict[str, object]], report['sites'])],
                         [(1, 'wgmma_wait_0'), (2, 'wgmma_wait_0'), (3, 'wgmma_first_0')])
        return dict(report, sass=sass_table(body))

    def test_compute_gap_between_wgmma_windows(self) -> None:
        def cta(*starts: int) -> Cta:
            events = [(site, start + offset) for start in starts for site, offset in ((3, 0), (1, 100), (2, 500))]
            return Cta([events] * 4)

        ctas = [cta(1000, 2000, 3000) for _ in range(8)]
        ctas[6] = cta(1000, 2000, 7000)
        items, _ = self.findings(ctas, self.wgmma_report())
        gap, = items
        self.assertEqual((gap['kind'], gap['cta'], gap['range'], gap['observed_ns'], gap['typical_ns'], gap['event']),
                         ('compute_gap', [6, 0, 0], [2500, 7000], 4500, 500, [0, 5, 6]))
        self.assertIn('CTA 6,0,0 has no WGMMA window for 4.50 µs', gap['detail'])
        report = self.wgmma_report()
        bindings = cast(dict[str, dict[str, object]], report['async_bindings'])
        del bindings['wgmma']['starts']
        self.assertIn('first MMA of each group was not recorded', self.findings(ctas, report)[1]['compute_gap'])
        del bindings['wgmma']
        self.assertIn('no WGMMA waits are bound', self.findings(ctas, report)[1]['compute_gap'])

    def test_captures_without_a_timeline_still_check_lifetimes(self) -> None:
        ctas = [Cta() for _ in range(8)]
        ctas[3] = Cta(exit=107_008)
        items, skipped = self.findings(ctas, dict(sites=[]), capacity=0)
        self.assertEqual([(item['kind'], item['event']) for item in items], [('late_cta', None)])
        self.assertIn('Compare its work with a CTA that exits at the median', items[0]['check'])
        for kind in ('compute_gap', 'long_wait'):
            self.assertIn('no event timeline', skipped[kind])

    def test_report_exports_the_same_findings_and_skips_a_subset(self) -> None:
        ctas = [Cta([[(3, 1000), (1, 1100), (2, 1500)]] * 4) for _ in range(8)]
        ctas[2] = Cta([[(3, 1000), (1, 1100), (2, 9000)]] * 4, exit=106_016)
        self.save(ctas, self.wgmma_report())
        with captures_from_dir(self.root)[0].scan() as scan:
            expected = summarize_findings(scan)
        self.assertTrue(expected['items'])
        self.assertEqual(self.archived(), [expected])
        self.assertEqual(self.archived(infer_async=True), [expected])
        plan = self.root / 'plan.json'
        plan.write_text(json.dumps(dict(roles={'0': 'producer'})))
        labelled, = self.archived(async_plan=plan)
        self.assertIn('Not checked: no WGMMA waits are bound. Add them to the async plan', json.dumps(labelled))
        subset, = self.archived(cta=(2, 0, 0))
        self.assertEqual(subset['items'], [])
        for row in cast(list[dict[str, str]], subset['skipped']):
            self.assertIn('only one CTA was exported', row['reason'])

    def test_each_rank_has_its_own_findings(self) -> None:
        report = pair_report('ready')
        for rank, slow in ((0, 2), (1, 5)):
            ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(8)]
            ctas[slow] = Cta([[(1, 1000), (2, 9000 + rank)]])
            self.save(ctas, report, tag=str(rank))
        found = self.archived()
        self.assertEqual([(item['cta'], item['observed_ns']) for launch in found
                          for item in cast(list[Item], launch['items'])], [([2, 0, 0], 8000), ([5, 0, 0], 8001)])
        for rank, cta in ((0, '2,0,0'), (1, '5,0,0')):
            brief = cast(dict[str, list[Item]], build_agent_summary(self.root, rank=rank)['findings'])
            self.assertIn(f'CTA {cta} waits', brief['items'][0]['detail'])

    def test_agent_summary_reads_saved_findings(self) -> None:
        ctas = [Cta([[(1, 1000), (2, 1200)]]) for _ in range(8)]
        ctas[5] = Cta([[(1, 1000), (2, 9000)]])
        self.save(ctas, pair_report('ready'))
        computed = build_agent_summary(self.root)['findings']
        collect_and_write_outputs(self.root, quiet=True)
        saved = json.loads((self.root / 'summary.json').read_text())
        self.assertEqual(saved['findings']['items'][0]['cta'], [5, 0, 0])
        (self.root / 'trace.bin').unlink()
        brief = build_agent_summary(self.root)
        self.assertEqual(brief['findings'], computed)
        item, = cast(dict[str, list[Item]], brief['findings'])['items']
        self.assertEqual((item['kind'], item['excess_us'], item['range_us']), ('long_wait', 7.8, [1.0, 9.0]))
        self.assertTrue(json.dumps(brief['findings'], ensure_ascii=False).isascii())
        del saved['findings']
        (self.root / 'summary.json').write_text(json.dumps(saved))
        self.assertNotIn('findings', build_agent_summary(self.root))


if __name__ == '__main__':
    unittest.main()
