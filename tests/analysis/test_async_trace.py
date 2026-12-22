"""Exercise async analysis through the actual warp slab decoder and readers."""

import json
import struct
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path

from aiket.__main__ import main
from aiket.analysis.async_trace import Analysis, Plan, select_cta, summarize_async_waits
from aiket.analysis.decode import Capture

Row = list[tuple[int, int, int]]

group = {
    'commits': ['qk', 'pv'],
    'waits': [{'begin': 'pv', 'end': 'ret1', 'keep': 1}, {'begin': 'drain', 'end': 'ret0', 'keep': 0}],
}
transfer = {
    'name': 'K',
    'producer': 0,
    'consumers': [1, 2],
    'issue': 'load',
    'wait': 'ready',
    'release': 'release',
    'acquire': 'empty',
}
producer = [(6, 10, 0), (6, 15, 1), (10, 16, 0), (11, 42, 0), (6, 43, 0)]
consumer = [(7, 5, 0), (8, 20, 0), (9, 22, 0), (7, 23, 1), (8, 30, 1), (9, 31, 1), (7, 34, 0), (8, 50, 0), (9, 51, 0)]


class AsyncTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.plan = self.root / 'plan.json'

    def analyze(
        self,
        rows: Sequence[Row | None],
        spec: Mapping[str, object],
        *,
        grid: int = 1,
        capacity: int = 32,
        payload: bool = True,
        backend: str = "standalone_sm_clock",
    ) -> Analysis:
        names = [
            'qk',
            'pv',
            'ret1',
            'drain',
            'ret0',
            'load',
            'ready',
            'ready',
            'release',
            'empty',
            'empty',
            'first',
            'outer',
            'outer',
            'second',
            'second',
            'duplicate',
            'duplicate',
        ]
        phases = {7: 'start', 8: 'end', 10: 'start', 11: 'end', 13: 'start', 14: 'end', 15: 'start', 16: 'end'}
        sites = [
            {
                'name': name,
                'site_id': sid,
                'phase': phases.get(sid, 'mark'),
                'payload_register': 2 if payload else None,
            }
            for sid, name in enumerate(names, 1)
        ]
        slab = 32 + 8 * (capacity + 2)
        report = {
            'kernel': 'test',
            'backend': backend,
            'sites': sites,
            'capacity_per_warp': capacity,
            'warp_slab_bytes': slab,
            'warp_header_bytes': 32,
            'warp_record_bytes': 8,
        }
        raw = bytearray(len(rows) * slab)
        for index, events in enumerate(rows):
            if events is None:
                continue
            struct.pack_into('<QIIQII', raw, index * slab, 1000, 100, 0, 1200, 300, 0)
            for order, (site, cycle, slot) in enumerate(events[: capacity + 1]):
                struct.pack_into('<II', raw, index * slab + 32 + 8 * order, (100 + cycle) << 6 | site, slot)
        self.plan.write_text(json.dumps(spec))
        (self.root / 'patched.json').write_text(json.dumps(report))
        (self.root / 'launch.json').write_text(
            json.dumps({'grid': [grid, 1, 1], 'block': [32 * len(rows) // grid, 1, 1]})
        )
        (self.root / 'trace.bin').write_bytes(raw)
        with Capture.from_dir(self.root).scan() as scan:
            return select_cta(scan, Plan(scan, self.plan), None)

    def test_collective_partial_wait_and_recovery(self) -> None:
        epoch = [(1, 10, 0), (2, 10, 0), (3, 20, 0), (4, 30, 0), (5, 35, 0)]
        result = self.analyze([epoch] * 4, {'wgmma': group})
        partial, drain = result.visits
        self.assertEqual([len(v.confirmed) for v in result.visits], [1, 1])
        self.assertEqual(partial.pending, drain.confirmed)
        self.assertEqual([w.entry_depth for w in partial.waits], [2] * 4)
        self.assertEqual([w.cycles for w in drain.waits], [5] * 4)
        self.assertEqual(result.depths[0].mean, 1.4)
        self.assertEqual(result.roles[1].wait_cycles['all'], 15)
        next_epoch = [(sid, cycle + 50, 0) for sid, cycle, slot in epoch]
        for broken in (epoch[1:], [epoch[1], epoch[0], *epoch[2:]]):
            result = self.analyze([broken + next_epoch] + [epoch + next_epoch] * 3, {'wgmma': group})
            self.assertIn('site order differs', result.findings[0])
            self.assertEqual(len(result.visits), 2)
            self.assertFalse(result.depths)
        self.assertFalse(self.analyze([epoch] * 3 + [None], {'wgmma': group}).visits)
        self.assertFalse(self.analyze([epoch] * 4, {'wgmma': group}, capacity=4).visits)
        invalid = self.analyze([epoch[1:2] + epoch[:1] + epoch[2:]] * 4, {'wgmma': group})
        self.assertIn('inconsistent boundaries', invalid.findings[0])

    def test_slot_reuse_and_missing_evidence(self) -> None:
        spec = {'tma': [transfer]}
        result = self.analyze([producer, consumer, consumer], spec)
        self.assertEqual(
            [(v.slot, v.generation, len(v.waits)) for v in result.visits], [(0, 0, 2), (1, 0, 2), (0, 1, 2)]
        )
        self.assertEqual(result.depths[0].peak, 2)
        first = result.visits[0]
        assert first.next_acquire
        self.assertEqual(first.next_acquire.cycles, 26)
        self.assertEqual([w.entry_depth for w in first.waits], [0, 0])
        self.assertFalse(result.findings)
        partial = self.analyze([producer, consumer, consumer[3:]], spec)
        self.assertFalse(partial.depths)
        self.assertEqual([len(v.waits) for v in partial.visits], [1, 2, 1])
        self.assertIsNone(partial.visits[0].next_acquire)
        rotation = self.analyze([producer, consumer[:3], consumer[3:]], spec)
        self.assertEqual([v.slot for v in rotation.visits], [1])
        self.assertFalse(rotation.depths)
        absent: list[list[Row | None]] = [[[], consumer, consumer], [producer, [], []], [None, consumer, consumer]]
        for rows in absent:
            self.assertFalse(self.analyze(rows, spec).visits)
        missing = self.analyze([producer, consumer, consumer], spec, payload=False)
        self.assertIn('missing slot', missing.findings[0])
        self.assertEqual(missing.roles[1].wait_cycles['all'], 38)
        self.assertFalse(missing.visits)

    def test_wait_summary_separates_reuse_from_first_visits(self) -> None:
        result = self.analyze([producer, consumer, consumer], {'tma': [transfer]})
        first, second = summarize_async_waits(result)
        self.assertEqual((first['track'], first['warp'], second['warp']), ('K', 1, 2))
        self.assertEqual(first['wait_cycles'], dict(visits=3, p50=15, max=16))
        self.assertEqual(first['before_marker'], dict(visits=2, p50=2.5, max=5))
        self.assertEqual(first['after_marker'], dict(visits=3, p50=7, max=10))
        self.assertEqual(first['waiting_slot'], dict(visits=1, p50=8, max=8))
        self.assertEqual(first['slot_to_marker']['p50'], 1)
        self.assertEqual(first['uncovered']['max'], 0)
        raw = StringIO()
        with redirect_stdout(raw):
            main(['show', str(self.root), '--async-plan', str(self.plan)])
        self.assertEqual(json.loads(raw.getvalue())['wait_summary'], [first, second])
        query = ['show', str(self.root), '--async-plan', str(self.plan)]
        with redirect_stdout(StringIO()) as output:
            main([*query, '--brief', '--top', '1'])
        brief = json.loads(output.getvalue())
        self.assertEqual((brief['wait_summary'], brief['omitted'], brief['tracks']), ([first], 1, ['K']))
        for key, cycles in (('representative_visit', 15), ('max_wait_visit', 16)):
            with redirect_stdout(StringIO()) as detail:
                main([*query, '--visit', str(first[key])])
            self.assertEqual(json.loads(detail.getvalue())['visit']['waits'][0]['cycles'], cycles)
        later_acquire = [*producer[:2], (10, 38, 0), *producer[3:]]
        partial = self.analyze([later_acquire, consumer, consumer], {'tma': [transfer]})
        self.assertEqual(summarize_async_waits(partial)[0]['uncovered']['p50'], 4)
        missing = self.analyze([producer, consumer, consumer[:6]], {'tma': [transfer]})
        self.assertNotIn('waiting_slot', summarize_async_waits(missing)[0])

    def test_collective_wait_without_new_confirmation(self) -> None:
        epoch = [(1, 10, 0), (2, 15, 0), (3, 21, 0), (4, 26, 0), (5, 32, 0), (4, 35, 0), (5, 36, 0)]
        result = self.analyze([epoch] * 4, {'wgmma': group})
        waits = summarize_async_waits(result)
        self.assertEqual([row['warp'] for row in waits], [0, 1, 2, 3])
        self.assertEqual(waits[0]['after_marker'], dict(visits=2, p50=6, max=6))
        self.assertEqual(waits[0]['uncovered'], dict(visits=1, p50=1, max=1))

    def test_packed_generation_prevents_shift(self) -> None:
        packed = {'tma': [dict(transfer, slot_bits=1, consumers=[1])]}
        issue = [(6, 10, 0), (6, 43, 2)]
        last = [(7, 34, 2), (8, 50, 0), (9, 51, 2)]
        result = self.analyze([issue, last], packed)
        self.assertEqual([v.generation for v in result.visits], [1])
        self.assertFalse(result.depths)
        self.assertFalse(self.analyze([[issue[0], issue[0]], consumer], packed).visits)
        complete = self.analyze([issue, consumer[:3] + last], packed)
        self.assertEqual(len(complete.visits), 2)
        self.assertEqual(complete.depths[0].peak, 1)
        touching = [(7, 5, 0), (8, 43, 0), (7, 44, 2), (8, 50, 0)]
        self.assertFalse(self.analyze([issue, touching], packed).depths)

    def test_source_without_slot_evidence_cannot_create_slot_zero(self) -> None:
        issue = [(6, 10, 0)]
        wait = [(7, 11, 0), (8, 18, 0)]
        result = self.analyze([issue, wait, wait], {'tma': [transfer]}, backend='source_sm_clock', payload=False)
        self.assertIn('missing slot payload', result.findings[0])
        self.assertFalse(result.visits)
        self.assertFalse(result.depths)

    def test_packed_slot_requires_consecutive_observed_generations(self) -> None:
        spec = {'tma': [dict(transfer, slot_bits=1, consumers=[1])]}
        for first, second, end in [(0, 4, 15), (4, 2, 15), (0, 4, 23)]:
            with self.subTest(first=first, second=second, end=end):
                issues = [(6, 10, first), (6, 20, second)]
                waits = [(7, 12, first), (8, end, 0), (7, 24, second), (8, 28, 0)]
                result = self.analyze([issues, waits], spec)
                self.assertIn('discontinuous generation', ' '.join(result.findings))
                self.assertFalse(result.depths)
                if end > 20:
                    self.assertIn('ambiguous successful wait', ' '.join(result.findings))

    def test_diagnostics_and_union(self) -> None:
        outer = self.analyze([[(13, 10, 0), (14, 90, 0)], [], None], {'roles': {'1': 'idle'}})
        self.assertIn('outer range', outer.findings[0])
        self.assertEqual(outer.roles[1].state, 'declared idle')
        self.assertEqual(outer.roles[2].state, 'missing record')
        with self.assertRaisesRegex(ValueError, '17, 18'):
            self.analyze([producer, consumer, consumer], {'tma': [dict(transfer, issue='duplicate')]})
        crossing = [(7, 5, 0), (15, 15, 0), (8, 20, 0), (16, 30, 0)]
        spec = {'tma': [dict(transfer, consumers=[1]), dict(transfer, name='V', wait='second', consumers=[1])]}
        result = self.analyze([producer[:1], crossing], spec)
        self.assertEqual(result.roles[1].wait_cycles['all'], 25)
        self.assertIn('overlapping waits', ' '.join(result.findings))

    def test_role_annotations_do_not_constrain_dependencies(self) -> None:
        rows = [producer, consumer, consumer, [(12, 10, 0), (13, 20, 0), (14, 25, 0)]]
        spec = {'tma': [transfer]}
        plain = self.analyze(rows, spec)
        labeled = self.analyze(rows, dict(spec, roles={'0': 'scheduler', '3': 'instruction fetch'}))
        self.assertEqual(labeled.visits, plain.visits)
        self.assertEqual(labeled.roles[3].declared, 'instruction fetch')
        self.assertEqual(labeled.roles[3].evidence, {'site first': [12], 'site outer': [13, 14]})
        confirmed, reused = labeled.visits[0].dependencies()
        self.assertEqual([e.warp for e in confirmed.targets], [1, 2])
        self.assertEqual([e.warp for e in reused.sources], [1, 2])
        self.assertEqual([e.warp for e in reused.targets], [0])

    def test_tma_cannot_shadow_a_wgmma_track(self) -> None:
        with self.assertRaisesRegex(ValueError, 'WG0.*WGMMA'):
            self.analyze([producer, consumer, consumer, []], {'tma': [dict(transfer, name='WG0')], 'wgmma': group})

    def test_wait_components_stop_at_the_consumer_return(self) -> None:
        result = self.analyze([producer, consumer, consumer], {'tma': [transfer]})
        first, other, reuse = result.visits
        wait = reuse.waits[0]
        first.waits = []
        result.visits = [first, reuse]
        for stop, waiting, gap in ((139, 5, 0), (142, 8, 0), (143, 8, 1), (150, 8, 1)):
            reuse.waits = [replace(wait, end=replace(wait.end, cycle=stop), cycles=stop - wait.begin.cycle)]
            row, = summarize_async_waits(result)
            parts = [row[k]['p50'] for k in ('waiting_slot', 'slot_to_marker', 'after_marker', 'uncovered')]
            self.assertEqual(parts[:2], [waiting, gap])
            self.assertGreaterEqual(min(parts), 0)
            self.assertEqual(sum(parts), row['wait_cycles']['p50'])

    def test_cross_view_context(self) -> None:
        result = self.analyze(
            [[], [], [], producer, consumer, consumer], {'roles': {'0': 'loader'}, 'tma': [transfer]}, grid=2
        )
        self.assertEqual(result.cta, (1, 0, 0))
        args = [str(self.root), '--async-plan', str(self.plan)]
        raw = StringIO()
        with redirect_stdout(raw):
            main(['show', *args, '--visit', '2'])
        html, binary, output = [self.root / name for name in ('view.html', 'view.pftrace', 'view.json')]
        main(['report', *args, '-o', str(html)])
        main(['export', *args, '-o', str(binary), '--json', str(output)])
        record = json.loads(output.read_text())
        embedded = json.loads(
            html.read_text().split('id="capture-data" type="application/json">')[1].split('</script>')[0]
        )
        blocks = embedded[0]['blocks']
        self.assertEqual([b['cta'] for b in blocks], [[0, 0, 0], record['cta']])
        detail = json.loads(html.read_text().split('id="cta-0-1" type="application/json">')[1].split('</script>')[0])
        analysis = detail['async']
        self.assertEqual(analysis['depths'], record['depths'])
        self.assertEqual(analysis['roles'], record['roles'])
        for visit, original in zip(analysis['visits'], result.visits, strict=True):
            self.assertEqual(visit['dependencies'], [
                [[[p.warp, p.order] for p in group] for group in (edge.sources, edge.targets)]
                for edge in original.dependencies()])
            for begin, end, depth in visit['waits']:
                self.assertEqual(detail['rows'][begin[0]]['events'][begin[1]][1], 7)
                self.assertEqual(detail['rows'][end[0]]['events'][end[1]][1], 8)
        self.assertEqual(json.loads(raw.getvalue())['visit'], record['visits'][2])
        for evidence in [b'slot 0 generation 1', b'loader', b'16 cycles', b'3 visits']:
            self.assertIn(evidence, binary.read_bytes())
        main(['export', *args, '--cta', '0,0,0', '-o', str(binary)])
        self.assertIn(b'anchors only', binary.read_bytes())
