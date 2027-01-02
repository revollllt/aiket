"""CPU checks for the control subtraction and payload checks in the probe benchmark."""
import unittest

from aiket.timeline.scan import HEADER, RECORD
from tools.probe_bench.run import check_trace, summarize


class ProbeBenchTests(unittest.TestCase):
    def test_subtract_matched_anchor_and_count_both_register_reads(self) -> None:
        samples = [
            {'anchors': (100, 50, 1.0), 'clocks': (108, 54, 1.2), 'sink': (140, 70, 1.5)},
            {'anchors': (200, 100, 1.0), 'clocks': (208, 104, 1.2), 'sink': (240, 120, 1.5)},
        ]
        result = summarize(samples, 4)
        self.assertEqual(result['clocks'], {
            'cycles': {'p10': 1, 'median': 1, 'p90': 1},
            'ns': {'p10': 0.5, 'median': 0.5, 'p90': 0.5},
        })
        self.assertEqual(result['sink'], {
            'cycles': {'p10': 10, 'median': 10, 'p90': 10},
            'ns': {'p10': 5, 'median': 5, 'p90': 5},
        })

    def test_counter_and_visit_count_are_checked(self) -> None:
        report: dict[str, object] = {
            'kernel': 'probe_chain', 'capacity_per_warp': 2, 'warp_slab_bytes': 56,
            'warp_header_bytes': 32, 'warp_record_bytes': 8,
            'sites': [{'site_id': 1, 'phase': 'mark', 'name': 'counter', 'has_payload': True}],
        }
        header = HEADER.pack(1000, 100, 0, 1200, 500, 0)
        records = RECORD.pack(200 << 6 | 1, 0xffffffff) + RECORD.pack(300 << 6 | 1, 0)
        raw = header + records + bytes(8)
        for label in ('uniform', 'uniform_sink'):
            self.assertEqual(check_trace(label, report, raw, 2), (400, 200))
        with self.assertRaisesRegex(ValueError, 'Unexpected payload'):
            check_trace('uniform', report, header + RECORD.pack(200 << 6 | 1, 0) + raw[40:], 2)
        with self.assertRaisesRegex(ValueError, 'Missing probe'):
            check_trace('uniform', report, raw[:40] + bytes(16), 2)

        # The first two accumulator samples are 3.0 and 11.0 in FP32.
        values = RECORD.pack(200 << 6 | 1, 0x40400000) + RECORD.pack(300 << 6 | 1, 0x41300000)
        for label in ('register', 'register_sink'):
            self.assertEqual(check_trace(label, report, header + values + bytes(8), 2), (400, 200))
            with self.assertRaisesRegex(ValueError, 'Unexpected payload'):
                check_trace(label, report, raw, 2)
