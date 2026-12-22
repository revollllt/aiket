"""Terminal trace summary, including warnings for incomplete warp records."""
from __future__ import annotations

import unittest

from aiket.views.show import format_trace_summary


class TraceSummaryTests(unittest.TestCase):
    def test_format_trace_summary_renders_table(self) -> None:
        stats = dict(count=16, min_ns=300, median_ns=420, p95_ns=510, max_ns=600, median_sm_cycles=777)
        span = dict(warp_index=0, cta_id=[0, 0, 0], warp_in_cta=0, sm_id=4, name='loop_body',
                    start_ns=1000, end_ns=1600, duration_ns=600, duration_sm_cycles=1110, payload=2)
        decoded = dict(kernel='demo_kernel', active_warps=8, anchored_sms=2, effective_sm_clock_mhz=1850.5,
                       total_events=32, total_ranges=16, unmatched_events=0, overflow_warps=0,
                       phase_stats={'loop_body': stats}, ranges=[span])
        rendered = format_trace_summary(decoded)
        self.assertIn('AIKET Standalone Trace Summary', rendered)
        self.assertIn('loop_body', rendered)
        self.assertIn('1850.50 MHz', rendered)
        self.assertIn('Payload summary: 1 unique values', rendered)

    def test_overflow_warning_reports_capacity(self) -> None:
        decoded = dict(kernel='dense_loop', active_warps=128, anchored_sms=16, effective_sm_clock_mhz=1800.0,
                       total_events=8192, total_ranges=4096, unmatched_events=0, overflow_warps=64,
                       capacity_per_warp=256, phase_stats={}, ranges=[])
        summary = format_trace_summary(decoded)
        self.assertIn('WARNING: 64 warp(s) hit slab capacity (256 slots)', summary)
        self.assertIn('--capacity 1024', summary)
