"""Interval grades from the barrier audit that the production splicer writes."""
from __future__ import annotations

import json

from aiket.analysis.trust import EndpointGrade, SiteTrust, interval_grade, site_trust
from aiket.instrumentation.standalone import StandaloneSite
from aiket.isa import Control, encode_nop
from aiket.isa.emit import encode_cs2r_clock32, encode_exit
from tests.fixtures.cubin import SpliceTestCase

CTRL = Control(stall=4)
DEFERRED = ('BAR.SYNC.DEFER_BLOCKING 0x2, 0x100', 0x000fe200000100000084000000007b1d)
BLOCKING = ('BAR.SYNC 0x2, 0x100', DEFERRED[1] & ~(1 << 80))
# The addition and this clock read can issue while the barrier is pending. The NOP cannot.
PASSES = ('CS2R.32 R7, SR_CLOCKLO', encode_cs2r_clock32(7, Control(6, False)))
WAITS = ('NOP', encode_nop(Control(2, False)))
ADD = ('FADD R4, R5, 0.03125', CTRL.apply(0x3d00000005047421))
EXIT = ('EXIT', encode_exit(7, False, CTRL))
MEASURED = EndpointGrade('measured', None)
# The original code waits at the NOP, after both probes.
BODY = [DEFERRED, ADD, PASSES, WAITS, ADD, EXIT]
A, B = StandaloneSite(16, 'A'), StandaloneSite(32, 'B')


class SiteTrustTests(SpliceTestCase):
    def grades(self, body: list[tuple[str, int]], sites: list[StandaloneSite], *, arch: int = 90,
               schedule: str = 'immediate', shift: int = 0) -> dict[int, SiteTrust]:
        _, report = self.splice_kernel(arch, body, sites, probe_schedule=schedule, window_shift=shift)
        # Captures reach the viewer through JSON, which turns every PC key into text.
        restored = json.loads(json.dumps(report))
        self.assertEqual(site_trust(report), site_trust(restored))
        return site_trust(restored)

    def test_an_immediate_store_pulls_the_wait_across_the_next_clock(self) -> None:
        trust = self.grades(BODY, [A, B])
        self.assertEqual([side.grade for side in trust[1]], ['bounded', 'measured'])
        self.assertIn('0x0', trust[1].opens.reason or '')
        self.assertEqual([side.grade for side in trust[2]], ['unknown', 'unknown'])
        self.assertIn('out of this interval', trust[2].opens.reason or '')
        self.assertIn('into this interval', trust[2].closes.reason or '')
        self.assertEqual(interval_grade(trust, 1, 2).grade, 'unknown')

    def test_stores_after_the_original_wait_leave_both_clocks_measured(self) -> None:
        for schedule in ('deferred', 'interleaved'):
            with self.subTest(schedule=schedule):
                trust = self.grades(BODY, [A, B], schedule=schedule)
                self.assertEqual(trust, {1: SiteTrust(MEASURED, MEASURED), 2: SiteTrust(MEASURED, MEASURED)})

    def test_a_wait_that_never_crosses_a_clock_is_measured(self) -> None:
        # A blocking barrier leaves nothing pending. Otherwise the instruction at the site waits itself.
        for body, site in [([BLOCKING, *BODY[1:]], A), ([DEFERRED, WAITS, ADD, EXIT], A),
                           ([ADD, ADD, ADD, EXIT], A)]:
            with self.subTest(body=body[0][0]):
                self.assertEqual(self.grades(body, [site])[1], SiteTrust(MEASURED, MEASURED))

    def test_a_clock_after_the_original_wait_is_not_affected_by_an_earlier_store(self) -> None:
        trust = self.grades(BODY, [A, StandaloneSite(64, 'after')])
        self.assertEqual(trust[2], SiteTrust(MEASURED, MEASURED))
        self.assertEqual(interval_grade(trust, 1, 2).grade, 'bounded')

    def test_a_second_barrier_after_the_original_wait_is_judged_on_its_own(self) -> None:
        body = [DEFERRED, ADD, WAITS, DEFERRED, ADD, WAITS, EXIT]
        trust = self.grades(body, [A, StandaloneSite(64, 'second')])
        self.assertEqual([side.grade for side in trust[2]], ['bounded', 'measured'])
        self.assertIn('barrier 0x30', trust[2].opens.reason or '')

    def test_only_the_first_clock_at_a_shared_pc_precedes_the_store(self) -> None:
        trust = self.grades(BODY, [StandaloneSite(16, 'end'), StandaloneSite(16, 'next')])
        self.assertEqual([side.grade for side in trust[1]], ['bounded', 'measured'])
        self.assertEqual([side.grade for side in trust[2]], ['unknown', 'unknown'])

    def test_sm120_clock_with_a_pending_barrier_is_unknown(self) -> None:
        trust = self.grades(BODY, [A], arch=120)
        self.assertEqual([side.grade for side in trust[1]], ['unknown', 'unknown'])
        self.assertIn('before or after', trust[1].opens.reason or '')

    def test_a_shifted_boundary_is_bounded_and_names_the_distance(self) -> None:
        _, report = self.splice_kernel(90, [ADD, ADD, ADD, EXIT], [A])
        site = report['sites'][0]
        for count, text in [(1, '1 instruction after'), (-2, '2 instructions before')]:
            site['window_shift_insns'] = count
            opens, closes = site_trust(report)[1]
            self.assertEqual((opens.grade, closes.grade), ('bounded', 'bounded'))
            self.assertEqual(opens.reason, f'Starts {text} the requested 0x10')
            self.assertEqual(closes.reason, f'Ends {text} the requested 0x10')

    def test_missing_evidence_is_unknown_and_says_why(self) -> None:
        _, report = self.splice_kernel(90, BODY, [A, StandaloneSite(64, 'after')])
        unaudited = {key: value for key, value in report.items() if key != 'probe_barriers'}
        trust = site_trust(unaudited)
        self.assertIn('Capture again', trust[1].opens.reason or '')
        # No barrier can be pending at the second site, so it needs no audit entry.
        self.assertEqual(trust[2], SiteTrust(MEASURED, MEASURED))
        self.assertIn('Capture again', site_trust({**report, 'sass': None})[2].closes.reason or '')
        source = site_trust({**report, 'backend': 'source_sm_clock'})
        self.assertIn('recompiled', source[2].opens.reason or '')
        self.assertEqual({side.grade for site in source.values() for side in site}, {'unknown'})

    def test_register_only_capture_has_no_barrier_audit(self) -> None:
        sites = [StandaloneSite(16, 'range', phase='start'), StandaloneSite(48, 'range', phase='end')]
        for barrier, grade in [(ADD, 'measured'), (DEFERRED, 'unknown')]:
            _, report = self.splice_kernel(90, [barrier, ADD, ADD, ADD, EXIT], sites, record_mode='reg-sum')
            opens, _ = site_trust(report)[1]
            self.assertEqual(opens.grade, grade)
        self.assertIn('Use the timeline record mode', opens.reason or '')

    def test_a_probe_that_drains_a_scoreboard_is_unknown(self) -> None:
        _, report = self.splice_kernel(90, [ADD, ADD, ADD, EXIT], [A])
        report['sites'][0].update(reclaimed_scoreboard=True, scoreboard_slot=3)
        opens, closes = site_trust(report)[1]
        self.assertEqual((opens.grade, closes.grade), ('unknown', 'unknown'))
        self.assertIn('scoreboard 3', opens.reason or '')

    def test_incomplete_records_override_site_grades(self) -> None:
        trust = {1: SiteTrust(MEASURED, MEASURED)}
        self.assertEqual(interval_grade(trust, 1, 1), MEASURED)
        self.assertEqual(interval_grade(trust, 1, 1, reliable=False).grade, 'unknown')
