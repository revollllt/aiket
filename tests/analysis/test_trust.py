"""Interval grades from the barrier audit that the production splicer writes."""
from __future__ import annotations

import json
from typing import cast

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
# The flush holds scoreboard 0 and names no register. The DEPBAR waits until the slot is empty.
FLUSH = ('UTMACMDFLUSH', Control(stall=2, read_barrier=0).apply(0x79b7))
DEPBAR = ('DEPBAR.LE SB0, 0x0', 0x000fc80000000000000080000000791a)
MEASURED = EndpointGrade('measured', None)
# The original code waits at the NOP, after both probes.
BODY = [DEFERRED, ADD, PASSES, WAITS, ADD, EXIT]
A, B = StandaloneSite(16, 'A'), StandaloneSite(32, 'B')


def share_scoreboard_zero(report: dict[str, object]) -> None:
    """Rebuild an older capture. That splicer gave every probe here the slot of the flush."""
    for site in cast(list[dict[str, object]], report['sites']):
        site['scoreboard_slot'] = 0


class SiteTrustTests(SpliceTestCase):
    def grades(self, body: list[tuple[str, int]], sites: list[StandaloneSite], *, arch: int = 90,
               schedule: str = 'immediate', shift: int = 0, shared: bool = False) -> dict[int, SiteTrust]:
        _, report = self.splice_kernel(arch, body, sites, probe_schedule=schedule, window_shift=shift)
        if shared:
            share_scoreboard_zero(report)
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

    def test_a_probe_that_shares_the_scoreboard_of_a_flush_is_bounded(self) -> None:
        body = [FLUSH, ADD, ADD, ADD, DEPBAR, ADD, EXIT]
        after = StandaloneSite(80, 'after')
        trust = self.grades(body, [A, StandaloneSite(48, 'late'), after], shared=True)
        self.assertEqual([side.grade for side in trust[1]], ['bounded', 'measured'])
        self.assertIn('scoreboard 0, which UTMACMDFLUSH at 0x0 can still hold', trust[1].opens.reason or '')
        self.assertIn('can belong to a later interval', trust[1].opens.reason or '')
        self.assertEqual([side.grade for side in trust[2]], ['bounded', 'measured'])
        self.assertIn('can be missing here', trust[2].opens.reason or '')
        self.assertEqual(trust[3], SiteTrust(MEASURED, MEASURED))
        # The wait stays inside the interval when the original code waits before the next clock.
        trust = self.grades(body, [A, after], shared=True)
        self.assertIn('no longer overlap', trust[1].opens.reason or '')
        self.assertEqual(trust[2], SiteTrust(MEASURED, MEASURED))

    def test_a_probe_with_its_own_scoreboard_is_measured(self) -> None:
        body = [FLUSH, ADD, ADD, ADD, DEPBAR, ADD, EXIT]
        for schedule in ('immediate', 'deferred', 'sink'):
            with self.subTest(schedule=schedule):
                trust = self.grades(body, [A, B], schedule=schedule)
                self.assertEqual(trust, {1: SiteTrust(MEASURED, MEASURED), 2: SiteTrust(MEASURED, MEASURED)})

    def test_a_probe_moves_no_scoreboard_wait_without_a_held_slot(self) -> None:
        for body, site in [([ADD, ADD, ADD, ADD, DEPBAR, ADD, EXIT], A),
                           # The instruction at the site waits for the slot itself.
                           ([FLUSH, ADD, ADD, ADD, DEPBAR, ADD, EXIT], StandaloneSite(64, 'depbar')),
                           ([FLUSH, DEPBAR, ADD, ADD, EXIT], StandaloneSite(48, 'after'))]:
            with self.subTest(site=site.original_pc):
                self.assertEqual(self.grades(body, [site], shared=True)[1], SiteTrust(MEASURED, MEASURED))

    def test_only_a_named_range_can_enclose_an_earlier_probe(self) -> None:
        sites = [StandaloneSite(16, 'inner'), StandaloneSite(32, 'range', phase='end'), StandaloneSite(0, 'range', phase='start')]
        trust = self.grades([FLUSH, ADD, ADD, ADD, DEPBAR, ADD, EXIT], sites, shared=True)
        self.assertEqual(trust[2].closes.grade, 'bounded')
        self.assertIn('can be counted here', trust[2].closes.reason or '')
        self.assertEqual(trust[1].closes, MEASURED)

    def test_a_scheduled_store_waits_where_it_was_placed(self) -> None:
        # Both stores follow the second clock, so only the interval that B opens holds the wait.
        body = [ADD, FLUSH, ADD, ADD, ADD, DEPBAR, ADD, EXIT]
        sites = [StandaloneSite(32, 'A'), StandaloneSite(48, 'B')]
        trust = self.grades(body, sites, schedule='deferred', shared=True)
        self.assertEqual([trust[1].opens.grade, trust[2].opens.grade], ['measured', 'bounded'])
        _, report = self.splice_kernel(90, body, sites, probe_schedule='deferred')
        share_scoreboard_zero(report)
        del report['probe_layout']
        self.assertEqual(site_trust(report)[1].opens.grade, 'unknown')
        self.assertIn('probe layout is incomplete', site_trust(report)[1].opens.reason or '')

    def test_a_clock_anchor_weakens_the_interval_around_it(self) -> None:
        sites = [StandaloneSite(0, 'before'), StandaloneSite(48, 'anchor', phase='sync'), StandaloneSite(80, 'after')]
        trust = self.grades([ADD, ADD, FLUSH, ADD, DEPBAR, ADD, EXIT], sites, shared=True)
        self.assertEqual([side.grade for side in trust[1]], ['bounded', 'measured'])
        self.assertEqual(trust[3], SiteTrust(MEASURED, MEASURED))

    def test_an_unproven_scoreboard_is_not_measured(self) -> None:
        for first, grade in [(FLUSH, 'unknown'), (ADD, 'measured')]:
            _, report = self.splice_kernel(90, [first, ADD, ADD, ADD, ADD, EXIT], [A])
            share_scoreboard_zero(report)
            report['sass']['instructions'][64] = 'UNKNOWN R2'
            opens, closes = site_trust(report)[1]
            self.assertEqual((opens.grade, closes.grade), (grade, grade))
            if first is FLUSH:
                self.assertIn('control flow is incomplete, so UTMACMDFLUSH at 0x0 may still hold scoreboard 0',
                              opens.reason or '')

    def test_incomplete_records_override_site_grades(self) -> None:
        trust = {1: SiteTrust(MEASURED, MEASURED)}
        self.assertEqual(interval_grade(trust, 1, 1), MEASURED)
        self.assertEqual(interval_grade(trust, 1, 1, reliable=False).grade, 'unknown')
