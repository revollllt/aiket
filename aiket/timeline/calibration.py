"""Offline SM-clock to GPU-global-nanosecond calibration for AIKET traces.

When kernels instrumented with AIKET prefer the per-SM `%clock` counter
(`SR_CLOCKLO`) and emit global synchronization anchors (`SR_CLOCKLO` paired
back-to-back with 64-bit `SR_GLOBALTIMER`), this module calibrates per-SM
32-bit cycle timestamps onto the GPU-wide 64-bit nanosecond timeline using
piecewise linear interpolation across anchors (automatically handling 32-bit
wrap-around and SM boost / DVFS drift).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import groupby

MASK32 = 0xFFFFFFFF
HALF32 = 1 << 31
MIN_NS_PER_CYCLE = 0.1
MAX_NS_PER_CYCLE = 5.0
GLOBALTIMER_TICK_NS = 32
MIN_RATE_SPAN_NS = 1000  # One 32 ns GLOBALTIMER tick is at most 3.2% of this span.
DEFAULT_SM_CLOCK_MHZ = 1800.0


@dataclass(frozen=True)
class ClockAnchor:
    """One back-to-back (SR_CLOCKLO, SR_GLOBALTIMER) calibration sample."""

    sm_clock: int
    global_ns: int


@dataclass(frozen=True)
class CalibratedSegment:
    sm_start: int
    sm_end: int
    gt_start: int
    gt_end: int
    ns_per_cycle: float
    fallback: bool = False
    quantized: bool = False


def u32_delta(start: int, end: int) -> int:
    return (end - start) & MASK32


def s32_delta(reference: int, sample: int) -> int:
    return ((sample - reference + HALF32) & MASK32) - HALF32


def valid_rate(rate: float) -> bool:
    return MIN_NS_PER_CYCLE <= rate <= MAX_NS_PER_CYCLE


def cycle_weighted_median_exact(segments: Sequence[CalibratedSegment]) -> Fraction | None:
    """Take the median measured rate, counting each cycle once."""
    weighted_rates: list[tuple[Fraction, int]] = []
    total_cycles = 0
    for segment in segments:
        cycles = segment.sm_end - segment.sm_start
        weighted_rates.append((Fraction(segment.gt_end - segment.gt_start, cycles), cycles))
        total_cycles += cycles
    weighted_rates.sort()
    cumulative_cycles = 0
    for index, (rate, cycles) in enumerate(weighted_rates):
        cumulative_cycles += cycles
        if 2 * cumulative_cycles > total_cycles:
            return rate
        elif 2 * cumulative_cycles == total_cycles:
            return (rate + weighted_rates[index + 1][0]) / 2
        else:
            continue
    return None


def clamp_quantized_runs(segments: list[CalibratedSegment], body_rate: Fraction) -> list[CalibratedSegment]:
    min_rate = Fraction(1, 10)
    max_rate = min(Fraction(5, 1), Fraction(3, 2) * body_rate)
    body_slope = float(body_rate)

    def _single_tick(segment: CalibratedSegment) -> bool:
        cycles = segment.sm_end - segment.sm_start
        return (segment.gt_end - segment.gt_start == GLOBALTIMER_TICK_NS
                and cycles > 0 and Fraction(GLOBALTIMER_TICK_NS, cycles) >= min_rate)

    calibrated: list[CalibratedSegment] = []
    for single_tick, group in groupby(segments, _single_tick):
        if not single_tick:
            calibrated.extend(group)
            continue
        run = list(group)
        # The minimum prefix gives the largest excess time of any window ending here.
        phi = min_phi = Fraction(0)
        consistent = True
        for segment in run:
            phi += GLOBALTIMER_TICK_NS - max_rate * (segment.sm_end - segment.sm_start)
            if phi - min_phi > GLOBALTIMER_TICK_NS:
                consistent = False
                break
            else:
                min_phi = min(min_phi, phi)
        if consistent:
            calibrated.extend(
                replace(segment, ns_per_cycle=body_slope, fallback=False, quantized=True)
                if body_rate < Fraction(GLOBALTIMER_TICK_NS, segment.sm_end - segment.sm_start) else segment
                for segment in run
            )
        else:
            calibrated.extend(run)
    return calibrated


class AnchorCalibrator:
    """Piecewise-linear SM-cycle to GPU-global-ns calibrator."""

    def __init__(
        self,
        anchors: Sequence[ClockAnchor],
        *,
        fallback_ns_per_cycle: float = 1000.0 / DEFAULT_SM_CLOCK_MHZ,
    ) -> None:
        if not anchors:
            raise ValueError('AnchorCalibrator requires at least one ClockAnchor')
        if not valid_rate(fallback_ns_per_cycle):
            raise ValueError(
                f'fallback_ns_per_cycle={fallback_ns_per_cycle} outside '
                f'[{MIN_NS_PER_CYCLE}, {MAX_NS_PER_CYCLE}]'
            )
        ordered = sorted(anchors, key=lambda item: (item.global_ns, item.sm_clock))
        self.fallback_rate = fallback_ns_per_cycle

        unwrapped: list[tuple[int, int]] = [(ordered[0].sm_clock & MASK32, ordered[0].global_ns)]
        for anchor in ordered[1:]:
            prev_sm, prev_gt = unwrapped[-1]
            delta_gt = anchor.global_ns - prev_gt
            # Inter-warp skew can reverse CLOCKLO across adjacent GLOBALTIMER ticks.
            if delta_gt <= 0 or (delta_gt < HALF32 * MIN_NS_PER_CYCLE
                                 and s32_delta(prev_sm, anchor.sm_clock) <= 0):
                continue
            else:
                unwrapped.append((prev_sm + u32_delta(prev_sm, anchor.sm_clock), anchor.global_ns))
        self.anchors = unwrapped
        # Each 32-bit sample maps to the earliest matching absolute clock, as in
        # the nearest-anchor search. Keep that tie rule across counter wraps.
        self.first_clock: dict[int, int] = {}
        for clock, global_ns in unwrapped:
            self.first_clock.setdefault(clock & MASK32, clock)
        self.raw_clocks = sorted(self.first_clock)

        segments: list[CalibratedSegment] = []
        self.measured_rates: list[float] = []
        rate_spans: list[CalibratedSegment] = []
        span_start = unwrapped[0]
        min_span_ns = min(MIN_RATE_SPAN_NS, unwrapped[-1][1] - span_start[1])
        for start, end in zip(unwrapped, unwrapped[1:]):
            sm0, gt0 = start
            sm1, gt1 = end
            delta_sm = sm1 - sm0
            delta_gt = gt1 - gt0
            # Even a plausible slope can hide a complete CLOCKLO wrap.
            if delta_gt >= (1 << 32) * MIN_NS_PER_CYCLE:
                segments.append(CalibratedSegment(sm0, sm1, gt0, gt1, fallback_ns_per_cycle, fallback=True))
                span_start = end
                continue
            fitted = delta_sm > 0 and valid_rate(rate := delta_gt / delta_sm)
            if fitted:
                self.measured_rates.append(rate)
            else:
                rate = fallback_ns_per_cycle
            segments.append(CalibratedSegment(sm0, sm1, gt0, gt1, rate, fallback=not fitted))

            # Measure a long gap directly so nearby warp headers cannot bias it.
            # Else accumulate adjacent gaps until timer quantization is small.
            span_sm, span_gt = start if delta_gt >= MIN_RATE_SPAN_NS else span_start
            if gt1 - span_gt < min_span_ns:
                continue
            else:
                span_start = end
                span_cycles = sm1 - span_sm
            if span_cycles > 0 and valid_rate(span_rate := (gt1 - span_gt) / span_cycles):
                rate_spans.append(CalibratedSegment(span_sm, sm1, span_gt, gt1, span_rate))
            else:
                continue
        body_rate_exact = cycle_weighted_median_exact(rate_spans)
        self.measured_ns_per_cycle: float | None = None if body_rate_exact is None else float(body_rate_exact)
        self.segment_ends = [segment.sm_end for segment in segments]
        self.segments = segments if body_rate_exact is None else clamp_quantized_runs(segments, body_rate_exact)
        self.fallback_segments = sum(segment.fallback for segment in self.segments)
        self.quantized_segments = sum(segment.quantized for segment in self.segments)

    @property
    def effective_ns_per_cycle(self) -> float:
        measured = self.measured_ns_per_cycle
        return measured if measured is not None else self.fallback_rate

    def unwrap_entry(self, clock: int, entry_ns: int) -> int:
        index = bisect_left(self.anchors, entry_ns, key=lambda anchor: anchor[1])
        nearby = self.anchors[max(0, index - 1):index + 1]
        hint, _ = min(nearby, key=lambda anchor: abs(anchor[1] - entry_ns))
        return self.unwrap_sample(clock, hint)

    def unwrap_sample(self, sm_sample: int, hint_unwrapped_sm: int | None = None) -> int:
        raw = sm_sample & MASK32
        if hint_unwrapped_sm is not None:
            return hint_unwrapped_sm + s32_delta(hint_unwrapped_sm & MASK32, raw)
        if raw in self.first_clock:
            return self.first_clock[raw]
        pos = bisect_left(self.raw_clocks, raw)
        neighbors = (self.raw_clocks[pos - 1], self.raw_clocks[pos % len(self.raw_clocks)])
        best_anchor_sm = min((self.first_clock[c] for c in neighbors),
                             key=lambda c: (abs(s32_delta(c, raw)), c))
        return best_anchor_sm + s32_delta(best_anchor_sm & MASK32, raw)

    def unwrapped_to_ns(self, unwrapped_sm: int) -> int:
        if not self.segments:
            sm0, gt0 = self.anchors[0]
            return gt0 + round((unwrapped_sm - sm0) * self.fallback_rate)
        first = self.segments[0]
        if unwrapped_sm <= first.sm_start:
            return first.gt_start + round((unwrapped_sm - first.sm_start) * first.ns_per_cycle)
        pos = bisect_right(self.segment_ends, unwrapped_sm)
        if pos < len(self.segments):
            segment = self.segments[pos]
            # The fallback for an invalid anchor pair can overshoot its endpoint.
            elapsed_ns = round((unwrapped_sm - segment.sm_start) * segment.ns_per_cycle)
            return min(segment.gt_end, segment.gt_start + elapsed_ns)
        last = self.segments[-1]
        return last.gt_end + round((unwrapped_sm - last.sm_end) * last.ns_per_cycle)

    def monotonic_segment(
        self, unwrapped_sm: int, index: int = 0,
    ) -> tuple[int, int, int | None, int, int | None, float]:
        """Return cursor, clock origin, exclusive clock end, ns origin, ns cap, and slope."""
        if not self.segments:
            sm0, gt0 = self.anchors[0]
            return 0, sm0, None, gt0, None, self.fallback_rate
        first = self.segments[0]
        if unwrapped_sm <= first.sm_start:
            return 0, first.sm_start, first.sm_start + 1, first.gt_start, None, first.ns_per_cycle
        index = bisect_right(self.segment_ends, unwrapped_sm, lo=index)
        if index < len(self.segments):
            segment = self.segments[index]
            return index, segment.sm_start, segment.sm_end, segment.gt_start, segment.gt_end, segment.ns_per_cycle
        last = self.segments[-1]
        return index, last.sm_end, None, last.gt_end, None, last.ns_per_cycle

    def to_global_ns(self, sm_sample: int, *, hint_unwrapped_sm: int | None = None) -> int:
        return self.unwrapped_to_ns(self.unwrap_sample(sm_sample, hint_unwrapped_sm=hint_unwrapped_sm))

    def calibrate_interval(self, start_sm: int, end_sm: int) -> tuple[int, int]:
        unwrapped_start = self.unwrap_sample(start_sm)
        unwrapped_end = unwrapped_start + u32_delta(start_sm & MASK32, end_sm & MASK32)
        return self.unwrapped_to_ns(unwrapped_start), self.unwrapped_to_ns(unwrapped_end)
