"""Offline SM-clock to GPU-global-nanosecond calibration for AIKET traces.

When kernels instrumented with IKET/AIKET prefer the per-SM `%clock` counter
(`SR_CLOCKLO`) and emit global synchronization anchors (`SR_CLOCKLO` paired
back-to-back with 64-bit `SR_GLOBALTIMER`), this module calibrates per-SM
32-bit cycle timestamps onto the GPU-wide 64-bit nanosecond timeline using
piecewise linear interpolation across anchors (automatically handling 32-bit
wrap-around and SM boost / DVFS drift).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import copy
import re
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TypedDict

DEFAULT_SYNC_EVENT_NAME = '__iket_clock_sync'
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


def u32_delta(start: int, end: int) -> int:
    return (end - start) & MASK32


def s32_delta(reference: int, sample: int) -> int:
    return ((sample - reference + HALF32) & MASK32) - HALF32


def valid_rate(rate: float) -> bool:
    return MIN_NS_PER_CYCLE <= rate <= MAX_NS_PER_CYCLE


def cycle_weighted_median(segments: Sequence[CalibratedSegment]) -> float | None:
    """Take the median measured rate, counting each cycle once."""
    ordered = sorted(segments, key=lambda segment: segment.ns_per_cycle)
    total_cycles = sum(segment.sm_end - segment.sm_start for segment in ordered)
    cumulative_cycles = 0
    for index, segment in enumerate(ordered):
        cumulative_cycles += segment.sm_end - segment.sm_start
        if 2 * cumulative_cycles > total_cycles:
            return segment.ns_per_cycle
        elif 2 * cumulative_cycles == total_cycles:
            return (segment.ns_per_cycle + ordered[index + 1].ns_per_cycle) / 2
        else:
            continue
    return None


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
            if delta_sm > 0 and valid_rate(rate := delta_gt / delta_sm):
                self.measured_rates.append(rate)
            else:
                rate = fallback_ns_per_cycle
            segments.append(CalibratedSegment(sm0, sm1, gt0, gt1, rate))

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
        self.measured_ns_per_cycle = cycle_weighted_median(rate_spans)
        self.segment_ends = [segment.sm_end for segment in segments]
        # A single timer tick can exaggerate the time between warp headers.
        # Only lower its slope: a steeper replacement would reach the end early.
        body_rate = self.measured_ns_per_cycle
        self.segments = [
            replace(segment, ns_per_cycle=body_rate)
            if body_rate is not None and segment.gt_end - segment.gt_start == GLOBALTIMER_TICK_NS
            and body_rate < segment.ns_per_cycle else segment
            for segment in segments
        ]

    @property
    def effective_ns_per_cycle(self) -> float:
        measured = self.measured_ns_per_cycle
        return measured if measured is not None else self.fallback_rate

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


class WarpRange(TypedDict):
    warpLocIdxs: list[int]
    startTs: int
    endTs: int


class WarpLifetime(TypedDict):
    locIdx: int
    startTs: int
    endTs: int


class DecodedLaunch(TypedDict, total=False):
    kernelName: str
    markers: list[dict[str, object]]
    marks: list[dict[str, object]]
    events: list[dict[str, object]]
    pointEvents: list[dict[str, object]]
    ranges: list[WarpRange]
    warpLifetimes: list[WarpLifetime]


class WarpLocation(TypedDict, total=False):
    smId: int


class DecodedResults(TypedDict, total=False):
    stringTable: list[str]
    locationTable: list[WarpLocation]
    launches: list[DecodedLaunch]


def extract_payload_u64(event: dict[str, object], name: str, sync_event_name: str) -> int | None:
    for key in ('payloadVal', 'payload', 'payloadU64', 'payloadValue', 'value'):
        raw = event.get(key)
        if isinstance(raw, int):
            return raw
        if isinstance(raw, str):
            try:
                return int(raw, 0)
            except ValueError:
                # Display strings are allowed. Try the next payload alias or the name suffix.
                continue
        else:
            continue
    if not name.startswith(sync_event_name):
        return None
    suffix = name[len(sync_event_name):].strip()
    match = re.fullmatch(r'\(?\s*(0x[0-9a-fA-F]+|[0-9]+)\s*\)?', suffix)
    if match:
        return int(match.group(1), 0)
    return None


def event_name(event: dict[str, object], string_table: Sequence[str]) -> str:
    for key in ('name', 'eventName', 'markerName'):
        value = event.get(key)
        if isinstance(value, str):
            return value
    for key in ('eventNameIdx', 'markerNameIdx', 'nameIdx', 'rangeNameIdx'):
        idx = event.get(key)
        if isinstance(idx, int) and 0 <= idx < len(string_table):
            return string_table[idx]
    return ''


def event_loc_idx(event: dict[str, object]) -> int | None:
    for key in ('locIdx', 'warpLocIdx'):
        value = event.get(key)
        if isinstance(value, int):
            return value
    locs = event.get('warpLocIdxs')
    if isinstance(locs, list) and locs and isinstance(locs[0], int):
        return locs[0]
    return None


def event_sm_ts(event: dict[str, object]) -> int | None:
    for key in ('ts', 'timestamp', 'startTs'):
        value = event.get(key)
        if isinstance(value, int):
            return value
    return None


def launch_mark_lists(launch: DecodedLaunch) -> list[list[dict[str, object]]]:
    return [events for events in (launch.get('markers'), launch.get('marks'),
                                  launch.get('events'), launch.get('pointEvents'))
            if isinstance(events, list)]


def calibrate_decoded_results(
    results: DecodedResults,
    *,
    sync_event_name: str = DEFAULT_SYNC_EVENT_NAME,
    sm_clock_mhz: float | None = None,
    inplace: bool = False,
) -> tuple[DecodedResults, dict[str, object]]:
    """Calibrate per-SM timestamps in decoded IKET/AIKET JSON onto GPU global ns."""
    data = results if inplace else copy.deepcopy(results)
    string_table: Sequence[str] = data.get('stringTable', ())
    locations: Sequence[WarpLocation] = data.get('locationTable', ())
    nominal_rate = 1000.0 / (sm_clock_mhz if sm_clock_mhz is not None else DEFAULT_SM_CLOCK_MHZ)

    def location_sm_id(loc_idx: int) -> int | None:
        if not 0 <= loc_idx < len(locations):
            return None
        sm_id = locations[loc_idx].get('smId')
        return sm_id if isinstance(sm_id, int) else None

    total_anchors = 0
    calibrated_launches = 0
    launch_reports: list[dict[str, object]] = []

    for launch_index, launch in enumerate(data.get('launches', ())):
        anchors_by_loc: dict[int, list[ClockAnchor]] = defaultdict(list)
        anchors_by_sm: dict[int, list[ClockAnchor]] = defaultdict(list)

        for event_list in launch_mark_lists(launch):
            for event in event_list:
                name = event_name(event, string_table)
                if not (
                    name == sync_event_name
                    or name.startswith(sync_event_name + '(')
                    or name.startswith(sync_event_name + ' ')
                ):
                    continue
                global_ns = extract_payload_u64(event, name, sync_event_name)
                sm_ts = event_sm_ts(event)
                loc_idx = event_loc_idx(event)
                if global_ns is None or sm_ts is None or loc_idx is None:
                    continue
                anchor = ClockAnchor(sm_clock=sm_ts, global_ns=global_ns)
                anchors_by_loc[loc_idx].append(anchor)
                total_anchors += 1
                sm_id = location_sm_id(loc_idx)
                if sm_id is None:
                    continue
                anchors_by_sm[sm_id].append(anchor)

        if not anchors_by_loc:
            launch_reports.append({
                'launch_index': launch_index,
                'kernel': launch.get('kernelName', ''),
                'calibrated': False,
                'anchors': 0,
            })
            continue

        sm_measured_rates: dict[int, list[float]] = defaultdict(list)
        launch_measured_rates: list[float] = []
        for loc_idx, loc_anchors in anchors_by_loc.items():
            if len(loc_anchors) < 2:
                continue
            probe = AnchorCalibrator(loc_anchors, fallback_ns_per_cycle=nominal_rate)
            rate = probe.measured_ns_per_cycle
            if rate is None:
                continue
            launch_measured_rates.append(rate)
            sm_id = location_sm_id(loc_idx)
            if sm_id is None:
                continue
            sm_measured_rates[sm_id].append(rate)

        launch_fallback_rate = (
            statistics.median(launch_measured_rates) if launch_measured_rates else nominal_rate
        )
        calibrators_by_loc: dict[int, AnchorCalibrator] = {}
        calibrators_by_sm: dict[int, AnchorCalibrator] = {}

        for sm_id, sm_anchors in anchors_by_sm.items():
            sm_rate = (
                statistics.median(sm_measured_rates[sm_id])
                if sm_measured_rates[sm_id]
                else launch_fallback_rate
            )
            calibrators_by_sm[sm_id] = AnchorCalibrator(sm_anchors, fallback_ns_per_cycle=sm_rate)

        for loc_idx, loc_anchors in anchors_by_loc.items():
            sm_id = location_sm_id(loc_idx)
            fallback = (
                statistics.median(sm_measured_rates[sm_id])
                if sm_id is not None and sm_measured_rates[sm_id]
                else launch_fallback_rate
            )
            calibrators_by_loc[loc_idx] = AnchorCalibrator(loc_anchors, fallback_ns_per_cycle=fallback)

        def calibrator_for(loc_idx: int) -> AnchorCalibrator | None:
            if loc_idx in calibrators_by_loc:
                return calibrators_by_loc[loc_idx]
            sm_id = location_sm_id(loc_idx)
            return calibrators_by_sm.get(sm_id) if sm_id is not None else None

        calibrated_ranges = 0
        for warp_range in launch.get('ranges', ()):
            locs = warp_range.get('warpLocIdxs')
            if not locs:
                continue
            calibrator = calibrator_for(locs[0])
            if calibrator is None:
                continue
            start_ns, end_ns = calibrator.calibrate_interval(warp_range['startTs'], warp_range['endTs'])
            warp_range['startTs'] = start_ns
            warp_range['endTs'] = end_ns
            calibrated_ranges += 1

        calibrated_lifetimes = 0
        for life in launch.get('warpLifetimes', ()):
            calibrator = calibrator_for(life['locIdx'])
            if calibrator is None:
                continue
            start_ns, end_ns = calibrator.calibrate_interval(life['startTs'], life['endTs'])
            life['startTs'] = start_ns
            life['endTs'] = end_ns
            calibrated_lifetimes += 1

        calibrated_events = 0
        for event_list in launch_mark_lists(launch):
            for event in event_list:
                loc_idx = event_loc_idx(event)
                sm_ts = event_sm_ts(event)
                if loc_idx is None or sm_ts is None:
                    continue
                calibrator = calibrator_for(loc_idx)
                if calibrator is None:
                    continue
                name = event_name(event, string_table)
                global_payload = (
                    extract_payload_u64(event, name, sync_event_name)
                    if (
                        name == sync_event_name
                        or name.startswith(sync_event_name + '(')
                        or name.startswith(sync_event_name + ' ')
                    )
                    else None
                )
                aligned_ns = global_payload if global_payload is not None else calibrator.to_global_ns(sm_ts)
                for key in ('ts', 'timestamp', 'startTs'):
                    if not isinstance(event.get(key), int):
                        continue
                    event[key] = aligned_ns
                calibrated_events += 1

        calibrated_launches += 1
        launch_reports.append({
            'launch_index': launch_index,
            'kernel': launch.get('kernelName', ''),
            'calibrated': True,
            'anchors': sum(len(v) for v in anchors_by_loc.values()),
            'anchored_warps': len(anchors_by_loc),
            'anchored_sms': len(anchors_by_sm),
            'effective_sm_clock_mhz': round(1000.0 / launch_fallback_rate, 3),
            'calibrated_ranges': calibrated_ranges,
            'calibrated_lifetimes': calibrated_lifetimes,
            'calibrated_events': calibrated_events,
        })

    return data, {
        'clock_policy': 'sm_clock_with_globaltimer_sync',
        'sync_event_name': sync_event_name,
        'total_anchors': total_anchors,
        'calibrated_launches': calibrated_launches,
        'launches': launch_reports,
    }
