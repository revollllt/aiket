"""Read standalone warp slabs, calibrate clocks, pair ranges and export traces."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import heapq
from itertools import chain
import json
from math import prod
from mmap import ACCESS_READ, mmap
from pathlib import Path
import statistics
import struct
from typing import cast

from .calibration import (
    AnchorCalibrator, ClockAnchor, DEFAULT_SM_CLOCK_MHZ,
    MAX_NS_PER_CYCLE, MIN_NS_PER_CYCLE, u32_delta,
)
from .diagnostics import (
    VisitDynamics, WarpLifetime, resolve_cluster, summarize_clock_coverage, summarize_launch_tail,
    TraceWork, summarize_cta_work, summarize_fidelity, summarize_visit_dynamics,
)
from .sites import SITE_ID_BITS, SITE_ID_MASK, WARP_HEADER_BYTES, WARP_RECORD_BYTES, infer_phase_and_name
from .trace_format import Dimensions, Event, Interval, Site, Warp

MASK26 = (1 << (32 - SITE_ID_BITS)) - 1
Buffer = bytes | bytearray | memoryview | mmap
HEADER = struct.Struct('<QIIQII')
RECORD = struct.Struct('<II')


def dimensions(values: Sequence[int]) -> Dimensions:
    x, y, z = values
    return int(x), int(y), int(z)


class StandaloneScan:
    """Calibrate once across the device, then visit only selected slabs."""

    def __init__(self, raw: Buffer, report: Mapping[str, object], grid: Dimensions,
                 block: Dimensions, sm_clock_mhz: float = DEFAULT_SM_CLOCK_MHZ, *,
                 cluster: Sequence[int] | None = None, launch_cluster: Sequence[int] | None = None) -> None:
        self.raw = raw
        self.grid = grid
        self.block = block
        self.cluster, self.cluster_source = resolve_cluster(grid, cluster, launch_cluster,
                                                           cast(Sequence[int] | None, report.get('static_cluster')))
        self.report = report
        self.kernel = str(report['kernel'])
        self.capacity = int(report['capacity_per_warp'])
        self.slab = int(report['warp_slab_bytes'])
        self.mode = str(report.get('overflow_mode', 'stop'))
        self.header_smid_encoding = str(report.get('header_smid_encoding', 'smid32'))
        if self.header_smid_encoding not in ('smid32', 'smid16_warpid16'):
            raise ValueError(f'Unsupported header_smid_encoding: {self.header_smid_encoding!r}')
        else:
            pass
        if (int(report['warp_header_bytes']), int(report['warp_record_bytes'])) != (WARP_HEADER_BYTES, WARP_RECORD_BYTES):
            raise ValueError('Unexpected standalone layout')
        threads = block[0] * block[1] * block[2]
        total_threads = grid[0] * grid[1] * grid[2] * threads
        if threads <= 0 or threads % 32 or total_threads <= 0:
            raise ValueError('Block thread count must be a positive multiple of 32')
        self.warps_per_cta = threads // 32
        self.num_warps = total_threads // 32
        if len(raw) < self.num_warps * self.slab:
            raise ValueError(f'Trace buffer too short: got {len(raw)} bytes, need {self.num_warps * self.slab}')
        sites = report['sites']
        if not isinstance(sites, list):
            raise ValueError('Report missing sites list')
        self.sites: dict[int, Site] = {}
        self.backend = str(report.get('backend', 'unknown'))
        for info in sites:
            if not isinstance(info, Mapping):
                raise ValueError('Invalid site entry in report')
            site_id = int(info['site_id'])
            range_name, phase = infer_phase_and_name(info)
            name = str(info.get('name', range_name or f'site_{site_id}'))
            addend = int(info.get('payload_addend', 0))
            # Older SASS reports serialized zero even for unbound sites. Explicit
            # zero literals are distinguished by has_payload on new captures.
            bound = self.backend != 'source_sm_clock' and (
                info.get('payload_register') is not None or info.get('payload_ur') is not None or addend != 0
            )
            has_payload = info.get('has_payload', bound)
            if type(has_payload) is not bool:
                raise ValueError(f'Invalid has_payload for site {site_id}')
            self.sites[site_id] = Site(name, phase, range_name or name, addend, has_payload)
        self.sync_ids = {i for i, site in self.sites.items() if site.phase == 'sync'}
        self.site_table = [self.sites.get(i) for i in range(SITE_ID_MASK + 1)]
        anchors: dict[int, list[ClockAnchor]] = defaultdict(list)
        raw_headers = [HEADER.unpack_from(raw, i * self.slab) for i in range(self.num_warps)]
        if self.header_smid_encoding == 'smid16_warpid16':
            self.headers = [
                (entry, clock, raw_sm & 0xFFFF, exit_ns, exit_clock, head)
                for entry, clock, raw_sm, exit_ns, exit_clock, head in raw_headers
            ]
            self.entry_hw_warp_ids: list[int | None] = [
                ((raw_sm >> 16) & 0xFFFF) if entry else None
                for entry, _clock, raw_sm, _exit_ns, _exit_clock, _head in raw_headers
            ]
        else:
            self.headers = raw_headers
            self.entry_hw_warp_ids = [None] * self.num_warps
        self.sync_count = 0
        self.truncated_sync_warps: set[int] = set()
        self.missing_headers = 0
        self.ambiguous_clock_warps: set[int] = set()
        self.mixed_sm_ctas: set[Dimensions] = set()
        first_sm: dict[int, int] = {}
        gx, gy, _ = grid
        for i, (entry, clock, sm, exit_ns, exit_clock, head) in enumerate(self.headers):
            self.missing_headers += entry == 0 or exit_ns < entry
            if exit_ns:
                anchors[sm].append(ClockAnchor(exit_clock, exit_ns))
            if not entry:
                continue
            cta = i // self.warps_per_cta
            if first_sm.setdefault(cta, sm) != sm:
                self.mixed_sm_ctas.add((cta % gx, cta // gx % gy, cta // (gx * gy)))
            anchors[sm].append(ClockAnchor(clock, entry))
            # Only this warp's full-width SYNC records disambiguate its 26-bit event epochs.
            previous_clock, previous_ns = clock, entry
            ambiguous = False
            if self.sync_ids or exit_ns < entry:
                spans, wrapped = self.slot_spans(i, head)
                for word, payload, sync_clock, sync_hi in self.records(i, spans):
                    global_ns = (sync_hi << 32) | payload
                    if sync_clock is None:
                        ambiguous |= exit_ns < entry
                        continue
                    if not global_ns:
                        continue
                    anchors[sm].append(ClockAnchor(sync_clock, global_ns))
                    self.sync_count += 1
                    ambiguous |= (u32_delta(previous_clock, sync_clock) > MASK26
                                  or global_ns - previous_ns >= MASK26 * MIN_NS_PER_CYCLE)
                    previous_clock, previous_ns = sync_clock, global_ns
            if ambiguous or (exit_ns >= entry and (u32_delta(previous_clock, exit_clock) > MASK26
                                                   or exit_ns - previous_ns >= MASK26 * MIN_NS_PER_CYCLE)):
                self.ambiguous_clock_warps.add(i)
        nominal = 1000.0 / sm_clock_mhz
        self.calibrators = {sm: AnchorCalibrator(samples, fallback_ns_per_cycle=nominal)
                            for sm, samples in anchors.items()}
        rates = [rate for cal in self.calibrators.values() if (rate := cal.measured_ns_per_cycle) is not None]
        fallback = statistics.median(rates) if rates else nominal
        self.mhz = round(1000.0 / fallback, 3)
        if fallback != nominal:
            for sm, cal in self.calibrators.items():
                if len(cal.measured_rates) == len(cal.segments):
                    cal.fallback_rate = fallback
                else:
                    self.calibrators[sm] = AnchorCalibrator(anchors[sm], fallback_ns_per_cycle=fallback)
        else:
            pass

    def sm_max_concurrent_ctas(self, work: TraceWork) -> dict[int, int]:
        """Sweep the half-open CTA windows already reduced from complete lifetimes."""
        changes: dict[int, Counter[int]] = defaultdict(Counter)
        for start, end, sm in work.windows.values():
            changes[sm][start] += 1
            changes[sm][end] -= 1
        peaks = {}
        for sm, deltas in changes.items():
            live = peak = 0
            for time in sorted(deltas):
                live += deltas[time]
                peak = max(peak, live)
            peaks[sm] = peak
        return peaks

    def diagnostics(self, work: TraceWork, *, filtered: bool = False) -> dict[str, object]:
        mixed_sm_ctas = len(self.mixed_sm_ctas)
        peaks = None if filtered or self.missing_headers or mixed_sm_ctas else self.sm_max_concurrent_ctas(work)
        fidelity = summarize_fidelity(
            self.report, missing_warp_lifetimes=self.missing_headers, overflow_warps=work.overflow,
            ring_wrapped_warps=work.wrapped, unmatched_events=work.unmatched,
            truncated_sync_warps=len(self.truncated_sync_warps), mixed_sm_ctas=mixed_sm_ctas,
            ambiguous_clock_warps=len(self.ambiguous_clock_warps),
            fallback_calibration_segments=sum(cal.fallback_segments for cal in self.calibrators.values()),
            fallback_sms=sum(cal.measured_ns_per_cycle is None for cal in self.calibrators.values()),
        )
        return dict(fidelity=fidelity, cta_work=summarize_cta_work(work, self.grid, peaks, self.mixed_sm_ctas, filtered=filtered))

    def slot_spans(self, index: int, head: int) -> tuple[tuple[range, ...], bool]:
        head_slot = (head - HEADER.size) // RECORD.size
        if self.mode == 'ring' and 0 <= head_slot < self.capacity:
            word, _payload = RECORD.unpack_from(self.raw, index * self.slab + HEADER.size + head_slot * RECORD.size)
            if word:
                return (range(head_slot, self.capacity), range(head_slot)), True
            else:
                return (range(head_slot),), False
        else:
            return (range(self.capacity),), False

    def records(self, index: int, spans: tuple[range, ...]) -> Iterator[tuple[int, int, int | None, int]]:
        base = index * self.slab + HEADER.size
        with memoryview(self.raw) as view:
            skip_next = False
            for span in spans:
                for slot, (word, payload) in zip(span, RECORD.iter_unpack(
                    view[base + span.start * RECORD.size:base + span.stop * RECORD.size]
                )):
                    if skip_next:
                        skip_next = False
                        continue
                    elif word == 0:
                        if self.mode == 'ring':
                            continue
                        else:
                            return
                    elif word & SITE_ID_MASK in self.sync_ids:
                        offset = base + (slot + 1) * RECORD.size
                        if offset + RECORD.size > (index + 1) * self.slab:
                            self.truncated_sync_warps.add(index)
                            return
                        clock, high = RECORD.unpack_from(view, offset)
                        yield word, payload, clock, high
                        skip_next = slot != self.capacity - 1
                    else:
                        yield word, payload, None, 0

    def warps(self, cta_filter: Dimensions | None = None, sm_filter: set[int] | None = None,
              warp_filter: set[int] | None = None, *, include_events: bool = False,
              marks_only: bool = False, visit_order: bool = False) -> Iterator[Warp]:
        site_table = self.site_table
        has_sync = bool(self.sync_ids)
        ring = self.mode == 'ring'
        gx, gy, gz = self.grid
        if cta_filter is None:
            indices = range(self.num_warps)
        else:
            x, y, z = cta_filter
            if not (0 <= x < gx and 0 <= y < gy and 0 <= z < gz):
                return
            start = ((z * gy + y) * gx + x) * self.warps_per_cta
            indices = range(start, start + self.warps_per_cta)
        for index in indices:
            entry, clock, sm, exit_ns, _, head = self.headers[index]
            if not entry or (sm_filter is not None and sm not in sm_filter):
                continue
            else:
                cta_index, local = divmod(index, self.warps_per_cta)
            if warp_filter is not None and local not in warp_filter:
                continue
            else:
                cta = (cta_index % gx, cta_index // gx % gy, cta_index // (gx * gy))
            cal = self.calibrators[sm]
            previous = cal.unwrap_entry(clock, entry)
            seg_idx, seg_start, seg_end, gt_start, gt_cap, rate = cal.monotonic_segment(previous)
            named: dict[str, deque[tuple[int, int, int, int, int]]] = defaultdict(deque)
            stack: list[tuple[str, int, int, int, int, int]] = []
            events: list[Event] = []
            intervals: list[Interval] = []
            start_order: list[int] = []
            count = unmatched = used = 0
            first = min(entry, exit_ns) if exit_ns else None
            last = max(entry, exit_ns) if exit_ns else None
            spans, wrapped = self.slot_spans(index, head)
            slot = self.entry_hw_warp_ids[index]
            base = index * self.slab + HEADER.size
            # Release the per-warp view before yielding to the caller.
            with memoryview(self.raw) as raw_view:
                for record in (
                    self.records(index, spans) if has_sync else chain.from_iterable(
                        RECORD.iter_unpack(raw_view[base + span.start * RECORD.size:base + span.stop * RECORD.size])
                        for span in spans
                    )
                ):
                    if len(record) == 4:
                        word, raw_payload, sync_clock, sync_hi = record
                    else:
                        word, raw_payload = record
                        sync_clock, sync_hi = None, 0
                        if word:
                            pass
                        elif ring:
                            continue
                        else:
                            break
                    site_id = word & SITE_ID_MASK
                    site = site_table[site_id]
                    if site is None:
                        raise ValueError(f'Unknown site_id {site_id} at warp {index}')
                    if sync_clock is None:
                        previous += ((word >> SITE_ID_BITS) - previous) & MASK26
                        if seg_end is not None and previous >= seg_end:
                            seg_idx, seg_start, seg_end, gt_start, gt_cap, rate = cal.monotonic_segment(previous, seg_idx)
                        else:
                            pass
                        ns = gt_start + round((previous - seg_start) * rate)
                        if gt_cap is not None and ns > gt_cap:
                            ns = gt_cap
                        else:
                            pass
                    else:
                        previous += (sync_clock - previous) & 0xffffffff
                        ns = (sync_hi << 32) | raw_payload
                    if sync_clock is not None:
                        used += 2
                        continue
                    else:
                        pass
                    payload = ((raw_payload if site.has_payload else 0) + site.addend) & 0xffffffff
                    count += 1
                    used += 1
                    first = ns if first is None or ns < first else first
                    last = ns if last is None or ns > last else last
                    if include_events or (marks_only and site.phase in ('mark', 'point')):
                        events.append(Event(site_id, ns, previous, payload, raw_payload))
                    else:
                        pass
                    name = site.range_name
                    if site.phase == 'start':
                        named[name].append((ns, previous, payload, site_id, count))
                    elif site.phase == 'push':
                        stack.append((name, ns, previous, payload, site_id, count))
                    elif site.phase == 'end' and named[name]:
                        start_ns, start_clock, start_payload, start_sid, ordinal = named[name].popleft()
                        intervals.append(Interval(name, start_ns, ns, previous - start_clock, start_payload, start_sid, site_id))
                        if visit_order:
                            start_order.append(ordinal)
                        else:
                            pass
                    elif site.phase == 'pop' and stack:
                        name, start_ns, start_clock, start_payload, start_sid, ordinal = stack.pop()
                        intervals.append(Interval(name, start_ns, ns, previous - start_clock, start_payload, start_sid, site_id))
                        if visit_order:
                            start_order.append(ordinal)
                        else:
                            pass
                    else:
                        unmatched += site.phase in ('end', 'pop')
            unmatched += len(stack) + sum(map(len, named.values()))
            if self.mode == 'stop':
                limit_bytes = HEADER.size + self.capacity * RECORD.size
                # A retained sync can occupy one slot beyond the logical capacity.
                sink_offset = HEADER.size + max(self.capacity, used) * RECORD.size
                if index in self.truncated_sync_warps:
                    overflow = True
                elif self.slab > limit_bytes and sink_offset + 4 <= self.slab:
                    overflow = used >= self.capacity and struct.unpack_from('<I', self.raw, index * self.slab + sink_offset)[0] != 0
                else:
                    overflow = used >= self.capacity
            else:
                overflow = False
            yield Warp(index, cta, local, sm, entry, exit_ns, events, intervals, count, unmatched,
                       overflow, wrapped, first, last, slot, start_order)


def collect_trace(scan: StandaloneScan, *, detailed: bool = False, include_events: bool = False,
                  cta_filter: Dimensions | None = None, sm_filter: set[int] | None = None,
                  warp_filter: set[int] | None = None, top_k: int = 10,
                  launch_meta: Mapping[str, object] | None = None, cluster: Dimensions | None = None,
                  combined_durations: dict[str, list[int]] | None = None) -> dict[str, object]:
    cluster, cluster_source = resolve_cluster(scan.grid, cluster,
                                              cast(Sequence[int] | None, (launch_meta or {}).get('cluster')),
                                              existing=(scan.cluster, scan.cluster_source))
    durations: dict[str, list[int]] = defaultdict(list)
    cycles: dict[str, list[int]] = defaultdict(list)
    slowest: list[tuple[int, int, Interval, int, Dimensions, int]] = []
    payloads: set[int] = set()
    work = TraceWork()
    lifetimes: list[int] = []
    lifetime_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    range_rows: list[dict[str, object]] = []
    warp_lifetimes: list[WarpLifetime] = []
    visits = VisitDynamics()
    site_table = scan.site_table
    earliest: int | None = None
    latest: int | None = None
    active = events = ranges = 0
    for warp in scan.warps(cta_filter, sm_filter, warp_filter, include_events=include_events, visit_order=True):
        truncated = bool(warp.overflow or warp.wrapped or warp.unmatched or warp.exit < warp.entry)
        if truncated:
            last_phase, status = None, 'incomplete_history'
        elif warp.ranges:
            last_phase = max(warp.ranges, key=lambda r: (r.end, r.start)).name
            status = 'recorded'
        else:
            last_phase, status = None, 'no_recorded_range'
        warp_lifetimes.append(WarpLifetime(warp.entry, warp.exit, warp.sm, warp.cta, warp.local, last_phase, status))
        # Nested push/pop visits close inside-out. Opening record ordinals survive clock quantization.
        ordered_visits = sorted(zip(warp.range_start_order, warp.ranges)) if not truncated else []
        visits.observe(warp.local, (interval for _, interval in ordered_visits), truncated)
        active += 1
        events += warp.event_count
        work.observe(warp)
        if warp.first_ns is not None and warp.last_ns is not None:
            earliest = warp.first_ns if earliest is None else min(earliest, warp.first_ns)
            latest = warp.last_ns if latest is None else max(latest, warp.last_ns)
        if warp.exit >= warp.entry:
            lifetimes.append(warp.exit - warp.entry)
        if detailed:
            location: dict[str, object] = dict(
                warp_index=warp.index, cta_id=list(warp.cta), warp_in_cta=warp.local, sm_id=warp.sm
            )
            if warp.entry_hw_warp_id is not None:
                location['entry_hw_warp_id'] = warp.entry_hw_warp_id
            if warp.exit:
                lifetime_rows.append(dict(location, start_ns=warp.entry, end_ns=warp.exit,
                                          duration_ns=warp.exit - warp.entry))
            for event in warp.events:
                site = cast(Site, site_table[event.site_id])
                event_rows.append(dict(location, site_id=event.site_id, name=site.name, phase=site.phase,
                                       ts_ns=event.timestamp, sm_cycles=event.clock, payload=event.payload,
                                       raw_payload=event.raw_payload))
        for interval in warp.ranges:
            duration = interval.end - interval.start
            ranges += 1
            durations[interval.name].append(duration)
            cycles[interval.name].append(interval.cycles)
            payloads.add(interval.payload)
            if top_k > 0 and (len(slowest) < top_k or duration > slowest[0][0]):
                item = duration, -ranges, interval, warp.sm, warp.cta, warp.local
                if len(slowest) < top_k:
                    heapq.heappush(slowest, item)
                else:
                    heapq.heapreplace(slowest, item)
            if detailed:
                range_rows.append(dict(location, name=interval.name, start_ns=interval.start, end_ns=interval.end,
                                       duration_ns=duration, duration_sm_cycles=interval.cycles, payload=interval.payload))

    unmatched, overflow, wrapped = work.unmatched, work.overflow, work.wrapped
    phase_stats: dict[str, dict[str, int]] = {}
    for name, times in sorted(durations.items()):
        times.sort()
        cycles[name].sort()
        n = len(times)
        median = times[n // 2]
        median_cycles = cycles[name][n // 2]
        phase_stats[name] = dict(count=n, min_ns=times[0], max_ns=times[-1], p50_ns=median, median_ns=median,
                                 p95_ns=times[int(n * .95)], p50_cycles=median_cycles, median_sm_cycles=median_cycles)
        if combined_durations is not None:
            combined_durations.setdefault(name, []).extend(times)
    span = latest - earliest if earliest is not None and latest is not None else 0
    lifetimes.sort()
    windows = sorted((end - start, cta, sm) for cta, (start, end, sm) in work.windows.items())
    n = len(windows)
    lifetime_stats = dict(min_ns=lifetimes[0] if lifetimes else 0, max_ns=lifetimes[-1] if lifetimes else 0,
                          p50_ns=lifetimes[len(lifetimes) // 2] if lifetimes else 0, kernel_span_ns=span)
    result: dict[str, object] = dict(
        schema_version=2, kernel=scan.kernel, candidate_register_count=scan.report.get('candidate_register_count'),
        original_register_count=scan.report.get('original_register_count'), backend=scan.backend,
        clock_policy='standalone_sm_clock_with_globaltimer_anchors',
        grid=list(scan.grid), block=list(scan.block), num_warps=scan.num_warps, active_warps=active,
        anchored_sms=len(scan.calibrators), inline_sync_anchors=scan.sync_count, effective_sm_clock_mhz=scan.mhz,
        overflow_mode=scan.mode, capacity_per_warp=scan.capacity, total_events=events, total_ranges=ranges,
        unmatched_events=unmatched, overflow_warps=overflow, ring_wrapped_warps=wrapped, phase_stats=phase_stats,
        clock_bounds=dict(min_ts_ns=earliest, max_ts_ns=latest, kernel_span_ns=span),
        launch_meta=dict(launch_meta or {}), cluster=cluster, cluster_source=cluster_source,
        top_slowest=[dict(name=r.name, duration_ns=d, cycles=r.cycles, sm_id=sm, cta_id=list(cta),
                          warp_in_cta=w, payload=r.payload) for d, _, r, sm, cta, w in sorted(slowest, reverse=True)],
        payload_summary=dict(unique_count=len(payloads), min=min(payloads, default=None),
                             max=max(payloads, default=None), total=ranges),
        cta_summary=dict(cta_count=n, min_duration_ns=windows[0][0] if n else 0,
                         p50_duration_ns=windows[n // 2][0] if n else 0, p95_duration_ns=windows[int(n * .95)][0] if n else 0,
                         max_duration_ns=windows[-1][0] if n else 0, median_cta=list(windows[n // 2][1]) if n else None,
                         median_sm=windows[n // 2][2] if n else None),
        warp_lifetime_summary=lifetime_stats,
    )
    result.update(scan.diagnostics(work, filtered=any(f is not None for f in (cta_filter, sm_filter, warp_filter))))
    missing_headers = scan.missing_headers
    reasons = [reason for reason, applies in (
        ('cta_filtered', cta_filter is not None), ('sm_filtered', sm_filter is not None),
        ('warp_filtered', warp_filter is not None), ('missing_warp_lifetimes', missing_headers > 0),
        ('ring_wrapped', wrapped > 0),
        ('overflow', overflow > 0), ('unmatched_events', unmatched > 0),
    ) if applies]
    result['launch_tail'] = summarize_launch_tail(warp_lifetimes, scan.num_warps, missing_headers,
                                                  cluster, scan.grid, reasons, min(5, top_k), windows=work.windows)
    result['visit_dynamics'] = summarize_visit_dynamics(visits)
    result['clock_summary'] = summarize_clock_coverage(
        scan.mhz, {sm: 1000 / rate for sm, cal in scan.calibrators.items()
                   if (rate := cal.measured_ns_per_cycle) is not None},
        {sm: cal.anchors for sm, cal in scan.calibrators.items()}, scan.sync_count,
        (MIN_NS_PER_CYCLE, MAX_NS_PER_CYCLE),
    )
    if detailed:
        result.update(ranges=range_rows, warp_lifetimes=lifetime_rows)
        if include_events:
            result['events'] = event_rows
    return result


def decode_standalone_buffer(raw: Buffer, report: Mapping[str, object], *, grid: Dimensions, block: Dimensions,
                             sm_clock_mhz: float | None = None, cta_filter: Dimensions | None = None,
                             sm_filter: set[int] | None = None, warp_filter: set[int] | None = None,
                             include_events: bool = True, cluster: Dimensions | None = None) -> dict[str, object]:
    scan = StandaloneScan(raw, report, grid, block, DEFAULT_SM_CLOCK_MHZ if sm_clock_mhz is None else sm_clock_mhz, cluster=cluster)
    return collect_trace(scan, detailed=True, include_events=include_events, cta_filter=cta_filter,
                         sm_filter=sm_filter, warp_filter=warp_filter)


def summarize_standalone_buffer(raw: Buffer, report: Mapping[str, object], *, grid: Dimensions, block: Dimensions,
                                launch_meta: Mapping[str, object] | None = None, top_k: int = 10,
                                cluster: Dimensions | None = None) -> dict[str, object]:
    scan = StandaloneScan(raw, report, grid, block, cluster=cluster,
                          launch_cluster=cast(Sequence[int] | None, (launch_meta or {}).get('cluster')))
    return collect_trace(scan, launch_meta=launch_meta, top_k=top_k)


@dataclass
class Capture:
    path: Path
    report: Mapping[str, object]
    launch: Mapping[str, object]
    cluster_override: Dimensions | None = None

    @classmethod
    def from_dir(cls, directory: str | Path) -> Capture:
        return captures_from_dir(Path(directory))[0]

    @contextmanager
    def buffer(self) -> Iterator[Buffer]:
        if self.path.suffix == '.gz':
            with gzip.open(self.path, 'rb') as compressed:
                yield compressed.read()
        else:
            with self.path.open('rb') as stream:
                if self.path.stat().st_size == 0:
                    yield b''
                else:
                    with mmap(stream.fileno(), 0, access=ACCESS_READ) as raw:
                        yield raw

    @contextmanager
    def scan(self, sm_clock_mhz: float = DEFAULT_SM_CLOCK_MHZ) -> Iterator[StandaloneScan]:
        if not self.launch.get('grid') or not self.launch.get('block'):
            raise ValueError('Raw trace decoding requires launch grid and block dimensions')
        with self.buffer() as raw:
            yield StandaloneScan(raw, self.report, dimensions(cast(Sequence[int], self.launch['grid'])),
                                 dimensions(cast(Sequence[int], self.launch['block'])), sm_clock_mhz,
                                 cluster=self.cluster_override, launch_cluster=cast(Sequence[int] | None, self.launch.get('cluster')))


def write_json(path: Path, obj: dict[str, object], *, readable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as output:
        json.dump(obj, output, indent=2 if readable else None, separators=None if readable else (',', ':'))
        output.write('\n')


class SourceTrace:
    """Size a zeroed device buffer before launch, then save its host copy."""

    def __init__(self, cubin: str | Path, *, grid: tuple[int, int, int], block: tuple[int, int, int],
                 kernel: str | None = None) -> None:
        if len(grid) != 3 or len(block) != 3 or min(*grid, *block) <= 0 or prod(block) % 32:
            raise ValueError('Expected positive 3D dimensions and a whole number of warps per block')
        from .markers import source_report

        image = Path(cubin).read_bytes()
        self.report = source_report(image, kernel)
        self.grid = grid
        self.block = block
        self.nbytes = prod(grid) * (prod(block) // 32) * cast(int, self.report['warp_slab_bytes'])

    def save(self, directory: str | Path, raw: bytes | bytearray) -> dict[str, object]:
        """Decode one completed device-to-host copy into a new capture directory."""
        if len(raw) != self.nbytes:
            raise ValueError(f'Expected {self.nbytes} trace bytes, got {len(raw)}')
        launch: dict[str, object] = dict(grid=list(self.grid), block=list(self.block))
        scan = StandaloneScan(raw, self.report, self.grid, self.block)
        if scan.missing_headers:
            raise ValueError('Missing or inverted warp anchors. Check AIKET_TRACE_SCOPE and launch dimensions')
        summary = collect_trace(scan, launch_meta=launch)
        output = Path(directory)
        output.mkdir(parents=True)
        (output / 'trace.bin').write_bytes(raw)
        write_json(output / 'launch.json', launch)
        write_json(output / 'patched.json', self.report, readable=True)
        write_json(output / 'summary.json', summary)
        return summary


def rank_captures(directory: Path, report: Mapping[str, object]) -> list[Capture]:
    captures: list[Capture] = []
    for path in sorted(directory.glob('trace_*.bin')):
        launch_path = directory / f'launch_{path.stem[6:]}.json'
        captures.append(Capture(path, report, json.loads(launch_path.read_text())))
    for path in directory.glob('launch_*.json'):
        if not (directory / f'trace_{path.stem[7:]}.bin').is_file():
            raise FileNotFoundError(f'Missing rank buffer for {path}')
        else:
            continue
    captures.sort(key=lambda c: (int(c.launch['rank']) if c.launch.get('rank') is not None else 10**9,
                                 int(c.launch.get('device', 0))))
    return captures


def captures_from_dir(directory: Path) -> list[Capture]:
    report = json.loads((directory / 'patched.json').read_text())
    return rank_captures(directory / 'ranks', report) or [
        Capture(directory / 'trace.bin', report, json.loads((directory / 'launch.json').read_text()))
    ]


def load_trace(trace_dir: str | Path, *, cluster: Dimensions | None = None, cta: Sequence[int] | None = None,
               sm: int | Sequence[int] | None = None, warps: Sequence[int] | None = None,
               include_events: bool = True) -> dict[str, object]:
    """Load calibrated rows for a capture. Warp numbers are local to each CTA."""
    capture = Capture.from_dir(trace_dir)
    capture.cluster_override = cluster
    with capture.scan() as scan:
        return collect_trace(scan, detailed=True, include_events=include_events, launch_meta=capture.launch,
                             cta_filter=dimensions(cta) if cta is not None else None,
                             sm_filter={sm} if isinstance(sm, int) else set(sm) if sm is not None else None,
                             warp_filter=set(warps) if warps is not None else None)


def align_trace_clocks(
    traces: Sequence[Mapping[str, object]],
    *,
    align: str = 'auto',
) -> dict[str, object]:
    """Compute per-rank offsets from capture summaries without materializing event rows."""
    if align not in ('auto', 'none', 'global_timer'):
        raise ValueError(f'Unsupported merge alignment mode: {align!r}')
    if not traces:
        raise ValueError('Clock alignment requires at least one capture')

    max_auto_host_slack_ns = 50_000_000
    bounds_list: list[tuple[int, int]] = []
    launches = [cast(Mapping[str, object], trace.get('launch_meta', {})) for trace in traces]
    for trace in traces:
        bounds = cast(Mapping[str, int | None], trace['clock_bounds'])
        bounds_list.append((bounds['min_ts_ns'] or 0, bounds['max_ts_ns'] or 0))
    hostnames = {launch.get('hostname', 'unknown') for launch in launches}
    same_host = len(hostnames) == 1

    host_sync_anchors: list[tuple[int, int | None] | None] = []
    for lm, (lo_ns, hi_ns) in zip(launches, bounds_list):
        if same_host:
            h_launch = lm.get('host_launch_monotonic_ns')
            h_sync = lm.get('host_sync_monotonic_ns')
        else:
            h_launch = lm.get('host_launch_realtime_ns')
            h_sync = lm.get('host_sync_realtime_ns')
        if isinstance(h_sync, int) and h_sync > 0:
            if isinstance(h_launch, int) and h_launch > 0 and h_sync >= h_launch:
                slack: int | None = (h_sync - h_launch) - max(0, hi_ns - lo_ns)
            else:
                slack = None
            host_sync_anchors.append((h_sync, slack))
        else:
            host_sync_anchors.append(None)

    all_have_host_sync = all(item is not None for item in host_sync_anchors)
    slacks = [item[1] for item in host_sync_anchors if item is not None and item[1] is not None]
    max_slack_ns = max(slacks) if slacks else None

    if align == 'none':
        resolved_align = 'none'
        align_reason = 'kept original device timestamps'
        final_offsets = [0] * len(traces)
    elif align == 'global_timer':
        resolved_align = 'global_timer'
        align_reason = 'subtracted the earliest GPU timestamp from all ranks'
        global_origin = min(lo_ns for lo_ns, _ in bounds_list)
        final_offsets = [-global_origin] * len(traces)
    elif all_have_host_sync and (max_slack_ns is None or max_slack_ns <= max_auto_host_slack_ns):
        resolved_align = 'host_sync'
        clock_kind = 'CLOCK_MONOTONIC_RAW' if same_host else 'CLOCK_REALTIME'
        align_reason = f'anchored GPU exits to {clock_kind} (max bracket slack={max_slack_ns} ns)'
        raw_offsets = [anchor[0] - hi for (_, hi), anchor in zip(bounds_list, host_sync_anchors)
                       if anchor is not None]
        global_origin = min(lo + offset for (lo, _), offset in zip(bounds_list, raw_offsets))
        final_offsets = [offset - global_origin for offset in raw_offsets]
    else:
        resolved_align = 'launch_start'
        align_reason = f'aligned rank starts to zero (host sync unavailable or bracket slack={max_slack_ns} ns)'
        final_offsets = [-lo for lo, _ in bounds_list]

    rank_summaries: list[dict[str, object]] = []
    for idx, (trace, (lo_ns, hi_ns), launch, offset_ns, anchor) in enumerate(
        zip(traces, bounds_list, launches, final_offsets, host_sync_anchors)
    ):
        rank = launch.get('rank')
        device = launch.get('device')
        if rank is not None:
            label = f'rank{rank}'
        elif isinstance(device, int) and device >= 0:
            label = f'gpu{device}'
        else:
            label = f'trace{idx}'
        rank_summaries.append({
            'index': idx,
            'label': label,
            'kernel': str(trace.get('kernel', '')),
            'backend': trace.get('backend', 'unknown'),
            'rank': rank,
            'device': device,
            'device_uuid': launch.get('device_uuid', ''),
            'hostname': launch.get('hostname', 'unknown'),
            'pid': launch.get('pid'),
            'effective_sm_clock_mhz': trace.get('effective_sm_clock_mhz'),
            'anchored_sms': trace.get('anchored_sms', 0),
            'active_warps': trace.get('active_warps', 0),
            'num_warps': trace.get('num_warps', 0),
            'total_events': trace.get('total_events', 0),
            'total_ranges': trace.get('total_ranges', 0),
            'unmatched_events': trace.get('unmatched_events', 0),
            'overflow_warps': trace.get('overflow_warps', 0),
            'kernel_span_ns': max(0, hi_ns - lo_ns),
            'aligned_start_ns': lo_ns + offset_ns,
            'aligned_end_ns': hi_ns + offset_ns,
            'offset_applied_ns': offset_ns,
            'host_bracket_slack_ns': anchor[1] if anchor is not None else None,
            'phase_stats': trace.get('phase_stats', {}),
        })
    backends = {row['backend'] for row in rank_summaries}
    return {
        'kind': 'merged_multi_gpu_trace',
        'backend': backends.pop() if len(backends) == 1 else 'mixed',
        'align_requested': align, 'align_resolved': resolved_align, 'align_reason': align_reason,
        'same_host': same_host, 'rank_count': len(traces), 'ranks': rank_summaries,
    }


def combined_phase_statistics(combined_durs: Mapping[str, list[int]], traces: Sequence[Mapping[str, object]]
                              ) -> dict[str, dict[str, object]]:
    per_rank_medians: dict[str, list[int]] = defaultdict(list)
    for trace in traces:
        phase_stats = trace.get('phase_stats')
        if isinstance(phase_stats, Mapping):
            for pname, pstat in phase_stats.items():
                if isinstance(pstat, Mapping) and isinstance(pstat.get('median_ns'), int):
                    per_rank_medians[str(pname)].append(int(pstat['median_ns']))
                else:
                    pass
        else:
            pass

    combined_phase_stats: dict[str, dict[str, object]] = {}
    for name, durs in sorted(combined_durs.items()):
        ordered = sorted(durs)
        n = len(ordered)
        rank_meds = per_rank_medians.get(name, [])
        if rank_meds and min(rank_meds) > 0:
            straggler_ratio: float | None = round(max(rank_meds) / min(rank_meds), 3)
        else:
            straggler_ratio = None
        combined_phase_stats[name] = {
            'count': n,
            'median_ns': ordered[n // 2],
            'p95_ns': ordered[min(n - 1, int(n * 0.95))],
            'min_ns': ordered[0],
            'max_ns': ordered[-1],
            'rank_median_min_ns': min(rank_meds) if rank_meds else None,
            'rank_median_max_ns': max(rank_meds) if rank_meds else None,
            'straggler_ratio': straggler_ratio,
        }

    return combined_phase_stats


def summarize_captures(
    captures: Sequence[Capture],
    align: str = 'auto',
) -> dict[str, object]:
    pooled: dict[str, list[int]] = {}
    summaries: list[dict[str, object]] = []
    for capture in captures:
        with capture.scan() as scan:
            summary = collect_trace(scan, launch_meta=capture.launch, combined_durations=pooled)
        summaries.append(summary)
    merged = align_trace_clocks(summaries, align=align)
    merged['schema_version'] = 2
    merged['combined_phase_stats'] = combined_phase_statistics(pooled, summaries)
    for rank, summary in zip(cast(list[dict[str, object]], merged['ranks']), summaries):
        rank.update(summary)
    return merged


if __name__ == '__main__':
    raise SystemExit('Use "aiket decode" or "python3 -m aiket decode"')
