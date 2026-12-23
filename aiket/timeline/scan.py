"""Reconstruct warp-local records and calibrated clocks from one launch."""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from itertools import chain
from mmap import mmap
import statistics
import struct
from typing import cast

from .calibration import AnchorCalibrator, ClockAnchor, DEFAULT_SM_CLOCK_MHZ, MIN_NS_PER_CYCLE, u32_delta
from ..site_format import SITE_ID_BITS, SITE_ID_MASK, WARP_HEADER_BYTES, WARP_RECORD_BYTES, infer_phase_and_name
from .trace_format import Dimensions, Event, Interval, Site, Warp


def resolve_cluster(grid: Dimensions | None, override: Sequence[int] | None = None,
                    launch: Sequence[int] | None = None, static: Sequence[int] | None = None,
                    *, existing: tuple[Dimensions | None, str] = (None, 'unknown')) -> tuple[Dimensions | None, str]:
    selected, source = existing
    precedence = ('override', 'launch', 'static_elf', 'unknown')
    for name, dims in (('override', override), ('launch', launch), ('static_elf', static)):
        if dims is None:
            continue
        elif not isinstance(dims, Sequence) or len(dims) != 3 or any(type(v) is not int or v <= 0 for v in dims):
            raise ValueError(f'{name} cluster must have three positive integer dimensions: {dims}')
        shape = dims[0], dims[1], dims[2]
        if selected is not None and selected != shape:
            raise ValueError(f'{source} cluster {selected} conflicts with {name} cluster {shape}')
        elif selected is None or precedence.index(name) < precedence.index(source):
            selected, source = shape, name
    if selected and grid and any(n % c for n, c in zip(grid, selected)):
        raise ValueError(f'grid {grid} is not divisible by {source} cluster {selected}')
    return selected, source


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
        self.record_mode = str(report.get('record_mode', 'timeline'))
        self.reg_ranges = list(cast(Sequence[Mapping[str, object]], report.get('reg_ranges', ())))
        self.capacity = int(cast(int | str, report['capacity_per_warp']))
        self.slab = int(cast(int | str, report['warp_slab_bytes']))
        self.mode = str(report.get('overflow_mode', 'stop'))
        self.header_smid_encoding = str(report.get('header_smid_encoding', 'smid32'))
        if self.header_smid_encoding not in ('smid32', 'smid16_warpid16'):
            raise ValueError(f'Unsupported header_smid_encoding: {self.header_smid_encoding!r}')
        if (int(cast(int | str, report['warp_header_bytes'])), int(cast(int | str, report['warp_record_bytes']))) != (WARP_HEADER_BYTES, WARP_RECORD_BYTES):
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
            payload_width = int(cast(int | str, info.get('payload_width', 32)))
            if payload_width not in (32, 64):
                raise ValueError(f'Invalid payload_width for site {site_id}: {payload_width}')
            self.sites[site_id] = Site(name, phase, range_name or name, addend, has_payload, payload_width)
        self.sync_ids = {i for i, site in self.sites.items() if site.phase == 'sync'}
        self.wide_ids = {i for i, site in self.sites.items() if site.payload_width == 64 and site.phase != 'sync'}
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
            if not self.sites:
                continue
            if self.record_mode != 'timeline':
                if self.record_mode == 'reg-last' and self.reg_ranges:
                    # 32-bit SM clock wraps every 2^32 cycles; flag multi-epoch lifetimes
                    # or recorded timestamps falling outside [entry_clock, exit_clock].
                    ambiguous_reg = exit_ns < entry or (exit_ns - entry) >= (1 << 32) * MIN_NS_PER_CYCLE
                    if not ambiguous_reg:
                        lifetime_cyc = u32_delta(clock, exit_clock)
                        for idx, rinfo in enumerate(self.reg_ranges):
                            off = int(cast(int | str, rinfo.get('offset_bytes', HEADER.size + idx * RECORD.size)))
                            t_start, t_end = RECORD.unpack_from(self.raw, i * self.slab + off)
                            if t_start == 0 and t_end == 0:
                                continue
                            if u32_delta(clock, t_start) + u32_delta(t_start, t_end) > lifetime_cyc:
                                ambiguous_reg = True
                                break
                    if ambiguous_reg:
                        self.ambiguous_clock_warps.add(i)
                continue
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
                if cal.fallback_segments == 0:
                    cal.fallback_rate = fallback
                else:
                    self.calibrators[sm] = AnchorCalibrator(anchors[sm], fallback_ns_per_cycle=fallback)

    @property
    def time_origin(self) -> int:
        """First valid entry, in global timer nanoseconds, across the full launch."""
        return min((entry for entry, *_ in self.headers if entry), default=0)

    def slot_spans(self, index: int, head: int) -> tuple[tuple[range, ...], bool]:
        head_slot = (head - HEADER.size) // RECORD.size
        if self.mode == 'ring' and self.wide_ids:
            has_narrow = any(sid not in self.wide_ids and sid not in self.sync_ids for sid in self.sites)
            if has_narrow or self.capacity % 2 != 0:
                raise ValueError('Mixed-width or odd-capacity 64-bit ring traces cannot be safely reconstructed')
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
                    elif word & SITE_ID_MASK in self.wide_ids:
                        offset = base + (slot + 1) * RECORD.size
                        if offset + RECORD.size > (index + 1) * self.slab:
                            self.truncated_sync_warps.add(index)
                            return
                        high, _pad = RECORD.unpack_from(view, offset)
                        yield word, (high << 32) | payload, None, 0
                        skip_next = slot != self.capacity - 1
                    else:
                        yield word, payload, None, 0

    def reg_counters(self, cta_filter: Dimensions | None = None, sm_filter: set[int] | None = None,
                     warp_filter: set[int] | None = None) -> Iterator[tuple[int, Dimensions, int, int, int, int, float, list[tuple[str, int, int]]]]:
        """Yield per-warp register-only counter records `(name, w0, w1)` for reg-sum/reg-last captures."""
        if self.record_mode == 'timeline' or not self.reg_ranges:
            return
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
            entry, clock, sm, exit_ns, _, _ = self.headers[index]
            if not entry or (sm_filter is not None and sm not in sm_filter):
                continue
            cta_index, local = divmod(index, self.warps_per_cta)
            if warp_filter is not None and local not in warp_filter:
                continue
            cta = (cta_index % gx, cta_index // gx % gy, cta_index // (gx * gy))
            cal = self.calibrators[sm]
            previous = cal.unwrap_entry(clock, entry)
            _, _, _, _, _, rate = cal.monotonic_segment(previous)
            base = index * self.slab + HEADER.size
            pairs: list[tuple[str, int, int]] = []
            for idx, rinfo in enumerate(self.reg_ranges):
                off = int(cast(int | str, rinfo.get('offset_bytes', HEADER.size + idx * RECORD.size)))
                w0, w1 = RECORD.unpack_from(self.raw, index * self.slab + off)
                pairs.append((str(rinfo['name']), w0, w1))
            yield index, cta, local, sm, entry, exit_ns, rate, pairs

    def warps(self, cta_filter: Dimensions | None = None, sm_filter: set[int] | None = None,
              warp_filter: set[int] | None = None, *, include_events: bool = False,
              marks_only: bool = False, visit_order: bool = False) -> Iterator[Warp]:
        site_table = self.site_table
        has_two_slot = bool(self.sync_ids or self.wide_ids)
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
            site_counts: dict[int, int] = {}
            intervals: list[Interval] = []
            start_order: list[int] = []
            end_order: list[int] = []
            count = unmatched = used = 0
            first = min(entry, exit_ns) if exit_ns else None
            last = max(entry, exit_ns) if exit_ns else None
            spans, wrapped = self.slot_spans(index, head)
            slot = self.entry_hw_warp_ids[index]
            base = index * self.slab + HEADER.size
            if self.record_mode != 'timeline':
                # Map each range name to its (start_sid, end_sid) from self.sites for accurate site_counts.
                range_sids: dict[str, tuple[int, int]] = {}
                for sid, sinfo in self.sites.items():
                    s_id, e_id = range_sids.get(sinfo.range_name, (0, 0))
                    if sinfo.phase == 'start':
                        s_id = sid
                    elif sinfo.phase == 'end':
                        e_id = sid
                    range_sids[sinfo.range_name] = (s_id, e_id)
                if self.record_mode == 'reg-last' and self.reg_ranges:
                    for idx, rinfo in enumerate(self.reg_ranges):
                        off = int(cast(int | str, rinfo.get('offset_bytes', HEADER.size + idx * RECORD.size)))
                        t_start, t_end = RECORD.unpack_from(self.raw, index * self.slab + off)
                        if t_start == 0 and t_end == 0:
                            continue
                        name = str(rinfo['name'])
                        delta_cyc = u32_delta(t_start, t_end)
                        start_cyc = previous + u32_delta(clock, t_start)
                        s_seg = cal.monotonic_segment(start_cyc, seg_idx)
                        start_ns = s_seg[3] + round((start_cyc - s_seg[1]) * s_seg[5])
                        if s_seg[4] is not None and start_ns > s_seg[4]:
                            start_ns = s_seg[4]
                        end_cyc = start_cyc + delta_cyc
                        e_seg = cal.monotonic_segment(end_cyc, s_seg[0])
                        end_ns = e_seg[3] + round((end_cyc - e_seg[1]) * e_seg[5])
                        if e_seg[4] is not None and end_ns > e_seg[4]:
                            end_ns = e_seg[4]
                        s_sid, e_sid = range_sids.get(name, (0, 0))
                        intervals.append(Interval(name, start_ns, end_ns, delta_cyc, 0, s_sid, e_sid))
                        if include_events:
                            events.append(Event(s_sid, start_ns, start_cyc, 0, 0))
                            events.append(Event(e_sid, end_ns, end_cyc, 0, 0))
                        if s_sid:
                            site_counts[s_sid] = site_counts.get(s_sid, 0) + 1
                        if e_sid:
                            site_counts[e_sid] = site_counts.get(e_sid, 0) + 1
                        count += 2
                        if visit_order:
                            start_order.append(count - 1)
                            end_order.append(count)
                elif self.record_mode == 'reg-sum' and self.reg_ranges:
                    for idx, rinfo in enumerate(self.reg_ranges):
                        off = int(cast(int | str, rinfo.get('offset_bytes', HEADER.size + idx * RECORD.size)))
                        _sum_cyc, r_cnt = RECORD.unpack_from(self.raw, index * self.slab + off)
                        if r_cnt == 0:
                            continue
                        s_sid, e_sid = range_sids.get(str(rinfo['name']), (0, 0))
                        if s_sid:
                            site_counts[s_sid] = site_counts.get(s_sid, 0) + r_cnt
                        if e_sid:
                            site_counts[e_sid] = site_counts.get(e_sid, 0) + r_cnt
                yield Warp(index, cta, local, sm, entry, exit_ns, events, intervals, count, 0,
                           False, False, first, last, slot, start_order, end_order, site_counts)
                continue
            # Release the per-warp view before yielding to the caller.
            with memoryview(self.raw) as raw_view:
                for record in (
                    self.records(index, spans) if has_two_slot else chain.from_iterable(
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
                        ns = gt_start + round((previous - seg_start) * rate)
                        if gt_cap is not None and ns > gt_cap:
                            ns = gt_cap
                    else:
                        previous += (sync_clock - previous) & 0xffffffff
                        ns = (sync_hi << 32) | raw_payload
                    if sync_clock is not None:
                        used += 2
                        continue
                    mask = 0xFFFFFFFFFFFFFFFF if site.payload_width == 64 else 0xFFFFFFFF
                    payload = ((raw_payload if site.has_payload else 0) + site.addend) & mask
                    site_counts[site_id] = site_counts.get(site_id, 0) + 1
                    count += 1
                    used += 2 if site.payload_width == 64 else 1
                    first = ns if first is None or ns < first else first
                    last = ns if last is None or ns > last else last
                    if include_events or (marks_only and site.phase in ('mark', 'point')):
                        events.append(Event(site_id, ns, previous, payload, raw_payload))
                    name = site.range_name
                    if site.phase == 'start':
                        named[name].append((ns, previous, payload, site_id, count))
                        continue
                    elif site.phase == 'push':
                        stack.append((name, ns, previous, payload, site_id, count))
                        continue
                    elif site.phase == 'end' and named[name]:
                        start_ns, start_clock, start_payload, start_sid, ordinal = named[name].popleft()
                    elif site.phase == 'pop' and stack:
                        name, start_ns, start_clock, start_payload, start_sid, ordinal = stack.pop()
                    else:
                        unmatched += site.phase in ('end', 'pop')
                        continue
                    intervals.append(Interval(name, start_ns, ns, previous - start_clock, start_payload, start_sid, site_id))
                    if not visit_order:
                        continue
                    start_order.append(ordinal)
                    end_order.append(count)
            unmatched += len(stack) + sum(map(len, named.values()))
            if self.mode == 'stop' and self.capacity:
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
                       overflow, wrapped, first, last, slot, start_order, end_order, site_counts)
