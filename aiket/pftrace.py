"""Stream Perfetto TrackEvent protobuf packets using the standard library."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import gzip
from io import BufferedWriter
from itertools import count
from pathlib import Path
import struct
from typing import BinaryIO, cast

from .decode import (Buffer, Capture, Dimensions, Interval, StandaloneScan, captures_from_dir, dimensions,
                     memory_observation_reasons, summarize_captures)
from .hw.analyze import (GapAttribution, IMBALANCE_EXPAND_THRESHOLD, compute_sm_pressure_series,
                         compute_wg_phase_skew, summarize_launch_tma_memory)
from .hw.spec import DEFAULT_SM90_SPEC, MachineSpec, MeasuredSpan, MeasuredTransition


def varint(value: int) -> bytes:
    if value < 0:
        raise ValueError(f'Negative unsigned protobuf value: {value}')
    encoded = bytearray()
    while value >= 128:
        encoded.append(128 | (value & 127))
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def uint(field: int, value: int) -> bytes:
    return varint(field << 3) + varint(value)


def message(field: int, contents: bytes) -> bytes:
    return varint(field << 3 | 2) + varint(len(contents)) + contents


@contextmanager
def packet_stream(path: str | Path) -> Iterator[BinaryIO]:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == '.gz':
        with gzip.open(output, 'wb', compresslevel=1) as compressed, BufferedWriter(compressed, 65536) as buffered:
            yield buffered
    else:
        with output.open('wb', buffering=65536) as stream:
            yield stream


class TrackWriter:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.uuids = count(1)
        self.sequence = 0
        self.track_count = 0
        self.event_count = 0
        self.packet_count = 0
        self.processes: dict[int, int] = {}
        self.names: dict[str, int] = {}
        self.rank_label: str | int | None = None

    def packet(self, body: bytes) -> None:
        self.stream.write(message(1, uint(10, self.sequence) + body))
        self.packet_count += 1

    def begin_rank(self, names: Sequence[str], label: str | int | None) -> None:
        self.sequence += 1
        self.rank_label = label
        self.processes.clear()
        self.names = {name: i for i, name in enumerate(dict.fromkeys(['warp_lifetime', *names]), 1)}
        entries = [(1, 1, 'aiket'), (3, 1, 'payload'), (3, 2, 'cycles')]
        entries.extend((2, iid, name) for name, iid in self.names.items())
        interned = b''.join(message(field, uint(1, iid) + message(2, name.encode()))
                           for field, iid, name in entries)
        self.packet(uint(13, 1) + message(12, interned))

    def descriptor(self, uuid: int, name: str, body: bytes) -> None:
        self.packet(message(60, uint(1, uuid) + message(2, name.encode()) + body))
        self.track_count += 1

    def counter_descriptor(self, uuid: int, name: str, parent_uuid: int, unit_name: str) -> None:
        counter_meta = message(6, unit_name.encode())
        self.descriptor(uuid, name, uint(5, parent_uuid) + message(8, counter_meta))

    def counter_event(self, uuid: int, timestamp: int, value: int | float) -> None:
        counter = varint(44 << 3 | 1) + struct.pack('<d', value) if isinstance(value, float) else uint(30, max(0, value))
        body = uint(9, 4) + uint(11, uuid) + counter
        self.packet(uint(8, timestamp) + uint(13, 2) + message(11, body))
        self.event_count += 1

    def named_slice_event(self, uuid: int, timestamp: int, kind: int, label: str = '') -> None:
        body = uint(9, kind) + uint(11, uuid)
        if kind != 2 and label:
            body += uint(3, 1) + message(23, label.encode())
        else:
            pass
        self.packet(uint(8, timestamp) + uint(13, 2) + message(11, body))
        self.event_count += 1

    def event(self, uuid: int, timestamp: int, kind: int, name: str = '',
              payload: int = 0, cycles: int | None = None) -> None:
        body = uint(9, kind) + uint(11, uuid)
        if kind != 2:
            body += uint(3, 1) + uint(10, self.names[name])
        else:
            pass
        for key, value in ((1, payload or None), (2, cycles)):
            if value is not None:
                body += message(4, uint(1, key) + uint(3, value))
            else:
                continue
        self.packet(uint(8, timestamp) + uint(13, 2) + message(11, body))
        self.event_count += 1

    def warp(self, sm: int, cta: Dimensions, local: int, lifetime: tuple[int, int] | None,
             ranges: Sequence[Interval], marks: Sequence[tuple[int, str, int]], offset: int) -> None:
        if sm not in self.processes:
            pid = next(self.uuids)
            self.processes[sm] = pid
            name = f'SM {sm}' if self.rank_label is None else f'Rank {self.rank_label} SM {sm}'
            self.descriptor(pid, name, message(3, uint(1, pid) + message(6, name.encode())))
        else:
            pid = self.processes[sm]
        tid = next(self.uuids)
        thread_name = f'CTA ({cta[0]},{cta[1]},{cta[2]}) W{local}'
        self.descriptor(tid, thread_name, uint(5, pid) + message(4, uint(1, pid) + uint(2, tid)
                                                                + message(5, thread_name.encode())))

        # Open longer slices first at equal starts. Each lane has a LIFO stack
        # of end times; only a true crossing needs another track.
        starts: list[tuple[int, int, str, int, int | None, bool]] = []
        if lifetime is not None:
            starts.append((lifetime[0], lifetime[1], 'warp_lifetime', 0, None, False))
        else:
            pass
        starts.extend((r.start, r.end, r.name, r.payload, r.cycles, False) for r in ranges)
        starts.extend((ts, ts, name, payload, None, True) for ts, name, payload in marks)
        starts.sort(key=lambda s: (s[0], -s[1]))
        lanes: list[tuple[int, list[int]]] = [(tid, [])]
        for start, end, name, payload, cycles, instant in starts:
            if end < start:
                raise ValueError(f'Cannot represent negative duration for {name!r} on {thread_name}')
            for track, ends in lanes:
                while ends and ends[-1] <= start:
                    self.event(track, ends.pop() + offset, 2)
                if not ends or end <= ends[-1]:
                    break
                else:
                    continue
            else:
                track = next(self.uuids)
                self.descriptor(track, f'{thread_name} ranges {len(lanes)}', uint(5, tid))
                ends = []
                lanes.append((track, ends))
            self.event(track, start + offset, 3 if instant else 1, name, payload, cycles)
            if instant:
                continue
            else:
                ends.append(end)
        for track, ends in lanes:
            for timestamp in reversed(ends):
                self.event(track, timestamp + offset, 2)

    def scan(self, scan: StandaloneScan, cta: Dimensions | None, sms: set[int] | None, warps: set[int] | None,
             offset: int, rank: str | int | None, *, hw_view: bool = False,
             machine_spec: MachineSpec | None = None, expand_smsp: bool = False) -> None:
        self.begin_rank([name for site in scan.sites.values() for name in (site.name, site.range_name)], rank)
        spans_by_sm: dict[int, list[MeasuredSpan]] = defaultdict(list)
        window_start: int | None = None
        window_end: int | None = None
        wrapped = overflow = unmatched = 0
        transitions: list[MeasuredTransition] = []
        skipped: Counter[str] = Counter()
        for warp in scan.warps(cta, sms, warps, marks_only=True, include_transitions=hw_view):
            self.warp(warp.sm, warp.cta, warp.local, (warp.entry, warp.exit) if warp.exit else None, warp.ranges,
                      [(e.timestamp, scan.sites[e.site_id].name, e.payload) for e in warp.events], offset)
            if hw_view:
                transitions.extend(warp.transitions)
                if warp.transition_skip is not None:
                    skipped[warp.transition_skip] += 1
                else:
                    pass
                wrapped += warp.wrapped
                overflow += warp.overflow
                unmatched += warp.unmatched
                if warp.first_ns is not None and warp.last_ns is not None:
                    window_start = min(window_start, warp.first_ns) if window_start is not None else warp.first_ns
                    window_end = max(window_end, warp.last_ns) if window_end is not None else warp.last_ns
                else:
                    pass
                for interval in warp.ranges:
                    prof_key = (
                        f'{interval.start_site_id}:{interval.end_site_id}'
                        if interval.start_site_id and interval.end_site_id
                        else None
                    )
                    spans_by_sm[warp.sm].append(MeasuredSpan(
                        core_id=warp.sm,
                        cta=warp.cta,
                        warp_in_cta=warp.local,
                        name=interval.name,
                        start_ns=interval.start,
                        end_ns=interval.end,
                        cycles=interval.cycles,
                        payload=interval.payload,
                        entry_hw_warp_id=warp.entry_hw_warp_id,
                        ring_wrapped=warp.wrapped,
                        profile_key=prof_key,
                    ))
            else:
                continue
        if hw_view and (spans_by_sm or transitions):
            spec = DEFAULT_SM90_SPEC if machine_spec is None else machine_spec
            if scan.arch is not None and scan.arch != spec.arch:
                raise ValueError(
                    f'Capture architecture sm_{scan.arch} does not match machine spec {spec.name!r} (sm_{spec.arch})'
                )
            else:
                pass
            block_is_1d = scan.block[1] == 1 and scan.block[2] == 1
            gaps = None
            if scan.transition_profiles:
                gaps = GapAttribution.prepare(spans_by_sm, scan.span_profiles, scan.span_profiles_by_site,
                                              transitions, scan.transition_profiles, skipped)
                for sm in gaps.by_sm:
                    spans_by_sm.setdefault(sm, [])
            else:
                pass
            memory = summarize_launch_tma_memory(
                spans_by_sm, scan.span_profiles, spec, profiles_by_site=scan.span_profiles_by_site,
                window=(window_start, window_end) if window_start is not None and window_end is not None else None,
                partial_observation_reasons=memory_observation_reasons(cta, sms, warps, wrapped, overflow, unmatched,
                                                                       scan.missing_warp_lifetimes()),
                block_is_1d=block_is_1d, gap_attribution=gaps, cluster=scan.cluster, read_summary=scan.read_summary,
            )
            if memory['rows']:
                series = memory['series']
                device_id = next(self.uuids)
                device_name = 'Device TMA demand' if rank is None else f'Rank {rank} Device TMA demand'
                self.descriptor(device_id, device_name, b'')
                suffix = ' [partial]' if series['partial_observation'] else ''
                for label, rates in (('destination fill', series['read_gb_per_s']), ('write payload', series['write_gb_per_s'])):
                    track = next(self.uuids)
                    self.counter_descriptor(track, f'Device TMA {label} (GB/s){suffix}', device_id, 'GB/s')
                    for timestamp, rate in zip(series['timestamps_ns'], rates):
                        self.counter_event(track, timestamp + offset, rate)
                    self.counter_event(track, series['window_end_ns'] + offset, 0.0)
            else:
                pass
            self._emit_hw_tracks(
                spans_by_sm, scan, spec, offset,
                expand_smsp=expand_smsp, gap_attribution=gaps,
                sm_concurrent_ctas=scan.sm_max_concurrent_ctas(),
            )
        else:
            pass

    def _emit_hw_tracks(
        self,
        spans_by_sm: Mapping[int, list[MeasuredSpan]],
        scan: StandaloneScan,
        spec: MachineSpec,
        offset: int,
        *,
        expand_smsp: bool,
        sm_concurrent_ctas: Mapping[int, int],
        gap_attribution: GapAttribution | None,
    ) -> None:
        for sm in sorted(spans_by_sm):
            sm_spans = spans_by_sm[sm]
            series = compute_sm_pressure_series(
                sm, sm_spans, scan.span_profiles, spec, clock_mhz=scan.mhz,
                unfiltered_max_concurrent_ctas=sm_concurrent_ctas.get(sm),
                profiles_by_site=scan.span_profiles_by_site,
                block_is_1d=(scan.block[1] == 1 and scan.block[2] == 1), gap_attribution=gap_attribution,
            )
            skew = compute_wg_phase_skew(sm_spans, clock_mhz=scan.mhz, top_k=64)
            top_skews = cast(list[dict[str, object]], skew['top_stragglers'])
            nonzero_skews = [row for row in top_skews if int(cast(int, row['end_skew_ns'])) > 0]
            if not series.subcore_avg_pct and not series.shared_metrics and not nonzero_skews:
                continue
            else:
                pass
            hw_pid = next(self.uuids)
            prefix = f'SM {sm}' if self.rank_label is None else f'Rank {self.rank_label} SM {sm}'
            proc_name = f'{prefix} [Hardware: {spec.name}, {series.subcore_mapping}]'
            self.descriptor(hw_pid, proc_name, message(3, uint(1, hw_pid) + message(6, proc_name.encode())))

            def write_counter(track_name: str, unit_name: str, values: Sequence[int]) -> None:
                cid = next(self.uuids)
                self.counter_descriptor(cid, track_name, hw_pid, unit_name)
                for ts, val in zip(series.timestamps_ns, values):
                    self.counter_event(cid, ts + offset, val)
                if series.timestamps_ns:
                    self.counter_event(cid, series.window_end_ns + offset, 0)
                else:
                    pass

            for unit_name, avg_vals in series.subcore_avg_pct.items():
                write_counter(f'{unit_name} ({spec.subcore_count}-{spec.subcore_name} avg %)', '%', avg_vals)
                if unit_name in series.subcore_max_pct:
                    write_counter(f'{unit_name} (max {spec.subcore_name} %)', '%', series.subcore_max_pct[unit_name])
                    imb = series.subcore_max_imbalance.get(unit_name)
                    if expand_smsp or (imb is not None and imb >= IMBALANCE_EXPAND_THRESHOLD):
                        for sc_idx, sc_vals in enumerate(series.subcore_per_partition_pct[unit_name]):
                            write_counter(f'{unit_name} {spec.subcore_name}{sc_idx} (%)', '%', sc_vals)
                    else:
                        pass
                else:
                    pass

            for metric_name, (unit_name, vals) in series.shared_metrics.items():
                write_counter(f'{metric_name} ({unit_name})', unit_name, vals)

            if nonzero_skews:
                skew_tid = next(self.uuids)
                skew_name = 'Intra-WG Phase Skew (straggler tail)'
                self.descriptor(
                    skew_tid,
                    skew_name,
                    uint(5, hw_pid) + message(4, uint(1, hw_pid) + uint(2, skew_tid) + message(5, skew_name.encode())),
                )
                lanes: list[tuple[int, list[int]]] = [(skew_tid, [])]
                ordered_skews = sorted(
                    nonzero_skews,
                    key=lambda r: (int(cast(int, r['min_end_ns'])), -int(cast(int, r['max_end_ns']))),
                )
                for row in ordered_skews:
                    start = int(cast(int, row['min_end_ns']))
                    end = int(cast(int, row['max_end_ns']))
                    label = (
                        f"{row['phase']} WG{row['wg_id']} straggler=W{row['straggler_warp']} "
                        f"(+{row['end_skew_ns']}ns)"
                    )
                    for track, ends in lanes:
                        while ends and ends[-1] <= start:
                            self.named_slice_event(track, ends.pop() + offset, 2)
                        if not ends or end <= ends[-1]:
                            break
                        else:
                            continue
                    else:
                        track = next(self.uuids)
                        self.descriptor(track, f'{skew_name} {len(lanes)}', uint(5, skew_tid))
                        ends = []
                        lanes.append((track, ends))
                    self.named_slice_event(track, start + offset, 1, label)
                    ends.append(end)
                for track, ends in lanes:
                    for timestamp in reversed(ends):
                        self.named_slice_event(track, timestamp + offset, 2)
            else:
                pass

    def counts(self) -> dict[str, int]:
        return dict(packets=self.packet_count, track_events=self.event_count, tracks=self.track_count)


def write_pftrace_from_buffer(raw: Buffer, report: Mapping[str, object], output_path: str | Path, *,
                              grid: Dimensions, block: Dimensions, cluster: Dimensions | None = None,
                              cta_filter: Dimensions | None = None,
                              sm_filter: set[int] | None = None, warp_filter: set[int] | None = None,
                              time_offset_ns: int = 0, rank_label: str | int | None = None,
                              hw_view: bool = False, machine_spec: MachineSpec | None = None,
                              expand_smsp: bool = False) -> dict[str, int]:
    scan = StandaloneScan(raw, report, grid, block, cluster=cluster)
    with packet_stream(output_path) as stream:
        writer = TrackWriter(stream)
        writer.scan(scan, cta_filter, sm_filter, warp_filter, time_offset_ns, rank_label,
                    hw_view=hw_view, machine_spec=machine_spec, expand_smsp=expand_smsp)
        return writer.counts()


def write_pftrace_from_dir(trace_dir: str | Path, output_path: str | Path, *, cluster: Dimensions | None = None,
                           cta: Sequence[int] | None = None,
                           sm: int | Sequence[int] | None = None, warps: Sequence[int] | None = None,
                           hw_view: bool = False, machine_spec: MachineSpec | None = None,
                           expand_smsp: bool = False) -> dict[str, int]:
    capture = Capture.from_dir(trace_dir)
    capture.cluster_override = cluster
    with capture.scan() as scan, packet_stream(output_path) as stream:
        writer = TrackWriter(stream)
        writer.scan(scan, dimensions(cta) if cta is not None else None,
                    {sm} if isinstance(sm, int) else set(sm) if sm is not None else None,
                    set(warps) if warps is not None else None, 0, None,
                    hw_view=hw_view, machine_spec=machine_spec, expand_smsp=expand_smsp)
        return writer.counts()


def write_aligned_captures(captures: Sequence[Capture], summary: Mapping[str, object], path: str | Path,
                           cta: Dimensions | None = None, sms: set[int] | None = None, *,
                           hw_view: bool = False, machine_spec: MachineSpec | None = None,
                           expand_smsp: bool = False) -> None:
    with packet_stream(path) as stream:
        writer = TrackWriter(stream)
        for capture, rank in zip(captures, cast(list[dict[str, object]], summary['ranks'])):
            with capture.scan() as scan:
                writer.scan(scan, cta, sms, None, int(rank['offset_applied_ns']),
                            int(rank['rank']) if rank['rank'] is not None else int(rank['index']),
                            hw_view=hw_view, machine_spec=machine_spec, expand_smsp=expand_smsp)


def write_merged_pftrace(rank_dirs_or_captures: Sequence[str | Path | Capture], output_path: str | Path,
                         *, align: str = 'auto') -> dict[str, object]:
    """Merge directories or Capture(path, report, launch) objects and return the alignment summary."""
    captures: list[Capture] = []
    for entry in rank_dirs_or_captures:
        if isinstance(entry, Capture):
            captures.append(entry)
        else:
            captures.extend(captures_from_dir(Path(entry)))
    summary = summarize_captures(captures, align)
    write_aligned_captures(captures, summary, output_path)
    return summary
