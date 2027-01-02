"""Stream Perfetto TrackEvent protobuf packets using the standard library."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
import gzip
from io import BufferedWriter
from itertools import count
from pathlib import Path
import struct
from typing import BinaryIO, cast

from ..analysis.async_trace import Analysis
from ..analysis.decode import summarize_captures
from ..timeline.capture import Capture, captures_from_dir
from ..timeline.scan import Buffer, StandaloneScan, dimensions
from ..timeline.trace_format import Dimensions, Interval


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


_VARINT_CACHE = tuple(varint(value) for value in range(4096))


def cached_varint(value: int) -> bytes:
    return _VARINT_CACHE[value] if 0 <= value < len(_VARINT_CACHE) else varint(value)


def track_field(uuid: int) -> bytes:
    return b'\x58' + cached_varint(uuid)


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
        self.sequence_field = b'\x50\x00'
        self.name_fields: dict[str, bytes] = {}
        self.chunk = bytearray()
        self.batch_depth = 0

    def packet(self, body: bytes) -> None:
        encoded = b'\x0a' + cached_varint(len(self.sequence_field) + len(body)) + self.sequence_field + body
        self.chunk.extend(encoded)
        self.packet_count += 1
        if self.batch_depth == 0 or len(self.chunk) >= 65536:
            self.flush()

    def flush(self) -> None:
        if not self.chunk:
            return
        written = 0
        try:
            with memoryview(self.chunk) as view:
                while written < len(view):
                    with view[written:] as remaining:
                        count = self.stream.write(remaining)
                    if count is None or count <= 0:
                        raise OSError('Short write on trace stream')
                    written += count
        except BlockingIOError as error:
            # 2-arg BlockingIOError leaves characters_written unset; treat absent progress as 0.
            try:
                partial = error.characters_written
            except AttributeError:
                partial = 0
            if partial > 0:
                written += partial
            raise
        finally:
            del self.chunk[:written]

    def begin_rank(self, names: Sequence[str], label: str | int | None) -> None:
        self.sequence += 1
        self.sequence_field = b'\x50' + cached_varint(self.sequence)
        self.rank_label = label
        self.processes.clear()
        self.names = {name: i for i, name in enumerate(dict.fromkeys(['warp_lifetime', *names]), 1)}
        self.name_fields = {name: b'\x18\x01\x50' + cached_varint(iid) for name, iid in self.names.items()}
        entries = [(1, 1, 'aiket'), (3, 1, 'payload'), (3, 2, 'cycles')]
        entries.extend((2, iid, name) for name, iid in self.names.items())
        interned = b''.join(message(field, uint(1, iid) + message(2, name.encode()))
                           for field, iid, name in entries)
        self.packet(uint(13, 1) + message(12, interned))

    def descriptor(self, uuid: int, name: str, body: bytes) -> None:
        encoded = message(60, uint(1, uuid) + message(2, name.encode()) + body)
        self.track_count += 1
        self.packet(encoded)

    def counter_descriptor(self, uuid: int, name: str, parent_uuid: int, unit_name: str) -> None:
        counter_meta = message(6, unit_name.encode())
        self.descriptor(uuid, name, uint(5, parent_uuid) + message(8, counter_meta))

    def track_event(self, timestamp: int, body: bytes) -> None:
        # TracePacket.timestamp, sequence_flags, and track_event, in wire order.
        ts_bytes = _VARINT_CACHE[timestamp] if 0 <= timestamp < 4096 else varint(timestamp)
        body_len = cached_varint(len(body))
        seq = self.sequence_field
        total = len(seq) + 1 + len(ts_bytes) + 3 + len(body_len) + len(body)
        chunk = self.chunk
        chunk.append(0x0a)
        chunk.extend(cached_varint(total))
        chunk.extend(seq)
        chunk.append(0x40)
        chunk.extend(ts_bytes)
        chunk.extend(b'\x68\x02\x5a')
        chunk.extend(body_len)
        chunk.extend(body)
        self.event_count += 1
        self.packet_count += 1
        if self.batch_depth == 0 or len(chunk) >= 65536:
            self.flush()

    def counter_event(self, uuid: int, timestamp: int, value: int | float) -> None:
        self.write_counter_event(track_field(uuid), timestamp, value)

    def write_counter_event(self, track: bytes, timestamp: int, value: int | float) -> None:
        counter = (b'\xe1\x02' + struct.pack('<d', value) if isinstance(value, float)
                   else b'\xf0\x01' + cached_varint(max(0, value)))
        self.track_event(timestamp, b'\x48\x04' + track + counter)

    def named_slice_event(self, uuid: int, timestamp: int, kind: int, label: str = '') -> None:
        body = b'\x48' + cached_varint(kind) + track_field(uuid)
        if kind != 2 and label:
            encoded = label.encode()
            body += b'\x18\x01\xba\x01' + cached_varint(len(encoded)) + encoded
        self.track_event(timestamp, body)

    def event(self, uuid: int, timestamp: int, kind: int, name: str = '',
              payload: int | None = None, cycles: int | None = None) -> None:
        self.write_slice_event(track_field(uuid), timestamp, kind, name, payload, cycles)

    def write_slice_event(self, track: bytes, timestamp: int, kind: int, name: str = '',
                          payload: int | None = None, cycles: int | None = None) -> None:
        if kind == 2 and payload is None and cycles is None:
            self.track_event(timestamp, b'\x48\x02' + track)
            return
        body = b'\x48' + cached_varint(kind) + track
        if kind != 2:
            body += self.name_fields[name]
        if payload is not None:
            encoded = cached_varint(payload)
            body += b'\x22' + cached_varint(3 + len(encoded)) + b'\x08\x01\x18' + encoded
        if cycles is not None:
            encoded = cached_varint(cycles)
            body += b'\x22' + cached_varint(3 + len(encoded)) + b'\x08\x02\x18' + encoded
        self.track_event(timestamp, body)

    def warp(self, sm: int, cta: Dimensions, local: int, lifetime: tuple[int, int] | None,
             ranges: Sequence[Interval], marks: Sequence[tuple[int, str, int | None]], offset: int,
             *, payload_sites: set[int] | None = None) -> None:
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
        starts: list[tuple[int, int, str, int | None, int | None, bool]] = []
        if lifetime is not None:
            starts.append((lifetime[0], lifetime[1], 'warp_lifetime', None, None, False))
        for span in ranges:
            payload = span.payload if payload_sites is None or span.start_site_id in payload_sites else None
            starts.append((span.start, span.end, span.name, payload, span.cycles, False))
        starts.extend((ts, ts, name, payload, None, True) for ts, name, payload in marks)
        starts.sort(key=lambda s: (s[0], -s[1]))
        lanes: list[tuple[bytes, list[int]]] = [(track_field(tid), [])]
        for start, end, name, payload, cycles, instant in starts:
            if end < start:
                raise ValueError(f'Cannot represent negative duration for {name!r} on {thread_name}')
            for track, ends in lanes:
                while ends and ends[-1] <= start:
                    self.write_slice_event(track, ends.pop() + offset, 2)
                if not ends or end <= ends[-1]:
                    break
            else:
                uuid = next(self.uuids)
                self.descriptor(uuid, f'{thread_name} ranges {len(lanes)}', uint(5, tid))
                track = track_field(uuid)
                ends = []
                lanes.append((track, ends))
            self.write_slice_event(track, start + offset, 3 if instant else 1, name, payload, cycles)
            if instant:
                continue
            ends.append(end)
        for track, ends in lanes:
            for timestamp in reversed(ends):
                self.write_slice_event(track, timestamp + offset, 2)

    def scan(self, scan: StandaloneScan, cta: Dimensions | None, sms: set[int] | None, warps: set[int] | None,
             offset: int, rank: str | int | None) -> None:
        self.batch_depth += 1
        try:
            sites = scan.sites
            self.begin_rank([name for site in sites.values() for name in (site.name, site.range_name)], rank)
            payload_sites = {sid for sid, site in sites.items() if site.has_payload}
            for warp in scan.warps(cta, sms, warps, marks_only=True):
                marks = [(e.timestamp, sites[e.site_id].name, e.payload if e.site_id in payload_sites else None)
                         for e in warp.events]
                self.warp(warp.sm, warp.cta, warp.local, (warp.entry, warp.exit) if warp.exit else None, warp.ranges,
                          marks, offset, payload_sites=payload_sites)
        finally:
            self.batch_depth -= 1
            if self.batch_depth == 0:
                self.flush()

    def async_tracks(self, result: Analysis) -> None:
        origin = int(result.origin)
        parent = next(iter(self.processes.values()))
        summary = next(self.uuids)
        self.descriptor(summary, f'CTA {result.cta} · {len(result.visits)} visits · {result.selection}', uint(5, parent))
        for message_text in [*result.health, *result.findings, result.perturbation]:
            self.named_slice_event(summary, origin, 3, message_text)
        for warp, role in result.roles.items():
            evidence = ', '.join(role.evidence)
            self.named_slice_event(summary, origin, 3,
                                   f'W{warp} {role.declared} {role.state} {evidence} · wait cycles {role.wait_cycles}')
        for curve in result.depths:
            counter = next(self.uuids)
            self.counter_descriptor(counter, f'{curve.track} unconfirmed · peak {curve.peak} · mean {curve.mean}',
                                    parent, 'groups')
            for ns, depth in curve.samples:
                self.counter_event(counter, origin + ns, depth)

        # Overlapping groups need separate tracks to preserve slice nesting.
        spans: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        for number, visit in enumerate(result.visits):
            detail = (f'wait {visit.keep}' if visit.keep is not None
                      else f'slot {visit.slot} generation {visit.generation}')
            missing = f' · unresolved consumers {visit.missing_consumers}' if visit.missing_consumers else ''
            label = f'#{number} {visit.track} {detail}{missing}'
            for first, group in zip(visit.first_mma, visit.confirmed):
                spans[visit.track + ' before commit'].append((
                    max(p.ns for p in first), max(p.ns for p in group), f'{label} first MMA to commit'))
            for edge in visit.dependencies():
                sources = ', '.join(f'W{p.warp} #{p.site}@{p.cycle}' for p in edge.sources)
                targets = ', '.join(f'W{p.warp} #{p.site}@{p.cycle}' for p in edge.targets)
                spans[visit.track + ' to confirmation'].append((
                    max(p.ns for p in edge.sources), max(p.ns for p in edge.targets),
                    f'{label} from {sources} to {targets}'))
            waits = visit.waits + ([visit.next_acquire] if visit.next_acquire else [])
            for wait in waits:
                kind = 'acquire' if wait is visit.next_acquire else 'wait'
                spans[f'W{wait.begin.warp} {kind}'].append((
                    wait.begin.ns, wait.end.ns, (f'{label} · {wait.cycles} cycles · entry depth {wait.entry_depth} '
                                                f'· #{wait.begin.site}@{wait.begin.cycle} to #{wait.end.site}@{wait.end.cycle}')))
            for point in visit.releases:
                self.named_slice_event(summary, origin + point.ns, 3,
                                       f'{label} release W{point.warp} #{point.site}@{point.cycle}')
        for name, records in spans.items():
            lanes: dict[int, int] = {}
            for start, end, label in sorted(records, key=lambda item: item[0]):
                available = next((uid for uid, previous in lanes.items() if previous <= start), None)
                if available is None:
                    track = next(self.uuids)
                    self.descriptor(track, name, uint(5, parent))
                else:
                    track = available
                lanes[track] = end
                if start == end:
                    self.named_slice_event(track, origin + start, 3, label)
                    continue
                self.named_slice_event(track, origin + start, 1, label)
                self.named_slice_event(track, origin + end, 2)
        self.flush()

    def counts(self) -> dict[str, int]:
        return dict(packets=self.packet_count, track_events=self.event_count, tracks=self.track_count)


def write_pftrace_from_buffer(raw: Buffer, report: Mapping[str, object], output_path: str | Path, *,
                              grid: Dimensions, block: Dimensions, cluster: Dimensions | None = None,
                              cta_filter: Dimensions | None = None,
                              sm_filter: set[int] | None = None, warp_filter: set[int] | None = None,
                              time_offset_ns: int = 0, rank_label: str | int | None = None) -> dict[str, int]:
    scan = StandaloneScan(raw, report, grid, block, cluster=cluster)
    with packet_stream(output_path) as stream:
        writer = TrackWriter(stream)
        writer.scan(scan, cta_filter, sm_filter, warp_filter, time_offset_ns, rank_label)
        return writer.counts()


def write_pftrace_from_dir(trace_dir: str | Path, output_path: str | Path, *, cluster: Dimensions | None = None,
                           cta: Sequence[int] | None = None,
                           sm: int | Sequence[int] | None = None, warps: Sequence[int] | None = None) -> dict[str, int]:
    capture = Capture.from_dir(trace_dir)
    capture.cluster_override = cluster
    with capture.scan() as scan, packet_stream(output_path) as stream:
        writer = TrackWriter(stream)
        writer.scan(scan, dimensions(cta) if cta is not None else None,
                    {sm} if isinstance(sm, int) else set(sm) if sm is not None else None,
                    set(warps) if warps is not None else None, 0, None)
        return writer.counts()


def write_aligned_captures(captures: Sequence[Capture], summary: Mapping[str, object], path: str | Path,
                           cta: Dimensions | None = None, sms: set[int] | None = None) -> None:
    with packet_stream(path) as stream:
        writer = TrackWriter(stream)
        for capture, rank in zip(captures, cast(list[dict[str, object]], summary['ranks'])):
            with capture.scan() as scan:
                label = rank['rank'] if rank['rank'] is not None else rank['index']
                writer.scan(scan, cta, sms, None, int(cast(int, rank['offset_applied_ns'])), int(cast(int, label)))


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
