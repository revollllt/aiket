"""Reconstruct warp-local records and calibrated clocks from one launch."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from itertools import compress, pairwise, repeat
from mmap import mmap
import statistics
import struct
from typing import cast

from .calibration import AnchorCalibrator, ClockAnchor, DEFAULT_SM_CLOCK_MHZ, MIN_NS_PER_CYCLE, u32_delta
from ..site_format import SITE_ID_BITS, SITE_ID_MASK, WARP_HEADER_BYTES, WARP_RECORD_BYTES, infer_phase_and_name
from .trace_format import Dimensions, Event, Interval, Site, Warp, is_array


def resolve_cluster(grid: Dimensions | None, override: Sequence[int] | None = None,
                    launch: Sequence[int] | None = None, static: Sequence[int] | None = None,
                    *, existing: tuple[Dimensions | None, str] = (None, 'unknown')) -> tuple[Dimensions | None, str]:
    selected, source = existing
    precedence = ('override', 'launch', 'static_elf', 'unknown')
    for name, dims in (('override', override), ('launch', launch), ('static_elf', static)):
        if dims is None:
            continue
        if not isinstance(dims, Sequence) or len(dims) != 3 or any(type(v) is not int or v <= 0 for v in dims):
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
UNPACK_RECORDS = 512  # Records read at once. An idle warp in a large slab costs one small read.


def dimensions(values: Sequence[int]) -> Dimensions:
    x, y, z = values
    return int(x), int(y), int(z)


def _shared_ends(encoding: Mapping[str, object], rows: Sequence[Mapping[str, object]],
                 sites: Mapping[int, Site], *, allow_pairs: bool = False) -> dict[int, int]:
    """Validate physical START → logical END mappings against the ordered site table."""
    groups = encoding.get('shared_boundaries')
    if not is_array(groups) or not groups or (not allow_pairs and encoding.get('pairs')):
        raise ValueError('shared_end_start requires shared_boundaries without packed pairs')
    eligible: dict[int, int] = {}
    for left, right in pairwise(rows):
        a, b = int(cast(int, left['site_id'])), int(cast(int, right['site_id']))
        end, start = sites[a], sites[b]
        pc = left.get('original_pc')
        if (end.phase == 'end' and start.phase == 'start' and end.range_name != start.range_name
                and not end.has_payload and not end.addend and end.payload_width == start.payload_width == 32
                and type(pc) is int and pc == left.get('requested_pc') == right.get('original_pc')
                and pc == right.get('requested_pc')):
            eligible[b] = a
    result: dict[int, int] = {}
    for group in groups:
        if not isinstance(group, Mapping) or type(group.get('physical_site_id')) is not int:
            raise ValueError(f'Invalid shared_end_start entry: {group!r}')
        pid, ids = cast(int, group['physical_site_id']), group.get('logical_site_ids')
        if (pid not in eligible or pid in result or not is_array(ids)
                or any(type(i) is not int for i in ids) or tuple(ids) != (eligible[pid], pid)):
            raise ValueError(f'Invalid shared_end_start boundary: {group!r}')
        result[pid] = eligible[pid]
    return result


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
        self._register_offsets: list[int] = []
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
        self.boundary_ids = {i for i, site in self.sites.items() if site.phase in ('start', 'end', 'push', 'pop')}
        # A recorded payload is ((raw & kept bits) + addend) & width. Sites without a payload keep no bits.
        self.payload_fields: dict[int, tuple[int, int, int]] = {}
        for i, site in self.sites.items():
            width = (1 << site.payload_width) - 1
            self.payload_fields[i] = width if site.has_payload else 0, site.addend, width
        self.tag32_pairs = False
        self.packed_pairs: dict[int, int] = {}
        self.packed_quads: dict[int, tuple[int, int, int]] = {}
        self.packed_payload_pairs: dict[int, int] = {}
        self.shared_boundaries: dict[int, tuple[int, ...]] = {}
        self.shared_ends: dict[int, int] = {}
        raw_enc = report.get('record_encoding')
        if (isinstance(raw_enc, Mapping) and raw_enc.get('version') == 1
                and raw_enc.get('kind') == 'shared_end_start'):
            if self.mode != 'stop' or self.record_mode != 'timeline':
                raise ValueError('shared_end_start requires a stop mode timeline')
            self.shared_ends = _shared_ends(raw_enc, sites, self.sites)
        elif (isinstance(raw_enc, Mapping) and raw_enc.get('version') == 1
              and raw_enc.get('kind') == 'payload_pairs_128'):
            if self.mode != 'stop' or self.record_mode != 'timeline':
                raise ValueError('payload_pairs_128 requires a stop mode timeline')
            raw_pairs = raw_enc.get('pairs', ())
            if not is_array(raw_pairs):
                raise ValueError('record_encoding.pairs must be a list of [id_a, id_b] pairs')
            for entry in raw_pairs:
                if not is_array(entry) or len(entry) != 2 or type(entry[0]) is not int or type(entry[1]) is not int:
                    raise ValueError(f'Invalid payload_pairs_128 entry: {entry!r}')
                sid_a, sid_b = entry[0], entry[1]
                if sid_a not in self.sites or sid_b not in self.sites:
                    raise ValueError(f'Unknown site_id in record_encoding.pairs: {entry!r}')
                if sid_a in self.packed_payload_pairs:
                    raise ValueError(f'Duplicate pair leader site_id {sid_a} in record_encoding.pairs')
                self.packed_payload_pairs[sid_a] = sid_b
            if raw_enc.get('shared_boundaries'):
                self.shared_ends = _shared_ends(raw_enc, sites, self.sites, allow_pairs=True)
        elif raw_enc is not None:
            if not isinstance(raw_enc, Mapping):
                raise ValueError('record_encoding must be an object')
            if raw_enc.get('version') != 1 or raw_enc.get('kind') != 'tag32_pairs':
                raise ValueError(
                    f"Unsupported record_encoding: version={raw_enc.get('version')!r}, kind={raw_enc.get('kind')!r}"
                )
            if self.mode != 'stop' or self.sync_ids or self.wide_ids:
                raise ValueError('tag32_pairs requires stop mode without SYNC or 64-bit payload sites')
            for sid, sinfo in self.sites.items():
                if sinfo.has_payload or sinfo.addend != 0 or sinfo.payload_width != 32:
                    raise ValueError(f'tag32_pairs rejects site {sid} with payload/addend/non-32-bit width')
            raw_pairs = raw_enc.get('pairs', ())
            if not is_array(raw_pairs):
                raise ValueError('record_encoding.pairs must be a list of [id_a, id_b] pairs')
            for entry in raw_pairs:
                if not is_array(entry) or len(entry) != 2 or type(entry[0]) is not int or type(entry[1]) is not int:
                    raise ValueError(f'Invalid tag32_pairs entry: {entry!r}')
                sid_a, sid_b = entry[0], entry[1]
                if sid_a not in self.sites or sid_b not in self.sites:
                    raise ValueError(f'Unknown site_id in record_encoding.pairs: {entry!r}')
                if sid_a in self.packed_pairs:
                    raise ValueError(f'Duplicate pair leader site_id {sid_a} in record_encoding.pairs')
                self.packed_pairs[sid_a] = sid_b
            raw_quads = raw_enc.get('quads', ())
            if not is_array(raw_quads):
                raise ValueError('record_encoding.quads must be a list of [id_a, id_b, id_c, id_d] quads')
            for entry in raw_quads:
                if not is_array(entry) or len(entry) != 4 or any(type(x) is not int for x in entry):
                    raise ValueError(f'Invalid tag32_pairs quad entry: {entry!r}')
                sid_a, sid_b, sid_c, sid_d = entry[0], entry[1], entry[2], entry[3]
                if any(sid not in self.sites for sid in (sid_a, sid_b, sid_c, sid_d)):
                    raise ValueError(f'Unknown site_id in record_encoding.quads: {entry!r}')
                if sid_a in self.packed_pairs or sid_a in self.packed_quads:
                    raise ValueError(f'Duplicate packed leader site_id {sid_a} in record_encoding.quads')
                self.packed_quads[sid_a] = (sid_b, sid_c, sid_d)
            raw_shared = raw_enc.get('shared_boundaries', ())
            if not is_array(raw_shared):
                raise ValueError('record_encoding.shared_boundaries must be a list')
            for entry in raw_shared:
                if not isinstance(entry, Mapping) or type(entry.get('physical_site_id')) is not int:
                    raise ValueError(f'Invalid shared_boundaries entry: {entry!r}')
                pid = cast(int, entry['physical_site_id'])
                lids = entry.get('logical_site_ids')
                if not is_array(lids) or len(lids) < 2 or any(type(x) is not int for x in lids):
                    raise ValueError(f'Invalid logical_site_ids in shared_boundaries: {entry!r}')
                lid_tuple = tuple(cast(Sequence[int], lids))
                if lid_tuple[0] != pid or any(x not in self.sites for x in lid_tuple):
                    raise ValueError(f'Mismatched or unknown site_id in shared_boundaries: {entry!r}')
                if pid in self.shared_boundaries:
                    raise ValueError(f'Duplicate physical_site_id {pid} in shared_boundaries')
                self.shared_boundaries[pid] = lid_tuple
            self.tag32_pairs = True
        self.virtual_ends = set(self.shared_ends.values())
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
                        for _, t_start, t_end in self._register_words(i):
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
        return min((row[0] for row in self.headers if row[0]), default=0)

    @property
    def last_exit(self) -> int | None:
        """Latest exit of a warp with a complete lifetime, across the full launch."""
        return max((row[3] for row in self.headers if row[0] and row[3] >= row[0]), default=None)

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
            return (range(head_slot),), False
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
                    if word == 0:
                        if self.mode == 'ring':
                            continue
                        return
                    site_id = word & SITE_ID_MASK
                    if site_id not in self.sync_ids and site_id not in self.wide_ids:
                        yield word, payload, None, 0
                        if slot == self.capacity - 1 and site_id in self.packed_payload_pairs:
                            # A retained 16-byte STG.E.128 payload pair can straddle the final logical slot.
                            offset = base + (slot + 1) * RECORD.size
                            if offset + RECORD.size > (index + 1) * self.slab:
                                self.truncated_sync_warps.add(index)
                                return
                            w2, p2 = RECORD.unpack_from(view, offset)
                            if w2 == 0 or (w2 & SITE_ID_MASK) != self.packed_payload_pairs[site_id]:
                                raise ValueError(
                                    f'Invalid straddling payload_pairs_128 partner at warp {index} for site_id {site_id}'
                                )
                            yield w2, p2, None, 0
                        continue
                    # Both SYNC and wide payloads consume a continuation in the same slab.
                    offset = base + (slot + 1) * RECORD.size
                    if offset + RECORD.size > (index + 1) * self.slab:
                        self.truncated_sync_warps.add(index)
                        return
                    lo, hi = RECORD.unpack_from(view, offset)
                    if site_id in self.sync_ids:
                        yield word, payload, lo, hi
                    else:
                        yield word, (lo << 32) | payload, None, 0
                    skip_next = slot != self.capacity - 1

    def _iter_tag32_pairs(self, index: int, spans: tuple[range, ...]) -> Iterator[tuple[int, int]]:
        """Yield `(tag32, physical_slot_inc)` for a `tag32_pairs` warp slab (including 4-tag quads)."""
        base = index * self.slab + HEADER.size
        with memoryview(self.raw) as view:
            skip_next = False
            for span in spans:
                for slot, (w0, w1) in zip(span, RECORD.iter_unpack(
                    view[base + span.start * RECORD.size:base + span.stop * RECORD.size]
                )):
                    if skip_next:
                        skip_next = False
                        continue
                    if w0 == 0:
                        return
                    sid0 = w0 & SITE_ID_MASK
                    expected_quad = self.packed_quads.get(sid0)
                    if expected_quad is not None:
                        exp_b, exp_c, exp_d = expected_quad
                        if w1 == 0:
                            raise ValueError(f'Incomplete packed quad for site_id {sid0} at warp {index}')
                        sid1 = w1 & SITE_ID_MASK
                        if sid1 != exp_b:
                            raise ValueError(
                                f'Unexpected packed quad ({sid0}, {sid1}) at warp {index}; expected ({sid0}, {exp_b})'
                            )
                        offset = base + (slot + 1) * RECORD.size
                        if offset + RECORD.size > (index + 1) * self.slab:
                            self.truncated_sync_warps.add(index)
                            return
                        w2, w3 = RECORD.unpack_from(view, offset)
                        if w2 == 0 or w3 == 0:
                            raise ValueError(f'Incomplete packed quad continuation for site_id {sid0} at warp {index}')
                        sid2, sid3 = w2 & SITE_ID_MASK, w3 & SITE_ID_MASK
                        if (sid2, sid3) != (exp_c, exp_d):
                            raise ValueError(
                                f'Unexpected packed quad tail ({sid2}, {sid3}) at warp {index}; '
                                f'expected ({exp_c}, {exp_d})'
                            )
                        yield w0, 2
                        yield w1, 0
                        yield w2, 0
                        yield w3, 0
                        skip_next = slot != self.capacity - 1
                        continue
                    expected_b = self.packed_pairs.get(sid0)
                    if expected_b is not None:
                        if w1 == 0:
                            raise ValueError(f'Incomplete packed pair for site_id {sid0} at warp {index}')
                        sid1 = w1 & SITE_ID_MASK
                        if sid1 != expected_b:
                            raise ValueError(
                                f'Unexpected packed pair ({sid0}, {sid1}) at warp {index}; expected ({sid0}, {expected_b})'
                            )
                        yield w0, 1
                        yield w1, 0
                    else:
                        if w1 != 0:
                            raise ValueError(
                                f'Unexpected non-zero second word {w1:#x} for single site_id {sid0} at warp {index}'
                            )
                        yield w0, 1

    def _plain_records(self, index: int, spans: tuple[range, ...]) -> tuple[list[int], list[int]]:
        """Read the words and payloads of one-slot records, in recorded order."""
        words: list[int] = []
        payloads: list[int] = []
        base = index * self.slab + HEADER.size
        for span in spans:
            for start in range(span.start, span.stop, UNPACK_RECORDS):
                size = min(UNPACK_RECORDS, span.stop - start)
                flat = struct.unpack_from(f'<{2 * size}I', self.raw, base + start * RECORD.size)
                chunk = flat[::2]
                if 0 not in chunk:
                    words.extend(chunk)
                    payloads.extend(flat[1::2])
                elif self.mode == 'ring':
                    words.extend(filter(None, chunk))
                    payloads.extend(compress(flat[1::2], chunk))
                else:
                    end = chunk.index(0)
                    words.extend(chunk[:end])
                    payloads.extend(flat[1:2 * end:2])
                    return words, payloads
        return words, payloads

    def _event_columns(self, index: int, spans: tuple[range, ...],
                       clock: int) -> tuple[list[int], list[int], list[int], int]:
        """Return site IDs, unwrapped clocks, raw payloads and the number of occupied slots.

        `clock` is the unwrapped entry clock. Each record stores the low 26 bits of a later one.
        """
        site_ids: list[int] = []
        clocks: list[int] = []
        payloads: list[int] = []
        used = 0
        if self.tag32_pairs:
            for word, slots in self._iter_tag32_pairs(index, spans):
                used += slots
                clock += ((word >> SITE_ID_BITS) - clock) & MASK26
                site_id = word & SITE_ID_MASK
                logical = self.shared_boundaries.get(site_id, (site_id,))
                site_ids.extend(logical)
                clocks.extend(repeat(clock, len(logical)))
            payloads = [0] * len(site_ids)
        elif self.sync_ids or self.wide_ids or self.shared_ends or self.packed_payload_pairs:
            for word, payload, sync_clock, _ in self.records(index, spans):
                if sync_clock is not None:
                    used += 2
                    clock += u32_delta(clock, sync_clock)
                    continue
                site_id = word & SITE_ID_MASK
                used += 2 if site_id in self.wide_ids else 1
                clock += ((word >> SITE_ID_BITS) - clock) & MASK26
                if site_id in self.virtual_ends:
                    raise ValueError(f'Unexpected physical END site_id {site_id} at warp {index}')
                if site_id in self.shared_ends:
                    # One occupied slot and clock. Only START owns its payload.
                    site_ids.append(self.shared_ends[site_id])
                    clocks.append(clock)
                    payloads.append(0)
                site_ids.append(site_id)
                clocks.append(clock)
                payloads.append(payload)
        else:
            words, payloads = self._plain_records(index, spans)
            used = len(words)
            site_ids = [word & SITE_ID_MASK for word in words]
            clocks = [clock := clock + (((word >> SITE_ID_BITS) - clock) & MASK26) for word in words]
        return site_ids, clocks, payloads, used

    @staticmethod
    def _global_times(cal: AnchorCalibrator, clocks: Sequence[int]) -> list[int]:
        """Map ascending clocks to global ns, one calibration segment at a time."""
        times: list[int] = []
        segment = 0
        while len(times) < len(clocks):
            segment, start, end, origin, cap, rate = cal.monotonic_segment(clocks[len(times)], segment)
            stop = len(clocks) if end is None else bisect_left(clocks, end, len(times))
            part = [origin + round((clock - start) * rate) for clock in clocks[len(times):stop]]
            times.extend(part if cap is None or part[-1] <= cap else [min(cap, ns) for ns in part])
        return times

    def _register_words(self, index: int) -> Iterator[tuple[Mapping[str, object], int, int]]:
        # An ambiguous reg-last interval can stop validation before the next slot.
        # Cache offsets only as their records are read, in header order.
        base = index * self.slab
        offsets = self._register_offsets
        for idx, info in enumerate(self.reg_ranges):
            if idx == len(offsets):
                offsets.append(int(cast(int | str, info.get('offset_bytes', HEADER.size + idx * RECORD.size))))
            first, second = RECORD.unpack_from(self.raw, base + offsets[idx])
            yield info, first, second

    def _selected_warps(
        self, cta_filter: Dimensions | None, sm_filter: set[int] | None, warp_filter: set[int] | None,
    ) -> Iterator[tuple[int, Dimensions, int, tuple[int, int, int, int, int, int]]]:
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
            header = self.headers[index]
            if not header[0] or (sm_filter is not None and header[2] not in sm_filter):
                continue
            cta_index, local = divmod(index, self.warps_per_cta)
            if warp_filter is not None and local not in warp_filter:
                continue
            cta = (cta_index % gx, cta_index // gx % gy, cta_index // (gx * gy))
            yield index, cta, local, header

    def reg_counters(self, cta_filter: Dimensions | None = None, sm_filter: set[int] | None = None,
                     warp_filter: set[int] | None = None) -> Iterator[tuple[int, Dimensions, int, int, int, int, float, list[tuple[str, int, int]]]]:
        """Yield per-warp register-only counter records `(name, w0, w1)` for reg-sum/reg-last captures."""
        if self.record_mode == 'timeline' or not self.reg_ranges:
            return
        for index, cta, local, header in self._selected_warps(cta_filter, sm_filter, warp_filter):
            entry, clock, sm, exit_ns, _, _ = header
            cal = self.calibrators[sm]
            rate = cal.monotonic_segment(cal.unwrap_entry(clock, entry))[5]
            pairs = [(str(info['name']), w0, w1) for info, w0, w1 in self._register_words(index)]
            yield index, cta, local, sm, entry, exit_ns, rate, pairs

    def warps(self, cta_filter: Dimensions | None = None, sm_filter: set[int] | None = None,
              warp_filter: set[int] | None = None, *, include_events: bool = False,
              marks_only: bool = False, visit_order: bool = False) -> Iterator[Warp]:
        range_sids: dict[str, tuple[int, int]] = {}
        if self.record_mode != 'timeline':
            for sid, info in self.sites.items():
                start, end = range_sids.get(info.range_name, (0, 0))
                if info.phase == 'start':
                    start = sid
                elif info.phase == 'end':
                    end = sid
                range_sids[info.range_name] = start, end
        for index, cta, local, header in self._selected_warps(cta_filter, sm_filter, warp_filter):
            entry, clock, sm, exit_ns, _, head = header
            cal = self.calibrators[sm]
            previous = cal.unwrap_entry(clock, entry)
            events: list[Event] = []
            intervals: list[Interval] = []
            start_order: list[int] = []
            end_order: list[int] = []
            first = last = None
            if exit_ns:
                first, last = (entry, exit_ns) if entry <= exit_ns else (exit_ns, entry)
            spans, wrapped = self.slot_spans(index, head)
            slot = self.entry_hw_warp_ids[index]
            if self.record_mode != 'timeline':
                count = 0
                site_counts: dict[int, int] = {}
                if self.record_mode in ('reg-last', 'reg-sum'):
                    for rinfo, w0, w1 in self._register_words(index):
                        hits = w1 if self.record_mode == 'reg-sum' else bool(w0 or w1)
                        if not hits:
                            continue
                        name = str(rinfo['name'])
                        s_sid, e_sid = range_sids.get(name, (0, 0))
                        for sid in (s_sid, e_sid):
                            if sid:
                                site_counts[sid] = site_counts.get(sid, 0) + hits
                        if self.record_mode == 'reg-sum':
                            continue
                        delta_cyc = u32_delta(w0, w1)
                        start_cyc = previous + u32_delta(clock, w0)
                        end_cyc = start_cyc + delta_cyc
                        start_ns = cal.unwrapped_to_ns(start_cyc)
                        end_ns = cal.unwrapped_to_ns(end_cyc)
                        intervals.append(Interval(name, start_ns, end_ns, delta_cyc, 0, s_sid, e_sid))
                        if include_events:
                            events.append(Event(s_sid, start_ns, start_cyc, 0, 0))
                            events.append(Event(e_sid, end_ns, end_cyc, 0, 0))
                        count += 2
                        if visit_order:
                            start_order.append(count - 1)
                            end_order.append(count)
                yield Warp(index, cta, local, sm, entry, exit_ns, events, intervals, count, 0,
                           False, False, first, last, slot, start_order, end_order, site_counts)
                continue
            named: dict[str, deque[tuple[int, int, int, int, int]]] = defaultdict(deque)
            stack: list[tuple[str, int, int, int, int, int]] = []
            unmatched = 0
            site_ids, clocks, raw_payloads, used = self._event_columns(index, spans, previous)
            site_counts = dict(Counter(site_ids))
            if not self.sites.keys() >= site_counts.keys():
                unknown = next(sid for sid in site_counts if sid not in self.sites)
                raise ValueError(f'Unknown site_id {unknown} at warp {index}')
            times = self._global_times(cal, clocks)
            payloads = [((raw & kept) + addend) & width for raw, (kept, addend, width) in
                        zip(raw_payloads, map(self.payload_fields.__getitem__, site_ids))]
            if times:
                first = min(times) if first is None else min(first, min(times))
                last = max(times) if last is None else max(last, max(times))
            if include_events:
                # Event(...) and Event._make are Python calls. A capture holds millions of events.
                events = list(map(tuple.__new__, repeat(Event),
                                  zip(site_ids, times, clocks, payloads, raw_payloads)))
            elif marks_only:
                events = [Event(*row) for row in zip(site_ids, times, clocks, payloads, raw_payloads)
                          if self.sites[row[0]].phase in ('mark', 'point')]
            for order, (site_id, ns, clock, payload) in compress(
                    enumerate(zip(site_ids, times, clocks, payloads), 1), map(self.boundary_ids.__contains__, site_ids)):
                site = self.sites[site_id]
                name = site.range_name
                if site.phase == 'start':
                    named[name].append((ns, clock, payload, site_id, order))
                    continue
                elif site.phase == 'push':
                    stack.append((name, ns, clock, payload, site_id, order))
                    continue
                elif site.phase == 'end' and named[name]:
                    start_ns, start_clock, start_payload, start_sid, ordinal = named[name].popleft()
                elif site.phase == 'pop' and stack:
                    name, start_ns, start_clock, start_payload, start_sid, ordinal = stack.pop()
                else:
                    unmatched += 1
                    continue
                intervals.append(Interval(name, start_ns, ns, clock - start_clock, start_payload, start_sid, site_id))
                if not visit_order:
                    continue
                start_order.append(ordinal)
                end_order.append(order)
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
            yield Warp(index, cta, local, sm, entry, exit_ns, events, intervals, len(site_ids), unmatched,
                       overflow, wrapped, first, last, slot, start_order, end_order, site_counts)
