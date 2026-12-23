"""Select and scale a CTA window for the terminal timeline."""
from collections.abc import Iterable, Mapping, Sequence
from math import ceil
from statistics import median
from typing import Literal, NamedTuple, Protocol

from ..analysis.diagnostics import TraceWork
from ..timeline.trace_format import Dimensions, Warp


class PipelineScan(Protocol):
    """The part of StandaloneScan needed here, without importing the decoder."""

    kernel: str
    ambiguous_clock_warps: set[int]

    def warps(self, cta_filter: Dimensions | None = None, *, include_events: bool = False,
              visit_order: bool = False) -> Iterable[Warp]: ...


class CycleInterval(NamedTuple):
    name: str
    start_cycle: int
    end_cycle: int
    start_site_id: int
    end_site_id: int


class PipelineView(NamedTuple):
    kernel: str
    cta: Dimensions
    sm_id: int
    origin_clock: int
    lanes: dict[int, list[CycleInterval]]
    window: tuple[int, int]
    cycles_per_col: int
    glyphs: dict[str, str]


def pipeline_scale(span: int, width: int, *, nearest: bool = False) -> int:
    target = span / width
    unit = 10 ** max(0, len(str(ceil(target))) - 2)
    scales = (n * unit for n in (1, 2, 5, 10, 20, 25, 40, 50, 100))
    if nearest:
        return min(scales, key=lambda scale: abs(scale - target))
    return next(scale for scale in scales if scale >= target)


def pipeline_window(lanes: Mapping[int, Sequence[CycleInterval]], width: int) -> tuple[int, int]:
    """Use recurrence only to choose a viewport. It never supplies interval endpoints."""
    spans = [span for lane in lanes.values() for span in lane if span.end_cycle > span.start_cycle]
    if not spans:
        raise ValueError('Selected warps have no positive-duration ranges')
    start = min(span.start_cycle for span in spans)
    end = max(span.end_cycle for span in spans)
    if sum(s.end_cycle - s.start_cycle for s in spans) >= pipeline_scale(end - start, width) * len(spans):
        return start, end
    periods = []
    for lane in lanes.values():
        previous: dict[str, int] = {}
        for span in lane:
            last = previous.get(span.name, span.start_cycle)
            previous[span.name] = span.start_cycle
            if span.start_cycle <= last:
                continue
            periods.append(span.start_cycle - last)
    length = end - start
    if periods:
        # Aim for four recurrences, rounding to the nearest clean scale for a full strip.
        period = median(periods)
        length = min(length, round(6 * period), width * pipeline_scale(round(4 * period), width, nearest=True))
    center = round(median((s.start_cycle + s.end_cycle) / 2 for s in spans))

    def repetitions(left: int) -> int:
        names = [s.name for s in spans if left <= s.start_cycle < left + length]
        return len(names) - len(set(names)) if names else -1

    # Prefer repeated work near the center. The median can fall in a long gap.
    anchor = min(spans, key=lambda s: abs(s.start_cycle - center))
    candidates = [max(start, min(center - length // 2 + shift * length, end - length))
                  for shift in (0, -1, 1, -2, 2)]
    candidates.append(min(anchor.start_cycle, end - length))
    begin = max(candidates, key=repetitions)
    step = pipeline_scale(length, width)
    if any(begin <= s.start_cycle and s.end_cycle <= begin + length and s.end_cycle - s.start_cycle >= step
           for s in spans):
        return begin, begin + length
    # Anchor column zero inside a measured range even for isolated, sub-column bursts.
    length = min(length, width * (anchor.end_cycle - anchor.start_cycle))
    return anchor.start_cycle, min(end, anchor.start_cycle + length)


def build_pipeline_view(scan: PipelineScan, cta: Dimensions | Literal['tail'] | None = None,
                        warps: Sequence[int] | None = None, window: tuple[int, int] | None = None,
                        width: int = 72) -> PipelineView:
    if getattr(scan, 'record_mode', 'timeline') == 'reg-sum':
        raise ValueError('--pipeline is unsupported for reg-sum captures (use show --agent or show)')
    if width <= 0:
        raise ValueError('Pipeline width must be positive')
    if window is not None and not 0 <= window[0] < window[1]:
        raise ValueError('Expected a nonnegative, increasing SM-cycle window START:END')
    if isinstance(cta, tuple):
        selected = cta
    else:
        work = TraceWork()
        for warp in scan.warps():
            work.observe(warp)
        active = work.active()
        if not active:
            raise ValueError('No active CTA with recorded ranges and valid lifetimes')
        if cta == 'tail':
            selected = min(active, key=lambda c: (-work.windows[c][1], c))
        else:
            selected = active[len(active) // 2]

    records = {w.local: w for w in scan.warps(selected, include_events=True, visit_order=True)}
    if len({w.sm for w in records.values()}) > 1:
        raise ValueError(f'CTA {selected} spans multiple SMs, cannot compare SM clocks')
    if any(w.index in scan.ambiguous_clock_warps for w in records.values()):
        raise ValueError(f'CTA {selected} has ambiguous 26-bit SM clocks. Record more frequent SYNC anchors.')
    starts = [w.events[i - 1].clock for w in records.values() for i in w.range_start_order]
    if not starts:
        raise ValueError(f'CTA {selected} has no recorded ranges')
    origin = min(starts)
    if warps is None:
        roles: dict[tuple[int, tuple[str, ...]], int] = {}
        for local, warp in records.items():
            sequence = tuple(r.name for order, r in sorted(zip(warp.range_start_order, warp.ranges, strict=True)))
            if not sequence:
                continue
            roles.setdefault((local // 4, sequence), local)
        warps = list(roles.values())[:8]
    elif not warps or len(set(warps)) != len(warps) or set(warps) - records.keys():
        raise ValueError(f'Expected distinct recorded warp IDs for CTA {selected}, available: {sorted(records)}')

    lanes: dict[int, list[CycleInterval]] = {}
    for local in warps:
        warp = records[local]
        lane = []
        for order, interval in sorted(zip(warp.range_start_order, warp.ranges, strict=True)):
            start = warp.events[order - 1].clock - origin
            lane.append(CycleInterval(interval.name, start, start + interval.cycles,
                                      interval.start_site_id, interval.end_site_id))
        lanes[local] = lane
    begin, end = window or pipeline_window(lanes, width)
    step = pipeline_scale(end - begin, width)
    names = sorted({s.name for lane in lanes.values() for s in lane
                    if s.start_cycle < end and s.end_cycle > begin})
    glyphs: dict[str, str] = {}
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz'
    for name in names:
        initials = ''.join(part[0] for part in name.upper().replace('-', '_').split('_') if part)
        choices = initials + name.upper() + alphabet
        glyph = next((c for c in choices if c in alphabet and c not in glyphs.values()), None)
        if glyph is None:
            raise ValueError('Too many phases for distinct glyphs, narrow --window or --warps')
        glyphs[name] = glyph
    return PipelineView(scan.kernel, selected, next(iter(records.values())).sm, origin, lanes, (begin, end), step, glyphs)
