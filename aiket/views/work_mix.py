"""Summarize what the warps of each CTA do over time, for rows that cannot draw every interval.

A launch is cut into slices of equal length. For every slice that a CTA lives in, one character
per kind of work gives the share of its warp time, from none to all. Time without a recorded
interval, before the first probe of a warp and after its last one, belongs to no kind. The
shares of a slice then add up to less than one.
"""
from __future__ import annotations

from itertools import islice
from typing import get_args

from ..analysis.work_kind import WorkKind, WorkKinds
from ..timeline.scan import StandaloneScan
from ..timeline.trace_format import Warp

KINDS: tuple[WorkKind, ...] = get_args(WorkKind)
LEVELS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-'
MAX_SLICES = 1024  # About three per column of a full-width timeline.
MAX_SHARES = 2**19  # Over all CTAs. Many small CTAs at the same time get longer slices.


class WorkMix:
    """Holds the slices of one CTA at a time while the CTAs stream past."""

    def __init__(self, scan: StandaloneScan, kinds: WorkKinds) -> None:
        self.origin = scan.time_origin
        self.ambiguous = scan.ambiguous_clock_warps
        self.kinds = kinds
        lives = [(start, end) for start, _, _, end, *_ in scan.headers if start and end >= start]
        span = max((end for _, end in lives), default=self.origin) - self.origin + 1
        resident = max(1, round(sum(end - start for start, end in lives) / span / scan.warps_per_cta))
        self.slice_ns = max(1, -(-span // min(MAX_SLICES, max(1, MAX_SHARES // resident))))
        self.lanes: dict[tuple[int, int], int] = {}
        self.spent: dict[int, list[int]] = {}

    def observe(self, warp: Warp) -> None:
        """Add every interval between two adjacent events, as the warp rows of the viewer show it."""
        if warp.index in self.ambiguous or warp.exit < warp.entry or len(warp.events) < 2:
            return  # The viewer draws no intervals of the first kind and no lifetime of the second.
        lanes, spent, width = self.lanes, self.spent, self.slice_ns
        first = warp.events[0]
        site, begin = first.site_id, first.timestamp - self.origin
        number = begin // width
        edge = (number + 1) * width
        shares = spent.setdefault(number, [0] * len(KINDS))
        for stop, timestamp, _, _, _ in islice(warp.events, 1, None):
            pair = site, stop
            if pair not in lanes:
                lanes[pair] = KINDS.index(self.kinds.adjacent(site, stop))
            lane, end = lanes[pair], timestamp - self.origin
            while end > edge:
                shares[lane] += edge - begin
                begin, number, edge = edge, number + 1, edge + width
                shares = spent.setdefault(number, [0] * len(KINDS))
            shares[lane] += end - begin
            site, begin = stop, end

    def finish(self, entry: int, exit: int, warps: int) -> tuple[int, str]:
        """Encode the first slice and the shares of a CTA that lived between two launch-relative ns."""
        spent, self.spent = self.spent, {}
        width, none = self.slice_ns, [0] * len(KINDS)
        numbers = range(max(entry // width, min(spent, default=0)), min((exit - 1) // width, max(spent, default=-1)) + 1)
        text = []
        for number in numbers:
            alive = warps * (min((number + 1) * width, exit) - max(number * width, entry))
            text += [LEVELS[min(63, round(63 * ns / alive))] for ns in spent.get(number, none)]
        return numbers.start, ''.join(text)
