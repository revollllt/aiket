"""Decoded per-warp records shared by the trace reader and diagnostics."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, TypeGuard, cast

Dimensions = tuple[int, int, int]


def is_array(value: object) -> TypeGuard[Sequence[object]]:
    """Capture arrays may be lists or tuples, never text or bytes."""
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def int_field(record: Mapping[str, object], key: str, default: int = 0) -> int:
    """Read a numeric metadata field, using the default only for absent keys."""
    return int(cast(int, record.get(key, default)))


class Site(NamedTuple):
    name: str
    phase: str
    range_name: str
    addend: int
    has_payload: bool
    payload_width: int = 32


class Event(NamedTuple):
    site_id: int
    timestamp: int
    clock: int
    payload: int
    raw_payload: int


class Interval(NamedTuple):
    name: str
    start: int
    end: int
    cycles: int
    payload: int
    start_site_id: int = 0
    end_site_id: int = 0


@dataclass
class Warp:
    index: int
    cta: Dimensions
    local: int
    sm: int
    entry: int
    exit: int
    events: list[Event]
    ranges: list[Interval]
    event_count: int
    unmatched: int
    overflow: bool
    wrapped: bool
    first_ns: int | None
    last_ns: int | None
    entry_hw_warp_id: int | None = None
    range_start_order: list[int] = field(default_factory=list)
    range_end_order: list[int] = field(default_factory=list)
    site_counts: dict[int, int] = field(default_factory=dict)
