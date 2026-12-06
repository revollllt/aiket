"""Standalone site declarations and their trace range names."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

RANGE_NAME_SUFFIXES = (' named start', ' named end', ' start', ' end', ' push', ' pop', '_start', '_end')


@dataclass(frozen=True)
class StandaloneSite:
    original_pc: int
    meaning: str
    name: str = ''
    phase: str = 'mark'  # 'start' | 'end' | 'push' | 'pop' | 'mark' | 'sync'
    payload_register: int | None = None
    payload_ur: int | None = None
    payload_addend: int = 0
    preserve_predicate: int | None = None


def infer_phase_and_name(entry: Mapping[str, object]) -> tuple[str, str]:
    """Infer (name, phase) from explicit site fields or an existing AIKET meaning string."""
    explicit_phase = entry.get('phase')
    explicit_name = entry.get('name')
    if isinstance(explicit_phase, str) and isinstance(explicit_name, str):
        return explicit_name, explicit_phase
    head = str(entry.get('meaning', '')).split(';', 1)[0].strip()
    lower = head.lower()
    for suffix, phase in (
        (' named start', 'start'),
        (' named end', 'end'),
        (' start', 'start'),
        (' end', 'end'),
        (' push', 'push'),
        (' pop', 'pop'),
    ):
        if lower.endswith(suffix):
            return head[:-len(suffix)].strip(), phase
    return (str(explicit_name) if isinstance(explicit_name, str) else head), (
        str(explicit_phase) if isinstance(explicit_phase, str) else 'mark'
    )


def normalize_range_name(raw_name: str) -> str:
    """Strip the recorder phase suffix to obtain the paired range name."""
    base = raw_name.strip()
    lower = base.lower()
    for suffix in RANGE_NAME_SUFFIXES:
        if lower.endswith(suffix):
            return base[:-len(suffix)].strip()
        else:
            continue
    return base
