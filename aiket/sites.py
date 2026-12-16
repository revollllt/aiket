"""Standalone site declarations and their trace range names."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

WARP_HEADER_BYTES = 32
WARP_RECORD_BYTES = 8
WARP_SYNC_RECORD_BYTES = 16
SITE_ID_BITS = 6
SITE_ID_MASK = (1 << SITE_ID_BITS) - 1
MAX_STANDALONE_SITES = SITE_ID_MASK  # 1..63; 0 is reserved for empty slots


@dataclass(frozen=True)
class StandaloneSite:
    original_pc: int
    meaning: str
    name: str = ''
    phase: str = 'mark'  # 'start' | 'end' | 'push' | 'pop' | 'mark' | 'sync'
    payload_register: int | None = None
    payload_ur: int | None = None
    payload_addend: int | None = None
    preserve_predicate: int | None = None


def infer_phase_and_name(entry: Mapping[str, object]) -> tuple[str, str]:
    """Infer (name, phase) from explicit site fields or an existing AIKET meaning string."""
    explicit_phase = entry.get('phase')
    explicit_name = entry.get('name')
    if isinstance(explicit_phase, str) and isinstance(explicit_name, str):
        return explicit_name, explicit_phase
    head = str(entry.get('meaning', explicit_name or '')).split(';', 1)[0].strip()
    lower = head.lower()
    for suffix, phase in (
        (' named start', 'start'),
        (' named end', 'end'),
        (' start', 'start'),
        (' end', 'end'),
        (' push', 'push'),
        (' pop', 'pop'),
        ('_start', 'start'),
        ('_end', 'end'),
    ):
        if lower.endswith(suffix):
            return head[:-len(suffix)].strip(), phase
    return (str(explicit_name) if isinstance(explicit_name, str) else head), (
        str(explicit_phase) if isinstance(explicit_phase, str) else 'mark'
    )
