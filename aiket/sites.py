"""Standalone splice requests and public site format exports."""
from dataclasses import dataclass

from .site_format import (
    MAX_STANDALONE_SITES, SITE_ID_BITS, SITE_ID_MASK, WARP_HEADER_BYTES, WARP_RECORD_BYTES,
    WARP_SYNC_RECORD_BYTES, infer_phase_and_name,
)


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
