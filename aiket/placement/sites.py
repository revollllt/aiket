"""Standalone splice requests and public site format exports."""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

from ..site_format import (
    MAX_STANDALONE_SITES, SITE_ID_BITS, SITE_ID_MASK, WARP_HEADER_BYTES, WARP_RECORD_BYTES,
    WARP_SYNC_RECORD_BYTES, infer_phase_and_name,
)

__all__ = [
    'MAX_STANDALONE_SITES', 'SITE_ID_BITS', 'SITE_ID_MASK', 'WARP_HEADER_BYTES', 'WARP_RECORD_BYTES',
    'WARP_SYNC_RECORD_BYTES', 'infer_phase_and_name', 'StandaloneSite', 'SpliceConfig',
    'default_trace_capacity', 'check_plan_output',
]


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
    payload_width: int = 32  # 32 | 64

    @property
    def has_payload(self) -> bool:
        """An explicit zero is still a binding, even if no payload store is needed."""
        return self.payload_register is not None or self.payload_ur is not None or self.payload_addend is not None

    @property
    def payload_name(self) -> str | None:
        if self.payload_ur is not None:
            if self.payload_register is not None:
                raise ValueError(f'Site at {self.original_pc:#x} cannot specify both payload_register and payload_ur')
            return f'UR{self.payload_ur}'
        if self.payload_register is not None and self.payload_register < 255:
            return f'R{self.payload_register}'
        return None

    @property
    def payload_names(self) -> tuple[str, ...]:
        if self.payload_width not in (32, 64):
            raise ValueError(f'Site at {self.original_pc:#x} has unsupported payload_width: {self.payload_width}')
        if self.payload_ur is not None:
            if self.payload_register is not None:
                raise ValueError(f'Site at {self.original_pc:#x} cannot specify both payload_register and payload_ur')
            if self.payload_width == 64:
                return (f'UR{self.payload_ur}', f'UR{self.payload_ur + 1}')
            return (f'UR{self.payload_ur}',)
        if self.payload_register is not None and self.payload_register < 255:
            if self.payload_width == 64:
                return (f'R{self.payload_register}', f'R{self.payload_register + 1}')
            return (f'R{self.payload_register}',)
        return ()

    @property
    def tag_only(self) -> bool:
        """Whether the tag word is the whole record. An RZ payload is the zero that a cleared slot already holds."""
        return self.phase != 'sync' and not self.payload_names


RECORD_MODES = ('timeline', 'reg-sum', 'reg-last')


class SpliceConfig(TypedDict, total=False):
    auto_mode: str | None
    max_auto_ranges: int
    sources: list[str]
    sites: str | None
    ranges: list[str]
    marks: list[str]
    syncs: list[str]
    payloads: list[str]
    capacity: int
    auto_capacity: bool
    overflow_mode: str
    extra_registers: int | Literal['auto']
    native_effects: bool | None
    pack_entry_warpid: bool
    probe_schedule: str
    force_compact: bool
    record_mode: str
    pcsamp_path: str | None
    quiet: bool


def default_trace_capacity(auto_mode: str | None) -> int:
    return 1024 if auto_mode in ('skeleton', 'ranges', 'async', 'pcsamp') else 128


def check_plan_output(sites: str | None, *outputs: Path) -> None:
    """An explicitly supplied plan is read-only, including when reusing a capture directory."""
    if sites is None:
        return
    plan = Path(sites).resolve()
    for output in outputs:
        target = output.resolve()
        if plan == target or target in plan.parents:
            raise ValueError(f'Output {output} would overwrite the supplied --sites plan {plan}')
