"""Accelerator-agnostic hardware spec and normalized workload/trace data seam.

This module defines the three narrow data structures separating architecture-
specific frontends (starting with NVIDIA SM90 SASS) from hardware-unit pressure
and bottleneck analysis:

  1. MachineSpec     : physical core/subcore topology, execution units, and memory tiers
  2. SpanWorkProfile : static per-span unit work, collective work, memory bytes, and DAG latency
  3. MeasuredSpan    : normalized real-hardware timing anchor on a physical core
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
import json
from pathlib import Path
from typing import Literal, TypedDict, cast

CollectiveCompletion = Literal['committed', 'drained']

VALID_UNIT_CATEGORIES = frozenset({'matrix', 'vector', 'sfu', 'scalar', 'memory_engine', 'custom'})
VALID_SCOPES = frozenset({'subcore', 'core', 'device'})
VALID_EXECUTION_MODELS = frozenset({'synchronous', 'queued_fifo'})
VALID_CONFIDENCES = frozenset({
    'exact_bb',
    'predicated',
    'cfg_branch',
    'async_unbounded',
    'unmodeled_op',
    'ambiguous_duplicate_name',
    'empty',
})


@dataclass(frozen=True)
class MemoryTier:
    """One level of an accelerator's memory hierarchy."""

    name: str
    capacity_bytes: int
    latency_cycles: float
    scope: str
    bw_bytes_per_cycle: float | None = None
    bw_gb_per_s_total: float | None = None

    def __post_init__(self) -> None:
        if self.scope not in VALID_SCOPES:
            raise ValueError(f'Unsupported memory tier scope: {self.scope!r}')
        elif self.capacity_bytes <= 0:
            raise ValueError(f'MemoryTier {self.name!r} capacity_bytes must be positive')
        elif self.latency_cycles < 0.0:
            raise ValueError(f'MemoryTier {self.name!r} latency_cycles must be non-negative')
        elif self.bw_bytes_per_cycle is None and self.bw_gb_per_s_total is None:
            raise ValueError(f'MemoryTier {self.name!r} requires bw_bytes_per_cycle or bw_gb_per_s_total')
        elif self.bw_bytes_per_cycle is not None and self.bw_bytes_per_cycle <= 0.0:
            raise ValueError(f'MemoryTier {self.name!r} bw_bytes_per_cycle must be positive')
        elif self.bw_gb_per_s_total is not None and self.bw_gb_per_s_total <= 0.0:
            raise ValueError(f'MemoryTier {self.name!r} bw_gb_per_s_total must be positive')
        else:
            pass

    def bytes_per_cycle_per_core(self, core_count: int, clock_mhz: float) -> float:
        """Return effective per-core bandwidth in bytes per core cycle."""
        if self.bw_bytes_per_cycle is not None:
            return self.bw_bytes_per_cycle
        elif self.bw_gb_per_s_total is not None and core_count > 0 and clock_mhz > 0.0:
            return (self.bw_gb_per_s_total * 1000.0) / (core_count * clock_mhz)
        else:
            raise ValueError(
                f'Cannot derive per-core bandwidth for tier {self.name!r} '
                f'(core_count={core_count}, clock_mhz={clock_mhz})'
            )

    def sharing_regime(self) -> str:
        if self.bw_bytes_per_cycle is not None and self.scope == 'core':
            return 'per_core_physical_ceiling'
        else:
            return 'device_fair_share_per_core'

    def to_dict(self) -> dict[str, object]:
        return {
            'name': self.name,
            'capacity_bytes': self.capacity_bytes,
            'latency_cycles': self.latency_cycles,
            'scope': self.scope,
            'bw_bytes_per_cycle': self.bw_bytes_per_cycle,
            'bw_gb_per_s_total': self.bw_gb_per_s_total,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> MemoryTier:
        raw_bpc = raw.get('bw_bytes_per_cycle')
        raw_gbps = raw.get('bw_gb_per_s_total')
        return cls(
            name=str(raw['name']),
            capacity_bytes=int(cast(int | float | str, raw['capacity_bytes'])),
            latency_cycles=float(cast(int | float | str, raw['latency_cycles'])),
            scope=str(raw['scope']),
            bw_bytes_per_cycle=float(cast(int | float | str, raw_bpc)) if raw_bpc is not None else None,
            bw_gb_per_s_total=float(cast(int | float | str, raw_gbps)) if raw_gbps is not None else None,
        )


@dataclass(frozen=True)
class ExecUnit:
    """One execution pipeline inside a core or subcore."""

    name: str
    category: str
    scope: str
    rate_per_cycle: float
    latency_cycles: float
    work_unit: str
    execution_model: str = 'synchronous'

    def __post_init__(self) -> None:
        if self.category not in VALID_UNIT_CATEGORIES:
            raise ValueError(f'Unsupported execution unit category: {self.category!r}')
        elif self.scope not in ('subcore', 'core'):
            raise ValueError(f'Execution unit scope must be subcore or core, got {self.scope!r}')
        elif self.execution_model not in VALID_EXECUTION_MODELS:
            raise ValueError(f'Unsupported execution_model for {self.name!r}: {self.execution_model!r}')
        elif self.rate_per_cycle <= 0.0:
            raise ValueError(f'Execution unit {self.name!r} rate_per_cycle must be positive')
        elif self.latency_cycles < 0.0:
            raise ValueError(f'Execution unit {self.name!r} latency_cycles must be non-negative')
        else:
            pass

    def to_dict(self) -> dict[str, object]:
        return {
            'name': self.name,
            'category': self.category,
            'scope': self.scope,
            'rate_per_cycle': self.rate_per_cycle,
            'latency_cycles': self.latency_cycles,
            'work_unit': self.work_unit,
            'execution_model': self.execution_model,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ExecUnit:
        return cls(
            name=str(raw['name']),
            category=str(raw['category']),
            scope=str(raw['scope']),
            rate_per_cycle=float(cast(int | float | str, raw['rate_per_cycle'])),
            latency_cycles=float(cast(int | float | str, raw['latency_cycles'])),
            work_unit=str(raw['work_unit']),
            execution_model=str(raw.get('execution_model', 'synchronous')),
        )


@dataclass(frozen=True)
class MachineSpec:
    """Physical execution and memory specification for one accelerator SKU."""

    name: str
    arch: int
    core_count: int
    subcore_count: int
    subcore_name: str
    nominal_clock_mhz: float
    units: Mapping[str, ExecUnit]
    memory_tiers: Mapping[str, MemoryTier]
    provenance: str = 'datasheet_estimate'
    subcore_slot_rule: str = 'unverified'

    def __post_init__(self) -> None:
        if self.core_count <= 0 or self.subcore_count <= 0:
            raise ValueError('core_count and subcore_count must be positive')
        elif self.nominal_clock_mhz <= 0.0:
            raise ValueError('nominal_clock_mhz must be positive')
        else:
            pass

    def latency_signature(self) -> dict[str, float]:
        """Return latency parameters that affect static critical-path DAG bounds."""
        sig: dict[str, float] = {}
        for name, unit in sorted(self.units.items()):
            sig[f'unit:{name}'] = round(unit.latency_cycles, 3)
        for name, tier in sorted(self.memory_tiers.items()):
            sig[f'tier:{name}'] = round(tier.latency_cycles, 3)
        return sig

    def service_cycles(self, unit_name: str, work: float, *, collective_subcores: int = 1) -> float:
        """Convert native unit work into service cycles on one subcore or collective group."""
        if unit_name not in self.units:
            raise KeyError(f'Unknown execution unit {unit_name!r} on machine {self.name!r}')
        elif work <= 0.0:
            return 0.0
        else:
            unit = self.units[unit_name]
        if unit.scope == 'subcore':
            if collective_subcores <= 0 or collective_subcores > self.subcore_count:
                raise ValueError(
                    f'Invalid collective_subcores={collective_subcores} for subcore_count={self.subcore_count}'
                )
            else:
                return work / (unit.rate_per_cycle * collective_subcores)
        else:
            return work / unit.rate_per_cycle

    def tier_cycles(self, tier_name: str, num_bytes: float, *, clock_mhz: float | None = None) -> float:
        """Convert memory transfer bytes into per-core bandwidth floor cycles."""
        if tier_name not in self.memory_tiers:
            raise KeyError(f'Unknown memory tier {tier_name!r} on machine {self.name!r}')
        elif num_bytes <= 0.0:
            return 0.0
        else:
            tier = self.memory_tiers[tier_name]
            effective_clock = self.nominal_clock_mhz if clock_mhz is None or clock_mhz <= 0.0 else clock_mhz
            bw = tier.bytes_per_cycle_per_core(self.core_count, effective_clock)
            return num_bytes / bw

    def to_dict(self) -> dict[str, object]:
        return {
            'schema_version': 1,
            'name': self.name,
            'arch': self.arch,
            'core_count': self.core_count,
            'subcore_count': self.subcore_count,
            'subcore_name': self.subcore_name,
            'nominal_clock_mhz': self.nominal_clock_mhz,
            'provenance': self.provenance,
            'subcore_slot_rule': self.subcore_slot_rule,
            'units': {name: unit.to_dict() for name, unit in self.units.items()},
            'memory_tiers': {name: tier.to_dict() for name, tier in self.memory_tiers.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> MachineSpec:
        raw_units = cast(Mapping[str, Mapping[str, object]], raw['units'])
        raw_tiers = cast(Mapping[str, Mapping[str, object]], raw['memory_tiers'])
        return cls(
            name=str(raw['name']),
            arch=int(cast(int | str, raw['arch'])),
            core_count=int(cast(int | str, raw['core_count'])),
            subcore_count=int(cast(int | str, raw['subcore_count'])),
            subcore_name=str(raw.get('subcore_name', 'SMSP')),
            nominal_clock_mhz=float(cast(int | float | str, raw['nominal_clock_mhz'])),
            units={name: ExecUnit.from_dict(val) for name, val in raw_units.items()},
            memory_tiers={name: MemoryTier.from_dict(val) for name, val in raw_tiers.items()},
            provenance=str(raw.get('provenance', 'calibrated_json')),
            subcore_slot_rule=str(raw.get('subcore_slot_rule', 'unverified')),
        )


TmaKind = Literal['expect_tx', 'release', 'load', 'store', 'bulk_copy', 'reduce']
TmaByteSource = Literal['static_expect_tx', 'static_zero', 'override', 'unknown']
TmaGuard = Literal['unconditional', 'elected_single_lane', 'tid_single_lane', 'predicated_unknown']
TmaDirection = Literal['read', 'write', 'none']


class TmaReadSummary(TypedDict):
    budget_pcs: list[int]
    unicast: bool
    multicast_masks: list[int]
    unresolved_multicast: bool
    cluster_opcodes: bool


@dataclass(frozen=True)
class TmaOpRecord:
    pc: int
    kind: TmaKind
    opcode: str
    logical_bytes: int | None
    byte_source: TmaByteSource
    predicate: str | None
    guard_status: TmaGuard
    direction: TmaDirection
    # A warp span enclosing a branch need not visit every textual instruction.
    path_required: bool = True
    # An issue override and an mbarrier budget can describe the same load.
    supplemental_read: bool = False
    # Proven (mask, target) for (SR_TID.X & mask) == target single-lane guards (mask & 0x1f == 0x1f).
    tid_mask_match: tuple[int, int] | None = None
    multicast_mask: int | None = None

    @property
    def is_multicast(self) -> bool:
        return 'MULTICAST' in self.opcode.split('.')

    @property
    def fanout(self) -> int | None:
        if self.is_multicast:
            return self.multicast_mask.bit_count() if self.multicast_mask else None
        else:
            return 1

    @property
    def projects_local_smem(self) -> bool:
        # A multicast issue can target other CTAs, including a set excluding the issuer.
        return self.direction != 'none' and not self.supplemental_read and not self.is_multicast

    def with_read_basis(self, has_budget: bool) -> TmaOpRecord:
        if (self.byte_source == 'override' and self.kind != 'expect_tx' and self.direction == 'read'
                and self.supplemental_read != has_budget):
            return replace(self, supplemental_read=has_budget)
        else:
            return self

    @property
    def observed_bytes(self) -> int | None:
        if not self.path_required:
            return 0 if self.logical_bytes == 0 else None
        elif self.guard_status in ('unconditional', 'elected_single_lane'):
            return self.logical_bytes
        elif self.guard_status == 'tid_single_lane' and self.tid_mask_match is not None and self.tid_mask_match[0] <= 0x1f:
            return self.logical_bytes
        else:
            return 0 if self.logical_bytes == 0 else None

    def observed_bytes_for_warp(self, warp_in_cta: int, *, block_is_1d: bool = True) -> int | None:
        """Resolve per-warp logical bytes using warp_in_cta for proven TID-mask single-lane guards."""
        if not self.path_required:
            return 0 if self.logical_bytes == 0 else None
        elif self.guard_status in ('unconditional', 'elected_single_lane'):
            return self.logical_bytes
        elif self.guard_status == 'tid_single_lane' and self.tid_mask_match is not None:
            mask, target = self.tid_mask_match
            if mask > 0x1f and not block_is_1d:
                return 0 if self.logical_bytes == 0 else None
            elif ((warp_in_cta * 32) & mask) == (target & ~31):
                return self.logical_bytes
            else:
                return 0
        else:
            return 0 if self.logical_bytes == 0 else None

    def to_dict(self) -> dict[str, object]:
        out = asdict(self)
        if self.tid_mask_match is not None:
            out['tid_mask_match'] = [self.tid_mask_match[0], self.tid_mask_match[1]]
        else:
            del out['tid_mask_match']
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> TmaOpRecord:
        raw_match = raw.get('tid_mask_match')
        if isinstance(raw_match, (list, tuple)) and len(raw_match) == 2:
            tid_match: tuple[int, int] | None = (int(cast(int, raw_match[0])), int(cast(int, raw_match[1])))
        else:
            tid_match = None
        return cls(
            pc=int(cast(int, raw['pc'])), kind=cast(TmaKind, raw['kind']), opcode=str(raw['opcode']),
            logical_bytes=cast(int | None, raw['logical_bytes']), byte_source=cast(TmaByteSource, raw['byte_source']),
            predicate=cast(str | None, raw['predicate']), guard_status=cast(TmaGuard, raw['guard_status']),
            direction=cast(TmaDirection, raw['direction']), path_required=bool(raw.get('path_required', True)),
            supplemental_read=bool(raw.get('supplemental_read', False)),
            tid_mask_match=tid_match, multicast_mask=cast(int | None, raw.get('multicast_mask')),
        )


@dataclass(frozen=True)
class SpanWorkProfile:
    """Normalized static hardware work profile extracted for one traced span."""

    name: str
    start_pc: int
    end_pc: int
    confidence: str
    instruction_count: int
    unit_work: Mapping[str, float]
    collective_work: Mapping[str, float]
    collective_size: int
    memory_bytes: Mapping[str, int]
    critical_path_cycles: float
    opex_stall_sum: int
    sync_opcodes: Mapping[str, int]
    opcode_summary: Mapping[str, int]
    notes: tuple[str, ...] = ()
    predicated_instructions: int = 0
    unmodeled_opcodes: Mapping[str, int] = field(default_factory=dict)
    latency_basis: Mapping[str, float] = field(default_factory=dict)
    # Established at span exit. An absent unit has no evidence of commit or full drain.
    collective_completion: Mapping[str, CollectiveCompletion] = field(default_factory=dict)

    tma_ops: tuple[TmaOpRecord, ...] = ()
    mbarrier_phase: Literal['mbarrier_check', 'sync_wait:mbarrier', 'sync_wait:cluster'] | None = None
    untracked_receiver_budget: bool = False

    def __post_init__(self) -> None:
        if self.confidence not in VALID_CONFIDENCES:
            raise ValueError(f'Unsupported SpanWorkProfile confidence: {self.confidence!r}')
        elif self.collective_size <= 0:
            raise ValueError(f'collective_size must be positive, got {self.collective_size}')
        else:
            pass

    @cached_property
    def observed_memory_bytes(self) -> Mapping[str, int]:
        """Remove conditional TMA projections before multiplying by measured visits."""
        conditional = sum(op.logical_bytes or 0 for op in self.tma_ops
                          if op.projects_local_smem and op.observed_bytes is None)
        if not conditional:
            return self.memory_bytes
        else:
            return {tier: count - conditional if tier == 'smem' else count
                    for tier, count in self.memory_bytes.items()}

    def observed_memory_bytes_for_warp(self, warp_in_cta: int, *, block_is_1d: bool = True) -> Mapping[str, int]:
        """Resolve per-warp memory bytes, supporting proven TID-mask single-lane TMA guards."""
        if not any(op.guard_status == 'tid_single_lane' for op in self.tma_ops):
            return self.observed_memory_bytes
        else:
            excluded = 0
            for op in self.tma_ops:
                if not op.projects_local_smem or not op.logical_bytes:
                    continue
                else:
                    actual = op.observed_bytes_for_warp(warp_in_cta, block_is_1d=block_is_1d)
                    if actual is None or actual == 0:
                        excluded += op.logical_bytes
                    else:
                        continue
            if not excluded:
                return self.memory_bytes
            else:
                return {tier: max(0, count - excluded) if tier == 'smem' else count
                        for tier, count in self.memory_bytes.items()}

    @cached_property
    def observed_unit_work(self) -> Mapping[str, float]:
        if not self.tma_ops or 'tma' not in self.unit_work:
            return self.unit_work
        else:
            issues = sum(op.kind not in ('expect_tx', 'release') and op.path_required
                         and op.guard_status != 'predicated_unknown' for op in self.tma_ops)
            return {**self.unit_work, 'tma': float(issues)}

    def to_dict(self) -> dict[str, object]:
        return {
            'name': self.name,
            'start_pc': self.start_pc,
            'end_pc': self.end_pc,
            'confidence': self.confidence,
            'instruction_count': self.instruction_count,
            'unit_work': {k: round(v, 4) for k, v in sorted(self.unit_work.items())},
            'collective_work': {k: round(v, 4) for k, v in sorted(self.collective_work.items())},
            'collective_size': self.collective_size,
            'tma_separate_l2': True,
            'memory_bytes': {k: int(v) for k, v in sorted(self.memory_bytes.items())},
            'critical_path_cycles': round(self.critical_path_cycles, 2),
            'opex_stall_sum': self.opex_stall_sum,
            'sync_opcodes': dict(sorted(self.sync_opcodes.items())),
            'opcode_summary': dict(sorted(self.opcode_summary.items())),
            'predicated_instructions': self.predicated_instructions,
            'unmodeled_opcodes': dict(sorted(self.unmodeled_opcodes.items())),
            'latency_basis': {k: round(v, 3) for k, v in sorted(self.latency_basis.items())},
            'collective_completion': dict(self.collective_completion),
            'tma_ops': [op.to_dict() for op in self.tma_ops],
            'mbarrier_phase': self.mbarrier_phase,
            'untracked_receiver_budget': self.untracked_receiver_budget,
            'notes': list(self.notes),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> SpanWorkProfile:
        raw_uwork = cast(Mapping[str, int | float], raw.get('unit_work', {}))
        raw_cwork = cast(Mapping[str, int | float], raw.get('collective_work', {}))
        raw_mem = cast(Mapping[str, int], raw.get('memory_bytes', {}))
        ops = tuple(TmaOpRecord.from_dict(op) for op in cast(list[Mapping[str, object]], raw.get('tma_ops', [])))
        memory = dict(raw_mem)
        if not raw.get('tma_separate_l2') and not ops and 'tma' in raw_uwork:
            # An older aggregate cannot separate LSU and TMA bytes at this interface.
            memory.pop('l2', None)
        elif ops and not raw.get('tma_separate_l2'):
            for tier in ('l2', 'smem'):
                projected = sum(op.logical_bytes or 0 for op in ops if op.direction != 'none'
                                and not op.supplemental_read and (tier == 'l2' or op.is_multicast))
                if projected and tier in memory:
                    memory[tier] = max(0, memory[tier] - projected)
                else:
                    continue
        else:
            pass
        raw_sync = cast(Mapping[str, int], raw.get('sync_opcodes', {}))
        raw_ops = cast(Mapping[str, int], raw.get('opcode_summary', {}))
        raw_unmodeled = cast(Mapping[str, int], raw.get('unmodeled_opcodes', {}))
        raw_lat_basis = cast(Mapping[str, int | float], raw.get('latency_basis', {}))
        raw_notes = cast(list[object], raw.get('notes', []))
        return cls(
            name=str(raw['name']),
            start_pc=int(cast(int | str, raw['start_pc'])),
            end_pc=int(cast(int | str, raw['end_pc'])),
            confidence=str(raw['confidence']),
            instruction_count=int(cast(int | str, raw['instruction_count'])),
            unit_work={str(k): float(v) for k, v in raw_uwork.items()},
            collective_work={str(k): float(v) for k, v in raw_cwork.items()},
            collective_size=int(cast(int | str, raw.get('collective_size', 1))),
            memory_bytes=memory,
            critical_path_cycles=float(cast(int | float | str, raw.get('critical_path_cycles', 0.0))),
            opex_stall_sum=int(cast(int | str, raw.get('opex_stall_sum', 0))),
            sync_opcodes={str(k): int(v) for k, v in raw_sync.items()},
            opcode_summary={str(k): int(v) for k, v in raw_ops.items()},
            predicated_instructions=int(cast(int | str, raw.get('predicated_instructions', 0))),
            unmodeled_opcodes={str(k): int(v) for k, v in raw_unmodeled.items()},
            latency_basis={str(k): float(v) for k, v in raw_lat_basis.items()},
            collective_completion=dict(cast(Mapping[str, CollectiveCompletion], raw.get('collective_completion', {}))),
            mbarrier_phase=cast(Literal['mbarrier_check', 'sync_wait:mbarrier', 'sync_wait:cluster'] | None, raw.get('mbarrier_phase')),
            tma_ops=ops, untracked_receiver_budget=bool(raw.get('untracked_receiver_budget')),
            notes=tuple(str(n) for n in raw_notes),
        )


@dataclass(frozen=True)
class TransitionProfile:
    key: str
    mandatory_instruction_count: int
    optional_instruction_count: int
    has_cycle: bool
    unit_work: Mapping[str, float]
    predicated_unit_work: Mapping[str, float]
    memory_bytes: Mapping[str, int]
    tma_ops: tuple[TmaOpRecord, ...]
    collective_pcs: tuple[int, ...]
    untracked_receiver_budget: bool = False

    @cached_property
    def observed_unit_work(self) -> Mapping[str, float]:
        return {unit: self.unit_work.get(unit, 0.0) + self.predicated_unit_work.get(unit, 0.0)
                for unit in self.unit_work.keys() | self.predicated_unit_work.keys()}

    def observed_memory_bytes_for_warp(self, warp_in_cta: int, *, block_is_1d: bool = True) -> Mapping[str, int]:
        count = sum(op.observed_bytes_for_warp(warp_in_cta, block_is_1d=block_is_1d) or 0
                    for op in self.tma_ops if op.projects_local_smem)
        if not count:
            return self.memory_bytes
        else:
            return {**self.memory_bytes, 'smem': self.memory_bytes.get('smem', 0) + count}

    def to_dict(self) -> dict[str, object]:
        return {
            'key': self.key, 'mandatory_instruction_count': self.mandatory_instruction_count,
            'optional_instruction_count': self.optional_instruction_count, 'has_cycle': self.has_cycle,
            'unit_work': dict(self.unit_work), 'predicated_unit_work': dict(self.predicated_unit_work),
            'memory_bytes': dict(self.memory_bytes), 'tma_ops': [op.to_dict() for op in self.tma_ops],
            'collective_pcs': list(self.collective_pcs), 'untracked_receiver_budget': self.untracked_receiver_budget,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> TransitionProfile:
        return cls(
            str(raw['key']), int(cast(int, raw['mandatory_instruction_count'])),
            int(cast(int, raw['optional_instruction_count'])), bool(raw['has_cycle']),
            dict(cast(Mapping[str, float], raw['unit_work'])), dict(cast(Mapping[str, float], raw['predicated_unit_work'])),
            dict(cast(Mapping[str, int], raw['memory_bytes'])),
            tuple(TmaOpRecord.from_dict(op) for op in cast(list[Mapping[str, object]], raw['tma_ops'])),
            tuple(cast(list[int], raw['collective_pcs'])), bool(raw.get('untracked_receiver_budget')),
        )


@dataclass(frozen=True, slots=True)
class MeasuredTransition:
    core_id: int
    cta: tuple[int, int, int]
    warp_in_cta: int
    key: str
    start_ns: int
    end_ns: int
    cycles: int
    entry_hw_warp_id: int | None = None


@dataclass(frozen=True)
class MeasuredSpan:
    """Normalized real-hardware execution span on one physical core."""

    core_id: int
    cta: tuple[int, int, int]
    warp_in_cta: int
    name: str
    start_ns: int
    end_ns: int
    cycles: int
    payload: int
    entry_hw_warp_id: int | None = None
    ring_wrapped: bool = False
    profile_key: str | None = None
    has_payload: bool = False


SM90_H100_SXM5 = MachineSpec(
    name='sm90_h100_sxm5',
    arch=90,
    core_count=132,
    subcore_count=4,
    subcore_name='SMSP',
    nominal_clock_mhz=1980.0,
    provenance='silicon_calibrated_default',
    subcore_slot_rule='mod4',
    units={
        # 4 Tensor Cores per SM (1 per SMSP): 1024 BF16-equiv FLOPs/cyc/SMSP = 4096 FLOPs/cyc/SM.
        # H100 silicon calibration: 65.8 cyc sustained stream (995.6 FLOPs/cyc/SMSP), 143.2 cyc wait latency.
        # Asynchronous hardware queue (WGMMA): instructions wait in FIFO queue instead of exceeding 100% util.
        'tensor_core': ExecUnit(
            'tensor_core', 'matrix', 'subcore', 1024.0, 143.2, 'bf16_equiv_flops', execution_model='queued_fifo'
        ),
        # Aggregate FMA heavy/lite throughput includes FP arithmetic, IMAD and integer dot products.
        # H100 FP32 calibration: 1.02 cycles/warp, ~4.3 cycles dependency latency.
        'vec.fma': ExecUnit('vec.fma', 'vector', 'subcore', 1.0, 4.3, 'warp_inst'),
        # ALU covers integer logic, FP comparisons and packing/conversion. H100: 2.03 cycles/warp.
        'vec.alu': ExecUnit('vec.alu', 'vector', 'subcore', 0.5, 4.6, 'warp_inst'),
        # 4 SFU (XU) pipelines per SMSP -> 0.125 warp-inst / cycle / SMSP (H100 calibrated: 8.19 cyc/warp, 17.1 cyc lat).
        'sfu': ExecUnit('sfu', 'sfu', 'subcore', 0.125, 17.1, 'warp_inst'),
        # Uniform arithmetic/logic throughput: 1 warp instruction/cycle/SMSP.
        'scalar.udp': ExecUnit('scalar.udp', 'scalar', 'subcore', 1.0, 3.0, 'warp_inst'),
        # LSU issue demand includes shuffles and S2R. Only memory operations contribute transfer bytes.
        'lsu': ExecUnit('lsu', 'memory_engine', 'subcore', 0.25, 30.1, 'warp_inst'),
        # Async Tensor Memory Accelerator shared at SM scope.
        'tma': ExecUnit('tma', 'memory_engine', 'core', 1.0, 250.0, 'tma_issue'),
    },
    memory_tiers={
        # 228 KiB SMEM / 32 banks x 4 B/cycle shared across the entire SM (H100 calibrated: 125.6 B/cyc, 30.1 cyc lat).
        'smem': MemoryTier('smem', 228 * 1024, 30.1, 'core', bw_bytes_per_cycle=128.0),
        # 50 MiB L2 shared across device (H100 calibrated sustained .cg read: 7219 GB/s).
        'l2': MemoryTier('l2', 50 * 1024 * 1024, 250.0, 'device', bw_gb_per_s_total=7219.0),
        # 80 GiB HBM3 (H100 calibrated sustained .cg read: 3183 GB/s; peak 3350 GB/s).
        'hbm': MemoryTier('hbm', 80 * 1024 * 1024 * 1024, 420.0, 'device', bw_gb_per_s_total=3183.0),
    },
)

DEFAULT_SM90_SPEC = SM90_H100_SXM5
BUILTIN_MACHINE_SPECS: dict[str, MachineSpec] = {
    SM90_H100_SXM5.name: SM90_H100_SXM5,
    'h100': SM90_H100_SXM5,
    'sm90': SM90_H100_SXM5,
}


def load_machine_spec(target: str | Path | None = None) -> MachineSpec:
    """Resolve a built-in preset name or load a calibrated MachineSpec JSON file."""
    if target is None:
        return DEFAULT_SM90_SPEC
    elif isinstance(target, Path):
        return MachineSpec.from_dict(json.loads(target.read_text()))
    else:
        key = target.strip().lower()
        if key in BUILTIN_MACHINE_SPECS:
            return BUILTIN_MACHINE_SPECS[key]
        else:
            path = Path(target)
            if path.is_file():
                return MachineSpec.from_dict(json.loads(path.read_text()))
            else:
                known = ', '.join(sorted(BUILTIN_MACHINE_SPECS))
                raise ValueError(f'Unknown machine spec {target!r} (expected file path or one of: {known})')
