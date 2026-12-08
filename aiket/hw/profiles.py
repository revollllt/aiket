"""Normalized span work, TMA evidence and measured hardware visits."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from typing import Literal, TypedDict, cast, get_args

CollectiveCompletion = Literal['committed', 'drained']
ProfileConfidence = Literal[
    'exact_bb', 'predicated', 'cfg_branch', 'async_unbounded',
    'unmodeled_op', 'ambiguous_duplicate_name', 'empty',
]
VALID_CONFIDENCES = frozenset(get_args(ProfileConfidence))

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


DependencyEdgeKind = Literal['issue_order', 'reg_ready', 'scoreboard_wait', 'wgmma_pipe', 'wgmma_wait_group']
LatencyKind = Literal['modeled_fixed', 'variable_proxy', 'wgmma_service', 'wgmma_completion_proxy',
                      'issue_spacing', 'unmodeled']


@dataclass(frozen=True)
class CriticalEdge:
    producer_pc: int
    producer_opcode: str
    consumer_pc: int
    consumer_opcode: str
    edge_kind: DependencyEdgeKind
    latency_kind: LatencyKind
    latency_source: str
    cycles: float
    tied_alternatives: int = 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CriticalEdge:
        return cls(cast(int, raw['producer_pc']), str(raw['producer_opcode']),
                   cast(int, raw['consumer_pc']), str(raw['consumer_opcode']),
                   cast(DependencyEdgeKind, raw['edge_kind']), cast(LatencyKind, raw['latency_kind']),
                   str(raw['latency_source']), cast(float, raw['cycles']), cast(int, raw.get('tied_alternatives', 0)))


@dataclass(frozen=True)
class DependencyWitness:
    endpoint_pc: int
    endpoint_opcode: str
    total_cycles: float
    fixed_cycles: float
    issue_spacing_cycles: float
    variable_proxy_cycles: float
    unmodeled_cycles: float
    dominant_material_kind: LatencyKind
    ambiguous_ties: bool
    path_edge_count: int
    limiting_edges: tuple[CriticalEdge, ...]

    def to_dict(self) -> dict[str, object]:
        return {**vars(self), 'limiting_edges': [edge.to_dict() for edge in self.limiting_edges]}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DependencyWitness:
        edges = cast(list[Mapping[str, object]], raw['limiting_edges'])
        return cls(cast(int, raw['endpoint_pc']), str(raw['endpoint_opcode']), cast(float, raw['total_cycles']),
                   cast(float, raw['fixed_cycles']), cast(float, raw['issue_spacing_cycles']),
                   cast(float, raw['variable_proxy_cycles']),
                   cast(float, raw['unmodeled_cycles']), cast(LatencyKind, raw['dominant_material_kind']),
                   bool(raw['ambiguous_ties']), cast(int, raw['path_edge_count']),
                   tuple(CriticalEdge.from_dict(edge) for edge in edges))


WorkBasis = Literal['path_accounted', 'unassessed', 'path_estimate']
SpanPathBasis = Literal['corridor_once', 'lexical_unresolved']


def combined_work_basis(left: WorkBasis, right: WorkBasis) -> WorkBasis:
    if 'path_estimate' in (left, right):
        return 'path_estimate'
    if 'unassessed' in (left, right):
        return 'unassessed'
    return 'path_accounted'


@dataclass(frozen=True)
class SpanPathWork:
    basis: SpanPathBasis
    branch_count: int
    optional_pc_count: int
    pruned_unreachable_pc_count: int
    cyclic: bool
    has_out_of_line_path: bool
    has_escaping_path: bool
    revisitable_start: bool
    optional_unit_work: Mapping[str, float]
    optional_collective_work: Mapping[str, float]
    mandatory_unit_work: Mapping[str, float] | None
    mandatory_collective_work: Mapping[str, float] | None
    out_of_line_units: tuple[str, ...] = ()

    def work_basis(self, unit: str | None = None) -> WorkBasis:
        optional = (self.optional_pc_count > 0 if unit is None else
                    bool(self.optional_unit_work.get(unit) or self.optional_collective_work.get(unit)))
        if (self.basis == 'lexical_unresolved' or optional or self.cyclic or self.has_out_of_line_path
                or self.has_escaping_path or self.revisitable_start or unit in self.out_of_line_units):
            return 'path_estimate'
        return 'path_accounted'

    def description(self) -> str:
        flags = [label for flag, label in ((self.cyclic, 'cyclic'), (self.has_out_of_line_path, 'out-of-line'),
                 (self.has_escaping_path, 'escaping'), (self.revisitable_start, 'revisitable start')) if flag]
        if self.out_of_line_units:
            flags.append(f'out-of-line units: {", ".join(self.out_of_line_units)}')
        else:
            pass
        work = [f'{unit}={value:g}{suffix}' for mapping, suffix in
                ((self.optional_unit_work, ''), (self.optional_collective_work, ' (collective)'))
                for unit, value in sorted(mapping.items())]
        return (f'{self.basis}, branches={self.branch_count}, optional PCs={self.optional_pc_count}, '
                f'pruned PCs={self.pruned_unreachable_pc_count}, optional work: {", ".join(work) or "none"}'
                + (f', {", ".join(flags)}' if flags else ''))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> SpanPathWork:
        return cls(cast(SpanPathBasis, raw['basis']), cast(int, raw['branch_count']),
                   cast(int, raw['optional_pc_count']), cast(int, raw['pruned_unreachable_pc_count']),
                   bool(raw['cyclic']), bool(raw['has_out_of_line_path']), bool(raw['has_escaping_path']),
                   bool(raw['revisitable_start']), cast(Mapping[str, float], raw['optional_unit_work']),
                   cast(Mapping[str, float], raw['optional_collective_work']),
                   cast(Mapping[str, float] | None, raw.get('mandatory_unit_work')),
                   cast(Mapping[str, float] | None, raw.get('mandatory_collective_work')),
                   tuple(cast(Sequence[str], raw.get('out_of_line_units', ()))))


@dataclass(frozen=True)
class SpanWorkProfile:
    """Normalized static hardware work profile extracted for one traced span."""

    name: str
    start_pc: int
    end_pc: int
    confidence: ProfileConfidence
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
    dependency_witness: DependencyWitness | None = None
    path_work: SpanPathWork | None = None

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

    @cached_property
    def has_tid_single_lane_tma(self) -> bool:
        return any(op.guard_status == 'tid_single_lane' for op in self.tma_ops)

    def observed_memory_bytes_for_warp(self, warp_in_cta: int, *, block_is_1d: bool = True) -> Mapping[str, int]:
        """Resolve per-warp memory bytes, supporting proven TID-mask single-lane TMA guards."""
        if not self.has_tid_single_lane_tma:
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
            **({'path_work': self.path_work.to_dict()} if self.path_work else {}),
            **({'dependency_witness': self.dependency_witness.to_dict()} if self.dependency_witness else {}),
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
        path = cast(Mapping[str, object] | None, raw.get('path_work'))
        witness = cast(Mapping[str, object] | None, raw.get('dependency_witness'))
        raw_notes = cast(list[object], raw.get('notes', []))
        return cls(
            name=str(raw['name']),
            start_pc=int(cast(int | str, raw['start_pc'])),
            end_pc=int(cast(int | str, raw['end_pc'])),
            confidence=cast(ProfileConfidence, str(raw['confidence'])),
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
            path_work=SpanPathWork.from_dict(path) if path is not None else None,
            dependency_witness=DependencyWitness.from_dict(witness) if witness is not None else None,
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
    # Units with optional or revisitable PCs. None denotes an older report.
    path_estimate_units: tuple[str, ...] | None = None

    @cached_property
    def observed_unit_work(self) -> Mapping[str, float]:
        return {unit: self.unit_work.get(unit, 0.0) + self.predicated_unit_work.get(unit, 0.0)
                for unit in self.unit_work.keys() | self.predicated_unit_work.keys()}

    @cached_property
    def has_local_smem_tma(self) -> bool:
        return any(op.projects_local_smem for op in self.tma_ops)

    def observed_memory_bytes_for_warp(self, warp_in_cta: int, *, block_is_1d: bool = True) -> Mapping[str, int]:
        if not self.has_local_smem_tma:
            return self.memory_bytes
        count = sum(op.observed_bytes_for_warp(warp_in_cta, block_is_1d=block_is_1d) or 0
                    for op in self.tma_ops if op.projects_local_smem)
        if not count:
            return self.memory_bytes
        else:
            return {**self.memory_bytes, 'smem': self.memory_bytes.get('smem', 0) + count}

    def to_dict(self) -> dict[str, object]:
        return {
            **({'path_estimate_units': list(self.path_estimate_units)} if self.path_estimate_units is not None else {}),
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
            tuple(cast(list[str], raw['path_estimate_units'])) if 'path_estimate_units' in raw else None,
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


@dataclass(frozen=True, slots=True)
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


def select_profiled_read_basis(
    profiles: dict[str, SpanWorkProfile], *, has_budget: bool | None = None,
) -> dict[str, SpanWorkProfile]:
    """Attribute overlapping read evidence once across the selected observations."""
    if has_budget is None:
        if any(p.confidence == 'ambiguous_duplicate_name' or any(op.kind == 'expect_tx' and op.logical_bytes
                                                                for op in p.tma_ops) for p in profiles.values()):
            return profiles
        else:
            has_budget = False
    else:
        pass
    for key, profile in profiles.items():
        ops = tuple(op.with_read_basis(has_budget) for op in profile.tma_ops)
        if ops == profile.tma_ops:
            continue
        else:
            delta = sum((int(old.supplemental_read) - int(new.supplemental_read)) * (old.logical_bytes or 0)
                        for old, new in zip(profile.tma_ops, ops) if not old.is_multicast)
            memory = dict(profile.memory_bytes)
            if delta:
                memory['smem'] = memory.get('smem', 0) + delta
            else:
                pass
            profiles[key] = replace(profile, tma_ops=ops, memory_bytes=memory)
    return profiles
