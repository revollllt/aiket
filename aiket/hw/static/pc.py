"""Resolved hardware effects for the original instructions of one kernel."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Literal

from ...isa import Control, Instruction
from ...isa.sm90 import DISABLED_GUARDS
from ..machine import MachineSpec, SyncScope
from ..profiles import TmaOpRecord, TmaReadSummary

SyncKind = Literal['arrive', 'wait', 'fence', 'commit', 'wait_group']
AsyncKind = Literal['wgmma', 'mem']


@dataclass(frozen=True, slots=True)
class SyncAction:
    kind: SyncKind
    scope: SyncScope | None
    keep_groups: int | None = None


@dataclass(frozen=True, slots=True)
class InstructionEffect:
    unit: str | None
    work: float
    raw_latency: float
    collective_size: int
    memory_transfers: tuple[tuple[str, int], ...]
    is_sync: bool
    async_kind: AsyncKind | None
    summary_key: str | None
    unmodeled_opcode: str | None = None
    unbilled_data: bool = False
    latency_source: str = 'constant'


@dataclass(frozen=True, slots=True)
class PcOp:
    instruction: Instruction
    control: Control
    effect: InstructionEffect
    sync_actions: tuple[SyncAction, ...]
    tma: TmaOpRecord | None
    disabled_issue_unit: str | None = None


TransferDecoder = Callable[[str], tuple[tuple[str, int], ...]]


@dataclass(frozen=True, slots=True)
class InstructionRule:
    unit: str | None
    work: float
    latency_source: str | float
    summary_key: str | None
    is_sync: bool = False
    async_kind: AsyncKind | None = None
    unbilled_data: bool = False
    sync_actions: tuple[SyncAction, ...] = ()
    transfer_decoder: TransferDecoder | None = None

    def resolve(self, opcode: str, spec: MachineSpec) -> InstructionEffect:
        source = self.latency_source
        if not isinstance(source, str):
            latency = source
            provenance = 'constant'
        elif self.transfer_decoder is not None:
            latency = spec.memory_tiers[source].latency_cycles
            provenance = f'tier:{source}'
        else:
            latency = spec.units[source].latency_cycles
            provenance = f'unit:{source}'
        transfers = self.transfer_decoder(opcode) if self.transfer_decoder is not None else ()
        return InstructionEffect(self.unit, self.work, latency, 1, transfers, self.is_sync,
                                 self.async_kind, self.summary_key, unbilled_data=self.unbilled_data, latency_source=provenance)


DecodedEffect = tuple[InstructionEffect, tuple[SyncAction, ...]]
Rule = InstructionRule | Callable[[Instruction, MachineSpec], DecodedEffect]


@dataclass(frozen=True)
class ArchWorkModel:
    exact: Mapping[str, Rule]
    families: Mapping[str, Rule]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'exact', MappingProxyType(dict(self.exact)))
        object.__setattr__(self, 'families', MappingProxyType(dict(self.families)))

    def decode(self, row: Instruction, spec: MachineSpec) -> DecodedEffect:
        if row.predicate in DISABLED_GUARDS:
            return InstructionEffect(None, 0.0, 0.0, 1, (), False, None, None), ()
        rule = self.exact.get(row.opcode)
        if rule is None:
            rule = self.families.get(row.opcode.partition('.')[0])
        else:
            pass
        if isinstance(rule, InstructionRule):
            return rule.resolve(row.opcode, spec), rule.sync_actions
        elif rule is None:
            return InstructionEffect(None, 0.0, 1.0, 1, (), False, None, None, unmodeled_opcode=row.opcode,
                                     latency_source='unmodeled'), ()
        else:
            return rule(row, spec)


@dataclass(frozen=True)
class CompiledKernel:
    kernel: str
    spec: MachineSpec
    by_pc: Mapping[int, PcOp]
    successors: Mapping[int, frozenset[int]]
    budget_pcs: tuple[int, ...]
    multicast_masks: tuple[int, ...]
    unicast: bool
    unresolved_multicast: bool
    cluster_opcodes: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, 'by_pc', MappingProxyType(dict(self.by_pc)))
        object.__setattr__(self, 'successors', MappingProxyType(dict(self.successors)))

    @property
    def arch(self) -> int:
        return self.spec.arch

    @cached_property
    def instructions(self) -> tuple[Instruction, ...]:
        return tuple(op.instruction for op in self.by_pc.values())

    @property
    def tma_read_summary(self) -> TmaReadSummary:
        """Materialize the existing JSON representation without exposing mutable kernel state."""
        return TmaReadSummary(budget_pcs=list(self.budget_pcs), unicast=self.unicast,
                              multicast_masks=list(self.multicast_masks), unresolved_multicast=self.unresolved_multicast,
                              cluster_opcodes=self.cluster_opcodes)
