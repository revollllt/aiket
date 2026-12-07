"""Physical capacities, topology and calibration of an accelerator SKU."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast, get_args

UnitScope = Literal['subcore', 'core']
MemoryScope = Literal['core', 'subcore', 'device']
ExecutionModel = Literal['synchronous', 'queued_fifo']
SyncScope = Literal['warp', 'warpgroup', 'cta', 'sm', 'cluster', 'device']

VALID_UNIT_CATEGORIES = frozenset({'matrix', 'vector', 'sfu', 'scalar', 'memory_engine', 'custom'})
VALID_SCOPES = frozenset(get_args(MemoryScope))
VALID_EXECUTION_MODELS = frozenset(get_args(ExecutionModel))


@dataclass(frozen=True)
class MemoryTier:
    """One level of an accelerator's memory hierarchy."""

    name: str
    capacity_bytes: int
    latency_cycles: float
    scope: MemoryScope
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
            scope=cast(MemoryScope, str(raw['scope'])),
            bw_bytes_per_cycle=float(cast(int | float | str, raw_bpc)) if raw_bpc is not None else None,
            bw_gb_per_s_total=float(cast(int | float | str, raw_gbps)) if raw_gbps is not None else None,
        )


@dataclass(frozen=True)
class ExecUnit:
    """One execution pipeline inside a core or subcore."""

    name: str
    category: str
    scope: UnitScope
    rate_per_cycle: float
    latency_cycles: float
    work_unit: str
    execution_model: ExecutionModel = 'synchronous'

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
            scope=cast(UnitScope, str(raw['scope'])),
            rate_per_cycle=float(cast(int | float | str, raw['rate_per_cycle'])),
            latency_cycles=float(cast(int | float | str, raw['latency_cycles'])),
            work_unit=str(raw['work_unit']),
            execution_model=cast(ExecutionModel, str(raw.get('execution_model', 'synchronous'))),
        )


@dataclass(frozen=True)
class SubcoreModel:
    units: Mapping[str, ExecUnit]

    def __post_init__(self) -> None:
        if any(unit.scope != 'subcore' for unit in self.units.values()):
            raise ValueError('SubcoreModel units must have subcore scope')
        else:
            object.__setattr__(self, 'units', MappingProxyType(dict(self.units)))


@dataclass(frozen=True)
class SmModel:
    subcore_count: int
    subcore: SubcoreModel
    units: Mapping[str, ExecUnit]
    memory: Mapping[str, MemoryTier]

    def __post_init__(self) -> None:
        if any(unit.scope != 'core' for unit in self.units.values()):
            raise ValueError('SmModel units must have core scope')
        elif any(tier.scope not in ('core', 'subcore') for tier in self.memory.values()):
            raise ValueError('SmModel memory must have core or subcore scope')
        else:
            object.__setattr__(self, 'units', MappingProxyType(dict(self.units)))
            object.__setattr__(self, 'memory', MappingProxyType(dict(self.memory)))


@dataclass(frozen=True)
class GpuModel:
    sm_count: int
    sm: SmModel
    memory: Mapping[str, MemoryTier]

    def __post_init__(self) -> None:
        if any(tier.scope != 'device' for tier in self.memory.values()):
            raise ValueError('GpuModel memory must have device scope')
        else:
            object.__setattr__(self, 'memory', MappingProxyType(dict(self.memory)))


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

    @cached_property
    def blueprint(self) -> GpuModel:
        subcore = SubcoreModel({name: unit for name, unit in self.units.items() if unit.scope == 'subcore'})
        sm = SmModel(
            self.subcore_count, subcore,
            {name: unit for name, unit in self.units.items() if unit.scope != 'subcore'},
            {name: tier for name, tier in self.memory_tiers.items() if tier.scope != 'device'},
        )
        return GpuModel(self.core_count, sm, {name: tier for name, tier in self.memory_tiers.items()
                                              if tier.scope == 'device'})

    def gpu_model(self) -> GpuModel:
        """Return this calibration's cached, read-only topology snapshot."""
        return self.blueprint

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


# H100 SXM5 preset: SKU topology/capacities and nominal clock, verified slot mapping,
# architectural compute ceilings, and measured or estimated timing as labeled below.
# Differential latency measurements used CUDA 13.1 on H100 SXM5 (Slurm 1031132).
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
        # Dense BF16 physical ceiling: 4096 FLOPs/cycle/SM, divided across four SMSPs.
        # BF16 m64n128k16 sustains one operation per 64 cycles. Serialized MMA/commit/wait 0 takes 108 cycles.
        'tensor_core': ExecUnit(
            'tensor_core', 'matrix', 'subcore', 1024.0, 108.0, 'bf16_equiv_flops', execution_model='queued_fifo'
        ),
        # Aggregate FMA heavy/lite throughput includes FP arithmetic, IMAD and integer dot products.
        # Physical FFMA ceiling: 1 warp-inst/cycle/SMSP. The dependent FFMA chain measured 4 cycles.
        'vec.fma': ExecUnit('vec.fma', 'vector', 'subcore', 1.0, 4.0, 'warp_inst'),
        # Physical ALU ceiling: 0.5 warp-inst/cycle/SMSP. IADD3, LOP3.LUT and the alternating chain each measured 4 cycles.
        'vec.alu': ExecUnit('vec.alu', 'vector', 'subcore', 0.5, 4.0, 'warp_inst'),
        # Physical XU ceiling: 0.125 warp-inst/cycle/SMSP. The dependent MUFU.EX2 chain measured 17 cycles.
        'sfu': ExecUnit('sfu', 'sfu', 'subcore', 0.125, 17.0, 'warp_inst'),
        # Modeled UDP ceiling: 1 warp-inst/cycle/SMSP. Rate and latency are inherited by the calibrator.
        'scalar.udp': ExecUnit('scalar.udp', 'scalar', 'subcore', 1.0, 3.0, 'warp_inst'),
        # LSU issue ceiling is an inherited estimate. Latency inherits the 23-cycle conflict-free LDS proxy.
        # SHFL/S2R use the ALU latency proxy and global loads use L2 latency in the SM90 instruction rules.
        'lsu': ExecUnit('lsu', 'memory_engine', 'subcore', 0.25, 23.0, 'warp_inst'),
        # Async SM-wide TMA issue rate and latency are inherited estimates.
        'tma': ExecUnit('tma', 'memory_engine', 'core', 1.0, 250.0, 'tma_issue'),
    },
    memory_tiers={
        # SMEM bank ceiling: 32 banks x 4 B/cycle. The conflict-free LDS byte-address chase measured 23 cycles.
        'smem': MemoryTier('smem', 228 * 1024, 23.0, 'core', bw_bytes_per_cycle=128.0),
        # Device-wide .cg reads sustained about 7.1–7.2 TB/s from L2. Latency is an inherited estimate.
        'l2': MemoryTier('l2', 50 * 1024 * 1024, 250.0, 'device', bw_gb_per_s_total=7219.0),
        # Device-wide .cg reads sustained about 3.18 TB/s from HBM3. Latency is an inherited estimate.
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
