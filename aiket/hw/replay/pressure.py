"""Two projections of one SM's measured placement, demand, and FIFO service plans."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
import math
from operator import attrgetter, itemgetter
from types import MappingProxyType

from ..machine import MachineSpec
from ..profiles import MeasuredSpan, MeasuredTransition, SpanWorkProfile, TransitionProfile, WorkBasis, combined_work_basis
from .attribution import GapAttribution, deduplicate_collective_spans, filter_exclusive_sm_spans, hardware_work_visits
from .placement import peak_cta_concurrency
from .service import (
    FifoServicePolicy, PartitionMode, ServicePlan, ServiceRequest, SpanDemandPolicy,
    fifo_peak_queue_depths,
)

IMBALANCE_EXPAND_THRESHOLD = 1.15

# start_ns, end_ns, work, partition (None: core/unmapped, -1: all), visit_order
Demand = tuple[int, int, float, int | None, int]
MemoryInterval = tuple[int, int, int, Mapping[str, int]]


@dataclass(slots=True)
class ProfileDispatch:
    is_span: bool
    collective_units: tuple[str, ...]
    drained_units: tuple[str, ...]
    has_transition_collective: bool
    path_estimate_units: tuple[str, ...]
    unit_entries: tuple[tuple[str, float, bool, bool, WorkBasis], ...]
    static_memory: Mapping[str, int] | None
    first_start: int
    first_order: int
    memory_by_warp: dict[int, Mapping[str, int]] = field(default_factory=dict)

    @classmethod
    def compile(
        cls, profile: SpanWorkProfile | TransitionProfile, spec: MachineSpec, block_is_1d: bool,
        first_start: int, first_order: int,
    ) -> ProfileDispatch:
        """Resolve static unit routing and warp-independent memory once for this profile."""
        if isinstance(profile, SpanWorkProfile):
            is_span = True
            collective_units = tuple(profile.collective_work)
            drained_units = tuple(unit for unit, completion in profile.collective_completion.items()
                                  if completion == 'drained' and unit not in profile.collective_work)
            has_transition_collective = False
            path = profile.path_work
            if path is None:
                path_estimate_units = ()
            else:
                # Exactly-once projection may eliminate TMA work in a loop.
                affected_units = (profile.unit_work.keys() | profile.collective_work.keys()
                                  | path.optional_unit_work.keys() | path.optional_collective_work.keys()
                                  | set(path.out_of_line_units))
                path_estimate_units = tuple(unit for unit in affected_units & spec.units.keys()
                                            if path.work_basis(unit) == 'path_estimate')
            has_tma_projection = profile.has_tid_single_lane_tma
            default_basis: WorkBasis = 'unassessed'
        else:
            is_span, collective_units, drained_units = False, (), ()
            has_transition_collective = bool(profile.collective_pcs)
            path = None
            path_estimate_units = profile.path_estimate_units or ()
            has_tma_projection = profile.has_local_smem_tma
            default_basis = ('unassessed' if profile.path_estimate_units is None
                             and (profile.optional_instruction_count or profile.has_cycle)
                             else 'path_accounted')
        warp_dependent = has_tma_projection and any(
            op.projects_local_smem and op.path_required and op.guard_status == 'tid_single_lane'
            and op.tid_mask_match is not None and op.tid_mask_match[0] & ~0x1f
            and (block_is_1d or op.tid_mask_match[0] <= 0x1f)
            for op in profile.tma_ops
        )
        static_memory = (None if warp_dependent else
                         MappingProxyType(dict(profile.observed_memory_bytes_for_warp(0, block_is_1d=block_is_1d))))
        entries: list[tuple[str, float, bool, bool, WorkBasis]] = []
        for unit_name, work in profile.observed_unit_work.items():
            if unit_name not in spec.units or work <= 0:
                continue
            else:
                unit = spec.units[unit_name]
            is_fifo = unit.execution_model == 'queued_fifo'
            basis = path.work_basis(unit_name) if path is not None else default_basis
            entries.append((unit_name, work, unit.scope == 'core', is_fifo, basis))
        return cls(
            is_span, collective_units, drained_units, has_transition_collective,
            path_estimate_units, tuple(entries), static_memory, first_start, first_order,
        )


def chronological_demands(demands: list[Demand], visit_count: int) -> list[Demand]:
    """Restore request order, with stable chronological visits before collective demand."""
    end = len(demands)
    while end and demands[end - 1][4] >= visit_count:
        end -= 1
    return sorted(demands[:end], key=itemgetter(0)) + demands[end:]


@dataclass(frozen=True)
class SmPressureSeries:
    """Bucketed hardware resource pressure time series for one physical core (SM)."""

    core_id: int
    subcore_mapping: str
    aggregation_status: str
    bucket_ns: int
    window_end_ns: int
    timestamps_ns: tuple[int, ...]
    subcore_avg_pct: Mapping[str, tuple[int, ...]]
    subcore_max_pct: Mapping[str, tuple[int, ...]]
    subcore_per_partition_pct: Mapping[str, tuple[tuple[int, ...], ...]]
    subcore_max_imbalance: Mapping[str, float | None]
    shared_metrics: Mapping[str, tuple[str, tuple[int, ...]]]


def round_conserving_counts(values: Sequence[float]) -> tuple[int, ...]:
    """Round fractional bucket counts while conserving total count via cumulative sum."""
    out: list[int] = []
    cum = 0.0
    prev_int = 0
    for val in values:
        cum += val
        cur_int = int(round(cum))
        out.append(max(0, cur_int - prev_int))
        prev_int = cur_int
    return tuple(out)


class SmReplay:
    """Resolve placement and plan unit work once. Bucket allocations belong to series()."""

    def __init__(
        self, core_id: int, spans: Sequence[MeasuredSpan], profiles: Mapping[str, SpanWorkProfile],
        spec: MachineSpec, *, clock_mhz: float, cta_filtered: bool = False,
        unfiltered_max_concurrent_ctas: int | None = None,
        profiles_by_site: Mapping[str, SpanWorkProfile] | None = None, block_is_1d: bool = True,
        gap_attribution: GapAttribution | None = None,
    ) -> None:
        self.core_id = core_id
        self.spec = spec
        self.clock_mhz = clock_mhz
        self.cta_filtered = cta_filtered
        gap_visits = gap_attribution.by_sm.get(core_id, ()) if gap_attribution is not None else ()
        self.timed = (*spans, *gap_visits)
        self.start_ns = self.timed[0].start_ns if self.timed else 0
        self.end_ns = self.timed[0].end_ns if self.timed else 0
        envelopes: dict[tuple[int, int, int], tuple[int, int]] = {}
        warp_slots: dict[tuple[tuple[int, int, int], int], int | None] = {}
        has_hw_slots = bool(self.timed)
        for span in self.timed:
            start, end, cta = span.start_ns, span.end_ns, span.cta
            if start < self.start_ns:
                self.start_ns = start
            else:
                pass
            if end > self.end_ns:
                self.end_ns = end
            else:
                pass
            envelope = envelopes.get(cta)
            if envelope is None:
                envelopes[cta] = (start, end)
            elif start < envelope[0] or end > envelope[1]:
                envelopes[cta] = (min(start, envelope[0]), max(end, envelope[1]))
            else:
                pass
            slot = span.entry_hw_warp_id
            warp_slots[cta, span.warp_in_cta] = slot
            has_hw_slots &= slot is not None
        self.window_ns = max(1, self.end_ns - self.start_ns) if self.timed else 0
        self.window_cycles = max(1.0, self.window_ns * clock_mhz / 1000.0) if self.timed else 0.0
        self.max_concurrent_ctas = max(peak_cta_concurrency(envelopes), unfiltered_max_concurrent_ctas or 0)
        self.active_warps = len(warp_slots)
        self.active_ctas = len(envelopes)
        subcore_map: dict[tuple[tuple[int, int, int], int], int] | None
        if not self.timed:
            self.mapping_mode, subcore_map = 'empty', None
        elif has_hw_slots and spec.subcore_slot_rule == 'mod4':
            self.mapping_mode = 'verified_hw_slot'
            subcore_map = {key: slot % spec.subcore_count for key, slot in warp_slots.items() if slot is not None}
        elif self.max_concurrent_ctas <= 1:
            self.mapping_mode = 'assumed_mod4_single_cta'
            subcore_map = {key: key[1] % spec.subcore_count for key in warp_slots}
        else:
            self.mapping_mode, subcore_map = 'unmapped_multi_cta', None
        if subcore_map is not None:
            subcore_warps = [0] * spec.subcore_count
            for subcore in subcore_map.values():
                subcore_warps[subcore] += 1
            self.subcore_warps: tuple[int, ...] | None = tuple(subcore_warps)
        else:
            self.subcore_warps = None

        if gap_attribution is None:
            exclusive = filter_exclusive_sm_spans(spans, profiles, profiles_by_site=profiles_by_site)
        else:
            exclusive = gap_attribution.exclusive.get(core_id, ([], 'ok', 0, []))
        self.exclusive_spans, status, self.nested_dedup, self.skipped_ambiguous = exclusive
        self.status = status if self.timed else 'empty'
        self.ambiguous = self.status == 'ambiguous_crossing_pc_ranges' and not gap_visits
        self.collectives, self.partial_collectives = deduplicate_collective_spans(
            self.exclusive_spans, profiles, profiles_by_site=profiles_by_site,
        )
        self.unprofiled_spans = 0
        self.memory_in_visit_order: list[MemoryInterval] = []
        self.synchronous_demands: dict[str, list[Demand]] = defaultdict(list)
        self.visit_count = len(self.exclusive_spans) + len(gap_visits)
        requests: dict[str, list[ServiceRequest]] = defaultdict(list)
        self.work_basis: dict[str, WorkBasis] = {}
        dispatch_by_profile: dict[int, ProfileDispatch] = {}
        wait_visits: list[tuple[MeasuredSpan | MeasuredTransition, ProfileDispatch]] = []
        exact_limit = 1 << 53
        max_exact_work: dict[str, int] = defaultdict(int)
        visits = hardware_work_visits(self.exclusive_spans, profiles, profiles_by_site, core_id, gap_attribution)
        for visit_order, (span, profile) in enumerate(visits):
            if profile is None:
                self.unprofiled_spans += 1
                continue
            else:
                start, end = span.start_ns, span.end_ns
            dispatch = dispatch_by_profile.get(id(profile))
            if dispatch is None:
                dispatch = dispatch_by_profile[id(profile)] = ProfileDispatch.compile(
                    profile, spec, block_is_1d, start, visit_order,
                )
                for unit_name, work, _, is_fifo, _ in dispatch.unit_entries:
                    if is_fifo:
                        continue
                    else:
                        bound = int(work) if work <= exact_limit and work % 1 == 0 else exact_limit + 1
                        max_exact_work[unit_name] = max(max_exact_work[unit_name], bound)
            elif start < dispatch.first_start:
                dispatch.first_start, dispatch.first_order = start, visit_order
            else:
                pass
            if dispatch.collective_units or dispatch.drained_units or dispatch.has_transition_collective:
                wait_visits.append((span, dispatch))
            else:
                pass
            sc = subcore_map[span.cta, span.warp_in_cta] if subcore_map is not None else None
            for unit_name, work, is_core, is_fifo, _ in dispatch.unit_entries:
                subcore = None if is_core else sc
                if is_fifo:
                    mode: PartitionMode = 'core' if is_core else 'unmapped' if subcore is None else 'one_subcore'
                    requests[unit_name].append(ServiceRequest(
                        unit_name, work, mode, subcore, start, end, start, None, visit_order,
                    ))
                else:
                    self.synchronous_demands[unit_name].append((start, end, work, subcore, visit_order))
            memory = dispatch.static_memory
            if memory is None:
                warp = span.warp_in_cta
                memory = dispatch.memory_by_warp.get(warp)
                if memory is None:
                    memory = dispatch.memory_by_warp[warp] = MappingProxyType(dict(
                        profile.observed_memory_bytes_for_warp(warp, block_is_1d=block_is_1d),
                    ))
                else:
                    pass
            else:
                pass
            if memory:
                self.memory_in_visit_order.append((visit_order, start, end, memory))
            else:
                continue

        # The basis reduction is order-independent. First visits retain the public key order.
        for dispatch in sorted(dispatch_by_profile.values(), key=attrgetter('first_start', 'first_order')):
            for unit_name in dispatch.path_estimate_units:
                self.work_basis[unit_name] = 'path_estimate'
            for unit_name, _, _, _, basis in dispatch.unit_entries:
                self.work_basis[unit_name] = combined_work_basis(self.work_basis.get(unit_name, 'path_accounted'), basis)

        pending_issues: dict[tuple[tuple[int, int, int], int, str], MeasuredSpan] = {}
        wait_ends: dict[tuple[MeasuredSpan, str], int] = {}
        wait_visits.sort(key=lambda visit: visit[0].start_ns)
        for span, dispatch in wait_visits:
            # A new issue supersedes the previous one before other WG members reach it.
            if dispatch.is_span and isinstance(span, MeasuredSpan):
                for unit_name in dispatch.collective_units:
                    pending_issues[span.cta, span.warp_in_cta, unit_name] = span
                for unit_name in dispatch.drained_units:
                    key = (span.cta, span.warp_in_cta, unit_name)
                    issue = pending_issues.get(key)
                    if issue is None or issue.end_ns > span.start_ns:
                        continue
                    else:
                        wait_ends[issue, unit_name] = span.end_ns
                        del pending_issues[key]
            elif dispatch.has_transition_collective:
                pending_issues.pop((span.cta, span.warp_in_cta, 'tensor_core'), None)
            else:
                pass
        for unit_requests in requests.values():
            unit_requests.sort(key=attrgetter('start_ns'))

        for visit_order, collective in enumerate(self.collectives, start=self.visit_count):
            profile = collective.profile
            for unit_name, work in profile.collective_work.items():
                if unit_name not in spec.units:
                    continue
                else:
                    unit = spec.units[unit_name]
                basis = profile.path_work.work_basis(unit_name) if profile.path_work else 'unassessed'
                self.work_basis[unit_name] = combined_work_basis(self.work_basis.get(unit_name, 'path_accounted'), basis)
                completion = profile.collective_completion.get(unit_name)
                bound: int | None
                if unit.execution_model != 'queued_fifo' or len(collective.members) != profile.collective_size:
                    bound = None
                elif basis == 'path_estimate':
                    bound = None
                elif profile.confidence in ('exact_bb', 'predicated') or completion == 'drained':
                    bound = collective.end_ns
                elif completion == 'committed' and all((m, unit_name) in wait_ends for m in collective.members):
                    bound = max(wait_ends[m, unit_name] for m in collective.members)
                else:
                    bound = None
                if unit.execution_model == 'queued_fifo':
                    requests[unit_name].append(ServiceRequest(
                        unit_name, work, 'all_subcores' if unit.scope == 'subcore' else 'core', None,
                        collective.start_ns, collective.end_ns, collective.ready_ns, bound, visit_order,
                    ))
                else:
                    partition = -1 if unit.scope == 'subcore' else None
                    self.synchronous_demands[unit_name].append((collective.start_ns, collective.end_ns, work, partition, visit_order))
                    share = work / spec.subcore_count if partition == -1 else work
                    bound = (int(work) if 0 <= work <= exact_limit and work % 1 == 0 and share % 1 == 0
                             else exact_limit + 1)
                    max_exact_work[unit_name] = max(max_exact_work[unit_name], bound)

        self.fifo_plans: dict[str, ServicePlan] = {}
        self.unit_work: dict[str, float] = {}
        self.subcore_work: dict[str, list[float]] = {}
        for name, unit in spec.units.items():
            subcore_work = self.subcore_work[name] = [0.0] * spec.subcore_count
            if unit.execution_model == 'queued_fifo':
                plan = self.fifo_plans[name] = FifoServicePolicy().plan(requests[name], spec, self.start_ns, clock_mhz)
                self.unit_work[name] = sum((request.work for request in plan.requests), 0.0)
                for request in plan.requests:
                    if request.partition_mode == 'all_subcores':
                        share = request.work / spec.subcore_count
                        for idx in range(spec.subcore_count):
                            subcore_work[idx] += share
                    elif request.subcore is not None:
                        subcore_work[request.subcore] += request.work
                    else:
                        continue
            else:
                demands = self.synchronous_demands[name]
                # Integral contributions whose sum fits in a float are exact in either order.
                # Fractional or larger work retains the old chronological addition order.
                if len(demands) * max_exact_work[name] > exact_limit:
                    demands = chronological_demands(demands, self.visit_count)
                else:
                    pass
                self.unit_work[name] = sum((demand[2] for demand in demands), 0.0)
                if unit.scope == 'subcore':
                    for _, _, work, subcore, _ in demands:
                        if subcore == -1:
                            share = work / spec.subcore_count
                            for idx in range(spec.subcore_count):
                                subcore_work[idx] += share
                        elif subcore is not None:
                            subcore_work[subcore] += work
                        else:
                            continue
                else:
                    continue

    @cached_property
    def plans(self) -> dict[str, ServicePlan]:
        """Expose synchronous requests in original order only when requested."""
        plans: dict[str, ServicePlan] = {}
        for name, unit in self.spec.units.items():
            if unit.execution_model == 'queued_fifo':
                plans[name] = self.fifo_plans[name]
            else:
                requests: list[ServiceRequest] = []
                for start, end, work, subcore, order in chronological_demands(self.synchronous_demands[name], self.visit_count):
                    ready = self.collectives[order - self.visit_count].ready_ns if order >= self.visit_count else start
                    if subcore == -1:
                        mode: PartitionMode = 'all_subcores'
                        subcore = None
                    elif subcore is not None:
                        mode = 'one_subcore'
                    else:
                        mode = 'core' if unit.scope == 'core' else 'unmapped'
                    requests.append(ServiceRequest(name, work, mode, subcore, start, end, ready, None, order))
                plans[name] = SpanDemandPolicy().plan(requests, self.spec, self.start_ns, self.clock_mhz)
        return plans

    @cached_property
    def memory_intervals(self) -> list[MemoryInterval]:
        """Return the chronological memory intervals used by the summary."""
        return sorted(self.memory_in_visit_order, key=itemgetter(1))

    def summary(self) -> dict[str, object]:
        """Report demand, placement evidence, and FIFO diagnostics over the measured window."""
        if not self.timed:
            return {
                'sm_id': self.core_id, 'window_ns': 0, 'window_cycles': 0.0, 'active_ctas': 0,
                'max_concurrent_ctas': 0, 'subcore_mapping': 'empty', 'aggregation_status': 'empty',
                'units': {}, 'memory_tiers': {},
            }
        else:
            spec = self.spec
        window_cycles = self.window_cycles
        result: dict[str, object] = {
            'sm_id': self.core_id,
            'window_start_ns': self.start_ns,
            'window_end_ns': self.end_ns,
            'window_ns': self.window_ns,
            'window_cycles': round(window_cycles, 2),
            'active_ctas': self.active_ctas,
            'max_concurrent_ctas': self.max_concurrent_ctas,
            'active_warps': self.active_warps,
            'subcore_mapping': self.mapping_mode,
            'subcore_active_warps': list(self.subcore_warps) if self.subcore_warps is not None else None,
            'cta_filtered_demand_only': self.cta_filtered,
            'aggregation_status': self.status,
            'skipped_ambiguous_phases': list(self.skipped_ambiguous),
            'nested_ranges_deduplicated': self.nested_dedup,
        }
        if self.ambiguous:
            return dict(result, units={}, memory_tiers={})
        else:
            units_out: dict[str, dict[str, object]] = {}
        for unit_name, unit in spec.units.items():
            total_w = self.unit_work[unit_name]
            subcore_work = self.subcore_work[unit_name]
            if total_w <= 0.0:
                continue
            if unit.scope == 'subcore':
                sm_service_cyc = total_w / (unit.rate_per_cycle * spec.subcore_count)
                avg_p = sm_service_cyc / window_cycles
                if self.subcore_warps is not None:
                    part_cyc = [subcore_work[i] / unit.rate_per_cycle for i in range(spec.subcore_count)]
                    part_p = [c / window_cycles for c in part_cyc]
                    max_p = max(part_p)
                    imbalance: float | None = round(max_p / avg_p, 3) if avg_p > 0.0 else None
                    subcore_vals: list[float] | None = [round(p, 4) for p in part_p]
                    subcore_cyc_vals: list[float] | None = [round(c, 2) for c in part_cyc]
                else:
                    max_p = avg_p
                    imbalance = None
                    subcore_vals = None
                    subcore_cyc_vals = None
                entry_out: dict[str, object] = {
                    'scope': 'subcore',
                    'execution_model': unit.execution_model,
                    'work_unit': unit.work_unit,
                    'evidence': 'static_derived',
                    'total_work': round(total_w, 2),
                    'sm_avg_service_cycles': round(sm_service_cyc, 2),
                    'avg_pressure': round(avg_p, 4),
                    'max_pressure': round(max_p, 4) if self.subcore_warps is not None else None,
                    'imbalance_ratio': imbalance,
                    'subcore_pressures': subcore_vals,
                    'subcore_service_cycles': subcore_cyc_vals,
                }
            else:
                service_cyc = total_w / unit.rate_per_cycle
                entry_out = {
                    'scope': 'core',
                    'execution_model': unit.execution_model,
                    'work_unit': unit.work_unit,
                    'evidence': 'static_derived',
                    'total_work': round(total_w, 2),
                    'service_cycles': round(service_cyc, 2),
                    'pressure': round(service_cyc / window_cycles, 4),
                }
            plan = self.fifo_plans.get(unit_name)
            queue_summary = plan.queue_summary(self.start_ns, self.window_ns) if plan is not None else None
            if queue_summary is not None:
                entry_out['queue_summary'] = queue_summary
            else:
                pass
            units_out[unit_name] = entry_out

        sm_mem_bytes: dict[str, float] = defaultdict(float)
        for _, _, _, memory in self.memory_intervals:
            for tier_name, nbytes in memory.items():
                sm_mem_bytes[tier_name] += float(nbytes)
        tiers_out: dict[str, dict[str, object]] = {}
        for tier_name, tier in spec.memory_tiers.items():
            nbytes = sm_mem_bytes.get(tier_name, 0.0)
            if nbytes <= 0.0:
                continue
            else:
                bw_bpc = tier.bytes_per_cycle_per_core(spec.core_count, self.clock_mhz)
                bw_cyc = nbytes / bw_bpc
                tiers_out[tier_name] = {
                    'scope': tier.scope,
                    'sharing_regime': tier.sharing_regime(),
                    'traffic_basis': 'static_requested_bytes',
                    'evidence': 'static_derived',
                    'static_bytes': int(round(nbytes)),
                    'bytes_per_cycle': round(nbytes / window_cycles, 3),
                    'tier_bw_bytes_per_cycle': round(bw_bpc, 3),
                    'bw_cycles': round(bw_cyc, 2),
                    'pressure': round(bw_cyc / window_cycles, 4),
                }

        return dict(result, logical_collective_ops=len(self.collectives),
                    partial_collective_groups=self.partial_collectives, unprofiled_spans=self.unprofiled_spans,
                    units=units_out, memory_tiers=tiers_out)

    def series(self, *, bucket_ns: int | None = None, max_buckets: int = 240) -> SmPressureSeries:
        """Project the existing schedules and measured demand onto a requested time grid."""
        if not self.timed:
            return SmPressureSeries(self.core_id, 'empty', 'empty', 1, 0, (), {}, {}, {}, {}, {})
        else:
            spec, clock_mhz = self.spec, self.clock_mhz
        min_ts, max_ts, total_ns = self.start_ns, self.end_ns, self.window_ns
        if bucket_ns is None:
            durs = sorted(max(1, s.end_ns - s.start_ns) for s in self.timed)
            median_dur = durs[len(durs) // 2]
            raw_bucket = max(100, median_dur // 2, int(math.ceil(total_ns / max_buckets)))
            resolved_bucket = max(1, raw_bucket)
        else:
            resolved_bucket = max(1, bucket_ns)

        if self.ambiguous:
            return SmPressureSeries(self.core_id, self.mapping_mode, self.status, resolved_bucket, max_ts,
                                    (), {}, {}, {}, {}, {})
        num_buckets = max(1, int(math.ceil(total_ns / resolved_bucket)))
        bucket_starts = [min_ts + b * resolved_bucket for b in range(num_buckets)]
        bucket_rel_starts = [float(b * resolved_bucket) for b in range(num_buckets)]
        bucket_rel_ends = [float(min(total_ns, (b + 1) * resolved_bucket)) for b in range(num_buckets)]
        bucket_durs_ns = [max(1.0, bucket_rel_ends[b] - bucket_rel_starts[b]) for b in range(num_buckets)]
        bucket_cycles = [
            max(1.0, bucket_durs_ns[b] * clock_mhz / 1000.0)
            for b in range(num_buckets)
        ]

        subcore_units = [name for name, unit in spec.units.items() if unit.scope == 'subcore']
        subcore_acc: dict[str, list[list[float]]] = {
            name: [[0.0] * num_buckets for _ in range(spec.subcore_count)] for name in subcore_units
        }
        sm_unit_acc: dict[str, list[float]] = {name: [0.0] * num_buckets for name in spec.units}
        mem_acc: dict[str, list[float]] = {name: [0.0] * num_buckets for name in spec.memory_tiers}

        def accumulate_rel_interval(target: list[float], rel_start: float, rel_end: float) -> None:
            if rel_end <= 0.0 or rel_start >= float(total_ns) or rel_end <= rel_start:
                return
            else:
                clamped_lo = max(0.0, rel_start)
                clamped_hi = min(float(total_ns), rel_end)
                b0 = min(num_buckets - 1, max(0, int(clamped_lo // resolved_bucket)))
                b1 = min(num_buckets - 1, max(0, int(math.ceil(clamped_hi / resolved_bucket)) - 1))
                for b in range(b0, b1 + 1):
                    lo = max(clamped_lo, bucket_rel_starts[b])
                    hi = min(clamped_hi, bucket_rel_ends[b])
                    if hi > lo:
                        target[b] += hi - lo
                    else:
                        continue

        last_bucket = num_buckets - 1
        bucket_ends = [min(max_ts, start + resolved_bucket) for start in bucket_starts]
        for unit_name, demands in self.synchronous_demands.items():
            acc = sm_unit_acc[unit_name]
            partitions = subcore_acc.get(unit_name, [])
            one_partition = tuple((partition,) for partition in partitions)
            for start, end, work, subcore, _ in demands:
                if subcore is None:
                    targets: Sequence[list[float]] = ()
                elif subcore == -1:
                    targets = partitions
                else:
                    targets = one_partition[subcore]
                b0 = (start - min_ts) // resolved_bucket
                b1 = (end - 1 - min_ts) // resolved_bucket
                if end <= start or b0 == b1 <= last_bucket:
                    b = min(last_bucket, b0)
                    work = float(work)
                    acc[b] += work
                    share = work / spec.subcore_count if subcore == -1 else work
                    for partition in targets:
                        partition[b] += share
                else:
                    span_dur = float(end - start)
                    for b in range(min(last_bucket, b0), min(last_bucket, b1) + 1):
                        lo, hi = max(start, bucket_starts[b]), min(end, bucket_ends[b])
                        if hi <= lo:
                            continue
                        else:
                            bucket_work = work * ((hi - lo) / span_dur)
                        acc[b] += bucket_work
                        share = bucket_work / spec.subcore_count if subcore == -1 else bucket_work
                        for partition in targets:
                            partition[b] += share

        for _, start, end, memory in self.memory_in_visit_order:
            b0 = (start - min_ts) // resolved_bucket
            b1 = (end - 1 - min_ts) // resolved_bucket
            if end <= start or b0 == b1 <= last_bucket:
                b = min(last_bucket, b0)
                for name, nbytes in memory.items():
                    tier_acc = mem_acc.get(name)
                    if tier_acc is not None:
                        tier_acc[b] += nbytes
                    else:
                        continue
            else:
                span_dur = float(end - start)
                for b in range(min(last_bucket, b0), min(last_bucket, b1) + 1):
                    lo, hi = max(start, bucket_starts[b]), min(end, bucket_ends[b])
                    if hi <= lo:
                        continue
                    else:
                        fraction = (hi - lo) / span_dur
                    for name, nbytes in memory.items():
                        tier_acc = mem_acc.get(name)
                        if tier_acc is not None:
                            tier_acc[b] += nbytes * fraction
                        else:
                            continue

        timestamps = tuple(bucket_starts)
        avg_pct: dict[str, tuple[int, ...]] = {}
        max_pct: dict[str, tuple[int, ...]] = {}
        per_part_pct: dict[str, tuple[tuple[int, ...], ...]] = {}
        max_imbalance: dict[str, float | None] = {}
        shared_metrics: dict[str, tuple[str, tuple[int, ...]]] = {}

        for unit_name in subcore_units:
            unit = spec.units[unit_name]
            if unit.execution_model == 'queued_fifo':
                scheduled = self.fifo_plans[unit_name].scheduled
                if not scheduled:
                    continue
                active_ns = [[0.0] * num_buckets for _ in range(spec.subcore_count)]
                for job in scheduled:
                    if job.subcore is None:
                        for partition in active_ns:
                            accumulate_rel_interval(partition, job.exec_start_rel_ns, job.exec_end_rel_ns)
                    else:
                        accumulate_rel_interval(active_ns[job.subcore], job.exec_start_rel_ns, job.exec_end_rel_ns)
                depths, _ = fifo_peak_queue_depths(scheduled, bucket_rel_starts, bucket_rel_ends)
                shared_metrics[f'{unit_name}_queue_depth'] = ('ops', depths)
                avg_vals = tuple(
                    min(100, round(100.0 * (sum(sc[b] for sc in active_ns) / spec.subcore_count) / bucket_durs_ns[b]))
                    for b in range(num_buckets)
                )
                part_series = tuple(
                    tuple(min(100, round(100.0 * active / duration)) for active, duration in zip(sc, bucket_durs_ns))
                    for sc in active_ns
                ) if self.subcore_warps is not None else ()
            elif max(sm_unit_acc[unit_name], default=0.0) <= 0.0:
                continue
            else:
                rate = unit.rate_per_cycle
                avg_vals = tuple(
                    min(100, round(100.0 * (work / (rate * spec.subcore_count)) / cycles))
                    for work, cycles in zip(sm_unit_acc[unit_name], bucket_cycles)
                )
                part_series = tuple(
                    tuple(min(100, round(100.0 * (work / rate) / cycles)) for work, cycles in zip(sc, bucket_cycles))
                    for sc in subcore_acc[unit_name]
                ) if self.subcore_warps is not None else ()
            avg_pct[unit_name] = avg_vals
            if part_series:
                max_vals = tuple(map(max, zip(*part_series)))
                ratios = [peak / avg for peak, avg in zip(max_vals, avg_vals) if avg >= 5]
                max_pct[unit_name] = max_vals
                per_part_pct[unit_name] = part_series
                max_imbalance[unit_name] = round(max(ratios), 3) if ratios else None
            else:
                max_imbalance[unit_name] = None

        if 'tma' in sm_unit_acc and sum(sm_unit_acc['tma']) > 0.0:
            shared_metrics['tma_issues'] = ('count', round_conserving_counts(sm_unit_acc['tma']))
        else:
            pass
        for tier_name, series in mem_acc.items():
            if max(series, default=0.0) > 0.0:
                shared_metrics[f'{tier_name}_bw'] = (
                    'B/cyc',
                    tuple(int(round(series[b] / bucket_cycles[b])) for b in range(num_buckets)),
                )
            else:
                continue

        return SmPressureSeries(
            core_id=self.core_id,
            subcore_mapping=self.mapping_mode,
            aggregation_status=self.status,
            bucket_ns=resolved_bucket,
            window_end_ns=max_ts,
            timestamps_ns=timestamps,
            subcore_avg_pct=avg_pct,
            subcore_max_pct=max_pct,
            subcore_per_partition_pct=per_part_pct,
            subcore_max_imbalance=max_imbalance,
            shared_metrics=shared_metrics,
        )


def summarize_sm_pressure(
    core_id: int,
    spans: Sequence[MeasuredSpan],
    profiles: Mapping[str, SpanWorkProfile],
    spec: MachineSpec,
    *,
    clock_mhz: float,
    cta_filtered: bool = False,
    unfiltered_max_concurrent_ctas: int | None = None,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
    block_is_1d: bool = True,
    gap_attribution: GapAttribution | None = None,
) -> dict[str, object]:
    """Report unit and memory-tier pressure for one physical SM."""
    return SmReplay(
        core_id, spans, profiles, spec, clock_mhz=clock_mhz, cta_filtered=cta_filtered,
        unfiltered_max_concurrent_ctas=unfiltered_max_concurrent_ctas, profiles_by_site=profiles_by_site,
        block_is_1d=block_is_1d, gap_attribution=gap_attribution,
    ).summary()


def compute_sm_pressure_series(
    core_id: int,
    spans: Sequence[MeasuredSpan],
    profiles: Mapping[str, SpanWorkProfile],
    spec: MachineSpec,
    *,
    clock_mhz: float,
    bucket_ns: int | None = None,
    max_buckets: int = 240,
    unfiltered_max_concurrent_ctas: int | None = None,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
    block_is_1d: bool = True,
    transitions: Sequence[MeasuredTransition] = (),
    transition_profiles: Mapping[str, TransitionProfile] | None = None,
    gap_attribution: GapAttribution | None = None,
) -> SmPressureSeries:
    """Report time-windowed SM and SMSP pressure on the requested grid."""
    if gap_attribution is None and transition_profiles:
        gap_attribution = GapAttribution.prepare({core_id: spans}, profiles, profiles_by_site, transitions, transition_profiles)
    else:
        pass
    return SmReplay(
        core_id, spans, profiles, spec, clock_mhz=clock_mhz, unfiltered_max_concurrent_ctas=unfiltered_max_concurrent_ctas,
        profiles_by_site=profiles_by_site, block_is_1d=block_is_1d, gap_attribution=gap_attribution,
    ).series(bucket_ns=bucket_ns, max_buckets=max_buckets)
