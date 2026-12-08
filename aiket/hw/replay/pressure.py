"""Two projections of one SM's measured placement, demand, and FIFO service plans."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

from ..machine import MachineSpec
from ..profiles import MeasuredSpan, MeasuredTransition, SpanWorkProfile, TransitionProfile, WorkBasis, combined_work_basis
from .attribution import GapAttribution, deduplicate_collective_spans, filter_exclusive_sm_spans, hardware_work_visits
from .placement import max_concurrent_ctas_from_spans, resolve_subcore_mapping
from .service import (
    FifoServicePolicy, PartitionMode, ServicePlan, ServicePolicy, ServiceRequest, SpanDemandPolicy,
    fifo_peak_queue_depths,
)

IMBALANCE_EXPAND_THRESHOLD = 1.15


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
        self.start_ns = min((s.start_ns for s in self.timed), default=0)
        self.end_ns = max((s.end_ns for s in self.timed), default=0)
        self.window_ns = max(1, self.end_ns - self.start_ns) if self.timed else 0
        self.window_cycles = max(1.0, self.window_ns * clock_mhz / 1000.0) if self.timed else 0.0
        concurrency = max_concurrent_ctas_from_spans(self.timed)
        self.max_concurrent_ctas = max(concurrency, unfiltered_max_concurrent_ctas or 0)
        self.mapping_mode, subcore_map = (
            resolve_subcore_mapping(self.timed, spec, self.max_concurrent_ctas) if self.timed else ('empty', None)
        )
        unique_warps = {(s.cta, s.warp_in_cta) for s in self.timed}
        self.active_warps = len(unique_warps)
        self.active_ctas = len({cta for cta, _ in unique_warps})
        if subcore_map is not None:
            subcore_warps = [0] * spec.subcore_count
            for key in unique_warps:
                subcore_warps[subcore_map[key]] += 1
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
        self.memory_intervals: list[tuple[int, int, int, Mapping[str, int]]] = []
        requests: dict[str, list[ServiceRequest]] = defaultdict(list)
        self.work_basis: dict[str, WorkBasis] = {}
        pending_issues: dict[tuple[tuple[int, int, int], int, str], MeasuredSpan] = {}
        wait_ends: dict[tuple[MeasuredSpan, str], int] = {}
        visits = hardware_work_visits(self.exclusive_spans, profiles, profiles_by_site, core_id, gap_attribution)
        ordered_visits = sorted(enumerate(visits), key=lambda item: item[1][0].start_ns)
        for visit_order, (span, profile) in ordered_visits:
            if profile is None:
                self.unprofiled_spans += 1
                continue
            else:
                sc = subcore_map[span.cta, span.warp_in_cta] if subcore_map is not None else None
            # Match in each warp's program order. A new issue supersedes the previous
            # one even if other warps of the same WG have yet to reach its marker.
            if isinstance(profile, SpanWorkProfile) and isinstance(span, MeasuredSpan):
                for unit_name in profile.collective_work:
                    pending_issues[span.cta, span.warp_in_cta, unit_name] = span
                for unit_name, completion in profile.collective_completion.items():
                    if completion != 'drained' or unit_name in profile.collective_work:
                        continue
                    else:
                        key = (span.cta, span.warp_in_cta, unit_name)
                    issue = pending_issues.get(key)
                    if issue is None or issue.end_ns > span.start_ns:
                        continue
                    else:
                        wait_ends[issue, unit_name] = span.end_ns
                        del pending_issues[key]
            elif isinstance(profile, TransitionProfile) and profile.collective_pcs:
                pending_issues.pop((span.cta, span.warp_in_cta, 'tensor_core'), None)
            else:
                pass
            if isinstance(profile, TransitionProfile):
                for unit_name in profile.path_estimate_units or ():
                    self.work_basis[unit_name] = 'path_estimate'
            elif profile.path_work is not None:
                # Check static work before projecting visits: a mandatory PC inside
                # a loop can have zero exactly-once TMA issues.
                path = profile.path_work
                affected_units = (profile.unit_work.keys() | profile.collective_work.keys()
                                  | path.optional_unit_work.keys() | path.optional_collective_work.keys()
                                  | set(path.out_of_line_units))
                for unit_name in affected_units & spec.units.keys():
                    if path.work_basis(unit_name) == 'path_estimate':
                        self.work_basis[unit_name] = 'path_estimate'
                    else:
                        continue
            else:
                pass
            for unit_name, work in profile.observed_unit_work.items():
                if unit_name not in spec.units or work <= 0:
                    continue
                elif spec.units[unit_name].scope == 'core':
                    mode: PartitionMode = 'core'
                else:
                    mode = 'unmapped' if sc is None else 'one_subcore'
                if isinstance(profile, TransitionProfile):
                    basis: WorkBasis = ('unassessed' if profile.path_estimate_units is None and
                                        (profile.optional_instruction_count or profile.has_cycle) else 'path_accounted')
                else:
                    basis = profile.path_work.work_basis(unit_name) if profile.path_work else 'unassessed'
                self.work_basis[unit_name] = combined_work_basis(self.work_basis.get(unit_name, 'path_accounted'), basis)
                requests[unit_name].append(ServiceRequest(
                    unit_name, work, mode, sc if mode == 'one_subcore' else None,
                    span.start_ns, span.end_ns, span.start_ns, None, visit_order,
                ))
            memory = profile.observed_memory_bytes_for_warp(span.warp_in_cta, block_is_1d=block_is_1d)
            if not memory:
                continue
            self.memory_intervals.append((visit_order, span.start_ns, span.end_ns, memory))

        for visit_order, collective in enumerate(self.collectives, start=len(ordered_visits)):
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
                requests[unit_name].append(ServiceRequest(
                    unit_name, work, 'all_subcores' if unit.scope == 'subcore' else 'core', None,
                    collective.start_ns, collective.end_ns, collective.ready_ns, bound, visit_order,
                ))
        self.plans: dict[str, ServicePlan] = {}
        for name, unit in spec.units.items():
            policy: ServicePolicy = FifoServicePolicy() if unit.execution_model == 'queued_fifo' else SpanDemandPolicy()
            self.plans[name] = policy.plan(requests[name], spec, self.start_ns, clock_mhz)

        # Retain unrounded demand for both SM and device capacity accounting.
        self.unit_work = {name: sum((request.work for request in plan.requests), 0.0)
                          for name, plan in self.plans.items()}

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
        for unit_name, plan in self.plans.items():
            unit = spec.units[unit_name]
            total_w = self.unit_work[unit_name]
            subcore_work = [0.0] * spec.subcore_count
            for request in plan.requests:
                if request.partition_mode == 'all_subcores':
                    share = request.work / spec.subcore_count
                    for idx in range(spec.subcore_count):
                        subcore_work[idx] += share
                elif request.subcore is not None:
                    subcore_work[request.subcore] += request.work
                else:
                    continue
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
            queue_summary = plan.queue_summary(self.start_ns, self.window_ns)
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

        def distribute_range(start_ns: int, end_ns: int) -> list[tuple[int, float]]:
            span_dur = end_ns - start_ns
            if span_dur <= 0:
                idx = min(num_buckets - 1, max(0, (start_ns - min_ts) // resolved_bucket))
                return [(idx, 1.0)]
            else:
                b0 = min(num_buckets - 1, max(0, (start_ns - min_ts) // resolved_bucket))
                b1 = min(num_buckets - 1, max(0, (end_ns - 1 - min_ts) // resolved_bucket))
                out: list[tuple[int, float]] = []
                for b in range(b0, b1 + 1):
                    lo = max(start_ns, bucket_starts[b])
                    hi = min(end_ns, min(max_ts, bucket_starts[b] + resolved_bucket))
                    if hi > lo:
                        out.append((b, (hi - lo) / float(span_dur)))
                    else:
                        continue
                return out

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

        for unit_name, plan in self.plans.items():
            if spec.units[unit_name].execution_model == 'queued_fifo':
                continue
            for request in sorted(plan.requests, key=lambda r: r.visit_order):
                for b, frac in distribute_range(request.start_ns, request.end_ns):
                    work = request.work * frac
                    sm_unit_acc[unit_name][b] += work
                    if request.partition_mode == 'all_subcores':
                        share = work / spec.subcore_count
                        for partition in subcore_acc[unit_name]:
                            partition[b] += share
                    elif request.subcore is not None:
                        subcore_acc[unit_name][request.subcore][b] += work
                    else:
                        continue
        for _, start, end, memory in sorted(self.memory_intervals, key=lambda interval: interval[0]):
            weights = distribute_range(start, end)
            for name, nbytes in memory.items():
                if name not in mem_acc:
                    continue
                else:
                    for b, frac in weights:
                        mem_acc[name][b] += nbytes * frac

        timestamps = tuple(bucket_starts)
        avg_pct: dict[str, tuple[int, ...]] = {}
        max_pct: dict[str, tuple[int, ...]] = {}
        per_part_pct: dict[str, tuple[tuple[int, ...], ...]] = {}
        max_imbalance: dict[str, float | None] = {}
        shared_metrics: dict[str, tuple[str, tuple[int, ...]]] = {}

        for unit_name in subcore_units:
            unit = spec.units[unit_name]
            if unit.execution_model == 'queued_fifo':
                scheduled = self.plans[unit_name].scheduled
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
