"""Accelerator-agnostic Layer 1 hardware pressure, WG skew, and bottleneck analyzer."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import math
import statistics
from types import MappingProxyType
from typing import cast

from .machine import DEFAULT_SM90_SPEC, GpuModel, MachineSpec
from .profiles import (MeasuredSpan, MeasuredTransition, SpanWorkProfile, TmaReadSummary, TransitionProfile,
                       WorkBasis, combined_work_basis, select_profiled_read_basis)
from .replay import (
    IMBALANCE_EXPAND_THRESHOLD, CollectiveSpan, CtaWindow, Dimensions, GapAttribution, QueuedJobResult,
    DeviceMemorySeries, DeviceMemorySummary, TmaTrafficRow, compute_device_memory_series, summarize_launch_tma_memory,
    SmPressureSeries, SmReplay, TransitionCoverage, UnitWorkBreakdown, align_group_iterations,
    cluster_location, cluster_statistics, compute_sm_pressure_series, compute_wg_phase_skew,
    deduplicate_collective_spans, fifo_peak_queue_depths, filter_exclusive_sm_spans, hardware_work_visits,
    max_concurrent_ctas_from_spans, payloads_are_shared_iteration_keys, percentile_int, resolve_cluster,
    resolve_span_profile, resolve_subcore_mapping, round_conserving_counts, schedule_fifo_unit_jobs,
    summarize_clusters, summarize_sm_pressure,
)


def _diagnose_one_phase(
    measured_cycles: Sequence[int],
    profile: SpanWorkProfile | None,
    spec: MachineSpec,
    clock_mhz: float,
    spec_lat_sig: Mapping[str, float],
    *,
    phase_name: str | None = None,
    site_pair: str | None = None,
) -> dict[str, object]:
    measured_list = sorted(measured_cycles)
    measured_p50 = measured_list[len(measured_list) // 2] if measured_list else 0
    if profile is None:
        return {
            'evidence': 'measured_only',
            'confidence': 'unprofiled',
            'measured_count': len(measured_list),
            'measured_p50_cycles': measured_p50,
            'diagnosis': 'no_static_profile',
        }
    else:
        pass

    tput_cycles: dict[str, float] = {}
    for unit_name, work in profile.unit_work.items():
        if unit_name in spec.units:
            tput_cycles[unit_name] = tput_cycles.get(unit_name, 0.0) + spec.service_cycles(
                unit_name, work, collective_subcores=1
            )
        else:
            continue
    for unit_name, work in profile.collective_work.items():
        if unit_name in spec.units:
            tput_cycles[unit_name] = tput_cycles.get(unit_name, 0.0) + spec.service_cycles(
                unit_name, work, collective_subcores=profile.collective_size
            )
        else:
            continue

    bw_cycles: dict[str, float] = {}
    bw_regimes: dict[str, str] = {}
    synchronous_bw_cycles: dict[str, float] = {}
    tma_bytes = sum(op.observed_bytes or 0 for op in profile.tma_ops if op.projects_local_smem)
    for tier_name, nbytes in profile.observed_memory_bytes.items():
        if tier_name in spec.memory_tiers and nbytes > 0:
            bw_cycles[tier_name] = spec.tier_cycles(tier_name, float(nbytes), clock_mhz=clock_mhz)
            bw_regimes[tier_name] = spec.memory_tiers[tier_name].sharing_regime()
            # TMA demand can extend beyond the observation; it cannot set an issue span's time floor.
            synchronous_bytes = nbytes - tma_bytes if tier_name == 'smem' else nbytes
            synchronous_bw_cycles[tier_name] = spec.tier_cycles(tier_name, synchronous_bytes, clock_mhz=clock_mhz)
        else:
            continue

    expected_basis = dict(spec_lat_sig)
    rate_key = 'rate:tensor_core_effective'
    tc = spec.units.get('tensor_core')
    if rate_key in profile.latency_basis and tc is not None:
        width = profile.collective_size if tc.scope == 'subcore' else 1
        expected_basis[rate_key] = round(tc.rate_per_cycle * width, 3)
    else:
        pass
    lat_stale = bool(profile.latency_basis) and profile.latency_basis != expected_basis
    crit_lat_usable = 0.0 if lat_stale else profile.critical_path_cycles
    dom_unit, max_tput = max(tput_cycles.items(), key=lambda kv: kv[1]) if tput_cycles else ('none', 0.0)
    dom_tier, max_bw = max(synchronous_bw_cycles.items(), key=lambda kv: kv[1], default=('none', 0.0))
    model_floor = max(max_tput, max_bw, crit_lat_usable)
    residual = max(0.0, float(measured_p50) - model_floor) if measured_p50 > 0 else 0.0
    notes = list(profile.notes)

    path = profile.path_work
    basis = path.work_basis() if path else 'unassessed'
    path_dependent = basis == 'path_estimate'
    if profile.confidence in ('empty', 'unmodeled_op', 'ambiguous_duplicate_name'):
        diagnosis = f'incomplete_profile:{profile.confidence}'
    elif (
        measured_p50 > 0
        and max_tput > 0.0
        and measured_p50 < 0.90 * max_tput
        and profile.confidence == 'exact_bb' and not path_dependent
    ):
        diagnosis = f'below_physical_floor:{dom_unit}'
    elif measured_p50 <= 0:
        diagnosis = 'static_only_no_samples'
    elif profile.mbarrier_phase is not None:
        diagnosis = profile.mbarrier_phase
    elif path_dependent:
        diagnosis = 'unresolved_cfg_estimate' if path and path.basis == 'lexical_unresolved' else 'path_dependent_estimate'
    elif profile.confidence == 'async_unbounded' and max_tput > measured_p50:
        diagnosis = f'async_in_flight:{dom_unit}'
        notes.append('async service extends past end_pc; the span measures issue or a partial wait before full drain')
    elif max_tput >= max(max_bw, crit_lat_usable) and max_tput >= 0.70 * measured_p50:
        diagnosis = f'throughput_bound:{dom_unit}'
    elif max_bw >= max(max_tput, crit_lat_usable) and max_bw >= 0.70 * measured_p50:
        diagnosis = f'bandwidth_bound:{dom_tier}({bw_regimes[dom_tier]})'
    elif not lat_stale and crit_lat_usable >= max(max_tput, max_bw) and crit_lat_usable >= 0.70 * measured_p50:
        diagnosis = 'latency_or_ilp_bound'
    elif profile.sync_opcodes and residual >= 0.30 * measured_p50:
        diagnosis = 'sync_or_async_wait_residual'
    else:
        diagnosis = 'mixed_or_dynamic_residual'

    if rate_key in profile.latency_basis and profile.latency_basis[rate_key] != expected_basis.get(rate_key):
        notes.append('stored critical_path_lat uses a different effective Tensor Core rate; re-profile the cubin')
    elif lat_stale:
        notes.append(
            'stored critical_path_lat was built against different unit/tier latencies; '
            're-profile cubin against target MachineSpec to evaluate latency bound'
        )
    else:
        pass

    entry: dict[str, object] = {
        'evidence': 'measured_and_static',
        'confidence': profile.confidence,
        'instruction_count': profile.instruction_count,
        'predicated_instructions': profile.predicated_instructions,
        'unmodeled_opcodes': dict(profile.unmodeled_opcodes),
        'measured_count': len(measured_list),
        'measured_p50_cycles': measured_p50,
        'bounds_cycles': {
            'work_basis': basis,
            'unit_tput': {k: round(v, 2) for k, v in sorted(tput_cycles.items())},
            'memory_bw': {k: round(v, 2) for k, v in sorted(bw_cycles.items())},
            'memory_bw_regimes': bw_regimes,
            'memory_traffic_basis': 'static_requested_bytes',
            'critical_path_lat': None if lat_stale or path_dependent else round(profile.critical_path_cycles, 2),
            'critical_path_status': ('withheld_path_dependent' if path_dependent else
                                     'stale_machine_mismatch' if lat_stale else 'matched'),
            'opex_stall_sum': profile.opex_stall_sum,
        },
        'residual_cycles': None if path_dependent else round(residual, 2),
        'diagnosis': diagnosis,
        'sync_opcodes': dict(profile.sync_opcodes),
        'opcode_summary': dict(profile.opcode_summary),
        'notes': notes,
    }
    if path is not None:
        entry['path_work'] = path.to_dict()
    else:
        pass
    if profile.dependency_witness is not None and not lat_stale and not path_dependent:
        entry['dependency_witness'] = profile.dependency_witness.to_dict()
    else:
        pass
    if site_pair is not None:
        entry['phase_name'] = phase_name if phase_name is not None else profile.name
        entry['site_pair'] = site_pair
        entry['start_pc'] = profile.start_pc
        entry['end_pc'] = profile.end_pc
    else:
        pass
    return entry


def diagnose_phases(
    spans: Sequence[MeasuredSpan],
    profiles: Mapping[str, SpanWorkProfile],
    spec: MachineSpec,
    clock_mhz: float,
    *,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
) -> dict[str, dict[str, object]]:
    by_name_and_key: dict[str, dict[str | None, list[int]]] = defaultdict(lambda: defaultdict(list))
    for span in spans:
        if profiles_by_site is not None and span.profile_key is not None and span.profile_key in profiles_by_site:
            by_name_and_key[span.name][span.profile_key].append(span.cycles)
        else:
            by_name_and_key[span.name][None].append(span.cycles)

    spec_lat_sig = spec.latency_signature()
    result: dict[str, dict[str, object]] = {}
    for phase_name in sorted(set(by_name_and_key) | set(profiles)):
        key_map = by_name_and_key.get(phase_name, {})
        resolved_keys = sorted(k for k in key_map if k is not None)
        if len(resolved_keys) > 1 or (len(resolved_keys) == 1 and None in key_map):
            assert profiles_by_site is not None
            for site_key in resolved_keys:
                prof = profiles_by_site[site_key]
                label = f'{phase_name} [{prof.start_pc:#x}..{prof.end_pc:#x})'
                result[label] = _diagnose_one_phase(
                    key_map[site_key], prof, spec, clock_mhz, spec_lat_sig,
                    phase_name=phase_name, site_pair=site_key,
                )
            if None in key_map:
                result[phase_name] = _diagnose_one_phase(
                    key_map[None], profiles.get(phase_name), spec, clock_mhz, spec_lat_sig,
                )
            else:
                pass
        elif len(resolved_keys) == 1:
            assert profiles_by_site is not None
            site_key = resolved_keys[0]
            result[phase_name] = _diagnose_one_phase(
                key_map[site_key], profiles_by_site[site_key], spec, clock_mhz, spec_lat_sig,
                phase_name=phase_name, site_pair=site_key,
            )
        elif not key_map and profiles_by_site is not None:
            name_prof = profiles.get(phase_name)
            matching_site_profs = sorted(
                ((k, p) for k, p in profiles_by_site.items() if p.name == phase_name),
                key=lambda item: (item[1].start_pc, item[1].end_pc, item[0]),
            )
            if name_prof is not None and name_prof.confidence == 'ambiguous_duplicate_name' and matching_site_profs:
                for site_key, prof in matching_site_profs:
                    label = f'{phase_name} [{prof.start_pc:#x}..{prof.end_pc:#x})'
                    result[label] = _diagnose_one_phase(
                        (), prof, spec, clock_mhz, spec_lat_sig,
                        phase_name=phase_name, site_pair=site_key,
                    )
            else:
                result[phase_name] = _diagnose_one_phase(
                    (), name_prof, spec, clock_mhz, spec_lat_sig,
                )
        else:
            result[phase_name] = _diagnose_one_phase(
                key_map.get(None, ()), profiles.get(phase_name), spec, clock_mhz, spec_lat_sig,
            )
    return result


class GpuReplay:
    """Replay one measured launch against a calibrated GPU.

    device_memory['series'] contains the launch-wide grid included in the trace summary.
    by_sm[sm_id].series(bucket_ns=...) projects that SM's plans only when requested.
    """

    def __init__(
        self,
        spans: Sequence[MeasuredSpan],
        profiles: Mapping[str, SpanWorkProfile],
        *,
        spec: MachineSpec = DEFAULT_SM90_SPEC,
        clock_mhz: float,
        grid: Dimensions | None = None,
        cluster: Dimensions | None = None,
        cluster_source: str = 'override',
        cta_windows: Mapping[Dimensions, CtaWindow] | None = None,
        warps_per_cta: int = 0,
        read_summary: TmaReadSummary | None = None,
        group_size: int = 4,
        representative_sm: int | None = None,
        cta_filtered: bool = False,
        partial_observation_reasons: Sequence[str] = (),
        launch_window: tuple[int, int] | None = None,
        memory_window: tuple[int, int] | None = None,
        sm_concurrent_ctas: Mapping[int, int] | None = None,
        trace_arch: int | None = None,
        profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
        block_is_1d: bool = True,
        transitions: Sequence[MeasuredTransition] = (),
        transition_profiles: Mapping[str, TransitionProfile] | None = None,
        skipped_warps: Mapping[str, int] | None = None,
    ) -> None:
        if not math.isfinite(clock_mhz) or clock_mhz <= 0:
            raise ValueError(f'clock_mhz must be finite and positive, got {clock_mhz!r}')
        if trace_arch is not None and trace_arch != spec.arch:
            raise ValueError(
                f'Capture architecture sm_{trace_arch} does not match machine spec {spec.name!r} (sm_{spec.arch})'
            )
        self.spec: MachineSpec = spec
        self.gpu: GpuModel = spec.gpu_model()
        self.clock_mhz = clock_mhz
        self.launch_window = launch_window
        observation_reasons = set(partial_observation_reasons)
        observation_reasons.update(reason for reason, count in (skipped_warps or {}).items() if count)
        if cta_filtered:
            observation_reasons.add('cta_filtered')
        else:
            pass
        self.span_count = len(spans)
        self.cluster, _ = resolve_cluster(grid, cluster)
        self.cluster_source = cluster_source if self.cluster else 'unknown'
        self.cluster_opcodes = bool(read_summary and read_summary['cluster_opcodes'])
        self.cta_filtered = cta_filtered
        self.has_transition_profiles = bool(transition_profiles)

        spans_by_sm: dict[int, list[MeasuredSpan]] = defaultdict(list)
        for span in spans:
            spans_by_sm[span.core_id].append(span)
            if span.ring_wrapped:
                observation_reasons.add('ring_wrapped')
            else:
                continue
        self.gap_attribution: GapAttribution = GapAttribution.prepare(
            spans_by_sm, profiles, profiles_by_site, transitions if self.has_transition_profiles else (),
            transition_profiles or {}, skipped_warps if self.has_transition_profiles else None,
        )
        for sm in self.gap_attribution.by_sm:
            spans_by_sm.setdefault(sm, [])
        if representative_sm is not None and representative_sm in spans_by_sm:
            self.representative_sm: int | None = representative_sm
        elif spans_by_sm:
            ranked = sorted(spans_by_sm, key=lambda sm: (len(spans_by_sm[sm]), sm))
            self.representative_sm = ranked[len(ranked) // 2]
        else:
            self.representative_sm = None

        self.device_memory: DeviceMemorySummary = summarize_launch_tma_memory(
            spans_by_sm, profiles, spec, profiles_by_site=profiles_by_site, window=memory_window,
            read_summary=read_summary, cluster=self.cluster, block_is_1d=block_is_1d,
            partial_observation_reasons=tuple(partial_observation_reasons) + (('cta_filtered',) if cta_filtered else ()),
            gap_attribution=self.gap_attribution,
        )
        self.wg_phase_skew = compute_wg_phase_skew(spans, clock_mhz=clock_mhz, group_size=group_size)
        self.phases = diagnose_phases(spans, profiles, spec, clock_mhz, profiles_by_site=profiles_by_site)
        self.cluster_analysis: dict[str, object] | None = (
            summarize_clusters(self.cluster, grid, cta_windows or {}, warps_per_cta, spans)
            if self.cluster and math.prod(self.cluster) > 1 else None
        )

        # Legacy per-SM demand uses the stored span profiles. Device memory always
        # selects a launch-wide read basis, including for captures without gap sites.
        self.by_sm: Mapping[int, SmReplay] = MappingProxyType({
            sm: SmReplay(sm, rows, profiles, spec, clock_mhz=clock_mhz, cta_filtered=cta_filtered,
                         unfiltered_max_concurrent_ctas=sm_concurrent_ctas.get(sm) if sm_concurrent_ctas else None,
                         profiles_by_site=profiles_by_site, block_is_1d=block_is_1d,
                         gap_attribution=self.gap_attribution if self.has_transition_profiles else None)
            for sm, rows in spans_by_sm.items()
        })

        if self.gap_attribution.coverage['unattributed_visits']:
            observation_reasons.add('unattributed_transition')
        else:
            pass
        for replay in self.by_sm.values():
            if replay.status != 'ok':
                observation_reasons.add(replay.status)
            else:
                pass
            if replay.unprofiled_spans:
                observation_reasons.add('unprofiled_span')
            else:
                pass
            if replay.partial_collectives:
                observation_reasons.add('partial_collective')
            else:
                continue
        self.pressure_observation_reasons = sorted(observation_reasons)

    def hardware_summary(self) -> dict[str, object]:
        """Reduce the existing SM plans and assemble the public hardware_analysis payload."""
        representative: dict[str, object] | None = None
        per_sm_avg: dict[str, list[float]] = defaultdict(list)
        per_sm_max: dict[str, list[float]] = defaultdict(list)
        total_work: dict[str, float] = defaultdict(float)
        launch_work: dict[str, float] = defaultdict(float)
        work_basis: dict[str, WorkBasis] = {}
        device_cycles = None
        if self.pressure_observation_reasons:
            pressure_status = 'partial_observation'
        elif self.launch_window is None:
            pressure_status = 'missing_launch_window'
        elif self.launch_window[1] <= self.launch_window[0]:
            pressure_status = 'invalid_launch_window'
        else:
            pressure_status = 'ok'
            duration_ns = self.launch_window[1] - self.launch_window[0]
            device_cycles = duration_ns * (self.clock_mhz / 1000.0) * self.spec.core_count
        for sm, replay in self.by_sm.items():
            for name, basis in replay.work_basis.items():
                work_basis[name] = combined_work_basis(work_basis.get(name, 'path_accounted'), basis)
            summary = replay.summary()
            if sm == self.representative_sm:
                representative = summary
            else:
                pass
            units = cast(Mapping[str, Mapping[str, object]], summary['units'])
            for name, unit in units.items():
                avg = unit['avg_pressure'] if 'avg_pressure' in unit else unit['pressure']
                per_sm_avg[name].append(cast(float, avg))
                peak = cast(float | None, unit.get('max_pressure'))
                if peak is not None:
                    per_sm_max[name].append(peak)
                else:
                    pass
                launch_work[name] += replay.unit_work[name]
                if self.has_transition_profiles:
                    total_work[name] += cast(float, unit['total_work'])
                else:
                    continue
        pressure = {
            name: {
                'work_basis': work_basis[name],
                'launch_elapsed_pressure': (
                    self.spec.service_cycles(name, launch_work[name], collective_subcores=self.spec.subcore_count)
                    / device_cycles if device_cycles is not None else None
                ),
                'p50_sm_avg_pressure': round(statistics.median(per_sm_avg[name]), 4) if name in per_sm_avg else None,
                'max_sm_avg_pressure': round(max(per_sm_avg[name]), 4) if name in per_sm_avg else None,
                'max_subcore_pressure': round(max(per_sm_max[name]), 4) if name in per_sm_max else None,
            }
            for name in sorted(work_basis.keys() & self.spec.units.keys())
        }
        result: dict[str, object] = {
            'schema_version': 1,
            'machine': self.spec.name,
            'arch': self.spec.arch,
            'provenance': self.spec.provenance,
            'clock_mhz': round(self.clock_mhz, 3),
            'analyzed_sms': len(self.by_sm),
            'analyzed_spans': self.span_count,
            'cluster_opcodes': self.cluster_opcodes,
            'cluster': self.cluster, 'cluster_source': self.cluster_source,
            'cta_filtered_demand_only': self.cta_filtered,
            'wg_phase_skew': self.wg_phase_skew,
            'representative_sm': representative,
            'device_unit_pressure': pressure,
            'launch_elapsed_pressure_status': pressure_status,
            'launch_elapsed_pressure_reasons': self.pressure_observation_reasons,
            'device_memory': self.device_memory,
            'phases': self.phases,
        }
        if self.cluster_analysis is not None:
            result['cluster_analysis'] = self.cluster_analysis
        else:
            pass
        if self.has_transition_profiles:
            coverage = self.gap_attribution.coverage.copy()
            breakdown = coverage['work_breakdown'].copy()
            for name, total in total_work.items():
                row = breakdown.get(name)
                mandatory = row['gap_mandatory_work'] if row else 0.0
                predicated = row['gap_predicated_work'] if row else 0.0
                breakdown[name] = UnitWorkBreakdown(user_work=total - mandatory - predicated,
                                                    gap_mandatory_work=mandatory, gap_predicated_work=predicated)
            coverage['work_breakdown'] = breakdown
            result['transition_coverage'] = coverage
        else:
            pass
        return result


def analyze_hardware_trace(
    spans: Sequence[MeasuredSpan],
    profiles: Mapping[str, SpanWorkProfile],
    *,
    spec: MachineSpec = DEFAULT_SM90_SPEC,
    clock_mhz: float,
    grid: Dimensions | None = None,
    cluster: Dimensions | None = None,
    cluster_source: str = 'override',
    cta_windows: Mapping[Dimensions, CtaWindow] | None = None,
    warps_per_cta: int = 0,
    read_summary: TmaReadSummary | None = None,
    group_size: int = 4,
    representative_sm: int | None = None,
    cta_filtered: bool = False,
    partial_observation_reasons: Sequence[str] = (),
    launch_window: tuple[int, int] | None = None,
    memory_window: tuple[int, int] | None = None,
    sm_concurrent_ctas: Mapping[int, int] | None = None,
    trace_arch: int | None = None,
    profiles_by_site: Mapping[str, SpanWorkProfile] | None = None,
    block_is_1d: bool = True,
    transitions: Sequence[MeasuredTransition] = (),
    transition_profiles: Mapping[str, TransitionProfile] | None = None,
    skipped_warps: Mapping[str, int] | None = None,
) -> dict[str, object]:
    """Analyze hardware pressure, traffic, placement, and phase bounds for one launch."""
    return GpuReplay(
        spans, profiles, spec=spec, clock_mhz=clock_mhz, grid=grid, cluster=cluster, cluster_source=cluster_source,
        cta_windows=cta_windows, warps_per_cta=warps_per_cta, read_summary=read_summary, group_size=group_size,
        representative_sm=representative_sm, cta_filtered=cta_filtered, partial_observation_reasons=partial_observation_reasons,
        launch_window=launch_window, memory_window=memory_window, sm_concurrent_ctas=sm_concurrent_ctas, trace_arch=trace_arch,
        profiles_by_site=profiles_by_site, block_is_1d=block_is_1d, transitions=transitions,
        transition_profiles=transition_profiles, skipped_warps=skipped_warps,
    ).hardware_summary()
