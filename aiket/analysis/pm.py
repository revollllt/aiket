"""Align in-process CUPTI PM Sampling windows to AIKET warp timelines and attribute dips."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil
import re
from typing import cast

_PM_PREFIX_RE = re.compile(r'^(?:[A-Za-z0-9_]+\.)?TriageCompute\.')

METRIC_ALIASES: dict[str, str] = {
    'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': 'tensor_active_pct',
    'sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': 'tensor_active_pct',
    'sm__cycles_active.avg.pct_of_peak_sustained_elapsed': 'sm_active_pct',
    'sm__inst_executed_realtime.avg.pct_of_peak_sustained_elapsed': 'inst_executed_pct',
    'smsp__issue_active.avg.pct_of_peak_sustained_elapsed': 'issue_active_pct',
    'sm__inst_executed_pipe_fma_realtime.avg.pct_of_peak_sustained_elapsed': 'fma_pipe_pct',
    'sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed': 'fma_pipe_pct',
    'sm__inst_executed_pipe_alu_realtime.avg.pct_of_peak_sustained_elapsed': 'alu_pipe_pct',
    'sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed': 'alu_pipe_pct',
    'sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed': 'sfu_pipe_pct',
    'sm__inst_executed_pipe_uniform_realtime.avg.pct_of_peak_sustained_elapsed': 'uniform_pipe_pct',
    'sm__pipe_fp64_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': 'fp64_pipe_pct',
    'sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed': 'fp64_pipe_pct',
    'dram__throughput.avg.pct_of_peak_sustained_elapsed': 'dram_throughput_pct',
    'dramc__throughput.avg.pct_of_peak_sustained_elapsed': 'dram_throughput_pct',
    'dramc__read_throughput.avg.pct_of_peak_sustained_elapsed': 'dram_read_pct',
    'dramc__write_throughput.avg.pct_of_peak_sustained_elapsed': 'dram_write_pct',
    'dram__bytes_read.sum.pct_of_peak_sustained_elapsed': 'dram_read_pct',
    'dram__bytes_write.sum.pct_of_peak_sustained_elapsed': 'dram_write_pct',
    'lts__throughput.avg.pct_of_peak_sustained_elapsed': 'l2_throughput_pct',
    'lts__t_sectors.avg.pct_of_peak_sustained_elapsed': 'l2_throughput_pct',
    'lts__t_sector_hit_rate.pct': 'l2_hit_rate_pct',
    'lts__average_t_sector_hit_rate_realtime.pct': 'l2_hit_rate_pct',
    'l1tex__throughput.avg.pct_of_peak_sustained_elapsed': 'l1tex_throughput_pct',
    'l1tex__data_pipe_lsu_wavefronts_mem_shared.avg.pct_of_peak_sustained_elapsed': 'smem_wavefronts_pct',
    'l1tex__data_pipe_lsu_wavefronts_mem_lgds.avg.pct_of_peak_sustained_elapsed': 'lgds_wavefronts_pct',
    'l1tex__m_l1tex2xbar_req_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed': 'l1tex_xbar_req_pct',
    'l1tex__m_l1tex2xbar_req_cycles_active_mem_dshared.avg.pct_of_peak_sustained_elapsed': 'dsmem_req_pct',
    'l1tex__t_sector_hit_rate.pct': 'l1_hit_rate_pct',
    'l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum.per_cycle_elapsed': 'smem_bank_conflicts',
    'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_gmma.sum.per_cycle_elapsed': 'smem_bank_conflicts_gmma',
    'sm__warps_active.avg.pct_of_peak_sustained_active': 'warps_active_pct',
    'tpc__warps_active_shader_cs_realtime.avg.pct_of_peak_sustained_elapsed': 'warps_active_pct',
    'sm__ctas_active.avg.pct_of_peak_sustained_elapsed': 'ctas_active_pct',
    'tpc__sm_rf_registers_allocated_shader_cs_realtime.avg.pct_of_peak_sustained_elapsed': 'regs_allocated_pct',
    'tpc__l1tex_sram_bytes_mem_untagged_data_shared_allocated_compute_realtime.avg.pct_of_peak_sustained_elapsed': 'smem_allocated_pct',
    'smsp__warps_issue_stalled_long_scoreboard.avg.pct_of_peak_sustained_elapsed': 'stall_long_scoreboard_pct',
    'smsp__warps_issue_stalled_short_scoreboard.avg.pct_of_peak_sustained_elapsed': 'stall_short_scoreboard_pct',
    'nvltx__bytes_packet_request_data_user.sum.per_second': 'nvlink_tx_bps',
    'nvlrx__bytes_packet_request_data_user.sum.per_second': 'nvlink_rx_bps',
}

METRIC_GROUPS: dict[str, str] = {
    'sm_active_pct': 'compute',
    'tensor_active_pct': 'compute',
    'inst_executed_pct': 'compute',
    'issue_active_pct': 'compute',
    'fma_pipe_pct': 'compute',
    'alu_pipe_pct': 'compute',
    'sfu_pipe_pct': 'compute',
    'uniform_pipe_pct': 'compute',
    'fp64_pipe_pct': 'compute',
    'l1tex_throughput_pct': 'memory',
    'l1_hit_rate_pct': 'memory',
    'smem_wavefronts_pct': 'memory',
    'lgds_wavefronts_pct': 'memory',
    'l1tex_xbar_req_pct': 'memory',
    'dsmem_req_pct': 'memory',
    'smem_bank_conflicts': 'memory',
    'smem_bank_conflicts_gmma': 'memory',
    'l2_throughput_pct': 'memory',
    'l2_hit_rate_pct': 'memory',
    'dram_throughput_pct': 'memory',
    'dram_read_pct': 'memory',
    'dram_write_pct': 'memory',
    'warps_active_pct': 'resources',
    'ctas_active_pct': 'resources',
    'regs_allocated_pct': 'resources',
    'smem_allocated_pct': 'resources',
    'stall_long_scoreboard_pct': 'stalls',
    'stall_short_scoreboard_pct': 'stalls',
    'nvlink_tx_bps': 'interconnect',
    'nvlink_rx_bps': 'interconnect',
}


def strip_pm_prefix(name: str) -> str:
    """Strip NVIDIA CUPTI pass-group prefixes like `TPC.TriageCompute.`."""
    return _PM_PREFIX_RE.sub('', name)


def metric_alias(name: str) -> str:
    """Return a stable compact alias for a CUPTI metric name."""
    canonical = strip_pm_prefix(name)
    if canonical in METRIC_ALIASES:
        return METRIC_ALIASES[canonical]
    head = canonical.split('.', 1)[0]
    if head.startswith('sm__pipe_') and head.endswith('_cycles_active'):
        return head.removeprefix('sm__pipe_').removesuffix('_cycles_active') + '_pipe_pct'
    if head.startswith('smsp__warps_issue_stalled_'):
        return 'stall_' + head.removeprefix('smsp__warps_issue_stalled_')
    return head


def metric_group(alias: str) -> str:
    """Return the functional hardware group for a metric alias."""
    if alias in METRIC_GROUPS:
        return METRIC_GROUPS[alias]
    if alias.startswith('stall_'):
        return 'stalls'
    if alias.endswith('_pipe_pct'):
        return 'compute'
    if 'nvlink' in alias or 'pcie' in alias:
        return 'interconnect'
    return 'other'


def metric_unit(raw_name: str) -> str:
    """Return a normalized unit tag (`pct`, `bytes_per_sec`, `per_cycle`, or `raw`)."""
    canonical = strip_pm_prefix(raw_name)
    if canonical.endswith('.pct') or '.pct_of_' in canonical:
        return 'pct'
    if 'bytes' in canonical and canonical.endswith('.per_second'):
        return 'bytes_per_sec'
    if '.per_cycle' in canonical:
        return 'per_cycle'
    return 'raw'


@dataclass(frozen=True, slots=True)
class ClockMap:
    """Affine mapping from CUPTI host timestamps (ns) to GPU %globaltimer (ns)."""

    cupti_origin_ns: int
    gpu_origin_ns: int
    slope: float
    anchor_count: int
    uncertainty_ns: int

    def to_gpu_ns(self, cupti_ns: int) -> int:
        # At epoch-scale timestamps a float loses hundreds of nanoseconds.
        return self.gpu_origin_ns + round((cupti_ns - self.cupti_origin_ns) * self.slope)


def fit_pm_clock(pm_data: Mapping[str, object]) -> ClockMap | None:
    """Fit CUPTI timestamp -> GPU %globaltimer mapping from bracketed clock_anchors."""
    raw_anchors = pm_data.get('clock_anchors')
    if not isinstance(raw_anchors, Sequence) or isinstance(raw_anchors, (str, bytes)):
        return None
    points: list[tuple[int, int, int]] = []
    for item in raw_anchors:
        if not isinstance(item, Mapping):
            continue
        gpu = item.get('globaltimer_ns')
        lo = item.get('cupti_before_ns')
        hi = item.get('cupti_after_ns')
        if not (isinstance(gpu, int) and isinstance(lo, int) and isinstance(hi, int) and hi >= lo and gpu > 0):
            continue
        points.append(((lo + hi) // 2, gpu, (hi - lo + 1) // 2))
    if not points:
        return None
    points.sort(key=lambda p: p[0])
    uncertainty = max(p[2] for p in points)
    if len(points) >= 2 and points[-1][0] - points[0][0] >= 100_000.0:
        dc = points[-1][0] - points[0][0]
        dg = points[-1][1] - points[0][1]
        slope = dg / dc
        if abs(slope - 1.0) <= 1e-3:
            return ClockMap(points[0][0], points[0][1], slope, len(points), uncertainty)
    offsets = sorted(p[1] - p[0] for p in points)
    mid_offset = offsets[len(offsets) // 2]
    reference = points[0][0]
    return ClockMap(reference, reference + mid_offset, 1.0, len(points), uncertainty)


@dataclass(frozen=True, slots=True)
class AlignedSample:
    start_ns: int
    end_ns: int
    values: dict[str, float]


def _parse_pass_samples(
    raw_samples: object, clock: ClockMap | None, min_ts_ns: int | None, max_ts_ns: int | None,
) -> list[AlignedSample]:
    samples: list[AlignedSample] = []
    if not isinstance(raw_samples, Sequence) or isinstance(raw_samples, (str, bytes)):
        return samples
    for row in raw_samples:
        if not isinstance(row, Mapping):
            continue
        start, end, values = row.get('start_ns'), row.get('end_ns'), row.get('values')
        if not (isinstance(start, int) and isinstance(end, int) and end > start and isinstance(values, Mapping)):
            continue
        begin_ns, end_ns = (start, end) if clock is None else (clock.to_gpu_ns(start), clock.to_gpu_ns(end))
        if (clock is not None and min_ts_ns is not None and max_ts_ns is not None
                and (end_ns <= min_ts_ns or begin_ns >= max_ts_ns)):
            continue
        parsed = {str(k): float(v) for k, v in values.items() if isinstance(v, (int, float))}
        if not parsed:
            continue
        samples.append(AlignedSample(begin_ns, end_ns, parsed))
    samples.sort(key=lambda sample: sample.start_ns)
    return samples


def _active_envelope_by_anchor(samples: Sequence[AlignedSample]) -> tuple[str, int, int] | None:
    """Locate the active kernel envelope using an explicit utilization anchor (no arbitrary fallback)."""
    if not samples:
        return None
    for anchor_alias in ('warps_active_pct', 'sm_active_pct', 'tensor_active_pct'):
        matched = [
            (s.start_ns, s.end_ns, v)
            for s in samples
            for k, v in s.values.items()
            if metric_alias(k) == anchor_alias
        ]
        if not matched:
            continue
        peak = max(v for _, _, v in matched)
        if peak <= 0.0:
            continue
        thresh = max(1.0, 0.05 * peak)
        active = [(t0, t1) for t0, t1, v in matched if v >= thresh]
        if active:
            return anchor_alias, active[0][0], active[-1][1]
    return None


def _merge_secondary_pass(
    primary: list[AlignedSample],
    secondary: Sequence[AlignedSample],
    pri_anchor: tuple[str, int, int] | None,
    pass_index: int,
    warnings: list[str],
) -> tuple[set[str], bool]:
    """Merge non-overlapping secondary pass onto primary windows only under strict anchor & duration checks."""
    if not primary or not secondary:
        return set(), False
    p_lo, p_hi = primary[0].start_ns, primary[-1].end_ns
    overlaps_directly = any(s.end_ns > p_lo and s.start_ns < p_hi for s in secondary)
    used_cross_launch = False
    mapped: list[AlignedSample]
    if overlaps_directly:
        mapped = list(secondary)
    else:
        if pri_anchor is None:
            warnings.append(f'pass {pass_index}: primary pass lacks an activity anchor for cross-launch alignment')
            return set(), False
        sec_anchor = _active_envelope_by_anchor(secondary)
        if sec_anchor is None:
            warnings.append(f'pass {pass_index}: secondary pass lacks an activity anchor for cross-launch alignment')
            return set(), False
        _, pri_lo, pri_hi = pri_anchor
        _, s_lo, s_hi = sec_anchor
        pri_dur = pri_hi - pri_lo
        sec_dur = s_hi - s_lo
        if pri_dur <= 0 or sec_dur <= 0:
            warnings.append(f'pass {pass_index}: zero-duration active envelope')
            return set(), False
        ratio = sec_dur / pri_dur
        if ratio < 0.8 or ratio > 1.25:
            warnings.append(
                f'pass {pass_index}: duration mismatch ({sec_dur / 1000.0:.1f} us vs primary '
                f'{pri_dur / 1000.0:.1f} us, ratio={ratio:.2f}); omitted from timeline alignment'
            )
            return set(), False
        in_env = [s for s in secondary if s.end_ns > s_lo and s.start_ns < s_hi]
        if len(in_env) < 3:
            warnings.append(f'pass {pass_index}: too few active samples ({len(in_env)} < 3) for alignment')
            return set(), False
        scale = pri_dur / sec_dur
        mapped = [
            AlignedSample(
                pri_lo + round((s.start_ns - s_lo) * scale),
                pri_lo + round((s.end_ns - s_lo) * scale),
                s.values,
            )
            for s in in_env
        ]
        mapped = [s for s in mapped if s.end_ns > s.start_ns]
        if not mapped:
            return set(), False
        used_cross_launch = True

    primary_aliases = {metric_alias(k) for s in primary for k in s.values}
    added_aliases: set[str] = set()
    sec_starts = [s.start_ns for s in mapped]
    sec_ends = [s.end_ns for s in mapped]
    for p in primary:
        idx = bisect_right(sec_ends, p.start_ns)
        stop = bisect_left(sec_starts, p.end_ns)
        if idx >= stop:
            continue
        acc_num: dict[str, float] = {}
        acc_den: dict[str, int] = {}
        for i in range(idx, stop):
            lo = p.start_ns if p.start_ns > mapped[i].start_ns else mapped[i].start_ns
            hi = p.end_ns if p.end_ns < mapped[i].end_ns else mapped[i].end_ns
            if hi <= lo:
                continue
            dt = hi - lo
            for k, v in mapped[i].values.items():
                alias = metric_alias(k)
                if alias in primary_aliases:
                    continue
                acc_num[k] = acc_num.get(k, 0.0) + dt * v
                acc_den[k] = acc_den.get(k, 0) + dt
        for k, den in acc_den.items():
            if den > 0:
                p.values[k] = acc_num[k] / den
                added_aliases.add(metric_alias(k))
    return added_aliases, used_cross_launch


def _sample_windows_with_provenance(
    pm_data: Mapping[str, object], clock: ClockMap | None, min_ts_ns: int, max_ts_ns: int,
) -> tuple[list[AlignedSample], set[str], bool, list[str]]:
    """Parse primary windows and merge verified secondary passes with provenance and warnings."""
    samples = _parse_pass_samples(pm_data.get('samples'), clock, min_ts_ns, max_ts_ns)
    secondary_aliases: set[str] = set()
    used_cross_launch = False
    warnings: list[str] = []
    raw_passes = pm_data.get('pass_captures')
    if (clock is None or not samples or not isinstance(raw_passes, Sequence)
            or isinstance(raw_passes, (str, bytes)) or len(raw_passes) <= 1):
        return samples, secondary_aliases, used_cross_launch, warnings
    active_idx = pm_data.get('active_pass_index', 0)
    pri_anchor = _active_envelope_by_anchor(samples)
    for idx, cap in enumerate(raw_passes):
        if not isinstance(cap, Mapping):
            continue
        pass_idx = int(cast(int, cap.get('pass_index', idx)))
        if pass_idx == active_idx:
            continue
        if cap.get('truncated') is True:
            warnings.append(f'pass {pass_idx}: truncated secondary pass excluded from timeline alignment')
            continue
        sec_clock = fit_pm_clock(cap)
        if sec_clock is None:
            warnings.append(f'pass {pass_idx}: missing clock anchors; excluded from timeline alignment')
            continue
        sec_samples = _parse_pass_samples(cap.get('samples'), sec_clock, None, None)
        added, cross = _merge_secondary_pass(samples, sec_samples, pri_anchor, pass_idx, warnings)
        secondary_aliases.update(added)
        used_cross_launch = used_cross_launch or cross
    return samples, secondary_aliases, used_cross_launch, warnings


def sample_windows(pm_data: Mapping[str, object], clock: ClockMap | None,
                   min_ts_ns: int, max_ts_ns: int) -> list[AlignedSample]:
    """Keep actual PM windows and full counter names, merging verified multi-launch pass_captures."""
    samples, _, _, _ = _sample_windows_with_provenance(pm_data, clock, min_ts_ns, max_ts_ns)
    return samples


def _percentile(ordered: Sequence[float], fraction: float) -> float:
    if not ordered:
        return 0.0
    idx = min(len(ordered) - 1, max(0, ceil(fraction * len(ordered)) - 1))
    return ordered[idx]


class PmPhaseAccumulator:
    """Streaming accumulator mapping warp phase intervals onto aligned PM sample bins."""

    def __init__(self, pm_data: Mapping[str, object], min_ts_ns: int, max_ts_ns: int) -> None:
        self.pm_data = pm_data
        self.min_ts_ns = min_ts_ns
        self.max_ts_ns = max_ts_ns
        self.clock = fit_pm_clock(pm_data)
        self.metric_names: dict[str, str] = {}
        self.samples: list[AlignedSample] = []

        raw_metrics = pm_data.get('metrics')
        if isinstance(raw_metrics, Mapping):
            for name in raw_metrics:
                self.metric_names[metric_alias(str(name))] = str(name)
        raw_passes = pm_data.get('pass_captures')
        if isinstance(raw_passes, Sequence) and not isinstance(raw_passes, (str, bytes)):
            for cap in raw_passes:
                if isinstance(cap, Mapping) and isinstance(cap.get('metrics'), Mapping):
                    for name in cast(Mapping[str, object], cap['metrics']):
                        self.metric_names.setdefault(metric_alias(str(name)), str(name))

        raw_samples, self.secondary_aliases, self.used_cross_launch, self.pass_warnings = (
            _sample_windows_with_provenance(pm_data, self.clock, min_ts_ns, max_ts_ns)
        )
        for sample in raw_samples:
            aliases = {}
            for name, value in sample.values.items():
                alias = metric_alias(name)
                self.metric_names.setdefault(alias, name)
                aliases[alias] = value
            self.samples.append(AlignedSample(sample.start_ns, sample.end_ns, aliases))
        self._starts = [s.start_ns for s in self.samples]
        self._ends = [s.end_ns for s in self.samples]
        self._phase_bins: dict[str, list[int]] = {}
        self._total_bins: list[int] = [0] * len(self.samples)

    def observe_range(self, phase: str, start_ns: int, end_ns: int) -> None:
        """Attribute overlap of one warp phase interval to overlapping PM sample bins."""
        if self.clock is None or not self.samples or end_ns <= start_ns:
            return
        idx = bisect_right(self._ends, start_ns)
        stop = bisect_left(self._starts, end_ns)
        if idx >= stop:
            return
        bins = self._phase_bins.get(phase)
        if bins is None:
            bins = [0] * len(self.samples)
            self._phase_bins[phase] = bins
        total = self._total_bins
        for i in range(idx, stop):
            lo = start_ns if start_ns > self._starts[i] else self._starts[i]
            hi = end_ns if end_ns < self._ends[i] else self._ends[i]
            if hi > lo:
                dt = hi - lo
                bins[i] += dt
                total[i] += dt

    def summarize(self, *, dip_threshold_pct: float = 50.0, min_dip_ns: int = 5000,
                  max_dips: int = 5) -> dict[str, object]:
        """Compute per-metric curves summary, per-phase hardware mean, and dip attribution."""
        metric_summary: dict[str, dict[str, object]] = {}
        for alias, raw_name in sorted(self.metric_names.items()):
            vals = sorted(s.values[alias] for s in self.samples if alias in s.values)
            if not vals:
                continue
            entry_summary: dict[str, object] = dict(
                metric=raw_name,
                group=metric_group(alias),
                unit=metric_unit(raw_name),
                samples=len(vals),
                mean=round(sum(vals) / len(vals), 2),
                min=round(vals[0], 2),
                p10=round(_percentile(vals, 0.10), 2),
                p50=round(_percentile(vals, 0.50), 2),
                p95=round(_percentile(vals, 0.95), 2),
                max=round(vals[-1], 2),
            )
            if alias in self.secondary_aliases:
                entry_summary['source'] = 'secondary_pass'
            metric_summary[alias] = entry_summary

        alignment_label = (
            'unanchored' if self.clock is None
            else 'anchored_multi_launch' if self.used_cross_launch
            else 'anchored'
        )
        result: dict[str, object] = dict(
            version=1,
            chip=str(self.pm_data.get('chip', 'unknown')),
            requested_interval_ns=int(cast(int, self.pm_data.get('requested_interval_ns', 0))),
            truncated=bool(self.pm_data.get('truncated', False)),
            alignment=alignment_label,
            anchor_count=self.clock.anchor_count if self.clock is not None else 0,
            anchor_uncertainty_ns=self.clock.uncertainty_ns if self.clock is not None else None,
            samples_in_window=len(self.samples),
            metrics=metric_summary,
        )
        if self.pass_warnings:
            result['secondary_pass_warnings'] = list(self.pass_warnings)
        if 'preset' in self.pm_data:
            result['preset'] = str(self.pm_data['preset'])
        if isinstance(self.pm_data.get('passes_requested'), int):
            result['passes_requested'] = int(cast(int, self.pm_data['passes_requested']))
        if isinstance(self.pm_data.get('passes_collected'), int):
            result['passes_collected'] = int(cast(int, self.pm_data['passes_collected']))
        raw_skipped = self.pm_data.get('skipped_metrics')
        if isinstance(raw_skipped, Sequence) and not isinstance(raw_skipped, (str, bytes)) and raw_skipped:
            result['skipped_metrics'] = [str(m) for m in raw_skipped]
        if self.clock is None or not self.samples:
            result['phase_hardware'] = {}
            result['dips'] = []
            return result

        # Time-weighted hardware utilization mean for each recorded phase.
        phase_hw: dict[str, dict[str, float]] = {}
        for phase, weights in sorted(self._phase_bins.items()):
            entry: dict[str, float] = {}
            for alias in sorted(self.metric_names):
                num = 0.0
                den = 0
                for i, w in enumerate(weights):
                    if w > 0 and alias in self.samples[i].values:
                        num += w * self.samples[i].values[alias]
                        den += w
                if den > 0:
                    entry[alias] = round(num / den, 2)
            if entry:
                phase_hw[phase] = entry
        result['phase_hardware'] = phase_hw

        # Restrict SOL / dip attribution strictly to primary-pass percentage utilization metrics.
        primary_pct = {
            k: m for k, m in metric_summary.items()
            if k not in self.secondary_aliases and m.get('unit') == 'pct'
        }
        pipe_keys = ('tensor_active_pct', 'l2_throughput_pct', 'dram_throughput_pct')
        present_pipes = [k for k in pipe_keys if k in primary_pct]
        primary: str | None = None
        if present_pipes:
            best_pipe = max(present_pipes, key=lambda k: (float(cast(float, primary_pct[k]['p95'])),
                                                          float(cast(float, primary_pct[k]['mean']))))
            if float(cast(float, primary_pct[best_pipe]['p95'])) >= 40.0:
                primary = best_pipe
        if primary is None:
            if 'tensor_active_pct' in primary_pct and float(cast(float, primary_pct['tensor_active_pct']['max'])) >= 10.0:
                primary = 'tensor_active_pct'
            elif 'sm_active_pct' in primary_pct:
                primary = 'sm_active_pct'
            elif primary_pct:
                primary = next(iter(primary_pct))
        result['primary_metric'] = primary
        result['dip_threshold_pct'] = dip_threshold_pct
        if primary is None:
            result['dips'] = []
            return result

        # Hardware SOL 4-segment timeline breakdown using per-sample u_i = max(tensor, l2, dram).
        raw_interval = self.pm_data.get('requested_interval_ns')
        req_interval = int(raw_interval) if isinstance(raw_interval, (int, float)) and raw_interval > 0 else 1000
        max_gap_ns = max(req_interval * 3, 5000)

        max_pipe_p95 = max((float(cast(float, metric_summary[k]['p95'])) for k in present_pipes), default=0.0)
        if max_pipe_p95 <= 0.0 and primary in metric_summary:
            max_pipe_p95 = float(cast(float, metric_summary[primary]['p95']))
        active_thresh = round(max(20.0, min(50.0, 0.7 * max_pipe_p95)), 2)

        sample_u: list[float] = []
        sample_dt_ns: list[int] = []
        for s in self.samples:
            lo_ns = max(self.min_ts_ns, s.start_ns)
            hi_ns = min(self.max_ts_ns, s.end_ns)
            sample_dt_ns.append(max(0, hi_ns - lo_ns))
            vals = [s.values[k] for k in present_pipes if k in s.values]
            if vals:
                u = max(vals)
            else:
                u = s.values.get(primary, 0.0)
            sample_u.append(min(100.0, max(0.0, u)))

        first_act = next((i for i, u in enumerate(sample_u) if u >= active_thresh), None)
        last_act = next((i for i in range(len(sample_u) - 1, -1, -1) if sample_u[i] >= active_thresh), None)

        def _contiguous_runs(lo: int, hi: int, predicate: list[bool]) -> list[tuple[int, int]]:
            out: list[tuple[int, int]] = []
            start: int | None = None
            for idx in range(lo, hi):
                if predicate[idx]:
                    if start is not None and self.samples[idx].start_ns - self.samples[idx - 1].end_ns > max_gap_ns:
                        out.append((start, idx))
                        start = idx
                    elif start is None:
                        start = idx
                elif start is not None:
                    out.append((start, idx))
                    start = None
            if start is not None:
                out.append((start, hi))
            return out

        ramp_ns = steady_ns = dip_sol_ns = drain_ns = 0
        ramp_loss_ns = steady_loss_ns = dip_loss_ns = drain_loss_ns = 0.0
        steady_indices: list[int] = []
        if first_act is None or last_act is None:
            for i, (dt, u) in enumerate(zip(sample_dt_ns, sample_u)):
                steady_ns += dt
                steady_loss_ns += dt * max(0.0, 1.0 - u / 100.0)
                if dt > 0:
                    steady_indices.append(i)
        else:
            sol_low = [u < active_thresh for u in sample_u]
            dip_indices: set[int] = set()
            for r0, r1 in _contiguous_runs(first_act, last_act + 1, sol_low):
                if sum(sample_dt_ns[r0:r1]) >= min_dip_ns:
                    dip_indices.update(range(r0, r1))

            for i, (dt, u) in enumerate(zip(sample_dt_ns, sample_u)):
                loss = dt * max(0.0, 1.0 - u / 100.0)
                if i < first_act:
                    ramp_ns += dt
                    ramp_loss_ns += loss
                elif i > last_act:
                    drain_ns += dt
                    drain_loss_ns += loss
                elif i in dip_indices:
                    dip_sol_ns += dt
                    dip_loss_ns += loss
                else:
                    steady_ns += dt
                    steady_loss_ns += loss
                    if dt > 0:
                        steady_indices.append(i)

        steady_pipe_order = (
            'sm_active_pct', 'tensor_active_pct', 'sfu_pipe_pct', 'fma_pipe_pct',
            'inst_executed_pct', 'l2_throughput_pct', 'dram_throughput_pct',
            'nvlink_tx_bps', 'nvlink_rx_bps',
        )
        steady_means: dict[str, float] = {}
        if steady_indices:
            for alias in steady_pipe_order:
                num = 0.0
                den = 0
                for idx in steady_indices:
                    val = self.samples[idx].values.get(alias)
                    if val is not None:
                        dt = sample_dt_ns[idx]
                        num += val * dt
                        den += dt
                if den > 0:
                    mean_v = num / den
                    if alias.endswith('_bps') and mean_v <= 0.0:
                        continue
                    steady_means[alias] = round(mean_v, 1 if alias.endswith('_bps') else 2)

        total_loss_us = round((ramp_loss_ns + steady_loss_ns + dip_loss_ns + drain_loss_ns) / 1000.0, 2)
        hw_sol_out: dict[str, object] = dict(
            primary_pipe=primary,
            active_threshold_pct=active_thresh,
            hw_headroom_us=total_loss_us,
            timeline_us=dict(
                prologue_ramp=round(ramp_ns / 1000.0, 2),
                steady_active=round(steady_ns / 1000.0, 2),
                mid_dips=round(dip_sol_ns / 1000.0, 2),
                epilogue_drain=round(drain_ns / 1000.0, 2),
            ),
            loss_breakdown_us=dict(
                ramp=round(ramp_loss_ns / 1000.0, 2),
                steady_underutil=round(steady_loss_ns / 1000.0, 2),
                mid_dips=round(dip_loss_ns / 1000.0, 2),
                drain=round(drain_loss_ns / 1000.0, 2),
            ),
        )
        if steady_means:
            hw_sol_out['steady_means'] = steady_means
        result['hw_sol'] = hw_sol_out

        # Restrict interior dips strictly to the active window [first_act, last_act].
        # If utilization never crossed active_thresh, there is no active window and no interior dip.
        if first_act is None or last_act is None:
            runs: list[tuple[int, int]] = []
        else:
            dip_low = [
                (sample.values.get(primary) is not None and sample.values[primary] < dip_threshold_pct)
                for sample in self.samples
            ]
            runs = _contiguous_runs(first_act, last_act + 1, dip_low)

        dips: list[tuple[float, dict[str, object]]] = []
        for i0, i1 in runs:
            t0 = max(self.min_ts_ns, self.samples[i0].start_ns)
            t1 = min(self.max_ts_ns, self.samples[i1 - 1].end_ns)
            dur_ns = t1 - t0
            if dur_ns < min_dip_ns:
                continue
            prim_vals = [self.samples[i].values[primary] for i in range(i0, i1) if primary in self.samples[i].values]
            if not prim_vals:
                continue
            mean_val = sum(prim_vals) / len(prim_vals)
            min_val = min(prim_vals)
            other_metrics: dict[str, float] = {}
            for alias in sorted(self.metric_names):
                if alias == primary:
                    continue
                ov = [self.samples[i].values[alias] for i in range(i0, i1) if alias in self.samples[i].values]
                if ov:
                    other_metrics[alias] = round(sum(ov) / len(ov), 2)
            # Attribute active warp-time across phases during this dip window.
            window_total = sum(self._total_bins[i] for i in range(i0, i1))
            shares: list[dict[str, object]] = []
            if window_total > 0:
                phase_totals = [
                    (sum(weights[i] for i in range(i0, i1)), phase)
                    for phase, weights in self._phase_bins.items()
                ]
                phase_totals.sort(reverse=True)
                for p_ns, phase in phase_totals[:3]:
                    if p_ns > 0:
                        shares.append(dict(phase=phase, warp_time_share_pct=round(100.0 * p_ns / window_total, 1)))
            severity = dur_ns * max(0.0, dip_threshold_pct - mean_val)
            dips.append((severity, dict(
                offset_us=[round((t0 - self.min_ts_ns) / 1000.0, 2), round((t1 - self.min_ts_ns) / 1000.0, 2)],
                duration_us=round(dur_ns / 1000.0, 2),
                mean_pct=round(mean_val, 2),
                min_pct=round(min_val, 2),
                metrics=other_metrics,
                top_active_phases=shares,
            )))
        dips.sort(key=lambda item: item[0], reverse=True)
        result['dips'] = [entry for _, entry in dips[:max_dips]]
        return result
