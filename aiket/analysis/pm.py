"""Align in-process CUPTI PM Sampling windows to AIKET warp timelines and attribute dips."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil
from typing import cast

METRIC_ALIASES: dict[str, str] = {
    'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed': 'tensor_active_pct',
    'sm__cycles_active.avg.pct_of_peak_sustained_elapsed': 'sm_active_pct',
    'dram__throughput.avg.pct_of_peak_sustained_elapsed': 'dram_throughput_pct',
    'dram__bytes_read.sum.pct_of_peak_sustained_elapsed': 'dram_read_pct',
    'dram__bytes_write.sum.pct_of_peak_sustained_elapsed': 'dram_write_pct',
    'lts__throughput.avg.pct_of_peak_sustained_elapsed': 'l2_throughput_pct',
    'lts__t_sectors.avg.pct_of_peak_sustained_elapsed': 'l2_throughput_pct',
    'lts__t_sector_hit_rate.pct': 'l2_hit_rate_pct',
    'sm__warps_active.avg.pct_of_peak_sustained_active': 'warps_active_pct',
}


def metric_alias(name: str) -> str:
    """Return a stable compact alias for a CUPTI metric name."""
    if name in METRIC_ALIASES:
        return METRIC_ALIASES[name]
    head = name.split('.', 1)[0]
    if head.startswith('sm__pipe_') and head.endswith('_cycles_active'):
        return head.removeprefix('sm__pipe_').removesuffix('_cycles_active') + '_pipe_pct'
    return head


@dataclass(frozen=True, slots=True)
class ClockMap:
    """Affine mapping from CUPTI host timestamps (ns) to GPU %globaltimer (ns)."""

    cupti_origin_ns: float
    gpu_origin_ns: float
    slope: float
    anchor_count: int
    uncertainty_ns: int

    def to_gpu_ns(self, cupti_ns: int) -> int:
        return round(self.gpu_origin_ns + (cupti_ns - self.cupti_origin_ns) * self.slope)


def fit_pm_clock(pm_data: Mapping[str, object]) -> ClockMap | None:
    """Fit CUPTI timestamp -> GPU %globaltimer mapping from bracketed clock_anchors."""
    raw_anchors = pm_data.get('clock_anchors')
    if not isinstance(raw_anchors, Sequence) or isinstance(raw_anchors, (str, bytes)):
        return None
    points: list[tuple[float, float, int]] = []
    for item in raw_anchors:
        if not isinstance(item, Mapping):
            continue
        gpu = item.get('globaltimer_ns')
        lo = item.get('cupti_before_ns')
        hi = item.get('cupti_after_ns')
        if not (isinstance(gpu, int) and isinstance(lo, int) and isinstance(hi, int) and hi >= lo and gpu > 0):
            continue
        mid = 0.5 * (lo + hi)
        points.append((mid, float(gpu), (hi - lo + 1) // 2))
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
    return ClockMap(0.0, mid_offset, 1.0, len(points), uncertainty)


@dataclass(frozen=True, slots=True)
class AlignedSample:
    start_ns: int
    end_ns: int
    values: dict[str, float]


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

        raw_samples = pm_data.get('samples')
        if isinstance(raw_samples, Sequence) and not isinstance(raw_samples, (str, bytes)):
            for row in raw_samples:
                if not isinstance(row, Mapping):
                    continue
                s0 = row.get('start_ns')
                s1 = row.get('end_ns')
                vals = row.get('values')
                if not (isinstance(s0, int) and isinstance(s1, int) and s1 > s0 and isinstance(vals, Mapping)):
                    continue
                parsed: dict[str, float] = {}
                for k, v in vals.items():
                    if isinstance(v, (int, float)):
                        alias = metric_alias(str(k))
                        self.metric_names.setdefault(alias, str(k))
                        parsed[alias] = float(v)
                if not parsed:
                    continue
                if self.clock is not None:
                    g0 = self.clock.to_gpu_ns(s0)
                    g1 = self.clock.to_gpu_ns(s1)
                    if g1 <= min_ts_ns or g0 >= max_ts_ns:
                        continue
                    self.samples.append(AlignedSample(g0, g1, parsed))
                else:
                    self.samples.append(AlignedSample(s0, s1, parsed))

        self.samples.sort(key=lambda s: s.start_ns)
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
            metric_summary[alias] = dict(
                metric=raw_name,
                samples=len(vals),
                mean=round(sum(vals) / len(vals), 2),
                min=round(vals[0], 2),
                p10=round(_percentile(vals, 0.10), 2),
                p50=round(_percentile(vals, 0.50), 2),
                p95=round(_percentile(vals, 0.95), 2),
                max=round(vals[-1], 2),
            )

        result: dict[str, object] = dict(
            version=1,
            chip=str(self.pm_data.get('chip', 'unknown')),
            requested_interval_ns=int(cast(int, self.pm_data.get('requested_interval_ns', 0))),
            truncated=bool(self.pm_data.get('truncated', False)),
            alignment='anchored' if self.clock is not None else 'unanchored',
            anchor_count=self.clock.anchor_count if self.clock is not None else 0,
            anchor_uncertainty_ns=self.clock.uncertainty_ns if self.clock is not None else None,
            samples_in_window=len(self.samples),
            metrics=metric_summary,
        )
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

        # Pick the highest-p95 hardware pipe among Tensor, L2, and DRAM for dip detection.
        pipe_keys = ('tensor_active_pct', 'l2_throughput_pct', 'dram_throughput_pct')
        present_pipes = [k for k in pipe_keys if k in metric_summary]
        primary: str | None = None
        if present_pipes:
            best_pipe = max(present_pipes, key=lambda k: (float(cast(float, metric_summary[k]['p95'])),
                                                          float(cast(float, metric_summary[k]['mean']))))
            if float(cast(float, metric_summary[best_pipe]['p95'])) >= 40.0:
                primary = best_pipe
        if primary is None:
            if 'tensor_active_pct' in metric_summary and float(cast(float, metric_summary['tensor_active_pct']['max'])) >= 10.0:
                primary = 'tensor_active_pct'
            elif 'sm_active_pct' in metric_summary:
                primary = 'sm_active_pct'
            elif metric_summary:
                primary = next(iter(metric_summary))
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

        ramp_ns = steady_ns = dip_sol_ns = drain_ns = 0
        ramp_loss_ns = steady_loss_ns = dip_loss_ns = drain_loss_ns = 0.0
        if first_act is None or last_act is None:
            for dt, u in zip(sample_dt_ns, sample_u):
                dip_sol_ns += dt
                dip_loss_ns += dt * max(0.0, 1.0 - u / 100.0)
        else:
            # Identify interior low-utilization runs (u < active_thresh) lasting >= min_dip_ns.
            dip_indices: set[int] = set()
            r_start: int | None = None
            for i in range(first_act, last_act + 1):
                if sample_u[i] < active_thresh:
                    if r_start is not None:
                        if self.samples[i].start_ns - self.samples[i - 1].end_ns > max_gap_ns:
                            if sum(sample_dt_ns[r_start:i]) >= min_dip_ns:
                                dip_indices.update(range(r_start, i))
                            r_start = i
                    else:
                        r_start = i
                elif r_start is not None:
                    if sum(sample_dt_ns[r_start:i]) >= min_dip_ns:
                        dip_indices.update(range(r_start, i))
                    r_start = None
            if r_start is not None and sum(sample_dt_ns[r_start:last_act + 1]) >= min_dip_ns:
                dip_indices.update(range(r_start, last_act + 1))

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

        total_loss_us = round((ramp_loss_ns + steady_loss_ns + dip_loss_ns + drain_loss_ns) / 1000.0, 2)
        result['hw_sol'] = dict(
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

        # Restrict interior dips strictly to the active window [first_act, last_act]
        # (falling back to the 5% launch margin if the kernel never crossed active_thresh).
        span = max(1, self.max_ts_ns - self.min_ts_ns)
        margin = int(0.05 * span)
        interior_lo = self.min_ts_ns + margin
        interior_hi = self.max_ts_ns - margin

        runs: list[tuple[int, int]] = []
        run_start: int | None = None
        for idx, sample in enumerate(self.samples):
            val = sample.values.get(primary)
            if first_act is not None and last_act is not None:
                in_interior = first_act <= idx <= last_act
            else:
                in_interior = sample.end_ns > interior_lo and sample.start_ns < interior_hi
            is_dip = in_interior and val is not None and val < dip_threshold_pct
            if is_dip:
                if run_start is not None:
                    gap_ns = sample.start_ns - self.samples[idx - 1].end_ns
                    if gap_ns > max_gap_ns:
                        runs.append((run_start, idx))
                        run_start = idx
                else:
                    run_start = idx
            elif run_start is not None:
                runs.append((run_start, idx))
                run_start = None
        if run_start is not None:
            runs.append((run_start, len(self.samples)))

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
