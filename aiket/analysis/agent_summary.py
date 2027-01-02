"""Compact ~1.5-2.5 KB Agent diagnostic summary (`aiket show --agent`)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import cast

from .async_trace import summarize_async_tracks
from .decode import collect_trace, summarize_captures
from .fidelity import suggested_capacity
from .findings import summarize_findings
from .pm import fit_pm_clock, metric_alias, sample_windows
from ..placement.inspect import inspect_target
from ..timeline.capture import Capture, captures_from_dir
from ..timeline.trace_format import int_field, is_array


_COMPACT_HW_KEYS = (
    'tensor_active_pct', 'l2_throughput_pct', 'dram_throughput_pct', 'stall_long_scoreboard_pct',
)


def _duration_us(tail: Mapping[str, object], key: str) -> float | None:
    return round(int_field(tail, key) / 1000.0, 2) if tail.get(key) is not None else None


def _compact_metrics_map(raw_metrics: Mapping[str, object], *, phase: bool = False) -> dict[str, object]:
    compact = {k: raw_metrics[k] for k in _COMPACT_HW_KEYS if k in raw_metrics}
    for nvl_k in ('nvlink_tx_bps', 'nvlink_rx_bps'):
        val = raw_metrics.get(nvl_k, 0)
        # Phase means are numeric by contract. Other metric maps may contain labels.
        if (phase or isinstance(val, (int, float))) and cast(float, val) > 0:
            compact[nvl_k] = val
    if not compact:
        compact = {k: raw_metrics[k] for k in list(raw_metrics)[:4 if phase else 6]}
    return compact


def _lookup_caller_loc(sass: Mapping[str, object], pc: int) -> tuple[str, int] | None:
    files = sass.get('files')
    caller_lines = sass.get('caller_lines')
    if not is_array(files) or not isinstance(caller_lines, Mapping):
        return None
    loc = caller_lines.get(pc) or caller_lines.get(str(pc))
    if is_array(loc) and len(loc) == 2:
        c_idx, c_line = int(cast(int, loc[0])), int(cast(int, loc[1]))
        if 0 <= c_idx < len(files):
            return str(files[c_idx]), c_line
    return None


def _read_source_snippet(file_path: str, line_no: int, radius: int = 1) -> list[str] | None:
    path = Path(file_path)
    if not path.is_file() or line_no <= 0:
        return None
    try:
        lines = path.read_text(errors='replace').splitlines()
    except OSError:
        return None
    lo = max(1, line_no - radius)
    hi = min(len(lines), line_no + radius)
    if lo > hi:
        return None
    out: list[str] = []
    for idx in range(lo, hi + 1):
        text = lines[idx - 1].rstrip()
        if len(text) > 72:
            text = text[:71] + '…'
        out.append(f'{">" if idx == line_no else " "} {idx:4d}: {text}')
    return out


def _sass_context(sass: Mapping[str, object], pc: int, radius: int = 1) -> list[str]:
    raw_insns = sass.get('instructions')
    if not isinstance(raw_insns, Mapping):
        return []
    by_pc = {int(k): str(v) for k, v in raw_insns.items()}
    if pc not in by_pc:
        return []
    pcs = sorted(by_pc)
    pos = pcs.index(pc)
    lo = max(0, pos - radius)
    hi = min(len(pcs), pos + radius + 1)
    return [f'{">" if pcs[i] == pc else " "} {pcs[i]:#06x}: {by_pc[pcs[i]]}' for i in range(lo, hi)]


def _short_callsite(loc: str) -> str:
    if len(loc) <= 60:
        return loc
    path_part, sep, line_part = loc.rpartition(':')
    if sep and line_part.isdigit():
        return f'{Path(path_part).name}:{line_part}'
    return Path(loc).name


def _site_context(report: Mapping[str, object], phase_name: str) -> dict[str, object] | None:
    sites = report.get('sites')
    if not is_array(sites):
        return None
    target: Mapping[str, object] | None = None
    for entry in sites:
        if not isinstance(entry, Mapping) or entry.get('name') != phase_name:
            continue
        if entry.get('phase') in ('start', 'push'):
            target = entry
            break
        if target is None:
            target = entry
    if target is None:
        return None
    pc = target.get('original_pc')
    if not isinstance(pc, int):
        return None
    sass = report.get('sass')
    file_path: str | None = None
    line_no: int | None = None
    if isinstance(sass, Mapping):
        files = sass.get('files')
        file_lines = sass.get('file_lines')
        if isinstance(files, Sequence) and isinstance(file_lines, Mapping):
            loc = file_lines.get(pc) or file_lines.get(str(pc))
            if isinstance(loc, Sequence) and len(loc) == 2:
                f_idx, ln = int(loc[0]), int(loc[1])
                if 0 <= f_idx < len(files):
                    file_path, line_no = str(files[f_idx]), ln
    if file_path is None:
        src_res = target.get('source_resolution')
        if isinstance(src_res, Mapping) and isinstance(src_res.get('file'), str) and isinstance(src_res.get('line'), int):
            file_path, line_no = str(src_res['file']), int(src_res['line'])
    callsite: str | None = None
    auto_res = target.get('auto_resolution')
    hint = auto_res.get('source_hint') if isinstance(auto_res, Mapping) else None
    leaf_loc = f'{file_path}:{line_no}' if (file_path is not None and line_no is not None) else None
    if isinstance(hint, str) and hint and hint != leaf_loc:
        callsite = _short_callsite(hint)
    elif isinstance(sass, Mapping):
        caller = _lookup_caller_loc(sass, pc)
        if caller is not None and f'{caller[0]}:{caller[1]}' != leaf_loc:
            callsite = _short_callsite(f'{caller[0]}:{caller[1]}')
    if file_path is not None and line_no is not None:
        snippet = _read_source_snippet(file_path, line_no)
        out: dict[str, object] = dict(file=Path(file_path).name, line=line_no, pc=hex(pc))
        if callsite is not None:
            out['callsite'] = callsite
        if snippet is not None:
            out['snippet'] = snippet
        return out
    if isinstance(sass, Mapping):
        lines_map = sass.get('lines')
        short_loc = (lines_map.get(pc) or lines_map.get(str(pc))) if isinstance(lines_map, Mapping) else None
        sass_lines = _sass_context(sass, pc)
        out = dict(pc=hex(pc))
        if short_loc:
            out['lineinfo'] = str(short_loc)
        if callsite is not None:
            out['callsite'] = callsite
        if sass_lines:
            out['sass'] = sass_lines
        return out
    return dict(pc=hex(pc))


def _findings_brief(findings: Mapping[str, object], top: int) -> dict[str, object]:
    """The ranked places to look first, in the ASCII units of this brief. A kind that was checked needs no action."""
    items = [dict(kind=item['kind'], excess_us=round(cast(int, item['excess_ns']) / 1000, 2),
                  range_us=[round(ns / 1000, 2) for ns in cast(Sequence[int], item['range'])],
                  grade=item['grade'], detail=cast(str, item['detail']).replace('µs', 'us'),
                  **({} if item['exit_lag_ns'] is None else
                     {'cta_exit_vs_median_us': round(cast(int, item['exit_lag_ns']) / 1000, 2)}))
             for item in cast(Sequence[Mapping[str, object]], findings['items'])[:top]]
    skipped = cast(Sequence[Mapping[str, object]], findings['skipped'])
    return dict(items=items, unchecked={entry['kind']: entry['reason'] for entry in skipped if not entry['checked']})


def select_target_capture(captures: Sequence[Capture], rank: int | None = None,
                          merged: Mapping[str, object] | None = None) -> tuple[int, Capture]:
    """Select an explicit rank or default to the slowest rank in a multi-GPU capture."""
    if len(captures) == 1:
        if rank is not None:
            rec_rank = captures[0].launch.get('rank')
            if isinstance(rec_rank, int) and rec_rank != rank:
                raise ValueError(f'Rank {rank} not found (capture has rank {rec_rank})')
            if rec_rank is None and rank != 0:
                raise ValueError(f'Rank {rank} not found among 1 capture')
        return 0, captures[0]
    if rank is not None:
        has_rank_meta = any(isinstance(cap.launch.get('rank'), int) for cap in captures)
        if has_rank_meta:
            for idx, cap in enumerate(captures):
                if cap.launch.get('rank') == rank:
                    return idx, cap
            known = [cap.launch.get('rank') for cap in captures]
            raise ValueError(f'Rank {rank} not found among recorded ranks {known}')
        if 0 <= rank < len(captures):
            return rank, captures[rank]
        raise ValueError(f'Rank {rank} not found among {len(captures)} captures')
    if merged is None or not isinstance(merged.get('ranks'), list):
        merged = summarize_captures(captures)
    ranks = cast(list[Mapping[str, object]], merged['ranks'])
    slowest_idx = max(range(len(ranks)), key=lambda i: int_field(ranks[i], 'kernel_span_ns'))
    return slowest_idx, captures[slowest_idx]


def _resolve_pcsamp_path(
    trace_path: Path, *, expected_rank: int | None = None, expected_device: int | None = None,
    is_multi_rank: bool = False,
) -> Path | None:
    pcsamp_path = trace_path / 'pcsamp.json'
    if is_multi_rank:
        ranks_dir = trace_path / 'ranks'
        rank_matches: list[Path] = []
        if expected_rank is not None:
            rank_matches = sorted(ranks_dir.glob(f'pcsamp_r{expected_rank}_*.json'))
        elif expected_device is not None:
            rank_matches = sorted(ranks_dir.glob(f'pcsamp_ru_d{expected_device}_*.json'))
            if not rank_matches:
                rank_matches = sorted(ranks_dir.glob(f'pcsamp_*_d{expected_device}_*.json'))
        if rank_matches:
            pcsamp_path = rank_matches[0]
    return pcsamp_path if pcsamp_path.is_file() else None


def _launch_identity(capture: Capture) -> tuple[int | None, int | None]:
    rank, device = capture.launch.get('rank'), capture.launch.get('device')
    return rank if isinstance(rank, int) else None, device if isinstance(device, int) else None


def capture_pc_stalls(
    folder: Path, capture: Capture, kernel: str | None, *, top: int, multi_rank: bool,
) -> dict[str, object] | None:
    """Match the PC samples to this launch, including device-only rank metadata."""
    rank, device = _launch_identity(capture)
    return summarize_pc_stalls(folder, capture.report, top=top, expected_kernel=kernel,
                               expected_rank=rank, expected_device=device, is_multi_rank=multi_rank)


def summarize_pc_stalls(
    trace_path: Path, report: Mapping[str, object], *, top: int = 5,
    expected_kernel: str | None = None, expected_rank: int | None = None,
    expected_device: int | None = None, is_multi_rank: bool = False,
) -> dict[str, object] | None:
    pcsamp_path = _resolve_pcsamp_path(
        trace_path, expected_rank=expected_rank, expected_device=expected_device, is_multi_rank=is_multi_rank,
    )
    if pcsamp_path is None:
        return None
    try:
        raw = json.loads(pcsamp_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, Mapping):
        return None
    recorded_kernel = raw.get('kernel')
    if expected_kernel and isinstance(recorded_kernel, str) and recorded_kernel and recorded_kernel != expected_kernel:
        return None
    if is_multi_rank:
        key, expected = ('rank', expected_rank) if expected_rank is not None else ('device', expected_device)
        recorded = raw.get(key)
        if not isinstance(recorded, int) or recorded != expected:
            return None
    pcs = raw.get('pcs')
    if not is_array(pcs):
        return None
    stalled_total = int_field(raw, 'stalled_samples')
    top_pcs = _stalled_pcs(report, pcs, stalled_total, top, compact=True)
    pc_out: dict[str, object] = dict(stalled_samples=stalled_total, top_pcs=top_pcs)
    dropped = int_field(raw, 'dropped_samples')
    if dropped > 0:
        pc_out['dropped_samples'] = dropped
    return pc_out


def _stalled_pcs(report: Mapping[str, object], pcs: Sequence[object], stalled_total: int, limit: int,
                 *, compact: bool) -> list[dict[str, object]]:
    sass = report.get('sass')
    table = sass if isinstance(sass, Mapping) else {}
    insns = table.get('instructions')
    lines_map = table.get('lines')
    insns = insns if isinstance(insns, Mapping) else {}
    lines_map = lines_map if isinstance(lines_map, Mapping) else {}
    has_callers = isinstance(table.get('caller_lines'), Mapping)
    top_pcs: list[dict[str, object]] = []
    for entry in pcs:
        if not isinstance(entry, Mapping):
            continue
        stalled = int(entry.get('stalled_samples', 0))
        if stalled <= 0:
            continue
        pc = int(entry.get('pc', 0))
        item: dict[str, object] = dict(pc=hex(pc))
        if not compact:
            item['stalled_samples'] = stalled
            item['total_samples'] = int(entry.get('total_samples', stalled))
        item['stall_pct'] = round(100.0 * stalled / stalled_total, 2) if stalled_total > 0 else 0.0
        item['reason'] = str(entry.get('dominant_reason', 'unknown')).removeprefix('smsp__pcsamp_warps_issue_stalled_')
        sass_text = insns.get(pc) or insns.get(str(pc))
        if isinstance(sass_text, str) and sass_text:
            item['sass'] = sass_text[:28].rstrip() if compact and len(sass_text) > 28 else sass_text
        line_text = lines_map.get(pc) or lines_map.get(str(pc))
        if isinstance(line_text, str) and line_text:
            item['line'] = line_text
        if has_callers and (caller := _lookup_caller_loc(table, pc)) is not None:
            basename = Path(caller[0]).name
            leaf_base = line_text.partition(':')[0] if isinstance(line_text, str) else ''
            if basename != leaf_base:
                item['caller'] = f'{basename}:{caller[1]}'
        top_pcs.append(item)
        if len(top_pcs) >= limit:
            break
    return top_pcs


def _phase_values(stats: Mapping[str, int]) -> tuple[int, int, int]:
    count = int(stats.get('count', 0))
    p50 = int(stats.get('p50_ns', stats.get('median_ns', 0)))
    return int(stats.get('total_ns', count * p50)), p50, count


def _ranked_phases(summary: Mapping[str, object]) -> list[tuple[str, Mapping[str, int]]]:
    """Rank by total and median only, keeping capture order on ties."""
    phases = cast(Mapping[str, Mapping[str, int]], summary.get('phase_stats', {}))
    return sorted(phases.items(), key=lambda row: _phase_values(row[1])[:2], reverse=True)


def build_agent_summary(trace_path: Path, *, rank: int | None = None, top: int = 5) -> dict[str, object]:
    """Build a compact ~2-4 KB optimization brief for a Coding Agent."""
    merged, focus_idx, focus_capture, focus_summary = _load_focus(trace_path, rank=rank, query='--agent')

    # If the saved summary predates bubble_stats/warp_roles or PM was added after, recompute cleanly from raw trace.
    hw_saved = focus_summary.get('hardware_utilization')
    pm_needs_sol = isinstance(hw_saved, Mapping) and hw_saved.get('alignment') == 'anchored' and 'hw_sol' not in hw_saved
    if ('bubble_stats' not in focus_summary or 'warp_roles' not in focus_summary
            or (focus_capture.pm_path is not None and ('hardware_utilization' not in focus_summary or pm_needs_sol))):
        with focus_capture.scan() as scan:
            focus_summary = collect_trace(scan, launch_meta=focus_capture.launch, pm_data=focus_capture.load_pm())

    fidelity = cast(Mapping[str, object], focus_summary.get('fidelity', {}))
    clock = cast(Mapping[str, object], focus_summary.get('clock_summary', {}))
    tail = cast(Mapping[str, object], focus_summary.get('launch_tail', {}))
    hw = cast(Mapping[str, object] | None, focus_summary.get('hardware_utilization'))
    phase_hw = cast(Mapping[str, Mapping[str, float]], hw.get('phase_hardware', {})) if isinstance(hw, Mapping) else {}

    ranked_phases = _ranked_phases(focus_summary)
    top_bottlenecks: list[dict[str, object]] = []
    bn_limit = min(top, 2 if merged is not None else 3)
    for idx, (name, stats) in enumerate(ranked_phases[:bn_limit]):
        total, p50, count = _phase_values(stats)
        entry: dict[str, object] = dict(
            phase=name, count=count, total_ms=round(total / 1_000_000.0, 3), p50_ns=p50,
            p50_cycles=int(stats.get('p50_cycles', stats.get('median_sm_cycles', 0))),
        )
        if idx == 0:
            entry['p95_ns'] = int(stats.get('p95_ns', 0))
            entry['max_ns'] = int(stats.get('max_ns', 0))
        if idx < 2:
            if name in phase_hw:
                entry['hardware_mean'] = _compact_metrics_map(phase_hw[name], phase=True)
            ctx = _site_context(focus_capture.report, name)
            if ctx is not None:
                entry['context'] = ctx
        top_bottlenecks.append(entry)

    out: dict[str, object] = dict(
        version=1,
        kernel=focus_summary.get('kernel'),
        grid=focus_summary.get('grid'),
        block=focus_summary.get('block'),
        kernel_span_us=_duration_us(tail, 'kernel_span_ns'),
        drain_tail_us=_duration_us(tail, 'drain_tail_ns'),
        effective_sm_clock_mhz=focus_summary.get('effective_sm_clock_mhz'),
        clock_drift_pct=round(float(cast(float, clock['drift_pct'])), 2) if isinstance(clock.get('drift_pct'), (int, float)) else None,
        anchored_sms=focus_summary.get('anchored_sms'),
        gpr_delta=fidelity.get('register_delta'),
        fidelity_status=fidelity.get('status'),
        issues=fidelity.get('issues', []),
    )
    cap_hint = suggested_capacity(focus_summary)
    if cap_hint is not None:
        out['suggested_capacity'] = cap_hint
    if focus_summary.get('overflow_warps') or focus_summary.get('ring_wrapped_warps'):
        out['overflow_guidance'] = (
            'Slab overflowed; use --record-mode reg-sum (O(1) totals) '
            'or --overflow-mode ring (tail).'
        )

    findings = cast(Mapping[str, object] | None, focus_summary.get('findings'))
    # A saved summary can outlive its raw trace.
    if findings is None and focus_capture.path.is_file():
        with focus_capture.scan() as scan:
            findings = summarize_findings(scan)
    if findings is not None:
        out['findings'] = _findings_brief(findings, min(top, 2))

    dev_info: dict[str, object] = {}
    device = focus_capture.launch.get('device_name')
    sms = focus_capture.launch.get('sm_count')
    bandwidth = focus_capture.launch.get('hw_peak_bw_gbs')
    if isinstance(device, str) and device:
        dev_info['name'] = device
    if isinstance(sms, int) and sms > 0:
        dev_info['sm_count'] = sms
    if isinstance(bandwidth, (int, float)) and bandwidth > 0:
        dev_info['hw_peak_bw_gbs'] = round(float(bandwidth), 1)
    if dev_info:
        out['device'] = dev_info

    rec_mode = focus_summary.get('record_mode')
    if isinstance(rec_mode, str) and rec_mode != 'timeline':
        out['record_mode'] = rec_mode

    if merged is not None:
        ranks = cast(list[Mapping[str, object]], merged['ranks'])
        combined = cast(Mapping[str, Mapping[str, object]], merged.get('combined_phase_stats', {}))
        ratios = [float(cast(float, p['straggler_ratio'])) for p in combined.values()
                  if isinstance(p.get('straggler_ratio'), (int, float))]
        per_rank_brief: list[dict[str, object]] = []
        for i, r in enumerate(ranks):
            r_fid = cast(Mapping[str, object], r.get('fidelity', {}))
            rb: dict[str, object] = dict(
                rank=r.get('label', f'rank{i}'),
                span_us=round(int_field(r, 'kernel_span_ns') / 1000.0, 2),
            )
            if r_fid.get('status') not in (None, 'ok', 'healthy'):
                rb['fidelity'] = r_fid.get('status')
            if r.get('overflow_warps'):
                rb['ovf'] = r['overflow_warps']
            r_hw = r.get('hardware_utilization')
            if isinstance(r_hw, Mapping):
                r_sol = r_hw.get('hw_sol')
                r_steady = r_sol.get('steady_means') if isinstance(r_sol, Mapping) else None
                r_metrics = cast(Mapping[str, Mapping[str, object]], r_hw.get('metrics', {}))
                if isinstance(r_steady, Mapping) and r_steady:
                    if 'dram_throughput_pct' in r_steady:
                        rb['dram_pct'] = r_steady['dram_throughput_pct']
                elif r_metrics and 'dram_throughput_pct' in r_metrics:
                    rb['dram_pct'] = r_metrics['dram_throughput_pct'].get('mean')
            per_rank_brief.append(rb)
        out['multi_gpu'] = dict(
            align_resolved=merged.get('align_resolved'),
            focus_rank=ranks[focus_idx].get('label', f'rank{focus_idx}'),
            ranks=per_rank_brief,
            max_straggler_ratio=round(max(ratios), 3) if ratios else None,
        )

    if isinstance(hw, Mapping):
        metrics = cast(Mapping[str, Mapping[str, object]], hw.get('metrics', {}))
        raw_dips = cast(Sequence[Mapping[str, object]], hw.get('dips', ()))[:1]
        compact_dips: list[dict[str, object]] = []
        for dip in raw_dips:
            item = {k: v for k, v in dip.items() if k != 'duration_us'}
            if isinstance(item.get('metrics'), Mapping):
                item['metrics'] = _compact_metrics_map(cast(Mapping[str, object], item['metrics']))
            phases = item.get('top_active_phases')
            if is_array(phases):
                item['top_active_phases'] = list(phases[:2])
            compact_dips.append(item)
        if len(metrics) > 8:
            compact_metrics: dict[str, object] = {
                k: metrics[k]['mean'] for k in ('sm_active_pct', *_COMPACT_HW_KEYS, 'nvlink_tx_bps', 'nvlink_rx_bps')
                if k in metrics and (not k.startswith('nvlink_') or float(cast(float, metrics[k].get('mean') or 0)) > 0)
            }
        else:
            compact_metrics = {
                alias: dict(mean=m['mean'], p10=m['p10'], p95=m['p95'])
                for alias, m in metrics.items()
            }
        hw_brief: dict[str, object] = dict(
            interval_ns=hw.get('requested_interval_ns'),
            samples=hw.get('samples_in_window'),
            alignment=hw.get('alignment'),
            anchor_uncertainty_ns=hw.get('anchor_uncertainty_ns'),
            metrics=compact_metrics,
            primary_metric=hw.get('primary_metric'),
        )
        raw_sol = hw.get('hw_sol')
        if isinstance(raw_sol, Mapping):
            compact_sol = {k: v for k, v in raw_sol.items() if k != 'active_threshold_pct'}
            if isinstance(raw_sol.get('steady_means'), Mapping):
                compact_sol['steady_means'] = _compact_metrics_map(cast(Mapping[str, object], raw_sol['steady_means']))
            hw_brief['hw_sol'] = compact_sol
        hw_brief['dips'] = compact_dips
        out['hardware_utilization'] = hw_brief

    pc_stalls = capture_pc_stalls(
        trace_path, focus_capture, cast(str | None, focus_summary.get('kernel')),
        top=min(top, 3), multi_rank=merged is not None,
    )
    if pc_stalls is not None:
        out['pc_stalls'] = pc_stalls

    warp_roles = focus_summary.get('warp_roles')
    if is_array(warp_roles) and warp_roles:
        role_rows = [r for r in warp_roles if isinstance(r, Mapping)]
        if len(role_rows) > 6:
            role_rows = sorted(
                role_rows,
                key=lambda r: (int_field(r, 'warp_count'), float(cast(float, r.get('median_span_us', 0.0)))),
                reverse=True,
            )[:6]
        out['warp_roles'] = [
            {k: v for k, v in r.items() if k != 'median_span_us'}
            for r in role_rows
        ]

    out['top_bottlenecks'] = top_bottlenecks

    reg_summary = focus_summary.get('reg_summary')
    if isinstance(reg_summary, Mapping) and reg_summary:
        out['reg_summary'] = dict(reg_summary)

    async_info = focus_summary.get('async_summary')
    if not isinstance(async_info, Mapping) and 'async_bindings' in focus_capture.report:
        with focus_capture.scan() as scan:
            async_info = summarize_async_tracks(scan)
    if isinstance(async_info, Mapping):
        out['async_in_flight'] = async_info

    bubbles = focus_summary.get('bubble_stats')
    if isinstance(bubbles, Mapping):
        bubble_out: dict[str, object] = dict(
            warps_with_ranges=bubbles.get('warps_with_ranges'),
            bubble_ratio_pct=bubbles.get('bubble_ratio_pct'),
            top_gaps=cast(Sequence[object], bubbles.get('top_gaps', ()))[:1],
        )
        trunc_w = bubbles.get('truncated_warps')
        if isinstance(trunc_w, int) and trunc_w > 0:
            bubble_out['truncated_warps'] = trunc_w
            bubble_out['scope'] = bubbles.get('scope', 'recorded_window_only')
        raw_ratio = bubbles.get('bubble_ratio_pct')
        if (isinstance(raw_ratio, (int, float)) and raw_ratio >= 20.0
                and isinstance(focus_capture.report.get('sass'), Mapping)):
            try:
                focus_rank, focus_device = _launch_identity(focus_capture)
                rank_pcsamp = _resolve_pcsamp_path(trace_path, expected_rank=focus_rank,
                                                  expected_device=focus_device, is_multi_rank=merged is not None)
                insp = inspect_target(trace_path, uncovered_only=True, top=2, pcsamp_path=rank_pcsamp)
                blks = cast(Sequence[Mapping[str, object]], insp.get('blocks', ()))
                if blks:
                    hints: list[dict[str, object]] = []
                    for b in blks:
                        if b.get('short_file') == '<sass>' and int_field(b, 'start_line') == 0:
                            span = cast(Sequence[str], b.get('pc_span', ('0x0', '0x0')))
                            loc_str = f'{span[0]}-{span[1]}'
                        else:
                            loc_str = f"{b['short_file']}:{b['start_line']}-{b['end_line']}"
                        hints.append(dict(
                            loc=loc_str,
                            kind=b['dominant_kind'],
                            flag=b['suggested_flag'],
                        ))
                    bubble_out['uncovered_source_hints'] = hints
            except (OSError, ValueError):
                pass
        out['bubbles'] = bubble_out

    return out


def format_agent_summary(summary: Mapping[str, object]) -> str:
    """Format an agent brief as compact, 1-line-per-section valid JSON."""
    if not summary:
        return '{}'
    lines = [f'  {json.dumps(k)}:{json.dumps(v, separators=(",", ":"))}' for k, v in summary.items()]
    return '{\n' + ',\n'.join(lines) + '\n}'


def _load_focus(
    trace_path: Path, *, rank: int | None, query: str = 'Post-mortem query',
) -> tuple[dict[str, object] | None, int, Capture, dict[str, object]]:
    if not trace_path.is_dir():
        raise ValueError(f'{query} requires a capture directory')
    captures = captures_from_dir(trace_path)
    saved_path = trace_path / 'summary.json'
    saved: dict[str, object] | None = json.loads(saved_path.read_text()) if saved_path.is_file() else None
    merged = saved if saved is not None and saved.get('kind') == 'merged_multi_gpu_trace' else None
    if len(captures) > 1:
        if merged is None:
            merged = summarize_captures(captures)
        index, capture = select_target_capture(captures, rank=rank, merged=merged)
        return merged, index, capture, cast(list[dict[str, object]], merged['ranks'])[index]

    capture = captures[0]
    if saved is None or merged is not None:
        with capture.scan() as scan:
            saved = collect_trace(scan, launch_meta=capture.launch, pm_data=capture.load_pm())
    return None, 0, capture, saved


def _query_result(capture: Capture, kernel: object, **fields: object) -> dict[str, object]:
    return dict(version=1, kernel=kernel, rank=capture.launch.get('rank'),
                device=capture.launch.get('device'), **fields)


def build_stalls_query(trace_path: Path, *, rank: int | None = None, top: int = 15) -> dict[str, object]:
    """Aggregate pcsamp.json stall-reason histogram and Top-N stalled PCs with SASS/source context."""
    merged, _, focus_capture, focus_summary = _load_focus(trace_path, rank=rank)
    focus_rank, focus_device = _launch_identity(focus_capture)
    pcsamp_path = _resolve_pcsamp_path(trace_path, expected_rank=focus_rank,
                                      expected_device=focus_device, is_multi_rank=merged is not None)
    if pcsamp_path is None:
        raise ValueError(f'No pcsamp.json found in {trace_path} (run trace with --pcsamp first)')
    raw = json.loads(pcsamp_path.read_text())
    if not isinstance(raw, Mapping):
        raise ValueError(f'Invalid pcsamp.json payload in {pcsamp_path}')
    pcs = raw.get('pcs')
    if not is_array(pcs):
        raise ValueError(f'Missing pcs array in {pcsamp_path}')
    total_samples = int_field(raw, 'total_samples')
    stalled_total = int_field(raw, 'stalled_samples')
    dropped_samples = int_field(raw, 'dropped_samples')
    reason_totals: dict[str, int] = {}
    for entry in pcs:
        if not isinstance(entry, Mapping):
            continue
        reasons = entry.get('reasons')
        if not isinstance(reasons, Mapping):
            continue
        for reason_name, count in reasons.items():
            if isinstance(count, int) and count > 0:
                short = str(reason_name).removeprefix('smsp__pcsamp_warps_issue_stalled_')
                reason_totals[short] = reason_totals.get(short, 0) + count
    histogram = [
        dict(
            reason=name,
            samples=cnt,
            pct_of_stalled=round(100.0 * cnt / stalled_total, 2) if stalled_total > 0 else 0.0,
        )
        for name, cnt in sorted(reason_totals.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    limit = top if top > 0 else len(pcs)
    return _query_result(
        focus_capture, raw.get('kernel') or focus_summary.get('kernel'),
        total_samples=total_samples,
        stalled_samples=stalled_total,
        dropped_samples=dropped_samples,
        sampling_period_cycles=raw.get('sampling_period_cycles'),
        collection_mode=raw.get('collection_mode'),
        reason_histogram=histogram,
        top_pcs=_stalled_pcs(focus_capture.report, pcs, stalled_total, limit, compact=False),
    )


def format_stalls_query(data: Mapping[str, object]) -> str:
    lines = [
        f"PC Stalls: {data.get('kernel')} (stalled={data.get('stalled_samples')} / total={data.get('total_samples')}, "
        f"dropped={data.get('dropped_samples')}, period={data.get('sampling_period_cycles')} cycles)",
        'Reason Histogram:',
    ]
    for row in cast(Sequence[Mapping[str, object]], data.get('reason_histogram', ())):
        lines.append(f"  {str(row['reason']):<28} {int(cast(int, row['samples'])):>8}  {float(cast(float, row['pct_of_stalled'])):>6.2f}%")
    top_pcs = cast(Sequence[Mapping[str, object]], data.get('top_pcs', ()))
    lines.append(f"\nTop {len(top_pcs)} Stalled PCs:")
    lines.append(f"{'PC':<10} {'Stalled':>8} {'Share':>7} {'Reason':<22} {'Location':<28} SASS")
    lines.append('-' * 108)
    for row in top_pcs:
        loc = str(row.get('line', '-'))
        if 'caller' in row:
            loc = f"{loc} <- {row['caller']}"
        if len(loc) > 27:
            loc = loc[:24] + '...'
        lines.append(
            f"{str(row['pc']):<10} {int(cast(int, row['stalled_samples'])):>8} "
            f"{float(cast(float, row['stall_pct'])):>6.2f}% {str(row['reason']):<22} {loc:<28} {str(row.get('sass', ''))}"
        )
    return '\n'.join(lines)


def build_phases_query(trace_path: Path, *, rank: int | None = None, top: int = 0) -> dict[str, object]:
    """Return full phase_stats table sorted by total_ns descending."""
    _, _, focus_capture, focus_summary = _load_focus(trace_path, rank=rank)
    ranked = _ranked_phases(focus_summary)
    selected = ranked[:top] if top > 0 else ranked
    rows = []
    for name, stats in selected:
        total, p50, count = _phase_values(stats)
        rows.append(dict(
            phase=name, count=count, total_ns=total, total_ms=round(total / 1_000_000.0, 4),
            p50_ns=p50, p95_ns=int(stats.get('p95_ns', 0)), max_ns=int(stats.get('max_ns', 0)),
            p50_cycles=int(stats.get('p50_cycles', stats.get('median_sm_cycles', 0))),
            min_ns=int(stats.get('min_ns', 0)),
        ))
    return _query_result(
        focus_capture, focus_summary.get('kernel'),
        total_phases=len(ranked),
        phases=rows,
    )


def format_phases_query(data: Mapping[str, object]) -> str:
    rows = cast(Sequence[Mapping[str, object]], data.get('phases', ()))
    lines = [
        f"Phases: {data.get('kernel')} ({len(rows)} / {data.get('total_phases')})",
        f"{'Phase':<28} {'Count':>8} {'Total ms':>10} {'p50 ns':>10} {'p95 ns':>10} {'max ns':>10} {'p50 cyc':>9}",
        '-' * 92,
    ]
    for r in rows:
        lines.append(
            f"{str(r['phase']):<28} {int(cast(int, r['count'])):>8} {float(cast(float, r['total_ms'])):>10.4f} "
            f"{int(cast(int, r['p50_ns'])):>10} {int(cast(int, r['p95_ns'])):>10} "
            f"{int(cast(int, r['max_ns'])):>10} {int(cast(int, r['p50_cycles'])):>9}"
        )
    return '\n'.join(lines)


def build_tail_query(trace_path: Path, *, rank: int | None = None, top: int = 10) -> dict[str, object]:
    """Return full launch_tail, work_groups tail/last_exit_ctas, and straggler info."""
    _, _, focus_capture, focus_summary = _load_focus(trace_path, rank=rank)
    tail = cast(Mapping[str, object], focus_summary.get('launch_tail', {}))
    groups = focus_summary.get('work_groups')
    tail_ctas = cast(Sequence[object], tail.get('tail_ctas', ()))
    limit = top if top > 0 else len(tail_ctas)
    out_tail = dict(tail)
    out_tail['tail_ctas'] = list(tail_ctas[:limit])
    out_groups: dict[str, object] | None = None
    if isinstance(groups, Mapping):
        out_groups = dict(groups)
        for key in ('tail', 'last_exit_ctas'):
            raw_list = out_groups.get(key)
            if is_array(raw_list):
                out_groups[key] = list(raw_list[:limit])
    return _query_result(
        focus_capture, focus_summary.get('kernel'),
        grid=focus_summary.get('grid'),
        block=focus_summary.get('block'),
        launch_tail=out_tail,
        work_groups=out_groups,
    )


def format_tail_query(data: Mapping[str, object]) -> str:
    tail = cast(Mapping[str, object], data.get('launch_tail', {}))
    span_us = _duration_us(tail, 'kernel_span_ns')
    drain_us = _duration_us(tail, 'drain_tail_ns')
    lines = [
        f"Launch Tail: {data.get('kernel')} span={span_us} us, drain_tail={drain_us} us, "
        f"observed_ctas={tail.get('observed_ctas')}/{tail.get('expected_ctas')}, exit_ctas={tail.get('exit_ctas')}",
    ]
    gap = tail.get('largest_exit_gap')
    if isinstance(gap, Mapping):
        lines.append(f"Largest exit gap: {json.dumps(gap)}")
    tail_ctas = cast(Sequence[Mapping[str, object]], tail.get('tail_ctas', ()))
    if tail_ctas:
        lines.append(f"\nTail CTAs ({len(tail_ctas)}):")
        lines.extend(f"  {json.dumps(row)}" for row in tail_ctas)
    groups = data.get('work_groups')
    if isinstance(groups, Mapping):
        lines.append(f"\nWork Groups Coverage: {json.dumps(groups.get('coverage'))}")
        last_exits = cast(Sequence[Mapping[str, object]], groups.get('last_exit_ctas', ()))
        if last_exits:
            lines.append('Last Exit CTAs:')
            lines.extend(f"  {json.dumps(row)}" for row in last_exits)
    return '\n'.join(lines)


def build_pm_window_query(
    trace_path: Path, window_spec: str, *, rank: int | None = None,
) -> dict[str, object]:
    """Slice aligned pm.json samples over START_US:END_US relative to kernel start, or 'tail'."""
    _, _, focus_capture, focus_summary = _load_focus(trace_path, rank=rank)
    pm_data = focus_capture.load_pm()
    if pm_data is None:
        raise ValueError(f'No pm.json found for {trace_path} (run trace with --pm first)')
    tail = cast(Mapping[str, object], focus_summary.get('launch_tail', {}))
    span_ns = int_field(tail, 'kernel_span_ns')
    clock = fit_pm_clock(pm_data)
    raw_samples = sample_windows(pm_data, clock, 0, 1 << 62)
    if not raw_samples:
        raise ValueError('No valid PM samples in pm.json')
    hw = focus_summary.get('hardware_utilization')
    window = hw.get('window_ns') if isinstance(hw, Mapping) else None
    if isinstance(window, Sequence) and len(window) == 2:
        win_start_ns, win_end_ns = int(window[0]), int(window[1])
    else:
        # Derive active envelope from PM samples themselves when summary lacks exact window_ns.
        win_start_ns = raw_samples[0].start_ns
        win_end_ns = raw_samples[-1].end_ns
        if span_ns > 0 and clock is not None:
            for s in raw_samples:
                vals = {metric_alias(k): v for k, v in s.values.items()}
                if vals.get('sm_active_pct', 0.0) >= 5.0 or vals.get('tensor_active_pct', 0.0) >= 5.0:
                    win_start_ns = s.start_ns
                    win_end_ns = s.start_ns + span_ns
                    break
    if window_spec == 'tail':
        total_us = (win_end_ns - win_start_ns) / 1000.0
        drain_ns = int_field(tail, 'drain_tail_ns') if tail.get('drain_tail_ns') is not None else 0
        tail_dur_us = max(20.0, (drain_ns / 1000.0) if drain_ns > 0 else total_us * 0.15)
        start_us = max(0.0, total_us - tail_dur_us)
        end_us = total_us
    else:
        parts = window_spec.split(':')
        if len(parts) != 2:
            raise ValueError(f'Expected START_US:END_US or tail, got {window_spec!r}')
        try:
            start_us, end_us = float(parts[0]), float(parts[1])
        except ValueError as error:
            raise ValueError(f'Expected numeric START_US:END_US, got {window_spec!r}') from error
        if end_us <= start_us or start_us < 0:
            raise ValueError(f'Invalid PM window {window_spec!r}: require 0 <= START_US < END_US')
    q_lo = win_start_ns + round(start_us * 1000.0)
    q_hi = win_start_ns + round(end_us * 1000.0)
    matched = (s for s in raw_samples if s.end_ns > q_lo and s.start_ns < q_hi)
    rows: list[dict[str, object]] = []
    metric_sums: dict[str, float] = {}
    metric_counts: dict[str, int] = {}
    for s in matched:
        vals = {metric_alias(k): round(v, 2) for k, v in s.values.items()}
        for alias, val in vals.items():
            metric_sums[alias] = metric_sums.get(alias, 0.0) + val
            metric_counts[alias] = metric_counts.get(alias, 0) + 1
        rows.append(dict(
            offset_us=[round((s.start_ns - win_start_ns) / 1000.0, 2), round((s.end_ns - win_start_ns) / 1000.0, 2)],
            metrics=vals,
        ))
    means = {k: round(metric_sums[k] / metric_counts[k], 2) for k in sorted(metric_sums)}
    return _query_result(
        focus_capture, focus_summary.get('kernel'),
        window_spec=window_spec,
        offset_us=[round(start_us, 2), round(end_us, 2)],
        alignment='anchored' if clock is not None else 'unanchored',
        sample_count=len(rows),
        mean_metrics=means,
        samples=rows,
    )


def format_pm_window_query(data: Mapping[str, object]) -> str:
    offset = cast(Sequence[float], data.get('offset_us', (0.0, 0.0)))
    means = cast(Mapping[str, float], data.get('mean_metrics', {}))
    lines = [
        f"PM Window: {data.get('kernel')} [{offset[0]:.2f}, {offset[1]:.2f}] us "
        f"({data.get('sample_count')} samples, alignment={data.get('alignment')})",
        'Means: ' + ', '.join(f'{k}={v}' for k, v in means.items()),
    ]
    key_order = ('sm_active_pct', *_COMPACT_HW_KEYS)
    cols = [k for k in key_order if k in means]
    if not cols:
        cols = list(means)[:5]
    if cols:
        lines.append('')
        lines.append(f"{'Offset us':<18} " + ' '.join(f'{c[:12]:>12}' for c in cols))
        lines.append('-' * (19 + 13 * len(cols)))
        for s in cast(Sequence[Mapping[str, object]], data.get('samples', ())):
            off = cast(Sequence[float], s['offset_us'])
            vals = cast(Mapping[str, float], s['metrics'])
            lines.append(f"{off[0]:>7.2f}-{off[1]:<7.2f}   " + ' '.join(f"{vals.get(c, 0.0):>12.2f}" for c in cols))
    return '\n'.join(lines)
