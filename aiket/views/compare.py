"""Compare recorded launch statistics and like-named phase distributions."""

from collections.abc import Mapping
from math import isfinite, prod
from typing import TypedDict, cast

from ..analysis.fidelity import observation_filters

Number = int | float


class Metric(TypedDict):
    a: Number | None
    b: Number | None
    delta: Number | None
    delta_pct: float | None


class Comparison(TypedDict, total=False):
    label_a: str
    label_b: str
    fidelity_warnings: list[str]
    overview: dict[str, Metric]
    phases: list[dict[str, str | Number | None]]
    only_in_a: list[str]
    only_in_b: list[str]
    tail_comparison: dict[str, Metric]
    hw_sol_delta: dict[str, Metric]


def metric(a: Number | None, b: Number | None) -> Metric:
    delta = b - a if a is not None and b is not None else None
    return dict(a=a, b=b, delta=delta, delta_pct=100 * delta / a if a and delta is not None else None)


def compare_traces(summary_a: Mapping[str, object], summary_b: Mapping[str, object],
                   label_a: str = 'baseline', label_b: str = 'candidate') -> Comparison:
    warnings = []
    backends = []
    overviews: list[dict[str, Number | None]] = []
    tails: list[dict[str, Number | None]] = []
    tables: list[Mapping[str, Mapping[str, Number]]] = []
    for label, summary in ((label_a, summary_a), (label_b, summary_b)):
        if not isinstance(summary, Mapping):
            raise ValueError(f'{label} must be a JSON summary object')
        if summary.get('kind') == 'merged_multi_gpu_trace':
            raise ValueError('Compare single captures or individual rank summaries')
        table = summary.get('phase_stats')
        if not isinstance(table, Mapping):
            raise ValueError(f'{label} summary requires a phase_stats object')
        for name, stats in table.items():
            if not isinstance(stats, Mapping) or type(stats.get('count')) is not int or stats['count'] < 0:
                raise ValueError(f'{label} phase_stats[{name!r}] requires a nonnegative integer count')
            if 'p50_cycles' not in stats and 'median_sm_cycles' not in stats:
                raise ValueError(f'{label} phase_stats[{name!r}] requires p50_cycles or median_sm_cycles')
            for key in ('p50_cycles', 'median_sm_cycles', 'p50_ns', 'median_ns', 'p95_ns'):
                if key not in stats:
                    continue
                value = stats[key]
                if type(value) not in (int, float) or not isfinite(value) or value < 0:
                    raise ValueError(f'{label} phase_stats[{name!r}].{key} must be a nonnegative number')
        tables.append(table)
        fidelity = cast(Mapping[str, object], summary.get('fidelity', {}))
        backend = fidelity.get('backend', summary.get('backend', 'unknown'))
        backends.append(backend)
        status = fidelity.get('status', 'unknown')
        if status != 'ok':
            issues = ', '.join(cast(list[str], fidelity.get('issues', [])))
            warnings.append(f'{label} fidelity {status}' + (f' — {issues}' if issues else ''))
        filters = observation_filters(summary)
        launch: Mapping[str, Number | None]
        work: Mapping[str, Number | None]
        bounds: Mapping[str, Number]
        if filters:
            warnings.append(f"{label} filtered ({', '.join(filters)}) — launch and tail measurements omitted, "
                            "phase statistics cover the selected subset")
            launch, work, bounds = {}, {}, {}
        else:
            launch = cast(Mapping[str, Number | None], summary.get('launch_tail', {}))
            work = cast(Mapping[str, Number | None], summary.get('cta_work', {}))
            bounds = cast(Mapping[str, Number], summary.get('clock_bounds', {}))
        grid = cast(list[int], summary.get('grid', []))
        # Older lifetime-only summaries encoded missing activity as zero.
        activity = {} if summary.get('capacity_per_warp') == 0 else work
        overviews.append(dict(
            kernel_span_ns=launch.get('kernel_span_ns', bounds.get('kernel_span_ns')),
            launched_ctas=work.get('launched_ctas', prod(grid) if grid else None),
            active_ctas=activity.get('active_ctas'), idle_ctas=activity.get('idle_ctas'),
            active_sms=activity.get('active_sms'),
            time_weighted_active_sm_pct=launch.get('time_weighted_active_sm_pct'),
            drain_tail_ns=launch.get('drain_tail_ns'), median_to_last_exit_ns=launch.get('median_to_last_exit_ns'),
            effective_sm_clock_mhz=cast(Number | None, summary.get('effective_sm_clock_mhz')),
            candidate_register_count=cast(int | None, summary.get('candidate_register_count')),
        ))
        latest = cast(list[dict[str, Number | None]], activity.get('equal_work_tail', []))
        tails.append(latest[0] if latest else {})

    if (summary_a.get('capacity_per_warp') == 0) != (summary_b.get('capacity_per_warp') == 0):
        lifetime, interior = (label_a, label_b) if summary_a.get('capacity_per_warp') == 0 else (label_b, label_a)
        warnings.append(f'{lifetime} is lifetime-only and {interior} has interior probes. '
                        'Interior activity deltas are unavailable.')
    if backends[0] != backends[1]:
        warnings.append(f'Backends differ — {backends[0]} vs {backends[1]}')
    overview = {key: metric(overviews[0][key], overviews[1][key]) for key in overviews[0]}
    registers = overview['candidate_register_count']
    if registers['delta']:
        warnings.append(f"Candidate register counts differ — {registers['a']} vs {registers['b']}")
    phases: list[dict[str, str | Number | None]] = []
    first, second = tables
    for name in sorted(first.keys() & second.keys()):
        a, b = first[name], second[name]
        cycles = metric(a.get('p50_cycles', a.get('median_sm_cycles')), b.get('p50_cycles', b.get('median_sm_cycles')))
        phases.append(dict(name=name, count_a=a['count'], count_b=b['count'],
                           p50_cycles_a=cycles['a'], p50_cycles_b=cycles['b'],
                           delta_cycles=cycles['delta'], delta_cycles_pct=cycles['delta_pct'],
                           p50_ns_a=a.get('p50_ns', a.get('median_ns')), p50_ns_b=b.get('p50_ns', b.get('median_ns')),
                           p95_ns_a=a.get('p95_ns'), p95_ns_b=b.get('p95_ns')))
    phases.sort(key=lambda row: -abs(cast(Number, row['delta_cycles'] or 0)))
    comp: Comparison = dict(
        label_a=label_a, label_b=label_b, fidelity_warnings=warnings, overview=overview, phases=phases,
        only_in_a=sorted(first.keys() - second.keys()), only_in_b=sorted(second.keys() - first.keys()),
        tail_comparison={key: metric(tails[0].get(key), tails[1].get(key))
                         for key in ('duration_ns', 'duration_vs_peer_p50_ns')},
    )
    hw_a = summary_a.get('hardware_utilization')
    hw_b = summary_b.get('hardware_utilization')
    if isinstance(hw_a, Mapping) and isinstance(hw_b, Mapping):
        ma = cast(Mapping[str, Mapping[str, Number]], hw_a.get('metrics', {}))
        mb = cast(Mapping[str, Mapping[str, Number]], hw_b.get('metrics', {}))
        hw_delta: dict[str, Metric] = {}
        for pipe in ('tensor_active_pct', 'l2_throughput_pct', 'dram_throughput_pct', 'sm_active_pct'):
            va = ma[pipe].get('mean') if pipe in ma and isinstance(ma[pipe], Mapping) else None
            vb = mb[pipe].get('mean') if pipe in mb and isinstance(mb[pipe], Mapping) else None
            if va is not None or vb is not None:
                hw_delta[pipe] = metric(va, vb)
        sa = cast(Mapping[str, object], hw_a.get('hw_sol', {}))
        sb = cast(Mapping[str, object], hw_b.get('hw_sol', {}))
        if sa or sb:
            ha = cast(Number | None, sa.get('hw_headroom_us'))
            hb = cast(Number | None, sb.get('hw_headroom_us'))
            if ha is not None or hb is not None:
                hw_delta['hw_headroom_us'] = metric(ha, hb)
            ta = cast(Mapping[str, Number], sa.get('timeline_us', {}))
            tb = cast(Mapping[str, Number], sb.get('timeline_us', {}))
            for seg in ('prologue_ramp', 'steady_active', 'mid_dips', 'epilogue_drain'):
                va = ta.get(seg) if isinstance(ta, Mapping) else None
                vb = tb.get(seg) if isinstance(tb, Mapping) else None
                if va is not None or vb is not None:
                    hw_delta[f'{seg}_us'] = metric(va, vb)
        if hw_delta:
            comp['hw_sol_delta'] = hw_delta
    return comp


def format_comparison(diff: Comparison) -> str:
    def number(value: str | Number | None, signed: bool = False) -> str:
        if value is None:
            return '—'
        if isinstance(value, str):
            return value
        sign = '+' if signed else ''
        return f'{value:{sign}.3f}'.rstrip('0').rstrip('.') if isinstance(value, float) else f'{value:{sign}d}'

    def percent(value: str | Number | None) -> str:
        return f'{value:+.2f}%' if isinstance(value, (float, int)) else '—'

    lines = [f"AIKET compare   A = {diff['label_a']}   B = {diff['label_b']}   Δ = B − A"]
    lines.extend('WARNING  ' + message for message in diff['fidelity_warnings'])
    sections: list[tuple[str, dict[str, Metric]]] = [
        ('Overview', diff['overview']),
        ('Latest active CTA', diff['tail_comparison']),
    ]
    if 'hw_sol_delta' in diff and diff['hw_sol_delta']:
        sections.append(('Hardware SOL & Timeline', diff['hw_sol_delta']))
    for heading, rows in sections:
        lines.extend(['', f'{heading:<30} {"A":>12} {"B":>12} {"Δ":>12} {"Δ %":>10}'])
        for key, values in rows.items():
            lines.append(f"{key:<30} {number(values['a']):>12} {number(values['b']):>12} "
                         f"{number(values['delta'], True):>12} {percent(values['delta_pct']):>10}")
    if not diff['phases']:
        lines.extend(['', 'No matched phase ranges.'])
    else:
        lines.extend(['', 'Matched phases by absolute change in p50 cycles',
                      f'{"Phase":<22} {"Count A/B":>15} {"p50 cyc A/B":>15} {"Δ cyc":>9} {"Δ %":>10} '
                      f'{"p50 ns A/B":>13} {"p95 ns A/B":>13}'])
    for phase in diff['phases']:
        pairs = [number(phase[key + '_a']) + '/' + number(phase[key + '_b'])
                 for key in ('count', 'p50_cycles', 'p50_ns', 'p95_ns')]
        lines.append(f"{phase['name']:<22} {pairs[0]:>15} {pairs[1]:>15} {number(phase['delta_cycles'], True):>9} "
                     f"{percent(phase['delta_cycles_pct']):>10} {pairs[2]:>13} {pairs[3]:>13}")
    lines.extend(['Only in A  ' + (', '.join(diff['only_in_a']) or '—'),
                  'Only in B  ' + (', '.join(diff['only_in_b']) or '—')])
    return '\n'.join(lines)
