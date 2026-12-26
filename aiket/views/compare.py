"""Compare recorded launch statistics and like-named phase distributions.

A delta only means something between two versions of one kernel. The recorded identity decides:

- The same kernel symbol is comparable. An edit changes the code hash and keeps the symbol.
- Different symbols are not comparable. New template arguments also change the symbol, so the
  user can state that both are versions of one kernel. A missing symbol proves nothing either way.
- A different architecture, grid, block or cluster stays comparable and is flagged.
- Equal code hashes mean that no edit explains a delta. It is run-to-run variation, input or
  probe cost.
- Without a comparable pair every delta is null, in the JSON as in the text. Each side keeps its values.

A phase name is no proof of the same computation. Each matched phase also compares the static
SASS between its two probes. compare_view.html applies the same rules in the browser.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from functools import partial
from math import isfinite, prod
import re
from typing import Literal, TypedDict, cast

from ..analysis.fidelity import observation_filters
from ..analysis.trust import SiteTrust, interval_grade, site_trust
from ..isa.common import split_instruction_guard

Number = int | float


class Metric(TypedDict):
    a: Number | None
    b: Number | None
    delta: Number | None
    delta_pct: float | None


class LaunchDifference(TypedDict):
    field: str
    a: object
    b: object


class Comparability(TypedDict):
    comparable: bool
    basis: Literal['same_symbol', 'user', 'none']
    reason: str | None
    same_code: bool | None
    same_probes: bool | None
    launch_differences: list[LaunchDifference]
    unrecorded: list[str]
    matched_phases: int


class Comparison(TypedDict, total=False):
    label_a: str
    label_b: str
    comparability: Comparability
    selected_ranks: dict[str, int | None]
    fidelity_warnings: list[str]
    overview: dict[str, Metric]
    phases: list[dict[str, str | Number | dict[str, int] | None]]
    only_in_a: list[str]
    only_in_b: list[str]
    tail_comparison: dict[str, Metric]
    hw_sol_delta: dict[str, Metric]
    pc_stalls: dict[str, dict[str, object] | None]


def metric(a: Number | None, b: Number | None, *, comparable: bool) -> Metric:
    delta = b - a if comparable and a is not None and b is not None else None
    return dict(a=a, b=b, delta=delta, delta_pct=100 * delta / a if a and delta is not None else None)


def kernel_name(symbol: str) -> str:
    """The function in an Itanium symbol, and the classes that it launches. For display only.

    A launcher such as cutlass::device_kernel is the same for many kernels. Its first template argument
    says which one runs, and so can the first argument of that class. All other arguments are left out.
    """
    rest = re.match(r'_Z(.*)', symbol)
    text, levels = rest[1] if rest else '', cast(list[str], [])
    while len(levels) < 3:
        # Only a nested name has several parts. A substitution such as S1_ repeats a namespace from before.
        nested = re.match(r'N(S[0-9A-Z]*_|St)?', text)
        text = text[nested.end():] if nested else text
        names: list[str] = []
        while (nested or not names) and (length := re.match(r'L?([1-9][0-9]*)', text)):
            end = length.end() + int(length[1])
            names.append(text[length.end():end])
            text = text[end:]
        if not names:
            break
        levels.append(names[-1] if levels else '::'.join(names))
        if not text.startswith('I'):
            break
        text = text[1:]
    return '<'.join(levels) + '>' * (len(levels) - 1) if levels else symbol


def comparability(a: Mapping[str, object], b: Mapping[str, object], label_a: str, label_b: str, *,
                  report_a: Mapping[str, object] | None, report_b: Mapping[str, object] | None,
                  matched_phases: int, same_kernel: bool) -> Comparability:
    """Judge two captures by their recorded identity. The code hash and architecture need patched.json."""
    def shape(summary: Mapping[str, object], report: Mapping[str, object] | None) -> dict[str, object]:
        return dict(arch=report.get('arch') if report else None,
                    **{field: summary.get(field) for field in ('grid', 'block', 'cluster')})

    kernels = [cast(str | None, summary.get('kernel')) for summary in (a, b)]
    codes = [report.get('original_kernel_sha256') if report else None for report in (report_a, report_b)]
    probes = [({(site.get('original_pc'), site.get('name'), site.get('phase'))
                for site in cast(list[Mapping[str, object]], report['sites'])}, report.get('probe_schedule'))
              if report else None for report in (report_a, report_b)]
    shapes = shape(a, report_a), shape(b, report_b)
    missing = [label for label, kernel in zip((label_a, label_b), kernels) if kernel is None]
    reason = None
    if missing:
        reason = f'No kernel symbol recorded for {" or ".join(missing)}.'
    elif kernels[0] != kernels[1]:
        first, second = (kernel_name(cast(str, kernel)) for kernel in kernels)
        reason = (f'The kernels are different. {label_a} ran {first} and {label_b} ran {second}.' if first != second else
                  f'The kernel symbols differ. Both name {first}, with other template arguments or parameters.')
    known = {field for field in shapes[0] if None not in (shapes[0][field], shapes[1][field])}
    return dict(
        comparable=reason is None or same_kernel, basis='user' if reason and same_kernel else 'none' if reason else 'same_symbol',
        reason=reason, same_code=codes[0] == codes[1] if None not in codes else None,
        same_probes=probes[0] == probes[1] if None not in probes else None,
        launch_differences=[dict(field=field, a=shapes[0][field], b=shapes[1][field])
                            for field in shapes[0] if field in known and shapes[0][field] != shapes[1][field]],
        unrecorded=[*(field for field in shapes[0] if field not in known), *(['code'] if None in codes else [])],
        matched_phases=matched_phases)


def range_probes(report: Mapping[str, object], name: str) -> tuple[Mapping[str, object], Mapping[str, object]] | None:
    """The opening and closing site of a range with exactly one of each."""
    sites = {phase: [site for site in cast(list[Mapping[str, object]], report['sites'])
                     if site.get('name') == name and site.get('phase') == phase] for phase in ('start', 'end')}
    return (sites['start'][0], sites['end'][0]) if len(sites['start']) == len(sites['end']) == 1 else None


def phase_instructions(report: Mapping[str, object] | None, name: str) -> Counter[str] | None:
    """Static opcodes between the two probes of a named range, or None when these are not established."""
    table = cast(Mapping[str, object] | None, report.get('sass')) if report else None
    probes = range_probes(report, name) if report else None
    if probes is None or table is None or table.get('version') != 1:
        return None
    start, end = (cast(int | None, site.get('original_pc')) for site in probes)
    code = {int(pc): text for pc, text in cast(Mapping[int | str, str], table['instructions']).items()}
    if start is None or end is None or end <= start or any(pc not in code for pc in range(start, end, 16)):
        return None
    return Counter(split_instruction_guard(code[pc])[1].split()[0] for pc in range(start, end, 16))


def compare_instructions(a: Counter[str] | None, b: Counter[str] | None, *,
                         comparable: bool) -> dict[str, str | dict[str, int] | None]:
    if a is None or b is None:
        return dict(instructions='unknown')
    changes = {opcode: b[opcode] - a[opcode] for opcode in sorted(a.keys() | b.keys()) if a[opcode] != b[opcode]}
    if not changes:
        return dict(instructions='same')
    return dict(instructions='different', instruction_changes=changes if comparable else None)


def phase_grade(report: Mapping[str, object] | None, trust: Mapping[int, SiteTrust], name: str) -> str | None:
    """How far the time of a named range can be attributed to its instructions. None without patched.json."""
    if report is None:
        return None
    probes = range_probes(report, name)
    if probes is None:
        return 'unknown'
    start, end = (cast(int, site['site_id']) for site in probes)
    return interval_grade(trust, start, end).grade


def _extract_int_field(summary: Mapping[str, object], key: str) -> int | None:
    val = summary.get(key)
    if type(val) is int:
        return val
    launch = summary.get('launch_meta')
    if isinstance(launch, Mapping) and type(launch.get(key)) is int:
        return cast(int, launch[key])
    return None


def resolve_rank_summary(
    summary: Mapping[str, object],
    label: str,
    rank: int | None = None,
) -> tuple[Mapping[str, object], int | None, int | None, bool]:
    """Resolve a single-rank summary from either a single capture or a merged multi-GPU summary."""
    if not isinstance(summary, Mapping):
        raise ValueError(f'{label} must be a JSON summary object')
    if summary.get('kind') != 'merged_multi_gpu_trace':
        rec_rank = _extract_int_field(summary, 'rank')
        rec_device = _extract_int_field(summary, 'device')
        if rank is not None:
            if rec_rank is not None and rec_rank != rank:
                raise ValueError(f'{label}: rank {rank} not found (capture has rank {rec_rank})')
            if rec_rank is None and rank != 0:
                raise ValueError(f'{label}: rank {rank} not found in single-rank summary')
        return summary, rec_rank, rec_device, False

    raw_ranks = summary.get('ranks')
    if not isinstance(raw_ranks, Sequence) or isinstance(raw_ranks, (str, bytes)) or not raw_ranks:
        raise ValueError('Compare single captures or merged multi-GPU summaries with non-empty ranks')
    ranks = [entry for entry in raw_ranks if isinstance(entry, Mapping)]
    if len(ranks) != len(raw_ranks):
        raise ValueError(f'{label}: merged multi-GPU ranks must be JSON objects')

    if rank is not None:
        has_rank_meta = any(_extract_int_field(entry, 'rank') is not None for entry in ranks)
        if has_rank_meta:
            for entry in ranks:
                if _extract_int_field(entry, 'rank') == rank:
                    return entry, rank, _extract_int_field(entry, 'device'), True
            known = [_extract_int_field(entry, 'rank') for entry in ranks]
            raise ValueError(f'{label}: rank {rank} not found among recorded ranks {known}')
        if 0 <= rank < len(ranks):
            chosen = ranks[rank]
            return chosen, None, _extract_int_field(chosen, 'device'), True
        raise ValueError(f'{label}: rank {rank} not found among {len(ranks)} ranks')

    slowest = max(
        ranks,
        key=lambda entry: int(cast(int, entry.get(
            'kernel_span_ns',
            cast(Mapping[str, object], entry.get('launch_tail', {})).get('kernel_span_ns', 0)
            if isinstance(entry.get('launch_tail'), Mapping) else 0,
        ))),
    )
    return slowest, _extract_int_field(slowest, 'rank'), _extract_int_field(slowest, 'device'), True


def compare_traces(
    summary_a: Mapping[str, object],
    summary_b: Mapping[str, object],
    label_a: str = 'baseline',
    label_b: str = 'candidate',
    *,
    rank: int | None = None,
    selected_ranks: Mapping[str, int | None] | None = None,
    pc_stalls_a: Mapping[str, object] | None = None,
    pc_stalls_b: Mapping[str, object] | None = None,
    report_a: Mapping[str, object] | None = None,
    report_b: Mapping[str, object] | None = None,
    same_kernel: bool = False,
) -> Comparison:
    warnings = []
    backends = []
    overviews: list[dict[str, Number | None]] = []
    tails: list[dict[str, Number | None]] = []
    tables: list[Mapping[str, Mapping[str, Number]]] = []
    if selected_ranks is None:
        resolved_a, rank_a, _dev_a, multi_a = resolve_rank_summary(summary_a, label_a, rank=rank)
        resolved_b, rank_b, _dev_b, multi_b = resolve_rank_summary(summary_b, label_b, rank=rank)
    else:
        if not isinstance(summary_a, Mapping):
            raise ValueError(f'{label_a} must be a JSON summary object')
        if not isinstance(summary_b, Mapping):
            raise ValueError(f'{label_b} must be a JSON summary object')
        resolved_a, resolved_b = summary_a, summary_b
        rank_a, rank_b = selected_ranks.get('a'), selected_ranks.get('b')
        multi_a = multi_b = True
    for label, summary in ((label_a, resolved_a), (label_b, resolved_b)):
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

    if (resolved_a.get('capacity_per_warp') == 0) != (resolved_b.get('capacity_per_warp') == 0):
        lifetime, interior = (label_a, label_b) if resolved_a.get('capacity_per_warp') == 0 else (label_b, label_a)
        warnings.append(f'{lifetime} is lifetime-only and {interior} has interior probes. '
                        'Interior activity deltas are unavailable.')
    if backends[0] != backends[1]:
        warnings.append(f'Backends differ — {backends[0]} vs {backends[1]}')
    first, second = tables
    verdict = comparability(resolved_a, resolved_b, label_a, label_b, report_a=report_a, report_b=report_b,
                            matched_phases=len(first.keys() & second.keys()), same_kernel=same_kernel)
    change = partial(metric, comparable=verdict['comparable'])
    overview = {key: change(overviews[0][key], overviews[1][key]) for key in overviews[0]}
    registers = overview['candidate_register_count']
    if None not in (registers['a'], registers['b']) and registers['a'] != registers['b']:
        warnings.append(f"Candidate register counts differ — {registers['a']} vs {registers['b']}")
    phases: list[dict[str, str | Number | dict[str, int] | None]] = []
    trust_a, trust_b = (site_trust(report) if report else {} for report in (report_a, report_b))
    for name in sorted(first.keys() & second.keys()):
        a, b = first[name], second[name]
        cycles = change(a.get('p50_cycles', a.get('median_sm_cycles')), b.get('p50_cycles', b.get('median_sm_cycles')))
        phases.append(dict(name=name, count_a=a['count'], count_b=b['count'],
                           p50_cycles_a=cycles['a'], p50_cycles_b=cycles['b'],
                           delta_cycles=cycles['delta'], delta_cycles_pct=cycles['delta_pct'],
                           p50_ns_a=a.get('p50_ns', a.get('median_ns')), p50_ns_b=b.get('p50_ns', b.get('median_ns')),
                           p95_ns_a=a.get('p95_ns'), p95_ns_b=b.get('p95_ns'),
                           grade_a=phase_grade(report_a, trust_a, name), grade_b=phase_grade(report_b, trust_b, name),
                           **compare_instructions(phase_instructions(report_a, name), phase_instructions(report_b, name),
                                                  comparable=verdict['comparable'])))
    # Withheld deltas are all null, which leaves the phases in order of name.
    phases.sort(key=lambda row: -abs(cast(Number, row['delta_cycles'] or 0)))
    comp: Comparison = dict(
        label_a=label_a, label_b=label_b, comparability=verdict,
        fidelity_warnings=warnings, overview=overview, phases=phases,
        only_in_a=sorted(first.keys() - second.keys()), only_in_b=sorted(second.keys() - first.keys()),
        tail_comparison={key: change(tails[0].get(key), tails[1].get(key))
                         for key in ('duration_ns', 'duration_vs_peer_p50_ns')},
    )
    if multi_a or multi_b or rank is not None:
        comp['selected_ranks'] = dict(a=rank_a, b=rank_b)
    hw_a = resolved_a.get('hardware_utilization')
    hw_b = resolved_b.get('hardware_utilization')
    if isinstance(hw_a, Mapping) and isinstance(hw_b, Mapping):
        ma = cast(Mapping[str, Mapping[str, Number]], hw_a.get('metrics', {}))
        mb = cast(Mapping[str, Mapping[str, Number]], hw_b.get('metrics', {}))
        hw_delta: dict[str, Metric] = {}
        for pipe in ('tensor_active_pct', 'l2_throughput_pct', 'dram_throughput_pct', 'sm_active_pct'):
            va = ma[pipe].get('mean') if pipe in ma and isinstance(ma[pipe], Mapping) else None
            vb = mb[pipe].get('mean') if pipe in mb and isinstance(mb[pipe], Mapping) else None
            if va is not None or vb is not None:
                hw_delta[pipe] = change(va, vb)
        sa = cast(Mapping[str, object], hw_a.get('hw_sol', {}))
        sb = cast(Mapping[str, object], hw_b.get('hw_sol', {}))
        if sa or sb:
            ha = cast(Number | None, sa.get('hw_headroom_us'))
            hb = cast(Number | None, sb.get('hw_headroom_us'))
            if ha is not None or hb is not None:
                hw_delta['hw_headroom_us'] = change(ha, hb)
            ta = cast(Mapping[str, Number], sa.get('timeline_us', {}))
            tb = cast(Mapping[str, Number], sb.get('timeline_us', {}))
            for seg in ('prologue_ramp', 'steady_active', 'mid_dips', 'epilogue_drain'):
                va = ta.get(seg) if isinstance(ta, Mapping) else None
                vb = tb.get(seg) if isinstance(tb, Mapping) else None
                if va is not None or vb is not None:
                    hw_delta[f'{seg}_us'] = change(va, vb)
            la = cast(Mapping[str, Number], sa.get('loss_breakdown_us', {}))
            lb = cast(Mapping[str, Number], sb.get('loss_breakdown_us', {}))
            for seg in ('ramp', 'steady_underutil', 'mid_dips', 'drain'):
                va = la.get(seg) if isinstance(la, Mapping) else None
                vb = lb.get(seg) if isinstance(lb, Mapping) else None
                if va is not None or vb is not None:
                    hw_delta[f'loss_{seg}_us'] = change(va, vb)
        if hw_delta:
            comp['hw_sol_delta'] = hw_delta
    if pc_stalls_a is not None or pc_stalls_b is not None:
        comp['pc_stalls'] = dict(
            a=dict(pc_stalls_a) if isinstance(pc_stalls_a, Mapping) else None,
            b=dict(pc_stalls_b) if isinstance(pc_stalls_b, Mapping) else None,
        )
    return comp


def describe_comparability(verdict: Comparability) -> list[str]:
    lines = []
    if not verdict['comparable']:
        lines.extend([f"NOT COMPARABLE  {verdict['reason']}",
                      '                Deltas are withheld. Add --same-kernel if these are versions of one kernel.'])
    elif verdict['basis'] == 'user':
        lines.append(f"WARNING  {verdict['reason']} Compared because --same-kernel was given.")
    if verdict['launch_differences']:
        shapes = ', '.join(f"{item['field']} {item['a']} vs {item['b']}" for item in verdict['launch_differences'])
        lines.append(f'WARNING  Different launch shape — {shapes}. Whole-kernel times cover different work.')
    if verdict['same_code']:
        lines.append('NOTE  Both captures ran the same code' + (
            '. A delta is run-to-run variation or a different input.' if verdict['same_probes'] else
            ' with different probes. A delta can be probe cost, run-to-run variation or a different input.'))
    return lines


def format_comparison(diff: Comparison) -> str:
    def number(value: Number | None, signed: bool = False) -> str:
        if value is None:
            return '—'
        sign = '+' if signed else ''
        return f'{value:{sign}.3f}'.rstrip('0').rstrip('.') if isinstance(value, float) else f'{value:{sign}d}'

    def percent(value: float | None) -> str:
        return f'{value:+.2f}%' if value is not None else '—'

    sel_ranks = diff.get('selected_ranks')
    rank_a_tag = f" [rank {sel_ranks['a']}]" if isinstance(sel_ranks, Mapping) and sel_ranks.get('a') is not None else ''
    rank_b_tag = f" [rank {sel_ranks['b']}]" if isinstance(sel_ranks, Mapping) and sel_ranks.get('b') is not None else ''
    lines = [f"AIKET compare   A = {diff['label_a']}{rank_a_tag}   B = {diff['label_b']}{rank_b_tag}   Δ = B − A"]
    lines.extend(describe_comparability(diff['comparability']))
    lines.extend('WARNING  ' + message for message in diff['fidelity_warnings'])
    comparable = diff['comparability']['comparable']
    sections: list[tuple[str, dict[str, Metric]]] = [
        ('Overview', diff['overview']),
        ('Latest active CTA', diff['tail_comparison']),
    ]
    if 'hw_sol_delta' in diff and diff['hw_sol_delta']:
        sections.append(('Hardware SOL & Timeline', diff['hw_sol_delta']))
    for heading, rows in sections:
        lines.extend(['', f'{heading:<30} {"A":>12} {"B":>12}' + (f' {"Δ":>12} {"Δ %":>10}' if comparable else '')])
        for key, values in rows.items():
            lines.append(f"{key:<30} {number(values['a']):>12} {number(values['b']):>12}" + (
                f" {number(values['delta'], True):>12} {percent(values['delta_pct']):>10}" if comparable else ''))
    width = max([22, *(len(cast(str, phase['name'])) for phase in diff['phases'])])
    if not diff['phases']:
        lines.extend(['', 'No phases match. A phase needs the same name in both captures.' if diff['only_in_a'] or diff['only_in_b'] else
                      'Neither capture has a named phase.'])
    else:
        deltas = f' {"Δ cyc":>9} {"Δ %":>10}' if comparable else ''
        lines.extend(['', 'Matched phases by absolute change in p50 cycles' if comparable else
                      'Phases with the same name. They may be different computations',
                      f'{"Phase":<{width}} {"Count A/B":>15} {"p50 cyc A/B":>15}{deltas} '
                      f'{"p50 ns A/B":>13} {"p95 ns A/B":>13}  {"Code":<9}  Attribution A/B'])
    for phase in diff['phases']:
        pairs = [number(cast(Number | None, phase[key + '_a'])) + '/' + number(cast(Number | None, phase[key + '_b']))
                 for key in ('count', 'p50_cycles', 'p50_ns', 'p95_ns')]
        deltas = (f" {number(cast(Number | None, phase['delta_cycles']), True):>9} "
                  f"{percent(cast(float | None, phase['delta_cycles_pct'])):>10}") if comparable else ''
        lines.append(f"{phase['name']:<{width}} {pairs[0]:>15} {pairs[1]:>15}{deltas} {pairs[2]:>13} {pairs[3]:>13}  "
                     f"{phase['instructions']:<9}  {phase['grade_a'] or '—'}/{phase['grade_b'] or '—'}")
        if changes := cast(dict[str, int] | None, phase.get('instruction_changes')):
            largest = sorted(changes, key=lambda opcode: -abs(changes[opcode]))
            lines.append('  B − A instructions: ' + ', '.join(f'{changes[opcode]:+d} {opcode}' for opcode in largest[:6]) +
                         (f', {len(changes) - 6} more' if len(changes) > 6 else ''))
    lines.extend(['Only in A  ' + (', '.join(diff['only_in_a']) or '—'),
                  'Only in B  ' + (', '.join(diff['only_in_b']) or '—')])
    pc_stalls = diff.get('pc_stalls')
    if isinstance(pc_stalls, Mapping) and (pc_stalls.get('a') or pc_stalls.get('b')):
        lines.append('')
        lines.append('Top PC Stalls')
        for side_key, side_label in (('a', diff['label_a']), ('b', diff['label_b'])):
            info = pc_stalls.get(side_key)
            if not isinstance(info, Mapping):
                lines.append(f'  {side_label}: unavailable')
                continue
            top_pcs = info.get('top_pcs')
            if not isinstance(top_pcs, Sequence) or isinstance(top_pcs, (str, bytes)) or not top_pcs:
                lines.append(f'  {side_label}: 0 stalled samples')
                continue
            stalled_total = info.get('stalled_samples', 0)
            lines.append(f'  {side_label} ({stalled_total} stalled samples):')
            for entry in top_pcs[:5]:
                if not isinstance(entry, Mapping):
                    continue
                loc = str(entry.get('line') or entry.get('pc', '?'))
                reason = str(entry.get('reason', 'unknown'))
                pct = entry.get('stall_pct', 0.0)
                sass = str(entry.get('sass', ''))
                suffix = f'  [{sass}]' if sass else ''
                lines.append(f'    {pct:5.2f}%  {reason:<18} {loc}{suffix}')
    return '\n'.join(lines)
