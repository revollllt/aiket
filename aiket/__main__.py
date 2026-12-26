"""AIKET CLI for capturing, inspecting and comparing GPU kernel traces."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
from typing import cast

from .analysis.async_trace import Plan, select_cta, summarize_async_waits
from .timeline.calibration import DEFAULT_SM_CLOCK_MHZ
from .views.compare import compare_traces, format_comparison, resolve_rank_summary
from .analysis.decode import collect_trace, summarize_captures, write_json
from .analysis.agent_summary import (
    build_agent_summary, build_phases_query, build_pm_window_query, build_stalls_query, build_tail_query,
    format_agent_summary, format_phases_query, format_pm_window_query, format_stalls_query, format_tail_query,
    select_target_capture, summarize_pc_stalls,
)
from .analysis.overview import format_overview_agent, format_overview_table, summarize_overview
from .analysis.fidelity import describe_probe_schedule, observation_filters, paired_timings
from .analysis.findings import summarize_findings
from .analysis.selection import read_selection
from .timeline.capture import Capture, captures_from_dir, read_capture
from .timeline.scan import dimensions
from .timeline.trace_format import Dimensions
from .views.pipeline import build_pipeline_view
from .isa.lineinfo import parse_source_rows
from .placement.inspect import (
    INSPECT_KINDS, format_inspect_table, format_pc_window, inspect_pc_window, inspect_target, parse_pc_range_spec,
)
from .placement.plan import (
    extract_site_plan, implicit_sites, infer_sites_default_capacity, resolve_sites, resolve_sites_path,
    validate_sources,
)
from .placement.ranges import RangeAudit, audit_site_ranges, format_line_site_preview
from .placement.match import match_cubin_files
from .views.pftrace import TrackWriter, packet_stream, write_aligned_captures
from .runtime.profile import (
    PM_PRESETS, execute_runtime_splice, run_overview_pass, run_runtime_trace, run_standalone_profile,
)
from .views.report import DECODE_PROCESSES, export_report, unwind_on_signals
from .views.ui_export import export_ui_trace
from .views.show import brief_summary, format_merged_summary, format_pipeline_ascii, format_trace_summary, load_decoded_or_raw
from .placement.sites import MAX_STANDALONE_SITES, RECORD_MODES, SpliceConfig, check_plan_output, default_trace_capacity
from .instrumentation.standalone import PROBE_SCHEDULES, recover_instruction_table, splice_plan


def collect_and_write_outputs(out_dir: Path, *, emit_pftrace: bool = False,
                              agent_output: bool = False, quiet: bool = False) -> dict[str, object]:
    """Finalize the injector's rank files and render the requested views."""
    trace_bin = out_dir / 'trace.bin'
    launch_meta = out_dir / 'launch.json'
    pm_json = out_dir / 'pm.json'
    ranks_dir = out_dir / 'ranks'
    captures = captures_from_dir(out_dir)
    report = captures[0].report
    if not quiet:
        for warning in cast(Sequence[str], report.get('warnings', ())):
            print(f'WARNING: {warning}', file=sys.stderr)
        for audit in cast(Sequence[RangeAudit], report.get('range_audits', ())):
            for warning in audit['warnings']:
                print(f"WARNING: {audit['name']}: {warning}", file=sys.stderr)
    if len(captures) > 1:
        # The injector also writes a shared root file. Alias a complete rank
        # there so the root pair is consistent and consumes no extra slabs.
        first = captures[0].path
        tag = first.stem[6:]
        links: list[tuple[Path, Path]] = [(first, trace_bin), (ranks_dir / f'launch_{tag}.json', launch_meta)]
        first_pm = ranks_dir / f'pm_{tag}.json'
        if first_pm.is_file():
            links.append((first_pm, pm_json))
        for source, dest in links:
            dest.unlink(missing_ok=True)
            dest.hardlink_to(source)
        summary = summarize_captures(captures)
        if emit_pftrace:
            write_aligned_captures(captures, summary, out_dir / 'trace.pftrace')
    else:
        capture = captures[0]
        if capture.path != trace_bin:
            tag = capture.path.stem[6:]
            capture.path.replace(trace_bin)
            (ranks_dir / f'launch_{tag}.json').replace(launch_meta)
            rank_pm = ranks_dir / f'pm_{tag}.json'
            if rank_pm.is_file():
                rank_pm.replace(pm_json)
                capture.pm_path = pm_json
            capture.path = trace_bin
        with capture.scan() as scan:
            summary = collect_trace(scan, launch_meta=capture.launch, pm_data=capture.load_pm())
            summary['findings'] = summarize_findings(scan)
            if emit_pftrace:
                with packet_stream(out_dir / 'trace.pftrace') as stream:
                    TrackWriter(stream).scan(scan, None, None, None, 0, None)
    write_json(out_dir / 'summary.json', summary)
    sites_file = out_dir / 'sites.json'
    raw_sites = report.get('sites')
    if (not sites_file.exists() and isinstance(raw_sites, list) and report.get('kernel')
            and report.get('backend') != 'source_sm_clock'
            and all(isinstance(s, Mapping) and 'original_pc' in s for s in raw_sites)):
        write_json(sites_file, extract_site_plan(report), readable=True)
    if agent_output:
        print(format_agent_summary(build_agent_summary(out_dir)))
    elif not quiet:
        print(format_trace_summary(summary))
    return summary


def parse_cta(value: str) -> Dimensions:
    try:
        return dimensions([int(i) for i in value.split(',')])
    except ValueError as error:
        raise argparse.ArgumentTypeError('expected three integers X,Y,Z') from error


def merge_outputs(captures: list[Capture], align: str, pftrace: Path | None, summary_path: Path | None,
                  *, cta: Dimensions | None = None, sms: set[int] | None = None) -> None:
    summary = summarize_captures(captures, align)
    if pftrace is not None:
        write_aligned_captures(captures, summary, pftrace, cta, sms)
    if summary_path is not None:
        write_json(summary_path, summary)
    print(format_merged_summary(summary))


def export_capture(options: argparse.Namespace) -> None:
    path: Path = options.trace
    sms = None if options.sm is None else {options.sm}
    if options.command == 'export' and options.pftrace is None and options.json is None and options.ui_json is None:
        raise SystemExit('export requires -o FILE, --json FILE, or --ui-json FILE')
    if options.ui_json is not None:
        if not path.is_dir():
            raise SystemExit(f'Expected a binary capture directory for --ui-json: {path}')
        export_ui_trace(path, options.ui_json, cta_filter=options.cta, sm_filter=sms)
        print(f'Wrote hierarchical UI trace JSON to {options.ui_json}')
        if options.pftrace is None and options.json is None and options.summary is None:
            return
    cluster = tuple(options.cluster) if options.cluster is not None else None
    if path.is_dir():
        captures = captures_from_dir(path, cluster=cluster)
        capture = captures[0]
        if len(captures) > 1:
            if options.sm_clock_mhz is not None:
                raise SystemExit('Select one rank buffer with --meta and --launch for a clock override')
            # Detailed JSON describes one launch. Summary and Perfetto include all ranks.
            if options.json is not None:
                with capture.scan() as scan:
                    detail = collect_trace(scan, detailed=True, include_events=options.include_events,
                                           launch_meta=capture.launch, cta_filter=options.cta, sm_filter=sms,
                                           pm_data=capture.load_pm())
                write_json(options.json, detail)
                print(f'Wrote debug JSON for {capture.path} to {options.json}')
            if options.command == 'decode' or options.pftrace is not None:
                merge_outputs(captures, 'auto', options.pftrace, options.summary, cta=options.cta, sms=sms)
            return
    elif options.command == 'export':
        raise SystemExit(f'Expected a binary capture directory: {path}')
    else:
        capture = read_capture(path, meta=options.meta or options.positional_meta, launch_path=options.launch,
                               grid=options.grid, block=options.block, cluster=cluster)
        for key in ('grid', 'block'):
            if key not in capture.launch:
                raise SystemExit(f'Provide --launch FILE or --{key} for {path}')

    clock_mhz = DEFAULT_SM_CLOCK_MHZ if options.sm_clock_mhz is None else options.sm_clock_mhz
    need_trace = options.command != 'export' or options.json is not None or options.summary is not None
    trace: dict[str, object] | None = None
    with capture.scan(clock_mhz) as scan:
        if options.pftrace is not None:
            with packet_stream(options.pftrace) as stream:
                TrackWriter(stream).scan(scan, options.cta, sms, None, 0, None)
        if need_trace:
            trace = collect_trace(scan, detailed=options.json is not None,
                                  include_events=options.json is not None and options.include_events,
                                  launch_meta=capture.launch, cta_filter=options.cta, sm_filter=sms,
                                  pm_data=capture.load_pm())
    if options.json is not None and trace is not None:
        write_json(options.json, trace)
    if options.summary is not None and trace is not None:
        write_json(options.summary, {k: v for k, v in trace.items() if k not in ('events', 'ranges', 'warp_lifetimes')})
    if options.command != 'export' and trace is not None:
        print(format_trace_summary(trace))


def parse_extra_registers(value: str) -> int | str:
    if value == 'auto':
        return 'auto'
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected 'auto' or a nonnegative integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected 'auto' or a nonnegative integer")
    return parsed


def instrument(options: argparse.Namespace) -> None:
    """Dispatch splice and trace after parsing the recorder options once."""
    pcsamp_enabled = bool(getattr(options, 'pcsamp', False) or getattr(options, 'auto', None) == 'pcsamp')
    auto_mode = ('pcsamp' if (pcsamp_enabled and getattr(options, 'auto', None) in (None, 'skeleton', 'pcsamp'))
                 else getattr(options, 'auto', None))
    resolved_sites_opt = resolve_sites_path(options.sites).resolve() if options.sites is not None else None
    if options.capacity is not None:
        capacity = options.capacity
    elif resolved_sites_opt is not None:
        capacity = infer_sites_default_capacity(resolved_sites_opt)
    else:
        capacity = default_trace_capacity(auto_mode)
    if capacity < 1:
        raise SystemExit('--capacity must be a positive integer')
    extra_regs = options.extra_registers
    if extra_regs is None:
        extra_regs = 'auto' if (options.record_mode != 'timeline'
                                or options.probe_schedule in ('immediate', 'sink')) else 0
    quiet = bool(getattr(options, 'quiet', False) or getattr(options, 'agent', False))
    config: SpliceConfig = dict(
        capacity=capacity, auto_capacity=options.capacity is None,
        overflow_mode=options.overflow_mode, extra_registers=extra_regs,
        native_effects=True if options.native_effects else None, pack_entry_warpid=options.hw_warpid,
        probe_schedule=options.probe_schedule, force_compact=options.compact_slab,
        record_mode=options.record_mode,
        sites=str(resolved_sites_opt) if resolved_sites_opt is not None else None,
        **({'quiet': True} if quiet else {}),
    )
    if options.command == 'splice':
        image, plan = resolve_sites(options.original, None, config)
        report = splice_plan(image, plan, config, options.output, options.output.with_suffix('.json'))
        print(json.dumps({
            'backend': 'standalone',
            'output': str(options.output),
            'original_slots': report['original_slots'],
            'new_slots': report['new_slots'],
            'original_register_count': report['original_register_count'],
            'candidate_register_count': report['candidate_register_count'],
            'warp_slab_bytes': report['warp_slab_bytes'],
            'cold_exit_stub_count': report['cold_exit_stub_count'],
            **({'probe_schedule': report['probe_schedule']} if 'probe_schedule' in report else {}),
        }))
        return

    if options.overview:
        if options.cubin is not None or options.backend == 'source':
            raise SystemExit('--overview requires runtime mode (omit --cubin and --backend source)')
        if not options.target_cmd:
            raise SystemExit('Provide a target command after --')
        ov_path = run_overview_pass(
            options.target_cmd,
            out_dir=options.out_dir,
            cache_dir=options.cache_dir,
            redirect_stdout_to_stderr=bool(options.agent),
        )
        raw_ov = json.loads(ov_path.read_text())
        ov_summary = summarize_overview(raw_ov)
        write_json(options.out_dir / 'overview_summary.json', ov_summary)
        if options.agent:
            print(format_overview_agent(ov_summary))
        elif not quiet:
            print(format_overview_table(ov_summary))
        return

    config.update(SpliceConfig(auto_mode=auto_mode, sources=[str(path) for path in options.sources],
                               ranges=options.ranges, marks=options.marks, syncs=options.syncs, payloads=options.payloads))
    validate_sources(config, marked=options.marked, source_backend=options.backend == 'source')
    if pcsamp_enabled and not (5 <= options.pcsamp_period <= 31):
        raise SystemExit('--pcsamp-period must be between 5 and 31 (2^5..2^31 cycles)')
    if pcsamp_enabled and options.cubin is not None:
        raise SystemExit('--pcsamp / --auto pcsamp requires runtime mode (omit --cubin)')
    if options.max_auto_ranges is None:
        config['max_auto_ranges'] = 8
    elif auto_mode not in ('skeleton', 'pcsamp'):
        raise SystemExit('--max-auto-ranges requires --auto skeleton or --auto pcsamp')
    elif not 1 <= options.max_auto_ranges <= MAX_STANDALONE_SITES // 2:
        raise SystemExit(f'--max-auto-ranges must be in 1..{MAX_STANDALONE_SITES // 2}')
    else:
        config['max_auto_ranges'] = options.max_auto_ranges

    output = options.out_dir / 'patched.cubin'
    metadata_path = output.with_suffix('.json')
    if options.backend == 'source':
        from .instrumentation.source import build_source_trace

        if options.cubin is None or len(options.sources) != 1:
            raise SystemExit('--backend source requires --cubin U.cubin and one --source kernel.cu')
        if (options.overflow_mode != 'stop' or options.extra_registers is not None or options.native_effects
                or options.hw_warpid or options.payloads or options.allow_review or options.probe_schedule != 'immediate'
                or options.compact_slab or options.record_mode != 'timeline'):
            raise SystemExit('Source recording supports stop mode and CUDA payload expressions only. '
                             'Remove SASS-specific options.')
        if not options.dry_run and not options.target_cmd:
            raise SystemExit('Provide a target command after --')
        if output.resolve() == options.cubin.resolve():
            raise SystemExit('Choose an output directory separate from the input cubin')
        options.out_dir.mkdir(parents=True, exist_ok=True)
        print('Backend: source')
        try:
            report = build_source_trace(options.cubin, options.sources[0], output, kernel=options.kernel,
                                        capacity=capacity, nvcc_command=options.nvcc_command,
                                        database=options.compile_commands)
        except OSError as error:
            raise SystemExit(str(error)) from error
        write_json(metadata_path, report, readable=True)
        if options.dry_run:
            return
    else:
        if options.nvcc_command or options.compile_commands:
            raise SystemExit('Build options require --backend source')
        if options.capacity is None and options.marked is None and implicit_sites(config):
            del config['capacity']
            if not quiet:
                print(f'Backend: sass (capacity by resolved mode, overflow={options.overflow_mode})')
        elif not quiet:
            print(f'Backend: sass (capacity={capacity}, overflow={options.overflow_mode})')
        if options.cubin is None:
            if options.dry_run:
                raise SystemExit('--dry-run requires --cubin U.cubin (runtime auto-splice intercepts cubins during execution)')
            if options.marked is not None:
                raise SystemExit('--marked M.cubin requires --cubin U.cubin')
            if not options.kernel:
                raise SystemExit('Specify --cubin U.cubin (offline splice) or --kernel NAME '
                                 '(exact or substring for runtime auto-splice)')
            if not options.target_cmd:
                raise SystemExit('Provide a target command after --')
            config['sources'] = [str(path.resolve()) for path in options.sources]
            pm_kwargs: dict[str, object] = {}
            if options.pm:
                pm_metrics = [m.strip() for m in options.pm_metrics.split(',') if m.strip()] if options.pm_metrics else None
                pm_kwargs = dict(pm_enabled=True, pm_interval_ns=options.pm_interval_ns,
                                 pm_metrics=pm_metrics, pm_preset=options.pm_preset)
            if pcsamp_enabled:
                pm_kwargs.update(
                    pcsamp_enabled=True,
                    pcsamp_period_log2=options.pcsamp_period,
                    pcsamp_continuous=options.pcsamp_continuous,
                )
            if options.skip_launches:
                pm_kwargs['skip_launches'] = options.skip_launches
            if options.agent:
                pm_kwargs['redirect_stdout_to_stderr'] = True
            target_kernel = options.kernel
            if target_kernel == 'auto':
                ov_path = run_overview_pass(
                    options.target_cmd,
                    out_dir=options.out_dir,
                    cache_dir=options.cache_dir,
                    redirect_stdout_to_stderr=bool(options.agent),
                )
                ov_summary = summarize_overview(json.loads(ov_path.read_text()))
                write_json(options.out_dir / 'overview_summary.json', ov_summary)
                picked = ov_summary.get('top_kernel')
                if not isinstance(picked, str) or not picked:
                    raise SystemExit('CUPTI Activity overview found no CUDA kernels to target for --kernel auto')
                target_kernel = picked
                if not quiet:
                    print(f'Auto-selected top kernel from overview: {target_kernel}', file=sys.stderr)
            run_runtime_trace(target_kernel, options.target_cmd, splice_config=config, out_dir=options.out_dir,
                              cache_dir=options.cache_dir, **pm_kwargs)  # type: ignore[arg-type]
            out_kwargs: dict[str, bool] = {'emit_pftrace': options.pftrace}
            if options.agent:
                out_kwargs['agent_output'] = True
            if quiet:
                out_kwargs['quiet'] = True
            collect_and_write_outputs(options.out_dir, **out_kwargs)
            return

        if resolved_sites_opt is not None and not options.dry_run:
            check_plan_output(str(resolved_sites_opt), options.out_dir / 'ranks', options.out_dir / 'trace.bin',
                              options.out_dir / 'launch.json', options.out_dir / 'summary.json',
                              options.out_dir / 'pm.json')
        image, plan = resolve_sites(options.cubin, options.kernel, config, marked=options.marked, audit=options.dry_run)
        options.out_dir.mkdir(parents=True, exist_ok=True)
        sites_path = options.out_dir / 'sites.json'
        if options.sites is None or bool(options.ranges or options.marks or options.syncs):
            write_json(sites_path, plan, readable=True)
        if options.marked is not None:
            print(f'AIKET Matched Sites: {json.dumps(plan["matching_summary"])}')
            matched = cast(list[dict[str, object]], plan['sites'])
            review = [site for site in matched if cast(dict[str, object], site['matching'])['needs_review']]
            for site in review:
                print(f'Site needs review: {json.dumps(site)}')
            if options.dry_run:
                print(format_line_site_preview(plan))
            if review and not options.allow_review:
                raise SystemExit(f'Inspect/edit {sites_path} and re-run with --sites {sites_path}, '
                                 'or pass --allow-review to splice the candidate sites.')
        elif options.sites is None and not quiet:
            print(format_line_site_preview(plan))
        elif options.dry_run:
            preview = plan.copy()
            audit_site_ranges(preview, parse_source_rows(image.listing, image.symbol))
            print(format_line_site_preview(preview))
        report = splice_plan(image, plan, config, output, metadata_path)
        if not quiet:
            print(
                f'\nSpliced {output} '
                f'(mode={report.get("analysis_mode", "standard")}, '
                f'slots={report["original_slots"]}->{report["new_slots"]}, '
                f'GPR={report["original_register_count"]}->{report["candidate_register_count"]}, '
                f'slab={report["warp_slab_bytes"]}B)'
            )
        if options.dry_run:
            for warning in cast(Sequence[str], report.get('warnings', ())):
                if warning not in cast(Sequence[str], plan.get('warnings', ())):
                    print(f'WARNING: {warning}', file=sys.stderr)
            if 'probe_schedule' in report:
                print(describe_probe_schedule(report))
            return
        if not options.target_cmd:
            raise SystemExit('Provide a target command after -- (or pass --dry-run to inspect placement only)')

    pm_kwargs_p: dict[str, object] = {}
    if options.pm:
        pm_metrics = [m.strip() for m in options.pm_metrics.split(',') if m.strip()] if options.pm_metrics else None
        pm_kwargs_p = dict(pm_enabled=True, pm_interval_ns=options.pm_interval_ns,
                           pm_metrics=pm_metrics, pm_preset=options.pm_preset)
    if options.skip_launches:
        pm_kwargs_p['skip_launches'] = options.skip_launches
    run_standalone_profile(output, metadata_path, options.target_cmd, out_dir=options.out_dir,
                           cache_dir=options.cache_dir, **pm_kwargs_p)  # type: ignore[arg-type]
    out_kwargs_p: dict[str, bool] = {'emit_pftrace': options.pftrace}
    if options.agent:
        out_kwargs_p['agent_output'] = True
    if quiet:
        out_kwargs_p['quiet'] = True
    collect_and_write_outputs(options.out_dir, **out_kwargs_p)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog='aiket', description=__doc__,
    )
    try:
        release = metadata.version('aiket')
    except metadata.PackageNotFoundError:
        release = '0.0.1'
    parser.add_argument('-V', '--version', action='version', version=f'%(prog)s {release}')
    sub = parser.add_subparsers(dest='command', required=True,
                                metavar='{trace,splice,match,profile,decode,show,compare,merge,export,ui,report,inspect}')

    p_splice = sub.add_parser('splice', allow_abbrev=False, help='Splice standalone SM-clock tracer into U.cubin')
    p_splice.add_argument('original', type=Path, help='Unmarked original cubin U')
    p_splice.add_argument('sites', type=Path, help='sites.json generated by aiket match or authored manually')
    p_splice.add_argument('-o', '--output', type=Path, required=True, help='Output patched cubin')
    p_splice.add_argument('--capacity', type=int, default=64, help='Records per warp')
    p_match = sub.add_parser('match', help='Deterministically match marker sites from M.cubin onto U.cubin')
    p_match.add_argument('original', type=Path, help='Unmarked clean cubin U')
    p_match.add_argument('marked', type=Path, help='Marked cubin M (aiket_markers.cuh)')
    p_match.add_argument('-o', '--output', type=Path, required=True, help='Output sites.json')
    p_match.add_argument('--kernel', type=str, default=None, help='Kernel name (auto-detected if single)')

    p_decode = sub.add_parser('decode', help='Decode binary standalone trace buffer and calibrate SM clocks')
    p_decode.add_argument('trace', type=Path, help='Trace directory or raw .bin/.bin.gz')
    p_decode.add_argument('positional_meta', type=Path, nargs='?', help='Splice report for a raw buffer')
    p_decode.add_argument('--meta', type=Path)
    p_decode.add_argument('--launch', type=Path)
    p_decode.add_argument('--grid', type=int, nargs=3, metavar=('GX', 'GY', 'GZ'))
    p_decode.add_argument('--cluster', type=int, nargs=3, metavar=('CX', 'CY', 'CZ'))
    p_decode.add_argument('--block', type=int, nargs=3, metavar=('BX', 'BY', 'BZ'))
    p_decode.add_argument('--sm-clock-mhz', type=float, help='Fallback SM clock rate for a single capture')
    p_decode.add_argument('--pftrace', type=Path)
    p_decode.add_argument('--summary', type=Path, nargs='?', help='Print compact statistics or write them to FILE')
    p_decode.set_defaults(ui_json=None)

    p_export = sub.add_parser('export', help='Export a capture to Perfetto, decoded JSON, or hierarchical UI JSON')
    p_export.add_argument('trace', type=Path, help='Trace directory')
    p_export.add_argument('-o', '--output', dest='pftrace', type=Path, help='Binary .pftrace or .pftrace.gz')
    p_export.add_argument('--ui-json', type=Path, metavar='FILE',
                          help='Write hierarchical Rank->SM(lanes)->CTA->Warp + SASS boundary + PM JSON for visualization frontends')
    p_export.set_defaults(summary=None, sm_clock_mhz=None, cluster=None)
    for command in (p_decode, p_export):
        command.add_argument('--json', type=Path, help='Write selected ranges and lifetimes to FILE')
        command.add_argument('--cta', type=parse_cta, metavar='X,Y,Z')
        command.add_argument('--sm', type=int)
        command.add_argument('--include-events', action='store_true', help='Include raw event rows in decoded JSON')

    p_ui = sub.add_parser('ui', help='Open the local timeline viewer and drop in capture folders')
    p_ui.add_argument('inputs', nargs='*', type=Path, metavar='TRACE',
                      help='Capture folders or .aiket.jsonl.gz files to open on startup')
    p_ui.add_argument('--port', type=int, default=0, help='Loopback port (default: choose a free port)')
    p_ui.add_argument('--no-open', action='store_true', help='Print the local URL without launching a browser')
    p_ui.add_argument('--combine', action='store_true',
                      help='Open the initial directories as passes of the same kernel and input')
    p_ui.add_argument('--no-cache', action='store_true',
                      help='Decode every capture again. Do not read or keep decoded captures on disk')

    p_report = sub.add_parser('report', help='Write an HTML report or a compressed trace for aiket ui')
    p_report.add_argument('trace', type=Path, help='Capture directory')
    p_report.add_argument('-o', '--output', type=Path, required=True, help='Output .html or .aiket.jsonl.gz file')
    p_report.add_argument('--title', help='Display name for this report, retaining the original kernel symbol')
    p_report.add_argument('--pass', dest='passes', action='append', default=[], type=Path, metavar='DIR',
                          help='Compare another probe layout of the same kernel and input (repeatable)')
    p_report.add_argument('--compare', type=Path, metavar='CANDIDATE_DIR',
                          help='Embed a candidate capture directory for aligned A/B timeline comparison')
    for command in (p_ui, p_report):
        command.add_argument('--task', dest='tasks', action='append', default=[], metavar='NAME=0xPC-0xPC',
                             help='Label adjacent measured boundaries by resolved original PCs (repeatable)')
        command.add_argument('--task-key', dest='task_keys', action='append', default=[], metavar='MARK',
                             help='Use a marker payload as a unique work ID per rank and local warp (repeat by role)')
        command.add_argument('--task-end', dest='task_ends', action='append', default=[], metavar='PC',
                             type=lambda pc: int(pc, 0),
                             help='Stop keyed work before a recorded original PC, e.g. the CTA epilogue (repeatable)')
        command.add_argument('--task-names', type=Path, metavar='FILE',
                             help='JSON object mapping decimal work IDs to display names')
    p_report.add_argument('--timings', type=Path, metavar='PAIRS.csv',
                          help='Matched whole-kernel timings in uninstrumented_us and instrumented_us columns')
    p_report.add_argument('--cubin', type=Path, metavar='U.cubin',
                          help='Recover original SASS for older captures with a recorded cubin identity')

    p_compare = sub.add_parser('compare', help='Compare two capture directories or summary JSON files')
    p_compare.add_argument('baseline', type=Path)
    p_compare.add_argument('candidate', type=Path)
    p_compare.add_argument('--label-a', default='baseline')
    p_compare.add_argument('--label-b', default='candidate')
    p_compare.add_argument('--rank', type=int, default=None,
                           help='Select a specific rank index on multi-GPU captures (default: slowest rank)')
    p_compare.add_argument('--same-kernel', action='store_true',
                           help='State that both captures are versions of one kernel and show deltas although the symbols differ')
    p_compare.add_argument('--json', action='store_true', help='Print structured comparison JSON')

    p_show = sub.add_parser('show', help='Render terminal latency summary for a decoded or raw trace')
    p_show.add_argument('--brief', action='store_true', help='Print compact JSON for the selected launch or async CTA')
    p_show.add_argument('--agent', action='store_true',
                        help='Print compact ~1.5-2.5 KB Agent bottleneck summary with PM dips, bubbles, async depth and source snippets')
    p_show.add_argument('--stalls', action='store_true',
                        help='Print aggregated pcsamp.json stall-reason histogram and Top-N stalled PCs')
    p_show.add_argument('--phases', action='store_true',
                        help='Print full phase_stats latency table sorted by total_ns')
    p_show.add_argument('--tail', action='store_true',
                        help='Print full launch_tail, work_groups tail/last_exit_ctas, and straggler info')
    p_show.add_argument('--pm-window', metavar='START_US:END_US|tail', default=None,
                        help='Slice aligned pm.json samples over START_US:END_US relative to kernel start, or tail')
    p_show.add_argument('--json', action='store_true',
                        help='Print structured JSON for --stalls, --phases, --tail, or --pm-window')
    p_show.add_argument('--rank', type=int, default=None,
                        help='Select a specific rank index for --agent, --pipeline or --async on multi-GPU captures (default: slowest rank)')
    p_show.add_argument('--work-sites', metavar='IDS', help='Group CTAs by hits at these comma-separated ordinary site IDs')
    p_show.add_argument('trace', type=Path, help='Capture directory, decoded .json or raw .bin/.bin.gz trace')
    p_show.add_argument('--meta', type=Path, default=None, help='Metadata JSON (required if trace is raw)')
    p_show.add_argument('--grid', type=int, nargs=3, default=None, metavar=('GX', 'GY', 'GZ'))
    p_show.add_argument('--cluster', type=int, nargs=3, metavar=('CX', 'CY', 'CZ'))
    p_show.add_argument('--block', type=int, nargs=3, default=None, metavar=('BX', 'BY', 'BZ'))
    p_show.add_argument('--peers', type=int, metavar='WARP', help='Compare the selected interval with its warpgroup')
    p_show.add_argument('--select', help='Read the warp rows and time window copied from a report (capture directory)')
    for command in (p_show, p_report, p_export, p_ui):
        binding = command.add_mutually_exclusive_group()
        binding.add_argument('--async', dest='infer_async', action='store_true',
                             help='Infer WGMMA and TMA waits from an automatic capture')
        binding.add_argument('--async-plan', type=Path, help='Supply explicit async site bindings')
    p_report.add_argument('--cta', type=parse_cta, metavar='X,Y,Z', help='Limit the report to one CTA')
    p_show.add_argument('--cta', type=lambda value: value if value == 'tail' else parse_cta(value),
                        metavar='X,Y,Z|tail', help='Select a CTA for --pipeline, --async or --async-plan (tail for pipeline only)')
    p_show.add_argument('--pipeline', action='store_true', help='Append measured SM-cycle lanes for one CTA')
    p_show.add_argument('--warps', metavar='0,4,8', help='Pipeline warp IDs, in display order')
    p_show.add_argument('--window', metavar='START:END', help='SM cycles relative to the first CTA range')
    p_show.add_argument('--width', type=int, help='Maximum pipeline columns (default 72)')
    p_show.add_argument('--visit', type=int, help='Return one zero-based async visit with its producer context')
    p_show.add_argument('--top', type=int, default=5, help='Number of slowest range instances to display')

    p_merge = sub.add_parser('merge', help='Align binary captures on one multi-rank timeline')
    p_merge.add_argument('traces', type=Path, nargs='+', help='Binary capture directories')
    p_merge.add_argument('-o', '--output', '--pftrace', dest='pftrace', type=Path, help='Binary .pftrace or .pftrace.gz')
    p_merge.add_argument('--summary', type=Path, help='Write merged statistics to FILE')
    p_merge.add_argument('--align', choices=('auto', 'none', 'global_timer'), default='auto',
                         help='Use host sync when available, keep timestamps, or subtract a common GPU origin')

    p_prof = sub.add_parser('profile', help='Launch a CUDA command with zero-trampoline CUPTI cubin swap')
    p_prof.add_argument('--cubin', type=Path, required=True, help='Patched standalone cubin')
    p_prof.add_argument('--meta', type=Path, required=True, help='Metadata JSON from aiket splice')
    p_prof.add_argument('--out-dir', '--out', '-o', dest='out_dir', type=Path,
                        default=Path('aiket_profile_out'), help='Output directory')
    p_prof.add_argument('target_cmd', nargs=argparse.REMAINDER, help='Command to run after --')

    p_trace = sub.add_parser(
        'trace', allow_abbrev=False,
        help='Unified one-command workflow: resolve automatic or explicit sites -> splice -> profile',
    )
    p_trace.add_argument('--cubin', type=Path, default=None,
                         help='Unmarked clean cubin U (omit to intercept and auto-splice JIT/loaded cubins at runtime)')
    p_trace.add_argument('--backend', choices=('sass', 'source'), default='sass',
                         help='Insert probes after compilation (default) or build a temporary CUDA source copy')
    build = p_trace.add_mutually_exclusive_group()
    build.add_argument('--nvcc-command', help='Original nvcc command for the source backend, passed as one string')
    build.add_argument('--compile-commands', type=Path, help='Path to compile_commands.json for the source backend')
    p_trace.add_argument('--kernel', type=str, default=None,
                         help='Kernel name (exact/substring in runtime auto-splice mode, or auto to pick top kernel via overview)')
    p_trace.add_argument('--overview', action='store_true',
                         help='Run a zero-patching CUPTI Activity API pass to break down all kernels and inter-kernel gaps')
    p_trace.add_argument('--auto', nargs='?', choices=('cta', 'skeleton', 'async', 'pcsamp'), const='skeleton', default=None,
                         help='Force SASS discovery (cta lifetimes, skeleton ranges, pcsamp-guided ranges, or async boundaries). '
                              'Default: discover AIKET markers, otherwise select safe skeleton sites')
    p_trace.add_argument('--max-auto-ranges', type=int, metavar='N',
                         help='Range budget for --auto skeleton/pcsamp (default 8)')
    p_trace.add_argument('--pcsamp', action='store_true',
                         help='Run a single uninstrumented CUPTI PC Sampling pre-pass to weight automatic probe placement by real hardware stalls and include Top-5 PC stall reasons in --agent')
    p_trace.add_argument('--pcsamp-period', type=int, default=7, metavar='LOG2',
                         help='CUPTI PC Sampling period exponent 2^LOG2 cycles (5..31, default 7 = 128 cycles)')
    p_trace.add_argument('--pcsamp-continuous', action='store_true',
                         help='Use CONTINUOUS PC sampling instead of KERNEL_SERIALIZED (for concurrent multi-stream/multi-GPU launches)')
    p_trace.add_argument('--source', dest='sources', type=Path, action='append', default=[],
                         help='CUDA source file(s) containing stripped AIKET_* macros (auto-discovered from -lineinfo if omitted)')
    p_trace.add_argument('--range', dest='ranges', action='append', default=[],
                         help='Source or PC range: NAME=[FILE:]START[@OCC]-END[@OCC] or NAME=0xSTART-0xEND (repeatable)')
    p_trace.add_argument('--mark', dest='marks', action='append', default=[],
                         help='Point marker: NAME=[FILE:]LINE[@OCC][@addr|@reg=EXPR] or NAME=0xPC[@addr|@reg=EXPR] (repeatable)')
    p_trace.add_argument('--sync', dest='syncs', action='append', default=[],
                         help='Mid-kernel sync anchor: NAME=[FILE:]LINE[@OCC] or NAME=0xPC (repeatable)')
    p_trace.add_argument('--payload', dest='payloads', action='append', default=[],
                         help='Explicit payload override: NAME=R<n>[±A], NAME=R<e>:R<o>[±A], NAME=UR<n>[:UR<o>][±A], or NAME=mem_addr (repeatable)')
    p_trace.add_argument('--marked', type=Path, default=None, help='Optional marked cubin M for AIKET sentinel matching')
    p_trace.add_argument('--allow-review', action='store_true', help='Splice even if marked sites need review')
    p_trace.add_argument('--sites', type=Path, default=None, help='Existing sites.json plan')
    p_trace.add_argument('--capacity', type=int, default=None,
                         help='Records per warp (default: 1024 for implicit skeleton or --auto skeleton/async, 128 otherwise)')
    p_trace.add_argument('--cache-dir', type=Path, default=None,
                         help='Optional cache directory for libaiket_inject.so and runtime auto-spliced cubins')
    p_trace.add_argument('--out-dir', '--out', '-o', dest='out_dir', type=Path,
                         default=Path('aiket_trace_out'), help='Output directory')
    p_trace.add_argument('--dry-run', action='store_true',
                         help='Resolve sites, print Source<->SASS preview, verify splice, and exit without running GPU')
    for command in (p_trace, p_splice):
        command.add_argument('--overflow-mode', choices=('stop', 'ring'), default='stop',
                             help='Slab overflow policy: stop (linear) or ring (circular tail buffer)')
        command.add_argument('--extra-registers', type=parse_extra_registers, default=None,
                             help="Static GPR headroom: 'auto' (0-occupancy-loss plateau, default for immediate/sink/reg-*) or integer")
        command.add_argument('--record-mode', choices=RECORD_MODES, default='timeline',
                             help='Recording mode: timeline (default), reg-sum (0 in-loop STGs, sum_cycles+count at EXIT), or reg-last (last start/end at EXIT)')
        command.add_argument('--native-effects', action='store_true',
                             help='Force nvdisasm --print-life-ranges (auto-enabled on fallback if omitted)')
        command.add_argument(
            '--hw-warpid', action='store_true',
            help='Pack SM90 entry hardware %%warpid (SR_VIRTID) into warp header (+0 GPRs)',
        )
        command.add_argument('--probe-schedule', choices=PROBE_SCHEDULES, default='immediate',
                             help='Experimental SM90 writeback scheduling for eligible arithmetic and BF16 SS HGMMA intervals')
        command.add_argument('--compact-slab', action='store_true',
                             help='Force compact 2-UR + 0-UP power-of-2 aligned slab mode (for controlled A/B tests)')
    for command in (p_trace, p_prof):
        command.add_argument('--pftrace', action='store_true')
        command.add_argument('--agent', action='store_true',
                             help='Suppress verbose terminal tables and print only the compact agent JSON brief')
        command.add_argument('--quiet', action='store_true',
                             help='Suppress placement preview and terminal trace summary output')
        command.add_argument('--pm', action='store_true',
                             help='Enable in-process CUPTI PM Sampling aligned to warp timeline')
        command.add_argument('--pm-preset', choices=PM_PRESETS, default='default',
                             help='CUPTI PM metric preset: default (single-pass hardware-maximized), minimal (4-pipe), or full (multi-launch pass rotation)')
        command.add_argument('--pm-interval-ns', type=int, default=1000, metavar='NS',
                             help='CUPTI PM Sampling interval in nanoseconds (default 1000 = 1 MHz)')
        command.add_argument('--pm-metrics', type=str, default=None, metavar='M1,M2,...',
                             help='Override comma-separated single-pass CUPTI PM metric names (overrides --pm-preset)')
        command.add_argument('--skip-launches', type=int, default=0, metavar='N',
                             help='Skip capturing/sampling the first N launches of the target kernel (lets one-time splice/CUPTI init finish on warmup)')
    p_trace.add_argument('target_cmd', nargs=argparse.REMAINDER, help='Command to run after --')

    p_inspect = sub.add_parser('inspect', help='Map source lines to SASS instruction categories (SFU/ALU/WGMMA/TMA) and PC stalls')
    p_inspect.add_argument('target', type=Path, help='Compiled .cubin file or AIKET capture directory')
    p_inspect.add_argument('--kernel', help='Target kernel symbol (auto-discovered for single-kernel cubins or captures)')
    p_inspect.add_argument('--file', dest='file_filter', help='Filter source blocks whose path contains SUBSTR')
    p_inspect.add_argument('--kind', help=f'Comma-separated instruction categories to keep ({",".join(INSPECT_KINDS)})')
    p_inspect.add_argument('--uncovered', action='store_true', help='Only show blocks not covered by existing sites')
    p_inspect.add_argument('--gap-lines', type=int, default=3, help='Max source line gap merged into one block (default 3)')
    p_inspect.add_argument('--top', type=int, default=20, help='Maximum number of source blocks to show (0 = all)')
    p_inspect.add_argument('--by-sass', action='store_true', help='Group by contiguous SASS semantic blocks instead of source lines (automatic when no -lineinfo is present)')
    p_inspect.add_argument('--pc', metavar='START-END', default=None,
                           help='Inspect SASS instructions inside a PC range (e.g. 0x21500-0x21910)')
    p_inspect.add_argument('--around', metavar='PC', default=None,
                           help='Inspect SASS instructions around a single PC (e.g. 0x21600)')
    p_inspect.add_argument('--window', type=int, default=20, metavar='N',
                           help='Number of instructions before/after --around PC (default 20)')
    p_inspect.add_argument('--json', action='store_true', help='Print structured JSON output')

    p_rt = sub.add_parser('_runtime_splice')
    p_rt.add_argument('--cubin', type=Path, required=True)
    p_rt.add_argument('--kernel', type=str, required=True)
    p_rt.add_argument('--config', type=Path, required=True)
    p_rt.add_argument('--out-cubin', type=Path, required=True)
    p_rt.add_argument('--out-meta', type=Path, required=True)

    options = parser.parse_args(argv or ['--help'])
    if options.command in ('ui', 'report'):
        unwind_on_signals()
    if options.command == 'ui':
        from .views.decoded import DecodeOptions, user_cache
        from .views.server import serve

        if options.combine and len(options.inputs) < 2:
            parser.error('--combine needs at least two startup directories')
        if (options.task_ends or options.task_names) and not options.task_keys:
            parser.error('--task-end and --task-names require --task-key')
        if not 0 <= options.port <= 65535:
            parser.error('--port must be in 0..65535')
        try:
            serve(options.inputs, port=options.port, open_browser=not options.no_open, combine=options.combine,
                  options=DecodeOptions(options.infer_async, options.async_plan, tuple(options.tasks),
                                        tuple(options.task_keys), tuple(options.task_ends), options.task_names),
                  cache=None if options.no_cache else user_cache())
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if options.command == 'show':
        if options.top < 0:
            parser.error('--top cannot be negative')
        postmortem_flags = [options.stalls, options.phases, options.tail, options.pm_window is not None]
        if sum(bool(f) for f in postmortem_flags) > 1:
            parser.error('Use only one of --stalls, --phases, --tail, or --pm-window at a time')
        if any(postmortem_flags) and (options.agent or options.brief or options.pipeline or options.select
                                      or options.visit is not None or options.peers is not None
                                      or options.infer_async or options.async_plan or options.work_sites is not None):
            parser.error('Use --stalls, --phases, --tail, or --pm-window as a standalone show query')
        if options.agent and (options.brief or options.pipeline or options.select or options.visit is not None
                              or options.peers is not None or options.infer_async or options.async_plan
                              or options.work_sites is not None):
            parser.error('Use --agent as a standalone show query (optionally with --rank and --top)')
        if (options.brief or options.work_sites is not None) and (
                options.pipeline or options.select or options.visit is not None or options.peers is not None):
            parser.error('Use --brief or --work-sites separately from pipeline, selection and visit detail')
        if options.work_sites is not None and (options.infer_async or options.async_plan):
            parser.error('--work-sites selects a launch, not an async visit')
    if options.command in ('trace', 'profile') and options.target_cmd[:1] == ['--']:
        options.target_cmd = options.target_cmd[1:]
    if options.command in ('trace', 'profile') and options.skip_launches < 0:
        parser.error('--skip-launches cannot be negative')
    if options.command == 'compare':
        try:
            summary_a = load_decoded_or_raw(options.baseline)
            summary_b = load_decoded_or_raw(options.candidate)
            resolved_a, rank_a, dev_a, multi_a = resolve_rank_summary(summary_a, options.label_a, rank=options.rank)
            resolved_b, rank_b, dev_b, multi_b = resolve_rank_summary(summary_b, options.label_b, rank=options.rank)
            pc_stalls_a = pc_stalls_b = None
            reports: dict[str, Mapping[str, object] | None] = dict(a=None, b=None)
            for side_path, resolved, sel_rank, sel_dev, is_multi, slot in (
                (options.baseline, resolved_a, rank_a, dev_a, multi_a, 'a'),
                (options.candidate, resolved_b, rank_b, dev_b, multi_b, 'b'),
            ):
                if side_path.is_dir():
                    patched_meta = side_path / 'patched.json'
                    report = json.loads(patched_meta.read_text()) if patched_meta.is_file() else {}
                    reports[slot] = report if isinstance(report, dict) else None
                    stalls = summarize_pc_stalls(
                        side_path,
                        report if isinstance(report, dict) else {},
                        top=5,
                        expected_kernel=str(resolved.get('kernel')) if isinstance(resolved.get('kernel'), str) else None,
                        expected_rank=sel_rank,
                        expected_device=sel_dev,
                        is_multi_rank=is_multi,
                    )
                    if slot == 'a':
                        pc_stalls_a = stalls
                    else:
                        pc_stalls_b = stalls
            sel_ranks = dict(a=rank_a, b=rank_b) if (multi_a or multi_b or options.rank is not None) else None
            diff = compare_traces(
                resolved_a, resolved_b, options.label_a, options.label_b,
                selected_ranks=sel_ranks, pc_stalls_a=pc_stalls_a, pc_stalls_b=pc_stalls_b,
                report_a=reports['a'], report_b=reports['b'], same_kernel=options.same_kernel,
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(diff, indent=2) if options.json else format_comparison(diff))
        return
    if options.command == 'show' and options.agent:
        try:
            print(format_agent_summary(build_agent_summary(options.trace, rank=options.rank, top=options.top)))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if options.command == 'show' and options.stalls:
        try:
            stalls_data = build_stalls_query(options.trace, rank=options.rank, top=options.top if options.top != 5 else 15)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(stalls_data, indent=2) if options.json else format_stalls_query(stalls_data))
        return
    if options.command == 'show' and options.phases:
        try:
            phases_data = build_phases_query(options.trace, rank=options.rank, top=0 if options.top == 5 else options.top)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(phases_data, indent=2) if options.json else format_phases_query(phases_data))
        return
    if options.command == 'show' and options.tail:
        try:
            tail_data = build_tail_query(options.trace, rank=options.rank, top=10 if options.top == 5 else options.top)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(tail_data, indent=2) if options.json else format_tail_query(tail_data))
        return
    if options.command == 'show' and options.pm_window is not None:
        try:
            pm_win_data = build_pm_window_query(options.trace, options.pm_window, rank=options.rank)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(pm_win_data, indent=2) if options.json else format_pm_window_query(pm_win_data))
        return
    if options.command == 'show' and options.pipeline:
        if options.select or options.peers is not None or options.async_plan or options.infer_async or options.visit is not None:
            parser.error('--pipeline requires a standalone show query')
        if options.meta is not None or options.grid is not None or options.block is not None:
            parser.error('--pipeline cannot be combined with --meta, --grid or --block')
        if not options.trace.is_dir():
            parser.error('--pipeline requires a capture directory')
        try:
            warps = [int(w) for w in options.warps.split(',')] if options.warps is not None else None
            if options.window is None:
                window = None
            else:
                start, end = map(int, options.window.split(':'))
                window = start, end
        except ValueError:
            parser.error('Expected --warps 0,4,8 and --window START:END in integer cycles')
        try:
            selected = captures_from_dir(options.trace)
            saved = options.trace / 'summary.json'
            cached = json.loads(saved.read_text()) if saved.is_file() and not options.cluster else {}
            if len(selected) > 1:
                merged_cached = cached if cached.get('kind') == 'merged_multi_gpu_trace' else None
                focus_idx, capture = select_target_capture(selected, rank=options.rank, merged=merged_cached)
                cached_rank = (cast(dict[str, object], cast(list[object], merged_cached['ranks'])[focus_idx])
                               if merged_cached is not None else {})
            else:
                capture = selected[0]
                cached_rank = cached
            capture.cluster_override = dimensions(options.cluster) if options.cluster else None
            with capture.scan() as scan:
                reusable = 'cta_work' in cached_rank and not observation_filters(cached_rank)
                summary = cached_rank if reusable else collect_trace(scan, launch_meta=capture.launch,
                                                                     pm_data=capture.load_pm())
                work = cast(dict[str, object], summary['cta_work'])
                if options.cta == 'tail':
                    tail = cast(list[dict[str, Dimensions]], work['equal_work_tail'])
                    selected_cta = tail[0]['cta_id'] if tail else None
                else:
                    selected_cta = options.cta or cast(Dimensions | None, work['median_active_cta'])
                if selected_cta is None:
                    parser.error('No active CTA with recorded ranges')
                view = build_pipeline_view(scan, dimensions(selected_cta), warps, window,
                                           72 if options.width is None else options.width)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(format_trace_summary(summary, top_slowest=options.top), format_pipeline_ascii(view), sep='\n\n')
        return
    if options.command == 'show' and (options.cta == 'tail' or options.warps is not None or
                                      options.window is not None or options.width is not None):
        parser.error('--cta tail, --warps, --window and --width require --pipeline')
    if options.command == 'report':
        try:
            timings = paired_timings(options.timings) if options.timings else None
            if options.cubin:
                sass = recover_instruction_table(options.cubin, json.loads((options.trace / 'patched.json').read_text()))
            else:
                sass = None
            export_report(options.trace, options.output, cta=options.cta, infer_async=options.infer_async,
                          async_plan=options.async_plan, timings=timings, sass=sass, title=options.title,
                          passes=options.passes, tasks=options.tasks, task_keys=options.task_keys,
                          task_ends=options.task_ends, task_names=options.task_names, compare=options.compare,
                          processes=DECODE_PROCESSES)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
        print(json.dumps(dict(report=str(options.output), perturbation=timings)) if timings else f'Wrote {options.output}')
        return
    if options.command in ('show', 'export') and (options.infer_async or options.async_plan is not None):
        if options.command == 'show' and (options.select or options.peers is not None):
            parser.error('Use --cta and --visit for async queries')
        if options.command == 'export' and (options.sm is not None or options.include_events):
            parser.error('Async export uses one whole CTA. Use --cta to select it')
        try:
            if options.command == 'show' and options.trace.is_file():
                selected = [read_capture(options.trace, meta=options.meta, grid=options.grid, block=options.block)]
            else:
                selected = captures_from_dir(options.trace)
            if len(selected) > 1:
                saved = options.trace / 'summary.json'
                merged_cached = json.loads(saved.read_text()) if saved.is_file() else None
                if not isinstance(merged_cached, Mapping) or merged_cached.get('kind') != 'merged_multi_gpu_trace':
                    merged_cached = None
                _, chosen_capture = select_target_capture(selected, rank=getattr(options, 'rank', None),
                                                          merged=merged_cached)
            else:
                chosen_capture = selected[0]
            with chosen_capture.scan() as scan:
                try:
                    bindings = Plan(scan, options.async_plan)
                except (KeyError, TypeError) as error:
                    parser.error(f'Invalid async bindings in {options.async_plan or options.trace}: {error}')
                analysis = select_cta(scan, bindings, options.cta)
                if options.command == 'show':
                    if options.brief:
                        waits = summarize_async_waits(analysis)
                        print(json.dumps(dict(version=1, cta=analysis.cta, selection=analysis.selection,
                                              inference=analysis.inference, findings=analysis.findings, health=analysis.health,
                                              unseen_sites=analysis.unseen_sites,
                                              tracks=sorted({str(row['track']) for row in waits}),
                                              visits=len(analysis.visits), wait_summary=waits[:options.top],
                                              omitted=max(0, len(waits) - options.top))))
                    elif options.visit is None:
                        print(json.dumps({'wait_summary': summarize_async_waits(analysis), **asdict(analysis)}, indent=2))
                    elif 0 <= options.visit < len(analysis.visits):
                        visit = analysis.visits[options.visit]
                        print(json.dumps({
                            'backend': analysis.backend, 'cta': analysis.cta, 'selection': analysis.selection, 'sites': analysis.sites,
                            'origin': analysis.origin, 'health': analysis.health, 'findings': analysis.findings,
                            'inference': analysis.inference, 'visit': asdict(visit),
                            'dependencies': [asdict(edge) for edge in visit.dependencies()],
                        }, indent=2))
                    else:
                        parser.error(f'Expected a zero-based visit among {len(analysis.visits)} resolved visits')
                    return
                if options.pftrace is None:
                    if options.json is None:
                        parser.error('export requires -o FILE or --json FILE')
                else:
                    with packet_stream(options.pftrace) as stream:
                        writer = TrackWriter(stream)
                        writer.scan(scan, analysis.cta, None, None, 0, None)
                        writer.async_tracks(analysis)
                if options.json is None:
                    return
                write_json(options.json, asdict(analysis))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    elif options.command == 'show' and (options.cta is not None or options.visit is not None):
        parser.error('--cta and --visit on show require --async or --async-plan')
    elif options.command in ('splice', 'trace'):
        try:
            instrument(options)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    elif options.command == 'match':
        plan = match_cubin_files(options.original, options.marked, options.output, kernel=options.kernel)
        print(json.dumps({
            'output': str(options.output),
            'kernel': plan['kernel'],
            'matching_summary': plan['matching_summary'],
        }, indent=2))
    elif options.command in ('decode', 'export'):
        export_capture(options)
    elif options.command == 'show' and options.select is not None:
        try:
            selection = read_selection(options.trace, options.select, peer_warp=options.peers)
        except ValueError as error:
            parser.error(str(error))
        else:
            print(json.dumps(selection, indent=2))
    elif options.command == 'show' and options.peers is not None:
        parser.error('--peers requires --select with the endpoints of one interval')
    elif options.command == 'show':
        try:
            sites = None if options.work_sites is None else {int(i) for i in options.work_sites.split(',')}
            decoded = load_decoded_or_raw(
                options.trace, meta=options.meta, work_sites=sites, top_k=max(10, options.top),
                grid=tuple(options.grid) if options.grid else None,
                block=tuple(options.block) if options.block else None,
                cluster=tuple(options.cluster) if options.cluster else None,
            )
        except json.JSONDecodeError:
            raise
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if options.brief:
            print(json.dumps(brief_summary(decoded, options.top)))
        else:
            print(format_trace_summary(decoded, top_slowest=options.top))
    elif options.command == 'merge':
        captures: list[Capture] = []
        for path in options.traces:
            if not path.is_dir():
                parser.error(f'expected a binary capture directory: {path}')
            else:
                captures.extend(captures_from_dir(path))
        merge_outputs(captures, options.align, options.pftrace, options.summary)
    elif options.command == 'profile':
        prof_kwargs: dict[str, object] = {}
        if options.pm:
            pm_metrics = [m.strip() for m in options.pm_metrics.split(',') if m.strip()] if options.pm_metrics else None
            prof_kwargs.update(pm_enabled=True, pm_interval_ns=options.pm_interval_ns,
                               pm_metrics=pm_metrics, pm_preset=options.pm_preset)
        if options.skip_launches:
            prof_kwargs['skip_launches'] = options.skip_launches
        if options.agent:
            prof_kwargs['redirect_stdout_to_stderr'] = True
        run_standalone_profile(options.cubin, options.meta, options.target_cmd, out_dir=options.out_dir,
                               **prof_kwargs)  # type: ignore[arg-type]
        prof_out_kwargs: dict[str, bool] = {'emit_pftrace': options.pftrace}
        if options.agent:
            prof_out_kwargs['agent_output'] = True
        if options.quiet or options.agent:
            prof_out_kwargs['quiet'] = True
        collect_and_write_outputs(options.out_dir, **prof_out_kwargs)
    elif options.command == 'inspect':
        if options.pc is not None or options.around is not None:
            if options.pc is not None and options.around is not None:
                parser.error('Use only one of --pc or --around')
            try:
                pc_range = parse_pc_range_spec(options.pc) if options.pc is not None else None
                around_pc = int(options.around, 0) if options.around is not None else None
                win = inspect_pc_window(
                    options.target,
                    pc_range=pc_range,
                    around_pc=around_pc,
                    window=options.window,
                    kernel=options.kernel,
                )
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                parser.error(str(error))
            print(json.dumps(win, indent=2) if options.json else format_pc_window(win))
            return
        kind_filter: set[str] | None = None
        if options.kind:
            raw_kinds = {k.strip() for k in options.kind.split(',') if k.strip()}
            unknown = raw_kinds - set(INSPECT_KINDS)
            if unknown:
                parser.error(f'Unknown --kind values {sorted(unknown)}; expected subset of {", ".join(INSPECT_KINDS)}')
            kind_filter = raw_kinds
        try:
            inspected = inspect_target(
                options.target,
                kernel=options.kernel,
                file_filter=options.file_filter,
                kind_filter=kind_filter,
                uncovered_only=options.uncovered,
                gap_lines=options.gap_lines,
                top=options.top,
                by_sass=options.by_sass,
            )
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
        if options.json:
            print(json.dumps(inspected, indent=2))
        else:
            print(format_inspect_table(inspected))
    elif options.command == '_runtime_splice':
        execute_runtime_splice(
            options.cubin,
            options.kernel,
            options.config,
            options.out_cubin,
            options.out_meta,
        )
    else:
        raise SystemExit(f'Unknown subcommand: {options.command}')


if __name__ == '__main__':
    main()
