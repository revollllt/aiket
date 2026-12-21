"""AIKET CLI for capturing, inspecting and comparing GPU kernel traces."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
from typing import cast

from .async_trace import Plan, select_cta, summarize_async_waits
from .auto_sites import discover_auto_sites
from .calibration import DEFAULT_SM_CLOCK_MHZ
from .compare import compare_traces, format_comparison
from .decode import (
    Capture, Dimensions, captures_from_dir, collect_trace, dimensions, load_trace, summarize_captures, write_json,
)
from .diagnostics import build_pipeline_view, describe_probe_schedule, observation_filters
from .lineinfo import line_info_listing, parse_source_rows
from .lines import (
    RangeAudit,
    audit_site_ranges,
    format_line_site_preview,
    parse_point_spec,
    parse_range_spec,
    resolve_line_sites,
    resolve_source_marker_sites,
)
from .match import match_cubin_files
from .pftrace import TrackWriter, packet_stream, write_aligned_captures
from .profile import (
    SpliceConfig, default_trace_capacity, execute_runtime_splice, run_runtime_trace, run_standalone_profile,
)
from .report import export_report, paired_timings, read_selection
from .show import format_merged_summary, format_pipeline_ascii, format_trace_summary, load_decoded_or_raw
from .sites import MAX_STANDALONE_SITES
from .standalone import PROBE_SCHEDULES, optimize_standalone, recover_instruction_table


def collect_and_write_outputs(out_dir: Path, *, emit_pftrace: bool = False) -> dict[str, object]:
    """Finalize the injector's rank files and render the requested views."""
    trace_bin = out_dir / 'trace.bin'
    launch_meta = out_dir / 'launch.json'
    ranks_dir = out_dir / 'ranks'
    captures = captures_from_dir(out_dir)
    report = captures[0].report
    for warning in cast(Sequence[str], report.get('warnings', ())):
        print(f'WARNING: {warning}', file=sys.stderr)
    for audit in cast(Sequence[RangeAudit], report.get('range_audits', ())):
        for warning in audit['warnings']:
            print(f"WARNING: {audit['name']}: {warning}", file=sys.stderr)
    if len(captures) > 1:
        # The injector also writes a shared root file. Alias a complete rank
        # there so the root pair is consistent and consumes no extra slabs.
        first = captures[0].path
        for source, dest in ((first, trace_bin), (ranks_dir / f'launch_{first.stem[6:]}.json', launch_meta)):
            dest.unlink(missing_ok=True)
            dest.hardlink_to(source)
        summary = summarize_captures(captures)
        if emit_pftrace:
            write_aligned_captures(captures, summary, out_dir / 'trace.pftrace')
    else:
        capture = captures[0]
        if capture.path != trace_bin:
            capture.path.replace(trace_bin)
            (ranks_dir / f'launch_{capture.path.stem[6:]}.json').replace(launch_meta)
            capture.path = trace_bin
        with capture.scan() as scan:
            summary = collect_trace(scan, launch_meta=capture.launch)
            if emit_pftrace:
                with packet_stream(out_dir / 'trace.pftrace') as stream:
                    TrackWriter(stream).scan(scan, None, None, None, 0, None)
    write_json(out_dir / 'summary.json', summary)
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
    if options.command == 'export' and options.pftrace is None and options.json is None:
        raise SystemExit('export requires -o FILE or --json FILE')
    cluster = tuple(options.cluster) if options.cluster is not None else None
    if path.is_dir():
        captures = captures_from_dir(path)
        for capture in captures:
            capture.cluster_override = cluster
        multi_rank = len(captures) > 1
        if multi_rank and options.sm_clock_mhz is not None:
            raise SystemExit('Select one rank buffer with --meta and --launch for a clock override')
        if multi_rank:
            if options.json is not None:
                write_json(options.json, load_trace(path, cluster=cluster, cta=options.cta, sm=options.sm,
                                                    include_events=options.include_events))
                print(f'Wrote debug JSON for {captures[0].path} to {options.json}')
            if options.command == 'decode' or options.pftrace is not None:
                merge_outputs(captures, 'auto', options.pftrace, options.summary, cta=options.cta, sms=sms)
            return
        capture = captures[0]
    elif options.command == 'export':
        raise SystemExit(f'Expected a binary capture directory: {path}')
    else:
        meta = options.meta or options.positional_meta or path.with_name('patched.json')
        launch_path = options.launch or path.with_name('launch.json')
        launch = json.loads(launch_path.read_text()) if launch_path.exists() or options.launch else {}
        for key, value in (('grid', options.grid), ('block', options.block)):
            if value is not None:
                launch[key] = value
            elif key not in launch:
                raise SystemExit(f'Provide --launch FILE or --{key} for {path}')
        capture = Capture(path, json.loads(meta.read_text()), launch, cluster)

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
                                  launch_meta=capture.launch, cta_filter=options.cta, sm_filter=sms)
    if options.json is not None and trace is not None:
        write_json(options.json, trace)
    if options.summary is not None and trace is not None:
        write_json(options.summary, {k: v for k, v in trace.items() if k not in ('events', 'ranges', 'warp_lifetimes')})
    if options.command != 'export' and trace is not None:
        print(format_trace_summary(trace))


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
                                metavar='{trace,splice,match,profile,decode,show,compare,merge,export,report}')

    p_splice = sub.add_parser('splice', allow_abbrev=False, help='Splice standalone SM-clock tracer into U.cubin')
    p_splice.add_argument('original', type=Path, help='Unmarked original cubin U')
    p_splice.add_argument('sites', type=Path, help='sites.json generated by aiket match or authored manually')
    p_splice.add_argument('-o', '--output', type=Path, required=True, help='Output patched cubin')
    p_splice.add_argument('--capacity', type=int, default=64, help='Records per warp')
    p_splice.add_argument('--overflow-mode', choices=('stop', 'ring'), default='stop',
                          help='Slab overflow policy: stop (linear) or ring (circular tail buffer)')
    p_splice.add_argument('--extra-registers', type=int, default=0, help='Optional static GPR increase')
    p_splice.add_argument('--native-effects', action='store_true', help='Use nvdisasm --print-life-ranges 4-bank table')
    p_splice.add_argument(
        '--hw-warpid', action='store_true',
        help='Pack SM90 entry hardware %%warpid (SR_VIRTID) into warp header (+0 GPRs)',
    )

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

    p_export = sub.add_parser('export', help='Export a capture to Perfetto or decoded JSON')
    p_export.add_argument('trace', type=Path, help='Trace directory')
    p_export.add_argument('-o', '--output', dest='pftrace', type=Path, help='Binary .pftrace or .pftrace.gz')
    p_export.set_defaults(summary=None, sm_clock_mhz=None, cluster=None)
    for command in (p_decode, p_export):
        command.add_argument('--json', type=Path, help='Write selected ranges and lifetimes to FILE')
        command.add_argument('--cta', type=parse_cta, metavar='X,Y,Z')
        command.add_argument('--sm', type=int)
        command.add_argument('--include-events', action='store_true', help='Include raw event rows in decoded JSON')

    p_report = sub.add_parser('report', help='Write a standalone interactive HTML report')
    p_report.add_argument('trace', type=Path, help='Capture directory')
    p_report.add_argument('-o', '--output', type=Path, required=True, help='Output .html file')
    p_report.add_argument('--timings', type=Path, metavar='PAIRS.csv',
                          help='Matched whole-kernel timings in uninstrumented_us and instrumented_us columns')
    p_report.add_argument('--cubin', type=Path, metavar='U.cubin',
                          help='Recover original SASS for older captures with a recorded cubin identity')

    p_compare = sub.add_parser('compare', help='Compare two capture directories or summary JSON files')
    p_compare.add_argument('baseline', type=Path)
    p_compare.add_argument('candidate', type=Path)
    p_compare.add_argument('--label-a', default='baseline')
    p_compare.add_argument('--label-b', default='candidate')
    p_compare.add_argument('--json', action='store_true', help='Print structured comparison JSON')

    p_show = sub.add_parser('show', help='Render terminal latency summary for a decoded or raw trace')
    p_show.add_argument('trace', type=Path, help='Capture directory, decoded .json or raw .bin/.bin.gz trace')
    p_show.add_argument('--meta', type=Path, default=None, help='Metadata JSON (required if trace is raw)')
    p_show.add_argument('--grid', type=int, nargs=3, default=None, metavar=('GX', 'GY', 'GZ'))
    p_show.add_argument('--cluster', type=int, nargs=3, metavar=('CX', 'CY', 'CZ'))
    p_show.add_argument('--block', type=int, nargs=3, default=None, metavar=('BX', 'BY', 'BZ'))
    p_show.add_argument('--peers', type=int, metavar='WARP', help='Compare the selected interval with its warpgroup')
    p_show.add_argument('--select', help='Read the warp rows and time window copied from a report (capture directory)')
    for command in (p_show, p_report, p_export):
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
                         help='Kernel name (exact or substring in runtime auto-splice mode; auto-detected if single in --cubin)')
    p_trace.add_argument('--auto', nargs='?', choices=('cta', 'skeleton', 'async'), const='skeleton', default=None,
                         help='Trace CTA lifetimes plus automatic ranges (skeleton), async boundaries (async), or lifetimes only (cta)')
    p_trace.add_argument('--max-auto-ranges', type=int, metavar='N',
                         help='Range budget for --auto skeleton (default 8)')
    p_trace.add_argument('--source', dest='sources', type=Path, action='append', default=[],
                         help='CUDA source file(s) containing stripped AIKET_* macros (auto-discovered from -lineinfo if omitted)')
    p_trace.add_argument('--range', dest='ranges', action='append', default=[],
                         help='Source line range: NAME=[FILE:]START[@OCC]-END[@OCC] (repeatable)')
    p_trace.add_argument('--mark', dest='marks', action='append', default=[],
                         help='Source point marker: NAME=[FILE:]LINE[@OCC] (repeatable)')
    p_trace.add_argument('--sync', dest='syncs', action='append', default=[],
                         help='Mid-kernel sync anchor: NAME=[FILE:]LINE[@OCC] (repeatable)')
    p_trace.add_argument('--payload', dest='payloads', action='append', default=[],
                         help='Explicit register payload override: NAME=R<n>[±A] or NAME=UR<n>[±A] (repeatable)')
    p_trace.add_argument('--marked', type=Path, default=None, help='Optional marked cubin M for AIKET sentinel matching')
    p_trace.add_argument('--allow-review', action='store_true', help='Splice even if marked sites need review')
    p_trace.add_argument('--sites', type=Path, default=None, help='Existing sites.json plan')
    p_trace.add_argument('--capacity', type=int, default=None,
                         help='Records per warp (default: 1024 for --auto skeleton/async, 128 otherwise)')
    p_trace.add_argument('--overflow-mode', choices=('stop', 'ring'), default='stop',
                         help='Slab overflow policy: stop (linear) or ring (circular tail buffer)')
    p_trace.add_argument('--extra-registers', type=int, default=0, help='Optional static GPR increase')
    p_trace.add_argument('--native-effects', action='store_true',
                         help='Force nvdisasm --print-life-ranges (auto-enabled on fallback if omitted)')
    p_trace.add_argument(
        '--hw-warpid', action='store_true',
        help='Pack SM90 entry hardware %%warpid (SR_VIRTID) into warp header (+0 GPRs)',
    )
    p_trace.add_argument('--cache-dir', type=Path, default=None,
                         help='Optional cache directory for libaiket_inject.so and runtime auto-spliced cubins')
    p_trace.add_argument('--out-dir', '--out', '-o', dest='out_dir', type=Path,
                         default=Path('aiket_trace_out'), help='Output directory')
    p_trace.add_argument('--dry-run', action='store_true',
                         help='Resolve sites, print Source<->SASS preview, verify splice, and exit without running GPU')
    for command in (p_trace, p_splice):
        command.add_argument('--probe-schedule', choices=PROBE_SCHEDULES, default='immediate',
                             help='Experimental SM90 writeback scheduling for eligible arithmetic and BF16 SS HGMMA intervals')
    for command in (p_trace, p_prof):
        command.add_argument('--pftrace', action='store_true')
    p_trace.add_argument('target_cmd', nargs=argparse.REMAINDER, help='Command to run after --')

    p_rt = sub.add_parser('_runtime_splice')
    p_rt.add_argument('--cubin', type=Path, required=True)
    p_rt.add_argument('--kernel', type=str, required=True)
    p_rt.add_argument('--config', type=Path, required=True)
    p_rt.add_argument('--out-cubin', type=Path, required=True)
    p_rt.add_argument('--out-meta', type=Path, required=True)

    options = parser.parse_args(argv or ['--help'])
    if options.command == 'compare':
        try:
            diff = compare_traces(load_decoded_or_raw(options.baseline), load_decoded_or_raw(options.candidate),
                                  options.label_a, options.label_b)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(diff, indent=2) if options.json else format_comparison(diff))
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
            if len(selected) != 1:
                parser.error('--pipeline requires a single capture')
            capture = selected[0]
            capture.cluster_override = dimensions(options.cluster) if options.cluster else None
            with capture.scan() as scan:
                saved = options.trace / 'summary.json'
                cached = json.loads(saved.read_text()) if saved.is_file() and not options.cluster else {}
                reusable = 'cta_work' in cached and not observation_filters(cached)
                summary = cached if reusable else collect_trace(scan, launch_meta=capture.launch)
                work = summary['cta_work']
                if options.cta == 'tail':
                    selected_cta = work['equal_work_tail'][0]['cta_id'] if work['equal_work_tail'] else None
                else:
                    selected_cta = options.cta or work['median_active_cta']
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
                          async_plan=options.async_plan, timings=timings, sass=sass)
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
            selected = captures_from_dir(options.trace)
            if len(selected) != 1:
                parser.error('Select a single capture directory for async analysis')
            with selected[0].scan() as scan:
                try:
                    bindings = Plan(scan, options.async_plan)
                except (KeyError, TypeError) as error:
                    parser.error(f'Invalid async bindings in {options.async_plan or options.trace}: {error}')
                analysis = select_cta(scan, bindings, options.cta)
                if options.command == 'show':
                    if options.visit is None:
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
    elif options.command == 'splice':
        if options.capacity < 1:
            raise SystemExit('--capacity must be a positive integer')
        report = optimize_standalone(
            options.original,
            options.sites,
            options.output,
            capacity=options.capacity,
            extra_registers=options.extra_registers,
            native_effects=True if options.native_effects else None,
            overflow_mode=options.overflow_mode,
            pack_entry_warpid=bool(options.hw_warpid),
            probe_schedule=options.probe_schedule,
        )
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
        decoded = load_decoded_or_raw(
            options.trace,
            meta=options.meta,
            grid=tuple(options.grid) if options.grid is not None else None,
            cluster=tuple(options.cluster) if options.cluster is not None else None,
            block=tuple(options.block) if options.block is not None else None,
        )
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
        cmd = list(options.target_cmd)
        if cmd and cmd[0] == '--':
            cmd = cmd[1:]
        run_standalone_profile(
            options.cubin,
            options.meta,
            cmd,
            out_dir=options.out_dir,
        )
        collect_and_write_outputs(options.out_dir, emit_pftrace=options.pftrace)
    elif options.command == '_runtime_splice':
        execute_runtime_splice(
            options.cubin,
            options.kernel,
            options.config,
            options.out_cubin,
            options.out_meta,
        )
    elif options.command == 'trace':
        options.capacity = default_trace_capacity(options.auto) if options.capacity is None else options.capacity
        if options.capacity < 1:
            raise SystemExit('--capacity must be a positive integer')
        has_line_specs = bool(options.ranges or options.marks or options.syncs)
        has_sources = bool(options.sources)
        explicit_modes = (
            int(has_sources) + int(has_line_specs) + int(options.marked is not None) + int(options.sites is not None)
        )
        if options.auto and (explicit_modes or options.backend == 'source' or options.payloads):
            raise SystemExit('--auto cannot be combined with --source, --range, --mark, --sync, --marked, '
                             '--sites, --payload or --backend source')
        if options.max_auto_ranges is None:
            options.max_auto_ranges = 8
        elif options.auto != 'skeleton':
            raise SystemExit('--max-auto-ranges requires --auto skeleton')
        elif not 1 <= options.max_auto_ranges <= MAX_STANDALONE_SITES // 2:
            raise SystemExit(f'--max-auto-ranges must be in 1..{MAX_STANDALONE_SITES // 2}')
        if explicit_modes > 1:
            raise SystemExit(
                'Specify at most one site source: --source FILE (AIKET_* macros), '
                '--range/--mark/--sync (e.g. --range NAME=FILE:START-END or --mark NAME=FILE:LINE), '
                '--marked M.cubin, or --sites sites.json'
            )
        if options.backend == 'source':
            from .source import build_source_trace

            if options.cubin is None or len(options.sources) != 1:
                raise SystemExit('--backend source requires --cubin U.cubin and one --source kernel.cu')
            if (options.overflow_mode != 'stop' or options.extra_registers or options.native_effects
                    or options.hw_warpid or options.payloads or options.allow_review or options.probe_schedule != 'immediate'):
                raise SystemExit('Source recording supports stop mode and CUDA payload expressions only. '
                                 'Remove SASS-specific options.')
            command = options.target_cmd[1:] if options.target_cmd[:1] == ['--'] else options.target_cmd
            if not options.dry_run and not command:
                raise SystemExit('Provide a target command after --')
            output = options.out_dir / 'patched.cubin'
            if output.resolve() == options.cubin.resolve():
                raise SystemExit('Choose an output directory separate from the input cubin')
            options.out_dir.mkdir(parents=True, exist_ok=True)
            print('Backend: source')
            try:
                report = build_source_trace(options.cubin, options.sources[0], output, kernel=options.kernel,
                                            capacity=options.capacity, nvcc_command=options.nvcc_command,
                                            database=options.compile_commands)
            except (OSError, ValueError) as error:
                raise SystemExit(str(error)) from error
            metadata_path = output.with_suffix('.json')
            write_json(metadata_path, report, readable=True)
            if options.dry_run:
                return
            run_standalone_profile(output, metadata_path, command, out_dir=options.out_dir,
                                   cache_dir=options.cache_dir)
            collect_and_write_outputs(options.out_dir, emit_pftrace=options.pftrace)
            return
        if options.nvcc_command or options.compile_commands:
            raise SystemExit('Build options require --backend source')
        print(f'Backend: sass (capacity={options.capacity}, overflow={options.overflow_mode})')
        if options.cubin is None:
            if options.dry_run:
                raise SystemExit('--dry-run requires --cubin U.cubin (runtime auto-splice intercepts cubins during execution)')
            elif options.marked is not None:
                raise SystemExit('--marked M.cubin requires --cubin U.cubin')
            elif not options.kernel:
                raise SystemExit('Specify --cubin U.cubin (offline splice) or --kernel NAME '
                                 '(exact or substring for runtime auto-splice)')
            cmd = list(options.target_cmd)
            if cmd and cmd[0] == '--':
                cmd = cmd[1:]
            if not cmd:
                raise SystemExit('Provide a target command after --')
            splice_config: SpliceConfig = {
                'auto_mode': options.auto,
                'max_auto_ranges': options.max_auto_ranges,
                'sources': [str(p.resolve()) for p in options.sources],
                'ranges': list(options.ranges),
                'marks': list(options.marks),
                'syncs': list(options.syncs),
                'payloads': list(options.payloads),
                'sites': str(options.sites.resolve()) if options.sites is not None else None,
                'capacity': options.capacity,
                'overflow_mode': options.overflow_mode,
                'extra_registers': options.extra_registers,
                'native_effects': True if options.native_effects else None,
                'pack_entry_warpid': bool(options.hw_warpid),
                'probe_schedule': options.probe_schedule,
            }
            run_runtime_trace(
                options.kernel,
                cmd,
                splice_config=splice_config,
                out_dir=options.out_dir,
                cache_dir=options.cache_dir,
            )
            collect_and_write_outputs(options.out_dir, emit_pftrace=options.pftrace)
            return
        options.out_dir.mkdir(parents=True, exist_ok=True)
        sites_path = options.out_dir / 'sites.json'
        if has_sources or has_line_specs or explicit_modes == 0:
            try:
                if options.auto:
                    plan = discover_auto_sites(options.cubin, mode=options.auto, max_ranges=options.max_auto_ranges,
                                               kernel=options.kernel)
                elif has_line_specs:
                    plan = resolve_line_sites(
                        options.cubin,
                        ranges=[parse_range_spec(spec) for spec in options.ranges],
                        points=([parse_point_spec(spec, 'mark') for spec in options.marks]
                                + [parse_point_spec(spec, 'sync') for spec in options.syncs]),
                        payload_overrides=options.payloads,
                        kernel=options.kernel,
                    )
                else:
                    plan = resolve_source_marker_sites(options.cubin, sources=options.sources,
                                                        payload_overrides=options.payloads, kernel=options.kernel)
            except ValueError as error:
                raise SystemExit(str(error)) from error
            sites_path.write_text(json.dumps(plan, indent=2) + '\n')
            print(format_line_site_preview(plan))
        elif options.marked is not None:
            plan = match_cubin_files(options.cubin, options.marked, sites_path, kernel=options.kernel,
                                     audit_ranges=options.dry_run)
            summary = plan['matching_summary']
            print(f'AIKET Matched Sites: {json.dumps(summary)}')
            matched_sites = cast(list[dict[str, object]], plan['sites'])
            review_sites = [
                site for site in matched_sites if cast(dict[str, object], site['matching'])['needs_review']
            ]
            for site in review_sites:
                print(f'Site needs review: {json.dumps(site)}')
            if options.dry_run:
                print(format_line_site_preview(plan))
            if review_sites and not options.allow_review:
                raise SystemExit(f'Inspect/edit {sites_path} and re-run with --sites {sites_path}, '
                                 'or pass --allow-review to splice the candidate sites.')
        else:
            sites_path = options.sites
            if options.dry_run:
                plan = json.loads(sites_path.read_text())
                rows = parse_source_rows(line_info_listing(options.cubin), str(plan['kernel']))
                audit_site_ranges(plan, rows)
                print(format_line_site_preview(plan))
        patched_cubin = options.out_dir / 'patched.cubin'
        patched_meta = patched_cubin.with_suffix('.json')
        report = optimize_standalone(
            options.cubin,
            sites_path,
            patched_cubin,
            capacity=options.capacity,
            extra_registers=options.extra_registers,
            native_effects=True if options.native_effects else None,
            overflow_mode=options.overflow_mode,
            pack_entry_warpid=bool(options.hw_warpid),
            probe_schedule=options.probe_schedule,
        )
        print(
            f'\nSpliced {patched_cubin} '
            f'(mode={report.get("analysis_mode", "standard")}, '
            f'slots={report["original_slots"]}->{report["new_slots"]}, '
            f'GPR={report["original_register_count"]}->{report["candidate_register_count"]}, '
            f'slab={report["warp_slab_bytes"]}B)'
        )
        if options.dry_run:
            for warning in cast(Sequence[str], report.get('warnings', ())):
                if warning not in plan.get('warnings', ()):
                    print(f'WARNING: {warning}', file=sys.stderr)
            if 'probe_schedule' not in report:
                return
            print(describe_probe_schedule(report))
            return
        cmd = list(options.target_cmd)
        if cmd and cmd[0] == '--':
            cmd = cmd[1:]
        if not cmd:
            raise SystemExit('Provide a target command after -- (or pass --dry-run to inspect placement only)')
        run_standalone_profile(
            patched_cubin,
            patched_meta,
            cmd,
            out_dir=options.out_dir,
            cache_dir=options.cache_dir,
        )
        collect_and_write_outputs(options.out_dir, emit_pftrace=options.pftrace)
    else:
        raise SystemExit(f'Unknown subcommand: {options.command}')


if __name__ == '__main__':
    main()
