"""AIKET CLI: match, splice, profile, decode, and show GPU kernel traces."""
from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import sys
from typing import cast

from . import optimize, optimize_standalone
from .calibration import DEFAULT_SM_CLOCK_MHZ
from .decode import Capture, Dimensions, captures_from_dir, collect_trace, dimensions, load_trace, summarize_captures
from .hw.spec import MachineSpec, load_machine_spec
from .lineinfo import line_info_listing, parse_source_rows
from .lines import (
    audit_site_ranges,
    format_line_site_preview,
    format_span_path_preview,
    parse_point_spec,
    parse_range_spec,
    resolve_line_sites,
    resolve_source_marker_sites,
)
from .match import match_cubin_files
from .pftrace import TrackWriter, packet_stream, write_aligned_captures, write_pftrace_from_dir
from .profile import write_json, SpliceConfig, execute_runtime_splice, run_runtime_trace, run_standalone_profile
from .show import format_merged_summary, format_trace_summary, load_decoded_or_raw

SUBCOMMANDS = frozenset({'trace', 'splice', 'match', 'decode', 'merge', 'export', 'show', 'profile', '_runtime_splice'})


def _run_legacy_positional(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path, help='Unmarked original cubin U')
    parser.add_argument('second', type=Path, help='Marked cubin M (iket backend) or sites.json (standalone backend)')
    parser.add_argument('third', type=Path, nargs='?', default=None, help='sites.json (iket backend)')
    parser.add_argument('-o', '--output', type=Path, required=True, help='Output cubin A; report uses .json')
    parser.add_argument('--backend', choices=('iket', 'standalone'), default='iket')
    parser.add_argument('--capacity', type=int, default=64, help='Records per warp (standalone backend)')
    parser.add_argument('--extra-registers', type=int, default=0, help='Static register increment (standalone backend)')
    parser.add_argument('--native-effects', action='store_true', help='Use nvdisasm --print-life-ranges 4-bank table')
    options = parser.parse_args(argv)
    if options.backend == 'standalone':
        sites_path = options.third if options.third is not None else options.second
        report = optimize_standalone(
            options.original,
            sites_path,
            options.output,
            capacity=options.capacity,
            extra_registers=options.extra_registers,
            native_effects=True if options.native_effects else None,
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
        }))
    else:
        if options.third is None:
            raise SystemExit('iket backend requires: U.cubin M.cubin sites.json -o A.cubin')
        else:
            report = optimize(options.original, options.second, options.third, options.output)
            print(json.dumps({'output': str(options.output),
                              'original_slots': report['original_slots'], 'new_slots': report['new_slots'],
                              'official_metadata_preserved': report['official_metadata_preserved']}))


def parse_cta(value: str) -> Dimensions:
    try:
        return dimensions([int(i) for i in value.split(',')])
    except ValueError as error:
        raise argparse.ArgumentTypeError('expected three integers X,Y,Z') from error


def merge_outputs(captures: list[Capture], align: str, pftrace: Path | None, summary_path: Path | None,
                  *, cta: Dimensions | None = None, sms: set[int] | None = None,
                  include_hw: bool = False, hw_view: bool = False,
                  machine_spec: MachineSpec | None = None, expand_smsp: bool = False) -> None:
    summary = summarize_captures(captures, align, include_hw=include_hw, machine_spec=machine_spec)
    if pftrace is not None:
        write_aligned_captures(
            captures, summary, pftrace, cta, sms,
            hw_view=hw_view, machine_spec=machine_spec, expand_smsp=expand_smsp,
        )
    else:
        pass
    if summary_path is not None:
        write_json(summary_path, summary, readable=True)
    else:
        pass
    print(format_merged_summary(summary))


def export_capture(options: argparse.Namespace) -> None:
    path: Path = options.trace
    sms = None if options.sm is None else {options.sm}
    hw_view = bool(options.hw_view)
    include_hw = bool(options.hw) or hw_view
    machine_spec = load_machine_spec(options.machine) if options.machine is not None else None
    expand_smsp = bool(options.expand_smsp)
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
        if options.json is not None and (multi_rank or options.command == 'export'):
            write_json(options.json, load_trace(path, cluster=cluster, cta=options.cta, sm=options.sm,
                                                include_events=options.include_events,
                                                include_hw=include_hw, machine_spec=machine_spec))
            if multi_rank:
                print(f'Wrote debug JSON for {captures[0].path} to {options.json}')
            else:
                pass
        else:
            pass
        if multi_rank:
            if options.command == 'decode' or options.pftrace is not None:
                merge_outputs(
                    captures, 'auto', options.pftrace, options.summary, cta=options.cta, sms=sms,
                    include_hw=include_hw, hw_view=hw_view, machine_spec=machine_spec, expand_smsp=expand_smsp,
                )
            else:
                pass
            return
        elif options.command == 'export':
            if options.pftrace is not None:
                write_pftrace_from_dir(
                    path, options.pftrace, cluster=cluster, cta=options.cta, sm=options.sm,
                    hw_view=hw_view, machine_spec=machine_spec, expand_smsp=expand_smsp,
                )
            else:
                pass
            return
        else:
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
            else:
                continue
        capture = Capture(path, json.loads(meta.read_text()), launch, cluster)

    clock_mhz = DEFAULT_SM_CLOCK_MHZ if options.sm_clock_mhz is None else options.sm_clock_mhz
    with capture.scan(clock_mhz) as scan:
        if options.pftrace is not None:
            with packet_stream(options.pftrace) as stream:
                TrackWriter(stream).scan(
                    scan, options.cta, sms, None, 0, None,
                    hw_view=hw_view, machine_spec=machine_spec, expand_smsp=expand_smsp,
                )
        else:
            pass
        trace = collect_trace(scan, detailed=options.json is not None,
                              include_events=options.json is not None and options.include_events,
                              launch_meta=capture.launch, cta_filter=options.cta, sm_filter=sms,
                              include_hw=include_hw, machine_spec=machine_spec)
    if options.json is not None:
        write_json(options.json, trace)
    else:
        pass
    if options.summary is not None:
        write_json(options.summary, {k: v for k, v in trace.items() if k not in ('events', 'ranges', 'warp_lifetimes')},
                   readable=True)
    else:
        pass
    print(format_trace_summary(trace))


def _run_subcommand(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog='aiket', description=__doc__,
        epilog='Legacy official-IKET form: aiket U.cubin M.cubin sites.json -o A.cubin',
    )
    try:
        release = metadata.version('aiket')
    except metadata.PackageNotFoundError:
        release = '0.0.1'
    parser.add_argument('-V', '--version', action='version', version=f'%(prog)s {release}')
    sub = parser.add_subparsers(dest='command', required=True,
                                metavar='{trace,splice,match,profile,decode,show,merge,export}')

    p_splice = sub.add_parser('splice', help='Splice standalone SM-clock tracer into U.cubin')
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
        help='Pack SM90 entry hardware %%warpid (SR_VIRTID) into warp header (+0 GPRs) for verified SMSP attribution',
    )

    p_match = sub.add_parser('match', help='Deterministically match marker sites from M.cubin onto U.cubin')
    p_match.add_argument('original', type=Path, help='Unmarked clean cubin U')
    p_match.add_argument('marked', type=Path, help='Marked cubin M (aiket_markers.cuh or iket-cuda)')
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
        command.add_argument('--hw', action='store_true', help='Include Layer 1 hardware-unit and WG skew analysis')
        command.add_argument('--hw-view', action='store_true', help='Emit hardware-unit counter and skew tracks in .pftrace')
        command.add_argument('--machine', type=str, default=None, help='Machine preset name or calibrated MachineSpec JSON')
        command.add_argument('--expand-smsp', action='store_true', help='Always expand all 4 SMSP counter tracks in --hw-view')

    p_show = sub.add_parser('show', help='Render terminal latency summary for a decoded or raw trace')
    p_show.add_argument('trace', type=Path, help='Decoded .json or raw .bin/.bin.gz trace')
    p_show.add_argument('--meta', type=Path, default=None, help='Metadata JSON (required if trace is raw)')
    p_show.add_argument('--grid', type=int, nargs=3, default=None, metavar=('GX', 'GY', 'GZ'))
    p_show.add_argument('--cluster', type=int, nargs=3, metavar=('CX', 'CY', 'CZ'))
    p_show.add_argument('--block', type=int, nargs=3, default=None, metavar=('BX', 'BY', 'BZ'))
    p_show.add_argument('--top', type=int, default=5, help='Number of slowest range instances to display')
    p_show.add_argument('--hw', action='store_true', help='Compute and print Layer 1 hardware-unit and WG skew tables')
    p_show.add_argument('--machine', type=str, default=None, help='Machine preset name or calibrated MachineSpec JSON')

    p_merge = sub.add_parser('merge', help='Align binary captures on one multi-rank timeline')
    p_merge.add_argument('traces', type=Path, nargs='+', help='Binary capture directories')
    p_merge.add_argument('-o', '--output', '--pftrace', dest='pftrace', type=Path, help='Binary .pftrace or .pftrace.gz')
    p_merge.add_argument('--summary', type=Path, help='Write merged statistics to FILE')
    p_merge.add_argument('--align', choices=('auto', 'none', 'global_timer'), default='auto',
                         help='Use host sync when available, keep timestamps, or subtract a common GPU origin')

    p_prof = sub.add_parser('profile', help='Launch a CUDA command with zero-trampoline CUPTI cubin swap')
    p_prof.add_argument('--cubin', type=Path, required=True, help='Patched standalone cubin')
    p_prof.add_argument('--meta', type=Path, required=True, help='Metadata JSON from aiket splice')
    p_prof.add_argument('--out-dir', type=Path, default=Path('aiket_profile_out'), help='Output directory')
    p_prof.add_argument('target_cmd', nargs=argparse.REMAINDER, help='Command to run after --')

    p_trace = sub.add_parser(
        'trace',
        help='Unified one-command workflow: resolve sites (source macros, -lineinfo ranges, M.cubin, or sites.json) -> splice -> profile',
    )
    p_trace.add_argument('--cubin', type=Path, default=None,
                         help='Unmarked clean cubin U (omit to intercept and auto-splice JIT/loaded cubins at runtime)')
    p_trace.add_argument('--kernel', type=str, default=None,
                         help='Kernel name (exact or substring in runtime auto-splice mode; auto-detected if single in --cubin)')
    p_trace.add_argument('--source', dest='sources', type=Path, action='append', default=[],
                         help='CUDA source file(s) containing stripped AIKET_*/IKET_* macros (auto-discovered from -lineinfo if omitted)')
    p_trace.add_argument('--range', dest='ranges', action='append', default=[],
                         help='Source line range: NAME=[FILE:]START[@OCC]-END[@OCC] (repeatable)')
    p_trace.add_argument('--mark', dest='marks', action='append', default=[],
                         help='Source point marker: NAME=[FILE:]LINE[@OCC] (repeatable)')
    p_trace.add_argument('--sync', dest='syncs', action='append', default=[],
                         help='Mid-kernel sync anchor: NAME=[FILE:]LINE[@OCC] (repeatable)')
    p_trace.add_argument('--payload', dest='payloads', action='append', default=[],
                         help='Explicit register payload override: NAME=R<n>[±A] or NAME=UR<n>[±A] (repeatable)')
    p_trace.add_argument('--marked', type=Path, default=None, help='Optional marked cubin M for payload/legacy U<->M matching')
    p_trace.add_argument('--allow-review', action='store_true', help='Splice even if marked sites need review')
    p_trace.add_argument('--sites', type=Path, default=None, help='Existing sites.json plan')
    p_trace.add_argument('--capacity', type=int, default=128, help='Records per warp (default: 128)')
    p_trace.add_argument('--overflow-mode', choices=('stop', 'ring'), default='stop',
                         help='Slab overflow policy: stop (linear) or ring (circular tail buffer)')
    p_trace.add_argument('--extra-registers', type=int, default=0, help='Optional static GPR increase')
    p_trace.add_argument('--native-effects', action='store_true',
                         help='Force nvdisasm --print-life-ranges (auto-enabled on fallback if omitted)')
    p_trace.add_argument(
        '--hw-warpid', action='store_true',
        help='Pack SM90 entry hardware %%warpid (SR_VIRTID) into warp header (+0 GPRs) for verified SMSP attribution',
    )
    p_trace.add_argument('--cache-dir', type=Path, default=None,
                         help='Optional cache directory for libaiket_inject.so and runtime auto-spliced cubins')
    p_trace.add_argument('--out-dir', type=Path, default=Path('aiket_trace_out'), help='Output directory')
    p_trace.add_argument('--dry-run', action='store_true',
                         help='Resolve sites, print Source<->SASS preview, verify splice, and exit without running GPU')
    for command in (p_trace, p_prof):
        command.add_argument('--pftrace', action='store_true')
    p_trace.add_argument('target_cmd', nargs=argparse.REMAINDER, help='Command to run after --')

    p_rt = sub.add_parser('_runtime_splice')
    p_rt.add_argument('--cubin', type=Path, required=True)
    p_rt.add_argument('--kernel', type=str, required=True)
    p_rt.add_argument('--config', type=Path, required=True)
    p_rt.add_argument('--out-cubin', type=Path, required=True)
    p_rt.add_argument('--out-meta', type=Path, required=True)

    options = parser.parse_args(argv)
    if options.command == 'splice':
        report = optimize_standalone(
            options.original,
            options.sites,
            options.output,
            capacity=options.capacity,
            extra_registers=options.extra_registers,
            native_effects=True if options.native_effects else None,
            overflow_mode=options.overflow_mode,
            pack_entry_warpid=bool(options.hw_warpid),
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
    elif options.command == 'show':
        machine_spec = load_machine_spec(options.machine) if options.machine is not None else None
        decoded = load_decoded_or_raw(
            options.trace,
            meta=options.meta,
            grid=tuple(options.grid) if options.grid is not None else None,
            cluster=tuple(options.cluster) if options.cluster is not None else None,
            block=tuple(options.block) if options.block is not None else None,
            include_hw=bool(options.hw) or options.machine is not None,
            machine_spec=machine_spec,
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
        else:
            pass
        run_standalone_profile(
            options.cubin,
            options.meta,
            cmd,
            out_dir=options.out_dir,
            emit_pftrace=options.pftrace,
        )
    elif options.command == '_runtime_splice':
        execute_runtime_splice(
            options.cubin,
            options.kernel,
            options.config,
            options.out_cubin,
            options.out_meta,
        )
    elif options.command == 'trace':
        has_line_specs = bool(options.ranges or options.marks or options.syncs)
        has_sources = bool(options.sources)
        explicit_modes = (
            int(has_sources) + int(has_line_specs) + int(options.marked is not None) + int(options.sites is not None)
        )
        if explicit_modes > 1:
            raise SystemExit(
                'Specify at most one site source: --source FILE, (--range/--mark/--sync), --marked M.cubin, or --sites sites.json'
            )
        else:
            pass
        if options.cubin is None:
            if options.dry_run:
                raise SystemExit('--dry-run requires --cubin U.cubin (runtime auto-splice intercepts cubins during execution)')
            elif options.marked is not None:
                raise SystemExit('--marked M.cubin requires --cubin U.cubin')
            elif not options.kernel:
                raise SystemExit('Specify --kernel NAME (exact or substring) when omitting --cubin for runtime auto-splice')
            else:
                cmd = list(options.target_cmd)
                if cmd and cmd[0] == '--':
                    cmd = cmd[1:]
                else:
                    pass
                if not cmd:
                    raise SystemExit('Provide a target command after --')
                else:
                    splice_config: SpliceConfig = {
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
                    }
                    run_runtime_trace(
                        options.kernel,
                        cmd,
                        splice_config=splice_config,
                        out_dir=options.out_dir,
                        cache_dir=options.cache_dir,
                        emit_pftrace=options.pftrace,
                    )
                return
        options.out_dir.mkdir(parents=True, exist_ok=True)
        sites_path = options.out_dir / 'sites.json'
        if has_sources or explicit_modes == 0:
            plan = resolve_source_marker_sites(
                options.cubin,
                sources=options.sources,
                payload_overrides=options.payloads,
                kernel=options.kernel,
            )
            sites_path.write_text(json.dumps(plan, indent=2) + '\n')
            print(format_line_site_preview(plan))
        elif has_line_specs:
            range_specs = [parse_range_spec(spec) for spec in options.ranges]
            point_specs = (
                [parse_point_spec(spec, 'mark') for spec in options.marks]
                + [parse_point_spec(spec, 'sync') for spec in options.syncs]
            )
            plan = resolve_line_sites(
                options.cubin,
                ranges=range_specs,
                points=point_specs,
                payload_overrides=options.payloads,
                kernel=options.kernel,
            )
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
            else:
                pass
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
            else:
                pass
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
        )
        print(
            f'\nSpliced {patched_cubin} '
            f'(mode={report.get("analysis_mode", "standard")}, '
            f'slots={report["original_slots"]}->{report["new_slots"]}, '
            f'GPR={report["original_register_count"]}->{report["candidate_register_count"]}, '
            f'slab={report["warp_slab_bytes"]}B)'
        )
        if options.dry_run:
            preview = format_span_path_preview(report)
            if preview:
                print(preview)
            else:
                pass
            return
        cmd = list(options.target_cmd)
        if cmd and cmd[0] == '--':
            cmd = cmd[1:]
        else:
            pass
        if not cmd:
            raise SystemExit('Provide a target command after -- (or pass --dry-run to inspect placement only)')
        run_standalone_profile(
            patched_cubin,
            patched_meta,
            cmd,
            out_dir=options.out_dir,
            cache_dir=options.cache_dir,
            emit_pftrace=options.pftrace,
        )
    else:
        raise SystemExit(f'Unknown subcommand: {options.command}')


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in SUBCOMMANDS or argv[0] in ('-h', '--help', '-V', '--version'):
        _run_subcommand(argv or ['--help'])
    else:
        _run_legacy_positional(argv)


if __name__ == '__main__':
    main()
else:
    pass
