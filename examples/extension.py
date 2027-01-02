"""Collect one checked launch when the upstream library owns the CUDA call."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from aiket.placement.lines import scan_source_markers
from aiket.placement.plan import resolve_sites_path
from aiket.site_format import infer_phase_and_name
from examples.events import event_ranges


@dataclass(frozen=True)
class ProfileOptions:
    kernel: str
    out_dir: Path
    capacity: int
    sites: Path | None = None
    source: Path | tuple[Path, ...] | None = None
    max_auto_ranges: int = 8
    events: Path | None = None

    def site_arguments(self) -> list[str]:
        """Use the same placement for an offline check and a live capture."""
        if self.sites is not None and self.source is not None:
            raise ValueError('Choose either a reviewed site plan or marked source')
        if self.sites is not None:
            plan = json.loads(resolve_sites_path(self.sites).read_text())
            for site in plan['sites']:
                name, phase = infer_phase_and_name(site)
                if phase not in ('start', 'end', 'push', 'pop'):
                    raise ValueError(f'Expected range boundaries only, found {name} ({phase})')
            return ['--sites', str(self.sites)]
        if self.source is not None:
            paths = (self.source,) if isinstance(self.source, Path) else self.source
            _, points = scan_source_markers(paths)
            if points:
                raise ValueError(f'Use AIKET_BEGIN and AIKET_END for {points[0].name} instead of a point')
            return [arg for path in paths for arg in ('--source', str(path))]
        if self.events is not None:
            return [arg for spec in event_ranges(self.events) for arg in ('--range', spec)]
        return ['--auto', 'ranges', '--max-auto-ranges', str(self.max_auto_ranges)]

    def capture(self, workload: Path, arguments: Sequence[str], warmup: int) -> None:
        """Start injection before importing GPU libraries in the child process."""
        if self.out_dir.exists():
            raise FileExistsError(f'Choose a new capture directory: {self.out_dir}')
        placement = self.site_arguments()
        command = [sys.executable, '-m', 'aiket', 'trace', '--pftrace', '--kernel', self.kernel,
                   '--capacity', str(self.capacity), '--skip-launches', str(warmup), '-o', str(self.out_dir),
                   *placement]
        subprocess.run([*command, '--', sys.executable, str(workload), *arguments, '--warmup', str(warmup)], check=True)
        summary = json.loads((self.out_dir / 'summary.json').read_text())
        count = summary['launch_meta']['launch_count']
        if count != 1:
            raise ValueError(f'Expected one captured launch after warmup, got {count}')
        trace = self.out_dir / 'trace.pftrace'
        if (not summary['total_ranges'] or summary['total_events'] != 2 * summary['total_ranges']
                or any(phase['min_ns'] <= 0 for phase in summary['phase_stats'].values())
                or summary['fidelity']['status'] == 'incomplete' or not trace.stat().st_size):
            raise ValueError(f'Incomplete event capture. Expected positive-duration ranges in {self.out_dir}')
        if placement[0] == '--range':
            expected = {spec.split('=', 1)[0] for spec in placement[1::2]}
            observed = set(summary['phase_stats'])
            if observed != expected:
                raise ValueError(f'Unexpected event coverage: missing {sorted(expected - observed)}, '
                                 f'unexpected {sorted(observed - expected)}')
        print(f'Open {trace} in https://ui.perfetto.dev')


def parse_profile_options(parser: argparse.ArgumentParser, defaults: ProfileOptions) -> tuple[argparse.Namespace, ProfileOptions]:
    parser.add_argument('--use-profiler', '--use_profiler', action='store_true')
    parser.add_argument('--kernel', default=defaults.kernel, help='CUDA symbol or unique substring')
    parser.add_argument('--out-dir', type=Path, default=defaults.out_dir)
    parser.add_argument('--capacity', type=int, default=defaults.capacity, help='Record slots per warp')
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument('--source', type=Path, action='append', help='Full marked source for this build (repeatable)')
    selector.add_argument('--sites', type=Path, help='Reviewed range boundaries for this exact build')
    selector.add_argument('--auto-ranges', action='store_true', help='Discover generic ranges instead of declared events')
    args = parser.parse_args()
    return args, replace(defaults, kernel=args.kernel, out_dir=args.out_dir, capacity=args.capacity,
                         sites=args.sites, source=tuple(args.source) if args.source else None,
                         events=None if args.auto_ranges else defaults.events)
