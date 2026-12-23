"""Resolve offline and intercepted kernels to the same sites.json representation."""
from __future__ import annotations

import json
from pathlib import Path

from .auto_sites import discover_auto_sites_from_listing
from ..isa.lineinfo import KernelImage
from .lines import NoSourceMarkers, parse_point_spec, parse_range_spec, resolve_line_sites_from_listing, resolve_markers
from .match import match_marked
from .sites import SpliceConfig


def implicit_sites(config: SpliceConfig) -> bool:
    """These requests discover sources from the loaded cubin, even with a payload override."""
    return not (config.get('auto_mode') or config.get('sources') or config.get('sites') is not None
                or config.get('ranges') or config.get('marks') or config.get('syncs'))


def validate_sources(config: SpliceConfig, *, marked: Path | None = None, source_backend: bool = False) -> None:
    if config.get('marked') is not None:
        raise ValueError('--marked M.cubin requires offline matching with --cubin U.cubin')
    lines = bool(config.get('ranges') or config.get('marks') or config.get('syncs'))
    supplied = config.get('sites') is not None
    sources = sum((bool(config.get('sources')), lines, supplied, marked is not None))
    if config.get('auto_mode') and (sources or source_backend or config.get('payloads')):
        raise ValueError('--auto cannot be combined with --source, --range, --mark, --sync, --marked, '
                         '--sites, --payload or --backend source')
    if sources > 1:
        raise ValueError(
            'Specify at most one site source: --source FILE (AIKET_* macros), '
            '--range/--mark/--sync (e.g. --range NAME=FILE:START-END or --mark NAME=FILE:LINE), '
            '--marked M.cubin, or --sites sites.json'
        )
    if config.get('payloads') and (supplied or marked is not None):
        option = '--sites' if supplied else '--marked'
        raise ValueError(f'--payload cannot be combined with {option}. Set payloads in sites.json instead.')


def load_pc_stall_weights(pcsamp_path: str | None, *, expected_kernel: str | None = None) -> dict[int, int] | None:
    """Load per-PC stalled sample counts from a CUPTI pcsamp.json file if kernel identity matches."""
    if not pcsamp_path:
        return None
    path = Path(pcsamp_path)
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    recorded_kernel = data.get('kernel')
    if expected_kernel and recorded_kernel and recorded_kernel != expected_kernel:
        return None
    weights: dict[int, int] = {}
    for entry in data.get('pcs', ()):
        if not isinstance(entry, dict):
            continue
        pc = entry.get('pc')
        stalled = entry.get('stalled_samples', 0)
        if isinstance(pc, int) and isinstance(stalled, int) and stalled > 0:
            weights[pc] = weights.get(pc, 0) + stalled
    return weights or None


def resolve_sites(
    cubin: Path, kernel: str | None, config: SpliceConfig, *, marked: Path | None = None, audit: bool = False,
) -> tuple[KernelImage, dict[str, object]]:
    """Use an exact offline symbol or the full launch symbol supplied by the injector."""
    supplied = config.get('sites')
    if supplied is not None:
        plan = json.loads(Path(supplied).read_text())
        symbol = plan['kernel']
        if kernel is not None and symbol != kernel:
            raise ValueError(f'Sites plan kernel {symbol!r} differs from launch symbol {kernel!r}')
        return KernelImage(cubin, symbol), plan

    image = KernelImage(cubin, kernel)
    if marked is not None:
        return image, match_marked(image, marked, audit)
    if implicit_sites(config) and not config.get('payloads'):
        try:
            return image, resolve_markers(image, (), ())
        except NoSourceMarkers:
            mode = 'skeleton'
    else:
        mode = config.get('auto_mode')
    if mode:
        plan = discover_auto_sites_from_listing(
            '' if mode == 'cta' else image.listing, image.symbol, image.cubin.text,
            mode=mode, max_ranges=config.get('max_auto_ranges', 8), arch=image.cubin.arch,
            pc_stall_weights=load_pc_stall_weights(config.get('pcsamp_path'), expected_kernel=image.symbol),
        )
        return image, plan

    payloads = config.get('payloads', [])
    ranges = [parse_range_spec(spec) for spec in config.get('ranges', [])]
    points = [parse_point_spec(spec, 'mark') for spec in config.get('marks', [])]
    points.extend(parse_point_spec(spec, 'sync') for spec in config.get('syncs', []))
    if ranges or points:
        plan = resolve_line_sites_from_listing(
            image.listing, image.symbol, image.cubin.text, ranges=ranges, points=points,
            payload_overrides=payloads, arch=image.cubin.arch,
        )
    else:
        plan = resolve_markers(image, [Path(path) for path in config.get('sources', [])], payloads)
    return image, plan
