"""Resolve offline and intercepted kernels to the same sites.json representation."""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import cast

from .auto_sites import discover_auto_sites_from_listing
from ..isa.lineinfo import KernelImage
from .lines import NoSourceMarkers, parse_point_spec, parse_range_spec, resolve_line_sites_from_listing, resolve_markers
from .match import match_marked
from .sites import MAX_STANDALONE_SITES, SpliceConfig, infer_phase_and_name


def implicit_sites(config: SpliceConfig) -> bool:
    """These requests discover sources from the loaded cubin, even with a payload override."""
    return not (config.get('auto_mode') or config.get('sources') or config.get('sites') is not None
                or config.get('ranges') or config.get('marks') or config.get('syncs'))


def validate_sources(config: SpliceConfig, *, marked: Path | None = None, source_backend: bool = False) -> None:
    if config.get('marked') is not None:
        raise ValueError('--marked M.cubin requires offline matching with --cubin U.cubin')
    lines = bool(config.get('ranges') or config.get('marks') or config.get('syncs'))
    supplied = config.get('sites') is not None
    # Incremental multi-round probing explicitly allows layering --range/--mark/--sync on top of --sites.
    incremental = supplied and lines and not config.get('sources') and marked is None
    sources = sum((bool(config.get('sources')), lines, supplied, marked is not None))
    if config.get('auto_mode') and (sources or source_backend or config.get('payloads')):
        raise ValueError('--auto cannot be combined with --source, --range, --mark, --sync, --marked, '
                         '--sites, --payload or --backend source')
    if sources > 1 and not incremental:
        raise ValueError(
            'Specify at most one site source: --source FILE (AIKET_* macros), '
            '--range/--mark/--sync (e.g. --range NAME=FILE:START-END or --mark NAME=FILE:LINE), '
            '--marked M.cubin, or --sites sites.json'
        )
    if config.get('payloads') and (marked is not None or (supplied and not incremental)):
        option = '--sites' if supplied else '--marked'
        raise ValueError(f'--payload cannot be combined with {option}. Set payloads in sites.json instead.')


def _site_payload_signature(entry: dict[str, object]) -> tuple[object, ...]:
    return (
        entry.get('payload_register'),
        entry.get('payload_ur'),
        entry.get('payload_expr'),
        entry.get('payload_addend'),
        entry.get('payload_width', 32),
        entry.get('preserve_predicate'),
    )


def resolve_sites_path(path: str | Path) -> Path:
    """Accept a sites.json file, patched.json file, or capture directory containing either."""
    candidate = Path(path)
    if candidate.is_dir():
        for name in ('sites.json', 'patched.json'):
            inner = candidate / name
            if inner.is_file():
                return inner
        raise FileNotFoundError(f'No sites.json or patched.json found in directory: {candidate}')
    return candidate


def infer_sites_default_capacity(path: Path) -> int:
    """Preserve automatic-mode slab capacity (>=1024) when layering incremental probes on --sites."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return 128
    if not isinstance(raw, Mapping):
        return 128
    cap = raw.get('capacity_per_warp')
    mode = str(raw.get('resolution_mode', ''))
    if mode.startswith('auto_'):
        return max(1024, int(cap)) if type(cap) is int and cap > 0 else 1024
    if type(cap) is int and cap >= 512:
        return cap
    return 128


def extract_site_plan(raw: Mapping[str, object]) -> dict[str, object]:
    """Normalize a sites.json or patched.json report into a clean reusable site plan."""
    if 'kernel' not in raw or not isinstance(raw.get('sites'), list):
        raise ValueError('Site plan must contain "kernel" and a "sites" list')
    normalized_sites: list[dict[str, object]] = []
    for entry in cast(list[object], raw['sites']):
        if not isinstance(entry, Mapping):
            continue
        if 'original_pc' not in entry:
            raise ValueError('Site entry is missing required "original_pc"')
        name, phase = infer_phase_and_name(entry)
        meaning = str(entry.get('meaning') or f'{name} {phase}')
        item: dict[str, object] = dict(
            original_pc=entry['original_pc'],
            name=name,
            phase=phase,
            meaning=meaning,
        )
        raw_sid = entry.get('site_id')
        if isinstance(raw_sid, int) and raw_sid > 0:
            item['site_id'] = raw_sid
        has_payload = bool(entry.get('has_payload'))
        for field in ('payload_register', 'payload_ur', 'payload_expr'):
            if entry.get(field) is not None:
                item[field] = entry[field]
                has_payload = True
        if has_payload:
            item['has_payload'] = True
            for field in ('payload_addend', 'payload_width'):
                if entry.get(field) is not None:
                    item[field] = entry[field]
        if entry.get('preserve_predicate') is not None:
            item['preserve_predicate'] = entry['preserve_predicate']
        for field in ('source_resolution', 'auto_resolution'):
            resolution = entry.get(field)
            if isinstance(resolution, Mapping):
                item[field] = dict(resolution)
        normalized_sites.append(item)
    is_patched_report = 'backend' in raw or 'sass' in raw or 'warp_slab_bytes' in raw
    if not is_patched_report:
        out = dict(raw)
        out['kernel'] = str(raw['kernel'])
        out['sites'] = normalized_sites
        return out
    out = dict(kernel=str(raw['kernel']), sites=normalized_sites)
    for key in ('resolution_mode', 'async_bindings', 'warnings', 'range_audits', 'auto_selection', 'native_effects'):
        if key in raw:
            out[key] = raw[key]
    return out


def merge_site_plans(base_plan: dict[str, object], extra_plan: dict[str, object]) -> dict[str, object]:
    """Layer additional resolved sites on top of an existing sites.json plan without recompilation."""
    base_kernel = str(base_plan['kernel'])
    extra_kernel = str(extra_plan['kernel'])
    if base_kernel != extra_kernel:
        raise ValueError(f'Incremental sites kernel mismatch: {base_kernel!r} vs {extra_kernel!r}')
    merged_sites: list[dict[str, object]] = []
    seen_payloads: dict[tuple[object, str, str], tuple[object, ...]] = {}
    used_ids: set[int] = set()

    # Preserve valid base IDs for async bindings. New sites use the first free ID.
    next_id = 1
    for base, plan in ((True, base_plan), (False, extra_plan)):
        entries = plan.get('sites')
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            name, phase = infer_phase_and_name(entry)
            pc = entry.get('original_pc')
            key = pc, name, phase
            payload = _site_payload_signature(entry)
            if key in seen_payloads:
                if seen_payloads[key] == payload:
                    continue
                if base:
                    raise ValueError(f'Conflicting payload bindings in base plan for site {name} ({phase}) at {pc}')
                raise ValueError(f'Incremental site {name} ({phase}) at {pc} '
                                 'conflicts with existing payload binding in base --sites plan')
            seen_payloads[key] = payload
            sid = entry.get('site_id') if base else None
            if not isinstance(sid, int) or sid <= 0 or sid in used_ids:
                while next_id in used_ids:
                    next_id += 1
                sid = next_id
            used_ids.add(sid)
            merged_sites.append({**entry, 'site_id': sid})

    if len(merged_sites) > MAX_STANDALONE_SITES or (used_ids and max(used_ids) > MAX_STANDALONE_SITES):
        raise ValueError(
            f'Merged incremental plan exceeds MAX_STANDALONE_SITES={MAX_STANDALONE_SITES} '
            f'(count={len(merged_sites)}, max_id={max(used_ids) if used_ids else 0})'
        )
    merged = dict(base_plan)
    merged['sites'] = merged_sites
    base_mode = str(base_plan.get('resolution_mode', ''))
    # Preserve the `auto_*` prefix so standalone splicing retains window_shift=0 for automatic boundaries.
    if base_mode.startswith('auto_'):
        merged['resolution_mode'] = base_mode if base_mode.endswith('_incremental') else f'{base_mode}_incremental'
    else:
        merged['resolution_mode'] = 'incremental_sites'
    for field in ('warnings', 'range_audits'):
        old, new = base_plan.get(field), extra_plan.get(field)
        values = old.copy() if isinstance(old, list) else []
        if isinstance(new, list):
            for value in new:
                if field == 'range_audits' or value not in values:
                    values.append(value)
        if values:
            merged[field] = values
    return merged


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
    base = None
    if supplied is not None:
        base = extract_site_plan(json.loads(resolve_sites_path(supplied).read_text()))
        symbol = str(base['kernel'])
        if kernel is not None and symbol != kernel:
            raise ValueError(f'Sites plan kernel {symbol!r} differs from launch symbol {kernel!r}')
        kernel = symbol
    image = KernelImage(cubin, kernel)
    if base is None:
        if marked is not None:
            return image, match_marked(image, marked, audit)
        mode = config.get('auto_mode')
        if implicit_sites(config) and not config.get('payloads'):
            try:
                return image, resolve_markers(image, (), ())
            except NoSourceMarkers:
                mode = 'skeleton'
        if mode:
            return image, discover_auto_sites_from_listing(
                '' if mode == 'cta' else image.listing, image.symbol, image.cubin.text,
                mode=mode, max_ranges=config.get('max_auto_ranges', 8), arch=image.cubin.arch,
                pc_stall_weights=load_pc_stall_weights(config.get('pcsamp_path'), expected_kernel=image.symbol),
            )

    payloads = config.get('payloads', [])
    ranges = [parse_range_spec(spec) for spec in config.get('ranges', [])]
    points = [parse_point_spec(spec, 'mark') for spec in config.get('marks', [])]
    points.extend(parse_point_spec(spec, 'sync') for spec in config.get('syncs', []))
    if not ranges and not points:
        if base is not None:
            return image, base
        return image, resolve_markers(image, [Path(path) for path in config.get('sources', [])], payloads)
    plan = resolve_line_sites_from_listing(
        image.listing, image.symbol, image.cubin.text, ranges=ranges, points=points,
        payload_overrides=payloads, arch=image.cubin.arch,
    )
    return image, merge_site_plans(base, plan) if base is not None else plan
