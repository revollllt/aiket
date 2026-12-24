"""Resolve offline and intercepted kernels to the same sites.json representation."""
from __future__ import annotations

import json
from pathlib import Path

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


def merge_site_plans(base_plan: dict[str, object], extra_plan: dict[str, object]) -> dict[str, object]:
    """Layer additional resolved sites on top of an existing sites.json plan without recompilation."""
    base_kernel = str(base_plan['kernel'])
    extra_kernel = str(extra_plan['kernel'])
    if base_kernel != extra_kernel:
        raise ValueError(f'Incremental sites kernel mismatch: {base_kernel!r} vs {extra_kernel!r}')
    merged_sites: list[dict[str, object]] = []
    seen_payloads: dict[tuple[object, str, str], tuple[object, ...]] = {}
    used_ids: set[int] = set()

    # Keep all base sites with their existing site_ids intact so any async_bindings remain consistent.
    raw_base = base_plan.get('sites', ())
    if isinstance(raw_base, list):
        for entry in raw_base:
            if not isinstance(entry, dict):
                continue
            norm_name, norm_phase = infer_phase_and_name(entry)
            key = (entry.get('original_pc'), norm_name, norm_phase)
            payload_sig = _site_payload_signature(entry)
            if key in seen_payloads:
                if seen_payloads[key] != payload_sig:
                    raise ValueError(f'Conflicting payload bindings in base plan for site {norm_name} ({norm_phase}) at {entry.get("original_pc")}')
                continue
            seen_payloads[key] = payload_sig
            cloned = dict(entry)
            raw_sid = cloned.get('site_id')
            if isinstance(raw_sid, int) and raw_sid > 0 and raw_sid not in used_ids:
                sid = raw_sid
            else:
                sid = 1
                while sid in used_ids:
                    sid += 1
            cloned['site_id'] = sid
            used_ids.add(sid)
            merged_sites.append(cloned)

    raw_extra = extra_plan.get('sites', ())
    if isinstance(raw_extra, list):
        for entry in raw_extra:
            if not isinstance(entry, dict):
                continue
            norm_name, norm_phase = infer_phase_and_name(entry)
            key = (entry.get('original_pc'), norm_name, norm_phase)
            payload_sig = _site_payload_signature(entry)
            if key in seen_payloads:
                if seen_payloads[key] != payload_sig:
                    raise ValueError(
                        f'Incremental site {norm_name} ({norm_phase}) at {entry.get("original_pc")} '
                        'conflicts with existing payload binding in base --sites plan'
                    )
                continue
            seen_payloads[key] = payload_sig
            cloned = dict(entry)
            sid = 1
            while sid in used_ids:
                sid += 1
            cloned['site_id'] = sid
            used_ids.add(sid)
            merged_sites.append(cloned)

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
    warnings = list(base_plan.get('warnings', ())) if isinstance(base_plan.get('warnings'), list) else []
    if isinstance(extra_plan.get('warnings'), list):
        for w in extra_plan['warnings']:
            if w not in warnings:
                warnings.append(w)
    if warnings:
        merged['warnings'] = warnings
    audits = list(base_plan.get('range_audits', ())) if isinstance(base_plan.get('range_audits'), list) else []
    if isinstance(extra_plan.get('range_audits'), list):
        audits.extend(extra_plan['range_audits'])
    if audits:
        merged['range_audits'] = audits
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
    if supplied is not None:
        plan = json.loads(Path(supplied).read_text())
        symbol = plan['kernel']
        if kernel is not None and symbol != kernel:
            raise ValueError(f'Sites plan kernel {symbol!r} differs from launch symbol {kernel!r}')
        image = KernelImage(cubin, symbol)
        ranges = [parse_range_spec(spec) for spec in config.get('ranges', [])]
        points = [parse_point_spec(spec, 'mark') for spec in config.get('marks', [])]
        points.extend(parse_point_spec(spec, 'sync') for spec in config.get('syncs', []))
        if ranges or points:
            extra_plan = resolve_line_sites_from_listing(
                image.listing, image.symbol, image.cubin.text, ranges=ranges, points=points,
                payload_overrides=config.get('payloads', []), arch=image.cubin.arch,
            )
            plan = merge_site_plans(plan, extra_plan)
        return image, plan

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
