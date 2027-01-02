"""Distinguish incomplete records from measurement bias in paired kernel timings."""
import csv
from collections.abc import Mapping, Sequence
from math import isfinite
from pathlib import Path
from statistics import median
from typing import cast


def suggested_capacity(decoded: Mapping[str, object]) -> int | None:
    """Offer the next power-of-two trial capacity after overflow or ring wrap."""
    if not (decoded.get('overflow_warps') or decoded.get('ring_wrapped_warps')):
        return None
    raw = decoded.get('capacity_per_warp', 64)
    capacity = raw if type(raw) is int else int(str(raw))
    return 1 << (max(4 * capacity, 256) - 1).bit_length()


def observation_filters(summary: Mapping[str, object]) -> list[str]:
    tail = cast(Mapping[str, object], summary.get('launch_tail', {}))
    reasons = cast(Sequence[str], tail.get('partial_observation_reasons', ()))
    return [r for r in reasons if r in ('cta_filtered', 'sm_filtered', 'warp_filtered')]


def describe_probe_schedule(report: Mapping[str, object]) -> str | None:
    schedule = report.get('probe_schedule')
    if schedule is None:
        return None
    if not isinstance(schedule, dict) or schedule.get('version') != 1:
        return 'Probe schedule unknown'
    shared = len(schedule.get('shared_boundaries', ()))
    suffix = f' · shared boundaries {shared}' if shared else ''
    if schedule.get('requested') == 'immediate':
        return f'Requested immediate{suffix}'
    if schedule.get('requested') == 'sink' and isinstance(schedule.get('sunk'), list):
        return (f"Requested sink · sunk sites {len(schedule['sunk'])} · "
                f"immediate sites {len(schedule['fallback'])}{suffix}")
    if schedule.get('requested') == 'packed':
        return (f"Requested packed · packed pairs {len(schedule['pairs'])} · "
                f"shared boundaries {shared} · immediate sites {len(schedule['fallback'])}")
    if schedule.get('requested') == 'packed128':
        quads = len(schedule.get('quads', ()))
        return (f"Requested packed128 · packed quads {quads} · packed pairs {len(schedule['pairs'])} · "
                f"shared boundaries {shared} · immediate sites {len(schedule['fallback'])}")
    return (f"Requested {schedule['requested']} · scheduled pairs {len(schedule['pairs'])} · "
            f"immediate sites {len(schedule['fallback'])}{suffix}")


def summarize_fidelity(report: Mapping[str, object], *, missing_warp_lifetimes: int,
                       overflow_warps: int, ring_wrapped_warps: int, unmatched_events: int,
                       truncated_sync_warps: int, fallback_sms: int, ambiguous_clock_warps: int = 0,
                       fallback_calibration_segments: int = 0, mixed_sm_ctas: int = 0) -> dict[str, object]:
    recorded = report.get('backend')
    backend = recorded if recorded in ('standalone_sm_clock', 'source_sm_clock') else 'unknown'
    original, candidate = report.get('original_register_count'), report.get('candidate_register_count')
    delta = candidate - original if type(original) is int and type(candidate) is int else None
    sites = cast(Sequence[Mapping[str, object]], report.get('sites', ()))
    shifts = [site['window_shift_insns'] for site in sites if 'window_shift_insns' in site]
    shifted = sum(map(bool, shifts)) if shifts else report.get('window_shifted_sites', 0)
    issues = [f'{count} {message}' for count, message in (
        (missing_warp_lifetimes, 'missing or inverted warp lifetimes'),
        (overflow_warps, 'warps overflowed'),
        (ring_wrapped_warps, 'warps lost earlier records to ring wrap'),
        (unmatched_events, 'unmatched range endpoints'),
        (truncated_sync_warps, 'warps with truncated sync records'),
        (ambiguous_clock_warps, 'warps with ambiguous 26-bit clocks due to insufficient SYNC anchors'),
        (mixed_sm_ctas, 'CTAs span multiple SMs and are excluded from per-SM load'),
    ) if count]
    incomplete = bool(issues)
    barriers = report.get('probe_barriers')
    probes = barriers['boundaries'] if isinstance(barriers, dict) and barriers.get('version') == 1 else {}
    exposed = [probe for probe in probes.values() if probe['pending']]
    samples = sum(probe['sample'] is not None for probe in exposed)
    stores = sum(probe['store'] is not None for probe in exposed)
    reg_sel = report.get('register_selection')
    occupancy_neutral = isinstance(reg_sel, dict) and bool(reg_sel.get('occupancy_neutral'))
    issues.extend(message for applies, message in (
        (backend != 'standalone_sm_clock', 'Source recording recompiles the kernel' if backend == 'source_sm_clock'
         else 'Unknown recording backend'),
        (fallback_sms, f'{fallback_sms} SMs use fallback clock rates'),
        (fallback_calibration_segments, f'{fallback_calibration_segments} calibration segments used fallback rates'),
        (shifted, f'{shifted} probe sites shifted from requested instructions'),
        (exposed, f'Deferred CTA barrier may reach probe code (samples {samples}, first stores {stores}). '
                  'Actual waiting is unknown.'),
        (delta and not occupancy_neutral, f'Register count changed from {original} to {candidate}'),
    ) if applies)
    schedule = describe_probe_schedule(report)
    return dict(status='incomplete' if incomplete else 'caution' if issues else 'ok', backend=backend,
                **({'probe_schedule': schedule} if schedule else {}),
                register_delta=delta, window_shifted_sites=shifted, missing_warp_lifetimes=missing_warp_lifetimes,
                overflow_warps=overflow_warps, ring_wrapped_warps=ring_wrapped_warps, unmatched_events=unmatched_events,
                ambiguous_clock_warps=ambiguous_clock_warps, mixed_sm_ctas=mixed_sm_ctas,
                fallback_calibration_segments=fallback_calibration_segments,
                truncated_sync_warps=truncated_sync_warps, fallback_sms=fallback_sms, issues=issues)


def paired_timings(path: Path) -> dict[str, object]:
    """Each CSV row is one warmed, matched round of whole-kernel device times."""
    columns = ['uninstrumented_us', 'instrumented_us']
    candidate_columns = ['candidate_' + name for name in columns]
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        columns += candidate_columns if fields.intersection(candidate_columns) else []
        if not fields.issuperset(columns):
            raise ValueError(f'Expected paired timing columns {", ".join(columns)}')
        samples = []
        for row in reader:
            values = [float(row[name] or 'nan') for name in columns]
            if not all(isfinite(value) and value > 0 for value in values):
                raise ValueError(f'Expected positive finite kernel times in {path} line {reader.line_num}')
            samples.append(values)
    if not samples:
        raise ValueError(f'No paired timing rounds in {path}')
    original, traced, *candidate = zip(*samples, strict=True)
    costs = [instrumented - plain for plain, instrumented in zip(original, traced)]
    cost = median(costs)
    result: dict[str, object] = dict(
        source=path.name, rounds=len(samples), uninstrumented_us=median(original), instrumented_us=median(traced),
        delta_us=cost, delta_mad_us=median(abs(d - cost) for d in costs) if len(costs) > 1 else None,
        delta_pct=median(100 * delta / plain for delta, plain in zip(costs, original)),
    )
    if not candidate:
        return result
    plain_delta = median(test - ref for test, ref in zip(candidate[0], original))
    traced_delta = median(test - ref for test, ref in zip(candidate[1], traced))
    result.update(candidate_delta_us=plain_delta, instrumented_candidate_delta_us=traced_delta,
                  ranking_reversed=plain_delta * traced_delta < 0 if plain_delta and traced_delta else None)
    return result
