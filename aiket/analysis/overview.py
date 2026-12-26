"""Summarize CUPTI Activity API multi-kernel overview captures (`aiket trace --overview`)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from typing import cast


def _top_kernel_dict(row: Mapping[str, object], total_kernel_ns: int) -> dict[str, object]:
    total_ns = int(cast(int, row.get('total_ns', 0)))
    launches = int(cast(int, row.get('launches', 0)))
    avg_ns = (total_ns / launches) if launches > 0 else 0.0
    share_pct = (100.0 * total_ns / total_kernel_ns) if total_kernel_ns > 0 else 0.0
    return dict(
        name=str(row.get('name', '')),
        launches=launches,
        total_us=round(total_ns / 1000.0, 2),
        avg_us=round(avg_ns / 1000.0, 2),
        min_us=round(int(cast(int, row.get('min_ns', 0))) / 1000.0, 2),
        max_us=round(int(cast(int, row.get('max_ns', 0))) / 1000.0, 2),
        share_pct=round(share_pct, 2),
        grid=row.get('grid'),
        block=row.get('block'),
        regs_per_thread=row.get('registers_per_thread'),
        static_smem_bytes=row.get('static_smem_bytes'),
        dynamic_smem_bytes=row.get('dynamic_smem_bytes'),
    )


def summarize_overview(raw: Mapping[str, object], *, top: int = 10) -> dict[str, object]:
    """Normalize a raw overview.json written by activity_overview.h into compact diagnostics."""
    kernels_raw = raw.get('kernels')
    if not isinstance(kernels_raw, Sequence) or isinstance(kernels_raw, (str, bytes)):
        raise ValueError('Invalid overview.json: missing kernels list')
    typed = [k for k in kernels_raw if isinstance(k, Mapping)]
    typed.sort(key=lambda r: int(cast(int, r.get('total_ns', 0))), reverse=True)
    total_kernel_ns = sum(int(cast(int, r.get('total_ns', 0))) for r in typed)
    total_launches = int(cast(int, raw.get('total_launches', sum(int(cast(int, r.get('launches', 0))) for r in typed))))
    window_span_ns = int(cast(int, raw.get('window_span_ns', total_kernel_ns)))
    busy_ns = int(cast(int, raw.get('busy_ns', min(total_kernel_ns, window_span_ns))))
    gap_ns = int(cast(int, raw.get('inter_kernel_gap_ns', max(0, window_span_ns - busy_ns))))
    gap_pct = round(100.0 * gap_ns / window_span_ns, 2) if window_span_ns > 0 else 0.0
    limit = top if top > 0 else len(typed)
    top_rows = [_top_kernel_dict(r, total_kernel_ns) for r in typed[:limit]]
    top_kernel = top_rows[0]['name'] if top_rows else None
    return dict(
        version=1,
        mode='overview',
        device=raw.get('device'),
        rank=raw.get('rank'),
        activity_kind=raw.get('activity_kind', 'concurrent_kernel'),
        total_kernels=len(typed),
        total_launches=total_launches,
        window_span_us=round(window_span_ns / 1000.0, 2),
        busy_us=round(busy_ns / 1000.0, 2),
        total_kernel_us=round(total_kernel_ns / 1000.0, 2),
        inter_kernel_gap_us=round(gap_ns / 1000.0, 2),
        inter_kernel_gap_pct=gap_pct,
        dropped_records=int(cast(int, raw.get('dropped_records', 0))),
        top_kernel=top_kernel,
        kernels=top_rows,
    )


def format_overview_table(summary: Mapping[str, object]) -> str:
    """Render a concise multi-kernel breakdown table."""
    lines = [
        f"AIKET Multi-Kernel Overview (device={summary.get('device')}, rank={summary.get('rank')}, "
        f"kind={summary.get('activity_kind')})",
        f"Window: {summary.get('window_span_us')} us | Busy: {summary.get('busy_us')} us | "
        f"Inter-kernel gap: {summary.get('inter_kernel_gap_us')} us ({summary.get('inter_kernel_gap_pct')}%) | "
        f"Kernels: {summary.get('total_kernels')} ({summary.get('total_launches')} launches) | "
        f"Dropped: {summary.get('dropped_records')}",
        f"{'Share':>7} {'Total us':>10} {'Avg us':>9} {'Launches':>8} {'Regs':>5} {'SMEM B':>8}  Kernel",
        '-' * 96,
    ]
    for row in cast(Sequence[Mapping[str, object]], summary.get('kernels', ())):
        smem = int(cast(int, row.get('static_smem_bytes') or 0)) + int(cast(int, row.get('dynamic_smem_bytes') or 0))
        name = str(row.get('name', ''))
        if len(name) > 54:
            name = name[:51] + '...'
        lines.append(
            f"{float(cast(float, row['share_pct'])):>6.2f}% "
            f"{float(cast(float, row['total_us'])):>10.2f} "
            f"{float(cast(float, row['avg_us'])):>9.2f} "
            f"{int(cast(int, row['launches'])):>8} "
            f"{str(row.get('regs_per_thread', '-')):>5} "
            f"{smem:>8}  {name}"
        )
    if summary.get('top_kernel'):
        lines.append(f"\nTop kernel: {summary['top_kernel']}")
    return '\n'.join(lines)


def format_overview_agent(summary: Mapping[str, object]) -> str:
    """Format an overview summary as compact 1-line-per-section valid JSON."""
    lines = [f'  {json.dumps(k)}:{json.dumps(v, separators=(",", ":"))}' for k, v in summary.items()]
    return '{\n' + ',\n'.join(lines) + '\n}'
