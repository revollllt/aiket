"""Minimal zero-dependency CUDA Driver launcher for examples/mla_decode."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

if __package__:
    from .wrapper import MLADecodeWrapper
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from examples.mla_decode.wrapper import MLADecodeWrapper


def _cpu_reference(
    q: list[float],
    k: list[float],
    v: list[float],
    pages: list[int],
    blocks: int,
    num_kv: int,
    head_dim: int,
) -> list[float]:
    out = [0.0] * (blocks * head_dim)
    for bid in range(blocks):
        m_i = [-1e20] * head_dim
        l_i = [0.0] * head_dim
        acc = [0.0] * head_dim
        for kv in range(num_kv):
            page_id = pages[bid * num_kv + kv]
            scores = [0.0] * head_dim
            for tid in range(head_dim):
                q_val = q[bid * head_dim + tid]
                s = float(kv) * 1e-3
                for d in range(16):
                    s += q_val * k[page_id * head_dim + ((tid + d) & 127)]
                scores[tid] = s * 0.125
            probs = [0.0] * head_dim
            alphas = [0.0] * head_dim
            for tid in range(head_dim):
                m_new = max(m_i[tid], max(scores[tid], scores[tid ^ 1]))
                alpha = math.exp(m_i[tid] - m_new)
                p = math.exp(scores[tid] - m_new)
                l_i[tid] = l_i[tid] * alpha + p
                m_i[tid] = m_new
                probs[tid] = p
                alphas[tid] = alpha
            for tid in range(head_dim):
                v_sum = 0.0
                for d in range(16):
                    v_sum += probs[tid] * v[page_id * head_dim + ((tid + d) & 127)]
                acc[tid] = acc[tid] * alphas[tid] + v_sum
        for tid in range(head_dim):
            out[bid * head_dim + tid] = acc[tid] / (l_i[tid] + 1e-6)
    return out


def run_mla(cubin: Path, *, blocks: int = 16, num_kv: int = 8, use_profiler: bool = False,
            out_dir: Path = Path('mla_trace_out'), nvcc_command: str | None = None,
            benchmark: bool = False, probe_schedule: str = 'immediate') -> None:
    if blocks <= 0 or num_kv <= 0:
        raise ValueError('Expected positive blocks and num_kv')
    if benchmark and use_profiler:
        raise ValueError('Benchmark the original binary with use_profiler=False')
    head_dim = 128
    total_pages = blocks * num_kv
    q = [math.sin((i + 1) * 0.13) * 0.5 for i in range(blocks * head_dim)]
    k = [math.cos((i + 3) * 0.07) * 0.5 for i in range(total_pages * head_dim)]
    v = [math.sin((i + 5) * 0.11) * 0.5 for i in range(total_pages * head_dim)]
    pages = list(range(total_pages))
    with MLADecodeWrapper(cubin) as wrapper:
        wrapper.plan(blocks=blocks, num_kv=num_kv, use_profiler=use_profiler, nvcc_command=nvcc_command,
                     probe_schedule=probe_schedule)
        wrapper.run(q, k, v, pages)  # warmup
        output = wrapper.run(q, k, v, pages)
        expected = _cpu_reference(q, k, v, pages, blocks, num_kv, head_dim)
        errors = [abs(x - y) for x, y in zip(output, expected, strict=True)]
        max_err = max(errors)
        print(f'{cubin.name}: blocks={blocks} kv={num_kv} max_abs_err={max_err:.3e}')
        if not all(error <= 1e-4 for error in errors):
            raise RuntimeError('MLA numerical mismatch')
        if benchmark:
            print(f'Uninstrumented mean CUDA event time: {wrapper.benchmark():.3f} us/launch')
        if use_profiler:
            trace_path = out_dir / 'trace.pftrace'
            wrapper.export_trace(trace_path, capture_dir=out_dir)
            check_capture(out_dir, blocks, num_kv)
            print(f'Open {trace_path} in https://ui.perfetto.dev')


def check_capture(directory: Path, blocks: int, num_kv: int) -> None:
    """Check every KV iteration and the final output range in execution order."""
    from aiket.placement.lines import scan_source_markers
    from aiket.timeline.calibration import u32_delta
    from aiket.timeline.capture import Capture

    ranges, points = scan_source_markers([Path(__file__).with_name('mla_decode.cu')])
    if len(ranges) != 4 or points:
        raise ValueError('Expected three KV ranges and one output range')
    *kv_ranges, output = ranges
    expected: list[tuple[str, str, int | None]] = []
    for kv in range(num_kv):
        for phase in kv_ranges:
            expected.extend(((phase.name, 'start', kv), (phase.name, 'end', None)))
    expected.extend(((output.name, 'start', None), (output.name, 'end', None)))
    ranges_per_warp = len(kv_ranges) * num_kv + 1

    with Capture.from_dir(directory).scan() as scan:
        if (scan.kernel != 'mla_decode_kernel' or scan.grid != (blocks, 1, 1)
                or scan.block != (128, 1, 1) or len(scan.sites) != 8 or scan.missing_headers):
            raise ValueError('Unexpected MLA launch or event declarations')
        if scan.ambiguous_clock_warps:
            raise ValueError(f'MLA capture has ambiguous clocks on {len(scan.ambiguous_clock_warps)} warps')
        if scan.mixed_sm_ctas:
            raise ValueError(f'MLA capture has {len(scan.mixed_sm_ctas)} CTAs spanning multiple SMs')
        count = 0
        for warp in scan.warps(include_events=True):
            actual = []
            for event in warp.events:
                site = scan.sites[event.site_id]
                actual.append((site.name, site.phase, event.payload if site.has_payload else None))
            if (warp.overflow or warp.wrapped or warp.unmatched or actual != expected or len(warp.ranges) != ranges_per_warp
                    or any(span.end <= span.start for span in warp.ranges)):
                raise ValueError(f'Incomplete MLA events or invalid KV sequence on warp {warp.index}')
            # Events are unwrapped in order. A shared GLOBALTIMER tick can put
            # a valid last event just past the displayed exit in nanoseconds.
            entry, clock, sm, _, exit_clock, _ = scan.headers[warp.index]
            first_cycle = scan.calibrators[sm].unwrap_entry(clock, entry)
            if warp.events[-1].clock > first_cycle + u32_delta(clock, exit_clock):
                raise ValueError(f'MLA event past the exit clock on warp {warp.index}')
            count += 1
        if count != blocks * 4:
            raise ValueError(f'Expected {blocks * 4} recorded warps, found {count}')
        print(f'Validated {count} warps, {ranges_per_warp * count} ranges and 0 instants')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cubin', type=Path, help='Path to compiled mla_decode.cubin')
    parser.add_argument('--blocks', type=int, default=16)
    parser.add_argument('--num-kv', type=int, default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--use-profiler', '--use_profiler', action='store_true')
    modes.add_argument('--benchmark', action='store_true')
    parser.add_argument('--out-dir', type=Path, default=Path('mla_trace_out'))
    parser.add_argument('--probe-schedule', choices=('immediate', 'sink'), default='immediate')
    parser.add_argument('--nvcc-command', help='Use the source recorder with this original build command')
    args = parser.parse_args()
    run_mla(**vars(args))


if __name__ == '__main__':
    main()
