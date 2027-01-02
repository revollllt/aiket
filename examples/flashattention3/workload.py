"""Check causal FlashAttention-3 D256 attention on Hopper."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.extension import ProfileOptions, parse_profile_options

if TYPE_CHECKING:
    import torch


# Automatic mode reserves six commit and six wait ranges for the D256 build.
DEFAULT_PROFILE = ProfileOptions('FlashAttnFwdSm90', Path('fa3_trace_out'), 16384, max_auto_ranges=12,
                                 events=Path(__file__).with_name('events.cuh'))


def check_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    out: torch.Tensor, lse: torch.Tensor) -> tuple[float, float]:
    """Check every row against FP32 grouped-query attention with bounded scratch space."""
    import torch

    length, heads, dim = q.shape
    kv_heads = k.size(1)
    queries = q.float().unflatten(1, (kv_heads, heads // kv_heads))
    keys, values = k.float(), v.float()
    positions = torch.arange(length, device=q.device)
    errors = torch.zeros(2, device=q.device)
    chunk = 256
    for start in range(0, length, chunk):
        stop = min(start + chunk, length)
        scores = torch.einsum('rhgd,khd->rhgk', queries[start:stop], keys[:stop]) / math.sqrt(dim)
        scores.masked_fill_(positions[:stop] > positions[start:stop, None, None, None], -math.inf)
        expected_lse = scores.logsumexp(-1).flatten(1, 2).T
        expected_out = torch.einsum('rhgk,khd->rhgd', scores.softmax(-1), values[:stop]).flatten(1, 2)
        errors = torch.maximum(errors, torch.stack((
            (out[start:stop] - expected_out).abs().amax(),
            (lse[:, start:stop] - expected_lse).abs().amax(),
        )))
    output_error, lse_error = errors.tolist()
    # The positive check also rejects NaNs left behind by incomplete writes.
    if not (output_error <= 0.03125 and lse_error <= 1e-4):
        raise ValueError(f'FA3 reference mismatch (output={output_error}, LSE={lse_error})')
    return output_error, lse_error


def run_fa3(library: Path | None = None, *, warmup: int = 3, use_profiler: bool = False,
            profile: ProfileOptions = DEFAULT_PROFILE) -> None:
    """Check the same causal forward with optional recording on its final launch."""
    if warmup < 0:
        raise ValueError('Expected nonnegative warmup')
    if use_profiler:
        arguments = ['--library', str(library)] if library is not None else []
        profile.capture(Path(__file__), arguments, warmup)
        return

    import torch

    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (device.major, device.minor) != (9, 0):
        raise ValueError('This FlashAttention-3 build requires SM90')
    length, heads, kv_heads, dim = 8192, 24, 4, 256
    generator = torch.Generator(device='cuda').manual_seed(2026)
    q, k, v = (torch.randn((length, n, dim), generator=generator, dtype=torch.bfloat16, device='cuda')
               for n in (heads, kv_heads, kv_heads))
    inputs = (q, k, v)
    originals = [tensor.clone() for tensor in inputs]
    if library is None:
        from flash_attn_interface import flash_attn_func

        for _ in range(warmup + 1):
            batched, batched_lse = flash_attn_func(q[None], k[None], v[None], causal=True,
                                                  num_splits=1, return_attn_probs=True)
            torch.cuda.current_stream().synchronize()
        out, lse = batched[0], batched_lse[0]
    else:
        module = ctypes.CDLL(str(library.resolve(strict=True)))
        launch = module.fa3_launch
        launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        launch.restype = None
        out = torch.empty_like(q)
        lse = torch.empty((heads, length), dtype=torch.float32, device='cuda')
        semaphore = torch.empty(1, dtype=torch.int32, device='cuda')
        pointers = [tensor.data_ptr() for tensor in (*inputs, out, lse, semaphore)]
        stream = torch.cuda.current_stream()
        for _ in range(warmup + 1):
            semaphore.zero_()
            out.fill_(math.nan)
            lse.fill_(math.nan)
            launch(*pointers, length, heads, kv_heads, device.multi_processor_count, stream.cuda_stream)
            stream.synchronize()

    if not all(torch.equal(before, after) for before, after in zip(originals, inputs)):
        raise ValueError('FA3 modified its inputs')
    torch.set_float32_matmul_precision('highest')
    output_error, lse_error = check_attention(q, k, v, out, lse)
    print(json.dumps({'calls': warmup + 1, 'output_max_abs': output_error, 'lse_max_abs': lse_error}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, help='Use a D256 fa3_launch library instead of the Hopper Python package')
    parser.add_argument('--warmup', type=int, default=3, help='Warmup launches before the checked run')
    args, profile = parse_profile_options(parser, DEFAULT_PROFILE)
    run_fa3(args.library, warmup=args.warmup, use_profiler=args.use_profiler, profile=profile)


if __name__ == '__main__':
    main()
