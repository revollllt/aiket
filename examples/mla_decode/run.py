"""Minimal zero-dependency CUDA Driver launcher for examples/mla_decode."""
from __future__ import annotations

import argparse
import ctypes
import math
from pathlib import Path


def _check(status: int, op: str) -> None:
    if status != 0:
        raise RuntimeError(f'{op} failed with CUresult={status}')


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cubin', type=Path, help='Path to compiled mla_decode.cubin')
    parser.add_argument('--blocks', type=int, default=16)
    parser.add_argument('--num-kv', type=int, default=8)
    args = parser.parse_args()

    head_dim = 128
    blocks = args.blocks
    num_kv = args.num_kv
    total_pages = blocks * num_kv

    q_host = [math.sin((i + 1) * 0.13) * 0.5 for i in range(blocks * head_dim)]
    k_host = [math.cos((i + 3) * 0.07) * 0.5 for i in range(total_pages * head_dim)]
    v_host = [math.sin((i + 5) * 0.11) * 0.5 for i in range(total_pages * head_dim)]
    pages_host = list(range(total_pages))

    cuda = ctypes.CDLL('libcuda.so.1')
    _check(cuda.cuInit(0), 'cuInit')
    dev = ctypes.c_int()
    _check(cuda.cuDeviceGet(ctypes.byref(dev), 0), 'cuDeviceGet')
    ctx = ctypes.c_void_p()
    _check(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), 'cuCtxCreate_v2')

    def upload_f32(vals: list[float]) -> ctypes.c_uint64:
        arr = (ctypes.c_float * len(vals))(*vals)
        ptr = ctypes.c_uint64()
        _check(cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.sizeof(arr)), 'cuMemAlloc_v2')
        _check(cuda.cuMemcpyHtoD_v2(ptr, arr, ctypes.sizeof(arr)), 'cuMemcpyHtoD_v2')
        return ptr

    def upload_i32(vals: list[int]) -> ctypes.c_uint64:
        arr = (ctypes.c_int32 * len(vals))(*vals)
        ptr = ctypes.c_uint64()
        _check(cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.sizeof(arr)), 'cuMemAlloc_v2')
        _check(cuda.cuMemcpyHtoD_v2(ptr, arr, ctypes.sizeof(arr)), 'cuMemcpyHtoD_v2')
        return ptr

    d_q = upload_f32(q_host)
    d_k = upload_f32(k_host)
    d_v = upload_f32(v_host)
    d_pages = upload_i32(pages_host)
    out_bytes = blocks * head_dim * 4
    d_out = ctypes.c_uint64()
    _check(cuda.cuMemAlloc_v2(ctypes.byref(d_out), out_bytes), 'cuMemAlloc_v2')
    _check(cuda.cuMemsetD8_v2(d_out, 0, out_bytes), 'cuMemsetD8_v2')

    mod = ctypes.c_void_p()
    raw = args.cubin.read_bytes()
    buf = ctypes.create_string_buffer(raw)
    _check(cuda.cuModuleLoadData(ctypes.byref(mod), buf), 'cuModuleLoadData')
    fn = ctypes.c_void_p()
    _check(cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b'mla_decode_kernel'), 'cuModuleGetFunction')

    k_args = [
        d_q,
        d_k,
        d_v,
        d_pages,
        d_out,
        ctypes.c_int32(num_kv),
        ctypes.c_int32(head_dim),
    ]
    k_ptrs = (ctypes.c_void_p * len(k_args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in k_args])
    _check(
        cuda.cuLaunchKernel(fn, blocks, 1, 1, head_dim, 1, 1, 0, None, k_ptrs, None),
        'cuLaunchKernel',
    )
    _check(cuda.cuCtxSynchronize(), 'cuCtxSynchronize')

    out_arr = (ctypes.c_float * (blocks * head_dim))()
    _check(cuda.cuMemcpyDtoH_v2(out_arr, d_out, out_bytes), 'cuMemcpyDtoH_v2')
    expected = _cpu_reference(q_host, k_host, v_host, pages_host, blocks, num_kv, head_dim)
    max_err = max(abs(float(a) - b) for a, b in zip(out_arr, expected))
    print(f'{args.cubin.name}: blocks={blocks} kv={num_kv} max_abs_err={max_err:.3e}')
    if max_err > 1e-4:
        raise RuntimeError(f'Numerical mismatch: max_abs_err={max_err}')

    for ptr in (d_q, d_k, d_v, d_pages, d_out):
        cuda.cuMemFree_v2(ptr)
    cuda.cuModuleUnload(mod)
    cuda.cuCtxDestroy_v2(ctx)


if __name__ == '__main__':
    main()
