"""MLA's kernel ABI and device buffers. AIKET owns the optional recording."""
from __future__ import annotations

import ctypes as ct
from contextlib import ExitStack
from pathlib import Path

from aiket import Profiler
from aiket.profiler import check_cuda


class MLADecodeWrapper(ExitStack):
    """Own a CUDA context for the lifetime of this standalone example."""

    def __init__(self, cubin: Path) -> None:
        super().__init__()
        self.cubin = cubin
        self.cuda = cuda = ct.CDLL('libcuda.so.1')
        check_cuda(cuda.cuInit(0), 'cuInit')
        device = ct.c_int()
        check_cuda(cuda.cuDeviceGet(ct.byref(device), 0), 'cuDeviceGet')
        context = ct.c_void_p()
        check_cuda(cuda.cuCtxCreate_v2(ct.byref(context), 0, device), 'cuCtxCreate')
        self.callback(lambda: check_cuda(cuda.cuCtxDestroy_v2(context), 'cuCtxDestroy'))
        self._plan: ExitStack | None = None
        self._closed = False
        self._ran = False
        self.callback(self._release, closed=True)

    def _release(self, *, closed: bool = False) -> None:
        self._closed = closed
        self._ran = False
        previous, self._plan = self._plan, None
        if previous is not None:
            previous.close()

    def plan(self, *, blocks: int, num_kv: int, use_profiler: bool = False,
             nvcc_command: str | None = None, probe_schedule: str = 'immediate') -> None:
        if self._closed:
            raise RuntimeError('MLA wrapper is closed')
        self._release()
        if blocks <= 0 or num_kv <= 0:
            raise ValueError('Expected positive blocks and num_kv')
        with ExitStack() as resources:
            def allocate(elements: int) -> ct.c_uint64:
                ptr = ct.c_uint64()
                check_cuda(self.cuda.cuMemAlloc_v2(ct.byref(ptr), ct.c_size_t(elements * 4)), 'cuMemAlloc')
                resources.callback(lambda: check_cuda(self.cuda.cuMemFree_v2(ptr), 'cuMemFree'))
                return ptr

            self.kernel = resources.enter_context(Profiler(
                self.cubin, kernel='mla_decode_kernel', grid=(blocks, 1, 1), block=(128, 1, 1),
                source=Path(__file__).with_name('mla_decode.cu'), use_profiler=use_profiler,
                probe_schedule=probe_schedule,
                backend='source' if nvcc_command else 'sass', nvcc_command=nvcc_command,
                capacity=max(128, 6 * num_kv + 2),
            ))
            self.blocks, self.num_kv = blocks, num_kv
            pages = blocks * num_kv
            self.q, self.k, self.v = allocate(blocks * 128), allocate(pages * 128), allocate(pages * 128)
            self.pages, self.out = allocate(pages), allocate(blocks * 128)
            self._args = (self.q, self.k, self.v, self.pages, self.out, ct.c_int32(num_kv), ct.c_int32(128))
            self._plan = resources.pop_all()

    def run(self, q: list[float], k: list[float], v: list[float], pages: list[int]) -> list[float]:
        if self._plan is None:
            raise RuntimeError('Call plan() successfully before run()')
        # An input or transfer error must also invalidate a previous warmup.
        self._ran = False
        n = self.blocks * 128
        page_count = self.blocks * self.num_kv
        if (len(q), len(k), len(v), len(pages)) != (n, page_count * 128, page_count * 128, page_count):
            raise ValueError('MLA input sizes do not match plan')
        if min(pages) < 0 or max(pages) >= page_count:
            raise ValueError('Page index out of range')
        for ptr, data in ((self.q, (ct.c_float * n)(*q)), (self.k, (ct.c_float * len(k))(*k)),
                          (self.v, (ct.c_float * len(v))(*v)), (self.pages, (ct.c_int32 * page_count)(*pages))):
            check_cuda(self.cuda.cuMemcpyHtoD_v2(ptr, data, ct.c_size_t(ct.sizeof(data))), 'cuMemcpyHtoD')
        # NaNs reveal incomplete writes even if the preceding warmup was correct.
        check_cuda(self.cuda.cuMemsetD8_v2(self.out, 255, ct.c_size_t(n * 4)), 'cuMemsetD8')
        self.kernel.launch(*self._args)
        output = (ct.c_float * n)()
        check_cuda(self.cuda.cuMemcpyDtoH_v2(output, self.out, ct.c_size_t(n * 4)), 'cuMemcpyDtoH')
        self._ran = True
        return list(output)

    def benchmark(self, repeats: int = 100) -> float:
        """Time launches on the default stream using the already uploaded inputs."""
        if not self._ran or self.kernel.report is not None or repeats <= 0:
            raise ValueError('Expected a successful uninstrumented run and positive repeats')
        cuda = self.cuda

        def destroy_event(event: ct.c_void_p) -> None:
            check_cuda(cuda.cuEventDestroy_v2(event), 'cuEventDestroy')

        with ExitStack() as events:
            start, end = ct.c_void_p(), ct.c_void_p()
            for event in (start, end):
                check_cuda(cuda.cuEventCreate(ct.byref(event), 0), 'cuEventCreate')
                events.callback(destroy_event, event)
            check_cuda(cuda.cuEventRecord(start, None), 'cuEventRecord')
            for _ in range(repeats):
                self.kernel.launch(*self._args)
            check_cuda(cuda.cuEventRecord(end, None), 'cuEventRecord')
            check_cuda(cuda.cuEventSynchronize(end), 'cuEventSynchronize')
            ms = ct.c_float()
            check_cuda(cuda.cuEventElapsedTime(ct.byref(ms), start, end), 'cuEventElapsedTime')
            return ms.value * 1000 / repeats

    def reset_profiler(self) -> None:
        if self._plan is None:
            raise RuntimeError('Call plan() successfully before reset_profiler()')
        self.kernel.reset_profiler()

    def export_trace(self, path: str | Path, *, capture_dir: Path | None = None) -> dict[str, object]:
        if not self._ran:
            raise RuntimeError('Complete a successful MLA run before exporting')
        return self.kernel.export_trace(path, capture_dir=capture_dir)
