"""Direct CUDA Driver launches for wrappers that own an ordinary kernel call."""
from __future__ import annotations

import ctypes as ct
from contextlib import AbstractContextManager, ExitStack
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Literal, cast

from .analysis.decode import collect_trace, write_json
from .analysis.findings import summarize_findings
from .instrumentation.schedule import PROBE_SCHEDULES
from .instrumentation.source import build_source_trace, kernel_parameters
from .instrumentation.standalone import splice_plan
from .isa.elf import Cubin
from .placement.plan import resolve_sites
from .placement.sites import SpliceConfig
from .timeline.scan import StandaloneScan
from .timeline.trace_format import Dimensions
from .views.pftrace import TrackWriter, packet_stream

KernelArg = ct.c_uint64 | ct.c_int64 | ct.c_void_p | ct.c_uint32 | ct.c_int32 | ct.c_float | ct.c_double | ct.Structure


def check_cuda(status: int, operation: str) -> None:
    if status:
        raise RuntimeError(f'{operation} failed with CUresult={status}')


class Profiler(AbstractContextManager['Profiler']):
    """Load one original or instrumented cubin in the caller's current CUDA context.

    Use as a context manager. All launches and clears use the supplied stream.
    Pass kernel arguments as ctypes values, including device pointers as c_uint64.
    """

    def __init__(self, cubin: Path, *, kernel: str, grid: Dimensions, block: Dimensions,
                 use_profiler: bool = False, source: Path | None = None,
                 backend: Literal['sass', 'source'] = 'sass', capacity: int = 128,
                 probe_schedule: str = 'immediate', nvcc_command: str | None = None,
                 stream: int = 0, shared_bytes: int = 0) -> None:
        if len(grid) != 3 or len(block) != 3 or min(*grid, *block) <= 0 or prod(block) % 32:
            raise ValueError('Expected positive 3D dimensions and a whole number of warps per block')
        if max(*grid, *block) >= 1 << 32 or not 0 <= shared_bytes < 1 << 32:
            raise ValueError('CUDA launch dimensions and shared memory size must fit unsigned 32-bit arguments')
        if use_profiler and backend == 'sass' and prod(grid) * prod(block) > 1 << 32:
            raise ValueError('The SASS recorder uses a 32-bit global thread index')
        self.grid, self.block = grid, block
        self.stream = ct.c_void_p(stream)
        self.shared_bytes = shared_bytes
        self._ready = False
        self._trace = ct.c_uint64()
        self.report: dict[str, object] | None = None
        self.sites: dict[str, object] | None = None
        if use_profiler:
            if probe_schedule not in PROBE_SCHEDULES:
                raise ValueError(f'Unknown probe schedule {probe_schedule!r}')
            if backend == 'source' and probe_schedule != 'immediate':
                raise ValueError('Probe scheduling requires the SASS backend')
            if source is None or capacity <= 0:
                raise ValueError('Direct event profiling requires CUDA source and positive capacity')
            with TemporaryDirectory(prefix='aiket-direct-') as tmp:
                output = Path(tmp) / 'patched.cubin'
                if backend == 'sass':
                    config: SpliceConfig = dict(sources=[str(source)], capacity=capacity,
                                                probe_schedule=probe_schedule)
                    original, self.sites = resolve_sites(cubin, kernel, config)
                    self.report = splice_plan(original, self.sites, config, output, output.with_suffix('.json'))
                elif backend == 'source':
                    self.report = build_source_trace(cubin, source, output, kernel=kernel, capacity=capacity,
                                                     nvcc_command=nvcc_command, database=None)
                else:
                    raise ValueError(f'Unknown profiling backend {backend!r}')
                binary = output.read_bytes()
        else:
            binary = cubin.read_bytes()
        parameters = kernel_parameters(Cubin.parse(binary, kernel))
        if self.report is not None:
            if parameters[-1:] != [(self.report['appended_param_ordinal'], self.report['appended_param_offset'], 8)]:
                raise ValueError('Recorder must end with its trace buffer pointer')
            parameters.pop()
        self._sizes = tuple(size for _, _, size in parameters)
        self._cuda = cuda = ct.CDLL('libcuda.so.1')
        self._function = ct.c_void_p()
        with ExitStack() as resources:
            module = ct.c_void_p()
            check_cuda(cuda.cuModuleLoadData(ct.byref(module), binary), 'cuModuleLoadData')
            resources.callback(lambda: check_cuda(cuda.cuModuleUnload(module), 'cuModuleUnload'))
            check_cuda(cuda.cuModuleGetFunction(ct.byref(self._function), module, kernel.encode()), 'cuModuleGetFunction')
            if self.report is not None:
                slab = cast(int, self.report['warp_slab_bytes'])
                self._nbytes = prod(grid) * (prod(block) // 32) * slab
                # Compact slabs use low address bits as a cursor, just as in the injector.
                alignment = slab if slab & (slab - 1) == 0 else 1
                base = ct.c_uint64()
                size = self._nbytes + alignment - 1
                if size >= 1 << 64:
                    raise ValueError('Trace allocation exceeds CUDA size_t')
                check_cuda(cuda.cuMemAlloc_v2(ct.byref(base), ct.c_size_t(size)), 'cuMemAlloc')
                resources.callback(lambda: check_cuda(cuda.cuMemFree_v2(base), 'cuMemFree'))
                self._trace.value = (base.value + alignment - 1) & -alignment
            self._resources = resources.pop_all()

    def reset_profiler(self) -> None:
        """Invalidate the last capture and enqueue a clear before the next launch."""
        self._ready = False
        if not self._function.value:
            raise RuntimeError('Profiler is closed')
        if self.report is not None:
            check_cuda(self._cuda.cuMemsetD8Async(self._trace, 0, ct.c_size_t(self._nbytes), self.stream),
                       'cuMemsetD8Async')

    def launch(self, *args: KernelArg) -> None:
        """Enqueue one kernel. Only the most recent successful call can be exported."""
        self._ready = False
        if tuple(map(ct.sizeof, args)) != self._sizes:
            raise ValueError(f'Expected kernel argument sizes {self._sizes}')
        self.reset_profiler()
        if self.report is not None:
            args = (*args, self._trace)
        pointers = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
        check_cuda(self._cuda.cuLaunchKernel(self._function, *self.grid, *self.block, self.shared_bytes,
                                             self.stream, pointers, None), 'cuLaunchKernel')
        self._ready = self.report is not None

    def export_trace(self, path: str | Path, *, capture_dir: Path | None = None) -> dict[str, object]:
        """Synchronize, decode and write Perfetto. Optionally save a fresh offline capture."""
        if not self._ready or self.report is None:
            raise RuntimeError('Run successfully with use_profiler=True before exporting')
        if capture_dir is not None and capture_dir.exists():
            raise FileExistsError(f'Choose a new capture directory: {capture_dir}')
        if not str(path).endswith(('.pftrace', '.pftrace.gz')):
            raise ValueError('Expected a .pftrace or .pftrace.gz destination')
        self._ready = False
        check_cuda(self._cuda.cuStreamSynchronize(self.stream), 'cuStreamSynchronize')
        raw = bytearray(self._nbytes)
        check_cuda(self._cuda.cuMemcpyDtoH_v2((ct.c_char * len(raw)).from_buffer(raw), self._trace,
                                               ct.c_size_t(self._nbytes)), 'cuMemcpyDtoH')
        self._ready = True
        scan = StandaloneScan(raw, self.report, self.grid, self.block)
        if scan.missing_headers:
            raise ValueError('Missing or inverted warp anchors in direct launch')
        launch = dict(kernel=scan.kernel, grid=list(self.grid), block=list(self.block),
                      trace_bytes=self._nbytes, slab_bytes=scan.slab, launch_count=1)
        summary = collect_trace(scan, launch_meta=launch)
        summary['findings'] = summarize_findings(scan)
        if capture_dir is not None:
            capture_dir.mkdir(parents=True)
            (capture_dir / 'trace.bin').write_bytes(raw)
            write_json(capture_dir / 'launch.json', launch)
            write_json(capture_dir / 'patched.json', self.report, readable=True)
            write_json(capture_dir / 'summary.json', summary)
            if self.sites is not None:
                write_json(capture_dir / 'sites.json', self.sites, readable=True)
        with packet_stream(path) as stream:
            TrackWriter(stream).scan(scan, None, None, None, 0, None)
        return summary

    def close(self) -> None:
        self._ready = False
        self._function.value = None
        self._resources.close()

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.close()
