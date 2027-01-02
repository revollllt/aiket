"""Splice and analyze standalone GPU kernel traces."""
from collections.abc import Callable
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, cast

from .timeline.calibration import AnchorCalibrator, ClockAnchor
from .analysis import decode
from .analysis.decode import load_trace, summarize_standalone_buffer

if TYPE_CHECKING:
    from .profiler import Profiler
    from .instrumentation.standalone import optimize_standalone

__all__ = [
    'AnchorCalibrator', 'ClockAnchor', 'Profiler', 'SourceTrace', 'load_trace',
    'summarize_standalone_buffer', 'optimize_standalone',
]


class SourceTrace:
    """Size a zeroed device buffer before launch, then save its host copy."""

    def __init__(self, cubin: str | Path, *, grid: tuple[int, int, int], block: tuple[int, int, int],
                 kernel: str | None = None) -> None:
        if len(grid) != 3 or len(block) != 3 or min(*grid, *block) <= 0 or prod(block) % 32:
            raise ValueError('Expected positive 3D dimensions and a whole number of warps per block')
        from .placement.markers import source_report

        image = Path(cubin).read_bytes()
        self.report = source_report(image, kernel)
        self.grid = grid
        self.block = block
        self.nbytes = prod(grid) * (prod(block) // 32) * cast(int, self.report['warp_slab_bytes'])

    def save(self, directory: str | Path, raw: bytes | bytearray) -> dict[str, object]:
        """Decode one completed device-to-host copy into a new capture directory."""
        if len(raw) != self.nbytes:
            raise ValueError(f'Expected {self.nbytes} trace bytes, got {len(raw)}')
        launch: dict[str, object] = dict(grid=list(self.grid), block=list(self.block))
        scan = decode.StandaloneScan(raw, self.report, self.grid, self.block)
        if scan.missing_headers:
            raise ValueError('Missing or inverted warp anchors. Check AIKET_TRACE_SCOPE and launch dimensions')
        summary = decode.collect_trace(scan, launch_meta=launch)
        output = Path(directory)
        output.mkdir(parents=True)
        (output / 'trace.bin').write_bytes(raw)
        decode.write_json(output / 'launch.json', launch)
        decode.write_json(output / 'patched.json', self.report, readable=True)
        decode.write_json(output / 'summary.json', summary)
        return summary


def __getattr__(name: str) -> "Callable[..., dict[str, object]] | type[Profiler]":
    if name == 'Profiler':
        from .profiler import Profiler

        return Profiler
    if name != 'optimize_standalone':
        raise AttributeError(name)
    from .instrumentation.standalone import optimize_standalone

    return optimize_standalone
