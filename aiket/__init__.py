"""Splice and analyze standalone GPU kernel traces."""
from collections.abc import Callable
from typing import TYPE_CHECKING

from .calibration import AnchorCalibrator, ClockAnchor
from .decode import SourceTrace, load_trace, summarize_standalone_buffer

if TYPE_CHECKING:
    from .standalone import optimize_standalone

__all__ = [
    'AnchorCalibrator', 'ClockAnchor', 'SourceTrace', 'load_trace',
    'summarize_standalone_buffer', 'optimize_standalone',
]


def __getattr__(name: str) -> Callable[..., dict[str, object]]:
    if name != 'optimize_standalone':
        raise AttributeError(name)
    from .standalone import optimize_standalone

    return optimize_standalone
