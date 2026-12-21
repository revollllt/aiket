"""Select rank buffers and launch metadata. Map uncompressed traces only while scanning."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import json
from mmap import ACCESS_READ, mmap
from pathlib import Path
from typing import cast

from ..calibration import DEFAULT_SM_CLOCK_MHZ
from ..trace_format import Dimensions
from .scan import Buffer, StandaloneScan, dimensions


class InvalidLaunch(ValueError):
    """A legacy summary can be used when its launch metadata is unreadable."""


@dataclass
class Capture:
    path: Path
    report: Mapping[str, object]
    launch: Mapping[str, object]
    cluster_override: Dimensions | None = None

    @classmethod
    def from_dir(cls, directory: str | Path) -> Capture:
        return captures_from_dir(Path(directory))[0]

    def machine_fields(self, table: Mapping[str, object] | None) -> dict[str, object] | None:
        """Share generated operand layouts in the HTML without changing saved SASS or dependency links."""
        arch = self.report.get('arch')
        if not table or table.get('version') != 1 or not isinstance(arch, int):
            return None
        encoding = cast(Mapping[str, object] | None, table.get('encoding'))
        if not encoding or encoding.get('version') != 1:
            return None
        from ..lineinfo import instruction_form

        instructions = cast(Mapping[str | int, str], table['instructions'])
        words = cast(Mapping[str | int, tuple[str, int]], encoding['words'])
        forms: dict[tuple[str, tuple[tuple[int, str], ...]], int] = {}
        indices = {}
        for pc, word in words.items():
            form = instruction_form(arch, int(word[0], 16), instructions[pc])
            if form[0] == 'unmatched':
                continue
            indices[pc] = forms.setdefault(form, len(forms))
        return dict(arch=arch, indices=indices, forms=list(forms))

    @contextmanager
    def buffer(self) -> Iterator[Buffer]:
        if self.path.suffix == '.gz':
            with gzip.open(self.path, 'rb') as compressed:
                yield compressed.read()
        else:
            with self.path.open('rb') as stream:
                if self.path.stat().st_size == 0:
                    yield b''
                else:
                    with mmap(stream.fileno(), 0, access=ACCESS_READ) as raw:
                        yield raw

    @contextmanager
    def scan(self, sm_clock_mhz: float = DEFAULT_SM_CLOCK_MHZ) -> Iterator[StandaloneScan]:
        if not self.launch.get('grid') or not self.launch.get('block'):
            raise ValueError('Raw trace decoding requires launch grid and block dimensions')
        with self.buffer() as raw:
            yield StandaloneScan(raw, self.report, dimensions(cast(Sequence[int], self.launch['grid'])),
                                 dimensions(cast(Sequence[int], self.launch['block'])), sm_clock_mhz,
                                 cluster=self.cluster_override, launch_cluster=cast(Sequence[int] | None, self.launch.get('cluster')))


def rank_captures(directory: Path, report: Mapping[str, object], cluster: Dimensions | None = None) -> list[Capture]:
    captures: list[Capture] = []
    for path in sorted(directory.glob('trace_*.bin')):
        launch_path = directory / f'launch_{path.stem[6:]}.json'
        captures.append(Capture(path, report, json.loads(launch_path.read_text()), cluster))
    for path in directory.glob('launch_*.json'):
        if not (directory / f'trace_{path.stem[7:]}.bin').is_file():
            raise FileNotFoundError(f'Missing rank buffer for {path}')
    captures.sort(key=lambda c: (int(cast(int | str, c.launch['rank'])) if c.launch.get('rank') is not None else 10**9,
                                 int(cast(int | str, c.launch.get('device', 0)))))
    return captures


def read_capture(
    path: Path, *, meta: Path | None = None, launch_path: Path | None = None,
    grid: Sequence[int] | None = None, block: Sequence[int] | None = None, cluster: Dimensions | None = None,
    report: Mapping[str, object] | None = None,
) -> Capture:
    """Resolve raw buffer metadata and command-line dimension overrides before mapping the trace."""
    launch_file = launch_path or path.with_name('launch.json')
    try:
        launch = json.loads(launch_file.read_text()) if launch_path or launch_file.exists() else {}
    except json.JSONDecodeError as error:
        raise InvalidLaunch(f'{launch_file} is invalid: {error}') from error
    if grid is not None:
        launch['grid'] = grid
    if block is not None:
        launch['block'] = block
    if report is None:
        report = json.loads((meta or path.with_name('patched.json')).read_text())
    return Capture(path, report, launch, cluster)


def captures_from_dir(directory: Path, *, cluster: Dimensions | None = None, meta: Path | None = None,
                      grid: Dimensions | None = None, block: Dimensions | None = None) -> list[Capture]:
    """Prefer sorted rank files over the shared copy of the first launch."""
    report = json.loads((meta or directory / 'patched.json').read_text())
    return rank_captures(directory / 'ranks', report, cluster) or [
        read_capture(directory / 'trace.bin', report=report, grid=grid, block=block, cluster=cluster)
    ]
