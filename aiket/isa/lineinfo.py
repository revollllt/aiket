"""Acquire nvdisasm listings and retain raw instruction fields and inline frames."""
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import re
import shutil
import subprocess

from .elf import Cubin, discover_single_kernel

LINE_INFO_RE = re.compile(r'//##\s+File\s+"([^"]+)",\s+line\s+(\d+)(?:\s+inlined\s+at\s+"([^"]+)",\s+line\s+(\d+))?')
INSN_RE = re.compile(r'/\*([0-9a-fA-F]+)\*/\s+(?:(@!?U?P[0-6]|@!?U?PT)\s+)?([A-Z][A-Za-z0-9_.]*)(?:\s+(.*?))?\s*;')


class KernelImage:
    """One selected kernel. Reuse its original listing within this request only."""

    def __init__(self, path: Path, kernel: str | None) -> None:
        self.path = path
        binary = path.read_bytes()
        self.symbol = kernel if kernel is not None else discover_single_kernel(binary)
        self.cubin = Cubin.parse(binary, self.symbol)

    @cached_property
    def listing(self) -> str:
        return line_info_listing(self.path)


_WRAPPER_PATH_MARKERS = (
    '/usr/local/cuda',
    '/include/crt/',
    '/include/cutlass/',
    '/include/cute/',
    '/ptx/',
    '/common/',
    '/targets/x86_64-linux/include/',
)


def pick_caller_frame(frames: Sequence[tuple[str, int]]) -> tuple[str, int] | None:
    """Return the innermost non-wrapper caller frame, falling back to frames[1]."""
    if len(frames) < 2:
        return None
    leaf = frames[0]
    for candidate in frames[1:]:
        if candidate == leaf:
            continue
        norm = candidate[0].replace('\\', '/')
        if not any(marker in norm for marker in _WRAPPER_PATH_MARKERS):
            return candidate
    for candidate in frames[1:]:
        if candidate != leaf:
            return candidate
    return None


@dataclass(frozen=True)
class SourceRow:
    pc: int
    opcode: str
    predicate: str | None
    operands: str
    frames: tuple[tuple[str, int], ...]  # ((full_path, line_no), ...)

    @property
    def text(self) -> str:
        prefix = f'{self.predicate} ' if self.predicate is not None else ''
        suffix = f' {self.operands}' if self.operands else ''
        return f'{prefix}{self.opcode}{suffix}'


def pc_strings(raw: object) -> Iterator[tuple[int, str]]:
    """Read text indexed by integer or serialized PCs, skipping malformed entries."""
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            if isinstance(value, str):
                try:
                    pc = int(key, 0) if isinstance(key, str) else int(key)
                except (TypeError, ValueError):
                    continue
                yield pc, value


def pc_pairs(raw: object) -> Iterator[tuple[int, tuple[int, int]]]:
    """Read PC-indexed source locations or probe spans from saved metadata."""
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
                continue
            try:
                pc = int(key, 0) if isinstance(key, str) else int(key)
                pair = int(value[0]), int(value[1])
            except (TypeError, ValueError):
                continue
            yield pc, pair


def instruction_form(arch: int, word: int, text: str) -> tuple[str, tuple[tuple[int, str], ...]]:
    """Match the original disassembly and word. Ambiguous aliases keep the saved layout."""
    from .common import split_instruction_guard
    from .denvdis import matching_forms, operand_fields

    body = split_instruction_guard(text)[1]
    family = body.split()[0].partition('.')[0]
    candidates = matching_forms(arch, word, family)
    if not candidates:
        return 'unmatched', ()
    if len(candidates) != 1:
        return 'ambiguous', ()
    name, layout = candidates[0]
    return name, operand_fields(family, layout)


def line_info_listing(cubin: Path) -> str:
    disassembler = shutil.which('nvdisasm')
    if disassembler is None:
        raise FileNotFoundError('nvdisasm must be available on PATH')
    return subprocess.run(
        [disassembler, '--print-line-info-inline', str(cubin.resolve())],
        stdout=subprocess.PIPE, text=True, check=True,
    ).stdout


def parse_source_rows(listing: str, kernel: str) -> list[SourceRow]:
    """Read one exact .text section, keeping full paths and repeated instruction locations."""
    section = f'.text.{kernel}'
    declaration = re.compile(r'\.section\s+' + re.escape(section) + r'(?=[,\s]|$)')
    lines = iter(line.strip() for line in listing.splitlines())
    for line in lines:
        if line == section + ':' or declaration.match(line):
            break
    else:
        raise ValueError(f'Could not locate {section} in nvdisasm listing')

    frames: list[tuple[str, int]] = []
    new_location = True
    rows: list[SourceRow] = []
    for line in lines:
        if line.startswith('//---------------------') or re.match(r'\.section\s', line):
            break
        location = LINE_INFO_RE.search(line)
        if location is not None:
            if new_location:
                frames = []
                new_location = False
            for path, number in ((location[1], location[2]), (location[3], location[4])):
                if path is None:
                    continue
                frame = (path, int(number))
                if not frames or frame != frames[-1]:
                    frames.append(frame)
            continue
        instruction = INSN_RE.search(line)
        if instruction is None:
            continue
        new_location = True
        rows.append(SourceRow(int(instruction[1], 16), instruction[3], instruction[2],
                              (instruction[4] or '').strip(), tuple(frames)))
    if not rows:
        raise ValueError(f'No instructions parsed from {section} (verify cubin has -lineinfo)')
    return rows
