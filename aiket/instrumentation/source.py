"""Compile named CUDA markers into a launch-compatible source recorder."""
from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess
from tempfile import TemporaryDirectory

from ..isa.elf import Cubin, decode_attributes, discover_single_kernel
from ..placement.markers import NamedMarker, closing_offset, cuda_text, named_markers, source_report
from ..placement.sites import MAX_STANDALONE_SITES, WARP_HEADER_BYTES, WARP_RECORD_BYTES


def instrument_source(path: Path, kernel: str) -> tuple[str, list[NamedMarker]]:
    """Lower direct named markers in one C-linkage kernel to recorder calls."""
    source = path.read_text()
    text, code = cuda_text(source)
    signature = re.compile(r'\bextern\s+"C"\s+__global__\s+void\s+' + re.escape(kernel) + r'\s*\(')
    matches = [m for m in signature.finditer(text) if code.startswith('extern', m.start())]
    if len(matches) != 1:
        raise ValueError(f'{path}: expected one direct extern "C" __global__ void {kernel}(...) definition')
    opening = matches[0].end() - 1
    close = closing_offset(code, opening, path)
    body = close + 1
    while body < len(code) and code[body].isspace():
        body += 1
    if not code.startswith('{', body):
        line = code.count('\n', 0, close) + 1
        raise ValueError(f'{path}:{line}: expected a kernel body')
    end = closing_offset(code, body, path)
    directive = re.search(r'(?m)^\s*#\s*(?:if|else|elif|endif|define|undef|include)\w*', code[opening:end])
    if directive:
        line = code.count('\n', 0, opening + directive.end()) + 1
        raise ValueError(f'{path}:{line}: conditional compilation or macros inside the kernel need explicit sites')
    markers = list(named_markers(text, code, path))
    if not markers:
        raise ValueError(f'{path}: expected direct named markers inside {kernel}')
    if len(markers) > MAX_STANDALONE_SITES:
        lines = ', '.join(str(m.line) for m in markers[MAX_STANDALONE_SITES:])
        raise ValueError(f'{path}: more than {MAX_STANDALONE_SITES} static sites at lines {lines}')
    params = text[opening + 1:close].strip()
    if params == 'void' or not params:
        prefix = source[:opening + 1] + '\n' * source.count('\n', opening, close)
    else:
        prefix = source[:close] + ', '
    declarations = ['#include "aiket_markers.cuh"']
    parts = [prefix, 'void* aiketTraceBuffer', source[close:body + 1], ' AIKET_TRACE_SCOPE(aiketTraceBuffer);']
    cursor = body + 1
    starts: dict[str, deque[int]] = defaultdict(deque)
    for site_id, marker in enumerate(markers, 1):
        location = f'{path}:{marker.line}'
        if not body < marker.start < end:
            raise ValueError(f'{location}: expected all named markers inside {kernel}')
        if marker.start < cursor or len(marker.name.encode()) > 128:
            raise ValueError(f'{location}: nested marker call or name longer than 128 bytes')
        if marker.phase == 'start':
            starts[marker.name].append(marker.line)
        elif marker.phase == 'end':
            if not starts[marker.name]:
                raise ValueError(f'{location}: unmatched end for {marker.name!r}')
            starts[marker.name].popleft()
        declarations.append(f'AIKET_DECLARE_SITE({site_id}, "{marker.phase}", "{marker.name}");')
        if marker.payload is not None:
            declarations.append(f'AIKET_DECLARE_PAYLOAD({site_id});')
        cursor = marker.end
    for name, pending in starts.items():
        if pending:
            raise ValueError(f'{path}:{pending[0]}: unclosed start for {name!r}')

    cursor = body + 1
    sites = enumerate(markers, 1)
    for site_id, marker in sites:
        parts.append(source[cursor:marker.start])
        cursor = marker.end
        # Only combine two standalone statements. In particular, the end in
        # "if (cond) END; START;" does not necessarily execute with the start.
        following = markers[site_id] if site_id < len(markers) else None
        if (marker.phase == 'end' and marker.payload is None
                and following is not None and following.phase == 'start'
                and text[body:marker.start].rstrip().endswith(('{', '}', ';'))
                and text[marker.end:following.start].strip() == ';'
                and text[following.end:end].lstrip().startswith(';')
                and (following.payload is None or re.fullmatch(r'[A-Za-z_]\w*|[0-9]+', following.payload))):
            start_id, start = next(sites)
            # Keep the payload on its original source line (e.g. __LINE__).
            padding = '\n' * (start.payload_line - marker.line)
            parts.append(f'aiketRecorder.boundary<{site_id}, {start_id}>({padding}{start.payload or "0u"})')
            cursor = start.end
        elif marker.phase == 'sync':
            parts.append(f'AIKET_SYNC_ANCHOR({site_id})')
        elif marker.payload is None:
            parts.append(f'AIKET_MARK({site_id})')
        else:
            padding = '\n' * (marker.payload_line - marker.line)
            parts.append(f'AIKET_MARK_PAYLOAD({site_id}, ({padding}{marker.payload}))')
        removed_lines = source.count('\n', marker.start, cursor) - parts[-1].count('\n')
        parts.append('\n' * removed_lines)
    parts.append(source[cursor:])
    declarations.append(f'#line 1 {json.dumps(str(path.resolve()))}')
    return '\n'.join(declarations) + '\n' + ''.join(parts), markers


def nvcc_build_command(source: Path, shadow: Path, output: Path, capacity: int, *,
                       nvcc_command: str | None, database: Path | None) -> tuple[Path, list[str]]:
    """Replay the selected nvcc invocation in its original working directory."""
    source = source.resolve()
    if nvcc_command:
        directory, args = Path.cwd(), shlex.split(nvcc_command)
    else:
        if database is None:
            database = next((parent / 'compile_commands.json' for parent in source.parents
                             if (parent / 'compile_commands.json').is_file()), None)
        if database is None:
            raise ValueError('Provide --nvcc-command or --compile-commands for the source backend')
        entries = [entry for entry in json.loads(database.read_text())
                   if (Path(entry['directory']) / entry['file']).resolve() == source]
        if len(entries) != 1:
            raise ValueError(f'{database}: found {len(entries)} commands for {source}, specify --nvcc-command')
        entry = entries[0]
        directory = Path(entry['directory'])
        args = entry['arguments'] if 'arguments' in entry else shlex.split(entry['command'])
    if not args or Path(args[0]).name != 'nvcc':
        raise ValueError('Expected a direct nvcc command, without a shell or compiler wrapper')
    if capacity <= 0 or WARP_HEADER_BYTES + (capacity + 2) * WARP_RECORD_BYTES >= 1 << 31:
        raise ValueError('Source capacity must be positive and fit a slab smaller than 2 GiB')
    command = [args[0], '-I', str(source.parent), '-I', str(Path(__file__).resolve().parents[1] / 'include')]
    inputs = 0
    remaining = iter(args[1:])
    for arg in remaining:
        option, separator, _ = arg.partition('=')
        if option in ('-o', '--output-file', '-MF', '-MT', '--dependency-output',
                      '--dependency-target-name', '--dependency-file'):
            if not separator and next(remaining, None) is None:
                raise ValueError(f'Missing value after {arg}')
        elif option in ('-c', '--compile', '-cubin', '--cubin', '-M', '-MM', '-MD', '-MMD',
                        '--generate-dependencies', '--generate-dependencies-with-compile',
                        '--generate-nonsystem-dependencies', '--generate-nonsystem-dependencies-with-compile'):
            continue
        elif arg.startswith(('-o', '-MF', '-MT', '--options-file', '@', '-DAIKET_SOURCE_CAPACITY')):
            raise ValueError(f'Unsupported build option {arg!r}, pass a direct --nvcc-command')
        elif arg.endswith('.cu'):
            if (directory / arg).resolve() != source:
                raise ValueError(f'Unexpected CUDA input {arg!r}, expected {source}')
            inputs += 1
            command.append(str(shadow.resolve()))
        else:
            command.append(arg)
    if inputs != 1:
        raise ValueError(f'Expected exactly one {source} input in the nvcc command')
    command.extend([f'-DAIKET_SOURCE_CAPACITY={capacity}', '-cubin', '-o', str(output.resolve())])
    return directory, command


def kernel_parameters(image: Cubin) -> list[tuple[int, int, int]]:
    """Return the ordinal, byte offset and byte size from EIATTR_KPARAM_INFO."""
    parameters = []
    for attribute in decode_attributes(image.sections[image.info_index].data):
        if attribute.kind not in (0x17, 0x45):
            continue
        if not isinstance(attribute.value, bytes):
            raise ValueError('Malformed CUDA parameter record')
        ordinal, offset, flags = struct.unpack('<4xHHI', attribute.value)
        size = flags if attribute.kind == 0x45 else (flags >> 18) & 0x3fff
        parameters.append((ordinal, offset, size))
    return sorted(parameters)


def build_source_trace(cubin: Path, source: Path, output: Path, *, kernel: str | None, capacity: int,
                       nvcc_command: str | None, database: Path | None) -> dict[str, object]:
    """Build a shadow kernel and verify that the existing launcher can supply its arguments."""
    original = cubin.read_bytes()
    name = kernel or discover_single_kernel(original)
    if not re.fullmatch(r'[A-Za-z_]\w*', name):
        raise ValueError(f'{source}: expected a C-linkage kernel name, got {name!r}')
    instrumented, markers = instrument_source(source, name)
    clean = Cubin.parse(original, name)
    with TemporaryDirectory(prefix='aiket-source-') as directory:
        shadow = Path(directory) / source.name
        shadow.write_text(instrumented)
        compiled = Path(directory) / 'source.cubin'
        build_dir, command = nvcc_build_command(source, shadow, compiled, capacity,
                                               nvcc_command=nvcc_command, database=database)
        print(f'Source recording for {name} (lane 0, {capacity} slots per warp, stop on overflow)')
        for site_id, marker in enumerate(markers, 1):
            print(f'[{site_id}] {marker.name} {marker.phase} at {source}:{marker.line} '
                  f'payload={marker.payload or "none"}')
        print(f'Build in {build_dir}: {shlex.join(command)}', flush=True)
        subprocess.run(command, cwd=build_dir, check=True)
        image = compiled.read_bytes()
    candidate = Cubin.parse(image, name)
    parameters = kernel_parameters(clean)
    offset = (clean.parameter_size + 7) & ~7
    if clean.arch != candidate.arch or kernel_parameters(candidate) != [*parameters, (len(parameters), offset, 8)]:
        raise ValueError(f'{name}: source build changed the target architecture or kernel parameter layout')
    report = source_report(image, name)
    expected = [dict(site_id=i, phase=m.phase, name=m.name, has_payload=m.payload is not None)
                for i, m in enumerate(markers, 1)]
    if report['capacity_per_warp'] != capacity or report['sites'] != expected:
        raise ValueError(f'{name}: compiled recorder declarations differ from the requested markers')
    output.write_bytes(image)
    report.update(arch=clean.arch, original_cubin_sha256=hashlib.sha256(original).hexdigest(),
                  appended_param_ordinal=len(parameters), appended_param_offset=offset,
                  original_register_count=clean.register_count, candidate_register_count=candidate.register_count)
    print(f'Source recorder {output} (GPR={clean.register_count}->{candidate.register_count}, '
          f'slab={report["warp_slab_bytes"]}B)')
    return report
