"""Build and invoke the standalone zero-trampoline CUPTI profiler (`aiket profile`)."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import TypedDict

from . import optimize_standalone
from .decode import Capture, collect_trace, rank_captures, summarize_captures
from .elf import Cubin
from .pftrace import write_aligned_captures, write_pftrace_from_dir
from .lines import (
    format_line_site_preview,
    parse_point_spec,
    parse_range_spec,
    resolve_line_sites,
    resolve_source_marker_sites,
)
from .show import format_trace_summary


def _locate_cuda_home() -> Path:
    env_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    if env_home:
        candidate = Path(env_home)
        if candidate.is_dir():
            return candidate
        else:
            pass
    else:
        pass
    nvcc = shutil.which('nvcc')
    if nvcc is not None:
        return Path(nvcc).resolve().parent.parent
    else:
        raise FileNotFoundError('Could not locate CUDA toolkit (set CUDA_HOME or add nvcc to PATH)')


def _locate_cupti_paths(cuda_home: Path) -> tuple[Path, Path]:
    inc_candidates = [
        cuda_home / 'extras' / 'CUPTI' / 'include',
        cuda_home / 'include',
    ]
    lib_candidates = [
        cuda_home / 'extras' / 'CUPTI' / 'lib64',
        cuda_home / 'lib64',
    ]
    inc_dir = next((p for p in inc_candidates if (p / 'cupti.h').is_file()), None)
    lib_dir = next((p for p in lib_candidates if (p / 'libcupti.so').exists()), None)
    if inc_dir is None or lib_dir is None:
        raise FileNotFoundError(f'CUPTI headers/library not found under {cuda_home}')
    else:
        return inc_dir, lib_dir


def build_injector_library(cache_dir: Path | None = None) -> Path:
    """Compile libaiket_inject.so once and cache it by source content hash."""
    source = Path(__file__).resolve().parent / 'runtime' / 'aiket_inject.cpp'
    if not source.is_file():
        raise FileNotFoundError(f'Injector source missing: {source}')
    else:
        pass
    digest = hashlib.sha256(b''.join(path.read_bytes() for path in (source, *sorted(source.parent.glob('*.h'))))).hexdigest()[:12]
    target_dir = cache_dir if cache_dir is not None else Path.home() / '.cache' / 'aiket'
    target_dir.mkdir(parents=True, exist_ok=True)
    lib_path = target_dir / f'libaiket_inject_{digest}.so'
    if lib_path.is_file():
        return lib_path
    else:
        pass
    cuda_home = _locate_cuda_home()
    cupti_inc, cupti_lib = _locate_cupti_paths(cuda_home)
    cxx = shutil.which('g++') or shutil.which('c++')
    if cxx is None:
        raise FileNotFoundError('g++ or c++ compiler required to build libaiket_inject.so')
    else:
        pass
    cuda_inc = cuda_home / 'include'
    cuda_lib = cuda_home / 'lib64'
    cuda_stubs = cuda_lib / 'stubs'
    cmd = [
        cxx, '-O2', '-std=c++17', '-shared', '-fPIC',
        f'-I{cuda_inc}', f'-I{cupti_inc}',
        str(source),
        f'-L{cupti_lib}', f'-Wl,-rpath,{cupti_lib}', '-lcupti',
        f'-L{cuda_lib}',
    ]
    if cuda_stubs.is_dir():
        cmd.append(f'-L{cuda_stubs}')
    else:
        pass
    cmd.extend(['-lcuda', '-o', str(lib_path)])
    subprocess.run(cmd, check=True)
    return lib_path


def write_json(path: Path, obj: dict[str, object], *, readable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as output:
        json.dump(obj, output, indent=2 if readable else None, separators=None if readable else (',', ':'))
        output.write('\n')


def _collect_and_write_outputs(
    trace_bin: Path, launch_meta: Path, ranks_dir: Path, meta_obj: dict[str, object], *,
    out_dir: Path, emit_pftrace: bool = False,
) -> dict[str, object]:
    report_path = out_dir / 'patched.json'
    if not report_path.exists():
        write_json(report_path, meta_obj, readable=True)
    else:
        pass
    captures = rank_captures(ranks_dir, meta_obj)
    if len(captures) > 1:
        # The injector also writes a shared root file. Alias a complete rank
        # there so the root pair is consistent and consumes no extra slabs.
        first = captures[0].path
        for source, dest in ((first, trace_bin), (ranks_dir / f'launch_{first.stem[6:]}.json', launch_meta)):
            dest.unlink(missing_ok=True)
            dest.hardlink_to(source)
        summary = summarize_captures(captures)
        if emit_pftrace:
            write_aligned_captures(captures, summary, out_dir / 'trace.pftrace')
        else:
            pass
    else:
        if captures:
            path = captures[0].path
            path.replace(trace_bin)
            (ranks_dir / f'launch_{path.stem[6:]}.json').replace(launch_meta)
        else:
            pass
        launch = json.loads(launch_meta.read_text())
        capture = Capture(trace_bin, meta_obj, launch)
        with capture.scan() as scan:
            summary = collect_trace(scan, launch_meta=launch)
        if emit_pftrace:
            write_pftrace_from_dir(out_dir, out_dir / 'trace.pftrace')
        else:
            pass
    write_json(out_dir / 'summary.json', summary, readable=True)
    print(format_trace_summary(summary))
    return summary


def run_standalone_profile(
    cubin: Path,
    meta: Path,
    command: Sequence[str],
    *,
    out_dir: Path,
    cache_dir: Path | None = None,
    emit_pftrace: bool = False,
) -> dict[str, object]:
    """Run command under libaiket_inject.so, capture trace, decode, and write reports."""
    if not command:
        raise ValueError('A target command is required after --')
    else:
        pass
    meta_obj = json.loads(meta.read_text())
    env = dict(os.environ)
    kernel_digest = meta_obj.get('original_kernel_sha256')
    cubin_digest = meta_obj.get('original_cubin_sha256')
    if ('original_kernel_sha256' in meta_obj and not kernel_digest and env.get('AIKET_TARGET_KERNEL_SHA256')):
        raise ValueError('Explicit kernel SHA-256 conflicts with the ineligible kernel in the splice report')
    if kernel_digest:
        required = str(kernel_digest).lower()
        if env.get('AIKET_TARGET_KERNEL_SHA256', required).lower() != required:
            raise ValueError('Explicit kernel SHA-256 conflicts with the splice report')
        else:
            env['AIKET_TARGET_KERNEL_SHA256'] = required
        if 'AIKET_TARGET_CUBIN_SHA256' in env:
            env['AIKET_TARGET_CUBIN_SHA256'] = env['AIKET_TARGET_CUBIN_SHA256'].lower()
        else:
            pass
    elif cubin_digest:
        required = str(cubin_digest).lower()
        if env.get('AIKET_TARGET_CUBIN_SHA256', required).lower() != required:
            raise ValueError('Explicit cubin SHA-256 conflicts with the exact-module identity in the splice report')
        else:
            env['AIKET_TARGET_CUBIN_SHA256'] = required
    else:
        pass
    kernel = str(meta_obj['kernel'])
    slab_bytes = meta_obj['warp_slab_bytes']
    if type(slab_bytes) is not int:
        raise ValueError('warp_slab_bytes in the splice report must be an integer')
    from .standalone import init_slab_bytes

    try:
        patched = Cubin.parse(cubin.read_bytes(), kernel)
    except (ValueError, KeyError, IndexError, StopIteration, struct.error) as exc:
        raise ValueError(f'Cannot read the INIT slab stride for {kernel!r} in {cubin}: {exc}') from exc
    encoded_slab = init_slab_bytes(patched)
    if encoded_slab is None:
        raise ValueError(f'Missing or invalid INIT slab stride for {kernel!r} in {cubin}')
    if encoded_slab != slab_bytes:
        raise ValueError(f'INIT slab stride mismatch for {kernel!r}: cubin encodes {encoded_slab} bytes, '
                         f'report declares {slab_bytes}')
    orig_param_count = int(meta_obj['appended_param_ordinal'])
    lib_path = build_injector_library(cache_dir=cache_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    if meta.resolve() != (out_dir / 'patched.json').resolve():
        shutil.copyfile(meta, out_dir / 'patched.json')
    else:
        pass
    ranks_dir = out_dir / 'ranks'
    if ranks_dir.is_dir():
        shutil.rmtree(ranks_dir)
    else:
        pass
    ranks_dir.mkdir(parents=True, exist_ok=True)
    trace_bin = out_dir / 'trace.bin'
    launch_meta = out_dir / 'launch.json'
    for stale in (trace_bin, launch_meta):
        if stale.is_file():
            stale.unlink()
        else:
            pass
    env['CUDA_INJECTION64_PATH'] = str(lib_path.resolve())
    env['AIKET_TARGET_KERNEL'] = kernel
    env['AIKET_PATCHED_CUBIN'] = str(cubin.resolve())
    env['AIKET_SLAB_BYTES'] = str(slab_bytes)
    env['AIKET_ORIG_PARAM_COUNT'] = str(orig_param_count)
    if 'appended_param_offset' in meta_obj:
        env['AIKET_APPENDED_PARAM_OFFSET'] = str(int(meta_obj['appended_param_offset']))
    else:
        pass
    env['AIKET_TRACE_OUT'] = str(trace_bin.resolve())
    env['AIKET_LAUNCH_META_OUT'] = str(launch_meta.resolve())
    env['AIKET_TRACE_DIR'] = str(ranks_dir.resolve())

    subprocess.run(list(command), env=env, check=True)
    has_ranks = bool(list(ranks_dir.glob('launch_*.json')))
    if not has_ranks and (not trace_bin.is_file() or not launch_meta.is_file()):
        raise RuntimeError(
            f'Target kernel was not captured (missing {trace_bin} or {launch_meta}). '
            f'Verify the command launches {kernel}.'
        )
    else:
        pass
    return _collect_and_write_outputs(
        trace_bin,
        launch_meta,
        ranks_dir,
        meta_obj,
        out_dir=out_dir,
        emit_pftrace=emit_pftrace,
    )


def execute_runtime_splice(
    cubin: Path,
    kernel: str,
    config_path: Path,
    out_cubin: Path,
    out_meta: Path,
) -> dict[str, object]:
    """Splice a runtime-captured cubin using a JSON site/splice config (invoked by injector)."""
    cfg = json.loads(config_path.read_text())
    sources = [Path(p) for p in cfg.get('sources', [])]
    ranges = [parse_range_spec(spec) for spec in cfg.get('ranges', [])]
    marks = [parse_point_spec(spec, 'mark') for spec in cfg.get('marks', [])]
    syncs = [parse_point_spec(spec, 'sync') for spec in cfg.get('syncs', [])]
    payloads = cfg.get('payloads', [])
    sites_file = cfg.get('sites')
    capacity = int(cfg.get('capacity', 128))
    overflow_mode = str(cfg.get('overflow_mode', 'stop'))
    extra_registers = int(cfg.get('extra_registers', 0))
    native_effects_raw = cfg.get('native_effects')
    native_effects: bool | None = True if native_effects_raw is True else None
    pack_entry_warpid = bool(cfg.get('pack_entry_warpid', False))

    with tempfile.TemporaryDirectory(prefix='aiket_rt_') as tmpdir:
        tmp = Path(tmpdir)
        if sites_file is not None:
            sites_path = Path(str(sites_file))
            plan_kernel = json.loads(sites_path.read_text()).get('kernel')
            if plan_kernel != kernel:
                raise ValueError(f'Sites plan kernel {plan_kernel!r} differs from launch symbol {kernel!r}')
        elif ranges or marks or syncs:
            plan = resolve_line_sites(
                cubin, ranges=ranges, points=marks + syncs, payload_overrides=payloads, kernel=kernel
            )
            sites_path = tmp / 'sites.json'
            sites_path.write_text(json.dumps(plan, indent=2) + '\n')
            print(format_line_site_preview(plan), file=sys.stderr)
        else:
            plan = resolve_source_marker_sites(
                cubin, sources=sources, payload_overrides=payloads, kernel=kernel
            )
            sites_path = tmp / 'sites.json'
            sites_path.write_text(json.dumps(plan, indent=2) + '\n')
            print(format_line_site_preview(plan), file=sys.stderr)

        out_cubin.parent.mkdir(parents=True, exist_ok=True)
        out_meta.parent.mkdir(parents=True, exist_ok=True)
        report = optimize_standalone(
            cubin,
            sites_path,
            out_cubin,
            capacity=capacity,
            extra_registers=extra_registers,
            native_effects=native_effects,
            overflow_mode=overflow_mode,
            pack_entry_warpid=pack_entry_warpid,
        )
        auto_sidecar = out_cubin.with_suffix('.json')
        out_meta.write_text(json.dumps(report, indent=2) + '\n')
        if auto_sidecar != out_meta and auto_sidecar.is_file():
            auto_sidecar.unlink()
        else:
            pass
        return report


class SpliceConfig(TypedDict, total=False):
    sources: list[str]
    sites: str | None
    marked: str | None
    ranges: list[str]
    marks: list[str]
    syncs: list[str]
    payloads: list[str]
    capacity: int
    overflow_mode: str
    extra_registers: int
    native_effects: bool | None
    pack_entry_warpid: bool


def run_runtime_trace(
    kernel: str,
    command: Sequence[str],
    *,
    splice_config: SpliceConfig,
    out_dir: Path,
    cache_dir: Path | None = None,
    emit_pftrace: bool = False,
    match_substr: bool = True,
    target_cubin_sha256: str | None = None,
) -> dict[str, object]:
    """Run command with runtime CUPTI module interception + content-hashed auto-splice cache."""
    if not kernel:
        raise ValueError('A target --kernel name (exact or substring) is required when --cubin is omitted')
    else:
        pass
    if not command:
        raise ValueError('A target command is required after --')
    else:
        pass
    input_paths = list(splice_config.get('sources', []))
    input_paths.extend(path for path in (splice_config.get('sites'), splice_config.get('marked')) if path is not None)
    input_digests = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in input_paths}
    lib_path = build_injector_library(cache_dir=cache_dir)
    base_cache = cache_dir if cache_dir is not None else Path.home() / '.cache' / 'aiket'
    splice_cache_dir = base_cache / 'spliced'
    splice_cache_dir.mkdir(parents=True, exist_ok=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    ranks_dir = out_dir / 'ranks'
    if ranks_dir.is_dir():
        shutil.rmtree(ranks_dir)
    else:
        pass
    ranks_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / 'splice_config.json'
    config = {**splice_config, 'input_digests': input_digests}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
    patched_meta = out_dir / 'patched.json'
    patched_cubin = out_dir / 'patched.cubin'
    trace_bin = out_dir / 'trace.bin'
    launch_meta = out_dir / 'launch.json'
    for stale in (patched_meta, patched_cubin, trace_bin, launch_meta):
        if stale.is_file():
            stale.unlink()
        else:
            pass

    env = dict(os.environ)
    env['CUDA_INJECTION64_PATH'] = str(lib_path.resolve())
    env['AIKET_AUTO_SPLICE'] = '1'
    if target_cubin_sha256 is not None:
        env['AIKET_TARGET_CUBIN_SHA256'] = target_cubin_sha256.lower()
    else:
        pass
    env['AIKET_TARGET_KERNEL'] = kernel
    env['AIKET_KERNEL_MATCH_SUBSTR'] = '1' if match_substr else '0'
    env['AIKET_SPLICE_PYTHON'] = sys.executable
    env['AIKET_SPLICE_CONFIG'] = str(config_path.resolve())
    env['AIKET_CACHE_DIR'] = str(splice_cache_dir.resolve())
    env['AIKET_PATCHED_META_OUT'] = str(patched_meta.resolve())
    env['AIKET_PATCHED_CUBIN_OUT'] = str(patched_cubin.resolve())
    env['AIKET_TRACE_OUT'] = str(trace_bin.resolve())
    env['AIKET_LAUNCH_META_OUT'] = str(launch_meta.resolve())
    env['AIKET_TRACE_DIR'] = str(ranks_dir.resolve())

    subprocess.run(list(command), env=env, check=True)
    has_ranks = bool(list(ranks_dir.glob('launch_*.json')))
    if (not has_ranks and (not trace_bin.is_file() or not launch_meta.is_file())) or not patched_meta.is_file():
        raise RuntimeError(
            f'Target kernel was not captured or runtime-spliced (missing trace/meta under {out_dir}). '
            f'Verify the command launches a kernel matching {kernel!r} compiled with -lineinfo.'
        )
    else:
        pass
    meta_obj = json.loads(patched_meta.read_text())
    return _collect_and_write_outputs(
        trace_bin,
        launch_meta,
        ranks_dir,
        meta_obj,
        out_dir=out_dir,
        emit_pftrace=emit_pftrace,
    )
