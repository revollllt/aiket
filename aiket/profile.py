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

from .auto_sites import discover_auto_sites
from .elf import Cubin
from .lines import (
    format_line_site_preview,
    parse_point_spec,
    parse_range_spec,
    resolve_line_sites,
    resolve_source_marker_sites,
)
from .markers import source_report
from .standalone import init_slab_bytes, optimize_standalone


def _locate_cuda_home() -> Path:
    env_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    if env_home:
        candidate = Path(env_home)
        if candidate.is_dir():
            return candidate
    nvcc = shutil.which('nvcc')
    if nvcc is not None:
        return Path(nvcc).resolve().parent.parent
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
    return inc_dir, lib_dir


def build_injector_library(cache_dir: Path | None = None) -> Path:
    """Cache the injector by source, toolchain and link mode."""
    runtime = Path(__file__).resolve().parent / 'runtime'
    source = runtime / 'aiket_inject.cpp'
    version_script = runtime / 'aiket_inject.map'
    for path in (source, version_script):
        if not path.is_file():
            raise FileNotFoundError(f'Injector build input missing: {path}')

    cuda_home = _locate_cuda_home()
    cupti_inc, cupti_lib = _locate_cupti_paths(cuda_home)
    cxx = shutil.which('g++') or shutil.which('c++')
    if cxx is None:
        raise FileNotFoundError('g++ or c++ compiler required to build libaiket_inject.so')
    cxx_path = Path(cxx).resolve()
    cuda_inc = (cuda_home / 'include').resolve()
    cuda_lib = (cuda_home / 'lib64').resolve()
    cupti_inc = cupti_inc.resolve()
    cupti_lib = cupti_lib.resolve()
    archive = subprocess.run([cxx, '-print-file-name=libstdc++.a'], capture_output=True, text=True, check=True)
    archive_path = Path(archive.stdout.strip()).resolve()
    static_libstdcxx = archive_path.is_file()

    digest = hashlib.sha256()
    for path in (source, *sorted(runtime.glob('*.h')), version_script):
        digest.update(path.read_bytes())
    digest.update(json.dumps([
        cxx, str(cxx_path), str(cuda_inc), str(cuda_lib), str(cupti_inc), str(cupti_lib),
        str(archive_path) if static_libstdcxx else '',
    ]).encode())
    target_dir = cache_dir if cache_dir is not None else Path.home() / '.cache' / 'aiket'
    lib_path = target_dir / f'libaiket_inject_{digest.hexdigest()[:12]}.so'
    if lib_path.is_file():
        return lib_path
    target_dir.mkdir(parents=True, exist_ok=True)

    # Keep the injector independent of an older libstdc++ already loaded by the host.
    static_flags = ['-static-libstdc++', '-static-libgcc', '-Wl,--exclude-libs,ALL'] if static_libstdcxx else []
    cuda_stubs = cuda_lib / 'stubs'
    cmd = [
        cxx, '-O2', '-std=c++17', '-shared', '-fPIC',
        f'-Wl,--version-script={version_script}', *static_flags,
        f'-I{cuda_inc}', f'-I{cupti_inc}',
        str(source),
        f'-L{cupti_lib}', f'-Wl,-rpath,{cupti_lib}', '-lcupti',
        f'-L{cuda_lib}',
        *([f'-L{cuda_stubs}'] if cuda_stubs.is_dir() else []),
        '-lcuda',
    ]
    with tempfile.NamedTemporaryFile(prefix=f'.{lib_path.name}.', suffix='.tmp', dir=target_dir, delete=False) as output:
        tmp_path = Path(output.name)
    try:
        subprocess.run([*cmd, '-o', str(tmp_path)], check=True)
        os.replace(tmp_path, lib_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return lib_path


def run_standalone_profile(
    cubin: Path,
    meta: Path,
    command: Sequence[str],
    *,
    out_dir: Path,
    cache_dir: Path | None = None,
) -> None:
    """Run the target under libaiket_inject.so and capture raw warp slabs."""
    if not command:
        raise ValueError('A target command is required after --')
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
        env['AIKET_TARGET_KERNEL_SHA256'] = required
        if 'AIKET_TARGET_CUBIN_SHA256' in env:
            env['AIKET_TARGET_CUBIN_SHA256'] = env['AIKET_TARGET_CUBIN_SHA256'].lower()
    elif cubin_digest:
        required = str(cubin_digest).lower()
        if env.get('AIKET_TARGET_CUBIN_SHA256', required).lower() != required:
            raise ValueError('Explicit cubin SHA-256 conflicts with the exact-module identity in the splice report')
        env['AIKET_TARGET_CUBIN_SHA256'] = required
    kernel = str(meta_obj['kernel'])
    slab_bytes = meta_obj['warp_slab_bytes']
    if type(slab_bytes) is not int:
        raise ValueError('warp_slab_bytes in the splice report must be an integer')
    try:
        patched = Cubin.parse(cubin.read_bytes(), kernel)
    except (ValueError, KeyError, IndexError, StopIteration, struct.error) as exc:
        raise ValueError(f'Cannot read the INIT slab stride for {kernel!r} in {cubin}: {exc}') from exc
    if meta_obj.get('backend') == 'source_sm_clock':
        source = source_report(patched.original, kernel)
        if source['sites'] != meta_obj['sites'] or source['capacity_per_warp'] != meta_obj['capacity_per_warp']:
            raise ValueError('Source cubin declarations disagree with the capture metadata')
        encoded_slab = source['warp_slab_bytes']
        env['AIKET_SOURCE_RECORDER'] = '1'
    else:
        env.pop('AIKET_SOURCE_RECORDER', None)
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
    ranks_dir = out_dir / 'ranks'
    if ranks_dir.is_dir():
        shutil.rmtree(ranks_dir)
    ranks_dir.mkdir(parents=True, exist_ok=True)
    trace_bin = out_dir / 'trace.bin'
    launch_meta = out_dir / 'launch.json'
    for stale in (trace_bin, launch_meta):
        if stale.is_file():
            stale.unlink()
    env['CUDA_INJECTION64_PATH'] = str(lib_path.resolve())
    env['AIKET_TARGET_KERNEL'] = kernel
    env['AIKET_PATCHED_CUBIN'] = str(cubin.resolve())
    env['AIKET_SLAB_BYTES'] = str(slab_bytes)
    env['AIKET_ORIG_PARAM_COUNT'] = str(orig_param_count)
    if 'appended_param_offset' in meta_obj:
        env['AIKET_APPENDED_PARAM_OFFSET'] = str(int(meta_obj['appended_param_offset']))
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


def default_trace_capacity(auto_mode: str | None) -> int:
    return 1024 if auto_mode in ('skeleton', 'async') else 128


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
    capacity = int(cfg.get('capacity', default_trace_capacity(cfg.get('auto_mode'))))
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
        else:
            if cfg.get('auto_mode'):
                plan = discover_auto_sites(cubin, mode=cfg['auto_mode'], max_ranges=cfg.get('max_auto_ranges', 8),
                                           kernel=kernel)
            elif ranges or marks or syncs:
                plan = resolve_line_sites(cubin, ranges=ranges, points=marks + syncs, payload_overrides=payloads,
                                          kernel=kernel)
            else:
                plan = resolve_source_marker_sites(cubin, sources=sources, payload_overrides=payloads, kernel=kernel)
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
            probe_schedule=cfg.get('probe_schedule', 'immediate'),
        )
        auto_sidecar = out_cubin.with_suffix('.json')
        out_meta.write_text(json.dumps(report, indent=2) + '\n')
        if auto_sidecar != out_meta and auto_sidecar.is_file():
            auto_sidecar.unlink()
        return report


class SpliceConfig(TypedDict, total=False):
    auto_mode: str | None
    max_auto_ranges: int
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
    probe_schedule: str


def run_runtime_trace(
    kernel: str,
    command: Sequence[str],
    *,
    splice_config: SpliceConfig,
    out_dir: Path,
    cache_dir: Path | None = None,
    match_substr: bool = True,
    target_cubin_sha256: str | None = None,
) -> None:
    """Run command with runtime CUPTI module interception + content-hashed auto-splice cache."""
    if not kernel:
        raise ValueError('A target --kernel name (exact or substring) is required when --cubin is omitted')
    if not command:
        raise ValueError('A target command is required after --')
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
    ranks_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / 'splice_config.json'
    # Invalidate cached plans after changes to control flow, placement or range audits.
    config = {**splice_config, 'input_digests': input_digests, 'site_resolution_version': 6}
    config.setdefault('capacity', default_trace_capacity(splice_config.get('auto_mode')))
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
    patched_meta = out_dir / 'patched.json'
    patched_cubin = out_dir / 'patched.cubin'
    trace_bin = out_dir / 'trace.bin'
    launch_meta = out_dir / 'launch.json'
    for stale in (patched_meta, patched_cubin, trace_bin, launch_meta):
        if stale.is_file():
            stale.unlink()

    env = dict(os.environ)
    env['CUDA_INJECTION64_PATH'] = str(lib_path.resolve())
    env['AIKET_AUTO_SPLICE'] = '1'
    if target_cubin_sha256 is not None:
        env['AIKET_TARGET_CUBIN_SHA256'] = target_cubin_sha256.lower()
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
            f'Check stderr for splicer or injector errors, and verify the command launches a kernel matching {kernel!r}.'
        )
