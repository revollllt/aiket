"""Build and invoke the standalone zero-trampoline CUPTI profiler (`aiket profile`)."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from ..isa.elf import Cubin
from ..placement.markers import source_report
from ..placement.plan import implicit_sites, resolve_sites, resolve_sites_path, validate_sources
from ..placement.ranges import format_line_site_preview
from ..placement.sites import SpliceConfig, check_plan_output, default_trace_capacity
from ..instrumentation.standalone import init_slab_bytes, splice_plan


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
    runtime = Path(__file__).resolve().parent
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


PM_PRESETS = ('default', 'minimal', 'full')

MINIMAL_PM_METRICS = (
    'TPC.TriageCompute.sm__cycles_active.avg.pct_of_peak_sustained_elapsed|sm__cycles_active.avg.pct_of_peak_sustained_elapsed',
    'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed|sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
    'LTS.TriageCompute.lts__throughput.avg.pct_of_peak_sustained_elapsed|lts__t_sectors.avg.pct_of_peak_sustained_elapsed',
    'FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed|dram__throughput.avg.pct_of_peak_sustained_elapsed',
)

DEFAULT_PM_METRICS = (
    # Compute & Scheduler (TriageCompute TPC + SM_A, 1 pass on GH100 CUDA 12.8 & 13.3)
    'TPC.TriageCompute.sm__cycles_active.avg.pct_of_peak_sustained_elapsed|sm__cycles_active.avg.pct_of_peak_sustained_elapsed',
    'TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed|sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
    'TPC.TriageCompute.sm__inst_executed_realtime.avg.pct_of_peak_sustained_elapsed|smsp__issue_active.avg.pct_of_peak_sustained_elapsed',
    'TPC.TriageCompute.sm__inst_executed_pipe_fma_realtime.avg.pct_of_peak_sustained_elapsed|sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed',
    'TPC.TriageCompute.sm__inst_executed_pipe_alu_realtime.avg.pct_of_peak_sustained_elapsed|sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed',
    'SM_A.TriageCompute.sm__inst_executed_pipe_xu_realtime.avg.pct_of_peak_sustained_elapsed',
    'SM_A.TriageCompute.sm__inst_executed_pipe_uniform_realtime.avg.pct_of_peak_sustained_elapsed',
    # Memory System & TMA
    'SM_A.TriageCompute.l1tex__throughput.avg.pct_of_peak_sustained_elapsed',
    'SM_A.TriageCompute.l1tex__data_pipe_lsu_wavefronts_mem_shared.avg.pct_of_peak_sustained_elapsed|l1tex__data_pipe_lsu_wavefronts_mem_shared.avg.pct_of_peak_sustained_elapsed',
    'SM_A.TriageCompute.l1tex__m_l1tex2xbar_req_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed',
    'LTS.TriageCompute.lts__throughput.avg.pct_of_peak_sustained_elapsed|lts__t_sectors.avg.pct_of_peak_sustained_elapsed',
    'LTS.TriageCompute.lts__average_t_sector_hit_rate_realtime.pct',
    'FBSP.TriageCompute.dramc__throughput.avg.pct_of_peak_sustained_elapsed|dram__throughput.avg.pct_of_peak_sustained_elapsed',
    'FBSP.TriageCompute.dramc__read_throughput.avg.pct_of_peak_sustained_elapsed',
    'FBSP.TriageCompute.dramc__write_throughput.avg.pct_of_peak_sustained_elapsed',
    # Occupancy & Runtime Resources
    'TPC.TriageCompute.tpc__warps_active_shader_cs_realtime.avg.pct_of_peak_sustained_elapsed',
    'TPC.TriageCompute.tpc__sm_rf_registers_allocated_shader_cs_realtime.avg.pct_of_peak_sustained_elapsed',
    'TPC.TriageCompute.tpc__l1tex_sram_bytes_mem_untagged_data_shared_allocated_compute_realtime.avg.pct_of_peak_sustained_elapsed',
    # Interconnect (auto-skipped on PCIe/non-NVLink GPUs)
    'NVLTX.TriageCompute.nvltx__bytes_packet_request_data_user.sum.per_second',
    'NVLRX.TriageCompute.nvlrx__bytes_packet_request_data_user.sum.per_second',
    # Bonus SM_B / SM_C metrics (packed into the SAME 1 pass on CUDA 13.3+; skipped in 1-pass default on CUDA 12.8)
    'SM_B.TriageCompute.l1tex__t_sector_hit_rate.pct',
    'SM_B.TriageCompute.sm__ctas_active.avg.pct_of_peak_sustained_elapsed',
    'SM_B.TriageCompute.l1tex__m_l1tex2xbar_req_cycles_active_mem_dshared.avg.pct_of_peak_sustained_elapsed',
    'SM_C.TriageCompute.smsp__warps_issue_stalled_long_scoreboard.avg.pct_of_peak_sustained_elapsed',
    'SM_C.TriageCompute.smsp__warps_issue_stalled_short_scoreboard.avg.pct_of_peak_sustained_elapsed',
)

FULL_PM_METRICS = DEFAULT_PM_METRICS + (
    'smsp__issue_active.avg.pct_of_peak_sustained_elapsed',
    'l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum.per_cycle_elapsed',
    'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_gmma.sum.per_cycle_elapsed',
    'TPC.TriageCompute.sm__pipe_fp64_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed|sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed',
    'SM_A.TriageCompute.l1tex__data_pipe_lsu_wavefronts_mem_lgds.avg.pct_of_peak_sustained_elapsed',
)

PM_PRESET_SPECS: dict[str, tuple[tuple[str, ...], int]] = {
    'minimal': (MINIMAL_PM_METRICS, 1),
    'default': (DEFAULT_PM_METRICS, 1),
    'full': (FULL_PM_METRICS, 3),
}


def _prepend_cupti_preload(env: dict[str, str]) -> None:
    """Ensure the toolkit libcupti.so matched at injector build time wins over bundled PyTorch CUPTI."""
    if not sys.platform.startswith('linux'):
        return
    try:
        _, cupti_lib = _locate_cupti_paths(_locate_cuda_home())
    except FileNotFoundError:
        return
    lib_file = (cupti_lib / 'libcupti.so').resolve()
    if not lib_file.is_file():
        return
    existing = env.get('LD_PRELOAD', '')
    parts = [p for p in existing.replace(':', ' ').split() if p]
    if str(lib_file) not in parts:
        env['LD_PRELOAD'] = ':'.join([str(lib_file), *parts]) if parts else str(lib_file)


def _apply_pm_env(env: dict[str, str], out_dir: Path, *, pm_enabled: bool,
                  pm_interval_ns: int, pm_metrics: Sequence[str] | None,
                  pm_preset: str = 'default') -> None:
    if not pm_enabled:
        for key in ('AIKET_PM_ENABLE', 'AIKET_PM_INTERVAL_NS', 'AIKET_PM_METRICS', 'AIKET_PM_OUT',
                    'AIKET_PM_PRESET', 'AIKET_PM_ADAPTIVE', 'AIKET_PM_MAX_PASSES'):
            env.pop(key, None)
        return
    if pm_interval_ns <= 0:
        raise ValueError('--pm-interval-ns must be a positive integer')
    if pm_metrics:
        metrics = tuple(pm_metrics)
        preset_name = 'custom'
        adaptive = '0'
        max_passes = 1
    else:
        if pm_preset not in PM_PRESET_SPECS:
            raise ValueError(f'Unknown --pm-preset {pm_preset!r}; expected one of {", ".join(PM_PRESETS)}')
        metrics, max_passes = PM_PRESET_SPECS[pm_preset]
        preset_name = pm_preset
        adaptive = '1'
    env['AIKET_PM_ENABLE'] = '1'
    env['AIKET_PM_INTERVAL_NS'] = str(pm_interval_ns)
    env['AIKET_PM_METRICS'] = ','.join(metrics)
    env['AIKET_PM_PRESET'] = preset_name
    env['AIKET_PM_ADAPTIVE'] = adaptive
    env['AIKET_PM_MAX_PASSES'] = str(max_passes)
    env['AIKET_PM_OUT'] = str(out_dir.resolve() / 'pm.json')
    _prepend_cupti_preload(env)


def run_injected(
    command: Sequence[str],
    env: dict[str, str],
    library: Path,
    kernel: str,
    out_dir: Path,
    *,
    keep_pcsamp: bool = False,
    redirect_stdout_to_stderr: bool = False,
) -> bool:
    """Run a fresh capture and report whether the injector published a root or rank launch."""
    ranks = out_dir / 'ranks'
    if ranks.is_symlink():
        raise ValueError(f'Refusing to clean symlinked ranks directory: {ranks}')
    if keep_pcsamp and ranks.is_dir():
        for child in ranks.iterdir():
            if child.name.startswith('pcsamp_') and child.suffix == '.json':
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink(missing_ok=True)
    else:
        if ranks.is_dir():
            shutil.rmtree(ranks)
        ranks.mkdir(parents=True, exist_ok=True)
    trace = out_dir / 'trace.bin'
    launch = out_dir / 'launch.json'
    pm_file = out_dir / 'pm.json'
    trace.unlink(missing_ok=True)
    launch.unlink(missing_ok=True)
    pm_file.unlink(missing_ok=True)
    env.update(CUDA_INJECTION64_PATH=str(library.resolve()), AIKET_TARGET_KERNEL=kernel,
               AIKET_TRACE_OUT=str(trace.resolve()), AIKET_LAUNCH_META_OUT=str(launch.resolve()),
               AIKET_TRACE_DIR=str(ranks.resolve()))
    run_kwargs: dict[str, object] = {'env': env, 'check': True}
    if redirect_stdout_to_stderr:
        run_kwargs['stdout'] = sys.stderr
    subprocess.run(list(command), **run_kwargs)  # type: ignore[arg-type]
    return any(ranks.glob('launch_*.json')) or (trace.is_file() and launch.is_file())


def run_standalone_profile(
    cubin: Path,
    meta: Path,
    command: Sequence[str],
    *,
    out_dir: Path,
    cache_dir: Path | None = None,
    pm_enabled: bool = False,
    pm_interval_ns: int = 1000,
    pm_metrics: Sequence[str] | None = None,
    pm_preset: str = 'default',
    skip_launches: int = 0,
    redirect_stdout_to_stderr: bool = False,
) -> None:
    """Run the target under libaiket_inject.so and capture raw warp slabs."""
    if not command:
        raise ValueError('A target command is required after --')
    if skip_launches < 0:
        raise ValueError(f'skip_launches must be non-negative; got {skip_launches}')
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
    stale_pcsamp = out_dir.resolve() / 'pcsamp.json'
    if stale_pcsamp.is_symlink() or stale_pcsamp.is_file():
        stale_pcsamp.unlink()
    if meta.resolve() != (out_dir / 'patched.json').resolve():
        shutil.copyfile(meta, out_dir / 'patched.json')
    env['AIKET_PATCHED_CUBIN'] = str(cubin.resolve())
    env['AIKET_SLAB_BYTES'] = str(slab_bytes)
    env['AIKET_ORIG_PARAM_COUNT'] = str(orig_param_count)
    if 'appended_param_offset' in meta_obj:
        env['AIKET_APPENDED_PARAM_OFFSET'] = str(int(meta_obj['appended_param_offset']))
    _apply_pm_env(env, out_dir, pm_enabled=pm_enabled, pm_interval_ns=pm_interval_ns,
                  pm_metrics=pm_metrics, pm_preset=pm_preset)
    if skip_launches > 0:
        env['AIKET_SKIP_LAUNCHES'] = str(skip_launches)
    else:
        env.pop('AIKET_SKIP_LAUNCHES', None)
    if not run_injected(command, env, lib_path, kernel, out_dir,
                        redirect_stdout_to_stderr=redirect_stdout_to_stderr):
        raise RuntimeError(
            f'Target kernel was not captured (missing {out_dir / "trace.bin"} or {out_dir / "launch.json"}). '
            f'Verify the command launches {kernel}.'
        )


def execute_runtime_splice(
    cubin: Path,
    kernel: str,
    config_path: Path,
    out_cubin: Path,
    out_meta: Path,
) -> dict[str, object]:
    """Splice a runtime-captured cubin using a JSON site/splice config (invoked by injector)."""
    config: SpliceConfig = json.loads(config_path.read_text())
    validate_sources(config)
    # JIT stores a force-native switch. Only the direct Python API supports strict static mode.
    config['native_effects'] = True if config.get('native_effects') is True else None
    image, plan = resolve_sites(cubin, kernel, config)
    if config.get('sites') is None and not config.get('quiet'):
        print(format_line_site_preview(plan), file=sys.stderr)
    out_cubin.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    return splice_plan(image, plan, config, out_cubin, out_meta)


def run_pcsamp_prepass(
    kernel: str,
    command: Sequence[str],
    *,
    out_dir: Path,
    cache_dir: Path | None = None,
    match_substr: bool = True,
    period_log2: int = 7,
    max_launches: int = 4,
    continuous: bool = False,
    skip_launches: int = 0,
    redirect_stdout_to_stderr: bool = False,
) -> Path | None:
    """Run an uninstrumented CUPTI PC Sampling pre-pass to collect per-PC stall weights."""
    if not kernel:
        raise ValueError('A target --kernel name is required for PC sampling')
    if not command:
        raise ValueError('A target command is required after --')
    if skip_launches < 0:
        raise ValueError(f'skip_launches must be non-negative; got {skip_launches}')
    lib_path = build_injector_library(cache_dir=cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_resolved = out_dir.resolve()
    pcsamp_path = out_dir_resolved / 'pcsamp.json'
    # Unlink only the directory entry itself; never follow a symlink to delete external files.
    if pcsamp_path.is_symlink() or pcsamp_path.exists():
        pcsamp_path.unlink()
    ranks_dir = out_dir_resolved / 'ranks'
    ranks_dir.mkdir(parents=True, exist_ok=True)
    for stale in ranks_dir.glob('pcsamp_*.json'):
        if stale.is_symlink() or stale.is_file():
            stale.unlink()
    env = dict(os.environ)
    for key in (
        'AIKET_PM_ENABLE', 'AIKET_PM_INTERVAL_NS', 'AIKET_PM_METRICS', 'AIKET_PM_OUT',
        'AIKET_PM_PRESET', 'AIKET_PM_ADAPTIVE', 'AIKET_PM_MAX_PASSES',
        'AIKET_AUTO_SPLICE', 'AIKET_PATCHED_CUBIN', 'AIKET_TRACE_OUT', 'AIKET_LAUNCH_META_OUT',
        'AIKET_SOURCE_RECORDER',
    ):
        env.pop(key, None)
    env.update(
        CUDA_INJECTION64_PATH=str(lib_path.resolve()),
        AIKET_TARGET_KERNEL=kernel,
        AIKET_KERNEL_MATCH_SUBSTR='1' if match_substr else '0',
        AIKET_PCSAMP_ONLY='1',
        AIKET_PCSAMP_OUT=str(pcsamp_path),
        AIKET_TRACE_DIR=str(ranks_dir),
        AIKET_PCSAMP_PERIOD=str(period_log2),
        AIKET_PCSAMP_MAX_LAUNCHES=str(max_launches),
        AIKET_PCSAMP_CONTINUOUS='1' if continuous else '0',
    )
    if skip_launches > 0:
        env['AIKET_SKIP_LAUNCHES'] = str(skip_launches)
    else:
        env.pop('AIKET_SKIP_LAUNCHES', None)
    _prepend_cupti_preload(env)
    pc_kwargs: dict[str, object] = {'env': env, 'check': True}
    if redirect_stdout_to_stderr:
        pc_kwargs['stdout'] = sys.stderr
    subprocess.run(list(command), **pc_kwargs)  # type: ignore[arg-type]
    if pcsamp_path.is_file():
        return pcsamp_path
    return None


def run_overview_pass(
    command: Sequence[str],
    *,
    out_dir: Path,
    cache_dir: Path | None = None,
    redirect_stdout_to_stderr: bool = False,
) -> Path:
    """Run a zero-patching CUPTI Activity API multi-kernel overview pass."""
    if not command:
        raise ValueError('A target command is required after --')
    lib_path = build_injector_library(cache_dir=cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_resolved = out_dir.resolve()
    overview_path = out_dir_resolved / 'overview.json'
    if overview_path.is_symlink() or overview_path.exists():
        overview_path.unlink()
    ranks_dir = out_dir_resolved / 'ranks'
    ranks_dir.mkdir(parents=True, exist_ok=True)
    for stale in ranks_dir.glob('overview_*.json'):
        if stale.is_symlink() or stale.is_file():
            stale.unlink()
    env = dict(os.environ)
    for key in (
        'AIKET_PM_ENABLE', 'AIKET_PM_INTERVAL_NS', 'AIKET_PM_METRICS', 'AIKET_PM_OUT',
        'AIKET_PM_PRESET', 'AIKET_PM_ADAPTIVE', 'AIKET_PM_MAX_PASSES',
        'AIKET_AUTO_SPLICE', 'AIKET_PCSAMP_ONLY', 'AIKET_PCSAMP_OUT',
        'AIKET_PATCHED_CUBIN', 'AIKET_TRACE_OUT', 'AIKET_LAUNCH_META_OUT',
        'AIKET_SOURCE_RECORDER',
    ):
        env.pop(key, None)
    env.update(
        CUDA_INJECTION64_PATH=str(lib_path.resolve()),
        AIKET_OVERVIEW_ONLY='1',
        AIKET_OVERVIEW_OUT=str(overview_path),
        AIKET_TRACE_DIR=str(ranks_dir),
    )
    _prepend_cupti_preload(env)
    run_kwargs: dict[str, object] = {'env': env, 'check': True}
    if redirect_stdout_to_stderr:
        run_kwargs['stdout'] = sys.stderr
    subprocess.run(list(command), **run_kwargs)  # type: ignore[arg-type]
    if not overview_path.is_file():
        rank_files = sorted(ranks_dir.glob('overview_*.json'))
        if rank_files:
            return rank_files[0]
        raise RuntimeError(
            f'CUPTI Activity overview produced no output under {out_dir}. '
            'Verify the command executes CUDA kernels and CUPTI is accessible.'
        )
    return overview_path


def run_runtime_trace(
    kernel: str,
    command: Sequence[str],
    *,
    splice_config: SpliceConfig,
    out_dir: Path,
    cache_dir: Path | None = None,
    match_substr: bool = True,
    target_cubin_sha256: str | None = None,
    pm_enabled: bool = False,
    pm_interval_ns: int = 1000,
    pm_metrics: Sequence[str] | None = None,
    pm_preset: str = 'default',
    pcsamp_enabled: bool = False,
    pcsamp_period_log2: int = 7,
    pcsamp_continuous: bool = False,
    skip_launches: int = 0,
    redirect_stdout_to_stderr: bool = False,
) -> None:
    """Run command with runtime CUPTI module interception + content-hashed auto-splice cache."""
    if not kernel:
        raise ValueError('A target --kernel name (exact or substring) is required when --cubin is omitted')
    if not command:
        raise ValueError('A target command is required after --')
    if skip_launches < 0:
        raise ValueError(f'skip_launches must be non-negative; got {skip_launches}')
    validate_sources(splice_config)
    effective_config: SpliceConfig = dict(splice_config)
    if pcsamp_enabled:
        pcsamp_file = run_pcsamp_prepass(
            kernel, command, out_dir=out_dir, cache_dir=cache_dir, match_substr=match_substr,
            period_log2=pcsamp_period_log2, continuous=pcsamp_continuous, skip_launches=skip_launches,
            redirect_stdout_to_stderr=redirect_stdout_to_stderr,
        )
        if pcsamp_file is not None:
            effective_config['pcsamp_path'] = str(pcsamp_file)
        else:
            print('WARNING: CUPTI PC sampling produced no data; falling back to static site selection.', file=sys.stderr)
    elif out_dir.is_dir():
        stale_pcsamp = out_dir.resolve() / 'pcsamp.json'
        if stale_pcsamp.is_symlink() or stale_pcsamp.is_file():
            stale_pcsamp.unlink()
    input_paths = list(effective_config.get('sources', []))
    sites = effective_config.get('sites')
    if sites is not None:
        resolved_sites = str(resolve_sites_path(sites).resolve())
        effective_config['sites'] = resolved_sites
        check_plan_output(resolved_sites, out_dir / 'splice_config.json', out_dir / 'patched.json', out_dir / 'patched.cubin',
                          out_dir / 'ranks', out_dir / 'trace.bin', out_dir / 'launch.json', out_dir / 'summary.json',
                          out_dir / 'pm.json')
        input_paths.append(resolved_sites)
    pcsamp_path = effective_config.get('pcsamp_path')
    if pcsamp_path is not None and Path(pcsamp_path).is_file():
        input_paths.append(pcsamp_path)
    input_digests = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in input_paths}
    lib_path = build_injector_library(cache_dir=cache_dir)
    base_cache = cache_dir if cache_dir is not None else Path.home() / '.cache' / 'aiket'
    splice_cache_dir = base_cache / 'spliced'
    splice_cache_dir.mkdir(parents=True, exist_ok=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / 'splice_config.json'
    # Invalidate cached plans after changes to control flow, placement or range audits.
    config = {**effective_config, 'input_digests': input_digests, 'site_resolution_version': 9}
    cache: AbstractContextManager[str]
    if implicit_sites(effective_config):
        # Macro discovery depends on source files only known after loading
        # the cubin. Share the splice between ranks within this run only.
        cache = tempfile.TemporaryDirectory(dir=splice_cache_dir)
    else:
        cache = nullcontext(str(splice_cache_dir))
        config.setdefault('capacity', default_trace_capacity(effective_config.get('auto_mode')))
    patched_meta = out_dir / 'patched.json'
    patched_cubin = out_dir / 'patched.cubin'
    env = dict(os.environ)
    env.pop('AIKET_PCSAMP_ONLY', None)
    env.pop('AIKET_PCSAMP_OUT', None)
    env['AIKET_AUTO_SPLICE'] = '1'
    if target_cubin_sha256 is not None:
        env['AIKET_TARGET_CUBIN_SHA256'] = target_cubin_sha256.lower()
    env['AIKET_KERNEL_MATCH_SUBSTR'] = '1' if match_substr else '0'
    env['AIKET_SPLICE_PYTHON'] = sys.executable
    env['AIKET_SPLICE_CONFIG'] = str(config_path.resolve())
    env['AIKET_PATCHED_META_OUT'] = str(patched_meta.resolve())
    env['AIKET_PATCHED_CUBIN_OUT'] = str(patched_cubin.resolve())
    _apply_pm_env(env, out_dir, pm_enabled=pm_enabled, pm_interval_ns=pm_interval_ns,
                  pm_metrics=pm_metrics, pm_preset=pm_preset)
    if skip_launches > 0:
        env['AIKET_SKIP_LAUNCHES'] = str(skip_launches)
    else:
        env.pop('AIKET_SKIP_LAUNCHES', None)
    with cache as directory:
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
        patched_meta.unlink(missing_ok=True)
        patched_cubin.unlink(missing_ok=True)
        env['AIKET_CACHE_DIR'] = str(Path(directory).resolve())
        captured = run_injected(command, env, lib_path, kernel, out_dir, keep_pcsamp=pcsamp_enabled,
                                redirect_stdout_to_stderr=redirect_stdout_to_stderr)
    if not captured or not patched_meta.is_file():
        pcsamp_note = ''
        saved_pcsamp = out_dir / 'pcsamp.json'
        if saved_pcsamp.is_file():
            pcsamp_note = (
                f' (CUPTI PC Sampling pre-pass succeeded and was preserved at {saved_pcsamp}; '
                'binary timeline splicing was refused or did not complete — see stderr for the exact refusal, '
                'e.g. unsupported LEPC/indirect call.)'
            )
        raise RuntimeError(
            f'Target kernel was not captured or runtime-spliced (missing trace/meta under {out_dir}). '
            f'Check stderr for splicer or injector errors, and verify the command launches a kernel matching {kernel!r}.'
            f'{pcsamp_note}'
        )
