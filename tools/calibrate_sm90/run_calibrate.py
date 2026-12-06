"""Build/run sm90_calibrate.cu and convert raw measurements into an AIKET MachineSpec JSON."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import cast

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
else:
    pass

from aiket.hw.spec import DEFAULT_SM90_SPEC, ExecUnit, MachineSpec, MemoryTier

WGMMA_M64N128K16_FLOPS = float(2 * 64 * 128 * 16)  # 262,144 FLOPs per logical SM90 BF16 WGMMA


def require_positive(meas: Mapping[str, object], key: str) -> float:
    val = float(cast(int | float, meas[key]))
    if val <= 0.0:
        raise ValueError(f'Calibration measurement {key!r} must be positive, got {val}')
    else:
        return val


def raw_calibration_to_machine_spec(
    raw: Mapping[str, object],
    *,
    name: str | None = None,
    verified_slot_rule: str = 'unverified',
) -> MachineSpec:
    """Convert raw sm90_calibrate stdout JSON into a silicon-calibrated MachineSpec.

    Fails closed if any measured pipe cycle count, bandwidth, or WGMMA numerical
    verification check failed, rather than substituting datasheet defaults.
    """
    meas = cast(Mapping[str, object], raw['measurements'])
    arch = int(cast(int, raw['arch']))
    sm_count = int(cast(int, raw['sm_count']))
    clock_mhz = require_positive(meas, 'measured_clock_mhz')
    smem_cap = int(cast(int, raw.get('smem_per_sm_bytes', 228 * 1024)))
    l2_cap = int(cast(int, raw.get('l2_cache_bytes', 50 * 1024 * 1024)))
    hbm_cap = int(cast(int, raw.get('hbm_total_bytes', 80 * 1024 * 1024 * 1024)))

    if meas.get('wgmma_verified') is not True:
        raise ValueError(
            'WGMMA numerical verification failed (wgmma_verified != true); '
            'refusing to emit silicon_calibrated Tensor Core parameters'
        )
    else:
        pass

    wgmma_tput = require_positive(meas, 'wgmma_m64n128k16_bf16_tput_cycles')
    wgmma_lat = require_positive(meas, 'wgmma_m64n128k16_bf16_lat_cycles')
    fma_cyc = require_positive(meas, 'vec_fma_cycles_per_warp')
    fma_lat = require_positive(meas, 'vec_fma_lat_cycles')
    alu_cyc = require_positive(meas, 'vec_alu_cycles_per_warp')
    alu_lat = require_positive(meas, 'vec_alu_lat_cycles')
    sfu_cyc = require_positive(meas, 'sfu_cycles_per_warp')
    sfu_lat = require_positive(meas, 'sfu_lat_cycles')
    smem_lat = require_positive(meas, 'smem_lat_cycles')
    smem_bw = require_positive(meas, 'smem_bw_bytes_per_cycle_per_sm')
    l2_gbps = require_positive(meas, 'l2_bw_gb_per_s_total')
    hbm_gbps = require_positive(meas, 'hbm_bw_gb_per_s_total')

    tc_per_smsp = (WGMMA_M64N128K16_FLOPS / wgmma_tput) / 4.0
    fma_rate = 1.0 / fma_cyc
    alu_rate = 1.0 / alu_cyc
    sfu_rate = 1.0 / sfu_cyc

    device_slug = str(raw.get('device_name', f'sm{arch}')).lower().replace(' ', '_').replace('-', '_')
    spec_name = name if name is not None else f'sm{arch}_{device_slug}_calibrated'

    return MachineSpec(
        name=spec_name,
        arch=arch,
        core_count=sm_count,
        subcore_count=4,
        subcore_name='SMSP',
        nominal_clock_mhz=round(clock_mhz, 3),
        provenance='silicon_calibrated',
        subcore_slot_rule=verified_slot_rule,
        units={
            'tensor_core': ExecUnit('tensor_core', 'matrix', 'subcore', round(tc_per_smsp, 2), round(wgmma_lat, 2),
                                    'bf16_equiv_flops', execution_model='queued_fifo'),
            'vec.fma': ExecUnit('vec.fma', 'vector', 'subcore', round(fma_rate, 4), round(fma_lat, 2), 'warp_inst'),
            'vec.alu': ExecUnit('vec.alu', 'vector', 'subcore', round(alu_rate, 4), round(alu_lat, 2), 'warp_inst'),
            'sfu': ExecUnit('sfu', 'sfu', 'subcore', round(sfu_rate, 4), round(sfu_lat, 2), 'warp_inst'),
            'scalar.udp': DEFAULT_SM90_SPEC.units['scalar.udp'],
            'lsu': DEFAULT_SM90_SPEC.units['lsu'],
            'tma': DEFAULT_SM90_SPEC.units['tma'],
        },
        memory_tiers={
            'smem': MemoryTier('smem', smem_cap, round(smem_lat, 2), 'core', bw_bytes_per_cycle=round(smem_bw, 2)),
            'l2': MemoryTier('l2', l2_cap, DEFAULT_SM90_SPEC.memory_tiers['l2'].latency_cycles, 'device',
                             bw_gb_per_s_total=round(l2_gbps, 2)),
            'hbm': MemoryTier('hbm', hbm_cap, DEFAULT_SM90_SPEC.memory_tiers['hbm'].latency_cycles, 'device',
                              bw_gb_per_s_total=round(hbm_gbps, 2)),
        },
    )


def summarize_warpid_probes(raw: Mapping[str, object]) -> str:
    """Format a compact report of observed %warpid distributions across 1-CTA and multi-CTA modes."""
    probes = cast(Mapping[str, Mapping[str, object]], raw.get('warpid_probes', {}))
    lines: list[str] = ['%warpid Probe Summary (verify against NCU per-SMSP instances before trusting slot->SMSP):']
    for label, entry in probes.items():
        warps = cast(list[Mapping[str, int]], entry.get('sample_sm_warps', []))
        pairs = [f"CTA{w['cta_x']}.W{w['warp_in_cta']}->slot{w['entry_warpid']}(%4={w['entry_warpid'] % 4})" for w in warps]
        lines.append(
            f"  {label}: sample_sm={entry.get('sample_sm')} obs_conc_ctas={entry.get('observed_max_concurrent_ctas')} "
            f"migrated={entry.get('migrated_warps')} max_smid={entry.get('max_smid')} max_warpid={entry.get('max_warpid')}"
        )
        lines.append('    ' + ', '.join(pairs[:16]))
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-o', '--output', type=Path, required=True, help='Output MachineSpec JSON path')
    parser.add_argument('--raw-out', type=Path, default=None, help='Optional path to save raw benchmark JSON')
    parser.add_argument('--from-raw', type=Path, default=None,
                        help='Convert an existing raw sm90_calibrate JSON without invoking nvcc/GPU')
    parser.add_argument('--arch', type=str, default='sm_90a', help='CUDA architecture flag for nvcc (default: sm_90a)')
    parser.add_argument('--name', type=str, default=None, help='Override output MachineSpec name')
    parser.add_argument('--slot-rule', type=str, default='unverified',
                        help='Verified subcore slot rule after NCU check (default: unverified)')
    options = parser.parse_args(argv)

    if options.from_raw is not None:
        raw = json.loads(options.from_raw.read_text())
    else:
        nvcc = shutil.which('nvcc')
        if nvcc is None:
            raise SystemExit('nvcc not found on PATH; run on an SM90 GPU host or pass --from-raw FILE')
        else:
            cu_src = Path(__file__).resolve().parent / 'sm90_calibrate.cu'
            with tempfile.TemporaryDirectory(prefix='aiket-cal-') as tmp:
                binary = Path(tmp) / 'sm90_calibrate'
                arch_flag = (
                    f'-gencode=arch=compute_{options.arch[3:]},code={options.arch}'
                    if options.arch.startswith('sm_')
                    else f'-arch={options.arch}'
                )
                subprocess.run([nvcc, '-O3', arch_flag, str(cu_src), '-o', str(binary)], check=True)
                proc = subprocess.run([str(binary)], stdout=subprocess.PIPE, text=True, check=True)
                raw = json.loads(proc.stdout)

    if options.raw_out is not None:
        options.raw_out.parent.mkdir(parents=True, exist_ok=True)
        options.raw_out.write_text(json.dumps(raw, indent=2) + '\n')
    else:
        pass

    spec = raw_calibration_to_machine_spec(raw, name=options.name, verified_slot_rule=options.slot_rule)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(spec.to_dict(), indent=2) + '\n')
    print(summarize_warpid_probes(raw))
    print(f'\nWrote calibrated MachineSpec ({spec.name}) to {options.output}')


if __name__ == '__main__':
    main()
