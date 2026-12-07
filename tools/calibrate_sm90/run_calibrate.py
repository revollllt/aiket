"""Build/run sm90_calibrate.cu and convert raw measurements into an AIKET MachineSpec JSON."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
import re
import statistics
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
from aiket.isa import decode_predicate_instruction

PROBE_WARP_COUNTS: dict[str, tuple[int, ...]] = {
    name + suffix: warps for name in ('fma', 'add', 'logic', 'pair', 'ex2')
    for suffix, warps in (('_lat', (1,)), ('_tput', (4, 8, 16)))
}
PROBE_WARP_COUNTS.update(chase=(1,), smem_bw=(8, 16), matrix_tput=(4,), matrix_lat=(4,))

PROBE_OPCODES = {
    'fma': ('FFMA',), 'add': ('IADD3',), 'logic': ('LOP3.LUT',), 'pair': ('IADD3', 'LOP3.LUT'),
    'ex2': ('MUFU.EX2',), 'chase': ('LDS',), 'smem': ('LDS.128',), 'matrix': ('HGMMA.64X128X16.F32.BF16',),
}


def require_positive(meas: Mapping[str, object], key: str) -> float:
    number = meas.get(key)
    if type(number) not in (int, float):
        raise ValueError(f'Missing or invalid numeric measurement {key!r}')
    val = float(cast(int | float, number))
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f'Calibration measurement {key!r} must be positive, got {val}')
    else:
        return val


def has_clock_trap_guard(lines: list[str], clock_index: int, clock_pc: int, search_start: int) -> bool:
    if clock_index - 2 <= search_start or not re.match(r'CS2R(?:\.32)?\s+', lines[clock_index]):
        return False
    branch, trap = lines[clock_index - 2:clock_index]
    jump = re.fullmatch(r'@!?(U?P\d+)\s+BRA\s+(0x[0-9a-fA-F]+)', branch)
    if jump is None or int(jump[2], 16) != clock_pc or trap.split()[0] != 'BPT.TRAP':
        return False
    predicate = jump[1]
    for line in reversed(lines[search_start:clock_index - 2]):
        if re.match(rf'U?ISETP\.\S+\s+{predicate},', line):
            return True
        # An execution guard only reads its predicate. Check explicit operands
        # for writes, including carry outputs and masked predicate-bank writes.
        instruction = re.sub(r'^@!?\w+\s+', '', line)
        if not re.search(rf'\b(?:{predicate}|U?PR)\b', instruction):
            continue
        if predicate in decode_predicate_instruction(0, 0, instruction).writes:
            return False
        else:
            continue
    return False


def verify_sass(listing: str, assembler_log: str) -> dict[str, object]:
    """Inspect the actual measurement functions and their ptxas resource reports."""
    sections = re.split(r'Function\s*:\s*(\w+)', listing)
    bodies = dict(zip(sections[1::2], sections[2::2]))
    reports = re.split(r'Function properties for\s+(\w+)', assembler_log)
    resources = dict(zip(reports[1::2], reports[2::2]))
    errors: list[str] = []
    target_counts: dict[str, dict[str, int]] = {}
    for probe in PROBE_WARP_COUNTS:
        step = 16 if probe == 'matrix_lat' else 64
        for n in (step, 2 * step, 3 * step):
            name = f'{probe}_{n}'
            instructions = re.findall(r'/\*([0-9a-fA-F]+)\*/\s+([^;\n]+);', bodies.get(name, ''))
            lines = [text.strip() for _, text in instructions]
            clocks = [i for i, line in enumerate(lines) if re.search(r'\bCS2R(?:\.32)?\b.*\bSR_CLOCKLO\b', line)]
            if len(clocks) != 2:
                errors.append(f'{name}: expected two SR_CLOCKLO endpoints')
                continue
            opening, closing = clocks
            body = lines[opening + 1:closing - 2]
            ops = [re.sub(r'^@!?\w+\s+', '', line).split()[0] for line in body]
            family = probe.split('_')[0]
            targets = PROBE_OPCODES[family]
            positions = [i for i, op in enumerate(ops) if op.upper() in targets]
            closing_search = opening + 1 + (positions[-1] + 1 if positions else 0)
            try:
                guarded = (has_clock_trap_guard(lines, opening, int(instructions[opening][0], 16), 0)
                           and has_clock_trap_guard(lines, closing, int(instructions[closing][0], 16), closing_search))
            except ValueError as error:
                errors.append(f'{name}: cannot verify clock predicate: {error}')
                continue
            if not guarded:
                errors.append(f'{name}: expected trap-guarded clocks with a reaching ISETP before opening and after the last target')
                continue
            if any(op.split('.')[0] in ('BRA', 'BRX', 'CALL', 'BPT', 'LDL', 'STL') for op in ops):
                errors.append(f'{name}: control flow or local memory inside clock interval')
            else:
                pass
            if not re.search(r'\b0 bytes spill stores,\s*0 bytes spill loads\b', resources.get(name, '').split('Compiling entry')[0]):
                errors.append(f'{name}: missing zero-spill ptxas report')
            else:
                pass
            if family == 'matrix':
                drains = [i for i, line in enumerate(body)
                          if re.match(r'WARPGROUP\.DEPBAR\.LE\s+[^,]+,\s*(?:0x0+|0)\s*$', line)]
                ends = positions[1:] + [len(body)]
                if probe == 'matrix_lat' and any(not any(lo < wait < hi for wait in drains) for lo, hi in zip(positions, ends)):
                    errors.append(f'{name}: expected a full completion wait after each MMA')
                elif probe == 'matrix_tput' and (len(drains) != 1 or not positions or drains[0] <= positions[-1]):
                    errors.append(f'{name}: expected one terminal full drain')
                else:
                    pass
            else:
                pass
            if positions and ((probe.endswith('_lat') and family != 'matrix') or family == 'chase'):
                extras = sorted({op for op in ops[positions[0]:positions[-1]+1]
                                 if op.upper() not in targets and op != 'NOP'})
                if extras:
                    errors.append(f'{name}: unexpected instructions interleaved with target chain: {extras}')
                else:
                    pass
            else:
                pass
            target_counts[name] = {}
            for target in targets:
                count = sum(op.upper() == target and not line.startswith('@') for op, line in zip(ops, body))
                target_counts[name][target] = count
                if count != n // len(targets):
                    errors.append(f'{name}: expected {n // len(targets)} {target}, saw {count}')
                else:
                    continue
    return {'verified': not errors, 'errors': errors, 'target_counts': target_counts}


def paired_measurements(meas: Mapping[str, object]) -> dict[str, float]:
    """Recompute per-operation medians from paired integer samples, preserving SMSP versus SM scope."""
    rows = meas.get('series')
    if not isinstance(rows, list):
        raise ValueError('Missing differential paired series')
    values: dict[tuple[str, int], float] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Expected a differential probe record')
        name, warps = row.get('probe'), row.get('warps')
        if not isinstance(name, str) or name not in PROBE_WARP_COUNTS or type(warps) is not int or warps not in PROBE_WARP_COUNTS[name] or (name, warps) in values:
            raise ValueError(f'Unexpected or duplicate probe {name!r}, warps={warps}')
        config = f'{name}, warps={warps}'
        on_plateau = warps in PROBE_WARP_COUNTS[name][-2:]
        step = 16 if name == 'matrix_lat' else 64
        counts = row.get('smsp_warp_counts')
        if (not isinstance(counts, list) or len(counts) != 4 or any(type(c) is not int or c < 0 for c in counts)
                or sum(counts) != warps or (warps > 1 and len(set(counts)) != 1)):
            raise ValueError(f'{config}: unbalanced SMSP counts {counts}')
        if row.get('verified') is not True or row.get('lengths') != [step, 2 * step, 3 * step]:
            raise ValueError(f'{config}: invalid lengths or failed silicon verification')
        samples = row.get('cycles')
        if not isinstance(samples, list) or len(samples) < 3 or row.get('repeats') != len(samples):
            raise ValueError(f'{config}: missing paired repeats')
        slopes: list[list[float]] = [[], []]
        for sample in samples:
            if not isinstance(sample, list) or len(sample) != 3 or any(type(c) is not int or not 0 < c <= 0xffffffff for c in sample):
                raise ValueError(f'{config}: expected three positive integer clock intervals')
            for index in range(2):
                slope = (sample[index + 1] - sample[index]) / step
                if on_plateau and slope <= 0:
                    raise ValueError(f'{config}: nonpositive differential {slope} cycles/step')
                slopes[index].append(slope)
        first, second = (statistics.median(pair) for pair in slopes)
        if min(first, second) <= 0:
            raise ValueError(f'{config}: nonpositive median differential {first:g}, {second:g} cycles/step')
        if not math.isclose(require_positive(row, 'median_elapsed_cycles_per_step'), first, abs_tol=1e-8):
            raise ValueError(f'{config}: reported median disagrees with raw paired cycles')
        latency = name.endswith('_lat') or name == 'chase'
        if on_plateau and abs(second - first) > max(0.05 * first, 0.5 if latency else 0):
            raise ValueError(f'{config}: nonlinear slopes {first:g}, {second:g} cycles/step')
        if name == 'smem_bw':
            if row.get('bytes_per_warp_load') != 512:
                raise ValueError(f'{config}: expected 512 B per warp LDS.128')
            value = warps * 512 / first
        elif name.endswith('_tput') and name != 'matrix_tput':
            value = 4 * first / warps
        else:
            value = first
        values[name, warps] = value

    result: dict[str, float] = {}
    bands = {'fma_tput': (0.95, 1.05), 'add_tput': (1.90, 2.10), 'logic_tput': (1.90, 2.10),
             'pair_tput': (1.90, 2.10), 'ex2_tput': (7.60, 8.40), 'matrix_tput': (60.8, 67.2),
             'smem_bw': (108.0, 134.4)}
    for name, sweep in PROBE_WARP_COUNTS.items():
        if any((name, w) not in values for w in sweep):
            raise ValueError(f'{name}: missing concurrency sweep {sweep}')
        value = values[name, sweep[-1]]
        unit = 'B/cycle/SM' if name == 'smem_bw' else 'cycles/logical WGMMA' if name == 'matrix_tput' else 'cycles/warp-inst/SMSP'
        if name in bands and not bands[name][0] <= value <= bands[name][1]:
            raise ValueError(f'{name}, warps={sweep[-1]}: {value:g} {unit} outside {bands[name]}; check under-saturation or ptxas folding')
        if len(sweep) > 1 and abs(values[name, sweep[-2]] / value - 1) > 0.03:
            raise ValueError(f'{name}: plateau {sweep[-2:]} warps: {values[name, sweep[-2]]:g}, {value:g} {unit} differ by >3%')
        result[name] = value
    summary = meas.get('differential_summary')
    if not isinstance(summary, dict):
        raise ValueError('Missing differential_summary from the calibration binary')
    for name, value in result.items():
        if not math.isclose(require_positive(summary, name), value, abs_tol=1e-8):
            raise ValueError(f'{name}: differential_summary disagrees with paired samples ({value:g})')
        else:
            continue
    return result


def raw_calibration_to_machine_spec(
    raw: Mapping[str, object],
    *,
    name: str | None = None,
    verified_slot_rule: str = 'unverified',
) -> MachineSpec:
    """Convert raw sm90_calibrate stdout JSON into a silicon-calibrated MachineSpec.

    Only verified differential H100 sweeps certify the physical compute ceilings.
    Never invert a single-warp stream average to define a physical service floor.
    """
    if raw.get('schema_version') != 2 or raw.get('calibration_method') != 'differential_saturated_v2':
        raise ValueError('Expected differential_saturated_v2; v1 single-warp, loop-contaminated calibration is unsafe')
    if raw.get('arch') != 90 or 'H100' not in str(raw.get('device_name', '')) or not raw.get('compiler_version'):
        raise ValueError('H100 SM90 calibration bands require an H100 device and compiler version')
    evidence = raw.get('sass_verification')
    if not isinstance(evidence, dict) or evidence.get('verified') is not True or evidence.get('errors') != []:
        raise ValueError(f'Missing or failed timed-body SASS/spill verification: {evidence}')
    counts = evidence.get('target_counts')
    if not isinstance(counts, dict):
        raise ValueError('Missing timed-body SASS opcode counts')
    for probe in PROBE_WARP_COUNTS:
        step = 16 if probe == 'matrix_lat' else 64
        targets = PROBE_OPCODES[probe.split('_')[0]]
        for length in (step, 2 * step, 3 * step):
            kernel = f'{probe}_{length}'
            expected = {op: length // len(targets) for op in targets}
            if counts.get(kernel) != expected:
                raise ValueError(f'{kernel}: SASS count mismatch: expected {expected}, got {counts.get(kernel)}')
            else:
                continue
    measurements = raw.get('measurements')
    if not isinstance(measurements, dict):
        raise ValueError('Missing schema v2 measurements')
    meas = cast(Mapping[str, object], measurements)
    arch = int(cast(int, raw['arch']))
    sm_count = int(require_positive(raw, 'sm_count'))
    clock_mhz = require_positive(meas, 'measured_clock_mhz')
    smem_cap = int(require_positive(raw, 'smem_per_sm_bytes'))
    l2_cap = int(require_positive(raw, 'l2_cache_bytes'))
    hbm_cap = int(require_positive(raw, 'hbm_total_bytes'))

    if meas.get('wgmma_verified') is not True:
        raise ValueError(
            'WGMMA numerical verification failed (wgmma_verified != true); '
            'refusing to emit silicon_calibrated Tensor Core parameters'
        )
    else:
        pass

    if meas.get('smem_chase_verified') is not True:
        raise ValueError('Shared byte-address pointer chase failed verification')
    measured = paired_measurements(meas)
    l2_gbps = require_positive(meas, 'l2_bw_gb_per_s_total')
    hbm_gbps = require_positive(meas, 'hbm_bw_gb_per_s_total')
    if l2_gbps <= hbm_gbps:
        raise ValueError(f'L2 sustained {l2_gbps} GB/s must exceed HBM {hbm_gbps} GB/s')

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
            'tensor_core': ExecUnit('tensor_core', 'matrix', 'subcore', 1024.0, round(measured['matrix_lat'], 2),
                                    'bf16_equiv_flops', execution_model='queued_fifo'),
            'vec.fma': ExecUnit('vec.fma', 'vector', 'subcore', 1.0, round(measured['fma_lat'], 2), 'warp_inst'),
            'vec.alu': ExecUnit('vec.alu', 'vector', 'subcore', 0.5, round(measured['pair_lat'], 2), 'warp_inst'),
            'sfu': ExecUnit('sfu', 'sfu', 'subcore', 0.125, round(measured['ex2_lat'], 2), 'warp_inst'),
            'scalar.udp': DEFAULT_SM90_SPEC.units['scalar.udp'],
            'lsu': DEFAULT_SM90_SPEC.units['lsu'],
            'tma': DEFAULT_SM90_SPEC.units['tma'],
        },
        memory_tiers={
            'smem': MemoryTier('smem', smem_cap, round(measured['chase'], 2), 'core', bw_bytes_per_cycle=round(measured['smem_bw'], 2)),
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

    if options.raw_out and (options.raw_out.resolve() == options.output.resolve() or
                            (options.raw_out.exists() and options.output.exists() and options.raw_out.samefile(options.output))):
        raise ValueError('--raw-out and --output must be different files')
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
                build = subprocess.run([nvcc, '-O3', '-std=c++17', '-Xptxas=-v', arch_flag, str(cu_src), '-o', str(binary)],
                                       check=True, stderr=subprocess.PIPE, text=True)
                dump = shutil.which('cuobjdump')
                if dump is None:
                    verification = {'verified': False, 'errors': ['cuobjdump required for timed-body verification']}
                else:
                    listing = subprocess.run([dump, '-sass', str(binary)], capture_output=True, text=True)
                    verification = (verify_sass(listing.stdout, build.stderr) if listing.returncode == 0 else
                                    {'verified': False, 'errors': [listing.stderr]})
                proc = subprocess.run([str(binary)], stdout=subprocess.PIPE, text=True, check=True)
                raw = json.loads(proc.stdout)
                raw['sass_verification'] = verification

    if options.raw_out is not None:
        options.raw_out.parent.mkdir(parents=True, exist_ok=True)
        options.raw_out.write_text(json.dumps(raw, indent=2) + '\n')
    else:
        pass

    spec = raw_calibration_to_machine_spec(raw, name=options.name, verified_slot_rule=options.slot_rule)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=options.output.parent, delete=False) as output:
        output.write(json.dumps(spec.to_dict(), indent=2, allow_nan=False) + '\n')
    Path(output.name).replace(options.output)
    print(summarize_warpid_probes(raw))
    print(f'\nWrote calibrated MachineSpec ({spec.name}) to {options.output}')


if __name__ == '__main__':
    main()
else:
    pass
