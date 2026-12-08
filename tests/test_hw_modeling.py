"""CPU tests for Layer 1 hardware-unit modeling, 4-SMSP pressure, WG skew, and calibration."""
from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import MutableMapping
from dataclasses import replace
from graphlib import TopologicalSorter
from importlib.util import resolve_name
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import MappingProxyType
from typing import cast

from aiket.calibration import AnchorCalibrator, ClockAnchor, MAX_NS_PER_CYCLE, MIN_NS_PER_CYCLE
from aiket.decode import Interval, StandaloneScan, collect_trace
from aiket.hw import analyze, machine, profiles, sm90_work, spec as legacy_spec
from aiket.hw import (
    DEFAULT_SM90_SPEC,
    GpuReplay,
    MachineSpec,
    MeasuredSpan,
    MeasuredTransition,
    TransitionProfile,
    TmaOpRecord,
    profile_site_transitions,
    MemoryTier,
    SpanWorkProfile,
    analyze_hardware_trace,
    compute_wg_phase_skew,
    load_machine_spec,
    profile_site_pairs,
    profile_site_ranges,
    profile_sm90_span,
    summarize_sm_pressure,
)
from aiket.hw.analyze import (CtaWindow, DeviceMemorySummary, resolve_cluster, summarize_clusters, compute_device_memory_series, compute_sm_pressure_series, deduplicate_collective_spans,
                              diagnose_phases, summarize_launch_tma_memory)
from aiket.hw.replay import FifoServicePolicy, GapAttribution, QueuedJobResult, ServicePolicy, ServiceRequest, SmReplay, SpanDemandPolicy
from aiket.hw.replay.diagnostics import (VisitDynamics, WarpLifetime, summarize_clock_coverage,
                                        summarize_launch_tail, summarize_visit_dynamics)
from aiket.hw.sm90_work import TmaKernelAnalysis, classify_sm90_instruction, direct_transition_regions
from aiket.hw.static.cfg import analyze_span_cfg
from aiket.hw.static.sm90_spans import phase_result_controls_branch
from aiket.hw.static import PcOp, SyncAction, compile_sm90
from aiket.isa import Control, Instruction
from aiket.isa.emit import SR_VIRTID, encode_lea_rr, encode_lop3_and_imm, encode_s2r
from aiket.pftrace import write_pftrace_from_buffer, write_pftrace_from_dir
from aiket.show import format_hardware_summary, load_decoded_or_raw
from aiket.standalone import _build_init_words

from tools.calibrate_sm90.run_calibrate import (PROBE_OPCODES, PROBE_WARP_COUNTS, main as calibrate_main, raw_calibration_to_machine_spec,
                                              summarize_warpid_probes, verify_sass)


def make_inst(
    pc: int,
    opcode: str,
    text: str = '',
    *,
    reads: frozenset[str] = frozenset(),
    writes: frozenset[str] = frozenset(),
    predicate: str | None = None,
    flow: str = 'fallthrough',
    stall: int = 1,
    wb: int = 7,
    rb: int = 7,
    wait_mask: int = 0,
) -> Instruction:
    word = Control(stall=stall, yield_flag=True, write_barrier=wb, read_barrier=rb, wait_mask=wait_mask).apply(0)
    return Instruction(
        pc=pc,
        word=word,
        text=text or opcode,
        reads=reads,
        writes=writes,
        predicate=predicate,
        target=None,
        flow=flow,
        opcode=opcode,
    )


def parse_wire(blob: bytes) -> dict[int, list[int | bytes]]:
    pos = 0
    out: dict[int, list[int | bytes]] = defaultdict(list)

    def read_varint() -> int:
        nonlocal pos
        val = shift = 0
        while True:
            b = blob[pos]
            pos += 1
            val |= (b & 127) << shift
            if b < 128:
                return val
            else:
                shift += 7

    while pos < len(blob):
        field_num, wire = divmod(read_varint(), 8)
        if wire == 0:
            out[field_num].append(read_varint())
        elif wire == 1:
            out[field_num].append(blob[pos:pos + 8])
            pos += 8
        elif wire == 2:
            length = read_varint()
            out[field_num].append(blob[pos:pos + length])
            pos += length
        else:
            raise ValueError(f'Unexpected wire type {wire}')
    return out


class LaunchDiagnosticsTests(unittest.TestCase):
    def test_tail_integrates_sm_union_and_preserves_exit_ties(self) -> None:
        epoch = 2**60
        rows = [WarpLifetime(epoch, epoch+32, 5, (0, 0, 0), 0, 'load', 'recorded'),
                WarpLifetime(epoch, epoch+64, 5, (0, 0, 0), 11, 'store', 'recorded'),
                WarpLifetime(epoch, epoch+32, 6, (1, 0, 0), 0, 'math', 'recorded'),
                WarpLifetime(epoch, epoch+32, 6, (1, 0, 0), 11, 'store', 'recorded')]
        tail = summarize_launch_tail(rows, 6, 1, (2, 1, 1), (2, 1, 1), ['warp_filtered'])
        self.assertEqual((tail['peak_active_sms'], tail['time_weighted_active_sms']), (2, 1.5))
        self.assertEqual((tail['time_since_last_peak_ns'], tail['time_since_last_peak_pct']), (32, 50))
        self.assertEqual((tail['post_last_entry_ns'], tail['drain_tail_ns']), (64, 32))
        self.assertEqual(tail['last_exiting_warp_counts'], {'11': 1, 'tied': 1})
        self.assertEqual(tail['partial_observation_reasons'], ['warp_filtered', 'missing_warp_lifetimes'])
        first, second = tail['tail_ctas']
        self.assertEqual((first['last_phase'], first['cluster_partner_exit_skew_ns'], first['cluster_observed_members']),
                         ('store', 32, 2))
        self.assertEqual((first['exit_lag_from_p50_ns'], second['exit_lag_from_p50_ns']), (16, -16))
        self.assertEqual(summarize_launch_tail([rows[0], rows[2]], 2, 0)['time_since_last_peak_ns'], 0)

    def test_early_cta_exits_and_long_plateau(self) -> None:
        origin = 2**60
        rows = [WarpLifetime(origin, origin + (1184 if sm < 6 else 139000 - (131-sm)*18),
                             sm, (sm, 0, 0), 0, None, 'no_recorded_range') for sm in range(132)]
        tail = summarize_launch_tail(rows, 132, 0)
        self.assertEqual(tail['time_weighted_active_sm_pct'], 94.7)
        self.assertEqual(tail['time_since_last_peak_pct'], 99.1)
        self.assertEqual(tail['drain_tail_ns'], 137816)
        self.assertEqual((tail['median_to_last_exit_ns'], tail['p90_to_last_exit_ns']), (1179, 234))

    def test_visit_pairing_and_role_heterogeneity(self) -> None:
        visits = VisitDynamics()
        for role, pair, cycles in [(0, 1, [50, 10, 20, 25]), (1, 1, [10, 30, 20]),
                                   (0, 3, [9, 8, 7]), (2, 5, [5, 6])]:
            visits.observe(role, [Interval('tile', 0, 0, n, 0, pair, pair+1) for n in cycles], False)
        visits.observe(1, [], True)
        summary = summarize_visit_dynamics(visits)
        self.assertEqual((summary['complete_warps'], summary['excluded_truncated_warps']), (4, 1))
        phases = summary['phases']
        self.assertEqual(set(phases), {'tile [1:2]', 'tile [3:4]'})
        mixed = phases['tile [1:2]']
        self.assertTrue(mixed['role_heterogeneous'])
        self.assertEqual(mixed['first_delta_p50_cycles'], 7.5)
        self.assertEqual(mixed['first_delta_p95_cycles'], 35)
        self.assertEqual(mixed['by_warp_in_cta']['0']['last_delta_p50_cycles'], 10)

    def test_invalid_clock_endpoints_are_excluded_even_with_a_fit(self) -> None:
        summary = summarize_clock_coverage(1800, {0: 1800, 1: 2000},
                                          {0: [(0, 1), (1, 20001)], 1: [(0, 1), (10**9, 10**9+1)]},
                                          0, (MIN_NS_PER_CYCLE, MAX_NS_PER_CYCLE))
        self.assertEqual((summary['anchored_sms'], summary['reported_mhz_sms'], summary['short_span_sms'],
                          summary['fallback_sms']), (2, 0, 2, 0))
        self.assertIsNone(summary['sm_mhz_spread_pct'])

    def test_clock_trend_uses_separated_real_anchors(self) -> None:
        clock = (1 << 32) - 50
        cal = AnchorCalibrator([ClockAnchor((clock+c) & 0xffffffff, t+1)
                                for c, t in [(0, 0), (40_000, 20_000), (70_000, 40_000)]])
        limits = (MIN_NS_PER_CYCLE, MAX_NS_PER_CYCLE)
        result = summarize_clock_coverage(1800, {0: 1800, 1: 2000},
                                          {0: cal.anchors, 1: [(0, 1), (40_000, 20_001)], 2: [(0, 1)]}, 1, limits)
        self.assertEqual((result['anchored_sms'], result['observed_sms'], result['fallback_sms']), (2, 3, 1))
        self.assertEqual((result['sm_mhz_min'], result['sm_mhz_p50'], result['sm_mhz_max']), (1750, 1875, 2000))
        self.assertEqual((result['reported_mhz_sms'], result['short_span_sms']), (2, 0))
        self.assertEqual((result['early_mhz'], result['late_mhz'], result['drift_pct']), (2000, 1500, -25))
        self.assertEqual((result['time_trend_status'], result['resolved_sms']), ('resolved', 1))
        for points in ([(0, 1), (20, 11), (40, 21)], [(0, 1), (20_000, 10001), (20_001, 20001)],
                       [(0, 1), (0, 300000001), (40000, 300020001)]):
            with self.subTest(points=points):
                short = summarize_clock_coverage(2000, {0: 2000}, {0: points}, 0, limits)
                self.assertEqual(short['time_trend_status'], 'insufficient_anchor_separation')
                self.assertIsNone(short['drift_pct'])


class MachineSpecAndCalibrationTests(unittest.TestCase):
    def _sample_raw_calibration(self) -> dict[str, object]:
        rows: list[dict[str, object]] = []
        summary: dict[str, float] = {}
        counts: dict[str, dict[str, int]] = {}
        for probe, sweep in PROBE_WARP_COUNTS.items():
            length = 16 if probe == 'matrix_lat' else 64
            targets = PROBE_OPCODES[probe.split('_')[0]]
            for n in (length, 2 * length, 3 * length):
                counts[f'{probe}_{n}'] = {op: n // len(targets) for op in targets}
            for warps in sweep:
                if probe == 'smem_bw':
                    elapsed = warps * 512 / 124
                elif probe == 'matrix_tput':
                    elapsed = 64.5
                elif probe.endswith('_tput'):
                    op = probe.split('_')[0]
                    elapsed = {'fma': 1.015, 'add': 2.03, 'logic': 2.03, 'pair': 2.03, 'ex2': 8.08}[op] * warps / 4
                else:
                    elapsed = {'matrix_lat': 132.5, 'ex2_lat': 17.125, 'chase': 28.0}.get(probe, 4.125)
                delta = round(length * elapsed)
                slope = delta / length
                if probe == 'smem_bw':
                    summary[probe] = 512 * warps / slope
                elif probe.endswith('_tput') and probe != 'matrix_tput':
                    summary[probe] = 4 * slope / warps
                else:
                    summary[probe] = slope
                rows.append(dict(probe=probe, warps=warps, lengths=[length, 2*length, 3*length], verified=True,
                                 repeats=9, smsp_warp_counts=[1,0,0,0] if warps == 1 else [warps//4]*4,
                                 cycles=[[100+j+delta*i for i in (1,2,3)] for j in range(9)],
                                 median_elapsed_cycles_per_step=delta/length, bytes_per_warp_load=512))
        return {
            'schema_version': 2, 'calibration_method': 'differential_saturated_v2', 'compiler_version': '13.1',
            'sass_verification': {'verified': True, 'errors': [], 'target_counts': counts},
            'device_name': 'NVIDIA H100 80GB HBM3',
            'arch': 90,
            'sm_count': 132,
            'l2_cache_bytes': 50 * 1024 * 1024,
            'smem_per_sm_bytes': 228 * 1024,
            'hbm_total_bytes': 80 * 1024 * 1024 * 1024,
            'warpid_probes': {
                'single_cta_12w': {
                    'sample_sm': 0,
                    'observed_max_concurrent_ctas': 1,
                    'migrated_warps': 0,
                    'max_smid': 131,
                    'max_warpid': 11,
                    'sample_sm_warps': [
                        {'cta_x': 0, 'warp_in_cta': 0, 'entry_warpid': 0, 'exit_warpid': 0, 'cycles': 100},
                        {'cta_x': 0, 'warp_in_cta': 11, 'entry_warpid': 11, 'exit_warpid': 11, 'cycles': 40000},
                    ],
                },
            },
            'measurements': {
                'measured_clock_mhz': 1680.0,
                'series': rows, 'differential_summary': summary, 'wgmma_verified': True, 'smem_chase_verified': True,
                'l2_bw_gb_per_s_total': 9800.0,
                'hbm_bw_gb_per_s_total': 2950.0,
            },
        }

    def test_gpu_model_partitions_and_caches_calibrated_resources(self) -> None:
        local_tier = replace(DEFAULT_SM90_SPEC.memory_tiers['smem'], name='local', scope='subcore')
        spec = replace(DEFAULT_SM90_SPEC, memory_tiers={**DEFAULT_SM90_SPEC.memory_tiers, 'local': local_tier})
        serialized = spec.to_dict()
        gpu = spec.gpu_model()
        self.assertIs(gpu, spec.gpu_model())
        self.assertEqual((gpu.sm_count, gpu.sm.subcore_count), (spec.core_count, spec.subcore_count))
        self.assertEqual(gpu.sm.units.keys(), {'tma'})
        self.assertEqual(gpu.sm.subcore.units.keys(), spec.units.keys() - {'tma'})
        self.assertEqual(gpu.sm.memory.keys(), {'smem', 'local'})
        self.assertEqual(gpu.memory.keys(), {'l2', 'hbm'})
        for units in (gpu.sm.subcore.units, gpu.sm.units):
            for name, unit in units.items():
                self.assertIs(unit, spec.units[name])
        for tiers in (gpu.sm.memory, gpu.memory):
            for name, tier in tiers.items():
                self.assertIs(tier, spec.memory_tiers[name])
        for resources in (gpu.sm.subcore.units, gpu.sm.units, gpu.sm.memory, gpu.memory):
            self.assertIsInstance(resources, MappingProxyType)
            with self.assertRaises(TypeError):
                cast(MutableMapping[str, object], resources)['extra'] = local_tier
        self.assertEqual(serialized, spec.to_dict())
        changed = replace(spec, core_count=spec.core_count + 1)
        self.assertEqual(changed.gpu_model().sm_count, gpu.sm_count + 1)

    def test_blueprint_rejects_misplaced_resources(self) -> None:
        gpu = DEFAULT_SM90_SPEC.gpu_model()
        with self.assertRaisesRegex(ValueError, 'subcore scope'):
            machine.SubcoreModel(gpu.sm.units)
        with self.assertRaisesRegex(ValueError, 'core scope'):
            replace(gpu.sm, units=gpu.sm.subcore.units)
        with self.assertRaisesRegex(ValueError, 'core or subcore scope'):
            replace(gpu.sm, memory=gpu.memory)
        with self.assertRaisesRegex(ValueError, 'device scope'):
            replace(gpu, memory=gpu.sm.memory)

    def test_spec_compatibility_and_analysis_imports(self) -> None:
        # The calibration CLI imports these four symbols through the original path.
        from tools.calibrate_sm90 import run_calibrate

        self.assertIs(run_calibrate.DEFAULT_SM90_SPEC, machine.DEFAULT_SM90_SPEC)
        self.assertIs(run_calibrate.ExecUnit, machine.ExecUnit)
        self.assertIs(run_calibrate.MachineSpec, machine.MachineSpec)
        self.assertIs(run_calibrate.MemoryTier, machine.MemoryTier)
        self.assertIs(legacy_spec.SpanWorkProfile, profiles.SpanWorkProfile)
        self.assertIs(legacy_spec.TmaReadSummary, profiles.TmaReadSummary)
        self.assertIs(sm90_work.select_profiled_read_basis, profiles.select_profiled_read_basis)
        self.assertIs(analyze.select_profiled_read_basis, profiles.select_profiled_read_basis)
        tree = ast.parse(Path(analyze.__file__).read_text())
        imports = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                   for alias in node.names}
        imports.update(node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module)
        self.assertNotIn('sm90_work', {name.split('.')[-1] for name in imports})

    def test_legacy_profile_and_calibration_defaults(self) -> None:
        raw_profile = {
            'name': 'load', 'start_pc': 16, 'end_pc': 32, 'confidence': 'exact_bb', 'instruction_count': 1,
            'unit_work': {'lsu': 1.0}, 'memory_bytes': {'smem': 128}, 'critical_path_cycles': 30.1,
        }
        profile = legacy_spec.SpanWorkProfile.from_dict(raw_profile)
        self.assertEqual(profile.tma_ops, ())
        self.assertEqual(profile.observed_memory_bytes, {'smem': 128})
        self.assertEqual(profiles.SpanWorkProfile.from_dict(json.loads(json.dumps(profile.to_dict()))), profile)

        raw_unit = machine.DEFAULT_SM90_SPEC.units['lsu'].to_dict()
        del raw_unit['execution_model']
        raw_machine = machine.DEFAULT_SM90_SPEC.to_dict()
        raw_machine['units'] = {'lsu': raw_unit}
        del raw_machine['provenance']
        del raw_machine['subcore_slot_rule']
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'h100_cal.json'
            path.write_text(json.dumps(raw_machine))
            loaded = legacy_spec.load_machine_spec(path)
        self.assertEqual((loaded.provenance, loaded.subcore_slot_rule), ('calibrated_json', 'unverified'))
        self.assertEqual(loaded.gpu_model().sm.subcore.units['lsu'], DEFAULT_SM90_SPEC.units['lsu'])
        self.assertEqual(machine.MachineSpec.from_dict(json.loads(json.dumps(loaded.to_dict()))), loaded)

    def test_sm90_h100_service_and_bandwidth_rates(self) -> None:
        spec = DEFAULT_SM90_SPEC
        self.assertAlmostEqual(spec.service_cycles('tensor_core', 262144.0, collective_subcores=4), 64.0, places=3)
        self.assertAlmostEqual(spec.service_cycles('tensor_core', 4096.0, collective_subcores=1), 4.0, places=3)
        self.assertAlmostEqual(spec.service_cycles('sfu', 53.0, collective_subcores=1), 424.0, places=3)
        self.assertAlmostEqual(spec.service_cycles('vec.fma', 10.0), 10.0, places=3)
        self.assertAlmostEqual(spec.service_cycles('vec.alu', 10.0), 20.0, places=3)
        # H100 calibrated sustained HBM3 3183 GB/s across 132 SMs at 1679.7 MHz -> ~14.36 B/cyc/SM.
        hbm_bpc = spec.memory_tiers['hbm'].bytes_per_cycle_per_core(spec.core_count, 1679.7)
        self.assertAlmostEqual(hbm_bpc, 14.356, places=2)
        self.assertAlmostEqual(spec.tier_cycles('smem', 1280.0, clock_mhz=1679.7), 10.0, places=3)
        with self.assertRaises(ValueError):
            MemoryTier('bad', 1024, 10.0, 'core', bw_bytes_per_cycle=0.0)

    def test_calibration_json_round_trip_and_fail_closed(self) -> None:
        raw = self._sample_raw_calibration()
        spec = raw_calibration_to_machine_spec(raw, verified_slot_rule='mod4')
        self.assertEqual(spec.provenance, 'silicon_calibrated')
        self.assertEqual(spec.subcore_slot_rule, 'mod4')
        self.assertAlmostEqual(spec.units['tensor_core'].rate_per_cycle, 1024.0, places=2)
        self.assertEqual((spec.units['vec.fma'].rate_per_cycle, spec.units['vec.alu'].rate_per_cycle), (1.0, 0.5))
        self.assertEqual(spec.units['sfu'].latency_cycles, round(17.125, 2))
        self.assertEqual(spec.units['tensor_core'].latency_cycles, 132.5)
        self.assertAlmostEqual(spec.units['sfu'].rate_per_cycle, 0.125, places=4)
        self.assertIn('CTA0.W11->slot11(%4=3)', summarize_warpid_probes(raw))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'h100_cal.json'
            path.write_text(json.dumps(spec.to_dict(), indent=2))
            reloaded = load_machine_spec(path)
            self.assertEqual(reloaded.name, spec.name)
            self.assertEqual(reloaded.memory_tiers['smem'].bw_bytes_per_cycle, round(8192 * 64 / round(8192 * 64 / 124), 2))
            self.assertEqual(reloaded.memory_tiers['hbm'].bw_gb_per_s_total, 2950.0)

        # Unverified or zero WGMMA must fail closed instead of substituting H100 defaults.
        bad_unverified = self._sample_raw_calibration()
        cast(dict[str, object], bad_unverified['measurements'])['wgmma_verified'] = False
        with self.assertRaises(ValueError):
            raw_calibration_to_machine_spec(bad_unverified)

    def test_calibration_rejects_bad_sweeps(self) -> None:
        for label, probe, warps, elapsed, scale, reason in (
            ('historical FMA', 'fma_tput', 16, 4 * 1.420, 1, 'outside'),
            ('historical ALU', 'pair_tput', 16, 4 * 2.264, 1, 'outside'),
            ('folded', 'fma_tput', 16, 4 * 0.90, 1, 'outside'),
            ('plateau', 'fma_tput', 8, 2.25, 1, 'plateau'),
            ('nonlinear', 'matrix_tput', 4, 64.5, 1.2, 'nonlinear'),
        ):
            with self.subTest(label):
                raw = self._sample_raw_calibration()
                measurements = cast(dict[str, object], raw['measurements'])
                rows = cast(list[dict[str, object]], measurements['series'])
                row = next(r for r in rows if r['probe'] == probe and r['warps'] == warps)
                delta = round(64 * elapsed)
                row.update(median_elapsed_cycles_per_step=delta/64,
                           cycles=[[10, 10+delta, 10+delta+round(delta*scale)] for _ in range(9)])
                with self.assertRaisesRegex(ValueError, reason):
                    raw_calibration_to_machine_spec(raw)

    def test_calibration_accepts_diagnostic_under_saturation(self) -> None:
        raw = self._sample_raw_calibration()
        measurements = cast(dict[str, object], raw['measurements'])
        rows = cast(list[dict[str, object]], measurements['series'])
        add = next(row for row in rows if (row['probe'], row['warps']) == ('add_tput', 4))
        # Adjacent slopes at one warp/SMSP: 174/64 and 150/64 cycles per instruction.
        add.update(cycles=[[100, 274, 424] for _ in range(9)], median_elapsed_cycles_per_step=174 / 64)
        fma = next(row for row in rows if (row['probe'], row['warps']) == ('fma_tput', 4))
        fma.update(cycles=[[154, 293, 236]] + [[108, 172, 236] for _ in range(8)], median_elapsed_cycles_per_step=1.0)
        spec = raw_calibration_to_machine_spec(raw)
        self.assertEqual(spec.units['vec.alu'].rate_per_cycle, 0.5)

        for intervals, error in (([100, 274, 274], 'nonpositive median'), ([0, 274, 424], 'positive integer')):
            with self.subTest(intervals=intervals):
                add['cycles'] = [intervals] * 9
                with self.assertRaisesRegex(ValueError, error):
                    raw_calibration_to_machine_spec(raw)

    def test_calibration_requires_linear_positive_plateau(self) -> None:
        for warps in (8, 16):
            for reason in ('nonlinear', 'nonpositive differential'):
                with self.subTest(warps=warps, reason=reason):
                    raw = self._sample_raw_calibration()
                    measurements = cast(dict[str, object], raw['measurements'])
                    rows = cast(list[dict[str, object]], measurements['series'])
                    add = next(row for row in rows if (row['probe'], row['warps']) == ('add_tput', warps))
                    samples = cast(list[list[int]], add['cycles'])
                    if reason == 'nonlinear':
                        for sample in samples:
                            sample[2] += (sample[1] - sample[0]) // 5
                    else:
                        samples[0][2] = samples[0][1]
                    with self.assertRaisesRegex(ValueError, f'add_tput, warps={warps}: {reason}'):
                        raw_calibration_to_machine_spec(raw)

    def test_calibration_evidence_and_cli_failure(self) -> None:
        for key, value in [('measured_clock_mhz', float('nan')), ('hbm_bw_gb_per_s_total', float('inf')),
                           ('smem_chase_verified', False), ('wgmma_verified', None), ('series', None)]:
            raw = self._sample_raw_calibration()
            cast(dict[str, object], raw['measurements'])[key] = value
            with self.subTest(key), self.assertRaises(ValueError):
                raw_calibration_to_machine_spec(raw)
        raw = self._sample_raw_calibration()
        raw['sass_verification'] = {'verified': False, 'errors': ['missing FFMA']}
        with self.assertRaisesRegex(ValueError, 'missing FFMA'):
            raw_calibration_to_machine_spec(raw)
        raw.pop('sass_verification')
        with self.assertRaisesRegex(ValueError, 'SASS'):
            raw_calibration_to_machine_spec(raw)
        with tempfile.TemporaryDirectory() as folder:
            source, destination, evidence = (Path(folder)/n for n in ('input', 'spec', 'raw'))
            source.write_text('{"schema_version":1}')
            destination.write_text('existing spec')
            with self.assertRaisesRegex(ValueError, 'single-warp'):
                calibrate_main(['--from-raw', str(source), '--raw-out', str(evidence), '-o', str(destination)])
            self.assertEqual(destination.read_text(), 'existing spec')
            self.assertEqual(json.loads(evidence.read_text()), {'schema_version': 1})

    def test_calibration_rejects_unbalanced_participation_and_wrong_gpu(self) -> None:
        raw = self._sample_raw_calibration()
        raw['device_name'] = 'NVIDIA H20'
        with self.assertRaisesRegex(ValueError, 'H100'):
            raw_calibration_to_machine_spec(raw)
        raw['device_name'] = 'NVIDIA H100 SXM5'
        meas = cast(dict[str, object], raw['measurements'])
        rows = cast(list[dict[str, object]], meas['series'])
        row = next(r for r in rows if r['warps'] == 8)
        row['smsp_warp_counts'] = [4, 2, 1, 1]
        with self.assertRaisesRegex(ValueError, 'unbalanced SMSP'):
            raw_calibration_to_machine_spec(raw)

    def test_sass_verifier_checks_timed_interval_and_spills(self) -> None:
        def body(length: int) -> str:
            lines = ['ISETP.GE.U32.AND P0, PT, R5, UR6, PT', '@P0 BRA 0x30', 'BPT.TRAP 0x1',
                     'CS2R.32 R4, SR_CLOCKLO', 'NOP', *(['FFMA R0, R0, R1, R2'] * length),
                     'ISETP.GE.U32.AND P1, PT, R0, UR6, PT', f'@P1 BRA {16 * (length + 8):#x}',
                     'BPT.TRAP 0x1', 'CS2R.32 R5, SR_CLOCKLO']
            return f'Function : fma_lat_{length}\n' + ''.join(f'/*{16*i:04x}*/ {op} ;\n' for i, op in enumerate(lines))
        listing = ''.join(body(n) for n in (64, 128, 192))
        log = ''.join(f'Function properties for fma_lat_{n}\n0 bytes spill stores, 0 bytes spill loads\n'
                      for n in (64,128,192))
        with patch.dict(PROBE_WARP_COUNTS, {'fma_lat': (1,)}, clear=True):
            self.assertTrue(verify_sass(listing, log)['verified'])
            self.assertFalse(verify_sass(listing.replace('FFMA', 'NOP', 1), log)['verified'])
            for original, replacement in (('BPT.TRAP 0x1', 'NOP'), ('ISETP.GE.U32.AND P1', 'NOP'),
                                          ('@P0 BRA 0x30', '@P0 BRA 0x40'), ('@P1 BRA', '@P0 BRA'),
                                          ('CS2R.32 R4', '@P0 CS2R.32 R4')):
                with self.subTest(original=original, replacement=replacement):
                    result = verify_sass(listing.replace(original, replacement, 1), log)
                    self.assertFalse(result['verified'])
                    self.assertIn('guarded', str(result['errors']))
            inner_branch = verify_sass(listing.replace('NOP ;', 'BRA 0x50 ;', 1), log)
            self.assertFalse(inner_branch['verified'])
            self.assertIn('control flow', str(inner_branch['errors']))
            self.assertFalse(verify_sass(listing, log.replace('0 bytes spill loads', '4 bytes spill loads'))['verified'])

    def test_sass_verifier_allows_scheduled_guard_compares(self) -> None:
        def listing(opening: str, setup: str, closing_before_target: bool = False,
                    tail: str = 'NOP', inner: str = 'NOP') -> str:
            sections: list[str] = []
            for n in (64, 128, 192):
                add = 'IADD3 R0, R1, R2, R3'
                compare = 'ISETP.GE.U32.AND P1, PT, R0, UR6, PT'
                lines = [opening, setup, '@P0 BRA 0x40', 'BPT.TRAP 0x1', 'CS2R.32 R4, SR_CLOCKLO',
                         inner, *([add] * (n - 1)), *([compare, add] if closing_before_target else [add, compare]),
                         tail, f'@P1 BRA {16 * (n + 10):#x}', 'BPT.TRAP 0x1', 'CS2R.32 R5, SR_CLOCKLO']
                sections.append(f'Function : add_tput_{n}\n' + ''.join(
                    f'/*{16*i:04x}*/ {op} ;\n' for i, op in enumerate(lines)))
            return ''.join(sections)

        log = ''.join(f'Function properties for add_tput_{n}\n0 bytes spill stores, 0 bytes spill loads\n'
                      for n in (64, 128, 192))
        opening = 'ISETP.GE.U32.AND P0, PT, R5, UR6, PT'
        with patch.dict(PROBE_WARP_COUNTS, {'add_tput': (4, 8, 16)}, clear=True):
            self.assertTrue(verify_sass(listing(opening, 'BAR.SYNC 0x0', tail='SEL R5, R3, R4, P1'), log)['verified'])
            for invalid in (listing('NOP', 'BAR.SYNC 0x0'), listing(opening, 'BAR.SYNC 0x0', True),
                            listing(opening, 'IADD3 R0, P0, R1, R2, R3'),
                            listing(opening, 'NOP', tail='@P2 PLOP3.LUT P1, PT, P3, PT, PT, 0x80, 0x0')):
                self.assertIn('trap-guarded', str(verify_sass(invalid, log)['errors']))
            self.assertIn('control flow', str(verify_sass(listing(opening, 'BAR.SYNC 0x0', inner='BRA 0x60'), log)['errors']))


class ClusterModelTests(unittest.TestCase):
    def test_geometry_provenance_and_conflicts(self) -> None:
        grid, dims = (4, 6, 1), (2, 3, 1)
        for args, source in (((dims, dims, dims), 'override'), ((None, dims, dims), 'launch'),
                             ((None, None, dims), 'static_elf'), ((None, None, None), 'unknown')):
            with self.subTest(source=source):
                self.assertEqual(resolve_cluster(grid, *args), (None if source == 'unknown' else dims, source))
        with self.assertRaisesRegex(ValueError, r'launch cluster .* conflicts with static_elf'):
            resolve_cluster(grid, None, dims, (1, 1, 1))
        with self.assertRaisesRegex(ValueError, 'override.*launch'):
            resolve_cluster(grid, (1, 1, 1), dims)
        for bad in [(2, 4, 1), (0, 3, 1), (2, 1), (True, 3, 1)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_cluster(grid, bad)

    def test_multicast_operands_guards_and_kernel_census(self) -> None:
        for opcode in ('UTMALDG.2D.MULTICAST', 'UBLKCP.S.G.MULTICAST'):
            for suffix in ('', ', desc[UR14]'):
                for definition, predicate, expected in (
                    ('0x50010', None, 5), ('0x30000', 'P1', 3), ('0x10000', '!P1', None),
                    ('UR9', None, None), ('0', None, None),
                ):
                    with self.subTest(opcode=opcode, suffix=suffix, definition=definition, predicate=predicate):
                        rows = [make_inst(0, 'UMOV', f'UMOV UR8, {definition}', writes=frozenset({'UR8'}),
                                          predicate=predicate),
                                make_inst(16, opcode, f'{opcode} [UR2], [UR4], UR8{suffix}', predicate='P1'),
                                make_inst(32, 'UTMALDG.4D'), make_inst(48, 'UCGABAR_WAIT')]
                        analysis = TmaKernelAnalysis.build(rows)
                        issue = analysis.ops[16]
                        self.assertEqual((issue.direction, issue.multicast_mask, issue.fanout),
                                         ('read', expected, expected.bit_count() if expected else None))
                        self.assertEqual(TmaOpRecord.from_dict(issue.to_dict()), issue)
                        self.assertTrue(analysis.read_summary['unicast'])
                        self.assertTrue(analysis.read_summary['cluster_opcodes'])
                        self.assertEqual(analysis.read_summary['unresolved_multicast'], expected is None)

    def test_rank_read_in_unicast_addressing_needs_no_cluster_geometry(self) -> None:
        rank = make_inst(0, 'S2UR', 'S2UR UR5, SR_CgaCtaId', writes=frozenset({'UR5'}))
        for opcode, needs_geometry in (('UTMALDG.2D', False), ('UTMALDG.2D.MULTICAST', True),
                                       ('UCGABAR_ARV', True), ('UCGABAR_WAIT', True), ('CGAERRBAR', True),
                                       ('MEMBAR.ALL.CLUSTER', True)):
            with self.subTest(opcode=opcode):
                read_summary = TmaKernelAnalysis.build([rank, make_inst(16, opcode)]).read_summary
                self.assertEqual(read_summary['cluster_opcodes'], needs_geometry)
                hw = analyze_hardware_trace([], {}, clock_mhz=1000.0, read_summary=read_summary)
                self.assertEqual('Cluster geometry unknown' in format_hardware_summary(hw), needs_geometry)

    def test_receiver_budgets_source_payload_and_issue_overrides(self) -> None:
        amt = make_inst(0, 'MOV', 'MOV R8, 64', writes=frozenset({'R8'}))
        arrive = 'SYNCS.ARRIVE.TRANS64'
        base = [amt, make_inst(16, arrive, f'{arrive} RZ, [R12], R8'),
                make_inst(32, 'UMOV', 'UMOV UR4, 0x30000', writes=frozenset({'UR4'}))]
        mc = 'UTMALDG.2D.MULTICAST'
        issues = [make_inst(48, mc, f'{mc} [UR8], [UR12], UR4'), make_inst(64, 'UTMALDG.2D')]
        store = profile_sm90_span('store', [make_inst(80, 'UTMASTG.5D')], 80, 96, tma_bytes_by_pc={80: 32})
        visit = MeasuredSpan(2, (0, 0, 0), 0, 'budget', 10, 110, 100, 0)
        peer = replace(visit, cta=(1, 0, 0), core_id=3)
        for reads, bounds in ((issues[:1], (64, 64)), (issues[1:], (128, 128)), (issues, (64, 128))):
            with self.subTest(bounds=bounds):
                analysis = TmaKernelAnalysis.build(base + reads)
                budget = profile_sm90_span('budget', base + reads, 16, 32, tma_analysis=analysis)
                observed = {2: [visit, replace(visit, name='store', warp_in_cta=1)], 3: [peer]}
                memory = summarize_launch_tma_memory(observed, {'budget': budget, 'store': store}, cluster=(2, 1, 1),
                                                     read_summary=analysis.read_summary)
                self.assertEqual(memory['known_read_bytes'], 128)
                self.assertEqual((memory['source_read_min_bytes'], memory['source_read_max_bytes']), bounds)
                self.assertEqual((memory['source_read_min_gb_per_s'], memory['source_read_max_gb_per_s']),
                                 (bounds[0] / 100, bounds[1] / 100))
                self.assertIsNone(memory['series']['l2_pct_of_ref'])
                memory['l2_ref_gb_per_s'] = 2.0
                lines = format_hardware_summary({'device_memory': memory})
                if bounds[0] == bounds[1]:
                    pct = 48.0 if bounds == (64, 64) else 80.0
                    self.assertIn(f'  Source payload rate / calibrated L2 reference: {pct:.1f}% (2.0 GB/s) [read + write]', lines)
                else:
                    self.assertIn('  Calibrated L2 reference: 2.0 GB/s', lines)
                    self.assertFalse(any('Source payload rate /' in line for line in lines))
                if bounds == (128, 128):
                    self.assertIn('TMA fill / source payload (unicast)', '\n'.join(lines))
                else:
                    pass
                self.assertNotIn('l2', budget.observed_memory_bytes)

        rows = base + issues
        analysis = TmaKernelAnalysis.build(rows, {48: 40, 64: 24})
        budget = profile_sm90_span('budget', rows, 16, 32, tma_analysis=analysis)
        load = profile_sm90_span('mc', rows, 48, 64, tma_analysis=analysis)
        single = profile_sm90_span('single', rows, 64, 80, tma_analysis=analysis)
        # Rank 0 issues one multicast. Each rank issues one unicast, and declares 64 receiver bytes.
        observed = {2: [visit, replace(visit, name='mc', start_ns=110, end_ns=130),
                        replace(visit, name='single', start_ns=130, end_ns=150)],
                    3: [peer, replace(peer, name='single', start_ns=120, end_ns=150)]}
        profiles = {'budget': budget, 'single': single, 'mc': load}
        summary = summarize_launch_tma_memory(observed, profiles, cluster=(2, 1, 1), read_summary=analysis.read_summary)
        self.assertEqual((summary['known_read_bytes'], summary['source_read_min_bytes'], summary['source_read_max_bytes']),
                         (128, 88, 88))
        self.assertEqual(sum(summary['series']['read_bytes_per_bin']), 128)
        for geometry, reasons, read_summary, basis in (
            ((2, 1, 1), ('cta_filtered',), analysis.read_summary, 'partial_observation'),
            ((1, 1, 1), (), analysis.read_summary, 'mask_outside_cluster'),
            (None, (), analysis.read_summary, 'unknown_cluster_geometry'),
            ((2, 1, 1), (), None, 'missing_kernel_read_summary'),
        ):
            with self.subTest(basis=basis):
                incomplete = summarize_launch_tma_memory(observed, profiles, cluster=geometry, read_summary=read_summary,
                                                         partial_observation_reasons=reasons)
                self.assertEqual((incomplete['known_read_bytes'], incomplete['source_read_min_bytes'],
                                  incomplete['source_read_basis']), (128, None, basis))
        partial = summarize_launch_tma_memory({2: [visit]}, profiles, cluster=(2, 1, 1), read_summary=analysis.read_summary)
        self.assertEqual(partial['source_read_basis'], 'incomplete_receiver_budget')
        unknown = summarize_launch_tma_memory(observed, profiles, cluster=(2, 1, 1),
                                              read_summary={**analysis.read_summary, 'unresolved_multicast': True})
        self.assertEqual((unknown['source_read_min_bytes'], unknown['known_read_bytes']), (None, 128))
        # Splitting an issue into a gap changes neither interface total.
        gap = TransitionProfile('4:5', 1, 0, False, {}, {}, {}, load.tma_ops, ())
        split = summarize_launch_tma_memory({2: [observed[2][0], observed[2][2]], 3: observed[3]}, profiles,
                                            cluster=(2, 1, 1), read_summary=analysis.read_summary,
                                            transitions=[MeasuredTransition(2, visit.cta, 0, '4:5', 110, 130, 20)],
                                            transition_profiles={'4:5': gap})
        self.assertEqual((split['known_read_bytes'], split['source_read_min_bytes'], split['source_read_max_bytes']),
                         (128, 88, 88))
        # Legacy JSON includes a projected L2 budget beside genuine LSU demand.
        raw = budget.to_dict()
        del raw['tma_separate_l2']
        raw['memory_bytes'] = {'l2': 80, 'smem': 64}
        self.assertEqual(SpanWorkProfile.from_dict(raw).observed_memory_bytes, {'l2': 16, 'smem': 64})

    def test_optional_receiver_budget_blocks_a_multicast_estimate(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        mc = 'UTMALDG.2D.MULTICAST'
        rows = [make_inst(0, 'MOV', 'MOV R8, 64', writes=frozenset({'R8'})),
                make_inst(16, 'UMOV', 'UMOV UR4, 0x30000', writes=frozenset({'UR4'})),
                make_inst(32, arrive, f'{arrive} RZ, [R12], R8'),
                replace(make_inst(48, 'BRA', flow='branch', predicate='P0'), target=96),
                make_inst(64, mc, f'{mc} [UR8], [UR12], UR4'),
                make_inst(80, 'EXIT', flow='exit'),
                make_inst(96, arrive, f'{arrive} RZ, [R12], R8'),
                replace(make_inst(112, 'BRA', flow='branch'), target=64)]
        analysis = TmaKernelAnalysis.build(rows)
        named = profile_sm90_span('hot', rows, 32, 80, tma_analysis=analysis)
        gap = profile_site_transitions(rows, [], tma_analysis=analysis)['entry:exit']
        self.assertTrue(named.untracked_receiver_budget)
        self.assertTrue(gap.untracked_receiver_budget)
        self.assertEqual([op.pc for op in gap.tma_ops], [32, 64])
        visits = [MeasuredTransition(r, (r, 0, 0), 0, gap.key, 100, 200, 100) for r in range(2)]
        memory = summarize_launch_tma_memory({}, {}, transitions=visits, transition_profiles={gap.key: gap},
                                             cluster=(2, 1, 1), read_summary=analysis.read_summary)
        self.assertEqual((memory['known_read_bytes'], memory['source_read_min_bytes'], memory['source_read_basis']),
                         (128, None, 'incomplete_receiver_budget'))

    def test_issue_only_multicast_counts_source_once(self) -> None:
        op = 'UBLKCP.S.G.MULTICAST'
        rows = [make_inst(0, 'UMOV', 'UMOV UR6, 0x50010', writes=frozenset({'UR6'})),
                make_inst(16, op, f'{op} [UR8], [UR12], UR6')]
        analysis = TmaKernelAnalysis.build(rows, {16: 256})
        profile = profile_sm90_span('issue', rows, 16, 32, tma_analysis=analysis)
        issuer = MeasuredSpan(7, (1, 0, 0), 0, 'issue', 0, 128, 128, 0)
        summary = summarize_launch_tma_memory({7: [issuer]}, {'issue': profile}, cluster=(2, 2, 1),
                                              read_summary=analysis.read_summary)
        self.assertEqual((summary['known_read_bytes'], summary['source_read_min_bytes'], summary['source_read_max_bytes']),
                         (512, 256, 256))
        self.assertEqual(profile.observed_memory_bytes, {})

    def test_cluster_lifetimes_rank_roles_and_payload_matching(self) -> None:
        cluster = (2, 3, 1)
        windows = {(x, y, 0): CtaWindow(100 + x, 200 + x + 10*y, 80 - x - 3*y, 2, True)
                   for y in range(3) for x in range(2)}
        windows[(2, 0, 0)] = CtaWindow(100, 250, 90, 1, False)
        spans = []
        for cta, window in windows.items():
            if cta[0] >= 2:
                continue
            else:
                visit = MeasuredSpan(window.sm, cta, 0, 'phase', 110, window.exit_ns, 80, 0, profile_key='1:2')
            for warp in (0, 1):
                spans.append(replace(visit, warp_in_cta=warp, end_ns=visit.end_ns - warp))
                for payload in (4, 8):
                    spans.append(replace(visit, profile_key='3:4', warp_in_cta=warp, has_payload=True, payload=payload))
                    spans.append(replace(visit, profile_key='5:6', warp_in_cta=warp))
        summary = summarize_clusters(cluster, (4, 3, 1), windows, 2, spans)
        self.assertEqual((summary['complete_clusters'], summary['partial_clusters']), (1, 1))
        self.assertEqual(summary['sms_per_cluster_histogram'], {6: 1})
        self.assertEqual(summary['common_overlap_ns'], dict(p50=99, p95=99, max=99))
        phases = cast(dict[str, dict[str, object]], summary['phase_skew'])
        self.assertEqual(phases['1:2 [warps 0,1]']['end_skew_ns'], dict(p50=21, p95=21, max=21))
        worst = cast(dict[str, object], phases['1:2 [warps 0,1]']['worst'])
        self.assertEqual((worst['rank'], worst['cta'], worst['sm']), (5, (1, 2, 0), 73))
        self.assertEqual((phases['3:4 [warps 0,1]']['matched'], phases['5:6 [warps 0,1]']['matched'], phases['5:6 [warps 0,1]']['unaligned']), (2, 0, 2))
        display = format_hardware_summary({'cluster_analysis': summary, 'cluster': cluster, 'cluster_source': 'launch'})
        self.assertIn('  Sites 5:6 [warps 0,1]: 0 matched, 2 unaligned', display)
        self.assertTrue(any('1 matched, 0 unaligned, end skew p50/p95/max 21/21/21 ns' in row for row in display))
        self.assertFalse(any('None/None/None' in row for row in display))

    def test_cluster_barrier_classification(self) -> None:
        rows = [make_inst(i*16, opcode) for i, opcode in enumerate(
            ('MEMBAR.ALL.CLUSTER', 'UCGABAR_ARV', 'CGAERRBAR', 'UCGABAR_WAIT'))]
        profile = profile_sm90_span('barrier', rows, 0, 64)
        self.assertEqual(profile.mbarrier_phase, 'sync_wait:cluster')
        self.assertIn('MEMBAR.ALL.CLUSTER', profile.sync_opcodes)
        self.assertIn('UCGABAR_ARV', profile.sync_opcodes)
        self.assertIn('CGAERRBAR', profile.opcode_summary)
        span = MeasuredSpan(0, (0, 0, 0), 0, 'barrier', 0, 200, 200, 0)
        hw = analyze_hardware_trace([span], {'barrier': profile}, clock_mhz=1000)
        self.assertEqual(cast(dict[str, dict[str, object]], hw['phases'])['barrier']['diagnosis'], 'sync_wait:cluster')


class CompiledPcTests(unittest.TestCase):
    def test_immutable_pc_effects_and_sync_actions(self) -> None:
        barrier = 'WARPGROUP.DEPBAR.LE'
        rows = [
            make_inst(0, 'UCGABAR_ARV'), make_inst(16, 'UCGABAR_WAIT'), make_inst(32, 'BAR.SYNC'),
            make_inst(48, barrier, f'{barrier} gsb0, 0x1'), make_inst(64, 'MEMBAR.ALL.CLUSTER'),
            make_inst(80, 'HFMA2.MMA.RN'), make_inst(96, 'HFMA2.MMAX'), make_inst(112, 'IMMA'),
            make_inst(128, 'LDGSTS.128', stall=4, wait_mask=2, wb=3),
            make_inst(144, 'HGMMA.64x8x16.F16', 'HGMMA.64x8x16.F16 RZ, gdesc[URZ], RZ, !UPT, gsb0'),
        ]
        edges = {row.pc: {row.pc + 16} for row in rows[:-1]}
        edges[rows[-1].pc] = set()
        kernel = compile_sm90('effects', rows, successors=edges)
        self.assertEqual((kernel.kernel, kernel.arch), ('effects', 90))
        self.assertIsInstance(kernel.by_pc, MappingProxyType)
        self.assertIsInstance(kernel.successors, MappingProxyType)
        edges[0].clear()
        self.assertEqual(kernel.successors[0], frozenset({16}))
        with self.assertRaises(TypeError):
            cast(MutableMapping[int, PcOp], kernel.by_pc)[16] = kernel.by_pc[0]
        for pc, expected in ((0, SyncAction('arrive', 'cluster')), (16, SyncAction('wait', 'cluster')),
                             (32, SyncAction('wait', 'cta')), (48, SyncAction('wait_group', 'warpgroup', 1)),
                             (64, SyncAction('fence', 'cluster')), (144, SyncAction('commit', 'warpgroup'))):
            with self.subTest(pc=pc):
                self.assertEqual(kernel.by_pc[pc].sync_actions, (expected,))
        self.assertEqual(kernel.by_pc[64].effect.summary_key, 'MEMBAR.ALL.CLUSTER')
        self.assertTrue(kernel.by_pc[80].effect.unbilled_data)
        self.assertEqual(kernel.by_pc[96].effect.unit, 'vec.fma')
        self.assertEqual(kernel.by_pc[112].effect.unmodeled_opcode, 'IMMA')
        self.assertEqual(kernel.by_pc[128].effect.memory_transfers, (('l2', 512), ('smem', 512)))
        self.assertEqual(kernel.by_pc[128].control, Control.from_word(rows[8].word))
        self.assertEqual(kernel.by_pc[144].effect.work, 0.0)

    def test_shared_pc_facts_across_scopes(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        rows = [make_inst(0, 'MOV', 'MOV R8, 64', writes=frozenset({'R8'})),
                make_inst(16, arrive, f'{arrive} RZ, [R12], R8'), make_inst(32, 'UTMALDG.2D'),
                replace(make_inst(48, 'BRA', flow='branch', predicate='P0'), target=32),
                make_inst(64, 'EXIT', flow='exit')]
        sites = [{'site_id': 1, 'meaning': 'load start', 'original_pc': 32},
                 {'site_id': 2, 'meaning': 'load end', 'original_pc': 48}]
        analysis = TmaKernelAnalysis.build(rows, {32: 64})
        kernel = compile_sm90('loop', rows, tma_analysis=analysis)
        # A caller can provide resolved edges that differ from lexical fallthrough.
        bypass = {**analysis.successors, 16: {64}}
        bypass_analysis = TmaKernelAnalysis.build(rows, successors=bypass)
        self.assertEqual(compile_sm90('bypass', rows, tma_analysis=bypass_analysis).successors, bypass)
        original = kernel.by_pc[32].tma
        self.assertIsNotNone(original)
        assert original is not None
        self.assertEqual((original.path_required, original.supplemental_read), (True, True))

        for profiler in (profile_site_ranges, profile_site_pairs, profile_site_transitions):
            with self.subTest(profiler=profiler.__name__):
                shared = profiler(rows, sites, compiled=kernel)
                direct = profiler(rows, sites, tma_analysis=analysis)
                self.assertEqual({k: p.to_dict() for k, p in shared.items()}, {k: p.to_dict() for k, p in direct.items()})
        by_name = profile_site_ranges(rows, sites, compiled=kernel)
        self.assertEqual([(op.path_required, op.supplemental_read) for op in by_name['load'].tma_ops], [(True, False)])
        wide = profile_sm90_span('loop', rows, 16, 64, compiled=kernel)
        self.assertEqual([(op.pc, op.path_required) for op in wide.tma_ops], [(16, True), (32, False)])
        gap = profile_site_transitions(rows, [], compiled=kernel)['entry:exit']
        self.assertEqual([(op.pc, op.path_required) for op in gap.tma_ops], [(16, True), (32, False)])
        self.assertIs(original, kernel.by_pc[32].tma)
        self.assertEqual((original.path_required, original.supplemental_read), (True, True))
        kernel.tma_read_summary['budget_pcs'].clear()
        self.assertEqual(kernel.tma_read_summary['budget_pcs'], [16])

    def test_hardware_import_direction(self) -> None:
        root = Path(sm90_work.__file__).parent
        modules = {
            '.'.join((path.parent if path.stem == '__init__' else path.with_suffix('')).relative_to(root.parent.parent).parts): path
            for path in root.rglob('*.py')
        }
        dependencies: dict[str, set[str]] = {}
        for module, path in modules.items():
            package = module if path.stem == '__init__' else module.rpartition('.')[0]
            forbidden = {'aiket.pipeline', 'aiket.standalone'}
            if module.startswith('aiket.hw.static'):
                forbidden.update(('aiket.hw.analyze', 'aiket.hw.replay', 'aiket.hw.sm90_work'))
            elif module.startswith('aiket.hw.replay'):
                forbidden.update(('aiket.hw.analyze', 'aiket.hw.static', 'aiket.hw.sm90_work'))
            else:
                pass
            imports: set[str] = set()
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    parent = resolve_name('.' * node.level + (node.module or ''), package)
                    imports.update(f'{parent}.{alias.name}' for alias in node.names)
                    if parent != module:
                        imports.add(parent)
                    else:
                        continue
                elif isinstance(node, ast.Import):
                    imports.update(alias.name for alias in node.names)
                else:
                    continue
            violations = {name for name in imports if any(name == f or name.startswith(f + '.') for f in forbidden)}
            self.assertFalse(violations, (module, violations))
            dependencies[module] = imports & modules.keys()
        self.assertCountEqual(TopologicalSorter(dependencies).static_order(), modules)



class TmaAccountingTests(unittest.TestCase):
    def test_expect_tx_reaching_value_and_election(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        for guard, status in (('P3', 'elected_single_lane'), ('!P3', 'predicated_unknown')):
            with self.subTest(guard=guard):
                instructions = [
                    make_inst(0, 'ELECT', 'ELECT P3, URZ, PT', writes=frozenset({'P3'})),
                    make_inst(16, 'IMAD.MOV.U32', f'@{guard} IMAD.MOV.U32 R2, RZ, RZ, 0x8000',
                              writes=frozenset({'R2'}), predicate=guard),
                    *(make_inst(pc, 'NOP') for pc in range(32, 240, 16)),
                    make_inst(240, arrive, f'@{guard} {arrive} RZ, [UR24+0x28800], R2', predicate=guard),
                ]
                profile = profile_sm90_span('arrival', instructions, 240, 256)
                op, = profile.tma_ops
                self.assertEqual((op.logical_bytes, op.guard_status, op.byte_source), (32768, status, 'static_expect_tx'))
                self.assertEqual(SpanWorkProfile.from_dict(profile.to_dict()), profile)
                self.assertEqual(profile.memory_bytes['smem'], 32768)
                self.assertEqual(profile.observed_memory_bytes['smem'], 32768 if guard == 'P3' else 0)
                for clobber in (
                    make_inst(224, 'ISETP.EQ.AND', writes=frozenset({'P3'})),
                    make_inst(224, 'LDG', writes=frozenset({'R2'})),
                ):
                    instructions[-2] = clobber
                    unknown, = profile_sm90_span('arrival', instructions, 240, 256).tma_ops
                    self.assertIsNone(unknown.logical_bytes)

    def test_constant_copy_join_and_release(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        instructions = [
            make_inst(0, 'UMOV', 'UMOV UR8, 64', writes=frozenset({'UR8'})),
            make_inst(16, 'MOV', 'MOV R2, UR8', writes=frozenset({'R2'})),
            make_inst(32, arrive, f'{arrive} RZ, [R12], R2'),
            replace(make_inst(48, 'BRA', predicate='P0', flow='branch'), target=80),
            make_inst(64, 'NOP'),
            make_inst(80, arrive, f'{arrive} RZ, [R12], R2'),
            make_inst(96, arrive, f'{arrive} RZ, [R12], RZ'),
            make_inst(112, arrive + '.RED.A1T0', f'{arrive}.RED.A1T0 RZ, [R12], RZ'),
            make_inst(128, 'MOV', 'MOV R2, 0', writes=frozenset({'R2'})),
            make_inst(144, arrive, f'{arrive} RZ, [R12], R2'),
        ]
        ops = TmaKernelAnalysis.build(instructions).ops
        self.assertEqual(ops[32].logical_bytes, 64)
        self.assertEqual((ops[80].logical_bytes, ops[80].byte_source), (64, 'static_expect_tx'))
        for pc in (96, 112, 144):
            self.assertEqual((ops[pc].logical_bytes, ops[pc].byte_source, ops[pc].direction), (0, 'static_zero', 'none'))

    def test_constant_intersection_at_branch_joins(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        for left, right, consumer, expected in (
            ((64, None), (64, None), None, 64),
            ((64, None), (65, None), None, None),
            ((64, None), None, None, None),
            ((64, None), (64, '!P5'), '!P5', 64),
            ((64, '!P5'), (64, None), '!P5', 64),
            ((64, None), (64, '!P5'), None, None),
            ((64, '!P5'), (64, '!P5'), '!P5', 64),
            ((64, '!P5'), (64, 'P5'), '!P5', None),
        ):
            with self.subTest(left=left, right=right, consumer=consumer):
                rows = [replace(make_inst(0, 'BRA', flow='branch', predicate='P1'), target=48)]
                for pc, definition in ((16, left), (48, right)):
                    if definition is None:
                        rows.append(make_inst(pc, 'NOP'))
                    else:
                        value, guard = definition
                        rows.append(make_inst(pc, 'MOV', f'MOV R8, {value}', predicate=guard, writes=frozenset({'R8'})))
                rows.extend([replace(make_inst(32, 'BRA', flow='branch'), target=64),
                             make_inst(64, arrive, f'{arrive} RZ, [R12], R8', predicate=consumer),
                             make_inst(80, 'EXIT', flow='exit'),
                             make_inst(96, 'MOV', 'MOV R8, 7', writes=frozenset({'R8'})),
                             replace(make_inst(112, 'BRA', flow='branch'), target=64)])
                op = TmaKernelAnalysis.build(sorted(rows, key=lambda row: row.pc)).ops[64]
                self.assertEqual(op.logical_bytes, expected)
                self.assertEqual(op.byte_source, 'static_expect_tx' if expected is not None else 'unknown')

    def test_guarded_constant_copies_and_redefinitions(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        for copy_guard, changed_reg, expected in (
            ('!P5', 'P0', 8192), (None, 'P0', 8192), ('P5', 'P0', None), ('!P5', 'P5', None),
        ):
            with self.subTest(copy_guard=copy_guard, changed_reg=changed_reg):
                rows = [make_inst(0, 'IMAD.MOV.U32', 'IMAD.MOV.U32 R3, RZ, RZ, 0x2000',
                                  predicate='!P5', writes=frozenset({'R3'})),
                        make_inst(16, 'MOV', 'MOV R4, R3', predicate=copy_guard, writes=frozenset({'R4'})),
                        make_inst(32, 'MOV', 'MOV R4, R4', writes=frozenset({'R4'})),
                        make_inst(48, 'ISETP.NE.AND', writes=frozenset({changed_reg})),
                        make_inst(64, arrive, f'{arrive} RZ, [R12], R4', predicate='!P5')]
                self.assertEqual(TmaKernelAnalysis.build(rows).ops[64].logical_bytes, expected)

        rows = [make_inst(0, 'MOV', 'MOV R8, 64', predicate='P5', writes=frozenset({'R8'})),
                make_inst(16, 'MOV', 'MOV R8, 32', predicate='!P5', writes=frozenset({'R8'})),
                make_inst(32, arrive, f'{arrive} RZ, [R12], R8', predicate='P5'),
                make_inst(48, arrive, f'{arrive} RZ, [R12], R8', predicate='!P5')]
        ops = TmaKernelAnalysis.build(rows).ops
        self.assertEqual((ops[32].logical_bytes, ops[48].logical_bytes), (None, 32))

        for zero in ('RZ', 'URZ'):
            with self.subTest(zero=zero):
                rows = [make_inst(0, 'UMOV', f'UMOV UR4, {zero}', writes=frozenset({'UR4'})),
                        make_inst(16, 'MOV', 'MOV R3, UR4', writes=frozenset({'R3'})),
                        make_inst(32, arrive, f'{arrive} RZ, [R12], R3')]
                self.assertEqual(TmaKernelAnalysis.build(rows).ops[32].byte_source, 'static_zero')

    def test_loop_carried_constants_and_entry_predecessor(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        use = make_inst(16, arrive, f'{arrive} RZ, [R12], R8')
        define = make_inst(0, 'MOV', 'MOV R8, 0xc400', writes=frozenset({'R8'}))
        repeat = replace(make_inst(48, 'BRA', flow='branch', predicate='P0'), target=16)
        for action, expected in ((make_inst(32, 'NANOSLEEP'), 50176),
                                 (make_inst(32, 'MOV', 'MOV R8, 1', writes=frozenset({'R8'})), None)):
            with self.subTest(action=action.opcode):
                self.assertEqual(TmaKernelAnalysis.build([define, use, action, repeat]).ops[16].logical_bytes, expected)
        rows = [replace(use, pc=0, predicate='P5'), replace(define, pc=16),
                make_inst(32, 'ELECT', 'ELECT P5, URZ, PT', writes=frozenset({'P5'})),
                replace(repeat, target=0)]
        op = TmaKernelAnalysis.build(rows).ops[0]
        self.assertEqual((op.logical_bytes, op.guard_status), (None, 'predicated_unknown'))

    def test_first_completion_tma_path_counts(self) -> None:
        # Observe [0, 64); both 16 and 48 issue loads. The cold block starts at 80.
        rows = [make_inst(pc, 'UTMALDG.4D' if pc in (16, 48) else 'NOP') for pc in range(0, 112, 16)]
        straight = {row.pc: {row.pc + 16} for row in rows[:-1]}
        straight[96] = set()
        for case, edges, expected in (
            ('cold retry rejoins hot path', {32: {80, 48}, 80: {80, 48}}, (True, True)),
            ('bypass first load', {0: {16, 32}}, (False, True)),
            ('load in multi-node cycle', {32: {16, 48}}, (False, True)),
            ('load in self-loop', {48: {48, 64}}, (True, False)),
            ('mandatory loads outside cycle', {32: {32, 48}}, (True, True)),
            ('dead-end cycle', {0: {16, 80}, 80: {80}}, (True, True)),
            ('backedge after end', {64: {16}}, (True, True)),
            ('start may re-enter', {32: {0, 48}}, (False, False)),
            ('end unreachable', {48: {80}, 80: {80}}, (False, False)),
            ('unreachable operation', {0: {32}}, (True,)),
        ):
            with self.subTest(case=case):
                analysis = TmaKernelAnalysis.build(rows, successors={**straight, **edges})
                span = profile_sm90_span('load', rows, 0, 64, tma_analysis=analysis)
                self.assertEqual(tuple(op.path_required for op in span.tma_ops), expected)
        self.assertFalse(profile_sm90_span('empty', rows, 16, 16).tma_ops)

    def test_virtual_end_requires_genuine_fallthrough(self) -> None:
        load = make_inst(0, 'UTMALDG.4D')
        for final, reaches_end in (
            (make_inst(16, 'NOP'), True), (make_inst(16, 'EXIT', predicate='P0', flow='exit'), True),
            (make_inst(16, 'EXIT', flow='exit'), False),
            (replace(make_inst(16, 'BRA', flow='branch'), target=16), False),
        ):
            with self.subTest(final=final):
                op, = profile_sm90_span('load', [load, final], 0, 32).tma_ops
                self.assertEqual(op.path_required, reaches_end)
        self.assertFalse(profile_sm90_span('past_missing_end', [load], 0, 32).tma_ops[0].path_required)

    def test_guarded_byte_budget_survives_out_of_line_retry(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        rows = [make_inst(0, 'S2R', 'S2R R2, SR_LANEID', writes=frozenset({'R2'})),
                make_inst(16, 'ISETP.NE.AND', 'ISETP.NE.AND P5, PT, R2, RZ, PT', writes=frozenset({'P5'})),
                make_inst(32, 'MOV', 'MOV R3, 0x2000', predicate='!P5', writes=frozenset({'R3'})),
                make_inst(48, arrive, f'{arrive} RZ, [R12], R3', predicate='!P5'),
                make_inst(64, 'SYNCS.PHASECHK.TRANS64.TRYWAIT', writes=frozenset({'P0'})),
                replace(make_inst(80, 'BRA', flow='branch', predicate='!P0'), target=128),
                make_inst(96, arrive, f'{arrive} RZ, [R12], R3', predicate='!P5'),
                make_inst(112, 'EXIT', flow='exit'),
                make_inst(128, 'NANOSLEEP'),
                make_inst(144, 'SYNCS.PHASECHK.TRANS64.TRYWAIT', writes=frozenset({'P0'})),
                replace(make_inst(160, 'BRA', flow='branch', predicate='!P0'), target=128),
                replace(make_inst(176, 'BRA', flow='branch'), target=96)]
        profile = profile_sm90_span('producer', rows, 48, 112)
        self.assertEqual([(op.pc, op.logical_bytes, op.guard_status, op.path_required) for op in profile.tma_ops],
                         [(48, 8192, 'tid_single_lane', True), (96, 8192, 'tid_single_lane', True)])
        self.assertEqual(profile.observed_memory_bytes['smem'], 16384)

    def test_cyclic_gap_bills_only_exactly_once_tma_bytes(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        rows = [make_inst(0, 'MOV', 'MOV R8, 0xc400', writes=frozenset({'R8'})),
                make_inst(16, arrive, f'{arrive} RZ, [R12], R8'),
                replace(make_inst(32, 'BRA', flow='branch', predicate='P0'), target=16),
                make_inst(48, arrive, f'{arrive} RZ, [R12], R8'),
                make_inst(64, 'UTMALDG.4D'), make_inst(80, 'EXIT', flow='exit')]
        analysis = TmaKernelAnalysis.build(rows, {64: 50176})
        gaps = profile_site_transitions(rows, [], tma_analysis=analysis)
        gap = gaps['entry:exit']
        self.assertTrue(gap.has_cycle)
        self.assertEqual([(op.pc, op.path_required) for op in gap.tma_ops], [(16, False), (48, True), (64, True)])
        visit = MeasuredTransition(0, (0, 0, 0), 0, gap.key, 100, 300, 200)
        memory = summarize_launch_tma_memory({}, {}, transitions=[visit], transition_profiles=gaps, bucket_ns=100)
        accounts = {row['pc']: row for row in memory['rows']}
        self.assertEqual((accounts[16]['conditional_hits'], accounts[16]['unknown_hits'], accounts[16]['total_bytes']),
                         (1, 1, 0))
        self.assertEqual(accounts[48]['total_bytes'], 50176)
        self.assertTrue(accounts[64]['supplemental_read'])
        self.assertEqual((memory['known_read_bytes'], memory['known_expect_tx_bytes']), (50176, 50176))
        self.assertEqual(memory['series']['read_bytes_per_bin'], [25088, 25088])

        # Revisiting the same PC through a site starts another observation.
        split = profile_site_transitions(rows, [{'site_id': 1, 'original_pc': 16}], tma_analysis=analysis)
        self.assertTrue(split['1:1'].tma_ops[0].path_required)

    def test_split_credit_nested_ranges_and_store_path(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        instructions = [
            make_inst(0, 'MOV', 'MOV R2, 0x8000', writes=frozenset({'R2'})),
            make_inst(16, arrive, f'{arrive} RZ, [R12], R2'),
            make_inst(32, 'UTMALDG.4D'), make_inst(48, 'UTMALDG.4D'),
            replace(make_inst(64, 'BRA', flow='branch', predicate='P2'), target=96),
            make_inst(80, 'UTMASTG.5D'), make_inst(96, 'NOP'),
        ]
        analysis = TmaKernelAnalysis.build(instructions, {80: 16384})
        profiles = {name: profile_sm90_span(name, instructions, lo, hi, tma_analysis=analysis)
                    for name, lo, hi in (('expect', 16, 32), ('issue', 32, 64), ('loop', 16, 64),
                                         ('store', 80, 96), ('epilogue', 64, 112))}
        self.assertEqual(profiles['expect'].memory_bytes, {'smem': 32768})
        self.assertEqual(profiles['issue'].memory_bytes, {})
        self.assertEqual(profiles['store'].tma_ops[0].byte_source, 'override')
        with self.assertRaisesRegex(ValueError, 'override'):
            TmaKernelAnalysis.build(instructions, {0: 16})
        with self.assertRaisesRegex(ValueError, 'override'):
            TmaKernelAnalysis.build(instructions, {80: -1})
        legacy = profiles['issue'].to_dict()
        del legacy['tma_ops']
        self.assertEqual(SpanWorkProfile.from_dict(legacy).tma_ops, ())

        base = 1_800_000_000_000_000_000
        spans = [MeasuredSpan(0, (0, 0, 0), 0, name, base + lo, base + hi, hi - lo, 0)
                 for name, lo, hi in (('expect', 0, 20), ('issue', 20, 100))]
        store = MeasuredSpan(1, (1, 0, 0), 3, 'store', base + 95, base + 101, 6, 0)
        skipped = replace(store, name='epilogue', warp_in_cta=2)
        for visits in (spans, [*spans, replace(spans[0], name='loop', end_ns=base + 100)]):
            memory = summarize_launch_tma_memory({0: visits, 1: [store, skipped]}, profiles, bucket_ns=100)
            self.assertEqual((memory['known_read_bytes'], memory['known_expect_tx_bytes']), (32768, 32768))
            self.assertEqual(memory['known_write_bytes'], 16384)
            self.assertEqual((memory['unknown_load_issues'], memory['unknown_store_issues']), (2, 1))
            rows = {row['pc']: row for row in memory['rows']}
            self.assertEqual((rows[80]['observed_hits'], rows[80]['conditional_hits'], rows[80]['total_bytes']),
                             (2, 1, 16384))
            self.assertEqual(memory['series']['timestamps_ns'], [base, base + 100])
            self.assertEqual(sum(memory['series']['read_bytes_per_bin']), 32768)
            self.assertEqual(sum(memory['series']['write_bytes_per_bin']), 16384)
            self.assertEqual(memory['series']['write_gb_per_s'][1], memory['series']['write_bytes_per_bin'][1])
        # A corroborating issue size cannot add the same bytes as the barrier a second time.
        mixed = profile_sm90_span('mixed', instructions, 16, 64, tma_bytes_by_pc={32: 16384, 48: 16384})
        self.assertEqual(mixed.memory_bytes, {'smem': 32768})
        self.assertEqual([op.logical_bytes for op in mixed.tma_ops], [32768, 16384, 16384])

        load_sites = [{'site_id': 1, 'phase': 'start', 'name': 'loads', 'original_pc': 32},
                      {'site_id': 2, 'phase': 'end', 'name': 'loads', 'original_pc': 64}]
        issue_only = profile_site_pairs(instructions, load_sites, tma_bytes_by_pc={32: 16384, 48: 16384})['1:2']
        self.assertEqual(issue_only.observed_memory_bytes, {'smem': 32768})
        self.assertFalse(any(op.supplemental_read for op in issue_only.tma_ops))

    def test_site_pair_override_directions_and_read_ownership(self) -> None:
        opcodes = ['UTMALDG.4D', 'UTMASTG.5D', 'UBLKCP.S.G', 'UBLKCP.G.S', 'UTMAREDG.4D', 'UBLKRED.G.S.ADD.F32.RN']
        instructions = [make_inst(16 * i, op) for i, op in enumerate(opcodes)]
        sites = [{'site_id': 1, 'name': 'copies', 'phase': 'start', 'original_pc': 0},
                 {'site_id': 2, 'name': 'copies', 'phase': 'end', 'original_pc': 16 * len(opcodes)}]
        overrides = {row.pc: 16 * (i + 1) for i, row in enumerate(instructions)}
        pairs = profile_site_pairs(instructions, sites, tma_bytes_by_pc=overrides)
        by_name = profile_site_ranges(instructions, sites, tma_bytes_by_pc=overrides)
        self.assertEqual(pairs['1:2'], by_name['copies'])
        self.assertEqual([op.direction for op in pairs['1:2'].tma_ops],
                         ['read', 'write', 'read', 'write', 'write', 'write'])
        visit = MeasuredSpan(7, (0, 0, 0), 0, 'copies', 0, 100, 100, 0, ring_wrapped=True, profile_key='1:2')
        memory = summarize_launch_tma_memory({7: [visit]}, {}, profiles_by_site=pairs)
        self.assertEqual(memory['known_read_bytes'], 64)
        self.assertEqual(memory['known_write_bytes'], 272)
        self.assertEqual(memory['logical_interfaces_gb_per_s']['smem'], {'read': 2.72, 'write': 0.64})
        self.assertIn('ring_wrapped', memory['partial_observation_reasons'])

    def test_common_grid_rounds_after_aggregation(self) -> None:
        base = 10**18
        series = compute_device_memory_series([(base, base + 2, 1, 0)] * 2 + [(base + 1, base + 2, 9000, 0)],
                                               base, base + 2, bucket_ns=1, l2_ref_gb_per_s=7219,
                                               partial_observation=True)
        self.assertEqual(series['read_bytes_per_bin'], [1, 9001])
        self.assertEqual(series['total_gb_per_s'], [1.0, 9001.0])
        self.assertIsNone(series['l2_pct_of_ref'])
        self.assertTrue(series['partial_observation'])

    def test_phase_check_wait_and_async_load(self) -> None:
        probe = make_inst(0, 'SYNCS.PHASECHK.TRANS64.TRYWAIT', writes=frozenset({'P1'}))
        retry = replace(make_inst(16, 'BRA', flow='branch', predicate='!P1'), target=0)
        for rows, label in (([probe], 'mbarrier_check'), ([probe, retry], 'sync_wait:mbarrier'),
                            ([replace(probe, opcode='SYNCS.PHASECHK.TRANS64')], 'sync_wait:mbarrier')):
            p = profile_sm90_span('probe', rows, 0, rows[-1].pc + 16)
            self.assertEqual(p.sync_opcodes, {rows[0].opcode: 1})
            phases = diagnose_phases([MeasuredSpan(0, (0, 0, 0), 0, 'probe', 0, 100, 100, 0)],
                                     {'probe': p}, DEFAULT_SM90_SPEC, 1000)
            self.assertEqual(phases['probe']['diagnosis'], label)
        mixed = profile_sm90_span('mixed', [make_inst(0, 'UTMALDG.4D'), replace(probe, pc=16),
                                              make_inst(32, 'BAR.SYNC')], 0, 48)
        self.assertEqual(mixed.confidence, 'async_unbounded')
        self.assertIsNone(mixed.mbarrier_phase)


class TransitionProfilingTests(unittest.TestCase):
    def test_completed_corridor_facts_and_unresolved_boundaries(self) -> None:
        rows = [make_inst(pc, 'NOP') for pc in range(0, 112, 16)]
        # 16 is dead. From 32 one arm leaves the lexical range and returns via
        # 80, another escapes through 96. 48 can repeat back to the start.
        cfg = {0: {32}, 16: {32}, 32: {48, 80, 96}, 48: {0, 64}, 64: {16}, 80: {64}, 96: set()}
        facts = analyze_span_cfg(rows, cfg, 0, 64)
        self.assertEqual(facts.corridor_pcs, {0, 32, 48, 80})
        self.assertEqual(facts.mandatory_pcs, {0, 32})
        self.assertEqual(facts.branch_count, 2)
        self.assertTrue(facts.cyclic and facts.revisitable_start and facts.has_out_of_line_path and facts.has_escaping_path)
        for graph, start, end in (({}, 0, 64), (cfg, 16, 16), ({**cfg, 80: set()}, 80, 96), (cfg, 8, 64)):
            with self.subTest(start=start, end=end, empty=not graph):
                self.assertFalse(analyze_span_cfg(rows, graph, start, end).resolved)
        straight = analyze_span_cfg(rows[-1:], {96: set()}, 96, 112)
        self.assertEqual(straight.mandatory_pcs, {96})
        self.assertFalse(straight.cyclic or straight.has_escaping_path)

    def test_corridor_service_estimate_and_phase_bounds(self) -> None:
        rows = [make_inst(0, 'FFMA'), make_inst(16, 'BRA', predicate='P0', flow='branch'),
                make_inst(32, 'IADD3'), make_inst(48, 'HGMMA.64x128x16.F32.BF16'),
                make_inst(64, 'LDS', '@!PT LDS RZ, [RZ]', predicate='!PT'),
                make_inst(80, 'EXIT', flow='exit')]
        cfg = {0: {16}, 16: {32, 80}, 32: {48}, 48: {80}, 64: {80}, 80: set()}
        kernel = compile_sm90('test', rows, successors=cfg)
        profile = profile_sm90_span('body', rows, 0, 80, compiled=kernel)
        path = profile.path_work
        assert path is not None
        self.assertEqual(profile.confidence, 'async_unbounded')
        self.assertEqual((path.branch_count, path.optional_pc_count, path.pruned_unreachable_pc_count), (1, 2, 1))
        self.assertEqual((path.mandatory_unit_work, path.optional_unit_work), ({'vec.fma': 1}, {'vec.alu': 1}))
        self.assertEqual((path.optional_collective_work, path.mandatory_collective_work), ({'tensor_core': 262144}, {}))
        self.assertNotIn('lsu', profile.unit_work)
        self.assertEqual(SpanWorkProfile.from_dict(profile.to_dict()), profile)
        visits = [MeasuredSpan(0, (0, 0, 0), w, 'body', 10, 30, 20, 0) for w in range(4)]
        hw = analyze_hardware_trace(visits, {'body': profile}, clock_mhz=1000, launch_window=(10, 30))
        units = cast(dict[str, dict[str, object]], hw['device_unit_pressure'])
        self.assertEqual({u: stats['work_basis'] for u, stats in units.items()},
                         {'vec.fma': 'path_accounted', 'vec.alu': 'path_estimate', 'tensor_core': 'path_estimate'})
        self.assertEqual(hw['launch_elapsed_pressure_status'], 'ok')
        phase = cast(dict[str, dict[str, object]], hw['phases'])['body']
        self.assertEqual((phase['diagnosis'], phase['residual_cycles']), ('path_dependent_estimate', None))
        self.assertNotIn('dependency_witness', phase)
        bounds = cast(dict[str, object], phase['bounds_cycles'])
        self.assertEqual((bounds['critical_path_status'], bounds['critical_path_lat']), ('withheld_path_dependent', None))
        text = '\n'.join(format_hardware_summary(hw))
        for label in ('One-pass work estimate', 'optional PCs=2', 'n/a', 'path_estimate', 'path_accounted'):
            self.assertIn(label, text)

        unresolved = profile_sm90_span('body', rows, 0, 80, compiled=compile_sm90('test', rows, successors={}))
        assert unresolved.path_work is not None
        self.assertEqual(unresolved.path_work.basis, 'lexical_unresolved')
        self.assertIsNone(unresolved.path_work.mandatory_unit_work)
        self.assertIsNone(unresolved.path_work.mandatory_collective_work)
        self.assertEqual(unresolved.unit_work['lsu'], 1)
        self.assertEqual(analyze.diagnose_phases(visits, {'body': unresolved}, DEFAULT_SM90_SPEC, 1000)
                         ['body']['diagnosis'], 'unresolved_cfg_estimate')

    def test_reordered_unique_path_reads_before_load(self) -> None:
        reg = frozenset({'R1'})
        rows = [replace(make_inst(0, 'BRA', flow='branch'), target=48),
                make_inst(16, 'LDS', writes=reg), replace(make_inst(32, 'BRA', flow='branch'), target=80),
                make_inst(48, 'FFMA', reads=reg), replace(make_inst(64, 'BRA', flow='branch'), target=16),
                make_inst(80, 'EXIT', flow='exit')]
        profile = profile_sm90_span('body', rows, 0, 80, compiled=compile_sm90('kernel', rows))
        witness = profile.dependency_witness
        assert witness is not None
        self.assertEqual((witness.endpoint_pc, witness.limiting_edges, profile.critical_path_cycles), (32, (), 5))
        span = MeasuredSpan(0, (0, 0, 0), 0, 'body', 10, 40, 30, 0)
        phase = diagnose_phases([span], {'body': profile}, DEFAULT_SM90_SPEC, 1000)['body']
        self.assertNotEqual(phase['diagnosis'], 'latency_or_ilp_bound')

        # The same jumps put the committed MMA before its wait in execution order.
        mma = 'HGMMA.64x128x16.F32.BF16'
        rows[1] = make_inst(16, 'WARPGROUP.DEPBAR.LE', 'WARPGROUP.DEPBAR.LE gsb0, 0x0')
        rows[3] = make_inst(48, mma, f'{mma} R0, R8, gdesc[UR6], R0, gsb0')
        completed = profile_sm90_span('mma', rows, 0, 80, compiled=compile_sm90('kernel', rows))
        assert completed.dependency_witness is not None
        edge = completed.dependency_witness.limiting_edges[0]
        self.assertEqual((edge.producer_pc, edge.consumer_pc, edge.edge_kind), (48, 16, 'wgmma_wait_group'))

    def test_mbarrier_diagnosis_requires_mandatory_check(self) -> None:
        check = make_inst(16, 'SYNCS.PHASECHK.TRANS64', writes=frozenset({'P1'}))
        end = make_inst(32, 'EXIT', flow='exit')
        bypass = [replace(make_inst(0, 'BRA', predicate='P0', flow='branch'), target=32), check, end]
        retry = [replace(check, pc=0, opcode='SYNCS.PHASECHK.TRANS64.TRYWAIT'),
                 replace(make_inst(16, 'BRA', predicate='!P1', flow='branch'), target=48), end,
                 replace(check, pc=48), replace(make_inst(64, 'BRA', predicate='!P1', flow='branch'), target=48),
                 replace(make_inst(80, 'BRA', flow='branch'), target=32)]
        for rows, expected in ((bypass, 'path_dependent_estimate'), (retry, 'sync_wait:mbarrier')):
            with self.subTest(expected=expected):
                profile = profile_sm90_span('wait', rows, 0, 32, compiled=compile_sm90('kernel', rows))
                visit = MeasuredSpan(0, (0, 0, 0), 0, 'wait', 0, 100, 100, 0)
                phase = diagnose_phases([visit], {'wait': profile}, DEFAULT_SM90_SPEC, 1000)['wait']
                self.assertEqual(phase['diagnosis'], expected)
                self.assertIsNone(phase['residual_cycles'])

    def test_failed_phase_check_edge_must_reach_a_recheck(self) -> None:
        def branch(pc: int, target: int, predicate: str | None = None) -> Instruction:
            return replace(make_inst(pc, 'BRA', predicate=predicate, flow='branch'), target=target)

        check = make_inst(32, 'SYNCS.PHASECHK.TRANS64.TRYWAIT', writes=frozenset({'P1'}))
        # Failure goes backwards in address order but exits immediately. Only P2 loops.
        unrelated = [branch(0, 32), branch(16, 80), check, branch(48, 16, '!P1'),
                     branch(64, 64, 'P2'), make_inst(80, 'EXIT', flow='exit')]
        # Both cold arms join at NANOSLEEP before exiting, without a cycle.
        hot = [replace(check, pc=0), branch(16, 48, '!P1'), make_inst(32, 'EXIT', flow='exit')]
        diamond = [*hot, branch(48, 112, 'P2'), make_inst(64, 'NOP'), make_inst(80, 'NOP'),
                   branch(96, 112), make_inst(112, 'NANOSLEEP'), branch(128, 32)]
        # A real cold cycle still needs the phase result as its retry predicate.
        wrong_predicate = [*hot, replace(check, pc=48), branch(64, 48, '!P2'), branch(80, 32)]
        clobber = [*hot, replace(check, pc=48), make_inst(64, 'ISETP', writes=frozenset({'P1'})),
                   branch(80, 48, '!P1'), branch(96, 32)]
        for label, rows, end_pc in (('unrelated loop', unrelated, 80), ('cold diamond', diamond, 32),
                                    ('wrong predicate', wrong_predicate, 32), ('overwritten result', clobber, 32)):
            with self.subTest(label=label):
                profile = profile_sm90_span('wait', rows, 0, end_pc, compiled=compile_sm90('kernel', rows))
                visit = MeasuredSpan(0, (0, 0, 0), 0, 'wait', 0, 100, 100, 0)
                phase = diagnose_phases([visit], {'wait': profile}, DEFAULT_SM90_SPEC, 1000)['wait']
                self.assertIsNone(profile.mbarrier_phase)
                self.assertEqual(phase['diagnosis'], 'path_dependent_estimate')

        cold_to_hot = [*hot, make_inst(48, 'NANOSLEEP'), branch(64, 0)]
        positive = profile_sm90_span('wait', cold_to_hot, 0, 32, compiled=compile_sm90('kernel', cold_to_hot))
        self.assertEqual(positive.mbarrier_phase, 'sync_wait:mbarrier')

    def test_fa3_predicated_cold_recheck_preserves_only_phase_results(self) -> None:
        # FA3 tma_k_wait. Keep the failed-path recheck between the initial
        # cold TRYWAIT and the retry branch, as in the CUDA 13.1 disassembly.
        start, end, cold = 0xab10, 0xab40, 0xc4e0
        result = frozenset({'P4'})
        check = make_inst(start, 'SYNCS.PHASECHK.TRANS64.TRYWAIT', writes=result)
        retry = replace(make_inst(start + 32, 'BRA', predicate='!P4', flow='branch'), target=cold)
        hot = [check, make_inst(start + 16, 'ISETP.NE.AND', writes=frozenset({'P3'})),
               retry, make_inst(end, 'EXIT', flow='exit')]
        sleep = make_inst(cold + 16, 'NANOSLEEP.SYNCS', predicate='!P4', reads=result)
        recheck = make_inst(cold + 32, 'SYNCS.PHASECHK.TRANS64', predicate='!P4', reads=result, writes=result)
        overwrite = make_inst(0, 'ISETP.NE.AND', writes=result)
        for label, updates, expected in (
            ('FA3', [recheck], 'sync_wait:mbarrier'),
            ('overwrite before recheck', [overwrite, recheck], 'path_dependent_estimate'),
            ('overwrite after recheck', [recheck, overwrite], 'path_dependent_estimate'),
        ):
            with self.subTest(label=label):
                stub = [replace(check, pc=cold), sleep,
                        *(replace(inst, pc=cold + 32 + 16*i) for i, inst in enumerate(updates))]
                branch = replace(retry, pc=stub[-1].pc + 16)
                stub.extend([branch, replace(make_inst(branch.pc + 16, 'BRA', flow='branch'), target=end)])
                rows = hot + stub
                kernel = compile_sm90('kernel', rows)
                # Test the predicate proof independently of the cold-stub opcode allowlist.
                self.assertEqual(phase_result_controls_branch(stub[0], branch, cold, {row.pc for row in stub},
                                                             kernel.by_pc, kernel.successors), label == 'FA3')
                profile = profile_sm90_span('wait', rows, start, end, compiled=kernel)
                visit = MeasuredSpan(0, (0, 0, 0), 0, 'wait', 10, 40, 30, 0)
                phase = diagnose_phases([visit], {'wait': profile}, DEFAULT_SM90_SPEC, 1000)['wait']
                self.assertEqual(phase['diagnosis'], expected)

    def test_out_of_line_unit_qualifies_other_span_without_billing(self) -> None:
        rows = [replace(make_inst(0, 'BRA', flow='branch', predicate='P0'), target=64),
                make_inst(16, 'FFMA'), make_inst(32, 'MUFU.EX2'), make_inst(48, 'EXIT', flow='exit'),
                make_inst(64, 'MUFU.EX2'), replace(make_inst(80, 'BRA', flow='branch'), target=16)]
        kernel = compile_sm90('kernel', rows)
        body = profile_sm90_span('body', rows, 0, 32, compiled=kernel)
        post = profile_sm90_span('post', rows, 32, 48, compiled=kernel)
        assert body.path_work is not None
        self.assertEqual(body.path_work.out_of_line_units, ('sfu',))
        self.assertIn('sfu', body.path_work.description())
        self.assertNotIn('sfu', body.unit_work)
        self.assertEqual(SpanWorkProfile.from_dict(json.loads(json.dumps(body.to_dict()))), body)
        legacy = body.to_dict()
        del cast(dict[str, object], legacy['path_work'])['out_of_line_units']
        old_path = SpanWorkProfile.from_dict(legacy).path_work
        assert old_path is not None
        self.assertEqual(old_path.out_of_line_units, ())
        visits = [MeasuredSpan(0, (0, 0, 0), 0, 'body', 10, 40, 30, 0),
                  MeasuredSpan(0, (0, 0, 0), 0, 'post', 40, 50, 10, 0)]
        hw = analyze_hardware_trace(visits, {'body': body, 'post': post}, clock_mhz=1000, launch_window=(10, 50))
        sfu = cast(dict[str, dict[str, object]], hw['device_unit_pressure'])['sfu']
        expected = DEFAULT_SM90_SPEC.service_cycles('sfu', 1, collective_subcores=DEFAULT_SM90_SPEC.subcore_count)
        self.assertEqual((sfu['work_basis'], sfu['launch_elapsed_pressure']),
                         ('path_estimate', expected / (40 * DEFAULT_SM90_SPEC.core_count)))

    def test_mandatory_work_keeps_tma_guard_and_disabled_issue_rules(self) -> None:
        opcode = 'UTMALDG.4D'
        for guard, expected in ((None, 1), ('P3', 1), ('!P3', 0)):
            rows = [make_inst(0, 'ELECT', 'ELECT P3, URZ, PT', writes=frozenset({'P3'})),
                    make_inst(16, opcode, opcode, predicate=guard),
                    make_inst(32, 'LDS', '@!PT LDS RZ, [RZ]', predicate='!PT')]
            with self.subTest(guard=guard):
                p = profile_sm90_span('load', rows, 16, 48)
                assert p.path_work and p.path_work.mandatory_unit_work is not None
                self.assertEqual(p.path_work.mandatory_unit_work.get('tma', 0), expected)
                self.assertEqual(p.path_work.mandatory_unit_work['lsu'], 1)

    def test_nested_excluded_span_does_not_qualify_outer_work(self) -> None:
        rows = [make_inst(0, 'FFMA'), make_inst(16, 'IADD3')]
        outer = profile_sm90_span('outer', rows, 0, 32)
        inner = replace(profile_sm90_span('inner', rows, 16, 32), path_work=None)
        spans = [MeasuredSpan(0, (0, 0, 0), 0, 'outer', 0, 100, 100, 0),
                 MeasuredSpan(0, (0, 0, 0), 0, 'inner', 5, 90, 85, 0)]
        hw = analyze_hardware_trace(spans, {'outer': outer, 'inner': inner}, clock_mhz=1000,
                                    launch_window=(0, 100))
        units = cast(dict[str, dict[str, object]], hw['device_unit_pressure'])
        self.assertEqual(units['vec.alu']['work_basis'], 'path_accounted')

    def test_mandatory_cyclic_tma_has_path_basis_without_observed_issue(self) -> None:
        rows = [make_inst(0, 'UTMALDG.4D'), make_inst(16, 'BRA', predicate='P0', flow='branch'),
                make_inst(32, 'EXIT', flow='exit')]
        kernel = compile_sm90('copy', rows, successors={0: {16}, 16: {0, 32}, 32: set()})
        profile = profile_sm90_span('copy', rows, 0, 32, compiled=kernel)
        assert profile.path_work is not None
        self.assertTrue(profile.path_work.cyclic)
        self.assertEqual((profile.unit_work['tma'], profile.path_work.optional_unit_work), (1.0, {}))
        self.assertFalse(profile.tma_ops[0].path_required)
        self.assertEqual(profile.observed_unit_work['tma'], 0.0)
        visit = MeasuredSpan(0, (0, 0, 0), 0, 'copy', 100, 120, 20, 0)
        hw = analyze_hardware_trace([visit], {'copy': profile}, clock_mhz=1000, launch_window=(100, 120))
        tma = cast(dict[str, dict[str, object]], hw['device_unit_pressure'])['tma']
        self.assertEqual(hw['launch_elapsed_pressure_status'], 'ok')
        self.assertEqual((tma['work_basis'], tma['launch_elapsed_pressure']), ('path_estimate', 0.0))

    def test_gap_units_and_legacy_path_basis_precedence(self) -> None:
        rows = [make_inst(0, 'FFMA'), make_inst(16, 'IADD3'), make_inst(32, 'MUFU.EX2'),
                make_inst(48, 'EXIT', flow='exit')]
        cfg = {0: {16, 32}, 16: {32}, 32: {32, 48}, 48: set()}
        gaps = profile_site_transitions(rows, [], successors=cfg)
        gap = gaps['entry:exit']
        self.assertEqual(gap.path_estimate_units, ('sfu', 'vec.alu'))
        self.assertEqual(TransitionProfile.from_dict(gap.to_dict()), gap)
        fresh = profile_sm90_span('alu', [make_inst(0, 'IADD3', predicate='P1')], 0, 16)
        assert fresh.path_work is not None
        self.assertEqual(fresh.path_work.mandatory_unit_work, {})
        self.assertEqual(fresh.path_work.work_basis(), 'path_accounted')
        raw = fresh.to_dict()
        del raw['path_work']
        legacy = SpanWorkProfile.from_dict(raw)
        visits = [MeasuredSpan(1, (1, 0, 0), 0, 'alu', 10, 20, 10, 0)]
        transition = MeasuredTransition(0, (0, 0, 0), 0, 'entry:exit', 10, 50, 40)
        for observed, expected in (([], 'unassessed'), ([transition], 'path_estimate')):
            hw = analyze_hardware_trace(visits, {'alu': legacy}, transitions=observed, transition_profiles=gaps,
                                        clock_mhz=1000, launch_window=(10, 50))
            units = cast(dict[str, dict[str, object]], hw['device_unit_pressure'])
            self.assertEqual(units['vec.alu']['work_basis'], expected)
        self.assertEqual(units['vec.fma']['work_basis'], 'path_accounted')
        self.assertEqual(units['sfu']['work_basis'], 'path_estimate')

    def test_cut_cfg_dominators_cycles_and_shared_boundaries(self) -> None:
        # Branch at 16 skips 32. The self-loop at 48 must execute at least once.
        rows = [make_inst(pc, 'IADD3') for pc in range(0, 96, 16)] + [make_inst(96, 'EXIT', flow='exit')]
        cfg = {0: {16}, 16: {32, 48}, 32: {48}, 48: {48, 64}, 64: {80}, 80: {0, 96}, 96: set()}
        sites = [{'site_id': 9, 'original_pc': 0}, {'site_id': 5, 'requested_pc': 32, 'original_pc': 64},
                 {'site_id': 2, 'original_pc': 64, 'phase': 'sync'}]
        regions = {key: (pcs, optional, cyclic)
                   for key, pcs, optional, cyclic in direct_transition_regions(rows, sites, cfg)}
        self.assertEqual(regions, {
            'entry:9': ((), 0, False), '9:5': ((0, 16, 48), 1, True), '5:2': ((), 0, False),
            '2:9': ((64, 80), 0, False), '2:exit': ((64, 80), 0, False),
        })
        backedge = {**cfg, 80: {64, 96}}
        profiles = profile_site_transitions(rows, sites, successors=backedge)
        self.assertEqual(profiles['2:5'].mandatory_instruction_count, 2)
        self.assertNotIn('2:2', profiles)
        single = profile_site_transitions(rows, sites[:2], successors=backedge)
        self.assertEqual(single['5:5'].unit_work, {'vec.alu': 2.0})

    def test_exit_alternatives_keep_optional_only_edges(self) -> None:
        rows = [make_inst(0, 'EXIT', predicate='P1', flow='exit'), make_inst(16, 'FADD'),
                make_inst(32, 'EXIT', flow='exit')]
        cfg = {0: {16}, 16: {32}, 32: set()}
        self.assertEqual(list(direct_transition_regions(rows, [], cfg)), [('entry:exit', (), 2, False)])
        profiles = profile_site_transitions(rows, [{'site_id': 1, 'original_pc': 16}], successors=cfg)
        self.assertEqual(profiles['entry:1'].mandatory_instruction_count, 1)  # the predicated EXIT fell through
        self.assertEqual(profiles['entry:exit'].mandatory_instruction_count, 0)
        self.assertEqual(profiles['1:exit'].unit_work, {'vec.fma': 1.0})

    def capture(
        self, ids: list[int], *, capacity: int = 16, ring: bool = False, exit_ns: int = 1500,
    ) -> tuple[bytes, dict[str, object]]:
        site_defs = [('A', 'start'), ('A', 'end'), ('B', 'push'), ('B', 'pop'),
                     ('p', 'point'), ('clock', 'sync'), ('C', 'start'), ('C', 'end')]
        sites = [{'site_id': i, 'name': name, 'phase': phase} for i, (name, phase) in enumerate(site_defs, 1)]
        slab = 32 + 8 * capacity
        raw = bytearray(slab)
        struct.pack_into('<QIIQII', raw, 0, 1000, 1000, 5, exit_ns, 1500, 32)
        slot = 0
        for i, sid in enumerate(ids, 1):
            clock = 1000 + 10 * i
            struct.pack_into('<II', raw, 32 + slot * 8, (clock << 6) | sid, clock if sid == 6 else 0)
            slot += 1
            if sid == 6:
                struct.pack_into('<II', raw, 32 + slot * 8, clock, 0)
                slot += 1
            else:
                continue
        keys = ['entry:5', '5:6', '6:1', '2:5', '5:exit', 'entry:exit', 'entry:1', '4:exit', '2:exit']
        return bytes(raw), {
            'kernel': 'k', 'sites': sites, 'arch': 90, 'warp_header_bytes': 32, 'warp_record_bytes': 8,
            'capacity_per_warp': capacity, 'warp_slab_bytes': slab, 'overflow_mode': 'ring' if ring else 'stop',
            'transition_profiles': {k: TransitionProfile(k, 1, 0, False, {'vec.alu': 1}, {}, {}, (), ()).to_dict()
                                    for k in keys},
        }

    def test_decode_open_instances_sync_and_invalid_warps(self) -> None:
        for ids, expected, skip, cap, ring, exit_ns in (
            ([5, 6, 1, 1, 3, 5, 2, 4, 2, 5], ['entry:5', '5:6', '6:1', '2:5', '5:exit'], None, 16, False, 1500),
            ([1, 7, 2, 3, 8, 4], ['entry:1', '4:exit'], None, 16, False, 1500),
            ([], ['entry:exit'], None, 16, False, 1500), ([], [], 'missing_or_inverted_exit', 16, False, 999),
            ([5, 5], [], 'overflow', 2, False, 1500), ([5, 5], [], 'wrapped', 2, True, 1500),
            ([5, 1], [], 'unmatched', 16, False, 1500), ([2], [], 'unmatched', 16, False, 1500),
            ([5], ['entry:5'], 'missing_or_inverted_exit', 16, False, 0),
        ):
            with self.subTest(ids=ids, capacity=cap, ring=ring, exit_ns=exit_ns):
                raw, report = self.capture(ids, capacity=cap, ring=ring, exit_ns=exit_ns)
                scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1), sm_clock_mhz=1000)
                warp, = scan.warps(include_events=True, include_transitions=True)
                self.assertEqual([g.key for g in warp.transitions], expected)
                self.assertEqual(warp.transition_skip, skip)
                self.assertTrue(all(g.cycles >= 0 and g.start_ns <= g.end_ns for g in warp.transitions))
                ordinary, = scan.warps(include_events=True)
                self.assertEqual((warp.ranges, warp.events, warp.event_count),
                                 (ordinary.ranges, ordinary.events, ordinary.event_count))
                del report['transition_profiles']
                legacy = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
                self.assertFalse(next(legacy.warps(include_transitions=True)).transitions)
                old = collect_trace(legacy, include_hw=True)
                self.assertNotIn('transition_coverage', cast(dict[str, object], old['hardware_analysis']))
                empty = StandaloneScan(raw, dict(report, transition_profiles={}), (1, 1, 1), (32, 1, 1))
                self.assertEqual(collect_trace(empty, include_hw=True), old)

    def test_transition_cursor_snaps_both_ends_without_moving_user_range(self) -> None:
        slab, report = self.capture([])
        report['span_profiles'] = {'A': profile_sm90_span('A', [make_inst(0, 'FFMA')], 0, 16).to_dict()}
        raw = bytearray(2 * len(slab))
        # Same-SM headers yield a shared fit. The second warp's first and last
        # event interpolate 21 ns before entry and 22 ns after exit, respectively.
        struct.pack_into('<QIIQII', raw, 0, 992, 1080, 0, 2048, 3000, 32)
        struct.pack_into('<QIIQII', raw, len(slab), 1024, 1040, 0, 2048, 3080, 48)
        struct.pack_into('<IIII', raw, len(slab) + 32, (1100 << 6) | 1, 0, (3040 << 6) | 2, 0)
        scan = StandaloneScan(raw, report, (2, 1, 1), (32, 1, 1))
        _, warp = scan.warps(include_transitions=True, include_events=True)
        self.assertIsNone(warp.transition_skip)
        self.assertEqual((warp.entry, warp.exit), (1024, 2048))
        self.assertEqual([event.timestamp for event in warp.events], [1003, 2070])
        self.assertEqual(warp.ranges, [Interval('A', 1003, 2070, 1940, 0, 1, 2)])
        self.assertEqual([(gap.key, gap.start_ns, gap.end_ns, gap.cycles) for gap in warp.transitions],
                         [('entry:1', 1024, 1024, 60), ('2:exit', 2048, 2048, 40)])
        hardware = cast(dict[str, object], collect_trace(scan, include_hw=True)['hardware_analysis'])
        self.assertEqual(hardware['launch_elapsed_pressure_status'], 'ok')

    def test_transition_exit_tick_requires_forward_clocks_and_interpolation(self) -> None:
        # Hold the SM fit fixed while varying the same warp's boundary evidence.
        wrap = 1 << 32
        entry_clock, event_clock = wrap - 1016, wrap - 16
        for exit_clock, end_ns, sync, skip in (
            (24, 2016, False, None),  # CLOCKLO wraps during the 40-cycle exit gap.
            (event_clock - 1, 2016, False, 'missing_or_inverted_exit'),
            ((entry_clock + wrap // 2) % wrap, 2016, False, 'missing_or_inverted_exit'),
            (24, 2015, False, 'missing_or_inverted_exit'),  # 33 ns overshoot.
            (24, 2016, True, 'missing_or_inverted_exit'),  # Raw sync timestamp.
        ):
            with self.subTest(exit_clock=exit_clock, end_ns=end_ns, sync=sync):
                slab, report = self.capture([])
                raw = bytearray(slab)
                struct.pack_into('<QIIQII', raw, 0, 1024, entry_clock, 0, end_ns, exit_clock, 48 if sync else 40)
                site_id = 6 if sync else 5
                struct.pack_into('<IIII', raw, 32, ((event_clock << 6) & 0xffffffff) | site_id,
                                 2048 if sync else 0, event_clock if sync else 0, 0)
                scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
                scan.calibrators[0] = AnchorCalibrator([ClockAnchor(entry_clock, 1048)],
                                                       fallback_ns_per_cycle=1.0)
                warp, = scan.warps(include_transitions=True)
                self.assertEqual(warp.transition_skip, skip)
                gaps = [(gap.start_ns, gap.end_ns, gap.cycles) for gap in warp.transitions]
                expected = [(1024, 2016, 1000), (2016, 2016, 40)] if skip is None else [(1024, 2048, 1000)]
                self.assertEqual(gaps, expected)

    def test_deferred_collectives_and_launch_read_basis(self) -> None:
        arrive = 'SYNCS.ARRIVE.TRANS64'
        insts = [make_inst(0, 'UMOV', 'UMOV UR6, 32768', writes=frozenset({'UR6'})),
                 make_inst(16, 'MOV', 'MOV R3, UR6', writes=frozenset({'R3'})),
                 make_inst(32, arrive, f'{arrive} RZ, [R2], R3'),
                 make_inst(48, 'HGMMA.64x128x16.F32.BF16'), make_inst(64, 'FFMA', predicate='P0'),
                 make_inst(80, 'LDS'), make_inst(96, 'UTMALDG.4D'), make_inst(112, 'EXIT', flow='exit')]
        sites = [{'site_id': 1, 'phase': 'start', 'name': 'loads', 'original_pc': 96},
                 {'site_id': 2, 'phase': 'end', 'name': 'loads', 'original_pc': 112}]
        static = TmaKernelAnalysis.build(insts, {96: 32768})
        gaps = profile_site_transitions(insts, sites, tma_analysis=static)
        gap = gaps['entry:1']
        self.assertEqual(TransitionProfile.from_dict(gap.to_dict()), gap)
        self.assertEqual(gap.collective_pcs, (48,))
        self.assertEqual(gap.memory_bytes, {'smem': 128})
        self.assertEqual(gap.predicated_unit_work, {'vec.fma': 1})
        load = profile_site_pairs(insts, sites, tma_analysis=static)['1:2']
        self.assertFalse(load.tma_ops[0].supplemental_read)  # Promoted by the old issue-only plan.
        spans = [MeasuredSpan(5, (0, 0, 0), 0, 'loads', 200, 300, 100, 0)]
        # Two different gaps cross the same WGMMA. Neither submits a FIFO job.
        gaps['7:1'] = replace(gap, key='7:1', tma_ops=())
        visits = [MeasuredTransition(5, (0, 0, 0), w, key, 100, 200, 100)
                  for w, key in enumerate(('entry:1', '7:1', 'missing'))]
        hw = analyze_hardware_trace(spans, {'loads': load}, clock_mhz=1000, transitions=visits,
                                    transition_profiles=gaps, skipped_warps={'overflow': 1})
        coverage = cast(dict[str, object], hw['transition_coverage'])
        self.assertEqual((coverage['observed_visits'], coverage['unattributed_visits']), (3, 1))
        self.assertEqual((coverage['deferred_collective_pcs'], coverage['deferred_collective_visits']), ([48], 2))
        self.assertEqual(coverage['skipped_warps'], {'overflow': 1})
        breakdown = cast(dict[str, dict[str, float]], coverage['work_breakdown'])
        self.assertEqual(breakdown['vec.fma'], {'user_work': 0.0, 'gap_mandatory_work': 0.0, 'gap_predicated_work': 2.0})
        self.assertEqual(breakdown['tma']['user_work'], 1.0)
        rep = cast(dict[str, object], hw['representative_sm'])
        self.assertEqual(rep['window_ns'], 200)
        units = cast(dict[str, dict[str, object]], rep['units'])
        self.assertNotIn('tensor_core', units)
        self.assertEqual(units['vec.fma']['total_work'], 2)
        self.assertEqual(set(cast(dict[str, object], hw['phases'])), {'loads'})
        memory = cast(DeviceMemorySummary, hw['device_memory'])
        self.assertEqual(memory['known_read_bytes'], 32768)
        self.assertEqual(sum(memory['series']['read_bytes_per_bin']), 32768)
        self.assertEqual(cast(dict[str, dict[str, float]], rep['memory_tiers'])['smem']['static_bytes'], 32768 + 256)
        series = compute_sm_pressure_series(5, spans, {'loads': load}, DEFAULT_SM90_SPEC, clock_mhz=1000,
                                            transitions=visits, transition_profiles=gaps, bucket_ns=100)
        self.assertEqual(series.timestamps_ns, (100, 200))
        self.assertEqual(series.subcore_avg_pct['vec.alu'], (1, 0))
        self.assertIn('Inter-Span CFG Gaps', '\n'.join(format_hardware_summary(hw)))
        # A budget in the static graph alone cannot suppress an observed issue override.
        issue_only = summarize_launch_tma_memory({5: spans}, {'loads': load}, transition_profiles=gaps)
        self.assertEqual((issue_only['known_expect_tx_bytes'], issue_only['known_read_bytes']), (0, 32768))

    def test_cluster_capture_cli_json_and_perfetto(self) -> None:
        raw, report = self.capture([1, 2])
        # A complete two-CTA capture; both declare 50,176 B. Sparse sites see no issue PC.
        raw = raw + raw
        budget = profile_sm90_span('A', [make_inst(0, 'MOV', 'MOV R8, 0xc400', writes=frozenset({'R8'})),
                                  make_inst(16, 'SYNCS.ARRIVE.TRANS64', 'SYNCS.ARRIVE.TRANS64 RZ, [R12], R8')],
                                  16, 32)
        report['span_profiles_by_site'] = {'1:2': budget.to_dict()}
        report['tma_read_summary'] = dict(unicast=True, multicast_masks=[3], unresolved_multicast=False,
                                          cluster_opcodes=True, budget_pcs=[16])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'trace.bin').write_bytes(raw)
            (root / 'launch.json').write_text(json.dumps(dict(grid=[2, 1, 1], block=[32, 1, 1], cluster=[2, 1, 1])))
            (root / 'patched.json').write_text(json.dumps(report))
            output = root / 'result.json'
            pftrace = root / 'memory.pftrace'
            cmd = [sys.executable, '-m', 'aiket', 'decode', str(root), '--cluster', '2', '1', '1',
                   '--json', str(output), '--hw-view', '--pftrace', str(pftrace)]
            cli = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
            decoded = json.loads(output.read_text())
            self.assertEqual((decoded['cluster_source'], decoded['cluster']), ('override', [2, 1, 1]))
            hw = decoded['hardware_analysis']
            memory = hw['device_memory']
            self.assertEqual((memory['known_read_bytes'], memory['source_read_min_bytes'], memory['source_read_max_bytes']),
                             (100352, 50176, 100352))
            self.assertEqual(hw['cluster_analysis']['complete_clusters'], 1)
            self.assertIn('TMA source payload estimate 0.050–0.100 MB', cli)
            self.assertNotIn('logical demand', cli)
            self.assertIn(b'Device TMA destination fill (GB/s)', pftrace.read_bytes())
            self.assertNotIn(b'Device L2 Logical Read', pftrace.read_bytes())
            display = subprocess.run([sys.executable, '-m', 'aiket', 'show', str(root), '--hw',
                                      '--cluster', '2', '1', '1'], check=True, capture_output=True, text=True).stdout
            self.assertIn('TMA source payload estimate 0.050–0.100 MB', display)

    def test_gap_only_warp_perfetto_and_cli(self) -> None:
        raw, report = self.capture([])
        key = 'entry:exit'
        gap = TransitionProfile(key, 100, 2, True, {'vec.fma': 100.0}, {}, {},
                                (TmaOpRecord(64, 'store', 'UTMASTG.5D', 1000, 'override', None,
                                             'unconditional', 'write'),), ())
        report['transition_profiles'] = {key: gap.to_dict()}
        scan = StandaloneScan(raw, report, (1, 1, 1), (32, 1, 1))
        decoded = collect_trace(scan, include_hw=True)
        self.assertEqual(decoded['phase_stats'], {})
        hw = cast(dict[str, object], decoded['hardware_analysis'])
        self.assertEqual(hw['phases'], {})
        self.assertEqual(cast(dict[str, object], hw['wg_phase_skew'])['phases'], {})
        memory = cast(DeviceMemorySummary, hw['device_memory'])
        self.assertEqual(memory['write_gb_per_s'], 2.0)
        coverage = cast(dict[str, object], hw['transition_coverage'])
        self.assertEqual((coverage['cyclic_visits'], coverage['optional_branch_visits']), (1, 1))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'gap.pftrace'
            write_pftrace_from_buffer(raw, report, target, grid=(1, 1, 1), block=(32, 1, 1), hw_view=True)
            tracks: dict[int, str] = {}
            samples: dict[str, list[int | float]] = defaultdict(list)
            for packet in parse_wire(target.read_bytes())[1]:
                fields = parse_wire(cast(bytes, packet))
                if 60 in fields:
                    desc = parse_wire(cast(bytes, fields[60][0]))
                    tracks[cast(int, desc[1][0])] = cast(bytes, desc[2][0]).decode()
                elif 11 in fields:
                    event = parse_wire(cast(bytes, fields[11][0]))
                    if event[9][0] != 4:
                        continue
                    else:
                        value = struct.unpack('<d', cast(bytes, event[44][0]))[0] if 44 in event else cast(int, event[30][0])
                        samples[tracks[cast(int, event[11][0])]].append(value)
                else:
                    continue
            self.assertEqual(samples['Device TMA write payload (GB/s)'], memory['series']['write_gb_per_s'] + [0.0])
            self.assertEqual(samples['vec.fma (4-SMSP avg %)'], [5, 5, 0])


class Sm90WorkMapperTests(unittest.TestCase):
    def test_sm90_pipe_attribution(self) -> None:
        cases: tuple[tuple[str | None, tuple[str, ...]], ...] = (
            ('vec.fma', ('VIADD', 'IMAD', 'IMAD.U32', 'IMAD.X', 'IMAD.SHL.U32', 'IMAD.IADD',
                         'IMAD.MOV.U32', 'IDP.4A.U8.U8', 'IDP.4A.S8.S8')),
            ('vec.alu', ('VIADDMNMX', 'MOV', 'CS2R', 'CS2R.32', 'F2FP.BF16.F32.PACK_AB', 'F2FP.F16.F32.PACK_AB',
                         'I2FP.F32.U32', 'I2FP.F32.S32', 'LEA.HI.X')),
            ('sfu', ('MUFU.EX2', 'F2I.TRUNC.NTZ', 'POPC')),
            ('lsu', ('SHFL.BFLY', 'SHFL.IDX', 'SHFL.UP', 'SHFL.DOWN', 'S2R')),
            ('scalar.udp', ('UIADD3',)),
            (None, ('LDC', 'LDCU', 'UMOV', 'R2UR', 'ULDC', 'DADD', 'BRA', 'EXIT')),
        )
        for unit, opcodes in cases:
            for opcode in opcodes:
                with self.subTest(opcode=opcode):
                    effect = classify_sm90_instruction(make_inst(0, opcode), DEFAULT_SM90_SPEC)
                    self.assertEqual(effect.unit, unit)
                    self.assertEqual(effect.work, 1.0 if unit is not None else 0.0)
                    self.assertIsNone(effect.unmodeled_opcode)
                    if opcode == 'MUFU.EX2':
                        self.assertEqual(effect.summary_key, opcode)
                    elif opcode == 'UMOV':
                        self.assertEqual(effect.summary_key, 'UMOV')
                        self.assertTrue(effect.unbilled_data)
                        self.assertEqual(effect.raw_latency, DEFAULT_SM90_SPEC.units['scalar.udp'].latency_cycles)
                    elif unit == 'scalar.udp':
                        self.assertIsNone(effect.summary_key)
                    else:
                        self.assertEqual(effect.summary_key, opcode.partition('.')[0])

    def test_h100_service_weights_in_spans_and_gaps(self) -> None:
        units = dict(DEFAULT_SM90_SPEC.units)
        units.update({k: replace(units[k], latency_cycles=v) for k, v in (('vec.alu', 7.0), ('vec.fma', 5.0))})
        units['tensor_core'] = replace(units['tensor_core'], rate_per_cycle=512.0)
        spec = replace(DEFAULT_SM90_SPEC, units=units)
        cases = (
            ('tensor_core', 6144., 24., 'constant', ('HMMA.16816.F32.BF16', 'HMMA.16816.F32', 'HMMA.16816.F16',
                                                    'HMMA.1688.F32.TF32', 'IMMA.16832.S8.S8')),
            ('tensor_core', 4096., 24., 'constant', ('HMMA.1688.F32.BF16', 'HMMA.1688.F32', 'HMMA.1688.F16')),
            ('tensor_core', 2048., 5., 'unit:vec.fma', ('HFMA2.MMA', 'HFMA2.MMA.BF16_V2')),
            ('vec.fma', 2., 7., 'unit:vec.alu', ('IMAD.WIDE', 'IMAD.WIDE.U32', 'IMAD.X.WIDE')),
            ('vec.fma', 1., 7., 'unit:vec.alu', ('IMAD', 'IMAD.IADD', 'IMAD.WIDEX', 'IDP', 'VIADD')),
            ('vec.fma', 2., 5., 'unit:vec.fma', ('HFMA2', 'HFMA2.BF16_V2', 'HFMA2.FTZ', 'HFMA2.RELU.SAT',
                                                 'HADD2', 'HADD2.BF16_V2', 'HMUL2', 'HMUL2.RELU', 'HMUL2.SAT')),
            ('vec.fma', 1., 5., 'unit:vec.fma', ('FFMA', 'FADD', 'FMUL', 'HFMA2.MMAX')),
            ('lsu', 1., 1., 'constant', ('LDGDEPBAR', 'MEMBAR.ALL.CTA', 'MEMBAR.SC.CTA', 'FENCE.VIEW.ASYNC.S')),
        )
        actions = {'LDGDEPBAR': SyncAction('commit', 'warp'), 'MEMBAR.ALL.CTA': SyncAction('fence', 'cta'),
                   'MEMBAR.SC.CTA': SyncAction('fence', 'cta'), 'FENCE.VIEW.ASYNC.S': SyncAction('fence', None)}
        for unit, work, latency, source, opcodes in cases:
            for opcode in opcodes:
                with self.subTest(opcode=opcode):
                    rows = [make_inst(0, opcode), make_inst(16, 'EXIT', flow='exit')]
                    kernel = compile_sm90('work', rows, spec)
                    op = kernel.by_pc[0]
                    self.assertEqual((op.effect.unit, op.effect.work, op.effect.raw_latency, op.effect.latency_source),
                                     (unit, work, latency, source))
                    self.assertEqual((op.effect.collective_size, op.effect.async_kind, op.effect.memory_transfers,
                                      op.effect.unbilled_data, op.effect.is_sync), (1, None, (), False, opcode in actions))
                    self.assertEqual(op.sync_actions, (actions[opcode],) if opcode in actions else ())
                    span = profile_sm90_span('work', rows, 0, 16, compiled=kernel)
                    gap = profile_site_transitions(rows, [], compiled=kernel)['entry:exit']
                    self.assertEqual((span.unit_work, gap.unit_work), ({unit: work}, {unit: work}))
                    self.assertEqual((span.collective_work, gap.collective_pcs, span.memory_bytes, gap.memory_bytes),
                                     ({}, (), {}, {}))
                    self.assertEqual(list(span.opcode_summary.values()), [1])

    def test_unverified_tensor_and_non_lsu_sync_forms(self) -> None:
        for opcode in ('HMMA.1688.UNKNOWN', 'IMMA', 'IMMA.16832.S32.S8.S8'):
            with self.subTest(opcode=opcode):
                effect = classify_sm90_instruction(make_inst(0, opcode), DEFAULT_SM90_SPEC)
                self.assertEqual((effect.unit, effect.work, effect.unmodeled_opcode), (None, 0., opcode))
        for opcode in ('MEMBAR.ALL.CLUSTER', 'FENCE.OTHER', 'BAR.SYNC', 'DEPBAR.LE',
                       'SYNCS.PHASECHK.TRANS64', 'LDC', 'WARPGROUP.ARRIVE'):
            with self.subTest(opcode=opcode):
                effect = classify_sm90_instruction(make_inst(0, opcode), DEFAULT_SM90_SPEC)
                self.assertEqual((effect.unit, effect.work), (None, 0.))

    def test_disabled_lds_issue_only_span_and_mandatory_gap(self) -> None:
        for opcode, operands, guard, counted in (
            ('LDS', 'RZ, [RZ]', '!PT', True), ('LDS', 'RZ, [RZ]', '!UPT', False),
            ('LDS.64', 'RZ, [RZ]', '!PT', False), ('LDS', 'R0, [RZ]', '!PT', False),
            ('LDS', 'RZ, [R1]', '!PT', False),
        ):
            row = make_inst(0, opcode, f'@{guard} {opcode} {operands}', predicate=guard, stall=6, wait_mask=63)
            rows = [row, make_inst(16, 'EXIT', flow='exit')]
            kernel = compile_sm90('issue', rows)
            with self.subTest(opcode=opcode, operands=operands, guard=guard):
                effect = kernel.by_pc[0].effect
                self.assertEqual((effect.unit, effect.raw_latency, effect.memory_transfers, kernel.by_pc[0].sync_actions),
                                 (None, 0.0, (), ()))
                span = profile_sm90_span('issue', rows, 0, 16, compiled=kernel)
                gap = profile_site_transitions(rows, [], compiled=kernel)['entry:exit']
                expected = {'lsu': 1.0} if counted else {}
                self.assertEqual((span.unit_work, gap.unit_work, gap.predicated_unit_work), (expected, expected, {}))
                self.assertEqual((span.critical_path_cycles, span.dependency_witness, span.opex_stall_sum,
                                  span.sync_opcodes, span.memory_bytes, gap.memory_bytes), (0, None, 0, {}, {}, {}))
                self.assertEqual((span.instruction_count, span.confidence), (int(counted), 'exact_bb' if counted else 'empty'))

    def test_nonmemory_pipe_work_preserves_data_dependencies(self) -> None:
        units = dict(DEFAULT_SM90_SPEC.units)
        units['vec.alu'] = replace(units['vec.alu'], latency_cycles=7.5)
        spec = replace(DEFAULT_SM90_SPEC, units=units)
        result_reg = frozenset({'R7'})
        consumer = make_inst(16, 'IADD3', reads=result_reg)
        for opcode in ('SHFL.BFLY', 'S2R', 'LDC', 'F2I.TRUNC.NTZ', 'POPC'):
            with self.subTest(opcode=opcode):
                producer = make_inst(0, opcode, writes=result_reg)
                effect = classify_sm90_instruction(producer, spec)
                self.assertEqual(effect.collective_size, 1)
                self.assertEqual(effect.memory_transfers, ())
                self.assertIsNone(effect.async_kind)
                profile = profile_sm90_span('dependent', [producer, consumer], 0, 32, spec=spec)
                self.assertEqual(profile.critical_path_cycles, 8.5)
                self.assertEqual(profile.memory_bytes, {})
                self.assertEqual(profile.collective_work, {})
                self.assertEqual(profile.confidence, 'exact_bb')

    def test_predicated_unbilled_data_control_and_unknown(self) -> None:
        for opcode in ('LDC', 'HFMA2.MMA.RN', 'DADD', 'F2F'):
            with self.subTest(opcode=opcode):
                profile = profile_sm90_span('data', [make_inst(0, opcode, predicate='P0')], 0, 16)
                self.assertEqual(profile.predicated_instructions, 1)
                self.assertEqual(profile.confidence, 'predicated')
                self.assertEqual(profile.unit_work, {})
                self.assertEqual(profile.opcode_summary, {opcode: 1})
                self.assertEqual(profile.unmodeled_opcodes, {})

        for opcode, flow, confidence in (('BRA', 'branch', 'cfg_branch'), ('EXIT', 'exit', 'cfg_branch'),
                                         ('NOP', 'fallthrough', 'exact_bb'), ('BAR.SYNC', 'fallthrough', 'exact_bb')):
            with self.subTest(opcode=opcode):
                profile = profile_sm90_span('control', [make_inst(0, opcode, predicate='P0', flow=flow)], 0, 16)
                self.assertEqual(profile.predicated_instructions, 0)
                self.assertEqual(profile.confidence, confidence)
                self.assertEqual(profile.unit_work, {})
                self.assertEqual(profile.sync_opcodes, {'BAR': 1} if opcode == 'BAR.SYNC' else {})

        opcode = 'IMMA.16832.S32.S8.S8'
        profile = profile_sm90_span('unknown', [make_inst(0, opcode, predicate='P0')], 0, 16)
        self.assertEqual(profile.confidence, 'unmodeled_op')
        self.assertEqual(profile.unmodeled_opcodes, {opcode: 1})

    def test_committed_issue_and_predicated_epilogue_with_full_drain(self) -> None:
        opcode = 'HGMMA.64x128x16.F32.BF16'
        mma = f'{opcode} R0, R8, gdesc[UR6], R0'
        issues = [
            make_inst(16 * i, opcode, mma + (', gsb0' if i == 7 else ''), writes=frozenset({'R0'}))
            for i in range(8)
        ]
        issue = profile_sm90_span('qk', issues, 0, 128)
        self.assertEqual(issue.confidence, 'async_unbounded')
        self.assertEqual(issue.collective_completion, {'tensor_core': 'committed'})
        self.assertEqual(issue.collective_work['tensor_core'], 8 * 262144)
        phase = analyze_hardware_trace(
            [MeasuredSpan(0, (0, 0, 0), w, 'qk', 0, 150, 150, 0) for w in range(4)],
            {'qk': issue}, clock_mhz=1000.0,
        )
        diagnosis = cast(dict[str, dict[str, object]], phase['phases'])['qk']
        self.assertEqual(diagnosis['diagnosis'], 'async_in_flight:tensor_core')
        self.assertIn('past end_pc', ' '.join(cast(list[str], diagnosis['notes'])))

        mixed = [
            issues[0],
            make_inst(16, 'MUFU.LG2', '@P1 MUFU.LG2 R2, R3', predicate='P1'),
            make_inst(32, 'MUFU.RCP', '@P2 MUFU.RCP R4, R5', predicate='P2'),
            *(replace(inst, pc=inst.pc + 32) for inst in issues[1:]),
            make_inst(160, 'WARPGROUP.DEPBAR.LE', 'WARPGROUP.DEPBAR.LE gsb0, 0x0'),
        ]
        epilogue = profile_sm90_span('epilogue', mixed, 0, 176)
        self.assertEqual(epilogue.confidence, 'predicated')
        self.assertEqual(epilogue.unit_work['sfu'], 2)
        self.assertEqual(epilogue.collective_work, issue.collective_work)
        self.assertEqual(SpanWorkProfile.from_dict(epilogue.to_dict()).collective_completion, {'tensor_core': 'drained'})
        # wait_group 0 cannot drain an open group, even when its register effects are empty.
        open_group = profile_sm90_span('uncommitted', [make_inst(0, opcode, mma), mixed[-1]], 0, 176)
        self.assertEqual(open_group.confidence, 'async_unbounded')
        self.assertEqual(open_group.collective_completion, {})

    def test_lds_dependency_witness_exposed_and_hidden(self) -> None:
        loaded = frozenset({'R1'})
        accumulator = frozenset({'R2'})
        load = make_inst(0, 'LDS', writes=loaded, wb=1)
        consumer = make_inst(16, 'IADD3', reads=loaded, wait_mask=2)
        profile = profile_sm90_span('load', [load, consumer], 0, 32)
        witness = profile.dependency_witness
        assert witness is not None
        self.assertEqual((witness.dominant_material_kind, witness.variable_proxy_cycles), ('variable_proxy', 23))
        self.assertEqual((witness.total_cycles, witness.fixed_cycles, witness.unmodeled_cycles), (24, 1, 0))
        self.assertEqual((witness.path_edge_count, witness.ambiguous_ties, witness.endpoint_pc), (1, False, 16))
        edge, = witness.limiting_edges
        self.assertEqual((edge.producer_opcode, edge.consumer_opcode, edge.latency_source, edge.edge_kind),
                         ('LDS', 'IADD3', 'tier:smem', 'scoreboard_wait'))
        self.assertEqual(SpanWorkProfile.from_dict(json.loads(json.dumps(profile.to_dict()))), profile)
        legacy = profile.to_dict()
        del legacy['dependency_witness']
        spans = [MeasuredSpan(0, (0, 0, 0), 0, 'load', 0, 60, 60, 0)]
        current = analyze.diagnose_phases(spans, {'load': profile}, DEFAULT_SM90_SPEC, 1000)['load']
        self.assertEqual(current.pop('dependency_witness'), witness.to_dict())
        restored = SpanWorkProfile.from_dict(legacy)
        self.assertNotIn('dependency_witness', restored.to_dict())
        self.assertEqual(current, analyze.diagnose_phases(spans, {'load': restored}, DEFAULT_SM90_SPEC, 1000)['load'])

        chain = [make_inst(16*i, 'FFMA', reads=accumulator, writes=accumulator) for i in range(1, 9)]
        rows = [load, *chain, replace(consumer, pc=144, reads=loaded | accumulator)]
        hidden = profile_sm90_span('hidden', rows, 0, 160).dependency_witness
        assert hidden is not None
        self.assertEqual((hidden.dominant_material_kind, hidden.variable_proxy_cycles, hidden.fixed_cycles),
                         ('modeled_fixed', 0, 34))
        self.assertEqual(hidden.issue_spacing_cycles, 2)  # LDS-to-first-FFMA issue step plus endpoint.
        self.assertEqual([edge.producer_pc for edge in hidden.limiting_edges], [16, 32, 48])

    def test_dependency_witness_sources_and_endpoint_accounting(self) -> None:
        reg = frozenset({'R2'})
        for opcode, source in [('LDGSTS', 'tier:l2'), ('S2R', 'unit:vec.alu'),
                               ('POPC', 'unit:vec.alu'), ('LDC', 'unit:vec.alu')]:
            with self.subTest(opcode=opcode):
                rows = [make_inst(0, opcode, writes=reg), make_inst(16, 'IADD3', reads=reg)]
                profile = profile_sm90_span('dependent', rows, 0, 32)
                witness = profile.dependency_witness
                assert witness is not None
                self.assertEqual(witness.limiting_edges[0].latency_source, source)
                self.assertEqual(witness.variable_proxy_cycles + 1, profile.critical_path_cycles)

        rows = [make_inst(0, 'IMMA', writes=reg), make_inst(16, 'IADD3', reads=reg)]
        unmodeled = profile_sm90_span('unknown', rows, 0, 32).dependency_witness
        assert unmodeled is not None
        self.assertEqual((unmodeled.fixed_cycles, unmodeled.unmodeled_cycles, unmodeled.total_cycles), (1, 1, 2))
        self.assertEqual((unmodeled.dominant_material_kind, unmodeled.limiting_edges), ('issue_spacing', ()))

    def test_witness_keeps_latency_source_separate_from_execution_pipe(self) -> None:
        units = dict(DEFAULT_SM90_SPEC.units)
        units['vec.alu'] = replace(units['vec.alu'], latency_cycles=7.0)
        spec = replace(DEFAULT_SM90_SPEC, units=units)
        reg = frozenset({'R1'})
        for producer, consumer, source, cycles in [('IMAD', 'IADD3', 'unit:vec.alu', 7.0),
                                                   ('F2FP', 'FFMA', 'unit:vec.fma', 4.0)]:
            with self.subTest(producer=producer):
                rows = [make_inst(0, producer, writes=reg), make_inst(16, consumer, reads=reg)]
                witness = profile_sm90_span('dep', rows, 0, 32, spec=spec).dependency_witness
                assert witness is not None
                edge, = witness.limiting_edges
                self.assertEqual((edge.latency_source, edge.cycles, edge.latency_kind), (source, cycles, 'modeled_fixed'))

    def test_register_readiness_can_outlive_an_intervening_write(self) -> None:
        reg = frozenset({'R1'})
        rows = [make_inst(0, 'LDS', writes=reg), make_inst(16, 'MOV', writes=reg), make_inst(32, 'IADD3', reads=reg)]
        witness = profile_sm90_span('overwrite', rows, 0, 48).dependency_witness
        assert witness is not None
        edge, = witness.limiting_edges
        self.assertEqual((edge.producer_pc, edge.consumer_pc, edge.edge_kind), (0, 32, 'reg_ready'))

    def test_wgmma_service_rate_in_dag_basis(self) -> None:
        spec = DEFAULT_SM90_SPEC
        rows = [make_inst(pc, 'HGMMA.64x128x16.F32.BF16') for pc in (0, 16)]
        profile = profile_sm90_span('mma', rows, 0, 32, spec=spec)
        self.assertEqual(profile.latency_basis['rate:tensor_core_effective'], 4096)
        self.assertEqual(profile.critical_path_cycles, 65)
        units = dict(spec.units)
        units['tensor_core'] = replace(units['tensor_core'], rate_per_cycle=512)
        slower = replace(spec, units=units)
        self.assertEqual(profile_sm90_span('mma', rows, 0, 32, spec=slower).critical_path_cycles, 129)
        phases = {'mma': profile}
        matched = analyze.diagnose_phases([], phases, spec, 1000)['mma']
        self.assertIn('dependency_witness', matched)
        stale = analyze.diagnose_phases([], phases, slower, 1000)['mma']
        self.assertEqual(stale['bounds_cycles']['critical_path_status'], 'stale_machine_mismatch')
        self.assertNotIn('dependency_witness', stale)

        # Core-scoped service has no SMSP multiplier; an absent Tensor Core cannot match either.
        core_units = {**spec.units, 'tensor_core': replace(units['tensor_core'], scope='core', rate_per_cycle=4096)}
        same_capacity = replace(spec, units=core_units)
        self.assertEqual(profile_sm90_span('mma', rows, 0, 32, spec=same_capacity).latency_basis, profile.latency_basis)
        self.assertIn('dependency_witness', analyze.diagnose_phases([], phases, same_capacity, 1000)['mma'])
        missing = replace(spec, units={k: v for k, v in units.items() if k != 'tensor_core'})
        self.assertNotIn('dependency_witness', analyze.diagnose_phases([], phases, missing, 1000)['mma'])

        # Legacy DAGs did not record service capacity and retain their latency-only comparison.
        legacy = replace(profile, latency_basis=spec.latency_signature(), dependency_witness=None)
        entry = analyze.diagnose_phases([], {'mma': legacy}, slower, 1000)['mma']
        self.assertEqual(entry['bounds_cycles']['critical_path_status'], 'matched')

    def test_dependency_witness_distinct_tied_producers(self) -> None:
        # LDS at 0 and MUFU at 6 both release at cycle 23; tie on both the register and the barrier.
        rows = [make_inst(0, 'LDS', writes=frozenset({'R1'}), wb=1)]
        rows.extend(make_inst(16*i, 'NOP') for i in range(1, 6))
        rows.extend([make_inst(96, 'MUFU.EX2', writes=frozenset({'R1'}), wb=1),
                     make_inst(112, 'IADD3', reads=frozenset({'R1'}), wait_mask=2)])
        witness = profile_sm90_span('tie', rows, 0, 128).dependency_witness
        assert witness is not None
        edge, = witness.limiting_edges
        self.assertTrue(witness.ambiguous_ties)
        self.assertEqual((edge.producer_pc, edge.edge_kind, edge.tied_alternatives), (0, 'scoreboard_wait', 1))

    def test_async_copy_group_completion_is_scoped_and_ordered(self) -> None:
        copy = 'LDGSTS.E.BYPASS.128 [R0], desc[UR2][R4.64]'
        commit = 'LDGDEPBAR'
        drain = 'DEPBAR.LE SB0, 0x0'
        mma = 'HGMMA.64x128x16.F32.BF16 R0, gdesc[UR4], gdesc[UR6], R0'
        tensor_drain = 'WARPGROUP.DEPBAR.LE gsb0, 0x0'
        for instructions, pending in (
            ([copy, commit], True), ([copy, commit, 'DEPBAR.LE SB0, 0x2'], True),
            ([copy, commit, drain], False), ([copy, commit, copy, drain], True),
            ([copy, commit, '@P0 ' + drain], True), ([copy, '@P0 ' + commit, drain], True),
            ([copy, commit, 'DEPBAR.LE SB1, 0x0'], True), ([copy, commit, 'BAR.SYNC 0'], True),
            ([copy, commit, tensor_drain], True), ([mma, commit, tensor_drain], True),
            ([mma + ', gsb0', copy, commit, drain], True),
            ([mma + ', gsb0', copy, commit, drain, tensor_drain], False),
        ):
            with self.subTest(instructions=instructions):
                rows = [make_inst(16*i, text.removeprefix('@P0 ').split()[0], text,
                                  predicate='P0' if text.startswith('@P0 ') else None)
                        for i, text in enumerate(instructions)]
                profile = profile_sm90_span('groups', rows, 0, 16*len(rows))
                self.assertEqual(profile.confidence == 'async_unbounded', pending)

    def test_copy_drain_confidence_with_bypass(self) -> None:
        for guard, confidence in (('P0', 'async_unbounded'), ('!PT', 'exact_bb')):
            with self.subTest(guard=guard):
                rows = [make_inst(0, 'LDGSTS.E.BYPASS.128', 'LDGSTS.E.BYPASS.128 [R0], desc[UR2][R4.64]'),
                        make_inst(16, 'LDGDEPBAR'),
                        replace(make_inst(32, 'BRA', f'@{guard} BRA 0x40', predicate=guard, flow='branch'), target=64),
                        make_inst(48, 'DEPBAR.LE', 'DEPBAR.LE SB0, 0x0'), make_inst(64, 'NOP')]
                self.assertEqual(profile_sm90_span('copy', rows, 0, 64).confidence, confidence)

    def test_disabled_lds_issue_keeps_zero_transfer_and_query_is_unbilled(self) -> None:
        rows = [make_inst(0, 'LDS', '@!PT LDS RZ, [RZ]', predicate='!PT'), make_inst(16, 'NOP')]
        profile = profile_sm90_span('dead load', rows, 0, 32)
        self.assertEqual((profile.unit_work, profile.memory_bytes, profile.predicated_instructions), ({'lsu': 1.0}, {}, 0))
        query = classify_sm90_instruction(make_inst(0, 'QSPC.E.S'), DEFAULT_SM90_SPEC)
        self.assertIsNone(query.unit)
        self.assertTrue(query.unbilled_data)
        self.assertEqual(query.memory_transfers, ())

    def test_pipelined_wgmma_accumulators_and_commit_sentinel(self) -> None:
        # Four back-to-back HGMMAs reusing R0..R3 must pipeline at 64 cyc spacing, NOT serialize at 4*128 cyc!
        acc = frozenset({'R0', 'R1', 'R2', 'R3'})
        insts: list[Instruction] = []
        pc = 0x100
        for i in range(4):
            insts.append(make_inst(
                pc, 'HGMMA.64x128x16.F32.BF16',
                'HGMMA.64x128x16.F32.BF16 R0, gdesc[UR4], gdesc[UR6], R0',
                reads=acc | {'UR4', 'UR6'}, writes=acc, stall=2,
            ))
            pc += 16
        # Disabled commit sentinel commits the open group, followed by DEPBAR wait 0.
        insts.append(make_inst(
            pc, 'HGMMA.64x8x16.F16',
            'HGMMA.64x8x16.F16 RZ, gdesc[URZ], RZ, !UPT, gsb0',
            stall=1,
        ))
        pc += 16
        insts.append(make_inst(pc, 'WARPGROUP.DEPBAR.LE', 'WARPGROUP.DEPBAR.LE gsb0, 0x0', stall=5))
        pc += 16

        prof = profile_sm90_span('qk_wgmma', insts, 0x100, pc)
        self.assertEqual(prof.confidence, 'exact_bb')
        self.assertEqual(prof.collective_size, 4)
        self.assertAlmostEqual(prof.collective_work['tensor_core'], 4.0 * 262144.0)
        spacing = DEFAULT_SM90_SPEC.service_cycles('tensor_core', 262144.0, collective_subcores=4)
        completion = DEFAULT_SM90_SPEC.units['tensor_core'].latency_cycles
        self.assertAlmostEqual(prof.critical_path_cycles, 3 * spacing + completion + 1, places=1)
        witness = prof.dependency_witness
        assert witness is not None
        self.assertEqual((witness.fixed_cycles, witness.variable_proxy_cycles, witness.total_cycles),
                         (3 * spacing + 1, completion, prof.critical_path_cycles))
        self.assertEqual([(edge.edge_kind, edge.latency_kind, edge.cycles) for edge in witness.limiting_edges],
                         [('wgmma_wait_group', 'wgmma_completion_proxy', completion),
                          ('wgmma_pipe', 'wgmma_service', spacing), ('wgmma_pipe', 'wgmma_service', spacing)])

    def test_async_order_tf32_unmodeled_predicated_and_range_name_normalization(self) -> None:
        # BAR.SYNC BEFORE HGMMA does NOT synchronize the trailing HGMMA -> async_unbounded!
        bar_before = [
            make_inst(0x10, 'BAR.SYNC', 'BAR.SYNC 0x0'),
            make_inst(0x20, 'HGMMA.64x128x8.F32.TF32', 'HGMMA.64x128x8.F32.TF32 R0, gdesc[UR4], gdesc[UR6], R0, gsb0'),
        ]
        prof_tf32 = profile_sm90_span('tf32_unwaited', bar_before, 0x10, 0x30)
        self.assertEqual(prof_tf32.confidence, 'async_unbounded')
        # TF32 is 0.5x BF16 peak -> 64x128x8 TF32 = 2*64*128*8*2 = 262,144 BF16-equiv FLOPs (64 cyc).
        self.assertAlmostEqual(prof_tf32.collective_work['tensor_core'], 262144.0)

        # Unmodeled IMMA must NOT silently become exact_bb vec.alu!
        imma_rows = [make_inst(0x10, 'IMMA.16832.S32.S8.S8', 'IMMA.16832.S32.S8.S8 R0, R2, R4, R0')]
        prof_imma = profile_sm90_span('imma_span', imma_rows, 0x10, 0x20)
        self.assertEqual(prof_imma.confidence, 'unmodeled_op')
        self.assertIn('IMMA.16832.S32.S8.S8', prof_imma.unmodeled_opcodes)
        self.assertNotIn('vec.alu', prof_imma.unit_work)

        # Predicated SFU instructions downgrade confidence to 'predicated' so no false below_physical_floor fires.
        pred_rows = [make_inst(0x10 + 16 * i, 'MUFU.EX2', '@P0 MUFU.EX2 R1, R2', predicate='P0') for i in range(16)]
        prof_pred = profile_sm90_span('pred_exp', pred_rows, 0x10, 0x10 + 16 * 16)
        self.assertEqual(prof_pred.confidence, 'predicated')
        self.assertEqual(prof_pred.predicated_instructions, 16)
        diag = analyze_hardware_trace(
            [MeasuredSpan(0, (0, 0, 0), 0, 'pred_exp', 0, 20, 20, 0)],
            {'pred_exp': prof_pred},
            clock_mhz=1000.0,
        )
        self.assertFalse(str(cast(dict[str, dict[str, object]], diag['phases'])['pred_exp']['diagnosis']).startswith(
            'below_physical_floor'
        ))

        # Two TMA issues multiply tma_tile_bytes by 2.
        tma_rows = [
            make_inst(0x10, 'UTMALDG.2D', 'UTMALDG.2D [UR4], [UR6]'),
            make_inst(0x20, 'UTMALDG.2D', 'UTMALDG.2D [UR8], [UR10]'),
            make_inst(0x30, 'SYNCS.PHASECHK.TRANS64', 'SYNCS.PHASECHK.TRANS64 P0, [UR4], R0'),
        ]
        prof_tma = profile_sm90_span('tma_2x', tma_rows, 0x10, 0x40, tma_tile_bytes=1024)
        self.assertEqual(prof_tma.confidence, 'async_unbounded')
        self.assertEqual(prof_tma.memory_bytes['smem'], 2048)
        self.assertNotIn('l2', prof_tma.memory_bytes)

        # Range names 'A start'/'A end' normalize to 'A', and duplicate distinct PC ranges fail closed.
        norm_insts = [make_inst(0x10 * i, 'FFMA', 'FFMA R1, R2, R3, R4') for i in range(1, 6)]
        norm_sites: list[dict[str, object]] = [
            {'name': 'A start', 'phase': 'start', 'original_pc': 0x10},
            {'name': 'A end', 'phase': 'end', 'original_pc': 0x30},
        ]
        norm_profs = profile_site_ranges(norm_insts, norm_sites)
        self.assertIn('A', norm_profs)
        self.assertEqual(norm_profs['A'].confidence, 'exact_bb')

        dup_sites: list[dict[str, object]] = [
            {'name': 'A start', 'phase': 'start', 'original_pc': 0x10},
            {'name': 'A end', 'phase': 'end', 'original_pc': 0x20},
            {'name': 'A start', 'phase': 'start', 'original_pc': 0x30},
            {'name': 'A end', 'phase': 'end', 'original_pc': 0x50},
        ]
        dup_profs = profile_site_ranges(norm_insts, dup_sites)
        self.assertEqual(dup_profs['A'].confidence, 'ambiguous_duplicate_name')


class Fa3SmspAnalyzerAndPftraceTests(unittest.TestCase):
    def _fa3_profiles(self) -> dict[str, SpanWorkProfile]:
        lat_sig = DEFAULT_SM90_SPEC.latency_signature()
        return {
            'tma_kv_load': SpanWorkProfile(
                name='tma_kv_load', start_pc=0x100, end_pc=0x140, confidence='exact_bb',
                instruction_count=6, unit_work={'tma': 2.0, 'scalar.udp': 3.0},
                collective_work={}, collective_size=1, memory_bytes={'l2': 65536, 'smem': 65536},
                critical_path_cycles=12.0, opex_stall_sum=18, sync_opcodes={'SYNCS': 1},
                opcode_summary={'UTMALDG': 2, 'SYNCS': 1}, latency_basis=lat_sig,
            ),
            'qk_pv_wgmma': SpanWorkProfile(
                name='qk_pv_wgmma', start_pc=0x200, end_pc=0x340, confidence='exact_bb',
                instruction_count=20, unit_work={'vec.alu': 2.0},
                collective_work={'tensor_core': 16.0 * 262144.0}, collective_size=4,
                memory_bytes={}, critical_path_cycles=140.0, opex_stall_sum=60,
                sync_opcodes={'WARPGROUP.DEPBAR.LE': 1}, opcode_summary={'HGMMA.64x128x16': 16},
                latency_basis=lat_sig,
            ),
            'softmax_max_early_exp': SpanWorkProfile(
                name='softmax_max_early_exp', start_pc=0x340, end_pc=0x440, confidence='exact_bb',
                instruction_count=30, unit_work={'sfu': 13.0, 'vec.fma': 17.0},
                collective_work={}, collective_size=1, memory_bytes={},
                critical_path_cycles=120.0, opex_stall_sum=160, sync_opcodes={},
                opcode_summary={'MUFU.EX2': 13, 'FFMA': 17}, latency_basis=lat_sig,
            ),
            'pv_wait_exp_rescale': SpanWorkProfile(
                name='pv_wait_exp_rescale', start_pc=0x440, end_pc=0x800, confidence='exact_bb',
                instruction_count=120, unit_work={'sfu': 53.0, 'vec.fma': 64.0},
                collective_work={}, collective_size=1, memory_bytes={},
                critical_path_cycles=210.0, opex_stall_sum=480,
                sync_opcodes={'WARPGROUP.DEPBAR.LE': 1}, opcode_summary={'MUFU.EX2': 53, 'FFMA': 64},
                latency_basis=lat_sig,
            ),
            'final_rescale': SpanWorkProfile(
                name='final_rescale', start_pc=0x800, end_pc=0x900, confidence='exact_bb',
                instruction_count=40, unit_work={'vec.fma': 32.0, 'sfu': 2.0},
                collective_work={}, collective_size=1, memory_bytes={'smem': 1024},
                critical_path_cycles=90.0, opex_stall_sum=120, sync_opcodes={'BAR': 1},
                opcode_summary={'FFMA': 32, 'MUFU.RCP': 2}, latency_basis=lat_sig,
            ),
        }

    def test_gpu_replay_rejects_invalid_clock_before_tensor_fifo(self) -> None:
        profile = profile_sm90_span('mma', [make_inst(0, 'HMMA.16816.F32')], 0, 16)
        span = MeasuredSpan(0, (0, 0, 0), 0, 'mma', 1000, 1100, 100, 0)
        for clock_mhz in (0.0, -1000.0, float('nan'), float('inf')):
            with self.subTest(clock_mhz=clock_mhz):
                with self.assertRaisesRegex(ValueError, 'clock_mhz must be finite and positive'):
                    GpuReplay([span], {'mma': profile}, clock_mhz=clock_mhz)

    def test_launch_elapsed_pressure_uses_all_device_capacity(self) -> None:
        spec = replace(DEFAULT_SM90_SPEC, core_count=2)
        visit = MeasuredSpan(0, (0, 0, 0), 0, 'work', 1000, 1100, 100, 0)
        profile = replace(profile_sm90_span('work', [make_inst(0, 'FFMA')], 0, 16),
                          unit_work={'vec.fma': 400., 'tma': 12.3456})
        for window, filtered, reasons, status in (
            ((1000, 1100), False, (), 'ok'), ((1000, 1100), True, (), 'partial_observation'),
            (None, False, (), 'missing_launch_window'), ((1100, 1100), False, (), 'invalid_launch_window'),
            ((1100, 1000), False, (), 'invalid_launch_window'),
            ((1000, 1100), False, ('overflow',), 'partial_observation'),
        ):
            with self.subTest(window=window, filtered=filtered, reasons=reasons):
                hw = analyze_hardware_trace([visit], {'work': profile}, clock_mhz=1000, spec=spec, launch_window=window,
                                            memory_window=(1000, 1100), cta_filtered=filtered, partial_observation_reasons=reasons)
                units = cast(dict[str, dict[str, float | None]], hw['device_unit_pressure'])
                self.assertEqual(units['vec.fma']['p50_sm_avg_pressure'], 1.0)
                self.assertEqual(hw['launch_elapsed_pressure_status'], status)
                self.assertEqual(hw['launch_elapsed_pressure_reasons'], ['cta_filtered'] if filtered else list(reasons))
                self.assertEqual(units['vec.fma']['launch_elapsed_pressure'], .5 if status == 'ok' else None)
                self.assertEqual(units['tma']['launch_elapsed_pressure'], 12.3456 / 200 if status == 'ok' else None)

    def test_launch_elapsed_includes_gaps_and_counts_each_warpgroup_once(self) -> None:
        rows = [make_inst(0, 'FFMA'), make_inst(16, 'HGMMA.64x128x16.F32.BF16'), make_inst(32, 'EXIT', flow='exit')]
        profile = profile_sm90_span('gemm', rows, 16, 32)
        sites = [{'site_id': 1, 'original_pc': 16}]
        gaps = profile_site_transitions(rows, sites)
        spans = [MeasuredSpan(0, (0, 0, 0), w, 'gemm', 20, 30, 10, 0) for w in range(4)]
        visits = [MeasuredTransition(0, (0, 0, 0), w, 'entry:1', 10, 20, 10) for w in range(4)]
        spec = replace(DEFAULT_SM90_SPEC, core_count=2)
        hw = analyze_hardware_trace(spans, {'gemm': profile}, spec=spec, clock_mhz=1000, launch_window=(10, 30),
                                    transition_profiles=gaps, transitions=visits)
        units = cast(dict[str, dict[str, float]], hw['device_unit_pressure'])
        self.assertEqual(units['vec.fma']['launch_elapsed_pressure'], 4 / (20 * 2 * 4))
        self.assertEqual(units['tensor_core']['launch_elapsed_pressure'], 262144 / (20 * 2 * 4 * 1024))

    def test_decode_launch_window_uses_unfiltered_headers_only(self) -> None:
        profile = profile_sm90_span('work', [make_inst(0, 'FFMA')], 0, 16)
        report = {'kernel': 'work', 'warp_header_bytes': 32, 'warp_record_bytes': 8,
                  'capacity_per_warp': 4, 'warp_slab_bytes': 64,
                  'sites': [{'site_id': 1, 'name': 'work', 'phase': 'start'},
                            {'site_id': 2, 'name': 'work', 'phase': 'end'}],
                  'span_profiles': {'work': profile.to_dict()}}
        raw = bytearray(128)
        struct.pack_into('<QIIQII', raw, 0, 2000, 2000, 0, 2500, 2500, 48)
        struct.pack_into('<QIIQII', raw, 64, 1500, 1500, 1, 3500, 3500, 32)
        # Deliberately place an event outside the header envelope to distinguish the time bases.
        struct.pack_into('<IIII', raw, 32, (2100 << 6) | 1, 0, (3800 << 6) | 2, 0)
        spec = replace(DEFAULT_SM90_SPEC, core_count=2)
        scan = StandaloneScan(bytes(raw), report, (2, 1, 1), (32, 1, 1), sm_clock_mhz=1000)
        hw = cast(dict[str, object], collect_trace(scan, include_hw=True, machine_spec=spec)['hardware_analysis'])
        units = cast(dict[str, dict[str, float]], hw['device_unit_pressure'])
        self.assertEqual(units['vec.fma']['launch_elapsed_pressure'], 1 / (2000 * (scan.mhz / 1000) * 2 * 4))
        raw[64:96] = bytes(32)
        incomplete = StandaloneScan(bytes(raw), report, (2, 1, 1), (32, 1, 1))
        partial = cast(dict[str, object], collect_trace(incomplete, include_hw=True, machine_spec=spec)['hardware_analysis'])
        self.assertIn('missing_warp_lifetimes', cast(list[str], partial['launch_elapsed_pressure_reasons']))
        self.assertIsNone(cast(dict[str, dict[str, object]], partial['device_unit_pressure'])['vec.fma']['launch_elapsed_pressure'])

    def test_gpu_replay_shares_launch_attribution_and_plans(self) -> None:
        spec = DEFAULT_SM90_SPEC
        issue = self._fa3_profiles()['qk_pv_wgmma']
        spans = [MeasuredSpan(sm, (sm, 0, 0), warp, issue.name, 1000, 3000, 2000, 0)
                 for sm in (0, 1) for warp in range(4)]
        op = TmaOpRecord(16, 'expect_tx', 'SYNCS.ARRIVE.TRANS64', 8192, 'static_expect_tx',
                         None, 'unconditional', 'read')
        gap = TransitionProfile('2:exit', 2, 0, False, {'vec.alu': 1.0}, {}, {}, (op,), ())
        visits = [MeasuredTransition(sm, (sm, 0, 0), 0, gap.key, 3100, 3200, 100) for sm in (0, 2)]
        windows = {(sm, 0, 0): CtaWindow(1000, 3200, sm, 4, True) for sm in (0, 1)}
        with patch.object(SmReplay, 'series', side_effect=AssertionError('eager SM buckets')):
            replay = GpuReplay(spans, {issue.name: issue}, clock_mhz=1000, cluster=(2, 1, 1),
                               warps_per_cta=4, cta_windows=windows, transitions=visits, transition_profiles={gap.key: gap})
            summary = replay.hardware_summary()
        self.assertIs(replay.gpu, spec.gpu_model())
        self.assertIs(replay.spec, spec)
        self.assertIsInstance(replay.by_sm, MappingProxyType)
        self.assertEqual(set(replay.by_sm), {0, 1, 2})
        with self.assertRaises(TypeError):
            cast(MutableMapping[int, SmReplay], replay.by_sm)[3] = replay.by_sm[0]
        self.assertEqual(replay.gap_attribution.coverage['observed_visits'], 2)
        self.assertEqual(replay.device_memory['known_read_bytes'], 16384)
        self.assertEqual(sum(replay.device_memory['series']['read_bytes_per_bin']), 16384)
        self.assertIs(summary['wg_phase_skew'], replay.wg_phase_skew)
        self.assertIsNotNone(replay.cluster_analysis)
        self.assertEqual(summary['cluster_analysis'], replay.cluster_analysis)
        self.assertEqual(summary, analyze_hardware_trace(
            spans, {issue.name: issue}, clock_mhz=1000, cluster=(2, 1, 1), warps_per_cta=4,
            cta_windows=windows, transitions=visits, transition_profiles={gap.key: gap}))
        with patch.object(FifoServicePolicy, 'plan', side_effect=AssertionError('replanned queues')):
            self.assertEqual(replay.hardware_summary(), summary)
            self.assertIn('tensor_core_queue_depth', replay.by_sm[1].series(bucket_ns=100).shared_metrics)
            self.assertIn('vec.alu', replay.by_sm[2].series(bucket_ns=25).subcore_avg_pct)

    def test_gpu_replay_legacy_sm_and_device_read_basis(self) -> None:
        issue = TmaOpRecord(16, 'load', 'UTMALDG.4D', 128, 'override', None, 'unconditional', 'read',
                            supplemental_read=True)
        profile = SpanWorkProfile('load', 16, 32, 'exact_bb', 1, {'tma': 1.0}, {}, 1, {}, 1, 1, {}, {},
                                  tma_ops=(issue,))
        span = MeasuredSpan(0, (0, 0, 0), 0, profile.name, 1000, 1100, 100, 0)
        gap = TransitionProfile('entry:1', 0, 0, False, {}, {}, {}, (), ())
        for table in ({}, {gap.key: gap}):
            with self.subTest(transition_profiles=bool(table)):
                replay = GpuReplay([span], {profile.name: profile}, clock_mhz=1000, transition_profiles=table)
                self.assertEqual(replay.device_memory['known_read_bytes'], 128)
                summary = replay.hardware_summary()
                tiers = cast(dict[str, dict[str, object]], replay.by_sm[0].summary()['memory_tiers'])
                if table:
                    self.assertEqual(tiers['smem']['static_bytes'], 128)
                    self.assertIn('transition_coverage', summary)
                else:
                    self.assertEqual(tiers, {})
                    self.assertNotIn('transition_coverage', summary)

    def test_service_policies_preserve_input_order_and_schedule_by_readiness(self) -> None:
        spec = DEFAULT_SM90_SPEC
        rate = spec.units['tensor_core'].rate_per_cycle
        epoch = 2**60
        first = ServiceRequest('tensor_core', rate * 10, 'one_subcore', 1, epoch, epoch + 40, epoch + 3, None)
        other = replace(first, subcore=0)
        group = replace(first, work=rate * spec.subcore_count * 12, partition_mode='all_subcores', subcore=None,
                        ready_ns=epoch + 7)
        # Tied single-partition issues run concurrently. The collective waits for both.
        requests = (group, first, other)
        expected = (
            QueuedJobResult(3, 3, 13, 0, 0, 2), QueuedJobResult(3, 3, 13, 0, 1, 1),
            QueuedJobResult(7, 13, 25, 6, None, 0),
        )
        policies: tuple[ServicePolicy, ServicePolicy] = SpanDemandPolicy(), FifoServicePolicy()
        for policy, scheduled in zip(policies, ((), expected)):
            with self.subTest(policy=type(policy).__name__):
                plan = policy.plan(requests, spec, epoch, 1000.0)
                self.assertEqual(plan.requests, requests)
                self.assertEqual(plan.scheduled, scheduled)
                self.assertEqual(policy.plan(requests, spec, epoch, 1000.0), plan)

    def test_replay_reuses_plans_across_summary_and_bucket_widths(self) -> None:
        spec = DEFAULT_SM90_SPEC
        epoch = 2**60
        profile = replace(self._fa3_profiles()['qk_pv_wgmma'], unit_work={'tma': 1.0, 'vec.alu': 2.0},
                          collective_work={'tensor_core': 100 * spec.subcore_count * spec.units['tensor_core'].rate_per_cycle})
        spans = [MeasuredSpan(0, (0, 0, 0), warp, profile.name, epoch + start, epoch + end, end - start, 0)
                 for warps, start, end in ((range(4), 0, 120), (range(4, 8), 20, 130)) for warp in warps]
        spans.append(replace(spans[0], name='idle', start_ns=epoch + 200, end_ns=epoch + 250, cycles=50))
        profiles = {profile.name: profile}
        with (patch.object(FifoServicePolicy, 'plan', autospec=True, side_effect=FifoServicePolicy.plan) as fifo,
              patch.object(SpanDemandPolicy, 'plan', autospec=True, side_effect=SpanDemandPolicy.plan) as synchronous):
            replay = SmReplay(0, spans, profiles, spec, clock_mhz=1000.0)
            summary = replay.summary()
            series = replay.series(bucket_ns=50)
            self.assertEqual(replay.series(bucket_ns=100).subcore_avg_pct['tensor_core'], (100, 100, 0))
            self.assertEqual(replay.summary(), summary)
            self.assertEqual(fifo.call_count, sum(u.execution_model == 'queued_fifo' for u in spec.units.values()))
            synchronous.assert_not_called()
            plans = replay.plans
            self.assertIs(replay.plans, plans)
            self.assertEqual(fifo.call_count + synchronous.call_count, len(spec.units))
        self.assertEqual(summary, summarize_sm_pressure(0, spans, profiles, spec, clock_mhz=1000.0))
        self.assertEqual(series, compute_sm_pressure_series(0, spans, profiles, spec, clock_mhz=1000.0, bucket_ns=50))
        self.assertEqual(series.subcore_avg_pct['tensor_core'], (100, 100, 100, 100, 0))
        _, depths = series.shared_metrics['tensor_core_queue_depth']
        self.assertEqual(depths, (2, 2, 1, 1, 0))
        tc = cast(dict[str, dict[str, object]], summary['units'])['tensor_core']
        self.assertEqual(tc['queue_summary'], {
            'timing_model': 'fifo_service_estimate', 'job_count': 2, 'queued_jobs': 1,
            'p50_wait_ns': 80.0, 'p95_wait_ns': 80.0, 'max_wait_ns': 80.0, 'max_queue_depth': max(depths),
            'completion_contradictions': 1, 'max_contradiction_ns': 70.0,
        })
        self.assertEqual([r.completion_bound_ns for r in replay.plans['tensor_core'].requests], [epoch + 120, epoch + 130])
        self.assertEqual({(r.partition_mode, r.subcore) for r in replay.plans['tma'].requests}, {('core', None)})
        self.assertEqual({(r.partition_mode, r.subcore) for r in replay.plans['vec.alu'].requests},
                         {('one_subcore', sc) for sc in range(spec.subcore_count)})
        unmapped = SmReplay(0, spans, profiles, spec, clock_mhz=1000.0, unfiltered_max_concurrent_ctas=2)
        self.assertEqual({(r.partition_mode, r.subcore) for r in unmapped.plans['vec.alu'].requests}, {('unmapped', None)})
        for instance in (replay, unmapped):
            self.assertEqual({(r.partition_mode, r.subcore) for r in instance.plans['tensor_core'].requests},
                             {('all_subcores', None)})

    def test_replay_projects_gap_and_guarded_tma_demand_in_visit_order(self) -> None:
        op = TmaOpRecord(4, 'load', 'UTMALDG.4D', 64, 'override', 'P0', 'tid_single_lane', 'read',
                         tid_mask_match=(0x3f, 32))
        load = SpanWorkProfile('load', 0, 16, 'exact_bb', 1, {'tma': 1.0, 'vec.alu': 4.0}, {}, 1,
                               {'smem': 64}, 1, 1, {}, {}, tma_ops=(op,))
        issue = SpanWorkProfile('issue', 16, 32, 'exact_bb', 1, {}, {'tensor_core': 4096.0}, 4, {}, 1, 1, {}, {})
        gap = TransitionProfile('2:3', 1, 1, False, {'vec.alu': 3.5}, {'vec.alu': 0.5}, {'l2': 20}, (op,), ())
        cta = (0, 0, 0)
        spans = [MeasuredSpan(0, cta, warp, load.name, start, end, end - start, 0)
                 for warp, start, end in ((0, 12, 28), (1, 8, 8), (0, 0, 4))]
        spans.extend(MeasuredSpan(0, cta, warp, issue.name, 30, 45, 15, 0) for warp in range(4))
        visits = [MeasuredTransition(0, cta, 1, gap.key, 4, 14, 10)]
        profiles = {p.name: p for p in (load, issue)}
        gaps = GapAttribution.prepare({0: spans}, profiles, {}, visits, {gap.key: gap})
        replay = SmReplay(0, spans, profiles, DEFAULT_SM90_SPEC, clock_mhz=1000.0, gap_attribution=gaps)

        summary = replay.summary()
        series = replay.series(bucket_ns=10)
        units = cast(dict[str, dict[str, object]], summary['units'])
        tiers = cast(dict[str, dict[str, object]], summary['memory_tiers'])
        self.assertEqual(units['vec.alu']['subcore_service_cycles'], [16.0, 16.0, 0.0, 0.0])
        self.assertEqual(tiers['smem']['static_bytes'], 128)
        self.assertEqual(tiers['l2']['static_bytes'], 20)
        self.assertEqual(series.timestamps_ns, (0, 10, 20, 30, 40))
        self.assertEqual(series.subcore_avg_pct, {'tensor_core': (0, 0, 0, 10, 0), 'vec.alu': (52, 18, 10, 0, 0)})
        self.assertEqual(series.shared_metrics, {
            'tensor_core_queue_depth': ('ops', (0, 0, 0, 1, 0)), 'tma_issues': ('count', (2, 0, 1, 0, 0)),
            'smem_bw': ('B/cyc', (10, 3, 0, 0, 0)), 'l2_bw': ('B/cyc', (1, 1, 0, 0, 0)),
        })
        self.assertEqual(replay.plans['vec.alu'].requests, (
            ServiceRequest('vec.alu', 4.0, 'one_subcore', 0, 0, 4, 0, None, 1),
            ServiceRequest('vec.alu', 4.0, 'one_subcore', 1, 4, 14, 4, None, 0),
            ServiceRequest('vec.alu', 4.0, 'one_subcore', 1, 8, 8, 8, None, 4),
            ServiceRequest('vec.alu', 4.0, 'one_subcore', 0, 12, 28, 12, None, 2),
        ))
        self.assertEqual(replay.plans['tensor_core'].requests, (
            ServiceRequest('tensor_core', 4096.0, 'all_subcores', None, 30, 45, 30, 45, 8),
        ))
        self.assertEqual(replay.memory_intervals, [
            (1, 0, 4, {'smem': 0}), (0, 4, 14, {'l2': 20, 'smem': 64}),
            (4, 8, 8, {'smem': 64}), (2, 12, 28, {'smem': 0}),
        ])
        guarded_memory = replay.memory_intervals[0][3]
        self.assertIs(guarded_memory, replay.memory_intervals[3][3])
        with self.assertRaises(TypeError):
            cast(MutableMapping[str, int], guarded_memory)['smem'] = 128
        self.assertEqual(replay.summary(), summary)
        self.assertEqual(replay.series(bucket_ns=10), series)

    def test_replay_static_memory_is_a_read_only_snapshot(self) -> None:
        memory = {'smem': 32}
        profile = SpanWorkProfile('load', 0, 16, 'exact_bb', 1, {}, {}, 1, memory, 1, 1, {}, {})
        spans = [MeasuredSpan(0, (0, 0, 0), warp, profile.name, 0, 10, 10, 0) for warp in range(2)]
        replay = SmReplay(0, spans, {profile.name: profile}, DEFAULT_SM90_SPEC, clock_mhz=1000.0)
        cached = replay.memory_intervals[0][3]
        self.assertIs(cached, replay.memory_intervals[1][3])
        with self.assertRaises(TypeError):
            cast(MutableMapping[str, int], cached)['smem'] = 128
        memory['smem'] = 64
        self.assertEqual(cached['smem'], 32)

    def test_single_bucket_collective_converts_integer_work_before_partitioning(self) -> None:
        work = 2**53 + 1
        # Dividing the original integer rounds upward and crosses 0.5% pressure.
        rate = 200.0 * ((work * 1.0) / 3)
        units = dict(DEFAULT_SM90_SPEC.units)
        units['vec.alu'] = replace(units['vec.alu'], rate_per_cycle=rate)
        spec = replace(DEFAULT_SM90_SPEC, subcore_count=3, units=units)
        profile = SpanWorkProfile('group', 0, 16, 'exact_bb', 1, {}, {'vec.alu': work}, 3, {}, 1, 1, {}, {})
        spans = [MeasuredSpan(0, (0, 0, 0), warp, profile.name, 0, 1, 1, 0) for warp in range(3)]
        replay = SmReplay(0, spans, {profile.name: profile}, spec, clock_mhz=1000.0)
        self.assertEqual(replay.series(bucket_ns=1).subcore_per_partition_pct['vec.alu'], ((0,), (0,), (0,)))

    def test_replay_keeps_chronological_float_addition_for_subcore_totals(self) -> None:
        large = SpanWorkProfile('large', 0, 16, 'exact_bb', 1, {'vec.alu': float(2**53)}, {}, 1, {}, 1, 1, {}, {})
        cta = (0, 0, 0)
        # Gaps lead attribution order, but the large span precedes both small
        # contributions chronologically. The partition's sequential sum loses both.
        spans = [MeasuredSpan(0, cta, 0, large.name, 0, 2, 2, 0)]
        gap = TransitionProfile('2:3', 1, 0, False, {'vec.alu': 1.0}, {}, {}, (), ())
        profiles = {large.name: large}
        visits = [MeasuredTransition(0, cta, 0, gap.key, start, start + 2, 2) for start in (2, 4)]
        gaps = GapAttribution.prepare({0: spans}, profiles, {}, visits, {gap.key: gap})
        replay = SmReplay(0, spans, profiles, DEFAULT_SM90_SPEC, clock_mhz=1000.0, gap_attribution=gaps)
        self.assertEqual(replay.unit_work['vec.alu'], sum((float(2**53), 1.0, 1.0), 0.0))
        self.assertEqual(replay.subcore_work['vec.alu'], [float(2**53), 0.0, 0.0, 0.0])

    def test_wg_skew_top_k_keeps_first_groups_on_equal_keys(self) -> None:
        spans = [MeasuredSpan(0, (cta, 0, 0), warp, 'phase', warp, end, end - warp, 0,
                              ring_wrapped=(cta == 9))
                 for cta, endpoints in ((9, (11, 15, 15)), (2, (11, 15, 15)), (3, (12, 16, 16)), (1, (13, 17, 17)))
                 for warp, end in enumerate(endpoints)]
        full = compute_wg_phase_skew(spans, clock_mhz=1000, top_k=4)
        top = cast(list[dict[str, object]], full['top_stragglers'])
        self.assertEqual([row['cta_id'] for row in top], [[1, 0, 0], [3, 0, 0], [9, 0, 0], [2, 0, 0]])
        self.assertEqual([row['straggler_warp'] for row in top], [2, 2, 2, 2])
        self.assertEqual(compute_wg_phase_skew(spans, clock_mhz=1000, top_k=3), dict(full, top_stragglers=top[:3]))
        for top_k in (0, -1):
            self.assertEqual(compute_wg_phase_skew(spans, clock_mhz=1000, top_k=top_k), dict(full, top_stragglers=[]))

    def test_fa3_dedup_wgmma_smsp_asymmetry_and_w11_skew(self) -> None:
        clock_mhz = 1680.0
        cyc_to_ns = lambda c: int(round(c * 1000.0 / clock_mhz))
        spans: list[MeasuredSpan] = []
        period = 2255

        for it in range(3):
            base = it * period
            spans.append(MeasuredSpan(71, (0, 0, 0), 0, 'tma_kv_load',
                                      cyc_to_ns(base), cyc_to_ns(base + 2200), 2200, it))
            for wg_idx, offset in ((1, 0), (2, 1120)):
                for lane_w in range(4):
                    w = wg_idx * 4 + lane_w
                    t0 = base + offset
                    spans.append(MeasuredSpan(71, (0, 0, 0), w, 'qk_pv_wgmma',
                                              cyc_to_ns(t0), cyc_to_ns(t0 + 933), 933, it))
                    spans.append(MeasuredSpan(71, (0, 0, 0), w, 'softmax_max_early_exp',
                                              cyc_to_ns(t0 + 933), cyc_to_ns(t0 + 1441), 508, it))
                    spans.append(MeasuredSpan(71, (0, 0, 0), w, 'pv_wait_exp_rescale',
                                              cyc_to_ns(t0 + 1441), cyc_to_ns(t0 + 2255), 814, it))

        epi_start = cyc_to_ns(3 * period + 1120)
        for w in range(4, 12):
            extra = 800 if w == 11 else 0
            dur_ns = 450 + extra
            spans.append(MeasuredSpan(71, (0, 0, 0), w, 'final_rescale',
                                      epi_start, epi_start + dur_ns, int(round(dur_ns * clock_mhz / 1000.0)), 99))

        analysis = analyze_hardware_trace(spans, self._fa3_profiles(), spec=DEFAULT_SM90_SPEC, clock_mhz=clock_mhz)
        rep = cast(dict[str, object], analysis['representative_sm'])
        self.assertEqual(rep['subcore_mapping'], 'assumed_mod4_single_cta')
        self.assertEqual(rep['subcore_active_warps'], [3, 2, 2, 2])
        self.assertEqual(rep['logical_collective_ops'], 6)

        units = cast(dict[str, dict[str, object]], rep['units'])
        self.assertAlmostEqual(float(cast(float, units['tensor_core']['sm_avg_service_cycles'])), 6144.0, places=1)
        self.assertGreater(float(cast(float, units['scalar.udp']['imbalance_ratio'])), 3.5)

        skew = cast(dict[str, object], analysis['wg_phase_skew'])
        top_stragglers = cast(list[dict[str, object]], skew['top_stragglers'])
        self.assertEqual(top_stragglers[0]['phase'], 'final_rescale')
        self.assertEqual(top_stragglers[0]['straggler_warp'], 11)
        self.assertEqual(top_stragglers[0]['end_skew_ns'], 800)

    def test_disjoint_warp_payloads_and_ring_shifted_iterations(self) -> None:
        wgmma_prof = {
            'wgmma': SpanWorkProfile(
                name='wgmma', start_pc=0x0, end_pc=0x40, confidence='exact_bb',
                instruction_count=2, unit_work={}, collective_work={'tensor_core': 262144.0},
                collective_size=4, memory_bytes={}, critical_path_cycles=64.0, opex_stall_sum=4,
                sync_opcodes={'WARPGROUP.DEPBAR.LE': 1}, opcode_summary={'HGMMA.64x128x16': 1},
            ),
        }
        # Four simultaneous participants with warp-specific payloads 0, 1, 2, 3 -> MUST count as 1 logical WGMMA (64 cyc)!
        spans_disjoint = [
            MeasuredSpan(0, (0, 0, 0), w, 'wgmma', 1000, 1100, 100, payload=w) for w in range(4)
        ]
        rep = summarize_sm_pressure(0, spans_disjoint, wgmma_prof, DEFAULT_SM90_SPEC, clock_mhz=1000.0)
        self.assertEqual(rep['logical_collective_ops'], 1)
        self.assertEqual(rep['partial_collective_groups'], 0)
        tc = cast(dict[str, dict[str, object]], rep['units'])['tensor_core']
        self.assertAlmostEqual(float(cast(float, tc['sm_avg_service_cycles'])), 64.0, places=2)

        # Ring-buffer shifted by 1 iteration (W0 has iters [1,2], W1..W3 have [0,1]) with constant payload=0:
        # temporal clustering must align iter 1 with 0 ns skew and expose unaligned head/tail instead of fake 100 ns skew!
        spans_ring: list[MeasuredSpan] = []
        for it in (1, 2):
            spans_ring.append(MeasuredSpan(0, (0, 0, 0), 0, 'wgmma', it * 100, it * 100 + 40, 40, 0, ring_wrapped=True))
        for w in (1, 2, 3):
            for it in (0, 1):
                spans_ring.append(MeasuredSpan(0, (0, 0, 0), w, 'wgmma', it * 100, it * 100 + 40, 40, 0, ring_wrapped=True))
        res_ring = analyze_hardware_trace(spans_ring, wgmma_prof, clock_mhz=1000.0)
        skew_phase = cast(dict[str, dict[str, object]], cast(dict[str, object], res_ring['wg_phase_skew'])['phases'])['wgmma']
        self.assertEqual(skew_phase['max_end_skew_ns'], 0)
        self.assertGreater(int(cast(int, skew_phase['unaligned_instances'])), 0)
        self.assertGreater(int(cast(int, skew_phase['ring_wrapped_groups'])), 0)

        # One complete visit followed by one missing warp, despite four warps in the alignment map.
        visits = spans_disjoint + [replace(s, start_ns=1200, end_ns=1300) for s in spans_disjoint[:3]]
        ops, partial = deduplicate_collective_spans(visits, wgmma_prof)
        self.assertEqual(len(ops), 2)
        self.assertEqual(partial, 1)

    def test_nested_and_crossing_ranges_prevent_double_counting(self) -> None:
        # Outer [0x100, 0x200) has 4 MUFUs; inner [0x120, 0x160) has 2 MUFUs -> SM must charge 4 (NOT 6!).
        profs_nested = {
            'outer': SpanWorkProfile(
                name='outer', start_pc=0x100, end_pc=0x200, confidence='exact_bb',
                instruction_count=4, unit_work={'sfu': 4.0}, collective_work={}, collective_size=1,
                memory_bytes={}, critical_path_cycles=32.0, opex_stall_sum=32, sync_opcodes={}, opcode_summary={},
            ),
            'inner': SpanWorkProfile(
                name='inner', start_pc=0x120, end_pc=0x160, confidence='exact_bb',
                instruction_count=2, unit_work={'sfu': 2.0}, collective_work={}, collective_size=1,
                memory_bytes={}, critical_path_cycles=16.0, opex_stall_sum=16, sync_opcodes={}, opcode_summary={},
            ),
        }
        spans_nested = [
            MeasuredSpan(0, (0, 0, 0), 0, 'outer', 100, 200, 100, 0),
            MeasuredSpan(0, (0, 0, 0), 0, 'inner', 120, 160, 40, 0),
        ]
        rep = summarize_sm_pressure(0, spans_nested, profs_nested, DEFAULT_SM90_SPEC, clock_mhz=1000.0)
        self.assertEqual(rep['aggregation_status'], 'ok')
        self.assertEqual(rep['nested_ranges_deduplicated'], 1)
        sfu = cast(dict[str, dict[str, object]], rep['units'])['sfu']
        self.assertAlmostEqual(float(cast(float, sfu['total_work'])), 4.0, places=2)

        # Partially crossing PC ranges [0x100, 0x160) and [0x140, 0x200) must fail closed on SM aggregation.
        profs_cross = {
            'left': replace(profs_nested['outer'], name='left', start_pc=0x100, end_pc=0x160),
            'right': replace(profs_nested['inner'], name='right', start_pc=0x140, end_pc=0x200),
        }
        spans_cross = [
            MeasuredSpan(0, (0, 0, 0), 0, 'left', 100, 160, 60, 0),
            MeasuredSpan(0, (0, 0, 0), 0, 'right', 140, 200, 60, 0),
        ]
        rep_cross = summarize_sm_pressure(0, spans_cross, profs_cross, DEFAULT_SM90_SPEC, clock_mhz=1000.0)
        self.assertEqual(rep_cross['aggregation_status'], 'ambiguous_crossing_pc_ranges')
        self.assertEqual(rep_cross['units'], {})

    def test_stale_latency_arch_mismatch_and_counter_conservation(self) -> None:
        # Stale latency basis when switching --machine to a spec with 80-cycle SFU latency.
        prof = profile_sm90_span(
            'dep_sfu',
            [
                make_inst(0x10, 'MUFU.EX2', 'MUFU.EX2 R1, R0', reads=frozenset({'R0'}), writes=frozenset({'R1'})),
                make_inst(0x20, 'MUFU.EX2', 'MUFU.EX2 R2, R1', reads=frozenset({'R1'}), writes=frozenset({'R2'})),
            ],
            0x10, 0x30, spec=DEFAULT_SM90_SPEC,
        )
        custom_units = dict(DEFAULT_SM90_SPEC.units)
        custom_units['sfu'] = replace(custom_units['sfu'], latency_cycles=80.0)
        custom_spec = replace(DEFAULT_SM90_SPEC, name='custom_sfu80', units=custom_units)
        diag = analyze_hardware_trace(
            [MeasuredSpan(0, (0, 0, 0), 0, 'dep_sfu', 0, 90, 90, 0)],
            {'dep_sfu': prof}, spec=custom_spec, clock_mhz=1000.0,
        )
        p_bounds = cast(dict[str, object], cast(dict[str, dict[str, object]], diag['phases'])['dep_sfu']['bounds_cycles'])
        self.assertEqual(p_bounds['critical_path_status'], 'stale_machine_mismatch')
        self.assertIsNone(p_bounds['critical_path_lat'])
        self.assertNotIn('dependency_witness', diag['phases']['dep_sfu'])

        # Arch mismatch (SM120 trace analyzed against SM90 spec) must fail closed.
        with self.assertRaises(ValueError):
            analyze_hardware_trace([], {}, spec=DEFAULT_SM90_SPEC, clock_mhz=1000.0, trace_arch=120)

        # Counter conservation: 1 TMA issue split 0.5 + 0.5 across 2 buckets must sum to 1 (NOT (0, 0)!).
        tma_prof = {
            'tma_one': SpanWorkProfile(
                name='tma_one', start_pc=0x0, end_pc=0x20, confidence='exact_bb',
                instruction_count=2, unit_work={'tma': 1.0}, collective_work={}, collective_size=1,
                memory_bytes={}, critical_path_cycles=2.0, opex_stall_sum=2, sync_opcodes={'SYNCS': 1},
                opcode_summary={'UTMALDG': 1},
            ),
        }
        series = compute_sm_pressure_series(
            0, [MeasuredSpan(0, (0, 0, 0), 0, 'tma_one', 1000, 1200, 200, 0)],
            tma_prof, DEFAULT_SM90_SPEC, clock_mhz=1000.0, bucket_ns=100,
        )
        _unit, counts = series.shared_metrics['tma_issues']
        self.assertEqual(sum(counts), 1)
        self.assertEqual(series.window_end_ns, 1200)

    def test_default_decode_off_switch_unfiltered_residency_and_pftrace_hw_view(self) -> None:
        # 2 CTAs x 4 warps on SM 5: CTA 0 and CTA 1 overlap in lifetime headers even if we filter --cta 0,0,0!
        cap = 8
        slab = 32 + cap * 8
        buf = bytearray(8 * slab)
        for idx in range(8):
            cta_i, local = divmod(idx, 4)
            # Both CTAs live [1000, 5000] on SM 5 (2 concurrent CTAs!).
            struct.pack_into('<QIIQII', buf, idx * slab, 1000, 1000, 5, 5000, 5000, 32 + 2 * 8)
            if cta_i == 0:
                end_t = 2900 if local == 3 else 2500
                events = [(1500, 1), (end_t, 2)]
            else:
                events = [(3500, 1), (4200, 2)]
            for pos, (clk, sid) in enumerate(events):
                word = ((clk & ((1 << 26) - 1)) << 6) | sid
                struct.pack_into('<II', buf, idx * slab + 32 + pos * 8, word, 0)

        span_profiles = {
            'work': SpanWorkProfile(
                name='work', start_pc=0x0, end_pc=0x100, confidence='exact_bb',
                instruction_count=20, unit_work={'sfu': 16.0},
                collective_work={'tensor_core': 4.0 * 262144.0}, collective_size=4,
                memory_bytes={'smem': 2048}, critical_path_cycles=80.0, opex_stall_sum=120,
                sync_opcodes={'WARPGROUP.DEPBAR.LE': 1}, opcode_summary={'HGMMA.64x128x16': 4, 'MUFU.EX2': 16},
                latency_basis=DEFAULT_SM90_SPEC.latency_signature(),
            ).to_dict(),
        }
        report: dict[str, object] = {
            'kernel': 'fa3_demo',
            'arch': 90,
            'warp_header_bytes': 32,
            'warp_record_bytes': 8,
            'capacity_per_warp': cap,
            'warp_slab_bytes': slab,
            'overflow_mode': 'stop',
            'sites': [
                {'site_id': 1, 'name': 'work', 'phase': 'start'},
                {'site_id': 2, 'name': 'work', 'phase': 'end'},
            ],
            'span_profiles': span_profiles,
        }
        launch = {'grid': [2, 1, 1], 'block': [128, 1, 1]}

        # 1. Default collect_trace(..., include_hw=False) must NOT compute or attach hardware_analysis!
        scan = StandaloneScan(bytes(buf), report, (2, 1, 1), (128, 1, 1))
        plain = collect_trace(scan)
        self.assertNotIn('hardware_analysis', plain)

        # 2. Filtering --cta 0,0,0 with include_hw=True must still detect 2 concurrent CTAs from unfiltered headers!
        cta0_hw = collect_trace(scan, cta_filter=(0, 0, 0), include_hw=True)
        hardware = cast(dict[str, object], cta0_hw['hardware_analysis'])
        rep = cast(dict[str, object], hardware['representative_sm'])
        self.assertIn('cta_filtered', cast(DeviceMemorySummary, hardware['device_memory'])['partial_observation_reasons'])
        filtered = collect_trace(scan, sm_filter={5}, warp_filter={0}, include_hw=True)
        filtered_hw = cast(dict[str, object], filtered['hardware_analysis'])
        self.assertEqual(filtered_hw['launch_elapsed_pressure_reasons'], ['partial_collective', 'sm_filtered', 'warp_filtered'])
        self.assertIsNone(cast(dict[str, dict[str, object]], filtered_hw['device_unit_pressure'])['sfu']['launch_elapsed_pressure'])
        self.assertEqual(cast(DeviceMemorySummary, filtered_hw['device_memory'])['partial_observation_reasons'],
                         ['sm_filtered', 'warp_filtered'])
        self.assertEqual(rep['max_concurrent_ctas'], 2)
        self.assertEqual(rep['subcore_mapping'], 'unmapped_multi_cta')
        self.assertTrue(rep['cta_filtered_demand_only'])

        # 3. Single-CTA capture for Perfetto --hw-view wire & CLI tests (including JSON --machine rejection).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Single-CTA grid=[1,1,1], block=[256,1,1] (8 warps on SM 5: W0 prod + W4..W7 work with W7 straggler).
            buf1 = bytearray(8 * slab)
            for w in range(8):
                struct.pack_into('<QIIQII', buf1, w * slab, 1000, 1000, 5, 5000, 5000, 32 + 2 * 8)
                if w == 0:
                    evs = [(1100, 3), (3100, 4)]
                elif w >= 4:
                    evs = [(1500, 1), (2900 if w == 7 else 2500, 2)]
                else:
                    evs = []
                for pos, (clk, sid) in enumerate(evs):
                    struct.pack_into('<II', buf1, w * slab + 32 + pos * 8, ((clk & ((1 << 26) - 1)) << 6) | sid, 0)
            rep1 = dict(report)
            rep1['sites'] = [
                {'site_id': 1, 'name': 'work', 'phase': 'start'},
                {'site_id': 2, 'name': 'work', 'phase': 'end'},
                {'site_id': 3, 'name': 'prod', 'phase': 'start'},
                {'site_id': 4, 'name': 'prod', 'phase': 'end'},
            ]
            producer = profile_sm90_span('prod', [make_inst(0x100, 'UTMASTG.5D')], 0x100, 0x110,
                                         tma_bytes_by_pc={0x100: 16384})
            rep1['span_profiles'] = dict(span_profiles, prod=SpanWorkProfile(
                name='prod', start_pc=0x100, end_pc=0x140, confidence='exact_bb',
                instruction_count=8, unit_work={'tma': 1.0, 'scalar.udp': 600.0},
                collective_work={}, collective_size=1, memory_bytes=producer.memory_bytes, tma_ops=producer.tma_ops,
                critical_path_cycles=10.0, opex_stall_sum=10, sync_opcodes={'SYNCS': 1},
                opcode_summary={'UTMASTG': 1}, latency_basis=DEFAULT_SM90_SPEC.latency_signature(),
            ).to_dict())
            (root / 'trace.bin').write_bytes(bytes(buf1))
            (root / 'patched.json').write_text(json.dumps(rep1))
            (root / 'launch.json').write_text(json.dumps({'grid': [1, 1, 1], 'block': [256, 1, 1]}))

            pf_path = root / 'hw.pftrace'
            write_pftrace_from_dir(root, pf_path, hw_view=True)
            raw_pf = parse_wire(pf_path.read_bytes())
            packets = [parse_wire(cast(bytes, p)) for p in raw_pf[1]]
            track_names: list[str] = []
            max_counter_ts = 0
            skew_labels: list[str] = []
            for pkt in packets:
                if 60 in pkt:
                    td = parse_wire(cast(bytes, pkt[60][0]))
                    if 2 in td:
                        track_names.append(cast(bytes, td[2][0]).decode())
                    else:
                        pass
                else:
                    pass
                if 11 in pkt:
                    te = parse_wire(cast(bytes, pkt[11][0]))
                    ev_type = int(cast(int, te[9][0]))
                    if ev_type == 4:
                        max_counter_ts = max(max_counter_ts, int(cast(int, pkt[8][0])))
                    elif ev_type == 1 and 23 in te:
                        skew_labels.append(cast(bytes, te[23][0]).decode())
                    else:
                        pass
                else:
                    pass

            self.assertTrue(any('scalar.udp SMSP0 (%)' in name for name in track_names))
            self.assertFalse(any('tensor_core SMSP0 (%)' in name for name in track_names))
            self.assertEqual(max_counter_ts, 5000)  # Device demand uses the captured launch lifetime.
            self.assertIn('Device TMA write payload (GB/s)', track_names)
            write_pftrace_from_dir(root, pf_path, hw_view=True, sm=5)
            self.assertIn(b'Device TMA write payload (GB/s) [partial]', pf_path.read_bytes())
            self.assertTrue(any('straggler=W7 (+400ns)' in lbl for lbl in skew_labels))

            show_out = subprocess.run(
                [sys.executable, '-m', 'aiket', 'show', str(root), '--hw'],
                check=True, text=True, capture_output=True,
            ).stdout
            self.assertIn('Memory & TMA Traffic Summary', show_out)
            self.assertIn('Known TMA destination fill', show_out)
            self.assertIn('prod/UTMASTG.5D', show_out)
            self.assertIn('write 0.016 MB', show_out)
            self.assertIn('Worst straggler: work on SM 5 CTA [0, 0, 0] WG1 W7 (+400 ns)', show_out)

            # Passing --machine on a pre-decoded JSON must fail closed instead of silently ignoring it.
            predecoded = root / 'predecoded.json'
            predecoded.write_text(json.dumps(plain))
            with self.assertRaises(ValueError):
                load_decoded_or_raw(predecoded, include_hw=True, machine_spec=DEFAULT_SM90_SPEC)

    def test_sm90_warpid_encoders_and_init_packing(self) -> None:
        # Exact bit-level match against observed CUDA 13.1 H100 nvdisasm output.
        s2r_word = encode_s2r(2, SR_VIRTID, Control(stall=1, yield_flag=False))
        self.assertEqual(s2r_word & ((1 << 64) - 1), 0x0000000000027919)
        self.assertEqual((s2r_word >> 64) & 0xFFFFFFFF, 0x00000300)

        lop3_word = encode_lop3_and_imm(2, 2, 0xFF, Control(stall=1, yield_flag=False))
        self.assertEqual(lop3_word & ((1 << 64) - 1), 0x000000FF02027812)
        self.assertEqual((lop3_word >> 64) & 0xFFFFFFFF, 0x078EC0FF)

        lea_word = encode_lea_rr(3, 4, 3, 0x18, Control(stall=1, yield_flag=False))
        self.assertEqual(lea_word & ((1 << 64) - 1), 0x0000000304037211)
        self.assertEqual((lea_word >> 64) & 0xFFFFFFFF, 0x078EC0FF)

        base_init = _build_init_words(0x160, 544, 4, 6, 8, 0, 2, 3, 0, arch=90, pack_entry_warpid=False)
        packed_init = _build_init_words(0x160, 544, 4, 6, 8, 0, 2, 3, 0, arch=90, pack_entry_warpid=True)
        self.assertEqual(len(packed_init), len(base_init) + 3)
        # Verify the 3 inserted instructions reuse R0 (r_gt_pair) and update R3 (r_tmp).
        low64 = [w & ((1 << 64) - 1) for w in packed_init]
        self.assertIn(0x0000000000007919, low64)          # S2R R0, SR_VIRTID
        self.assertIn(0x00007F0000007812, low64)          # LOP3.LUT R0, R0, 0x7F00, RZ, 0xC0, !PT
        self.assertIn(0x0000000300037211, low64)          # LEA R3, R0, R3, 0x8

        # SM120 must fail closed until SR_VIRTID encoding is silicon-verified there.
        with self.assertRaises(ValueError):
            _build_init_words(0x160, 544, 4, 6, 8, 0, 2, 3, 0, arch=120, pack_entry_warpid=True)

    def test_site_pair_profiles_resolve_duplicate_names_and_multi_cta_hw_warpid(self) -> None:
        # 1. Duplicate normalized name 'tma_kv_load' at two distinct PC ranges (like H100 FA3).
        insts = [
            make_inst(0x10, 'IADD3', 'IADD3 R1, R2, R3, RZ'),
            make_inst(0x20, 'UTMALDG.2D', 'UTMALDG.2D [UR4], [UR6]'),
            make_inst(0x30, 'SYNCS.PHASECHK.TRANS64', 'SYNCS.PHASECHK.TRANS64 P0, [UR4], R0'),
            make_inst(0x50, 'IADD3', 'IADD3 R1, R2, R3, RZ'),
            make_inst(0x60, 'IADD3', 'IADD3 R4, R5, R6, RZ'),
            make_inst(0x70, 'UTMALDG.2D', 'UTMALDG.2D [UR4], [UR6]'),
            make_inst(0x80, 'SYNCS.PHASECHK.TRANS64', 'SYNCS.PHASECHK.TRANS64 P0, [UR4], R0'),
        ]
        sites_meta: list[dict[str, object]] = [
            {'site_id': 1, 'name': 'tma_kv_load start', 'phase': 'start', 'original_pc': 0x10},
            {'site_id': 2, 'name': 'tma_kv_load end', 'phase': 'end', 'original_pc': 0x40},
            {'site_id': 3, 'name': 'tma_kv_load start', 'phase': 'start', 'original_pc': 0x50},
            {'site_id': 4, 'name': 'tma_kv_load end', 'phase': 'end', 'original_pc': 0x90},
        ]
        by_name = profile_site_ranges(insts, sites_meta)
        by_site = profile_site_pairs(insts, sites_meta)
        self.assertEqual(by_name['tma_kv_load'].confidence, 'ambiguous_duplicate_name')
        self.assertEqual(set(by_site.keys()), {'1:2', '3:4'})
        self.assertEqual(by_site['1:2'].unit_work['vec.alu'], 1.0)
        self.assertEqual(by_site['3:4'].unit_work['vec.alu'], 2.0)

        # Also check early-exit 1-start / 2-end site pairing.
        early_sites: list[dict[str, object]] = [
            {'site_id': 1, 'name': 'branchy start', 'phase': 'start', 'original_pc': 0x10},
            {'site_id': 2, 'name': 'branchy end', 'phase': 'end', 'original_pc': 0x30},
            {'site_id': 3, 'name': 'branchy end', 'phase': 'end', 'original_pc': 0x70},
        ]
        early_pairs = profile_site_pairs(insts, early_sites)
        self.assertEqual(set(early_pairs.keys()), {'1:2', '1:3'})

        # 2. Multi-CTA (2 CTAs x 4 warps on SM 5) with packed smid16_warpid16 header:
        #    CTA 0 W0 runs pair 1:2 on hw slot 0 (%4=0 -> SMSP 0, 1 ALU)
        #    CTA 1 W0 runs pair 3:4 on hw slot 6 (%4=2 -> SMSP 2, 2 ALU!)
        cap = 8
        slab = 32 + cap * 8
        buf = bytearray(8 * slab)
        hw_slots = [0, 1, 2, 3, 6, 7, 8, 9]
        for idx, slot in enumerate(hw_slots):
            cta_i, local = divmod(idx, 4)
            packed_sm_word = (slot << 16) | 5
            struct.pack_into('<QIIQII', buf, idx * slab, 1000, 1000, packed_sm_word, 5000, 5000, 32 + 2 * 8)
            if local == 0:
                evs = [(1500, 1), (2000, 2)] if cta_i == 0 else [(2200, 3), (2800, 4)]
            else:
                evs = []
            for pos, (clk, sid) in enumerate(evs):
                struct.pack_into('<II', buf, idx * slab + 32 + pos * 8, ((clk & ((1 << 26) - 1)) << 6) | sid, 0)

        report: dict[str, object] = {
            'kernel': 'multi_cta_tma',
            'arch': 90,
            'warp_header_bytes': 32,
            'warp_record_bytes': 8,
            'header_smid_encoding': 'smid16_warpid16',
            'capacity_per_warp': cap,
            'warp_slab_bytes': slab,
            'overflow_mode': 'stop',
            'sites': sites_meta,
            'span_profiles': {k: v.to_dict() for k, v in by_name.items()},
            'span_profiles_by_site': {k: v.to_dict() for k, v in by_site.items()},
        }
        scan = StandaloneScan(bytes(buf), report, (2, 1, 1), (128, 1, 1))
        # Unpacking must happen before clock calibration -> only SM 5 exists!
        self.assertEqual(set(scan.calibrators.keys()), {5})
        self.assertEqual(scan.entry_hw_warp_ids, hw_slots)

        traced = collect_trace(scan, include_hw=True)
        hw = cast(dict[str, object], traced['hardware_analysis'])
        rep = cast(dict[str, object], hw['representative_sm'])
        self.assertEqual(rep['max_concurrent_ctas'], 2)
        self.assertEqual(rep['subcore_mapping'], 'verified_hw_slot')
        self.assertEqual(rep['aggregation_status'], 'ok')
        self.assertEqual(rep['skipped_ambiguous_phases'], [])
        # CTA 0 W0 -> SMSP 0 (1 ALU = 2 cyc); CTA 1 W0 -> SMSP 2 (2 ALU = 4 cyc); SMSP 1 & 3 = 0!
        alu = cast(dict[str, dict[str, object]], rep['units'])['vec.alu']
        self.assertEqual(alu['subcore_service_cycles'], [2.0, 0.0, 4.0, 0.0])

        phases = cast(dict[str, dict[str, object]], hw['phases'])
        self.assertIn('tma_kv_load [0x10..0x40)', phases)
        self.assertIn('tma_kv_load [0x50..0x90)', phases)
        self.assertNotIn('tma_kv_load', phases)
        self.assertEqual(phases['tma_kv_load [0x10..0x40)']['site_pair'], '1:2')
        self.assertEqual(phases['tma_kv_load [0x50..0x90)']['site_pair'], '3:4')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'trace.bin').write_bytes(bytes(buf))
            (root / 'patched.json').write_text(json.dumps(report))
            (root / 'launch.json').write_text(json.dumps({'grid': [2, 1, 1], 'block': [128, 1, 1]}))
            pf_path = root / 'multi.pftrace'
            write_pftrace_from_dir(root, pf_path, hw_view=True)
            raw_pf = parse_wire(pf_path.read_bytes())
            packets = [parse_wire(cast(bytes, p)) for p in raw_pf[1]]
            td_names = [
                cast(bytes, parse_wire(cast(bytes, pkt[60][0]))[2][0]).decode()
                for pkt in packets
                if 60 in pkt and 2 in parse_wire(cast(bytes, pkt[60][0]))
            ]
            self.assertTrue(any('verified_hw_slot' in name for name in td_names))

    def test_collective_fifo_completion_requires_a_full_wait_from_the_issuing_wg(self) -> None:
        issue = replace(
            self._fa3_profiles()['qk_pv_wgmma'], confidence='async_unbounded',
            collective_work={'tensor_core': 8 * 262144.0}, collective_completion={'tensor_core': 'committed'},
        )
        # FIFO gives WG2 [0, 512) and WG1 [512, 1024). WG1 can actually finish first.
        issues = [
            MeasuredSpan(0, (0, 0, 0), warp, issue.name, start, end, end - start, 0)
            for warps, start, end in ((range(8, 12), 0, 1050), (range(4, 8), 25, 555))
            for warp in warps
        ]
        drain = make_inst(0x400, 'WARPGROUP.DEPBAR.LE', 'WARPGROUP.DEPBAR.LE gsb0, 0x0')
        wait = profile_sm90_span('wait', [drain], drain.pc, drain.pc + 16)
        wait_one = profile_sm90_span('wait', [replace(drain, text='WARPGROUP.DEPBAR.LE gsb0, 0x1')], 0x400, 0x410)
        guarded = profile_sm90_span('wait', [replace(drain, predicate='P1')], 0x400, 0x410)
        legacy = wait.to_dict()
        del legacy['collective_completion']
        waits = [
            MeasuredSpan(0, (0, 0, 0), warp, 'wait', 580, 620 + (warp - 4) * 10, 40 + (warp - 4) * 10, 0)
            for warp in range(4, 8)
        ]
        next_issue = [replace(span, start_ns=556, end_ns=570, cycles=14, payload=1) for span in issues[4:]]

        for label, profile, following, overrun_ns in (
            ('full drain', wait, waits, 374.0),
            ('wait one', wait_one, waits, 0.0),
            ('predicated wait zero', guarded, waits, 0.0),
            ('operand absent in old profile', SpanWorkProfile.from_dict(legacy), waits, 0.0),
            ('other WG', wait, [replace(s, warp_in_cta=s.warp_in_cta + 8) for s in waits], 0.0),
            ('other CTA', wait, [replace(s, cta=(1, 0, 0)) for s in waits], 0.0),
            ('partial wait group', wait, waits[:-1], 0.0),
            ('50 ns tolerance', wait, [replace(s, end_ns=s.end_ns + 324) for s in waits], 0.0),
            ('only the latest issue', wait, next_issue + waits, 886.0),
        ):
            with self.subTest(label=label):
                summary = summarize_sm_pressure(
                    0, issues + following, {issue.name: issue, 'wait': profile}, DEFAULT_SM90_SPEC, clock_mhz=1000.0,
                )
                unit = cast(dict[str, dict[str, object]], summary['units'])['tensor_core']
                queue = cast(dict[str, object], unit['queue_summary'])
                self.assertEqual(queue['timing_model'], 'fifo_service_estimate')
                self.assertEqual(queue['completion_contradictions'], int(overrun_ns > 0))
                self.assertEqual(queue['max_contradiction_ns'], overrun_ns)
                output = '\n'.join(format_hardware_summary({'representative_sm': summary}))
                if overrun_ns:
                    self.assertIn(f'1 wait-bound contradiction(s) (max +{overrun_ns} ns)', output)
                else:
                    self.assertNotIn('wait-bound', output)

        # A completion-bounded issue has an observed deadline even without a separate wait span.
        bounded_issue = replace(issue, confidence='exact_bb', collective_completion={'tensor_core': 'drained'})
        summary = summarize_sm_pressure(0, issues, {issue.name: bounded_issue}, DEFAULT_SM90_SPEC, clock_mhz=1000.0)
        unit = cast(dict[str, dict[str, object]], summary['units'])['tensor_core']
        queue = cast(dict[str, object], unit['queue_summary'])
        self.assertEqual(queue['completion_contradictions'], 1)
        self.assertEqual(queue['max_contradiction_ns'], 469.0)

    def test_fifo_async_tensor_core_queue_bounds_utilization_and_tracks_wait(self) -> None:
        # Realistic 61-bit epoch timestamp (~1.8e18 ns) to prove zero float64 precision loss!
        epoch_base = 1_796_555_679_000_000_000
        # Two WGs issue 600-cycle (600 ns @ 1000 MHz) WGMMA ops at t=0 and t=400 ns (both issue spans 500 ns).
        # Naive smearing would produce 120%..240% pressure; FIFO queue MUST keep utilization <= 100%,
        # queue WG2 for exactly 200 ns, execute WG2 on [600, 1200), and report queue_depth=2 in [400, 600).
        prof = {
            'wgmma': SpanWorkProfile(
                name='wgmma', start_pc=0x0, end_pc=0x100, confidence='async_unbounded',
                instruction_count=10, unit_work={}, collective_work={'tensor_core': 600.0 * 4096.0},
                collective_size=4, memory_bytes={}, critical_path_cycles=600.0, opex_stall_sum=20,
                sync_opcodes={'WARPGROUP.DEPBAR.LE': 1}, opcode_summary={'HGMMA.64x128x16': 10},
                latency_basis=DEFAULT_SM90_SPEC.latency_signature(),
            ),
        }
        spans: list[MeasuredSpan] = []
        # WG0 enters over 300 ns. Only the final arrival makes the collective eligible.
        for w in range(4):
            spans.append(MeasuredSpan(0, (0, 0, 0), w, 'wgmma', epoch_base + 100 * w, epoch_base + 500, 500 - 100 * w, 0))
        # WG1 arrives at +400 ns and its service must wait until +900 ns.
        for w in range(4, 8):
            spans.append(MeasuredSpan(0, (0, 0, 0), w, 'wgmma', epoch_base + 400, epoch_base + 900, 500, 1))
        spans.append(MeasuredSpan(0, (0, 0, 0), 0, 'idle_tail', epoch_base + 1500, epoch_base + 1600, 100, 0))

        ops, _ = deduplicate_collective_spans(spans, prof)
        first = next(op for op in ops if op.wg_id == 0)
        self.assertEqual(first.cta, (0, 0, 0))
        self.assertEqual((first.start_ns, first.ready_ns, first.end_ns), (epoch_base, epoch_base + 300, epoch_base + 500))

        rep = summarize_sm_pressure(0, spans, prof, DEFAULT_SM90_SPEC, clock_mhz=1000.0)
        tc = cast(dict[str, dict[str, object]], rep['units'])['tensor_core']
        self.assertEqual(tc['execution_model'], 'queued_fifo')
        qsum = cast(dict[str, object], tc['queue_summary'])
        self.assertEqual(qsum['job_count'], 2)
        self.assertEqual(qsum['queued_jobs'], 1)
        self.assertAlmostEqual(float(cast(float, qsum['max_wait_ns'])), 500.0, places=1)
        self.assertEqual(qsum['max_queue_depth'], 2)

        series = compute_sm_pressure_series(0, spans, prof, DEFAULT_SM90_SPEC, clock_mhz=1000.0, bucket_ns=100)
        tc_avg = series.subcore_avg_pct['tensor_core']
        tc_max = series.subcore_max_pct['tensor_core']
        # Physical utilization MUST NEVER exceed 100%!
        self.assertLessEqual(max(tc_avg), 100)
        self.assertLessEqual(max(tc_max), 100)
        self.assertEqual(tc_avg, (0,) * 3 + (100,) * 12 + (0,))
        q_unit, q_depths = series.shared_metrics['tensor_core_queue_depth']
        self.assertEqual(q_unit, 'ops')
        self.assertEqual(q_depths, (0,) * 3 + (1,) + (2,) * 5 + (1,) * 6 + (0,))

    def test_tid_mask_single_lane_expect_tx_and_cold_mbarrier_retry(self) -> None:
        # Mirrors CUTLASS/FA3 idiom: S2R SR_TID.X -> LOP3 & 0x7f -> ISETP.NE P3, R6, RZ -> @!P3 expect_tx(0x8000),
        # across an out-of-line cold NANOSLEEP.SYNCS + PHASECHK retry block returning to the merge label.
        insns = [
            make_inst(0x00, 'S2R', 'S2R R0, SR_TID.X', writes=frozenset({'R0'})),
            make_inst(0x10, 'LOP3.LUT', 'LOP3.LUT R6, R0, 0x7f, RZ, 0xc0, !PT', reads=frozenset({'R0'}), writes=frozenset({'R6'})),
            # Wait span [0x20, 0x50): TRYWAIT -> ISETP -> @!P4 BRA cold (0x90)
            make_inst(0x20, 'SYNCS.PHASECHK.TRANS64.TRYWAIT', 'SYNCS.PHASECHK.TRANS64.TRYWAIT P4, [R16+URZ+0x28840], R13',
                      writes=frozenset({'P4'})),
            make_inst(0x30, 'ISETP.NE.AND', 'ISETP.NE.AND P3, PT, R6, RZ, PT', reads=frozenset({'R6'}), writes=frozenset({'P3'})),
            replace(make_inst(0x40, 'BRA', '@!P4 BRA 0x90', predicate='!P4', reads=frozenset({'P4'}), flow='branch'), target=0x90),
            # Issue span [0x50, 0x80): merge point -> @!P3 expect_tx(32768) + UTMALDG
            make_inst(0x50, 'IMAD.MOV.U32', '@!P3 IMAD.MOV.U32 R3, RZ, RZ, 0x8000', predicate='!P3', reads=frozenset({'P3'}), writes=frozenset({'R3'})),
            make_inst(0x60, 'SYNCS.ARRIVE.TRANS64', '@!P3 SYNCS.ARRIVE.TRANS64 RZ, [R16+URZ+0x28830], R3',
                      predicate='!P3', reads=frozenset({'P3', 'R16', 'R3'})),
            make_inst(0x70, 'UTMALDG.4D', 'UTMALDG.4D [UR16], [UR26], desc[UR34]'),
            make_inst(0x80, 'EXIT', 'EXIT', flow='exit'),
            # Out-of-line cold retry block [0x90, 0xd0) looping back to 0x90 and exiting to 0x50!
            make_inst(0x90, 'SYNCS.PHASECHK.TRANS64.TRYWAIT', 'SYNCS.PHASECHK.TRANS64.TRYWAIT P4, [R16+URZ+0x28840], R13',
                      writes=frozenset({'P4'})),
            make_inst(0xa0, 'NANOSLEEP.SYNCS', '@!P4 NANOSLEEP.SYNCS 0x989680', predicate='!P4', reads=frozenset({'P4'})),
            replace(make_inst(0xb0, 'BRA', '@!P4 BRA 0x90', predicate='!P4', reads=frozenset({'P4'}), flow='branch'), target=0x90),
            replace(make_inst(0xc0, 'BRA', 'BRA 0x50', flow='branch'), target=0x50),
        ]
        wait_prof = profile_sm90_span('tma_wait', insns, 0x20, 0x50)
        self.assertEqual(wait_prof.mbarrier_phase, 'sync_wait:mbarrier')

        issue_prof = profile_sm90_span('tma_issue', insns, 0x50, 0x80)
        exp_op = next(op for op in issue_prof.tma_ops if op.kind == 'expect_tx')
        self.assertEqual(exp_op.logical_bytes, 32768)
        self.assertEqual(exp_op.guard_status, 'tid_single_lane')
        self.assertEqual(exp_op.tid_mask_match, (0x7f, 0))
        # Round-trip JSON preserves tid_mask_match cleanly.
        roundtrip = SpanWorkProfile.from_dict(issue_prof.to_dict())
        rt_op = next(op for op in roundtrip.tma_ops if op.kind == 'expect_tx')
        self.assertEqual(rt_op.tid_mask_match, (0x7f, 0))
        # Warp 0 executes 1 lane (32768 B); Warp 1 executes 0 lanes (0 B); 2D CTA falls back to None (unknown).
        self.assertEqual(rt_op.observed_bytes_for_warp(0, block_is_1d=True), 32768)
        self.assertEqual(rt_op.observed_bytes_for_warp(1, block_is_1d=True), 0)
        self.assertEqual(rt_op.observed_bytes_for_warp(4, block_is_1d=True), 32768)
        self.assertIsNone(rt_op.observed_bytes_for_warp(0, block_is_1d=False))

        profs = {'tma_wait': wait_prof, 'tma_issue': issue_prof}
        spans = [
            MeasuredSpan(0, (0, 0, 0), 0, 'tma_wait', 1000, 1800, 800, 0),
            MeasuredSpan(0, (0, 0, 0), 0, 'tma_issue', 1800, 1900, 100, 0),
            MeasuredSpan(0, (0, 0, 0), 1, 'tma_issue', 1800, 1900, 100, 0),
        ]
        hw_1d = analyze_hardware_trace(spans, profs, clock_mhz=1000.0, block_is_1d=True)
        mem_1d = cast(dict[str, object], hw_1d['device_memory'])
        self.assertEqual(mem_1d['known_read_bytes'], 32768)
        self.assertEqual(mem_1d['known_expect_tx_bytes'], 32768)
        phases = cast(dict[str, dict[str, object]], hw_1d['phases'])
        self.assertEqual(phases['tma_wait']['diagnosis'], 'sync_wait:mbarrier')

        hw_2d = analyze_hardware_trace(spans, profs, clock_mhz=1000.0, block_is_1d=False)
        mem_2d = cast(dict[str, object], hw_2d['device_memory'])
        self.assertEqual(mem_2d['known_read_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
else:
    pass
