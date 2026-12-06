"""Clock alignment and Perfetto export from independent binary GPU captures."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import cast
import unittest

from aiket.decode import Capture, align_trace_clocks, summarize_captures, summarize_standalone_buffer
from aiket.pftrace import write_aligned_captures, write_merged_pftrace


class MultiGpuMergeTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.captures: list[Capture] = []
        self.summaries: list[dict[str, object]] = []
        report = dict(kernel='dispatch', capacity_per_warp=4, warp_slab_bytes=64,
                      warp_header_bytes=32, warp_record_bytes=8, sites=[
                          dict(site_id=1, name='comm', phase='start', payload_register=1),
                          dict(site_id=2, name='comm', phase='end')])
        for rank, gpu_start, span, duration, host_start in (
            (0, 50_000_000_000, 200_000, 100_000, 1_000_000_000),
            (1, 37_655_000_000, 300_000, 200_000, 1_000_150_000),
        ):
            rank_dir = self.root / f'rank{rank}'
            rank_dir.mkdir()
            launch = dict(rank=rank, device=rank, hostname='node', grid=[1, 1, 1], block=[32, 1, 1],
                          host_launch_monotonic_ns=host_start - 10_000, host_sync_monotonic_ns=host_start + span)
            raw = bytearray(64)
            struct.pack_into('<QIIQII', raw, 0, gpu_start, 100, 7, gpu_start + span, 100 + span, 48)
            struct.pack_into('<IIII', raw, 32, (1100 << 6) | 1, rank, ((1100 + duration) << 6) | 2, 0)
            (rank_dir / 'trace.bin').write_bytes(raw)
            (rank_dir / 'launch.json').write_text(json.dumps(launch))
            (rank_dir / 'patched.json').write_text(json.dumps(report))
            self.captures.append(Capture.from_dir(rank_dir))
            self.summaries.append(summarize_standalone_buffer(raw, report, grid=(1, 1, 1), block=(32, 1, 1),
                                                              launch_meta=launch))

    def test_host_alignment_and_pooled_statistics(self) -> None:
        aligned = align_trace_clocks(self.summaries)
        self.assertEqual(aligned['align_resolved'], 'host_sync')
        self.assertTrue(aligned['same_host'])
        self.assertEqual([(rank['aligned_start_ns'], rank['aligned_end_ns'], rank['host_bracket_slack_ns'])
                          for rank in aligned['ranks']], [(0, 200_000, 10_000), (150_000, 450_000, 10_000)])
        merged = summarize_captures(self.captures)
        self.assertEqual(merged['combined_phase_stats']['comm'], dict(
            count=2, median_ns=200_000, p95_ns=200_000, min_ns=100_000, max_ns=200_000,
            rank_median_min_ns=100_000, rank_median_max_ns=200_000, straggler_ratio=2.0))
        for source, rank in zip(self.summaries, merged['ranks']):
            self.assertEqual(rank['total_ranges'], 1)
            self.assertEqual(rank['phase_stats'], source['phase_stats'])
            self.assertNotIn('ranges', rank)

    def test_hardware_replay_keeps_rank_windows_and_work_separate(self) -> None:
        captures: list[Capture] = []
        for rank, capture in enumerate(self.captures):
            profile = dict(name='comm', start_pc=0, end_pc=32, confidence='exact_bb', instruction_count=2,
                           unit_work={'vec.fma': 8.0 * (rank + 1)})
            captures.append(Capture(capture.path, dict(capture.report, span_profiles={'comm': profile}), capture.launch))
        summary = summarize_captures(captures, include_hw=True)
        output = self.root / 'merged-hw.pftrace'
        write_aligned_captures(captures, summary, output, hw_view=True)
        packets = output.read_bytes()
        for rank, row in enumerate(cast(list[dict[str, object]], summary['ranks'])):
            hw = cast(dict[str, object], row['hardware_analysis'])
            sm = cast(dict[str, object], hw['representative_sm'])
            units = cast(dict[str, dict[str, object]], sm['units'])
            self.assertEqual((hw['analyzed_sms'], sm['sm_id'], sm['window_ns']), (1, 7, 100000 * (rank + 1)))
            self.assertEqual(units['vec.fma']['total_work'], 8.0 * (rank + 1))
            self.assertEqual(row['aligned_start_ns'], rank * 150000)
            self.assertIn(f'Rank {rank} SM 7 [Hardware:'.encode(), packets)
        self.assertEqual(packets.count(b'vec.fma (4-SMSP avg %)'), 2)

    def test_auto_clock_selection(self) -> None:
        first, second = [dict(summary['launch_meta']) for summary in self.summaries]
        second['host_launch_monotonic_ns'] -= 100_000_000
        inputs = [dict(summary, launch_meta=launch) for summary, launch in zip(self.summaries, (first, second))]
        loose = align_trace_clocks(inputs)
        self.assertEqual(loose['align_resolved'], 'launch_start')
        self.assertEqual([rank['aligned_start_ns'] for rank in loose['ranks']], [0, 0])
        second['hostname'] = 'remote'
        self.assertEqual(align_trace_clocks(inputs)['align_resolved'], 'launch_start')
        first.update(host_sync_realtime_ns=2_000_200_000, host_launch_realtime_ns=2_000_000_000)
        second.update(host_sync_realtime_ns=2_000_340_000, host_launch_realtime_ns=2_000_040_000)
        remote = align_trace_clocks(inputs)
        self.assertFalse(remote['same_host'])
        self.assertIn('CLOCK_REALTIME', remote['align_reason'])
        self.assertEqual(remote['ranks'][1]['aligned_start_ns'], 40_000)

    def test_cli_and_writer_share_binary_timeline(self) -> None:
        dirs = [capture.path.parent for capture in self.captures]
        output = self.root / 'merged.pftrace'
        compressed = self.root / 'api.pftrace.gz'
        summary_path = self.root / 'merged_summary.json'
        for mode, starts in (('auto', [0, 150_000]), ('none', [50_000_000_000, 37_655_000_000]),
                             ('global_timer', [12_345_000_000, 0])):
            with self.subTest(align=mode):
                summary = write_merged_pftrace(dirs, compressed, align=mode)
                self.assertEqual([rank['aligned_start_ns'] for rank in summary['ranks']], starts)
                proc = subprocess.run([sys.executable, '-m', 'aiket', 'merge', *dirs, '-o', output,
                                       '--align', mode, '--summary', summary_path],
                                      check=True, capture_output=True, text=True)
                self.assertIn('2.00x', proc.stdout)
                self.assertEqual(json.loads(summary_path.read_text()), summary)
                self.assertEqual(output.read_bytes(), gzip.decompress(compressed.read_bytes()))
                self.assertIn(b'Rank 1 SM 7', output.read_bytes())
        invalid = subprocess.run([sys.executable, '-m', 'aiket', 'merge', summary_path, '-o', output],
                                 capture_output=True, text=True)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('expected a binary capture directory', invalid.stderr)
