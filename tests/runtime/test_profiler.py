"""Exercise the wrapper boundary without a CUDA device or installed toolkit."""
from __future__ import annotations

import ctypes as ct
import struct
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import Mock, patch

from aiket import Profiler
from aiket.instrumentation.source import instrument_source
from aiket.placement.lines import resolve_line_sites_from_listing, scan_source_markers
from aiket.timeline.capture import Capture
from examples.mla_decode.run import _cpu_reference, check_capture, run_mla
from examples.mla_decode.wrapper import MLADecodeWrapper
from tests.fixtures.capture import warp_slab
from tests.fixtures.cubin import spliced_fixture, two_instruction_cubin
from tests.fixtures.sass import source_listing


class DirectLaunchTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cubin = self.root / 'original.cubin'
        # The synthetic fixture's dummy parameter uses bits 18..31 for the byte count.
        self.cubin.write_bytes(two_instruction_cubin().replace(
            struct.pack('<BBHIHHI', 4, 23, 12, 0, 0, 0, 8),
            struct.pack('<BBHIHHI', 4, 23, 12, 0, 0, 0, 8 << 18)))
        self.cuda = Mock()
        self.cuda.cuModuleLoadData.return_value = 0
        self.cuda.cuModuleUnload.return_value = 0
        self.cuda.cuLaunchKernel.return_value = 0
        self.cuda.cuMemsetD8Async.return_value = 0
        self.cuda.cuMemFree_v2.return_value = 0
        self.cuda.cuStreamSynchronize.return_value = 0

        def get_function(target: ct.c_void_p, module: ct.c_void_p, name: bytes) -> int:
            ct.cast(target, ct.POINTER(ct.c_void_p))[0] = 42
            return 0

        self.cuda.cuModuleGetFunction.side_effect = get_function
        driver = patch('aiket.profiler.ct.CDLL', return_value=self.cuda)
        driver.start()
        self.addCleanup(driver.stop)

    def test_uninstrumented_loads_original_without_recording(self) -> None:
        with Profiler(self.cubin, kernel='kernel', grid=(1, 1, 1), block=(32, 1, 1)) as profiler:
            self.assertEqual(self.cuda.cuModuleLoadData.call_args.args[1], self.cubin.read_bytes())
            profiler.launch(ct.c_uint64(17))
            self.assertEqual(len(self.cuda.cuLaunchKernel.call_args.args[9]), 1)
            self.cuda.cuMemAlloc_v2.assert_not_called()
            self.cuda.cuMemsetD8Async.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'argument sizes'):
                profiler.launch(ct.c_int32(17))
            with self.assertRaisesRegex(RuntimeError, 'use_profiler'):
                profiler.export_trace(self.root / 'trace.pftrace')
        self.cuda.cuModuleUnload.assert_called_once()

    def test_clears_before_every_launch_and_invalidates_stale_capture(self) -> None:
        source = self.root / 'kernel.cu'
        source.write_text('enum class E { mark };\nAIKET_INSTANT(E::mark);\n')
        binary, report = spliced_fixture(capacity=11)
        binary = binary.replace(struct.pack('<BBHIHHI', 4, 23, 12, 0, 0, 0, 8),
                                struct.pack('<BBHIHHI', 4, 23, 12, 0, 0, 0, 8 << 18))
        slab = report['warp_slab_bytes']
        self.assertEqual(slab, 128)

        def allocate(target: ct.c_void_p, size: ct.c_size_t) -> int:
            self.assertEqual(size.value, 255)
            ct.cast(target, ct.POINTER(ct.c_uint64))[0] = 4097
            return 0

        def download(target: ct.Array[ct.c_char], address: ct.c_uint64, size: ct.c_size_t) -> int:
            self.assertEqual(address.value, 4224)
            self.assertEqual(size.value, slab)
            target.raw = warp_slab(12, 4, (100, 10), (200, 210), [(1, 65, 0)])
            return 0

        def splice(image: object, sites: object, config: object, output: Path, metadata: Path) -> dict[str, object]:
            self.assertEqual(cast(dict[str, object], config)['probe_schedule'], 'sink')
            output.write_bytes(binary)
            return report

        self.cuda.cuMemAlloc_v2.side_effect = allocate
        self.cuda.cuMemcpyDtoH_v2.side_effect = download
        path = self.root / 'out' / 'trace.pftrace'
        with patch('aiket.profiler.resolve_sites', return_value=(None, {'kernel': 'kernel'})), \
             patch('aiket.profiler.splice_plan', side_effect=splice), \
             Profiler(self.cubin, kernel='kernel', source=source, grid=(1, 1, 1), block=(32, 1, 1),
                      use_profiler=True, capacity=11, stream=9, probe_schedule='sink') as profiler:
            self.assertEqual(self.cuda.cuModuleLoadData.call_args.args[1], binary)
            for _ in range(2):
                profiler.launch(ct.c_uint64(17))
            calls = [call[0] for call in self.cuda.method_calls if call[0] in ('cuMemsetD8Async', 'cuLaunchKernel')]
            self.assertEqual(calls, ['cuMemsetD8Async', 'cuLaunchKernel'] * 2)
            launch = self.cuda.cuLaunchKernel.call_args.args
            self.assertEqual((launch[8].value, len(launch[9])), (9, 2))
            self.assertEqual(self.cuda.cuMemsetD8Async.call_args.args[-1].value, 9)
            summary = profiler.export_trace(path, capture_dir=path.parent)
            self.assertEqual(summary['total_events'], 1)
            self.assertTrue(path.stat().st_size)
            self.assertTrue((path.parent / 'sites.json').exists())
            with Capture.from_dir(path.parent).scan() as scan:
                self.assertEqual(next(scan.warps()).event_count, 1)
            with self.assertRaises(FileExistsError):
                profiler.export_trace(path, capture_dir=path.parent)
            profiler.reset_profiler()
            with self.assertRaises(RuntimeError):
                profiler.export_trace(path)
            profiler.launch(ct.c_uint64(17))
            self.cuda.cuLaunchKernel.return_value = 1
            with self.assertRaisesRegex(RuntimeError, 'cuLaunchKernel'):
                profiler.launch(ct.c_uint64(17))
            with self.assertRaisesRegex(RuntimeError, 'use_profiler'):
                profiler.export_trace(path)
        self.assertEqual(self.cuda.cuMemFree_v2.call_args.args[0].value, 4097)
        self.cuda.cuModuleUnload.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            profiler.reset_profiler()

    def test_mla_only_changes_the_profile_flag(self) -> None:
        calls = []
        for enabled in (False, True):
            output = self.root / 'capture'
            with patch('examples.mla_decode.run.MLADecodeWrapper') as constructor, \
                 patch('examples.mla_decode.run.check_capture') as verify:
                wrapper = constructor.return_value.__enter__.return_value
                wrapper.run.side_effect = lambda q, k, v, pages: _cpu_reference(q, k, v, pages, 2, 3, 128)
                run_mla(self.cubin, blocks=2, num_kv=3, use_profiler=enabled, out_dir=output)
                constructor.assert_called_once_with(self.cubin)
                wrapper.plan.assert_called_once_with(blocks=2, num_kv=3, use_profiler=enabled, nvcc_command=None,
                                                     probe_schedule='immediate')
                self.assertEqual(wrapper.run.call_count, 2)
                self.assertEqual(*wrapper.run.call_args_list)
                calls.append(wrapper.run.call_args_list)
                if enabled:
                    wrapper.export_trace.assert_called_once_with(output / 'trace.pftrace', capture_dir=output)
                    verify.assert_called_once_with(output, 2, 3)
                else:
                    wrapper.export_trace.assert_not_called()
                    verify.assert_not_called()
        self.assertEqual(*calls)

    def test_launch_arguments_cannot_wrap(self) -> None:
        for grid, shared in [((1 << 32, 1, 1), 0), ((1, 1, 1), -1), ((1, 1, 1), 1 << 32)]:
            with self.assertRaisesRegex(ValueError, 'unsigned 32-bit'):
                Profiler(self.cubin, kernel='kernel', grid=grid, block=(32, 1, 1), shared_bytes=shared)
        with self.assertRaisesRegex(ValueError, 'global thread index'):
            Profiler(self.cubin, kernel='kernel', grid=(1 << 27, 2, 1), block=(32, 1, 1), use_profiler=True)
        self.cuda.cuModuleLoadData.assert_not_called()

    def test_mla_failed_replan_cannot_reuse_freed_allocations(self) -> None:
        for operation in ('cuInit', 'cuDeviceGet', 'cuCtxCreate_v2', 'cuCtxDestroy_v2'):
            self.cuda.configure_mock(**{operation + '.return_value': 0})
        self.cuda.cuMemAlloc_v2.side_effect = [0] * 6 + [2]
        with patch('examples.mla_decode.wrapper.Profiler') as profiler, MLADecodeWrapper(self.cubin) as wrapper:
            wrapper.plan(blocks=1, num_kv=1)
            with self.assertRaisesRegex(RuntimeError, 'cuMemAlloc'):
                wrapper.plan(blocks=2, num_kv=22, use_profiler=True)
            self.assertGreaterEqual(profiler.call_args.kwargs['capacity'], 6 * 22 + 2)
            self.assertEqual(self.cuda.cuMemFree_v2.call_count, 6)
            with self.assertRaisesRegex(RuntimeError, 'plan'):
                wrapper.run([], [], [], [])
            with self.assertRaisesRegex(RuntimeError, 'plan'):
                wrapper.reset_profiler()
            self.cuda.cuMemcpyHtoD_v2.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            wrapper.plan(blocks=1, num_kv=1)

    def test_bad_mla_input_cannot_export_warmup(self) -> None:
        for operation in ('cuInit', 'cuDeviceGet', 'cuCtxCreate_v2', 'cuCtxDestroy_v2', 'cuMemAlloc_v2',
                          'cuMemcpyHtoD_v2', 'cuMemsetD8_v2', 'cuMemcpyDtoH_v2'):
            self.cuda.configure_mock(**{operation + '.return_value': 0})
        with patch('examples.mla_decode.wrapper.Profiler') as profiler, MLADecodeWrapper(self.cubin) as wrapper:
            wrapper.plan(blocks=1, num_kv=1, use_profiler=True)
            data = [0.25] * 128
            wrapper.run(data, data, data, [0])
            with self.assertRaisesRegex(ValueError, 'Page index'):
                wrapper.run(data, data, data, [1])
            with self.assertRaisesRegex(RuntimeError, 'successful MLA run'):
                wrapper.export_trace(self.root / 'trace.pftrace')
            profiler.return_value.__enter__.return_value.export_trace.assert_not_called()

    def test_mla_epilogue_includes_the_store_before_exit(self) -> None:
        source = Path(__file__).resolve().parents[2] / 'examples/mla_decode/mla_decode.cu'
        ranges, _ = scan_source_markers([source])
        epilogue = ranges[-1]
        store_line, = [i for i, line in enumerate(source.read_text().splitlines(), 1)
                       if line.strip().startswith('out[')]
        self.assertLess(epilogue.start_line, store_line)
        self.assertLess(store_line, epilogue.end_line)
        shadow, _ = instrument_source(source, 'mla_decode_kernel')
        self.assertLess(shadow.index('AIKET_MARK(7)'), shadow.index('out['))
        self.assertLess(shadow.index('out['), shadow.index('AIKET_MARK(8)'))
        for exit_line in (store_line, epilogue.end_line + 1):
            listing = source_listing(source, [
                (store_line - 1, 'FMUL R2, R4, R5'), (store_line, 'STG.E [R8.64], R2'), (exit_line, 'EXIT'),
            ], 'mla_decode_kernel')
            plan = resolve_line_sites_from_listing(listing, 'mla_decode_kernel', b'', ranges=[epilogue])
            sites = cast(list[dict[str, object]], plan['sites'])
            self.assertEqual([s['original_pc'] for s in sites], [0, 32])

    def test_mla_source_and_offline_acceptance(self) -> None:
        source = Path(__file__).resolve().parents[2] / 'examples/mla_decode/mla_decode.cu'
        ranges, points = scan_source_markers([source])
        shadow, markers = instrument_source(source, 'mla_decode_kernel')
        self.assertEqual([s.name for s in ranges], ['qk_scores', 'softmax_weights', 'pv_reduce', 'normalize_output'])
        lines = source.read_text().splitlines()
        for scope, step in zip(ranges[:3], ['s_scores[tid] = score', 's_scores[tid] = p', 'acc = acc * alpha'], strict=True):
            body = '\n'.join(lines[scope.start_line:scope.end_line - 1])
            self.assertLess(body.index(step), body.index('__syncthreads()'))
            self.assertEqual(scope.start_payload_expr, 'kv')
        self.assertIn('acc / (l_i +', '\n'.join(lines[ranges[-1].start_line:ranges[-1].end_line - 1]))
        self.assertEqual(points, [])
        self.assertNotIn('AIKET_BEGIN(', shadow)
        self.assertEqual([marker.phase for marker in markers], ['start', 'end'] * 4)
        from aiket.analysis.decode import write_json
        sites = [{'name': m.name, 'phase': m.phase, 'site_id': i, 'has_payload': m.payload is not None}
                 for i, m in enumerate(markers, 1)]
        write_json(self.root / 'patched.json', {
            'kernel': 'mla_decode_kernel', 'warp_header_bytes': 32, 'warp_record_bytes': 8,
            'warp_slab_bytes': 544, 'capacity_per_warp': 64, 'sites': sites,
        })
        for blocks, kv in ((16, 8), (2, 3)):
            write_json(self.root / 'launch.json', {'grid': [blocks, 1, 1], 'block': [128, 1, 1]})
            events = [(i, 20 + 10 * j + i, j) for j in range(kv) for i in range(1, 7)]
            slab = warp_slab(64, 3, (1000, 10), (1200, 210), [*events, (7, 150, 0), (8, 170, 0)])
            (self.root / 'trace.bin').write_bytes(slab * blocks * 4)
            check_capture(self.root, blocks, kv)
            with self.assertRaisesRegex(ValueError, 'KV sequence'):
                check_capture(self.root, blocks, kv + 1)
            # Valid event order cannot rescue ambiguous clocks or inconsistent CTA placement.
            for sm, end, reason in [(3, 100_000_000, 'ambiguous'), (4, 210, 'multiple SMs')]:
                with self.subTest(sm=sm, end=end):
                    bad = warp_slab(64, sm, (1000, 10), (990 + end, end), [*events, (7, 150, 0), (8, 170, 0)])
                    (self.root / 'trace.bin').write_bytes(bad + slab * (blocks * 4 - 1))
                    with self.assertRaisesRegex(ValueError, reason):
                        check_capture(self.root, blocks, kv)
            collapsed = warp_slab(64, 3, (1000, 10), (1200, 210), [*events, (7, 150, 0), (8, 150, 0)])
            (self.root / 'trace.bin').write_bytes(collapsed * blocks * 4)
            with self.assertRaisesRegex(ValueError, 'KV sequence'):
                check_capture(self.root, blocks, kv)
            late = warp_slab(64, 3, (1000, 10), (1200, 210), [*events, (7, 150, 0), (8, 211, 0)])
            (self.root / 'trace.bin').write_bytes(late * blocks * 4)
            with self.assertRaisesRegex(ValueError, 'exit clock'):
                check_capture(self.root, blocks, kv)
            # Same global exit tick, later SM exit. The previous event now fits.
            skewed = warp_slab(64, 3, (1000, 10), (1200, 230), [*events, (7, 150, 0), (8, 211, 0)])
            (self.root / 'trace.bin').write_bytes(skewed + slab * (blocks * 4 - 1))
            check_capture(self.root, blocks, kv)
        # Reject early or incomplete epilogues and crossed endpoints.
        for order in ([7, 8, 1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7], [1, 3, 2, 4, 5, 6, 7, 8]):
            slab = warp_slab(64, 3, (1000, 10), (1200, 210),
                             [(site, 20 + j, 0) for j, site in enumerate(order)])
            (self.root / 'trace.bin').write_bytes(slab * 8)
            with self.assertRaisesRegex(ValueError, 'KV sequence'):
                check_capture(self.root, 2, 1)
