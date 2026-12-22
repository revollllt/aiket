"""CUPTI injector build and selection of the original kernel."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import patch

from aiket.runtime.profile import build_injector_library, run_standalone_profile
from tests.fixtures.cubin import spliced_fixture


class InjectorBuildTests(unittest.TestCase):
    def test_injector_link_flags_and_cache(self) -> None:
        version_script = Path(__file__).resolve().parents[2] / 'aiket/runtime/aiket_inject.map'
        static_flags = {'-static-libstdc++', '-static-libgcc', '-Wl,--exclude-libs,ALL'}
        with (tempfile.TemporaryDirectory() as directory,
              mock.patch('aiket.runtime.profile._locate_cuda_home') as home,
              mock.patch('aiket.runtime.profile._locate_cupti_paths') as cupti,
              mock.patch('aiket.runtime.profile.shutil.which') as compiler,
              mock.patch('aiket.runtime.profile.os.replace', wraps=os.replace) as publish,
              mock.patch('aiket.runtime.profile.subprocess.run') as run):
            cache = Path(directory).resolve()
            toolkit = cache / 'cuda-12.9'
            toolkit.mkdir()
            cuda = cache / 'cuda'
            cuda.symlink_to(toolkit, target_is_directory=True)
            home.return_value = cuda
            cupti.return_value = (cuda / 'extras/CUPTI/include', cuda / 'extras/CUPTI/lib64')
            wrapper = cache / 'ccache'
            wrapper.touch(mode=0o755)
            cxx_link = cache / 'g++'
            cxx_link.symlink_to(wrapper)
            compiler.return_value = str(cxx_link)
            first_archive = cache / 'gcc11.a'
            first_archive.touch()
            archive = cache / 'libstdc++.a'
            archive.symlink_to(first_archive)

            def compile_injector(cmd: list[str], *, check: bool, capture_output: bool = False,
                                 text: bool = False) -> subprocess.CompletedProcess[str]:
                if capture_output:
                    return subprocess.CompletedProcess(cmd, 0, stdout=f'{archive}\n')
                Path(cmd[cmd.index('-o') + 1]).write_bytes(b'injector')
                return subprocess.CompletedProcess(cmd, 0)

            run.side_effect = compile_injector
            static_library = build_injector_library(cache)
            cxx = str(cxx_link)
            probe = mock.call([cxx, '-print-file-name=libstdc++.a'], capture_output=True, text=True, check=True)
            self.assertEqual(run.call_args_list[0], probe)
            static_cmd = run.call_args.args[0]
            self.assertEqual(static_cmd[0], cxx)
            self.assertEqual([arg for arg in static_cmd if arg.startswith(('-I', '-L', '-Wl,-rpath,'))], [
                f'-I{toolkit}/include', f'-I{toolkit}/extras/CUPTI/include',
                f'-L{toolkit}/extras/CUPTI/lib64', f'-Wl,-rpath,{toolkit}/extras/CUPTI/lib64', f'-L{toolkit}/lib64',
            ])
            self.assertIn(f'-Wl,--version-script={version_script}', static_cmd)
            self.assertTrue(static_flags.issubset(static_cmd))
            staging = Path(static_cmd[-1])
            self.assertEqual(staging.parent, cache)
            self.assertTrue(staging.match(f'.{static_library.name}.*.tmp'))
            publish.assert_called_once_with(staging, static_library)
            self.assertFalse(staging.exists())
            self.assertEqual(static_library.read_bytes(), b'injector')

            run.reset_mock()
            home.return_value = toolkit
            self.assertEqual(build_injector_library(cache), static_library)
            self.assertEqual(run.call_args_list, [probe])
            static_library.unlink()
            self.assertEqual(build_injector_library(cache), static_library)
            self.assertNotEqual(publish.call_args.args[0], staging)

            home.return_value = cache / 'cuda-13'
            self.assertNotEqual(build_injector_library(cache), static_library)
            home.return_value = cuda
            cupti.return_value = (cuda / 'include', cuda / 'extras/CUPTI/lib64')
            self.assertNotEqual(build_injector_library(cache), static_library)
            cupti.return_value = (cuda / 'extras/CUPTI/include', cuda / 'extras/CUPTI/lib64')
            second_archive = cache / 'gcc12.a'
            second_archive.touch()
            archive.unlink()
            archive.symlink_to(second_archive)
            self.assertNotEqual(build_injector_library(cache), static_library)

            archive.unlink()
            dynamic_library = build_injector_library(cache)
            self.assertNotEqual(dynamic_library.name, static_library.name)
            dynamic_cmd = run.call_args.args[0]
            self.assertIn(f'-Wl,--version-script={version_script}', dynamic_cmd)
            self.assertTrue(static_flags.isdisjoint(dynamic_cmd))

            compiler.return_value = str(wrapper)
            self.assertNotEqual(build_injector_library(cache), dynamic_library)
            compiler.return_value = cxx
            other_wrapper = cache / 'sccache'
            other_wrapper.touch(mode=0o755)
            cxx_link.unlink()
            cxx_link.symlink_to(other_wrapper)
            self.assertNotEqual(build_injector_library(cache), dynamic_library)

    def test_failed_injector_build_removes_partial_output(self) -> None:
        cuda = Path('/opt/cuda')

        def fail_compile(cmd: list[str], *, check: bool, capture_output: bool = False,
                         text: bool = False) -> subprocess.CompletedProcess[str]:
            if capture_output:
                return subprocess.CompletedProcess(cmd, 0, stdout='libstdc++.a\n')
            Path(cmd[cmd.index('-o') + 1]).write_bytes(b'partial')
            raise subprocess.CalledProcessError(1, cmd)

        with (tempfile.TemporaryDirectory() as directory,
              mock.patch('aiket.runtime.profile._locate_cuda_home', return_value=cuda),
              mock.patch('aiket.runtime.profile._locate_cupti_paths', return_value=(cuda / 'include', cuda / 'lib64')),
              mock.patch('aiket.runtime.profile.shutil.which', return_value='/usr/bin/g++'),
              mock.patch('aiket.runtime.profile.subprocess.run', side_effect=fail_compile)):
            cache = Path(directory)
            with self.assertRaises(subprocess.CalledProcessError):
                build_injector_library(cache)
            self.assertEqual(list(cache.iterdir()), [])


class TargetIdentityTests(unittest.TestCase):
    def test_conflicting_pin_preserves_existing_capture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'ranks').mkdir()
            capture_files = [root / name for name in ('ranks/trace_r0.bin', 'trace.bin', 'launch.json', 'patched.json')]
            for path in capture_files:
                path.write_bytes(b'previous capture')
            meta = root / 'incoming.json'
            for kind in ('kernel', 'cubin'):
                meta.write_text(json.dumps({'kernel': 'demo', 'warp_slab_bytes': 96, 'appended_param_ordinal': 1,
                                            f'original_{kind}_sha256': 'ab' * 32}))
                with (self.subTest(kind=kind),
                      mock.patch.dict('os.environ', {f'AIKET_TARGET_{kind.upper()}_SHA256': 'cd' * 32}, clear=True),
                      self.assertRaisesRegex(ValueError, f'Explicit {kind} SHA-256')):
                    run_standalone_profile(root / 'p.cubin', meta, ['demo'], out_dir=root)
                self.assertTrue(all(path.read_bytes() == b'previous capture' for path in capture_files))

    def test_profile_selects_original_cubin_digest_from_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            meta = root / 'patched.json'
            patched, splice_report = spliced_fixture()
            (root / 'patched.cubin').write_bytes(patched)
            report = {key: splice_report[key] for key in ('kernel', 'warp_slab_bytes', 'appended_param_ordinal')}
            source, kernel, pin = 'AB' * 32, 'CD' * 32, 'ef' * 32
            for fields, pinned, expected_kernel, expected_source in (
                ({}, None, None, None),
                ({'original_cubin_sha256': source}, None, None, source.lower()),
                ({'original_cubin_sha256': source, 'original_kernel_sha256': None}, None, None, source.lower()),
                ({'original_cubin_sha256': source, 'original_kernel_sha256': kernel}, None, kernel.lower(), None),
                ({'original_cubin_sha256': source, 'original_kernel_sha256': kernel}, pin, kernel.lower(), pin),
            ):
                inherited = {'AIKET_TARGET_CUBIN_SHA256': pinned} if pinned else {}
                with self.subTest(fields=fields, pinned=pinned):
                    meta.write_text(json.dumps({**report, **fields}))
                    with (patch.dict('os.environ', inherited, clear=True),
                          patch('aiket.runtime.profile.build_injector_library', return_value=root / 'inject.so'),
                          patch('aiket.runtime.profile.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'target')) as run,
                          self.assertRaises(subprocess.CalledProcessError)):
                        run_standalone_profile(root / 'patched.cubin', meta, ['target'], out_dir=root)
                    env = run.call_args.kwargs['env']
                    self.assertEqual(env.get('AIKET_TARGET_KERNEL_SHA256'), expected_kernel)
                    self.assertEqual(env.get('AIKET_TARGET_CUBIN_SHA256'), expected_source)
