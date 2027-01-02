"""Check the injector's portable cubin digest against the Python splice report hash."""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from aiket.isa.elf import kernel_identity_sha256, kernel_identity_stream
from aiket.runtime.profile import _locate_cupti_paths
from tests.fixtures.cubin import identity_fixture, spliced_fixture


class InjectorDigestTests(unittest.TestCase):
    def test_launch_owner_and_recycled_handle(self) -> None:
        cuda = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda'))
        includes = [cuda / 'include', cuda / 'extras/CUPTI/include']
        if not any((path / 'cupti.h').is_file() for path in includes):
            raise unittest.SkipTest('CUDA/CUPTI headers required for host callback harness')
        compiler = shutil.which('c++')
        if compiler is None:
            raise unittest.SkipTest('C++17 compiler required for host callback harness')
        source = Path(__file__).with_name('test_injector_resolver.cpp')
        strip_unused = '-Wl,-dead_strip' if sys.platform == 'darwin' else '-Wl,--gc-sections'
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'resolver'
            flags = [flag for path in includes if path.is_dir() for flag in ('-isystem', str(path))]
            libraries: list[str] = []
            if sys.platform == 'linux':
                # Sampling callbacks retain CUPTI references even with section GC.
                # The host harness runs without an installed driver on build nodes.
                _, cupti = _locate_cupti_paths(cuda)
                stub = (cuda / 'lib64/stubs/libcuda.so').resolve(strict=True)
                (binary.parent / 'libcuda.so.1').symlink_to(stub)
                libraries = [str(stub), str(cupti / 'libcupti.so'), f'-Wl,-rpath,$ORIGIN:{cupti}']
                # CUPTI parameter aggregates initialize structSize and zero the remaining fields.
                flags.append('-Wno-missing-field-initializers')
            subprocess.run([compiler, '-std=c++17', '-O2', '-pthread', '-Wall', '-Wextra', '-Werror',
                            '-ffunction-sections', '-fdata-sections', *flags, str(source), strip_unused, *libraries,
                            '-o', str(binary)], check=True)
            cubin = Path(directory) / 'lazy.cubin'
            cubin.write_bytes(identity_fixture(0x47, 'sibling'))
            for arch, cta_dims in ((90, (32, 1, 1)), (120, None)):
                for match_mode in ('exact', 'substr'):
                    with self.subTest(arch=arch, cta_dims=cta_dims, match_mode=match_mode):
                        patched, report = spliced_fixture(arch, cta_dims)
                        self.assertEqual(report['warp_slab_bytes'], 552)
                        splice_path = Path(directory) / 'patched.cubin'
                        splice_path.write_bytes(patched)
                        subprocess.run(
                            [str(binary), str(Path(directory) / 'patched.json'), str(cubin), str(splice_path), match_mode],
                            check=True,
                        )

    def test_digest_matches_hashlib_at_block_and_padding_boundaries(self) -> None:
        compiler = shutil.which('c++')
        if compiler is None:
            raise unittest.SkipTest('C++17 compiler required for the injector digest test')
        include_dir = Path(__file__).resolve().parents[2] / 'aiket' / 'runtime'
        source = """
#include "sha256.h"
#include <iostream>
#include <iterator>
#include <vector>
int main() {
    std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(std::cin), {}};
    std::cout << aiket::sha256(bytes.data(), bytes.size());
}
"""
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'digest'
            subprocess.run([compiler, '-std=c++17', '-O2', '-I', str(include_dir), '-x', 'c++', '-', '-o', str(binary)],
                           input=source, text=True, check=True)
            for size in (0, 3, 55, 56, 63, 64, 65, 4096):
                with self.subTest(size=size):
                    image = bytes(i % 256 for i in range(size))
                    result = subprocess.run([str(binary)], input=image, capture_output=True, check=True)
                    self.assertEqual(result.stdout.decode(), hashlib.sha256(image).hexdigest())

    def test_kernel_identity_stream_matches_cpp(self) -> None:
        compiler = shutil.which('c++')
        if compiler is None:
            raise unittest.SkipTest('C++17 compiler required for ELF identity parity')
        driver = """
#include "kernel_identity.h"
#include "sha256.h"
#include <iostream>
#include <iterator>
int main() {
    std::string image{std::istreambuf_iterator<char>(std::cin), {}};
    auto stream = aiket::kernel_identity_stream(image, "kernel");
    if (!stream) return 2;
    std::cout << aiket::sha256(reinterpret_cast<const uint8_t*>(stream->data()), stream->size()) << *stream;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'identity'
            headers = Path(__file__).resolve().parents[2] / 'aiket' / 'runtime'
            subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(headers), '-x', 'c++',
                            '-', '-o', str(binary)], input=driver, text=True, check=True)
            original = identity_fixture(0x4f, 'sibling_a')
            equivalent = identity_fixture(0x47, 'sibling_b')
            self.assertNotEqual(hashlib.sha256(original).digest(), hashlib.sha256(equivalent).digest())
            reference = kernel_identity_sha256(original, 'kernel')
            self.assertIsNotNone(reference)
            cases = [('original', original), ('equivalent', equivalent)]
            cases.extend((field, identity_fixture(0x4f, 'sibling_a', field)) for field in (
                'text', 'constant0', 'constant2', 'absent_constant2', 'shared', 'kparam', 'regs', 'stack', 'cluster',
                'duplicate_rela_text', 'duplicate_rela_nv.constant0', 'duplicate_rela_nv.constant2',
                'reloc_name', 'reloc_info', 'externs', 'unknown_section', 'bad_bank', 'bad_attrs', 'no_regs',
            ))
            for field, image in cases:
                with self.subTest(field=field):
                    stream = kernel_identity_stream(image, 'kernel')
                    actual = subprocess.run([str(binary)], input=image, capture_output=True)
                    if field.startswith('duplicate_rela_') or field in ('reloc_name', 'reloc_info', 'externs', 'unknown_section', 'bad_bank',
                                 'bad_attrs', 'no_regs'):
                        self.assertIsNone(stream)
                        self.assertEqual(actual.returncode, 2)
                    else:
                        self.assertIsNotNone(stream)
                        assert stream is not None
                        digest = hashlib.sha256(stream).hexdigest()
                        self.assertEqual(actual.returncode, 0)
                        self.assertEqual(actual.stdout, digest.encode() + stream)
                        self.assertEqual(digest == reference, field in ('original', 'equivalent'))

    def test_init_slab_bytes_matches_cpp_for_standard_and_compact_modes(self) -> None:
        compiler = shutil.which('c++')
        if compiler is None:
            raise unittest.SkipTest('C++17 compiler required for init_slab_bytes parity')
        from dataclasses import replace
        from aiket.isa.elf import Cubin
        from aiket.isa import Control
        from aiket.isa.emit import encode_exit, encode_uisetp_ge_u32_imm
        from aiket.placement.sites import StandaloneSite
        from aiket.instrumentation.standalone import init_slab_bytes, splice_standalone_sm_clock

        driver = """
#include "kernel_identity.h"
#include <iostream>
#include <iterator>
int main() {
    std::string image{std::istreambuf_iterator<char>(std::cin), {}};
    auto slab = aiket::CubinView(image).init_slab_bytes("kernel");
    if (!slab) return 2;
    std::cout << *slab;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'slab'
            headers = Path(__file__).resolve().parents[2] / 'aiket' / 'runtime'
            subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(headers), '-x', 'c++',
                            '-', '-o', str(binary)], input=driver, text=True, check=True)
            ctrl = Control()
            for arch in (90, 100, 103, 120):
                for cta_dims in (None, (32, 1, 1)):
                    for compact in (False, True):
                        for mode in ('stop', 'ring'):
                            with self.subTest(arch=arch, cta_dims=cta_dims, compact=compact, mode=mode):
                                body: list[tuple[str, int]] = []
                                if compact:
                                    body.extend((f'UISETP.GE.U32.AND UP{p}, UPT, UR8, 0x20, UPT',
                                                 encode_uisetp_ge_u32_imm(p, 8, 32, ctrl, arch=arch))
                                                for p in range(7))
                                body.append(('EXIT', encode_exit(7, False, ctrl)))
                                cubin = Cubin.parse(identity_fixture(0x47, 'sibling', arch=arch, cta_dims=cta_dims), 'kernel')
                                cubin.sections[cubin.text_index] = replace(
                                    cubin.sections[cubin.text_index],
                                    data=b''.join(w.to_bytes(16, 'little') for _, w in body),
                                )
                                cubin.changed = True
                                original = Cubin.parse(cubin.to_bytes(), 'kernel')
                                listing = '.text.kernel:\n' + '\n'.join(
                                    f'/*{16 * i:04x}*/ {asm} ;' for i, (asm, _) in enumerate(body)
                                )
                                patched, report = splice_standalone_sm_clock(
                                    original, listing, [StandaloneSite(0, 'mark')],
                                    capacity=64, overflow_mode=mode,
                                )
                                self.assertEqual(report['slab_mode'], 'compact' if compact else 'standard')
                                py_slab = init_slab_bytes(Cubin.parse(patched, 'kernel'))
                                self.assertEqual(py_slab, report['warp_slab_bytes'])
                                cpp = subprocess.run([str(binary)], input=patched, capture_output=True, check=True)
                                self.assertEqual(int(cpp.stdout.decode()), report['warp_slab_bytes'])
