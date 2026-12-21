"""Check the injector's portable cubin digest against the Python splice report hash."""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from aiket.elf import kernel_identity_sha256, kernel_identity_stream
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
            subprocess.run([compiler, '-std=c++17', '-O2', '-pthread', '-Wall', '-Wextra', '-Werror',
                            '-ffunction-sections', '-fdata-sections', *flags, str(source), strip_unused,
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
