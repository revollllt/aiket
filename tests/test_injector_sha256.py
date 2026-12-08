"""Check the injector's portable cubin digest against the Python splice report hash."""
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from aiket.elf import Cubin, NvAttribute, Section, encode_attributes, kernel_identity_sha256, kernel_identity_stream
from aiket.isa import Control
from aiket.isa.emit import encode_exit
from aiket.standalone import StandaloneSite, splice_standalone_sm_clock


def identity_fixture(bank_symbol: int, sibling: str, mutation: str = '', *, arch: int = 90,
                     cta_dims: tuple[int, int, int] | None = None) -> bytes:
    """Two entry points share a module-global section; symbol ordinals vary between builds."""
    section_names = ['', '.strtab', '.symtab', '.text.kernel', '.nv.info.kernel', '.nv.constant0.kernel',
                     '.nv.shared.kernel', '.nv.info', '.text.' + sibling, '.nv.global',
                     '.rela.text.kernel', '.nv.constant2.kernel']
    if mutation == 'absent_constant2':
        section_names[-1] = '.unrelated'
    elif mutation == 'unknown_section':
        section_names[-1] = '.nv.constant3.kernel'
    elif mutation == 'reloc_info':
        section_names[-2] = '.rela.sibling'
    else:
        pass
    duplicate = mutation.startswith('duplicate_rela_')
    if duplicate:
        section_names[-2] = '.rela.' + mutation.removeprefix('duplicate_rela_') + '.kernel'
    else:
        pass
    elf_names = ('\0'.join([*section_names, 'kernel', sibling]) + '\0').encode()
    symbol = struct.Struct('<IBBHQQ')
    symbols = bytearray(24 * (bank_symbol + 1))
    entry = bank_symbol - 1
    symbol.pack_into(symbols, entry * 24, elf_names.rindex(b'kernel\0'), 0x12, 0, 3, 0, 16)
    symbol.pack_into(symbols, bank_symbol * 24, 0, 3, 0, 5, 0, 8)
    symbol.pack_into(symbols, 24, elf_names.rindex(sibling.encode()), 0x12, 0, 8, 0, 16)
    cta_attributes = [] if cta_dims is None else [NvAttribute(4, 0x10, struct.pack('<III', *cta_dims))]
    local = encode_attributes([
        NvAttribute(4, 0x17, struct.pack('<IHHI', 0, 0, int(mutation == 'kparam'), 8)),
        NvAttribute(4, 0x0a, struct.pack('<IHH', 1 if mutation == 'bad_bank' else bank_symbol, 0, 8)),
        NvAttribute(3, 0x19, 8), NvAttribute(4, 0x3d, struct.pack('<III', 1 + (mutation == 'cluster'), 1, 1)),
        *cta_attributes,
    ])
    local += b'\x04\x0f\x00\x00' if mutation == 'externs' else b'\x04' if mutation == 'bad_attrs' else b''
    resources = encode_attributes([
        NvAttribute(4, 0x12, struct.pack('<II', entry, int(mutation == 'stack'))),
        NvAttribute(4, 0x11 if mutation == 'no_regs' else 0x2f, struct.pack('<II', entry, 31 + (mutation == 'regs'))),
        NvAttribute(4, 0x2f, struct.pack('<II', 1, len(sibling))),
    ])
    sections = [
        Section(elf_names.index(name.encode() + b'\0'), kind, flags, 0, 0,
                (1024 + (mutation == 'shared') if kind == 8 else len(payload)),
                link, info, 4, 24 if kind == 2 else 0, payload, name)
        for name, (kind, flags, link, info, payload) in zip(section_names, (
            (0, 0, 0, 0, b''), (3, 0, 0, 0, elf_names), (2, 0, 1, 0, bytes(symbols)),
            (1, 6, 2, 0, bytes([mutation == 'text']) * 16), (0x70000000, 0, 0, 0, local),
            (1, 0x42, 0, 0, bytes([mutation == 'constant0']) * 8), (8, 0x43, 0, 0, b''),
            (0x70000000, 0, 0, 0, resources), (1, 6, 2, 0, sibling.encode()), (1, 3, 0, 0, sibling.encode()),
            (4, 0, 2, 3 if mutation == 'reloc_info' else 0, bytes(24) if mutation.startswith('reloc_') else b''),
            (1, 0x42, 0, 0, bytes([mutation == 'constant2']) * 4),
        ), strict=True)
    ]
    if duplicate:
        sections.append(sections[-2])
    else:
        pass
    header = struct.pack('<16sHHIQQQIHHHHHH', b'\x7fELF\x02\x01\x01\x33\x07', 2, 190, 1, 0, 0, 0,
                         0x5a0d00 | arch, 64, 0, 0, 64, len(sections), 1)
    return Cubin(header, 'kernel', sections, 3, 4, 5, 2, entry, arch, 31, 0, 8, 1024, changed=True).to_bytes()


def spliced_fixture(arch: int = 90, cta_dims: tuple[int, int, int] | None = None, *,
                    capacity: int = 64, overflow_mode: str = 'stop') -> tuple[bytes, dict[str, object]]:
    """Use the production splicer to emit an INIT prologue for a synthetic kernel."""
    cubin = Cubin.parse(identity_fixture(0x47, 'kernel_variant', arch=arch, cta_dims=cta_dims), 'kernel')
    exit_word = encode_exit(7, False, Control()).to_bytes(16, 'little')
    cubin.sections[cubin.text_index] = replace(cubin.sections[cubin.text_index], data=exit_word)
    cubin.changed = True
    original = Cubin.parse(cubin.to_bytes(), 'kernel')
    return splice_standalone_sm_clock(original, '.text.kernel:\n/*0000*/ EXIT ;', [StandaloneSite(0, 'mark')],
                                      capacity=capacity, overflow_mode=overflow_mode)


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
        include_dir = Path(__file__).resolve().parents[1] / 'aiket' / 'runtime'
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
            headers = Path(__file__).resolve().parents[1] / 'aiket' / 'runtime'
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
