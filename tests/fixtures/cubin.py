"""Minimal CUDA ELF images and a spliced fixture for host-side tests."""
import hashlib
import struct
import unittest
from dataclasses import replace
from typing import Literal

from aiket.isa.elf import Cubin, NvAttribute, Section, encode_attributes
from aiket.instrumentation.occupancy import OccupancyQuery
from aiket.isa import Control, encode_nop
from aiket.isa.emit import encode_exit
from aiket.placement.sites import StandaloneSite
from aiket.instrumentation.standalone import splice_standalone_sm_clock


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
    duplicate = mutation.startswith('duplicate_rela_')
    if duplicate:
        section_names[-2] = '.rela.' + mutation.removeprefix('duplicate_rela_') + '.kernel'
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


def two_instruction_cubin() -> bytes:
    """Synthetic kernel and sibling symbol for site resolution and splice tests."""
    image = Cubin.parse(identity_fixture(0x47, 'sibling'), 'kernel')
    words = [encode_nop(Control()), encode_exit(7, False, Control())]
    image.sections[image.text_index] = replace(image.sections[image.text_index],
                                              data=b''.join(w.to_bytes(16, 'little') for w in words))
    image.changed = True
    return image.to_bytes()


class SpliceTestCase(unittest.TestCase):
    def splice_kernel(
        self, arch: int, body: list[tuple[str, int]], sites: list[StandaloneSite], *,
        attributes: tuple[NvAttribute, ...] = (), register_count: int = 10, overflow_mode: str = 'stop', window_shift: int = 0,
        native_listing: str | None = None, capacity: int = 64, site_plan: dict[str, object] | None = None,
        site_policy: Literal['implicit', 'auto', 'explicit'] = 'auto',
        probe_schedule: str = 'immediate', extra_registers: int | Literal['auto'] = 0,
        occupancy: OccupancyQuery | None = None,
        auto_capacity: bool = False, force_compact: bool = False, record_mode: str = 'timeline',
    ) -> tuple[list[int], dict[str, object]]:
        """Splice a small ELF with real parameter metadata and reparse its emitted text."""
        names = b'\0.strtab\0.symtab\0.text.k\0.nv.info.k\0.nv.constant0.k\0.nv.info\0k\0'
        text = b''.join(word.to_bytes(16, 'little') for _, word in body)
        param_base = 0x380 if arch in (100, 103, 120) else 0x210
        info = encode_attributes([
            NvAttribute(4, 0x17, struct.pack('<IHHI', 0, 0, 0, 0x21F000)),
            NvAttribute(4, 0x0A, struct.pack('<IHH', 2, param_base, 8)),
            NvAttribute(3, 0x19, 8), *attributes,
        ])
        symbols = (bytes(24) + struct.pack('<IBBHQQ', names.rindex(b'k\0'), 0x12, 0, 3, 0, len(text))
                   + struct.pack('<IBBHQQ', 0, 3, 0, 5, 0, param_base + 8))
        sections = [
            Section(names.index(name.encode() + b'\0'), kind, 0, 0, 0, len(content), link, 0,
                    alignment, entry_size, content, name)
            for name, kind, content, link, alignment, entry_size in [
                ('', 0, b'', 0, 1, 0), ('.strtab', 3, names, 0, 1, 0), ('.symtab', 2, symbols, 1, 8, 24),
                ('.text.k', 1, text, 2, 16, 0), ('.nv.info.k', 0x70000000, info, 0, 4, 0),
                ('.nv.constant0.k', 1, bytes(param_base + 8), 0, 8, 0),
                ('.nv.info', 0x70000000, encode_attributes([
                    NvAttribute(4, 0x2F, struct.pack('<II', 1, register_count)),
                ]), 0, 4, 0),
            ]
        ]
        header = struct.pack('<16sHHIQQQIHHHHHH', b'\x7fELF\x02\x01\x01\x33\x07', 2, 190, 1, 0, 0, 0,
                             arch, 64, 0, 0, 64, len(sections), 1)
        image = Cubin(header, 'k', sections, 3, 4, 5, 2, 1, arch, register_count, param_base, 8, 0, changed=True)
        listing = '.text.k:\n' + '\n'.join(f'/*{16 * i:04x}*/ {asm} ;' for i, (asm, _) in enumerate(body))
        original = Cubin.parse(image.to_bytes(), 'k')
        candidate, report = splice_standalone_sm_clock(
            original, listing if native_listing is None else native_listing, sites,
            window_shift=window_shift, overflow_mode=overflow_mode, native_effects=native_listing is not None,
            capacity=capacity, site_plan=site_plan, site_policy=site_policy, probe_schedule=probe_schedule,
            extra_registers=extra_registers, occupancy=occupancy,
            auto_capacity=auto_capacity, force_compact=force_compact, record_mode=record_mode,
        )
        self.assertEqual(report['original_cubin_sha256'], hashlib.sha256(original.original).hexdigest())
        emitted = Cubin.parse(candidate, 'k')
        delta = report['extra_registers'] if extra_registers == 'auto' else extra_registers
        assert isinstance(delta, int)
        self.assertEqual(emitted.register_count, register_count + delta)
        self.assertEqual(emitted.register_count, report['candidate_register_count'])
        if window_shift == 0:
            self.assertEqual(report['window_shifted_sites'], 0)
        return [int.from_bytes(emitted.text[i:i + 16], 'little') for i in range(0, len(emitted.text), 16)], report
