"""Read and rewrite the selected SM90 ELF image without a profiler runtime."""
from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field


SectionHeader = tuple[int, int, int, int, int, int, int, int, int, int]  # ELF64_Shdr, <IIQQQQIIQQ


def named_section_headers(image: bytes, offset: int, entry_size: int, count: int,
                          names_index: int) -> Iterator[tuple[str, SectionHeader]]:
    if count == 0:
        return
    sections = [struct.unpack_from('<IIQQQQIIQQ', image, offset + index * entry_size)
                for index in range(count)]
    names_header = sections[names_index]
    names = image[names_header[4]:names_header[4] + names_header[5]]
    for section in sections:
        end = names.index(0, section[0])
        yield names[section[0]:end].decode(), section


def elf_function_names(cubin: bytes) -> list[str]:
    """List kernel names from nonempty .text.* section names in file order."""
    header = struct.unpack_from('<16sHHIQQQIHHHHHH', cubin)
    sections = named_section_headers(cubin, header[6], header[11], header[12], header[13])
    return [name[6:] for name, _ in sections if name.startswith('.text.') and name[6:]]


def discover_single_kernel(cubin_bytes: bytes) -> str:
    kernels = elf_function_names(cubin_bytes)
    if len(kernels) != 1:
        raise ValueError(f'Expected 1 kernel in cubin (or specify --kernel); found {len(kernels)}: {kernels}')
    return kernels[0]


@dataclass
class Section:
    name_offset: int
    section_type: int
    flags: int
    address: int
    offset: int
    size: int
    link: int
    info: int
    alignment: int
    entry_size: int
    data: bytes
    name: str


@dataclass
class NvAttribute:
    format: int
    kind: int
    value: int | bytes


def decode_attributes(data: bytes) -> list[NvAttribute]:
    """Decode CUDA's four-byte attribute headers and sized byte payloads."""
    attributes: list[NvAttribute] = []
    position = 0
    while position < len(data):
        if position + 4 > len(data):
            raise ValueError("Truncated CUDA attribute header")
        value_format, kind, value_size = struct.unpack_from("<BBH", data, position)
        position += 4
        if value_format == 4:
            if position + value_size > len(data):
                raise ValueError("Truncated CUDA attribute payload")
            value: int | bytes = data[position:position + value_size]
            position += value_size
        elif value_format in (1, 2, 3):
            value = value_size
        else:
            raise ValueError(f"Unsupported CUDA attribute format {value_format}")
        attributes.append(NvAttribute(value_format, kind, value))
    return attributes


def encode_attributes(attributes: list[NvAttribute]) -> bytes:
    encoded = bytearray()
    for attribute in attributes:
        if isinstance(attribute.value, bytes):
            encoded.extend(struct.pack("<BBH", attribute.format, attribute.kind, len(attribute.value)))
            encoded.extend(attribute.value)
        else:
            encoded.extend(struct.pack("<BBH", attribute.format, attribute.kind, attribute.value))
    return bytes(encoded)


def decode_indirect_targets(value: int | bytes) -> dict[int, tuple[int, ...]]:
    """Read EIATTR0x34 branch records; preserve indirect calls as unsupported."""
    if not isinstance(value, bytes):
        raise ValueError('Expected sized CUDA metadata 0x34')
    targets: dict[int, tuple[int, ...]] = {}
    position = 0
    while position < len(value):
        if position + 12 > len(value):
            raise ValueError('Truncated CUDA metadata 0x34 branch header')
        pc, flags, count = struct.unpack_from('<III', value, position)
        position += 12
        if flags or not count or position + count * 4 > len(value) or pc in targets:
            raise ValueError('Unsupported CUDA metadata 0x34 branch record')
        targets[pc] = struct.unpack_from(f'<{count}I', value, position)
        position += count * 4
    return targets


@dataclass
class Cubin:
    original: bytes
    kernel: str
    sections: list[Section]
    text_index: int
    info_index: int
    constant_index: int
    symbol_table_index: int
    symbol_index: int
    arch: int
    register_count: int
    parameter_base: int
    parameter_size: int
    shared_size: int
    changed: bool = False
    dropped_debug_sections: list[str] = field(default_factory=list)

    def required_cluster_dims(self) -> tuple[int, int, int] | None:
        attrs = [a for a in decode_attributes(self.sections[self.info_index].data) if a.kind == 0x3d]
        if not attrs:
            return None
        elif len(attrs) != 1 or attrs[0].format != 4 or not isinstance(attrs[0].value, bytes) or len(attrs[0].value) != 12:
            raise ValueError('Invalid EIATTR_CTA_PER_CLUSTER')
        else:
            x, y, z = struct.unpack('<III', attrs[0].value)
        if min(x, y, z) == 0:
            raise ValueError('Required cluster dimensions must be positive')
        else:
            return x, y, z

    def has_explicit_cluster(self) -> bool:
        attrs = [a for a in decode_attributes(self.sections[self.info_index].data) if a.kind == 0x3e]
        if not attrs:
            return False
        elif len(attrs) != 1 or attrs[0].format != 1 or attrs[0].value != 0:
            raise ValueError('Invalid EIATTR_EXPLICIT_CLUSTER')
        else:
            return True

    @classmethod
    def parse(cls, image: bytes, kernel: str) -> Cubin:
        if len(image) < 64 or image[:7] != b"\x7fELF\x02\x01\x01":
            raise ValueError("Expected a little-endian ELF64 cubin")
        header = struct.unpack_from("<16sHHIQQQIHHHHHH", image)
        if header[1] != 2 or header[2] != 190 or header[11] != 64 or not header[12]:
            raise ValueError("Expected CUDA ET_EXEC with ordinary ELF64 section headers")
        if header[6] + header[12] * 64 > len(image):
            raise ValueError("Truncated ELF section table")
        sections: list[Section] = []
        for name, values in named_section_headers(image, header[6], header[11], header[12], header[13]):
            if values[1] == 8:
                body = b""
            else:
                if values[4] + values[5] > len(image):
                    raise ValueError("Truncated ELF section")
                body = image[values[4]:values[4] + values[5]]
            sections.append(Section(*values, body, name))
        named_sections = {section.name: index for index, section in enumerate(sections)}
        text_index = named_sections[f".text.{kernel}"]
        info_index = named_sections[f".nv.info.{kernel}"]
        constant_index = named_sections[f".nv.constant0.{kernel}"]
        symbol_table_index = sections[text_index].link
        symbols = sections[symbol_table_index]
        names = sections[symbols.link].data
        if symbols.entry_size != 24:
            raise ValueError("Expected ELF64 symbol entries")
        symbol_index = next(index for index, offset in enumerate(range(0, len(symbols.data), 24))
                            if names[struct.unpack_from("<I", symbols.data, offset)[0]:].split(b"\0", 1)[0].decode() == kernel)
        attributes = decode_attributes(sections[info_index].data)
        parameter_bank = next(attribute.value for attribute in attributes if attribute.kind == 0x0A)
        parameter_size = next(attribute.value for attribute in attributes if attribute.kind == 0x19)
        if not isinstance(parameter_bank, bytes) or len(parameter_bank) != 8 or not isinstance(parameter_size, int):
            raise ValueError("Unexpected CUDA parameter metadata")
        constant_symbol, parameter_base, bank_size = struct.unpack("<IHH", parameter_bank)
        constant_symbol_section = struct.unpack_from("<H", symbols.data, constant_symbol * 24 + 6)[0]
        if bank_size != parameter_size or constant_symbol_section != constant_index:
            raise ValueError("Inconsistent CUDA parameter bank metadata")
        global_attributes = decode_attributes(sections[named_sections[".nv.info"]].data)
        register_counts = [struct.unpack("<II", attribute.value) for attribute in global_attributes
                           if attribute.kind == 0x2F and isinstance(attribute.value, bytes)]
        register_count = next(count for index, count in register_counts if index == symbol_index)
        shared_name = f".nv.shared.{kernel}"
        shared_size = sections[named_sections[shared_name]].size if shared_name in named_sections else 0
        # CUDA ABI version8 moves SM selection to bits8..15; version7 retains
        # it in bits0..7. Both occur in actual CUDA13.1 inputs here. LLVM
        # BinaryFormat/ELF.h documents ELFABIVERSION_CUDA_V1=7 andV2=8.
        if header[0][8] == 8:
            architecture = (header[7] >> 8) & 0xFF
        elif header[0][8] == 7:
            architecture = header[7] & 0xFF
        else:
            raise ValueError(f'Unsupported CUDA ELF ABI version {header[0][8]}')
        return cls(image, kernel, sections, text_index, info_index, constant_index,
                   symbol_table_index, symbol_index, architecture,
                   register_count, parameter_base, parameter_size, shared_size)

    def kernel_identity_stream(self) -> bytes | None:
        """Encode AIKET-KERNEL-v1 for eligible ELF sections; constant-bank use also requires disassembly."""
        suffix = '.' + self.kernel
        owned = ('.text', '.nv.constant0', '.nv.constant2', '.nv.shared', '.nv.info')
        sections = {section.name: index for index, section in enumerate(self.sections)}
        protected = {sections[name + suffix] for name in owned[:3] if name + suffix in sections}
        symbols = self.sections[self.symbol_table_index]
        names = self.sections[symbols.link].data
        if symbols.name != '.symtab' or symbols.section_type != 2 or len(symbols.data) % 24:
            return None
        matches = []
        symbol = self.kernel.encode()
        for index, (offset, info, _, target, _, _) in enumerate(struct.iter_unpack('<IBBHQQ', symbols.data)):
            if info & 15 != 2 or target != self.text_index:
                continue
            end = names.find(b'\0', offset)
            if end == -1:
                return None
            if names[offset:end] == symbol:
                matches.append(index)
            else:
                continue
        if matches != [self.symbol_index] or sum(s.name == '.nv.info' for s in self.sections) != 1:
            return None
        # Reject duplicate owned names, including otherwise admissible empty relocation tables.
        seen: set[str] = set()
        for section in self.sections:
            if section.section_type in (4, 9) and section.size and section.info in protected:
                return None
            if not section.name.endswith(suffix) or section.name.startswith(('.debug_', '.nv_debug_')):
                continue
            prefix = section.name[:-len(suffix)]
            if prefix in seen:
                return None
            else:
                seen.add(prefix)
            if prefix in owned:
                continue
            if (prefix.startswith(('.rel.', '.rela.')) and prefix[prefix.index('.', 1):] in owned[:3]
                    and section.section_type in (4, 9) and section.size == 0):
                continue
            return None

        stream = bytearray(b'AIKET-KERNEL-v1\0' + struct.pack('<Q', len(symbol)) + symbol)
        stream.extend(self.original[7:9] + self.original[48:52])  # OSABI, ABI version, e_flags
        for prefix in owned[:4]:
            owned_index = sections.get(prefix + suffix)
            if prefix in ('.nv.constant2', '.nv.shared'):
                stream.append(int(owned_index is not None))
            if owned_index is None:
                continue
            section = self.sections[owned_index]
            if section.section_type != (8 if prefix == '.nv.shared' else 1):
                return None
            stream.extend(struct.pack('<IQQQ', section.section_type, section.flags, section.alignment, section.size))
            stream.extend(section.data)

        # parse() resolved PARAM_CBANK to the selected constant0 and checked its bank size.
        attrs = decode_attributes(self.sections[self.info_index].data)
        banks = [attr for attr in attrs if attr.kind == 0x0a]
        if len(banks) != 1 or any(attr.kind == 0x0f for attr in attrs):
            return None
        bank = banks[0]
        if not isinstance(bank.value, bytes):
            return None
        bank.value = bytes(4) + bank.value[4:]
        local = encode_attributes(attrs)
        stream.extend(struct.pack('<Q', len(local)) + local)

        records: list[NvAttribute] = []
        for attr in decode_attributes(self.sections[sections['.nv.info']].data):
            if attr.kind not in (0x11, 0x12, 0x13, 0x23, 0x2f) or attr.format != 4:
                continue
            if not isinstance(attr.value, bytes) or len(attr.value) < 4:
                return None
            if int.from_bytes(attr.value[:4], 'little') != self.symbol_index:
                continue
            records.append(NvAttribute(4, attr.kind, bytes(4) + attr.value[4:]))
        stream.extend(struct.pack('<I', len(records)) + encode_attributes(records))
        return bytes(stream)

    @property
    def text(self) -> bytes:
        return self.sections[self.text_index].data

    def required_cta_dims(self) -> tuple[int, int, int] | None:
        """Read the kernel's exact EIATTR_REQNTID block dimensions, when present."""
        values = [attr.value for attr in decode_attributes(self.sections[self.info_index].data) if attr.kind == 0x10]
        if not values:
            return None
        value = values[0]
        if len(values) != 1 or not isinstance(value, bytes) or len(value) != 12:
            raise ValueError('Expected a single 12-byte EIATTR_REQNTID')
        x, y, z = struct.unpack('<III', value)
        return x, y, z

    def indirect_targets(self) -> dict[int, tuple[int, ...]]:
        targets: dict[int, tuple[int, ...]] = {}
        for attribute in decode_attributes(self.sections[self.info_index].data):
            if attribute.kind != 0x34:
                continue
            declared = decode_indirect_targets(attribute.value)
            if targets.keys() & declared.keys():
                raise ValueError('Duplicate CUDA metadata 0x34 branch PC')
            targets.update(declared)
        return targets

    def constant2_index(self) -> int | None:
        """Return section index of `.nv.constant2.<kernel>`, or None if absent."""
        target_name = f'.nv.constant2.{self.kernel}'
        for index, section in enumerate(self.sections):
            if section.name == target_name:
                return index
            else:
                pass
        return None

    def constant2_has_relocations(self, section_index: int) -> bool:
        """Return True if any non-empty ELF relocation section targets section_index."""
        return any(
            section.section_type in (4, 9) and section.info == section_index and bool(section.data)
            for section in self.sections
        )

    def rewrite_constant2_words(self, section_index: int, updates: Mapping[int, int]) -> None:
        """Rewrite signed 32-bit little-endian jump-table entries in `.nv.constant2.<kernel>`."""
        section = self.sections[section_index]
        buf = bytearray(section.data)
        for byte_offset, value in updates.items():
            if byte_offset < 0 or byte_offset % 4 != 0 or byte_offset + 4 > len(buf):
                raise ValueError(f'Constant2 jump-table offset out of bounds: {byte_offset:#x}')
            if not -(1 << 31) <= value < (1 << 31):
                raise ValueError(f'Constant2 jump-table entry exceeds int32: {value:#x}')
            struct.pack_into('<i', buf, byte_offset, value)
        section.data = bytes(buf)
        self.changed = True


    def append_u64_parameter(self) -> tuple[int, int]:
        """Append one 8-byte aligned uint64 parameter and return (ordinal, c0_offset)."""
        attributes = decode_attributes(self.sections[self.info_index].data)
        kparam_ordinals: list[int] = []
        first_kparam_index: int | None = None
        uses_kparam_v2 = False
        param_bank_index: int | None = None
        param_size_index: int | None = None
        for index, attribute in enumerate(attributes):
            if attribute.kind in (0x17, 0x45):
                if not isinstance(attribute.value, bytes) or len(attribute.value) != 12:
                    raise ValueError('Unexpected EIATTR_KPARAM_INFO record size')
                else:
                    _, ordinal, _, _ = struct.unpack('<IHHI', attribute.value)
                    kparam_ordinals.append(ordinal)
                    if attribute.kind == 0x45:
                        uses_kparam_v2 = True
                    else:
                        pass
                    if first_kparam_index is None:
                        first_kparam_index = index
                    else:
                        pass
            elif attribute.kind == 0x0A:
                param_bank_index = index
            elif attribute.kind == 0x19:
                param_size_index = index
            else:
                pass
        if first_kparam_index is None or param_bank_index is None or param_size_index is None:
            raise ValueError('Kernel is missing parameter bank metadata')
        bank_payload = attributes[param_bank_index].value
        if not isinstance(bank_payload, bytes) or len(bank_payload) != 8:
            raise ValueError('Unexpected EIATTR_PARAM_CBANK payload')
        constant_symbol, parameter_base, old_size = struct.unpack('<IHH', bank_payload)
        aligned_offset = ((old_size + 7) // 8) * 8
        new_size = aligned_offset + 8
        new_ordinal = max(kparam_ordinals) + 1
        if uses_kparam_v2:
            # EIATTR_KPARAM_INFO_V2 (0x45) stores byte size directly in the low bits of word 2.
            new_kparam = NvAttribute(4, 0x45, struct.pack('<IHHI', 0, new_ordinal, aligned_offset, 8))
        else:
            # CUDA KPARAM_INFO (0x17) stores byte size / 4 in bits 20..31; 8 bytes = 2 << 20,
            # paired with observed 64-bit aligned scalar flags 0x0001f000.
            kparam_flags = (2 << 20) | 0x0001F000
            new_kparam = NvAttribute(4, 0x17, struct.pack('<IHHI', 0, new_ordinal, aligned_offset, kparam_flags))
        attributes[param_bank_index].value = struct.pack('<IHH', constant_symbol, parameter_base, new_size)
        attributes[param_size_index].value = new_size
        attributes.insert(first_kparam_index, new_kparam)
        self.sections[self.info_index].data = encode_attributes(attributes)
        c0_offset = parameter_base + aligned_offset
        needed_c0_size = parameter_base + new_size
        c0_section = self.sections[self.constant_index]
        if len(c0_section.data) < needed_c0_size:
            c0_section.data = c0_section.data + bytes(needed_c0_size - len(c0_section.data))
        else:
            pass
        symbols = bytearray(self.sections[self.symbol_table_index].data)
        symbol_size_offset = constant_symbol * 24 + 16
        old_sym_size = struct.unpack_from('<Q', symbols, symbol_size_offset)[0]
        if old_sym_size < len(c0_section.data):
            struct.pack_into('<Q', symbols, symbol_size_offset, len(c0_section.data))
            self.sections[self.symbol_table_index].data = bytes(symbols)
        else:
            pass
        self.parameter_size = new_size
        self.changed = True
        return new_ordinal, c0_offset

    def replace_text(self, text: bytes, pc_map: Mapping[int, int], *,
                     entry_map: Mapping[int, int] | None = None) -> None:
        """Replace instructions; pc_map locates original instructions, not probes."""
        if not text or len(text) % 16:
            raise ValueError("SM90 text must contain complete 16-byte instructions")
        if any(section.section_type in (4, 9) and section.info == self.text_index and section.data
               for section in self.sections):
            raise ValueError("Selected kernel has unsupported code relocations")
        attributes = decode_attributes(self.sections[self.info_index].data)
        # These lists contain instruction PCs. Mask-register IDs (0x29) do not.
        pc_attributes = {0x1C, 0x1D, 0x25, 0x27, 0x28, 0x31}
        # nvdisasm identifies 0x10 as EIATTR_REQNTID: three block dimensions,
        # not instruction offsets (observed native persistent DSL kernels).
        # 0x3d = EIATTR_CTA_PER_CLUSTER, 0x3e = EIATTR_EXPLICIT_CLUSTER,
        # 0x45 = EIATTR_KPARAM_INFO_V2.
        # 0x4a = EIATTR_VRC_CTA_INIT_COUNT (1-byte BVAL scalar on SM120 Blackwell).
        # 0x66 / 0x6b = CUDA 13.1 kernel-level scalar attributes (SVAL 4B / HVAL 2B, observed on Humming SM90a).
        scalar_attributes = {0x05, 0x0A, 0x10, 0x17, 0x19, 0x1B, 0x1E, 0x29, 0x36, 0x37,
                             0x38, 0x3D, 0x3E, 0x3F, 0x45, 0x4A, 0x4C, 0x50, 0x54, 0x5F, 0x66, 0x6B}
        for attribute in attributes:
            if attribute.kind in pc_attributes:
                if not isinstance(attribute.value, bytes) or len(attribute.value) % 4:
                    raise ValueError("Unexpected CUDA instruction-offset metadata")
                old_offsets = struct.unpack(f"<{len(attribute.value) // 4}I", attribute.value)
                attribute.value = struct.pack(f"<{len(old_offsets)}I", *(pc_map[pc] for pc in old_offsets))
            elif attribute.kind == 0x34:
                declared = decode_indirect_targets(attribute.value)
                if entry_map is None:
                    raise ValueError('CUDA metadata 0x34 requires branch-entry placement')
                records = bytearray(attribute.value)
                position = 0
                for pc, targets in declared.items():
                    struct.pack_into('<I', records, position, pc_map[pc])
                    position += 12
                    for target in targets:
                        struct.pack_into('<I', records, position, entry_map[target])
                        position += 4
                attribute.value = bytes(records)
            elif attribute.kind in {0x39, 0x40, 0x44}:
                # 0x39 = EIATTR_MBARRIER_INSTR_OFFSETS: PC + 12 operand/kind/stride bytes.
                # 0x40 = EIATTR_INSTR_REG_MAP: PC + 8 register-map bytes.
                # 0x44 = EIATTR_UNUSED_LOAD_BYTE_OFFSET: PC + a 32-bit unused-byte mask.
                # Native CUDA13.1 nvdisasm identifies all three structured records.
                stride = 16 if attribute.kind == 0x39 else 12 if attribute.kind == 0x40 else 8
                if not isinstance(attribute.value, bytes) or len(attribute.value) % stride:
                    raise ValueError("Unexpected structured CUDA instruction-offset metadata")
                records = bytearray(attribute.value)
                for offset in range(0, len(records), stride):
                    old_pc = struct.unpack_from("<I", records, offset)[0]
                    struct.pack_into("<I", records, offset, pc_map[old_pc])
                attribute.value = bytes(records)
            elif attribute.kind == 0x55:
                # Observed CUDA13.1 EIATTR_ANNOTATIONS tag1 records pair a
                # tag with an original local-load/store instruction PC.
                if not isinstance(attribute.value, bytes) or len(attribute.value) % 8:
                    raise ValueError('Unexpected CUDA annotation metadata')
                else:
                    records = bytearray(attribute.value)
                for offset in range(0, len(records), 8):
                    tag, old_pc = struct.unpack_from('<II', records, offset)
                    if tag != 1:
                        raise ValueError(f'Unsupported CUDA annotation tag {tag}')
                    else:
                        struct.pack_into('<I', records, offset + 4, pc_map[old_pc])
                attribute.value = bytes(records)
            elif attribute.kind in scalar_attributes:
                continue
            else:
                raise ValueError(f"Unsupported CUDA metadata 0x{attribute.kind:02x} during instruction relocation")
        self.sections[self.info_index].data = encode_attributes(attributes)
        old_text_len = len(self.sections[self.text_index].data)
        self.sections[self.text_index].data = text
        symbols = bytearray(self.sections[self.symbol_table_index].data)
        struct.pack_into("<Q", symbols, self.symbol_index * 24 + 16, len(text))
        sym_entry_map = entry_map if entry_map is not None else pc_map
        for sym_off in range(0, len(symbols), 24):
            sym_idx = sym_off // 24
            if sym_idx == self.symbol_index:
                continue
            else:
                pass
            st_info = symbols[sym_off + 4]
            st_shndx = struct.unpack_from("<H", symbols, sym_off + 6)[0]
            if st_shndx != self.text_index or (st_info & 0xF) != 2:
                continue
            else:
                pass
            old_val, old_sz = struct.unpack_from("<QQ", symbols, sym_off + 8)
            if old_val not in sym_entry_map:
                raise ValueError(f"Sub-function symbol offset {old_val:#x} missing from relocation map")
            new_val = sym_entry_map[old_val]
            old_end = old_val + old_sz
            if old_end == old_text_len:
                new_end = len(text)
            elif old_end in sym_entry_map:
                new_end = sym_entry_map[old_end]
            else:
                raise ValueError(f"Sub-function symbol end {old_end:#x} missing from relocation map")
            struct.pack_into("<QQ", symbols, sym_off + 8, new_val, new_end - new_val)
        self.sections[self.symbol_table_index].data = bytes(symbols)
        # Original line/frame addresses would misdescribe the inserted image.
        debug_indices = {index for index, section in enumerate(self.sections)
                         if section.name in (".debug_line", ".debug_frame", ".nv_debug_line_sass")}
        for index, section in enumerate(self.sections):
            if index in debug_indices or (section.section_type in (4, 9) and section.info in debug_indices):
                self.dropped_debug_sections.append(section.name)
                section.data = b""
            else:
                continue
        self.changed = True

    def to_bytes(self) -> bytes:
        """Serialize aligned sections while retaining section and symbol indices."""
        if not self.changed:
            return self.original
        header = struct.unpack_from("<16sHHIQQQIHHHHHH", self.original)
        if header[10] and (header[9] != 56 or header[5] + header[10] * 56 > len(self.original)):
            raise ValueError("Unsupported or truncated ELF64 program table")
        programs = [struct.unpack_from("<IIQQQQQQ", self.original, header[5] + index * 56)
                    for index in range(header[10])]
        output = bytearray(self.original[:64])
        offsets: list[int] = [0]
        sizes: list[int] = [0]
        for section in self.sections[1:]:
            alignment = max(section.alignment, 1)
            output.extend(bytes((-len(output)) % alignment))
            offsets.append(len(output))
            if section.section_type == 8:
                sizes.append(section.size)
            else:
                sizes.append(len(section.data))
                output.extend(section.data)
        output.extend(bytes((-len(output)) % 8))
        section_table_offset = len(output)
        for index, section in enumerate(self.sections):
            output.extend(struct.pack("<IIQQQQIIQQ", section.name_offset, section.section_type,
                                      section.flags, section.address, offsets[index], sizes[index],
                                      section.link, section.info, section.alignment, section.entry_size))
        program_table_offset = len(output) if programs else 0
        for program_type, flags, offset, virtual_address, physical_address, file_size, memory_size, alignment in programs:
            if program_type == 6 or (offset == header[5] and file_size == header[10] * 56):
                new_offset = program_table_offset
                new_file_size = header[10] * 56
                new_memory_size = new_file_size
            elif program_type == 1:
                members = [index for index, section in enumerate(self.sections)
                           if section.flags & 2 and section.section_type != 8 and section.size
                           and section.offset >= offset and section.offset + section.size <= offset + file_size]
                if members:
                    new_offset = min(offsets[index] for index in members)
                    new_file_size = max(offsets[index] + sizes[index] for index in members) - new_offset
                    new_memory_size = new_file_size + memory_size - file_size
                else:
                    zero_fill = [index for index, section in enumerate(self.sections)
                                 if section.section_type == 8 and section.flags & 2
                                 and section.offset == offset]
                    # CUDA can group static shared, reserved shared and global
                    # NOBITS sections at one file offset in a zero-file segment.
                    aligned_mem = 0
                    for idx in zero_fill:
                        sec_align = max(self.sections[idx].alignment, 1)
                        aligned_mem = (aligned_mem + sec_align - 1) // sec_align * sec_align + sizes[idx]
                    if (not zero_fill or file_size
                            or (sum(sizes[index] for index in zero_fill) != memory_size and aligned_mem != memory_size)
                            or len({offsets[index] for index in zero_fill}) != 1):
                        raise ValueError("Unsupported CUDA load-segment bounds")
                    new_offset = offsets[zero_fill[0]]
                    new_file_size, new_memory_size = 0, memory_size
            else:
                raise ValueError(f"Unsupported ELF program type {program_type}")
            output.extend(struct.pack("<IIQQQQQQ", program_type, flags, new_offset,
                                      virtual_address, physical_address, new_file_size, new_memory_size, alignment))
        struct.pack_into("<Q", output, 32, program_table_offset)
        struct.pack_into("<Q", output, 40, section_table_offset)
        return bytes(output)


def kernel_identity_stream(image: bytes, kernel: str) -> bytes | None:
    """Return the ELF portion of the cross-module identity proof, or None for an ineligible ELF."""
    try:
        return Cubin.parse(image, kernel).kernel_identity_stream()
    except (ValueError, KeyError, IndexError, StopIteration, struct.error):
        return None


def kernel_identity_sha256(image: bytes, kernel: str) -> str | None:
    """Hash canonical ELF bytes. Cross-TU use also requires verified constant-bank operands in the disassembly."""
    stream = kernel_identity_stream(image, kernel)
    return hashlib.sha256(stream).hexdigest() if stream is not None else None
