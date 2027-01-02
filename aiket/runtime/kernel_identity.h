// AIKET-KERNEL-v1. Integer fields and length prefixes are little endian.
// Views refer to the original CUPTI image and never outlive its resource callback.
#pragma once
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace aiket {
using Bytes = std::string_view;

inline Bytes slice(Bytes bytes, uint64_t offset, uint64_t length) {
    if (offset > bytes.size() || length > bytes.size() - offset) throw std::out_of_range("ELF range");
    return bytes.substr(offset, length);
}

inline uint64_t little(Bytes bytes, size_t offset, unsigned width) {
    uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i)
        value |= uint64_t(static_cast<uint8_t>(bytes.at(offset + i))) << (8 * i);
    return value;
}

inline Bytes elf_name(Bytes strings, size_t offset) {
    size_t end = strings.find('\0', offset);
    if (end == Bytes::npos) throw std::out_of_range("ELF name");
    return strings.substr(offset, end - offset);
}

inline void append_le(std::string& stream, uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i) stream.push_back(static_cast<char>(uint8_t(value >> (8 * i))));
}

struct ElfSection {
    Bytes header, name, data;
    uint32_t type, link, info;
};

inline bool valid_slab_bytes(size_t slab) {
    return slab >= 32 && slab % 8 == 0 && slab < (1ULL << 31);
}

class CubinView {
    Bytes image;
    std::vector<ElfSection> sections;
public:
    explicit CubinView(Bytes bytes) : image(bytes) {
        if (bytes.substr(0, 7) != "\177ELF\2\1\1" || little(bytes, 16, 2) != 2 || little(bytes, 18, 2) != 190 ||
            little(bytes, 58, 2) != 64) throw std::out_of_range("CUDA ELF64 header");
        size_t count = little(bytes, 60, 2);
        Bytes table = slice(bytes, little(bytes, 40, 8), count * 64);
        Bytes names_header = slice(table, little(bytes, 62, 2) * 64, 64);
        Bytes names = slice(bytes, little(names_header, 24, 8), little(names_header, 32, 8));
        for (size_t i = 0; i < count; ++i) {
            Bytes h = table.substr(i * 64, 64);
            uint32_t type = little(h, 4, 4);
            Bytes data = type == 8 ? Bytes{} : slice(bytes, little(h, 24, 8), little(h, 32, 8));
            sections.push_back({h, elf_name(names, little(h, 0, 4)), data, type,
                                uint32_t(little(h, 40, 4)), uint32_t(little(h, 44, 4))});
        }
    }

    std::unordered_set<std::string> target_symbols(const std::string& target, bool substring) const {
        std::unordered_set<std::string> names;
        for (const auto& table : sections) {
            if (table.type != 2 || little(table.header, 56, 8) != 24) continue;
            Bytes strings = sections.at(table.link).data;
            for (size_t i = 0; i < table.data.size(); i += 24) {
                Bytes sym = slice(table.data, i, 24);
                size_t section = little(sym, 6, 2);
                if ((sym[4] & 15) != 2 || section >= sections.size() ||
                    !(little(sections[section].header, 8, 8) & 4)) continue;
                Bytes name = elf_name(strings, little(sym, 0, 4));
                if (name == target || (substring && name.find(target) != Bytes::npos)) names.emplace(name);
            }
        }
        return names;
    }

    bool source_stride_matches(size_t slab) const {
        if (slab <= 48 || !valid_slab_bytes(slab)) return false;
        // The source recorder embeds its slot count in device constant memory.
        const std::string declaration = "AIKET_SOURCE_CAPACITY:" + std::to_string((slab - 48) / 8) + '\0';
        for (const auto& section : sections) {
            if (section.name == ".nv.constant3") return section.data.find(declaration) != Bytes::npos;
        }
        return false;
    }

    std::optional<size_t> init_slab_bytes(const std::string& kernel) const {
        const unsigned abi = static_cast<uint8_t>(image[8]);
        if (abi != 7 && abi != 8) return std::nullopt;
        const uint64_t arch = little(image, abi == 7 ? 48 : 49, 1);
        if (arch != 90 && arch != 100 && arch != 103 && arch != 120) return std::nullopt;
        const uint64_t urz = arch == 90 ? 0x3F : 0xFF;
        const std::string text = ".text." + kernel;
        constexpr uint64_t operand_mask = 0x000001FFFFFFFFFFULL;
        for (const auto& section : sections) {
            if (section.name != text) continue;
            for (size_t slot : {13, 19}) {
                const size_t offset = 16 * slot;
                if (section.data.size() < offset + 32) continue;
                const uint64_t mad_lo = little(section.data, offset, 8);
                const uint64_t mad_hi = little(section.data, offset + 8, 8) & operand_mask;
                const uint64_t next_lo = little(section.data, offset + 16, 8);
                const uint64_t next_hi = little(section.data, offset + 24, 8) & operand_mask;
                const uint64_t ur_base = (mad_lo >> 16) & 0xFF;
                const uint64_t ur_cursor = mad_hi & 0xFF;
                if ((mad_lo & 0xFFFF) != 0x78A5 || (mad_hi & ~0xFFULL) != 0x0F8E0000ULL) continue;
                const size_t slab = static_cast<size_t>(mad_lo >> 32);
                if (!valid_slab_bytes(slab)) continue;
                // Standard 2-pair INIT: immediate UIADD3.64 ur_cursor, ur_base, 32, URZ.
                if ((next_lo & 0xFFFF) == 0x7897 && ((next_lo >> 16) & 0xFF) == ur_cursor &&
                    ((next_lo >> 24) & 0xFF) == ur_base && (next_lo >> 32) == 32 &&
                    next_hi == (0x0FFFE000ULL | urz)) {
                    return slab;
                }
                // Compact 1-pair or register-only INIT: ur_base == ur_cursor, ELECT follows, tail UIADD3.64 or NOP closes INIT.
                if (ur_base == ur_cursor && (next_lo & 0xFFFF) == 0x782F) {
                    for (size_t delta : {6, 7, 8, 10, 11}) {
                        const size_t tail_off = offset + 16 * delta;
                        if (section.data.size() < tail_off + 16) continue;
                        const uint64_t tail_lo = little(section.data, tail_off, 8);
                        const uint64_t tail_hi = little(section.data, tail_off + 8, 8) & operand_mask;
                        if ((tail_lo & 0xFFFF) == 0x7918) {
                            return slab;
                        }
                        if (slab > 32 && (slab & (slab - 1)) == 0 &&
                            (tail_lo & 0xFFFF) == 0x7897 && ((tail_lo >> 16) & 0xFF) == ur_cursor &&
                            ((tail_lo >> 24) & 0xFF) == ur_cursor && (tail_lo >> 32) == 32 &&
                            tail_hi == (0x0FFFE000ULL | urz)) {
                            return slab;
                        }
                    }
                }
            }
            return std::nullopt;
        }
        return std::nullopt;
    }

    std::optional<std::string> kernel_identity_stream(const std::string& kernel) const try {
        const std::string suffix = "." + kernel;
        const std::string text = ".text" + suffix, c0 = ".nv.constant0" + suffix, c2 = ".nv.constant2" + suffix;
        const std::string shared = ".nv.shared" + suffix, info = ".nv.info" + suffix;
        std::unordered_map<Bytes, size_t> owned;
        for (size_t i = 0; i < sections.size(); ++i) {
            const auto& sec = sections[i];
            Bytes n = sec.name;
            if (n == ".nv.info" || n == text || n == c0 || n == c2 || n == shared || n == info) {
                if (!owned.emplace(n, i).second) return {};
            } else if (n.size() >= suffix.size() && n.substr(n.size()-suffix.size()) == suffix &&
                       n.find(".debug_") != 0 && n.find(".nv_debug_") != 0) {
                size_t prefix = n.find(".rela.") == 0 ? 5 : n.find(".rel.") == 0 ? 4 : 0;
                Bytes target = n.substr(prefix);
                if (!prefix || (target != text && target != c0 && target != c2) ||
                    (sec.type != 4 && sec.type != 9) || !sec.data.empty() || !owned.emplace(n, i).second) return {};
            }
        }
        if (!owned.count(text) || !owned.count(c0) || !owned.count(info) || !owned.count(".nv.info") ||
            (image[8] != 7 && image[8] != 8)) return {};
        for (const auto& sec : sections) {
            if ((sec.type == 4 || sec.type == 9) && !sec.data.empty() && (sec.info == owned.at(text) ||
                sec.info == owned.at(c0) || (owned.count(c2) && sec.info == owned.at(c2)))) return {};
        }
        std::string stream("AIKET-KERNEL-v1", sizeof("AIKET-KERNEL-v1"));
        append_le(stream, kernel.size(), 8);
        stream.append(kernel).append(image.substr(7, 2)).append(image.substr(48, 4));
        for (const auto* name : {&text, &c0, &c2, &shared}) {
            auto pos = owned.find(*name);
            if (name == &c2 || name == &shared) stream.push_back(pos != owned.end());
            if (pos == owned.end()) continue;
            const auto& sec = sections[pos->second];
            if (sec.type != (name == &shared ? 8U : 1U)) return {};
            stream.append(sec.header.substr(4, 12)).append(sec.header.substr(48, 8))
                  .append(sec.header.substr(32, 8)).append(sec.data);
        }

        const auto& symtab = sections.at(sections[owned.at(text)].link);
        if (symtab.name != ".symtab" || symtab.type != 2 ||
            little(symtab.header, 56, 8) != 24 || symtab.data.size() % 24) return {};
        Bytes strings = sections.at(symtab.link).data;
        std::optional<size_t> symbol;
        for (size_t i = 0; i < symtab.data.size(); i += 24) {
            if (elf_name(strings, little(symtab.data, i, 4)) == kernel &&
                (symtab.data[i+4] & 15) == 2 && little(symtab.data, i+6, 2) == owned.at(text)) {
                if (symbol) return {};
                symbol = i/24;
            }
        }
        if (!symbol) return {};
        std::string local, resources;
        unsigned count = 0, banks = 0, regcounts = 0;
        std::optional<uint16_t> bank_size, param_size;
        for (bool global : {false, true}) {
            Bytes attrs = sections[owned.at(global ? ".nv.info" : info)].data;
            while (!attrs.empty()) {
                uint8_t format = attrs.at(0), kind = attrs.at(1);
                if (format < 1 || format > 4) return {};
                uint16_t size = little(attrs, 2, 2);
                Bytes record = slice(attrs, 0, 4 + (format == 4 ? size : 0));
                attrs.remove_prefix(record.size());
                if (global) {
                    if (format != 4 || (kind != 0x11 && kind != 0x12 && kind != 0x13 &&
                                        kind != 0x23 && kind != 0x2f)) continue;
                    if (size < 4 || (kind == 0x2f && size != 8)) return {};
                    if (little(record, 4, 4) != *symbol) continue;
                    resources.append(record.substr(0,4)).append(4, '\0').append(record.substr(8));
                    ++count;
                    regcounts += kind == 0x2f;
                } else if (kind == 0x0a) {
                    if (format != 4 || size != 8 ||
                        little(slice(symtab.data, little(record, 4, 4)*24, 24), 6, 2) != owned.at(c0)) return {};
                    local.append(record.substr(0,4)).append(4, '\0').append(record.substr(8));
                    bank_size = little(record, 10, 2);
                    ++banks;
                } else {
                    if (kind == 0x0f) return {};
                    if (kind == 0x19 && !param_size && format != 4) param_size = size;
                    local.append(record);
                }
            }
        }
        if (banks != 1 || !regcounts || bank_size != param_size) return {};
        append_le(stream, local.size(), 8);
        stream.append(local);
        append_le(stream, count, 4);
        stream.append(resources);
        return stream;
    } catch (const std::out_of_range&) {
        // The owning module can still match by whole-cubin identity.
        return {};
    }
};

inline std::optional<std::string> kernel_identity_stream(Bytes image, const std::string& kernel) {
    try {
        return CubinView(image).kernel_identity_stream(kernel);
    } catch (const std::out_of_range&) {
        return {};
    }
}
}  // namespace aiket
