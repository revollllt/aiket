# 04 Cubin ELF64 Layout, `.nv.info`, and the Constant Parameter Bank

> Language: **English** | [中文](04-cubin-elf-and-params.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Open the `.cubin` black box—understand the five coordinate systems inside a GPU binary, the ELF64 header and CUDA ABI v7/v8 differences, the `.nv.info` (`EIATTR`) binary attribute stream, how AIKET appends a 64-bit `trace_buf` parameter to a compiled kernel without recompiling, and the exact ELF structures patched by the caller, `replace_text()`, and `to_bytes()` when machine code grows.
>
> **Source**: [aiket/isa/elf.py](../../aiket/isa/elf.py)

---

## 4.1 Why Can't You Just Patch Machine Code with `bytes.replace()`?

Imagine holding a thick, already typeset and bound book, and trying to splice half a page of extra notes right into the middle of Chapter 3, page 42.

If you simply cut the page with scissors and tape in the extra half-page, four disasters happen immediately:
1. **The table of contents shifts out of alignment**: every chapter starting from Chapter 4 now begins half a page later;
2. **The back-of-book index breaks**: a reference like "see page 42" pointing to a text location must be updated, while a phrase in the text like "iteration 42" must **never** be changed;
3. **Cross-page relative references break**: a note in Chapter 2 saying "flip forward 20 pages for the diagram" now lands on the wrong page;
4. **Binding alignment breaks**: the press requires every major section to start on a fixed page boundary, and forcing in half a page invalidates the alignment of everything after it.

Binary splicing an NVIDIA GPU `.cubin` poses the exact same engineering problem. A `.cubin` is not a raw blob of SASS machine code; it is a tightly structured **little-endian ELF64 executable**—containing not only the instruction bytes themselves, but also the section header table, symbol table, constant parameter bank, program load segments, and NVIDIA's proprietary `.nv.info` metadata stream. Missing even one offset or length update can cause parsing or driver loading to fail, or silently corrupt addresses and parameter boundaries at runtime.

Keep this chapter's core mental anchor in mind:
**Rewriting a `.cubin` is not "inserting bytes into a stream"; it is "parsing a structured container → updating every affected coordinate and metadata record in lockstep → re-serializing under ELF alignment rules."**

---

## 4.2 The Five Coordinate Systems Inside a Cubin

The easiest way to get lost reading GPU binaries is mixing up which origin a hex offset (`0x800`, `0x0180`, `0x160`, `0x380`) is measured from. Put all five coordinate systems in one table and every subsequent chapter stays crystal clear:

```text
cubin file (byte stream origin = 0x0)
├── [0x000 .. 0x03F]  ELF64 File Header (fixed 64 bytes)
├── [0x040 .. ...]    Section bodies (laid out according to sh_addralign)
│     ├── .shstrtab                  Section name string table
│     ├── .strtab                    Symbol name string table
│     ├── .symtab                    ELF64 symbol table (fixed 24 bytes per entry)
│     ├── .nv.info                   Global attributes (e.g., per-kernel regcount 0x2F)
│     ├── .nv.info.<kernel>          Per-kernel attributes (param bank, PC lists, jump targets, etc.)
│     ├── .nv.constant0.<kernel>     Constant bank 0 (grid dimensions + kernel parameter values)
│     ├── .nv.constant2.<kernel>     Constant bank 2 (e.g., BRX switch jump tables)
│     ├── .text.<kernel>             Kernel SASS machine code (fixed 16 bytes per instruction)
│     └── .nv.shared.<kernel>        Static shared memory (SHT_NOBITS, 0 bytes on disk)
├── [e_shoff ..]      Section Header Table (64 bytes per entry)
└── [e_phoff ..]      Program Header Table (56 bytes per entry)
```

| Coordinate | Origin | Step / Unit | Typical Use in AIKET |
| :--- | :--- | :--- | :--- |
| **File Offset** | Byte `0` of `.cubin` | Bytes | Slicing section bodies from the file image; writing `sh_offset` / `p_offset` |
| **Instruction PC (Section-Relative PC)** | Byte `0` of `.text.<kernel>` | 16-byte aligned | `/*0180*/` shown by `nvdisasm`, branch targets, instruction PCs stored in `EIATTR` |
| **Instruction Slot Index** | Instruction `0` of `.text.<kernel>` (0-based) | 1 slot = 16 bytes | Python indexing `instructions[slot]`, satisfying `pc = slot * 16` |
| **Parameter Relative Offset (Param Offset)** | Start of kernel parameter area `parameter_base` | Bytes (type-aligned) | Relative offset of parameter `k` in `EIATTR_KPARAM_INFO` (e.g., arg 0 starts at `0x00`) |
| **Constant Bank Offset (`c[0x0]` Offset)** | Start of `.nv.constant0.<kernel>` | Bytes | `c[0x0][offset]` read by `ULDC` / `LDCU` / `LDC`, satisfying `c0_offset = parameter_base + param_offset` |

Let's work a concrete hand calculation: suppose `.text.mla_decode_kernel` starts at file offset `sh_offset = 0x800`, and `nvdisasm` prints an instruction at `/*0180*/`:

```text
slot        = 0x180 // 16       = 24          (0-based slot 24, i.e., the 25th SASS instruction)
file_offset = 0x800 + 0x180     = 0x980       (byte offset inside the .cubin file)
raw_word    = image[0x980:0x990]              (16 bytes = 128-bit little-endian instruction word)
```

Also note that a single `.cubin` can package multiple kernels (such as `.text.kernel_a` and `.text.kernel_b`), and every text section's PCs start at `0x0` independently. Saying "`PC = 0x180`" alone is therefore meaningless unless bound to a specific `kernel` name.

---

## 4.3 Walking the ELF64 Header: The Hidden Split Between ABI v7 and v8

In [aiket/isa/elf.py](../../aiket/isa/elf.py#L155), `Cubin.parse(image, kernel)` unpacks the 64-byte ELF64 file header via `struct.unpack_from("<16sHHIQQQIHHHHHH", image)`. Notice which fields are validated immediately in `parse()` versus deferred until `to_bytes()` after a modification:

```text
Unpack idx  Byte off  Format  Field         Validation timing & meaning
--------------------------------------------------------------------------------
header[0]   0x00..0F  16s     e_ident       parse(): first 7B must be \x7fELF\x02\x01\x01;
                                            e_ident[8] is the CUDA ABI version (7 or 8)
header[1]   0x10      u16     e_type        parse(): must equal 2 (ET_EXEC executable)
header[2]   0x12      u16     e_machine     parse(): must equal 190 (EM_CUDA)
header[5]   0x20      u64     e_phoff       to_bytes(): checked for truncation when changed and e_phnum!=0
header[6]   0x28      u64     e_shoff       parse(): checks e_shoff + e_shnum*64 <= len(image)
header[7]   0x30      u32     e_flags       parse(): extracts major SM arch according to ABI version
header[9]   0x36      u16     e_phentsize   to_bytes(): must equal 56 when e_phnum!=0
header[10]  0x38      u16     e_phnum       to_bytes(): number of Program Header entries
header[11]  0x3A      u16     e_shentsize   parse(): must equal 64 bytes
header[12]  0x3C      u16     e_shnum       parse(): must be non-zero
header[13]  0x3E      u16     e_shstrndx    parse(): section index of .shstrtab
```

When debugging parse failures, matching exception types by stage pinpoints the cause quickly:
- Missing required section (`.text.<kernel>`, `.nv.info.<kernel>`, `.nv.constant0.<kernel>`, `.nv.info`) → `KeyError`;
- Kernel symbol missing in `.symtab`, or `0x0A` / `0x19` / `0x2F` missing in `.nv.info` → `StopIteration`;
- Invalid header field, truncated section body, non-24-byte symbol entry, or inconsistent parameter metadata → `ValueError` (or `struct.error` on out-of-bounds unpack).

### Why Do CUDA ABI v7 and v8 Read Different Bitfields of `e_flags`?

This is a subtle detail that shows up in real CUDA 13.1 inputs and is hard to guess without reading the specification (see [aiket/isa/elf.py](../../aiket/isa/elf.py#L184), referencing LLVM `BinaryFormat/ELF.h` constants `ELFABIVERSION_CUDA_V1=7` and `V2=8`):

```python
if header[0][8] == 8:
    architecture = (header[7] >> 8) & 0xFF
elif header[0][8] == 7:
    architecture = header[7] & 0xFF
else:
    raise ValueError(f'Unsupported CUDA ELF ABI version {header[0][8]}')
```

Keep **ELF ABI version** distinct from **target architecture variant (such as `sm_90a` / `sm_120a`)**:
- **ABI v7** (`e_ident[8] == 7`) stores the SM architecture number in the low 8 bits of `e_flags` (`bits 0..7`), while LLVM's legacy ABI accelerator (`a`-suffix) flag bit sits at `0x800`;
- **ABI v8** (`e_ident[8] == 8`) shifts the SM architecture number up into the next byte (`bits 8..15`), while the new ABI accelerator bit lives in the low nibble at `0x8`;
- Hardcoding `e_flags & 0xFF` on an ABI v8 cubin would misread the low flag bits as the SM number. AIKET extracts only the major SM architecture number (`90` / `120`) according to ABI version, and `to_bytes()` preserves the original 64-byte ELF header's `e_flags` verbatim (patching only `e_phoff` and `e_shoff`), so variant flags from both legacy and new ABIs remain completely intact.

### The Three-Hop Indirection from Section Names to the Symbol Table

After reading the section header table, `Cubin.parse` follows `sh_link` pointers to link metadata scattered across separate sections:

```text
e_shstrndx ──► .shstrtab (section name string table)
                  │  lookup by name
                  ├──► .text.<kernel>         (text_index)
                  │       └── sh_link ──► .symtab (ELF64 symbol table, 24 B/entry)
                  │                         ├── sh_link ──► .strtab (symbol name string table)
                  │                         └── resolves kernel's symbol_index
                  ├──► .nv.info.<kernel>      (info_index, per-kernel attributes)
                  ├──► .nv.constant0.<kernel> (constant_index, constant bank 0)
                  ├──► .nv.info               (global attributes; looks up 0x2F regcount by symbol_index)
                  └──► .nv.shared.<kernel>    (if present, reads sh_size as static shared memory size)
```

Watch out for a classic ELF pitfall here: **`SHT_NOBITS` (`sh_type == 8`)**. The static shared-memory section `.nv.shared.<kernel>` is allocated in SMEM by hardware at runtime and occupies **zero bytes on disk** inside the `.cubin` file, yet its `sh_size` is non-zero. Without checking `sh_type == 8`, bounds-checking `values[4] + values[5] > len(image)` falsely rejects valid binaries as truncated (and slicing past EOF in Python would silently return truncated bytes). That is why [aiket/isa/elf.py](../../aiket/isa/elf.py#L165) explicitly sets `body = b""` when `values[1] == 8` while preserving `Section.size`.

---

## 4.4 Dissecting `.nv.info`: NVIDIA's 4-Byte TLV Attribute Stream

`.nv.info` and `.nv.info.<kernel>` act as the CUDA driver's "spec sheet" for loading a kernel. Each section is a back-to-back sequence of **4-byte headers (`<BBH`) + optional variable-length payloads (TLV)**:

```text
Byte off   0          1          2          3          4 .. (4 + value_size - 1)
         +----------+----------+----------+----------+--------------------------+
         | format   | kind     | uint16_t (LE)       | payload bytes ...        |
         +----------+----------+----------+----------+--------------------------+
         |<------------ Fixed 4-byte header (<BBH) ->|<--- only format == 4 --->|
```

Keep the specification meaning aligned with how `decode_attributes()` ([aiket/isa/elf.py](../../aiket/isa/elf.py#L63)) actually decodes entries:
- `format == 4` (`EIFMT_SVAL`): bytes 2–3 hold `value_size`, the byte length of the trailing payload, and `NvAttribute.value` is decoded as `bytes`;
- `format in (1, 2, 3)` (the spec's `NVAL` no-value, `BVAL` 1-byte, and `HVAL` 2-byte formats): `decode_attributes()` passes the full 16-bit unsigned integer from bytes 2–3 directly to the caller as `int`, leaving higher-level code to interpret it by `kind`. For instance, `parse()` checks only that `0x19` has `isinstance(parameter_size, int)` and equals `bank_size` from `0x0A`.

The table below summarizes the key `EIATTR` records AIKET handles on real SM90 / SM120 kernels and the exact rewrite policy applied by `replace_text()` and parameter appending:

| `kind` | Name | Payload Layout | Handling in `replace_text()` / Parameter Append |
| :---: | :--- | :--- | :--- |
| `0x0A` | `EIATTR_PARAM_CBANK` | `<IHH` (8 B): `(c0_sym_idx, param_base, param_size)` | Updates `param_size` when appending `trace_buf`; preserved verbatim by `replace_text()` |
| `0x19` | `EIATTR_CBANK_PARAM_SIZE` | Integer: total parameter-area byte size | Must strictly match `param_size` in `0x0A` |
| `0x17` | `EIATTR_KPARAM_INFO` | `<IHHI` (12 B): `(index, ordinal, offset, flags)` | Legacy parameter descriptor; size in 4-byte words encoded in `flags` `bits 20..31` |
| `0x45` | `EIATTR_KPARAM_INFO_V2` | `<IHHI` (12 B): `(index, ordinal, offset, word2)` | Newer parameter descriptor; appending an 8 B parameter writes `8` directly into `word2` |
| `0x2F` | `EIATTR_REGCOUNT` (global `.nv.info`) | `<II` (8 B): `(kernel_sym_idx, register_count)` | Unchanged on the default `+0 GPR` path; updated only on an explicit `extra_registers > 0` path |
| `0x10` | `EIATTR_REQNTID` | `<III` (12 B): exact required CTA dimensions `(x, y, z)` | Distinct from `__launch_bounds__` max threads (`.maxntid`); `required_cta_dims()` returns `None` if absent, raises if duplicated or not 12 B |
| `0x29` | Scalar sets such as mask register IDs | Listed in `scalar_attributes` | Stores register IDs rather than instruction PCs; preserved verbatim |
| `0x1C` & 5 more | Pure PC lists (`0x1C, 0x1D, 0x25, 0x27, 0x28, 0x31`) | Sequence of `<I` (multiple of 4 B) | **Every old PC rewritten via `pc_map[old_pc]`** (raises `KeyError` on missing key) |
| `0x34` | `EIATTR_INDIRECT_BRANCH_TARGETS` | `<III` `(brx_pc, flags=0, count)` + `count × <I` target PCs | Requires `entry_map`; rejects `flags != 0`, `count == 0`, truncation, and duplicate `brx_pc` (cross-attribute duplicate check runs in `indirect_targets()`); **`brx_pc` uses `pc_map`, targets use `entry_map`** |
| `0x39` / `0x40` / `0x44` | `MBARRIER` (16 B) / `INSTR_REG_MAP` (12 B) / `UNUSED_LOAD` (8 B) | Fixed-stride records whose first 4 B hold an old PC | Checks total length is a multiple of stride; **rewrites only the first 4 B of each record to `pc_map[old_pc]`** |
| `0x55` | `EIATTR_ANNOTATIONS` | 8 B records: `<II` `(tag, old_pc)` | Checks length is a multiple of 8 B and `tag == 1`; rewrites `old_pc -> pc_map[old_pc]` |
| Any unrecognized `kind` | Unknown attribute | Unknown whether it contains instruction PCs | **`replace_text()` immediately raises `ValueError` while walking the selected kernel's attributes (Fail-Closed)** |

### Why Must `0x34` Use Both `pc_map` and `entry_map`? A Hand Example

Suppose the original kernel has an indirect branch `BRX` at `0x00` with a valid jump target at `0x10`. Now we insert a 1-instruction (16 B) probe before `0x00` and another 1-instruction (16 B) probe before `0x10`:

```text
Old PC    What lands in the new layout
-----------------------------------------------------------------
(probe)   New 0x00: probe inserted before old 0x00
Old 0x00  New 0x10: original BRX instruction body      ──► pc_map[0x00]    = 0x10
(probe)   New 0x20: probe inserted before old 0x10     ──► entry_map[0x10] = 0x20
Old 0x10  New 0x30: original target instruction body   ──► pc_map[0x10]    = 0x30
```

When rewriting the `0x34` record, the branch instruction address becomes `pc_map[0x00] = 0x10` (pointing at the actual `BRX` word), while the target table entry becomes `entry_map[0x10] = 0x20`—so an indirect jump landing on old `0x10` **executes the probe before old `0x10` first, and then executes old `0x10` itself**, never dropping an event!

---

## 4.5 Source Walkthrough: How `append_u64_parameter()` Adds a Parameter Out of Thin Air

The standalone backend needs to write trace events into a device buffer `trace_buf` at runtime, even though the original kernel signature has no `trace_buf` argument:

```cpp
// Original kernel parameter area (suppose parameter_base = 0x160, total size 20 = 0x14 bytes):
// arg 0 (0x00..0x0F, 16 B) + arg 1 (0x10..0x13, 4 B)
```

`append_u64_parameter()` in [aiket/isa/elf.py](../../aiket/isa/elf.py#L347) directly edits the `.cubin`'s parameter metadata and constant bank 0, turning the kernel into one that natively takes an extra 8-byte-aligned `uint64_t` argument:

```text
Before append (c[0x0] parameter area, parameter_base = 0x160, old_size = 20 = 0x14):
  0x160..0x16F  arg 0 (16 B)
  0x170..0x173  arg 1 (4 B)
  0x174..0x177  [4 B padding for 8-byte alignment]

After append (aligned_offset = ((20 + 7) // 8) * 8 = 24 = 0x18, new_size = 32 = 0x20):
  0x178..0x17F  arg 2 (trace_buf, 8 B)  ◄── c0_offset = 0x160 + 0x18 = 0x178
```

Walk through the core logic in [aiket/isa/elf.py](../../aiket/isa/elf.py#L347):

```python
constant_symbol, parameter_base, old_size = struct.unpack('<IHH', bank_payload)
aligned_offset = ((old_size + 7) // 8) * 8          # 1. Align relative param offset to 8 bytes
new_size = aligned_offset + 8
new_ordinal = max(kparam_ordinals) + 1              # 2. Requires at least one existing 12 B KPARAM record

if uses_kparam_v2:
    # 3a. If any existing KPARAM uses 0x45, emit a V2 record (last field stores byte size 8 directly)
    new_kparam = NvAttribute(4, 0x45, struct.pack('<IHHI', 0, new_ordinal, aligned_offset, 8))
else:
    # 3b. Legacy 0x17: byte_size/4 in bits 20..31 (8 B => 2 << 20), plus 64-bit scalar flags 0x0001F000
    kparam_flags = (2 << 20) | 0x0001F000
    new_kparam = NvAttribute(4, 0x17, struct.pack('<IHHI', 0, new_ordinal, aligned_offset, kparam_flags))

attributes[param_bank_index].value = struct.pack('<IHH', constant_symbol, parameter_base, new_size)
attributes[param_size_index].value = new_size
attributes.insert(first_kparam_index, new_kparam)   # 4. Insert before the first KPARAM to preserve descending order
self.sections[self.info_index].data = encode_attributes(attributes)

c0_offset = parameter_base + aligned_offset
needed_c0_size = parameter_base + new_size
c0_section = self.sections[self.constant_index]
if len(c0_section.data) < needed_c0_size:
    c0_section.data = c0_section.data + bytes(needed_c0_size - len(c0_section.data))
# 5. Grow constant_symbol's st_size in .symtab so symbol bounds match the enlarged section
symbol_size_offset = constant_symbol * 24 + 16
old_sym_size = struct.unpack_from('<Q', symbols, symbol_size_offset)[0]
if old_sym_size < len(c0_section.data):
    struct.pack_into('<Q', symbols, symbol_size_offset, len(c0_section.data))
```

Connecting this device-side coordinate chain to the host-side injector ([aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp#L594)) makes the whole mechanism click:
- **`kernelParams` pointer-array path**: the injector queries the driver for the original parameter count `N`, builds a new array of length `N + 1`, and writes `&g_tl_buf_ptr` at index `N`;
- **Packed `extra` buffer path**: the injector copies the original packed argument buffer into a larger buffer, writes the `trace_buf` pointer at `aligned_offset`, and updates the total buffer size to `new_size`;
- The CUDA driver then loads that value into `c[0x0][c0_offset]`, where the device-side `INIT` probe reads it directly with `ULDC.64` / `LDCU.64`!

---

## 4.6 When Machine Code Grows: Who Rewrites What?

It is easy to blur "machine-code branch relocation" and "ELF container rewriting." The division of responsibility below maps out all three parties precisely (see [aiket/isa/elf.py](../../aiket/isa/elf.py#L406) and [aiket/instrumentation/relocation.py](../../aiket/instrumentation/relocation.py#L262)):

| Stage / Owner | What It Rewrites | Key Boundaries & Rejection Conditions |
| :--- | :--- | :--- |
| **Caller (e.g., `standalone.py`)** | Rewrites relative offsets inside `BRA` / `CALL.REL.NOINC` instruction words in `.text`; calls `rewrite_constant2_words()` to patch `.nv.constant2.<kernel>` jump-table entries | Completed before calling `replace_text()` |
| **`Cubin.replace_text(text, pc_map, entry_map)`** | 1. Rewrites whitelisted PC lists, structured PC records, and `0x34` in `.nv.info.<kernel>`;<br>2. Replaces `.text.<kernel>` bytes and updates the kernel primary symbol's `st_size`;<br>3. Updates `st_value`/`st_size` of other `STT_FUNC` subfunction symbols in the same `.text` section (preferring `entry_map`, falling back to `pc_map`, and handling `old_end` right at the old section end explicitly);<br>4. Clears stale `.debug_line` / `.debug_frame` / `.nv_debug_line_sass` sections and their relocations, recording `dropped_debug_sections` | Rejects `text` not a multiple of 16 B; rejects any non-empty `SHT_REL(9)`/`SHT_RELA(4)` section whose `sh_info` targets the selected `.text`; rejects unknown `EIATTR` kinds |
| **`Cubin.to_bytes()`** | 1. Keeps the original 64 B ELF header and lays out all sections in index order (including empty and `SHT_NOBITS` sections), zero-padding to `max(alignment, 1)`;<br>2. Emits the new `Section Header Table` and `Program Header Table`, patching `e_phoff` (offset 32) and `e_shoff` (offset 40);<br>3. Recomputes `PT_PHDR (6)` (and any segment covering the original phdr table) and `PT_LOAD (1)` bounds: file-backed segments recompute from non-empty file members while preserving the original `p_memsz - p_filesz` delta; zero-file `SHT_NOBITS` segments verify that summed or sequentially aligned `p_memsz` matches and that all member sections share one new offset | Returns `self.original` untouched if `changed == False`; requires `e_phentsize == 56` whenever `e_phnum != 0`; raises `ValueError` on unsupported `p_type` or mismatched segment bounds |

---

## 4.7 Hands-On Lab (CPU Only)

> Prerequisites: run from the repository root with Python `>= 3.10` (no GPU or `nvcc` required).

The script below constructs a **synthetic ELF for round-trip testing `Cubin.parse()`** (following ELF gABI symbol ordering: `STB_LOCAL` `c0_sym` precedes `STB_GLOBAL` `demo_kernel`; the parameter area is 20 bytes = 16 B `arg0` + 4 B `arg1`; `.text` uses zero bytes as a placeholder and omits program headers). Run it to observe firsthand:
1. `append_u64_parameter()` aligns the 20 B parameter area up to `0x18` and appends an 8 B pointer at `c0_offset = 0x178`;
2. `c0_sym`'s `st_size` in `.symtab` grows in lockstep from `0x174` to `0x180`;
3. `to_bytes()` re-serializes cleanly and parses right back through `Cubin.parse()`.

```python
import struct
from aiket.elf import Cubin, NvAttribute, decode_attributes, encode_attributes

def make_synthetic_elf(*, abi_version: int = 8, arch: int = 120, use_v2: bool = True) -> bytes:
    kernel = "demo_kernel"
    param_base, param_size = 0x160, 20  # arg0: offset 0x00 (16 B), arg1: offset 0x10 (4 B)
    shstrtab = (
        b"\x00.shstrtab\x00.strtab\x00.symtab\x00.nv.info\x00"
        b".nv.info.demo_kernel\x00.nv.constant0.demo_kernel\x00.text.demo_kernel\x00"
    )
    strtab = b"\x00c0_sym\x00demo_kernel\x00"
    # Follow ELF symbol ordering: STB_LOCAL (c0_sym, idx=1, section=6) before STB_GLOBAL (demo_kernel, idx=2, section=7)
    symtab = (
        struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
        + struct.pack("<IBBHQQ", strtab.index(b"c0_sym"), 0x01, 0, 6, 0, param_base + param_size)
        + struct.pack("<IBBHQQ", strtab.index(b"demo_kernel"), 0x12, 0, 7, 0, 32)
    )
    global_info = encode_attributes([NvAttribute(4, 0x2F, struct.pack("<II", 2, 32))])
    kparam_kind = 0x45 if use_v2 else 0x17
    w_arg1 = 4 if use_v2 else ((1 << 20) | 0x0001F000)
    w_arg0 = 16 if use_v2 else ((4 << 20) | 0x0001F000)
    kernel_info = encode_attributes([
        NvAttribute(4, 0x0A, struct.pack("<IHH", 1, param_base, param_size)),
        NvAttribute(3, 0x19, param_size),
        # CUDA stores KPARAM entries in descending ordinal order (ordinal 1 before ordinal 0)
        NvAttribute(4, kparam_kind, struct.pack("<IHHI", 0, 1, 0x10, w_arg1)),
        NvAttribute(4, kparam_kind, struct.pack("<IHHI", 0, 0, 0x00, w_arg0)),
    ])
    specs = [
        (".shstrtab", 3, 0, 0, 0, 1, 0, shstrtab),
        (".strtab", 3, 0, 0, 0, 1, 0, strtab),
        (".symtab", 2, 0, 2, 2, 8, 24, symtab),  # sh_info=2 marks first non-local symbol index
        (".nv.info", 0x70000000, 0, 3, 0, 4, 0, global_info),
        (".nv.info.demo_kernel", 0x70000000, 0, 3, 7, 4, 0, kernel_info),
        (".nv.constant0.demo_kernel", 1, 2, 0, 7, 4, 0, bytes(param_base + param_size)),
        (".text.demo_kernel", 1, 6, 3, 0, 128, 0, bytes(32)),
    ]
    out = bytearray(64)
    sh_rows = [struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    for name, stype, flags, link, info, align, entsize, data in specs:
        out.extend(bytes((-len(out)) % align))
        off = len(out)
        out.extend(data)
        sh_rows.append(struct.pack("<IIQQQQIIQQ", shstrtab.index(name.encode()), stype, flags, 0, off, len(data), link, info, align, entsize))
    out.extend(bytes((-len(out)) % 8))
    shoff = len(out)
    for row in sh_rows:
        out.extend(row)
    e_ident = b"\x7fELF\x02\x01\x01\x33" + bytes([abi_version]) + bytes(7)
    e_flags = (arch << 8) if abi_version == 8 else arch
    struct.pack_into("<16sHHIQQQIHHHHHH", out, 0, e_ident, 2, 190, 1, 0, 0, shoff, e_flags, 64, 0, 0, 64, len(sh_rows), 1)
    return bytes(out)

raw = make_synthetic_elf(abi_version=8, arch=120, use_v2=True)
cubin = Cubin.parse(raw, "demo_kernel")
old_c0_sym_size = struct.unpack_from("<Q", cubin.sections[cubin.symbol_table_index].data, 1 * 24 + 16)[0]
print(f"Before: arch=SM{cubin.arch}, regs={cubin.register_count}, param_size={cubin.parameter_size}, c0_sym_size={old_c0_sym_size:#x}")

ordinal, c0_offset = cubin.append_u64_parameter()
patched = Cubin.parse(cubin.to_bytes(), "demo_kernel")
new_c0_sym_size = struct.unpack_from("<Q", patched.sections[patched.symbol_table_index].data, 1 * 24 + 16)[0]
attrs = decode_attributes(patched.sections[patched.info_index].data)
kparams = [struct.unpack("<IHHI", a.value) for a in attrs if a.kind in (0x17, 0x45)]
print(f"Appended: ordinal={ordinal}, c0_offset={c0_offset:#x}")
print(f"After : param_size={patched.parameter_size}, c0_len={len(patched.sections[patched.constant_index].data):#x}, c0_sym_size={new_c0_sym_size:#x}")
print(f"KPARAM(ord,off,sz)={[(k[1], hex(k[2]), k[3]) for k in kparams]}")
```

Expected output:

```text
Before: arch=SM120, regs=32, param_size=20, c0_sym_size=0x174
Appended: ordinal=2, c0_offset=0x178
After : param_size=32, c0_len=0x180, c0_sym_size=0x180
KPARAM(ord,off,sz)=[(2, '0x18', 8), (1, '0x10', 4), (0, '0x0', 16)]
```

Notice the three coupled updates verified by the output:
1. Starting from `param_size = 20 (0x14)`, 8-byte alignment advances the new parameter offset to `0x18` (`c0_offset = 0x160 + 0x18 = 0x178`), raising total parameter size from `20` to `32`;
2. `c0_sym`'s `st_size` in `.symtab` grows in lockstep from `0x174` to `0x180`, matching the exact length of `.nv.constant0.demo_kernel`;
3. The new parameter `ordinal = 2` is inserted ahead of `ordinal = 1`, preserving descending `2, 1, 0` order and the `0x45` encoding style.

---

## Summary & Next Chapter

This chapter took `.cubin` apart at the byte level: sorting out the five address coordinate systems, decoding CUDA ABI v7/v8 and the `<BBH` TLV stream in `.nv.info`, verifying the five coupled updates inside `append_u64_parameter()`, and drawing the exact boundary between caller, `replace_text()`, and `to_bytes()`.

With a surgical tool that safely reads and writes `.cubin` containers, the next problem is deciding *which* SASS instructions correspond to a given line of source code. The next chapter, [05 `-lineinfo` Line Tables and Compiler-Optimized `@OCC` Regions](05-lineinfo-and-occ-regions.md), walks through `nvdisasm --print-line-info-inline` output and shows how the optimizer interleaves, splits, and duplicates a single source line across multiple machine-code regions.
