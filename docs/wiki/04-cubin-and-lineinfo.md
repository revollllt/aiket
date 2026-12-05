# 04 From a Cubin's Section Table to a Line of CUDA

> Language: **English** | [中文](04-cubin-and-lineinfo.zh.md) | [Handbook Home](README.md)
>
> **Chapter goal**: Locate machine code, parameter storage, and source frames from a kernel name, and identify every location that must be updated when code grows.
>
> **Source files**: [elf.py](../../aiket/elf.py), [lineinfo.py](../../aiket/lineinfo.py)

When a book is re-typeset, Chapter 3 is still called Chapter 3, yet its page numbers may change. Both an index entry reading "see page 42" and body text mentioning "iteration 42" contain a number, yet only the first should shift. When adding probes to a cubin, the first step is recognizing which numbers point to instructions.

## How Many Addresses Does One Instruction Have?

A cubin is a binary image that the GPU can load. This chapter deals with CUDA's little-endian ELF64 executables. A single image may contain multiple named text sections, each with its own starting address.

```text
Start of file
  |
  +-- ELF header -------> section header table
  |                          |
  |                          +-- section name table
  |                          +-- .text.<kernel>
  |                          +-- .nv.info.<kernel>
  |                          +-- .nv.constant0.<kernel>
  |                          +-- ...
  |
  +-- program headers --> segments used at load time
```

The lines in the diagram show indexing relationships. The physical order of sections and tables in the file must always be read from the header.

| Coordinate | Origin | Purpose |
| --- | --- | --- |
| File offset | First byte of the cubin | Extract the contents of a section |
| Instruction PC | Start of the selected text section | Identify a specific SASS instruction |
| Instruction slot index | First instruction of the same text section | Iterate over fixed-width instructions |
| Parameter relative offset | Start of the kernel parameter region | Lay out passed argument values |
| Constant bank offset | Start of constant bank 0 | Access parameters from instructions |

Every instruction discussed in this handbook occupies 16 bytes. Suppose the text section begins at file offset `0x800` and the disassembly shows `/*0030*/`. You can work out the exact byte slice by hand:

```text
slot                 = 0x30 / 16 = 3
section-relative PC  = 0x30
file offset          = 0x800 + 0x30 = 0x830
bytes                = image[0x830:0x840]
```

Another section can also contain `/*0030*/`. Keeping the kernel name is the only way to interpret that coordinate unambiguously.

## Walking the Directory from the ELF Header

`Cubin.parse(image, kernel)` first verifies that the image is at least 64 bytes long, starts with the little-endian ELF64 identification bytes, has type `ET_EXEC` (2) and machine ID 190, and has a non-empty section header table with standard 64-byte entries.

The header is unpacked with `<16sHHIQQQIHHHHHH`. The table below lists the file offsets used in this chapter, in bytes.

| File offset | Field | What it is used for |
| --- | --- | --- |
| 8 | ABI version in `e_ident` | Selects where the SM number is stored |
| 32 | `e_phoff` | Locates the program header table |
| 40 | `e_shoff` | Locates the section header table |
| 48 | `e_flags` | Extracts the architecture number |
| 58 | `e_shentsize` | Sets the section header stride |
| 60 | `e_shnum` | Gives the number of section headers |
| 62 | `e_shstrndx` | Finds the string table holding section names |

When the ABI version is 7, the SM number lives in bits 0–7 of `e_flags`. When it is 8, it lives in bits 8–15. Any other ABI version causes the parser to raise an error. Extracting the architecture number and proving that a backend supports that architecture are two separate steps.

`named_section_headers` uses each entry's `sh_name` as an offset into the string table and reads up to the terminating zero byte. `elf_function_names` lists every non-empty suffix after `.text.` in file order.

```text
sh_name ------> "...\0.text.demo\0.nv.info.demo\0..."
                      |
                      +--> ".text.demo" --> "demo"

Two named .text sections
  -> elf_function_names returns both names
  -> discover_single_kernel raises an error listing the candidates
```

`Cubin.parse` operates on the exact name chosen by the caller. It follows `.text.<kernel>`'s `link` field to the symbol table, then follows the symbol table's `link` field to the symbol-name string table. ELF64 symbol entries must be 24 bytes wide here.

## Reading Kernel Resources from Sections

`.text.<kernel>` supplies the machine code. `.nv.info.<kernel>` describes attributes specific to that kernel, such as its parameters. The global `.nv.info` section also holds kernel-related metadata, where a symbol index identifies which kernel each attribute belongs to.

```text
.text.demo ----link----> symbol table ----link----> names
                             |
                             +-- symbol index of "demo"
                                        |
.nv.info -- kind 0x2f: (symbol, count) --+
                                        |
                                        v
                                  register_count
```

When `.nv.shared.<kernel>` is present, its section `size` gives the static shared memory size; when absent, the size is 0. A section of type `SHT_NOBITS` (8) can declare a non-zero size without occupying bytes in the file, so you cannot slice that range straight out of the raw image.

CUDA attributes have a 4-byte header. The first two bytes give the format and kind, and the next two form a little-endian unsigned 16-bit integer. Format 4 treats that integer as the byte length of the payload that follows; formats 1, 2, and 3 treat it directly as the attribute value.

```text
offset    0        1         2        3       4 ...
        +--------+--------+--------+--------+-------------+
        | format | kind   | uint16 LE       | payload ... |
        +--------+--------+--------+--------+-------------+
                                             format 4 only
```

The snippet below constructs two attributes on the CPU. The first gives the parameter region size; the second uses 8 bytes to store the parameter symbol index, base offset, and size.

```python
from struct import pack, unpack
from aiket.elf import decode_attributes, encode_attributes

raw = bytes.fromhex("03 19 14 00 04 0a 08 00")
raw += pack("<IHH", 3, 0x160, 20)
size, bank = decode_attributes(raw)
print(size.kind, size.value)
print(unpack("<IHH", bank.value))
print(encode_attributes([size, bank]) == raw)
```

Expected output (the symbol index and base offset here are synthetic teaching values):

```text
25 20
(3, 352, 20)
True
```

On real binaries, the parser also checks that the bank symbol's section index matches `.nv.constant0.<kernel>` and that both parameter sizes agree. `required_cta_dims()` reads attribute `0x10` separately and, if present, requires a single entry holding exactly three 32-bit dimensions.

## Why Appending One Pointer Touches the Symbol Table

`append_u64_parameter()` first finds the highest existing parameter ordinal, then aligns the old region end to an 8-byte boundary. Continuing the example above, suppose the highest existing ordinal is 2:

```text
parameter_base                          0x160
old_size                                   20
aligned_offset = ceil(20 / 8) * 8          24
new_size       = 24 + 8                    32
new_ordinal    = 2 + 1                      3
c0_offset      = 0x160 + 24              0x178
```

The function returns `(3, 0x178)`. The offset stored inside the parameter descriptor is 24. Using 24 directly in SASS as an absolute offset into constant bank 0 would read the wrong memory.

| Modified object | Reason for update |
| --- | --- |
| `0x17` or `0x45` parameter descriptor | Tells the loader the new parameter's ordinal and size |
| `0x0A` and `0x19` | Both attributes must reflect the extended parameter region size |
| `constant0` contents | Zero-padded out to the new parameter region end if too short |
| Corresponding constant symbol | Enlarged if the old symbol size no longer covers the region |

If the original binary uses the newer `0x45` parameter descriptor, the appended entry uses that encoding as well. The legacy `0x17` format packs size and flags into its final field, so the two formats cannot be swapped verbatim.

## Line Numbers Come from the Disassembler

`line_info_listing` locates `nvdisasm` on `PATH` and runs the equivalent of the following command, placing source paths, inline call sites, and SASS into a single listing:

```bash
nvdisasm --print-line-info-inline mla_decode.cubin
```

Source-level mapping requires a build compiled with `-lineinfo`. The Python side consumes the disassembler listing; `Cubin.parse` itself does not interpret DWARF line programs.

`parse_source_rows` locates the exact `.text.<kernel>` section declaration or label. Consecutive source-location comments build up the frame stack for an instruction. When no new location comment appears, subsequent instructions inherit the most recent frames.

```python
from aiket.lineinfo import parse_source_rows

listing = """
.text.demo:
//## File "/src/ops.cuh", line 7 inlined at "/src/k.cu", line 42
/*0000*/ MOV R2, RZ ;
/*0010*/ @P0 EXIT ;
"""
for row in parse_source_rows(listing, "demo"):
    print(hex(row.pc), row.text, row.frames)
```

Expected output preserves full paths and parses PCs as hexadecimal:

```text
0x0 MOV R2, RZ (('/src/ops.cuh', 7), ('/src/k.cu', 42))
0x10 @P0 EXIT (('/src/ops.cuh', 7), ('/src/k.cu', 42))
```

If the listing yields zero parsed instructions, the function raises an error. If instructions parse cleanly but no location comment precedes the opening ones, their `frames` tuple can be empty. That distinction is why "can be disassembled" and "can be mapped by source line" must be checked separately.

## Which Old Addresses Still Matter After Code Grows

Suppose two instructions are inserted immediately before old PC `0x30`, with no earlier edits. A branch targeting that address should enter the probe first, whereas metadata describing the original instruction should still point to the original instruction.

```text
Old PC        New entry (entry_map)   Original instr new PC (pc_map)
0x20          0x20                    0x20
0x30          0x30  probe[0]          0x50  original[0x30]
              0x40  probe[1]
0x40          0x60                    0x60
```

`replace_text` translates ordinary instruction-offset lists through `pc_map`. In `0x34` indirect-branch records, the source PC goes through `pc_map` while the target PC goes through `entry_map`. Even when the two tables happen to hold identical values, their meanings remain distinct.

| Metadata example | How it is handled |
| --- | --- |
| `0x1C` and other PC lists | Every 32-bit PC entry is remapped |
| `0x39`, `0x40`, `0x44` | Strides of 16, 12, and 8 bytes respectively; only the leading PC of each record is rewritten |
| `0x55` annotations | Recognizes tag 1 and rewrites the PC that follows |
| `0x10` CTA dims, `0x29` mask register index | Attribute values are preserved unchanged |
| Unrecognized attribute kind | Stops instruction relocation and raises an error |

Replacement also updates the kernel symbol's size and the ranges of any sub-function symbols inside the same text section. If a non-empty ELF relocation section targets the selected text section, the current implementation refuses the replacement.

Old line tables still carry pre-rewrite addresses. The implementation clears the contents of `.debug_line`, `.debug_frame`, `.nv_debug_line_sass`, and their associated relocation sections, recording their names in `dropped_debug_sections`. Always resolve source lines against the original cubin.

## Inspecting a Real Kernel Yourself

Run from the repository root. The build target below is for Hopper; you can also choose `sm_120a` following the example instructions.

```bash
nvcc -arch=sm_90a -O3 --use_fast_math -lineinfo \
  -I aiket/include -cubin examples/mla_decode/mla_decode.cu \
  -o mla_decode.cubin
```

```python
from pathlib import Path
from aiket.elf import Cubin, discover_single_kernel
from aiket.lineinfo import line_info_listing, parse_source_rows

path = Path("mla_decode.cubin")
image = path.read_bytes()
name = discover_single_kernel(image)
kernel = Cubin.parse(image, name)
rows = parse_source_rows(line_info_listing(path), name)
print(name, kernel.arch, len(kernel.text) % 16)
print(next(row.frames for row in rows if row.frames))
```

When compiled with the Hopper command above and producing a single named kernel, the first line prints `mla_decode_kernel 90 0`. The absolute path on the second line depends on where the binary was compiled. See the example kernel in [mla_decode.cu](../../examples/mla_decode/mla_decode.cu).

`to_bytes()` returns the original image untouched when no edits were made. When edits occur, it lays out sections according to their alignment requirements, preserves section and symbol indices, and rewrites the section header table along with supported program headers. To inspect an instruction in the emitted file, look up its file offset in the new section table.

## Summary and Next Chapter

You can now go from an original cubin to instructions annotated with source frames. The next chapter selects recording boundaries from the multiple machine-code spans corresponding to a loop body and recovers the current iteration number.

[Previous · 03](03-tracing-modes.md) · [Next · 05](05-line-mapping-and-payloads.md)
