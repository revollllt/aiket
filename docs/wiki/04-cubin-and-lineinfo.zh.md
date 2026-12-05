# 04 从 cubin 的节表找到一行 CUDA

> 语言：**中文** | [English](04-cubin-and-lineinfo.md) | [目录首页](README.zh.md)
>
> **本章目标**：从一个内核名找到机器码、参数区和源码帧，并说明代码变长后哪些位置必须随之更新。
>
> **对应源码**：[elf.py](../../aiket/elf.py)、[lineinfo.py](../../aiket/lineinfo.py)

一本书重新排版后，第三章仍叫第三章，页码却可能变了。书末索引项「见第 42 页」和正文里的「第 42 次迭代」都含数字，只有前者应该跟着改。给 cubin 加探针时，第一步就是认出哪些数字指向指令。

## 同一条指令有几个地址

cubin 是 GPU 可以加载的二进制映像。本章处理 CUDA 的小端 ELF64 可执行文件。一个映像可以包含多个具名代码节，每个节有自己的起点。

```text
文件开头
  |
  +-- ELF header -------> section header table
  |                          |
  |                          +-- section name table
  |                          +-- .text.<kernel>
  |                          +-- .nv.info.<kernel>
  |                          +-- .nv.constant0.<kernel>
  |                          +-- ...
  |
  +-- program headers --> 装载时使用的段
```

图中连线表示索引关系。各节与表的物理次序应从文件头读取。

| 坐标 | 原点 | 用途 |
| --- | --- | --- |
| 文件偏移 | cubin 第一个字节 | 取出某一节的内容 |
| 指令 PC | 所选代码节的开头 | 指定某条 SASS 指令 |
| 指令槽下标 | 同一代码节的第一条指令 | 遍历等宽指令 |
| 参数相对偏移 | 内核参数区的开头 | 排列传入的值 |
| 常量区偏移 | constant bank 0 的开头 | 指令访问参数 |

本书讨论的指令占 16 字节。假设代码节位于文件偏移 `0x800`，反汇编显示 `/*0030*/`，可手算出读取范围。

```text
slot                 = 0x30 / 16 = 3
section-relative PC  = 0x30
file offset          = 0x800 + 0x30 = 0x830
bytes                = image[0x830:0x840]
```

另一节也可以有 `/*0030*/`。保留内核名才能唯一解释这个坐标。

## 沿 ELF 头查目录

`Cubin.parse(image, kernel)` 先检查映像至少有 64 字节，开头标识为小端 ELF64，类型为 `ET_EXEC`（2），机器编号为 190，节表使用普通 64 字节条目且非空。

读取头部使用 `<16sHHIQQQIHHHHHH`。下表列出本章用到的部分文件偏移，单位为字节。

| 文件偏移 | 字段 | 读出后做什么 |
| --- | --- | --- |
| 8 | `e_ident` 中的 ABI 版本 | 选择 SM 编号的位置 |
| 32 | `e_phoff` | 定位程序头表 |
| 40 | `e_shoff` | 定位节表 |
| 48 | `e_flags` | 提取架构编号 |
| 58 | `e_shentsize` | 确定节表步长 |
| 60 | `e_shnum` | 确定条目数 |
| 62 | `e_shstrndx` | 找到存放节名的字符串表 |

ABI 版本为 7 时读 `e_flags` 的位 0 至 7。版本为 8 时读位 8 至 15。遇到其他 ABI 版本，解析器报错。取出架构编号与证明后端支持该架构是两个步骤。

`named_section_headers` 从每个条目的 `sh_name` 得到名字在字符串表内的偏移，一直读到零字节。`elf_function_names` 按文件顺序列出 `.text.` 后缀非空的名字。

```text
sh_name ------> "...\0.text.demo\0.nv.info.demo\0..."
                      |
                      +--> ".text.demo" --> "demo"

两个具名 .text 节
  -> elf_function_names 返回两个名字
  -> discover_single_kernel 报错并列出候选
```

`Cubin.parse` 使用调用者选中的精确名字。它沿 `.text.<kernel>` 的 `link` 找到符号表，再沿符号表的 `link` 找符号名字符串。ELF64 符号条目在这里必须为 24 字节。

## 从节的内容读出内核资源

`.text.<kernel>` 提供机器码。`.nv.info.<kernel>` 描述本内核的参数等属性。全局 `.nv.info` 中也有与内核有关的信息，其中的符号索引指明属性属于哪个内核。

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

`.nv.shared.<kernel>` 存在时取节的 `size` 作为静态共享内存大小，缺席时取 0。类型为 `SHT_NOBITS`（8）的节可以声明非零大小而没有文件内容，不能从文件里硬切出这段字节。

CUDA 属性有四字节头。前两个字节分别是格式与种类，后两字节是小端整数。格式 4 把整数当后续载荷长度，格式 1、2、3 直接把它当值。

```text
offset    0        1         2        3       4 ...
        +--------+--------+--------+--------+-------------+
        | format | kind   | uint16 LE       | payload ... |
        +--------+--------+--------+--------+-------------+
                                             仅格式 4
```

下面在 CPU 上构造两个属性。第一项给出参数大小，第二项用 8 个字节给出参数所在符号、参数区起点和大小。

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

预期输出如下。这里的符号编号与起点是教学输入。

```text
25 20
(3, 352, 20)
True
```

在真实文件中，解析器还会检查 bank 所指符号的节索引是否等于 `.nv.constant0.<kernel>` 的索引，以及两处参数大小是否一致。`required_cta_dims()` 单独读取 `0x10` 属性，如存在，要求只有一项且恰为三个 32 位维度。

## 加一个指针为什么会动到符号表

`append_u64_parameter()` 先查已有参数的最大序号，再按 8 字节对齐旧区尾。沿用上例，假设旧参数最大序号为 2。

```text
parameter_base                          0x160
old_size                                   20
aligned_offset = ceil(20 / 8) * 8          24
new_size       = 24 + 8                    32
new_ordinal    = 2 + 1                      3
c0_offset      = 0x160 + 24              0x178
```

函数返回 `(3, 0x178)`。参数条目中的偏移为 24。若在 SASS 里拿 24 当 constant bank 0 的绝对偏移，会读到别的内容。

| 被改对象 | 改动理由 |
| --- | --- |
| `0x17` 或 `0x45` 参数描述 | 让加载器知道多了第几个参数、占多大 |
| `0x0A` 和 `0x19` | 两个属性都需要反映新的区长 |
| constant0 内容 | 长度不够时补零到新参数区末尾 |
| 对应常量符号 | 旧符号大小不够时增大 |

原文件使用新版 `0x45` 描述时，新条目也用该编码。旧版 `0x17` 的末字段包含尺寸和标志，两种格式不能逐字互换。

## 行号来自反汇编器

`line_info_listing` 查找 `PATH` 上的 `nvdisasm` 并执行以下等价命令。源码路径、内联调用点和 SASS 会出现在同一份清单中。

```bash
nvdisasm --print-line-info-inline mla_decode.cubin
```

该步骤需要带 `-lineinfo` 的构建才能按源码定位。Python 端消费清单，`Cubin.parse` 本身不负责解释 DWARF 行程序。

`parse_source_rows` 找到精确的 `.text.<kernel>` 节声明或标签。相邻的源码位置注释可以构成一条指令的帧序列。没有新位置注释时，后续指令沿用最近的帧。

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

预期输出保留完整路径，PC 按十六进制解析。

```text
0x0 MOV R2, RZ (('/src/ops.cuh', 7), ('/src/k.cu', 42))
0x10 @P0 EXIT (('/src/ops.cuh', 7), ('/src/k.cu', 42))
```

如果清单里连一条指令都没解析出来，函数报错。如果能读出指令，但开头没有位置注释，该处的 `frames` 可以为空。这个区别解释了「能反汇编」和「能按行定位」为什么需要分别检查。

## 代码变长后，哪些旧地址仍有意义

在旧 `0x30` 前插入两条指令。假设此前没有其他改动。跳进这个位置的分支应先执行探针，而描述原指令的元数据仍应指向原指令。

```text
旧 PC         新入口 entry_map       原指令新 PC pc_map
0x20          0x20                  0x20
0x30          0x30  probe[0]        0x50  original[0x30]
              0x40  probe[1]
0x40          0x60                  0x60
```

`replace_text` 把普通指令偏移列表中的 PC 经 `pc_map` 翻译。`0x34` 间接分支记录中，源指令走 `pc_map`，目标走 `entry_map`。两张表里的值可能一样，含义始终不同。

| 元数据示例 | 如何处理 |
| --- | --- |
| `0x1C` 等 PC 列表 | 每个 32 位 PC 都做映射 |
| `0x39`、`0x40`、`0x44` | 条目步长分别为 16、12、8 字节，只改每项开头的 PC |
| `0x55` 注释 | 识别 tag 1，改随后的 PC |
| `0x10` 块维度、`0x29` 掩码寄存器编号 | 保留属性值 |
| 未识别的属性种类 | 停止指令重定位并报错 |

替换还更新内核符号大小，以及同一代码节里的子函数符号范围。若非空 ELF 重定位节以所选代码节为目标，当前实现拒绝这次替换。

旧行表含有改写前的地址。实现清空 `.debug_line`、`.debug_frame`、`.nv_debug_line_sass` 及其对应的重定位节内容，在 `dropped_debug_sections` 留下名称。因此，查源行应使用原始 cubin。

## 自己查看一个真实的内核

从仓库根目录执行。下面的构建目标适用于 Hopper，也可按示例说明选择 `sm_120a`。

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

按上述 Hopper 命令编译、且生成单一具名内核时，首行应为 `mla_decode_kernel 90 0`。第二行的绝对路径与编译地点有关。示例内核见 [mla_decode.cu](../../examples/mla_decode/mla_decode.cu)。

`to_bytes()` 在没有改动时直接返回原映像。发生改动时，它按对齐要求重新排列节，保留节与符号索引，重写节表及受支持的程序头。检查某条指令要用新表里的文件偏移。

## 小结与下一章

现在可以从原始 cubin 找到带源码帧的指令。下一章从一行循环体对应的多段机器码中选择记录边界，再还原当前迭代编号。

[上一章 · 03](03-tracing-modes.zh.md) · [下一章 · 05](05-line-mapping-and-payloads.zh.md)
