# 04 Cubin ELF64 结构、`.nv.info` 与常量参数区

> 语言：**中文**（英文版待全书定稿后同步） | [目录首页](README.zh.md)
>
> **本章目标**：彻底掀开 `.cubin` 文件的黑盒——理解 GPU 二进制里的五套坐标体系、ELF64 文件头与 CUDA ABI v7/v8 差异、`.nv.info`（`EIATTR`）二进制属性流、AIKET 如何在不重新编译的前提下往内核里「凭空追加」一个 64-bit `trace_buf` 参数，以及代码变长后为了不让 CUDA 驱动拒载必须同步修补的全部 ELF 结构。
>
> **对应源码**：[aiket/elf.py](../../aiket/elf.py)

---

## 4.1 为什么不能直接用 `bytes.replace()` 改写机器码？

想象你手里有一本已经排版印刷好的厚书。你想在第 3 章第 42 页正中间插进半页新的补充笔记。

如果你只是拿剪刀把书剪开、粘进半页纸，立刻会出四件惨案：
1. **目录全错位了**：第 4 章之后所有章节的起始页码都往后挪了半页；
2. **书末索引失效了**：「见第 42 页」这种指向正文位置的页码必须改，但正文里写的「循环第 42 次」却**绝对不能改**；
3. **跨页交叉引用断了**：第 2 章里写的「向后翻 20 页见图表」现在翻不到正确位置；
4. **装订页边距对齐坏了**：印刷厂要求每一大章必须从偶数页（或 16 页整数倍）开头，硬塞半页会把后面的装订基准全打乱。

给 NVIDIA GPU 的 `.cubin` 做二进制拼接（Binary Splicing），面对的就是一模一样的工程问题。`.cubin` 并不是一坨裸 SASS 机器码，而是一个结构严密的 **小端 ELF64 可执行文件**——除了指令字节本身，里面还嵌着节头表、符号表、常量参数区、程序装载段，以及 NVIDIA 专有的 `.nv.info` 元数据流。只要漏修其中任何一处偏移或长度，CUDA 驱动在 `cuModuleLoadData` 时轻则直接报 `CUDA_ERROR_INVALID_IMAGE`，重则在真卡上静默踩坏参数区。

记住本章的核心心智锚点：
**改写 `.cubin` 不是「往字节流里插数据」，而是「解析结构化容器 → 同步更新所有受影响的坐标与元数据 → 按对齐规则重新序列化」。**

---

## 4.2 先分清 Cubin 里的五套坐标体系

初学者读 GPU 二进制最容易晕的，是满屏幕十六进制偏移（`0x800`、`0x0180`、`0x160`、`0x380`）到底以谁为零点。把这五套坐标放进同一张表里，后面所有章节都不会再混：

```text
cubin 文件（字节流起点 = 0x0）
├── [0x000 .. 0x03F]  ELF64 File Header（固定 64 字节）
├── [0x040 .. ...]    各 Section 内容体（按 sh_addralign 对齐排布）
│     ├── .shstrtab                  节名字符串表
│     ├── .strtab                    符号名字符串表
│     ├── .symtab                    ELF64 符号表（每条固定 24 字节）
│     ├── .nv.info                   全局属性（如所有内核的寄存器数 0x2F）
│     ├── .nv.info.<kernel>          本内核属性（参数区、PC 列表、跳表目标等）
│     ├── .nv.constant0.<kernel>     常量 bank 0（网格维度 + 内核参数值）
│     ├── .nv.constant2.<kernel>     常量 bank 2（如 BRX switch 跳表）
│     ├── .text.<kernel>             本内核 SASS 机器码（每条指令固定 16 字节）
│     └── .nv.shared.<kernel>        静态共享内存（SHT_NOBITS，文件内占 0 字节）
├── [e_shoff ..]      Section Header Table（节头表，每条 64 字节）
└── [e_phoff ..]      Program Header Table（装载段表，每条 56 字节）
```

| 坐标名 | 零点（Origin） | 步长 / 单位 | 在 AIKET 中的典型用途 |
| :--- | :--- | :--- | :--- |
| **文件偏移（File Offset）** | `.cubin` 第 0 字节 | 字节 | 从文件字节流切片读出某个 Section，写入 `sh_offset` / `p_offset` |
| **指令 PC（Section-Relative PC）** | `.text.<kernel>` 第 0 字节 | 16 字节对齐 | `nvdisasm` 显示的 `/*0180*/`、分支目标、`EIATTR` 记录的指令位置 |
| **指令槽下标（Slot Index）** | `.text.<kernel>` 第 0 条指令 | 1 条 = 16 字节 | Python 数组遍历 `instructions[slot]`，满足 `pc = slot * 16` |
| **参数相对偏移（Param Offset）** | 内核参数区起点 `parameter_base` | 字节（按类型对齐） | `EIATTR_KPARAM_INFO` 里第 `k` 个参数的相对偏移（如第 1 个参数从 `0x00` 起） |
| **常量区偏移（`c[0x0]` Offset）** | `.nv.constant0.<kernel>` 起点 | 字节 | SASS 指令 `ULDC` / `LDCU` / `LDC` 访问的 `c[0x0][offset]`，满足 `c0_offset = parameter_base + param_offset` |

举个具体手算例子：假设 `.text.mla_decode_kernel` 在文件里的起始偏移 `sh_offset = 0x800`，而 `nvdisasm` 打印某条指令地址为 `/*0180*/`：

```text
slot        = 0x180 // 16       = 24          （第 24 条 SASS 指令）
file_offset = 0x800 + 0x180     = 0x980       （在 .cubin 文件中的字节位置）
raw_word    = image[0x980:0x990]              （16 字节 = 128-bit 小端机器字）
```

还要注意：一个 `.cubin` 可以同时打包多个内核（例如 `.text.kernel_a` 和 `.text.kernel_b`），每个代码节的 PC 都各自从 `0x0` 算起。因此单独说「`PC = 0x180`」没有意义，必须绑定具体的内核名 `kernel`。

---

## 4.3 沿 ELF64 文件头查目录：ABI v7 与 v8 的隐藏分叉

打开 [aiket/elf.py](../../aiket/elf.py#L129-L183)，`Cubin.parse(image, kernel)` 第一件事是校验 64 字节 ELF64 文件头：

```text
字节偏移  格式   字段名         AIKET 校验值 / 含义
-----------------------------------------------------------------------
0x00..06  7B    e_ident[0..6]  必须等于 b"\x7fELF\x02\x01\x01"（小端 ELF64）
0x08      1B    e_ident[8]     EI_ABIVERSION（CUDA ABI 版本：7 或 8）
0x10      u16   e_type         必须等于 2（ET_EXEC 可执行文件）
0x12      u16   e_machine      必须等于 190（EM_CUDA）
0x20      u64   e_phoff        Program Header Table 文件偏移
0x28      u64   e_shoff        Section Header Table 文件偏移
0x30      u32   e_flags        架构编号与扩展标志位（sm_90 / sm_120 等）
0x36      u16   e_phentsize    Program Header 条目大小（56 字节）
0x38      u16   e_phnum        Program Header 条目数
0x3A      u16   e_shentsize    Section Header 条目大小（必须为 64 字节）
0x3C      u16   e_shnum        Section Header 条目数（必须非 0）
0x3E      u16   e_shstrndx     节名字符串表 .shstrtab 的节下标
```

### 为什么 CUDA ABI v7 和 v8 读 `e_flags` 的位域不同？

这是一个在真实 CUDA 13.1/13.2 工具链上踩过、不看规范绝对猜不到的细节（见 [aiket/elf.py](../../aiket/elf.py#L172-L180)）：

```python
# CUDA ABI version 8 moves SM selection to bits 8..15; version 7 retains
# it in bits 0..7. Both occur in actual CUDA 13.1 inputs here. LLVM
# BinaryFormat/ELF.h documents ELFABIVERSION_CUDA_V1=7 and V2=8.
if header[0][8] == 8:
    architecture = (header[7] >> 8) & 0xFF
elif header[0][8] == 7:
    architecture = header[7] & 0xFF
else:
    raise ValueError(f'Unsupported CUDA ELF ABI version {header[0][8]}')
```

- 在较老的 **CUDA ABI v7**（`e_ident[8] == 7`）中，目标 SM 架构号放在 `e_flags` 的低 8 位（`bits 0..7`）；
- 在较新的 **CUDA ABI v8**（`e_ident[8] == 8`，例如 SM90a/SM120a 或新版 `nvcc` 产出的 cubin）中，SM 架构号被移到了次低 8 位（`bits 8..15`），低位用来存放额外的 ABI 标志；
- 如果写死成 `e_flags & 0xFF`，遇到 ABI v8 的 H100/Blackwell cubin 就会读出错误的架构号。同时注意，`-arch=sm_90a` / `-arch=sm_120a` 的架构专属标记位位于 `e_flags` 的高位，AIKET 只读主架构号（`90` / `120`），写回 ELF 时原封不动保留原始 `e_flags`，因此 `a` 后缀不会丢失。

### 从节名到符号表的「三级跳转」

读出节头表后，`Cubin.parse` 通过 `sh_link` 沿着三条指针链把同一个内核分散在不同节里的信息串起来：

```text
e_shstrndx ──► .shstrtab（节名字符串表）
                  │  按名称查表
                  ├──► .text.<kernel>       (text_index)
                  │       └── sh_link ──► .symtab（ELF64 符号表，每条 24 B）
                  │                         ├── sh_link ──► .strtab（符号名字符串表）
                  │                         └── 查到 kernel 的 symbol_index
                  ├──► .nv.info.<kernel>    (info_index，本内核私有属性)
                  ├──► .nv.constant0.<kernel> (constant_index，常量 bank 0)
                  ├──► .nv.info             (全局属性，用 symbol_index 查 0x2F 寄存器数)
                  └──► .nv.shared.<kernel>  (若存在，取 sh_size 作为静态共享内存大小)
```

这里有一个经典陷阱：**`SHT_NOBITS`（`sh_type == 8`）**。静态共享内存节 `.nv.shared.<kernel>` 在运行期由硬件在 SMEM 里分配，在磁盘 `.cubin` 文件里**不占任何实际字节**，但它的 `sh_size` 非零！所以解析时一旦看到 `sh_type == 8`，绝不能执行 `image[sh_offset : sh_offset + sh_size]`，否则会读穿后续节甚至越界报错；[aiket/elf.py](../../aiket/elf.py#L139-L145) 专门对 `values[1] == 8` 把 `body` 设为 `b""`，同时保留 `Section.size`。

---

## 4.4 解剖 `.nv.info`：NVIDIA 的 4 字节 TLV 属性流

`.nv.info` 和 `.nv.info.<kernel>` 是 CUDA 驱动加载内核的「说明书」。它的编码极其规整，就是一串首尾相连的 **4 字节头 + 可选变长载荷（TLV）**：

```text
字节偏移   0          1          2          3          4 .. (4 + len - 1)
         +----------+----------+----------+----------+--------------------+
         | format   | kind     | uint16_t (LE)       | payload bytes ...  |
         +----------+----------+----------+----------+--------------------+
         |<------------ 固定 4 字节属性头 ------------>|<-- 仅 format == 4 -->|
```

- **`format`（1 字节）**：决定后 2 字节怎么解释：
  - `format == 1`（`EIFMT_NVAL`，无值）、`2`（`EIFMT_BVAL`，1 字节标量）、`3`（`EIFMT_HVAL`，2 字节标量）：第 2–3 字节本身就是整数值，后面没有额外载荷；
  - `format == 4`（`EIFMT_SVAL`，定长字节串）：第 2–3 字节表示后面紧跟多少字节的载荷 `value_size`。
- **`kind`（1 字节）**：属性种类编号（`EIATTR_*`）。

下面这张表汇总了 AIKET 在 SM90 / SM120 真实生产内核上遇到的所有关键 `EIATTR`，以及代码变长（插入探针）时必须如何处置它们：

| `kind` | 名称 | 载荷结构 | 在代码重排时如何处理 |
| :---: | :--- | :--- | :--- |
| `0x0A` | `EIATTR_PARAM_CBANK` | `<IHH`（8 B）：`(c0_sym_idx, param_base, param_size)` | 标量/参数区元信息；追加 `trace_buf` 参数时更新 `param_size` |
| `0x19` | `EIATTR_CBANK_PARAM_SIZE` | `format=3`（2 B 整数）：参数区总字节数 | 须与 `0x0A` 中的 `param_size` 严格一致 |
| `0x17` | `EIATTR_KPARAM_INFO` | `<IHHI`（12 B）：`(index, ordinal, offset, flags)` | 传统参数描述，大小除以 4 编在 `flags` 的 `bits 20..31` |
| `0x45` | `EIATTR_KPARAM_INFO_V2` | `<IHHI`（12 B）：`(index, ordinal, offset, byte_size)` | CUDA 12/13 大参数结构体版本（如 FA3/FlashMLA），直接存字节大小 |
| `0x2F` | `EIATTR_REGCOUNT`（在全局 `.nv.info`） | `<II`（8 B）：`(kernel_sym_idx, register_count)` | 声明每个线程分配的静态 GPR 数量（AIKET 保持它不变，即 `+0 GPR`） |
| `0x10` | `EIATTR_REQNTID` | `<III`（12 B）：`(blockDim.x, blockDim.y, blockDim.z)` | 编译期 `__launch_bounds__` / 固定块尺寸，不含指令 PC，原样保留 |
| `0x1C` 等 6 种 | 纯 PC 列表（`0x1C, 0x1D, 0x25, 0x27, 0x28, 0x31`） | 若干 `<I`（每个 4 B） | **全部旧 PC 用 `pc_map[old_pc]` 改写** |
| `0x34` | `EIATTR_INDIRECT_BRANCH_TARGETS` | 变长记录：`<III` `(brx_pc, flags=0, count)` + `count × <I` 目标 PC | **`brx_pc` 用 `pc_map` 改写，目标表用 `entry_map` 改写**（见第 15 章） |
| `0x39` / `0x40` / `0x44` | `MBARRIER`（16 B）/ `INSTR_REG_MAP`（12 B）/ `UNUSED_LOAD`（8 B） | 固定步长结构化记录，每条首 4 字节为指令 PC | **只改写每条记录前 4 字节的 `old_pc -> pc_map[old_pc]`**，保留后续字段 |
| `0x55` | `EIATTR_ANNOTATIONS` | 8 B 记录：`<II` `(tag, old_pc)` | 校验 `tag == 1` 后改写 `old_pc -> pc_map[old_pc]` |
| 未识别的 `kind` | 未知未来属性 | 未知是否含指令 PC | **立即抛 `ValueError` 拒绝重定位（Fail-Closed）** |

> 为什么遇到未识别的 `EIATTR` 宁可报错也不跳过？因为只要那个新属性里偷偷藏着一个指令 PC，跳过不改就会在驱动加载或硬件执行时指向错误的探针指令，酿成极难排查的偶发崩溃。严格白名单（`pc_attributes` + `scalar_attributes` + 结构化记录）是二进制重写工具的生命线。

---

## 4.5 核心源码精读：`append_u64_parameter()` 如何「无中生有」加参数

Standalone 后端需要在内核运行时把事件写进一块设备显存 `trace_buf`，但用户原来的 CUDA 内核函数签名里**根本没有 `trace_buf` 这个参数**：

```cpp
// 原内核只有 4 个参数（总大小 28 字节）：
__global__ void demo(const float* a, const float* b, float* out, int n);
//                    [0x00..0x07]    [0x08..0x0F]    [0x10..0x17] [0x18..0x1B]
```

如果不想重新编译源码，AIKET 怎么把 `uint64_t trace_buf` 传进内核？答案就在 [aiket/elf.py](../../aiket/elf.py#L242-L309) 的 `append_u64_parameter()`——**直接修改 `.cubin` 的参数元数据和常量 bank 0，把内核伪装成一个原生就有第 5 个 `uint64_t` 参数的函数！**

```text
追加前（c[0x0] 参数区，假设 parameter_base = 0x160，old_size = 28 = 0x1C）：
  0x160..0x167  arg 0 (a,   8 B)
  0x168..0x16F  arg 1 (b,   8 B)
  0x170..0x177  arg 2 (out, 8 B)
  0x178..0x17B  arg 3 (n,   4 B)
  0x17C..0x17F  [4 B 填充，用于 8 字节对齐]

追加后（aligned_offset = ((28 + 7) // 8) * 8 = 32 = 0x20，new_size = 40 = 0x28）：
  0x180..0x187  arg 4 (trace_buf, 8 B)  ◄── c0_offset = 0x160 + 0x20 = 0x180
```

精读 [aiket/elf.py](../../aiket/elf.py#L276-L309) 的关键逻辑，你会发现**短短 30 行里藏着 5 个缺一不可的驱动约束**：

```python
constant_symbol, parameter_base, old_size = struct.unpack('<IHH', bank_payload)
aligned_offset = ((old_size + 7) // 8) * 8          # 1. 64-bit 指针必须 8 字节对齐
new_size = aligned_offset + 8
new_ordinal = max(kparam_ordinals) + 1              # 2. 新参数序号 = 最大序号 + 1

if uses_kparam_v2:
    # 3a. 新版 0x45 (KPARAM_INFO_V2)：第 3 个 u32 直接存字节大小 8
    new_kparam = NvAttribute(4, 0x45, struct.pack('<IHHI', 0, new_ordinal, aligned_offset, 8))
else:
    # 3b. 传统 0x17 (KPARAM_INFO)：字节大小/4 编在 bits 20..31，8B => 2 << 20
    kparam_flags = (2 << 20) | 0x0001F000
    new_kparam = NvAttribute(4, 0x17, struct.pack('<IHHI', 0, new_ordinal, aligned_offset, kparam_flags))

attributes[param_bank_index].value = struct.pack('<IHH', constant_symbol, parameter_base, new_size)
attributes[param_size_index].value = new_size
attributes.insert(first_kparam_index, new_kparam)   # 4. 插在所有 KPARAM 最前面！
self.sections[self.info_index].data = encode_attributes(attributes)

c0_offset = parameter_base + aligned_offset
needed_c0_size = parameter_base + new_size
c0_section = self.sections[self.constant_index]
if len(c0_section.data) < needed_c0_size:
    c0_section.data = c0_section.data + bytes(needed_c0_size - len(c0_section.data))
# 5. 必须同步扩充 .symtab 中 constant_symbol 的 st_size！
symbol_size_offset = constant_symbol * 24 + 16
old_sym_size = struct.unpack_from('<Q', symbols, symbol_size_offset)[0]
if old_sym_size < len(c0_section.data):
    struct.pack_into('<Q', symbols, symbol_size_offset, len(c0_section.data))
```

请特别留意第 4 点和第 5 点这两个反直觉细节：
- **为什么要 `attributes.insert(first_kparam_index, new_kparam)` 插在最前面？** 因为 `nvcc` 在 `.nv.info.<kernel>` 里按**参数序号倒序**排列 `EIATTR_KPARAM_INFO`（例如 4 个参数按 `ordinal = 3, 2, 1, 0` 存放）。把 `ordinal = 4` 插在 `first_kparam_index` 才能保持驱动期望的严格降序；
- **为什么既要扩 `.nv.constant0.<kernel>` 节本身，又要改 `.symtab` 里 `constant_symbol` 的 `st_size`？** 因为 `EIATTR_PARAM_CBANK (0x0A)` 是通过符号表下标 `constant_symbol` 引用常量 bank 0 的。如果只拉长节字节而忘了更新符号表的 `st_size`，CUDA 驱动加载时会认为参数区越过了常量符号边界并直接拒载！

等到第 17 章（CUPTI 注入）时，宿主侧的 `aiket_inject.cpp` 只需在拦截 `cuLaunchKernel` 时把 `trace_buf` 指针塞进第 `new_ordinal` 个参数槽，硬件就会自动把它拷贝进 `c[0x0][c0_offset]`，内核里的 `INIT` 探针直接用 `ULDC.64` / `LDCU.64` 就能读到它——业务代码一行都不用改。

---

## 4.6 代码变长后，写回一个合法 ELF 还要同步修什么？

当后面的拼接器生成了更长的 `.text.<kernel>` 机器码后，会依次调用 `Cubin.replace_text(text, pc_map, entry_map=...)` 和 `Cubin.to_bytes()`。

### 第一步：`replace_text()` 更新所有指向 `.text` 的内部引用

1. **拒绝含外部代码重定位的内核**：检查是否存在指向 `.text.<kernel>` 的非空 `SHT_RELA (4)` / `SHT_REL (9)` 节，有则立刻拒绝（外部设备函数调用超出了单函数本地重定位边界）。
2. **重写 `.nv.info.<kernel>` 里的所有指令 PC**：注意 `0x34` 间接跳转属性区分了两个映射表——`pc_map` 指向**原指令本身的新位置**（跳过了插在它前面的探针），而 `entry_map` 指向**插在目标指令前的探针入口**（保证别人跳到目标块时不会漏记探针，第 15 章会展开推演）。
3. **重写 `.symtab` 里的内核符号与子函数符号**：
   - 更新内核主符号 `st_size = len(text)`；
   - 如果内核里包含 `CALL.REL.NOINC` 调用的内部设备子函数（在同一个 `.text.<kernel>` 节内、`st_info & 0xF == STT_FUNC (2)`），同步按 `entry_map` 更新每个子函数的起始偏移 `st_value` 与新长度 `st_size`！
4. **清空已经过期的旧调试行号节**：把 `.debug_line`、`.debug_frame`、`.nv_debug_line_sass` 及其对应重定位节内容置空，并把节名记入 `dropped_debug_sections`。因为旧行表里记录的全是拼接前的 PC，留着它们只会误导后续调试器。

### 第二步：`to_bytes()` 按对齐重新排布所有节并修正 `Program Header`

修改 `.text`、`.nv.info`、`.nv.constant0` 长度后，文件后半段几乎所有节的文件偏移 `sh_offset` 都会变。`to_bytes()`（[aiket/elf.py](../../aiket/elf.py#L422-L485)）做了三件细致的事：

1. 保留原始 64 字节 ELF 头，按原始节序把每个非空节按 `max(section.alignment, 1)` 补零对齐并顺次拼接，记录新 `offsets[index]` 和 `sizes[index]`；
2. 紧接着 8 字节对齐后写出新的 `Section Header Table`，再写出新的 `Program Header Table`，并回填 ELF 头偏移 `32`（`e_phoff`）与 `40`（`e_shoff`）；
3. **重算每个 `PT_LOAD (type == 1)` 装载段的边界**：找出原本落在该段内的所有 `SHF_ALLOC` 成员节，重新取 `min(offset)` 和 `max(offset + size)`。对于 CUDA 常见的「零文件大小 `SHT_NOBITS` 段」（把静态共享内存、保留共享内存等无文件实体节叠在同一个文件偏移上），专门校验对齐后的 `p_memsz` 保持完全一致。

---

## 4.7 动手小实验（纯 CPU 即可运行）

不用 GPU、不用 `nvcc`，直接运行下面这段纯 Python 脚本：我们亲手构造一个最小合法 ELF64 `.cubin`，用 `Cubin.parse` 解析它，再调用 `append_u64_parameter()` 追加一个 8 字节对齐的 `trace_buf` 参数，序列化后再重新解析，亲眼验证 5 个字段如何联动变化！

```python
import struct
from aiket.elf import Cubin, NvAttribute, decode_attributes, encode_attributes

def make_minimal_cubin(*, abi_version: int = 8, arch: int = 90, param_size: int = 20, use_v2: bool = False) -> bytes:
    kernel = "demo_kernel"
    shstrtab = b"\x00.shstrtab\x00.strtab\x00.symtab\x00.nv.info\x00.nv.info.demo_kernel\x00.nv.constant0.demo_kernel\x00.text.demo_kernel\x00"
    strtab = b"\x00demo_kernel\x00c0_sym\x00"
    # 符号表：0=NULL, 1=demo_kernel(section 7), 2=c0_sym(section 6, size=0x160+param_size)
    symtab = (
        struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
        + struct.pack("<IBBHQQ", strtab.index(b"demo_kernel"), 0x12, 0, 7, 0, 32)
        + struct.pack("<IBBHQQ", strtab.index(b"c0_sym"), 0x01, 0, 6, 0, 0x160 + param_size)
    )
    global_info = encode_attributes([NvAttribute(4, 0x2F, struct.pack("<II", 1, 32))])
    kparam_kind = 0x45 if use_v2 else 0x17
    kparam_word = 4 if use_v2 else ((1 << 20) | 0x0001F000)
    kernel_info = encode_attributes([
        NvAttribute(4, 0x0A, struct.pack("<IHH", 2, 0x160, param_size)),
        NvAttribute(3, 0x19, param_size),
        NvAttribute(4, kparam_kind, struct.pack("<IHHI", 0, 0, 0, kparam_word)),
    ])
    c0_data = bytes(0x160 + param_size)
    text_data = bytes(32)  # 2 条 16 字节占位指令

    specs = [
        (".shstrtab", 3, 0, 0, 0, 1, 0, shstrtab),
        (".strtab", 3, 0, 0, 0, 1, 0, strtab),
        (".symtab", 2, 0, 2, 1, 8, 24, symtab),
        (".nv.info", 0x70000000, 0, 3, 0, 4, 0, global_info),
        (".nv.info.demo_kernel", 0x70000000, 0, 3, 7, 4, 0, kernel_info),
        (".nv.constant0.demo_kernel", 1, 2, 0, 7, 4, 0, c0_data),
        (".text.demo_kernel", 1, 6, 3, 0, 128, 0, text_data),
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

raw = make_minimal_cubin(abi_version=8, arch=120, param_size=20, use_v2=True)
cubin = Cubin.parse(raw, "demo_kernel")
print(f"Before: arch=SM{cubin.arch}, regs={cubin.register_count}, param_base={cubin.parameter_base:#x}, param_size={cubin.parameter_size}")

ordinal, c0_offset = cubin.append_u64_parameter()
patched = Cubin.parse(cubin.to_bytes(), "demo_kernel")
attrs = decode_attributes(patched.sections[patched.info_index].data)
kparams = [struct.unpack("<IHHI", a.value) for a in attrs if a.kind in (0x17, 0x45)]
print(f"Appended: ordinal={ordinal}, c0_offset={c0_offset:#x}")
print(f"After : param_size={patched.parameter_size}, c0_len={len(patched.sections[patched.constant_index].data):#x}, kparams(ord,off,sz)={[(k[1], hex(k[2]), k[3]) for k in kparams]}")
```

预期输出：

```text
Before: arch=SM120, regs=32, param_base=0x160, param_size=20
Appended: ordinal=1, c0_offset=0x178
After : param_size=32, c0_len=0x180, kparams(ord,off,sz)=[(1, '0x18', 8), (0, '0x0', 4)]
```

留意输出里的两个精妙数字：
1. 原来 `param_size = 20 (0x14)`，为了 8 字节对齐，新参数起点跳到了 `0x18`（即 `c0_offset = 0x160 + 0x18 = 0x178`），总大小从 `20` 涨到 `32`；
2. `kparams` 里新参数 `ordinal = 1` 自动插到了 `ordinal = 0` 前面，且沿着原内核保持了 `0x45`（`KPARAM_INFO_V2`）编码风格。

---

## 4.8 自检思考题

1. 如果把上面实验脚本中的 `abi_version=8` 改成 `abi_version=7`、`arch=90`，`e_flags` 编码发生了什么变化？为什么 `Cubin.parse` 依然能准确解析出 `SM90`？
2. 假设某天 CUDA 14 引入了一个新的 `EIATTR` 属性 `0x72`，AIKET 的 `replace_text()` 会怎么处理？你应该怎样判断该把它归入 `scalar_attributes`、`pc_attributes` 还是结构化记录？
3. 在 `append_u64_parameter()` 中，如果原内核参数总大小 `old_size = 24`（本身已 8 字节对齐），追加一个 `uint64_t` 后 `new_size` 会变成多少？如果漏掉更新 `.symtab` 里 `c0_sym` 的 `st_size`，在真实 CUDA 驱动上会发生什么？

---

## 小结与下一章

本章我们从字节级别拆解了 `.cubin` 容器：理清了五套地址坐标、看懂了 CUDA ABI v7/v8 与 `.nv.info` 的 TLV 属性流，并亲手跑通了无重新编译追加 `trace_buf` 参数的全过程。

有了能安全读写 `.cubin` 的「手术刀」，下一步要解决的是「刀该落到哪一行代码对应的哪条 SASS 指令上」。下一章 [05 `-lineinfo` 源码行表与编译器优化后的 `@OCC` 多区域](05-lineinfo-and-occ-regions.zh.md) 将带你读懂 `nvdisasm --print-line-info-inline` 输出，并看清 `-O3` 优化如何把一行优雅的 CUDA / Python 代码拆解、交错和复制成多个机器码区域。
