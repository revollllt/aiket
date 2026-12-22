# 04 Cubin ELF64 结构、`.nv.info` 与常量参数区

> 语言：**中文** | [English](04-cubin-elf-and-params.md) | [目录首页](README.zh.md)
>
> **本章目标**：彻底掀开 `.cubin` 文件的黑盒——理解 GPU 二进制里的五套坐标体系、ELF64 文件头与 CUDA ABI v7/v8 差异、`.nv.info`（`EIATTR`）二进制属性流、AIKET 如何在不重新编译的前提下往内核里「凭空追加」一个 64-bit `trace_buf` 参数，以及代码变长后调用方、`replace_text()` 与 `to_bytes()` 分别同步修补的全部 ELF 结构。
>
> **对应源码**：[aiket/isa/elf.py](../../aiket/isa/elf.py)

---

## 4.1 为什么不能直接用 `bytes.replace()` 改写机器码？

想象你手里有一本已经排版印刷好的厚书。你想在第 3 章第 42 页正中间插进半页新的补充笔记。

如果你只是拿剪刀把书剪开、粘进半页纸，立刻会出四件惨案：
1. **目录全错位了**：第 4 章之后所有章节的起始页码都往后挪了半页；
2. **书末索引失效了**：「见第 42 页」这种指向正文位置的页码必须改，但正文里写的「循环第 42 次」却**绝对不能改**；
3. **跨页交叉引用断了**：第 2 章里写的「向后翻 20 页见图表」现在翻不到正确位置；
4. **装订页边距对齐坏了**：印刷厂要求每一大章必须按固定页数对齐开头，硬塞半页会把后面的装订基准全打乱。

给 NVIDIA GPU 的 `.cubin` 做二进制拼接（Binary Splicing），面对的就是一模一样的工程问题。`.cubin` 并不是一坨裸 SASS 机器码，而是一个结构严密的 **小端 ELF64 可执行文件**——除了指令字节本身，里面还嵌着节头表、符号表、常量参数区、程序装载段，以及 NVIDIA 专有的 `.nv.info` 元数据流。只要漏修其中任何一处偏移或长度，解析或装载阶段就可能报错，或在运行期踩坏地址与参数边界。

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
| **指令槽下标（Slot Index）** | `.text.<kernel>` 第 0 条指令（零基） | 1 条 = 16 字节 | Python 数组遍历 `instructions[slot]`，满足 `pc = slot * 16` |
| **参数相对偏移（Param Offset）** | 内核参数区起点 `parameter_base` | 字节（按类型对齐） | `EIATTR_KPARAM_INFO` 里第 `k` 个参数的相对偏移（如第 1 个参数从 `0x00` 起） |
| **常量区偏移（`c[0x0]` Offset）** | `.nv.constant0.<kernel>` 起点 | 字节 | SASS 指令 `ULDC` / `LDCU` / `LDC` 访问的 `c[0x0][offset]`，满足 `c0_offset = parameter_base + param_offset` |

举个具体手算例子：假设 `.text.mla_decode_kernel` 在文件里的起始偏移 `sh_offset = 0x800`，而 `nvdisasm` 打印某条指令地址为 `/*0180*/`：

```text
slot        = 0x180 // 16       = 24          （零基槽下标 24，按自然顺序是第 25 条 SASS 指令）
file_offset = 0x800 + 0x180     = 0x980       （在 .cubin 文件中的字节位置）
raw_word    = image[0x980:0x990]              （16 字节 = 128-bit 小端机器字）
```

还要注意：一个 `.cubin` 可以同时打包多个内核（例如 `.text.kernel_a` 和 `.text.kernel_b`），每个代码节的 PC 都各自从 `0x0` 算起。因此单独说「`PC = 0x180`」没有意义，必须绑定具体的内核名 `kernel`。

---

## 4.3 沿 ELF64 文件头查目录：ABI v7 与 v8 的隐藏分叉

打开 [aiket/isa/elf.py](../../aiket/isa/elf.py#L155)，`Cubin.parse(image, kernel)` 用 `struct.unpack_from("<16sHHIQQQIHHHHHH", image)` 解析 64 字节 ELF64 文件头。注意区分哪些字段在 `parse()` 时立刻校验，哪些字段留到发生修改后的 `to_bytes()` 才校验：

```text
解包下标  字节偏移  格式   字段名         校验时机与含义
--------------------------------------------------------------------------------
header[0]  0x00..0F  16s   e_ident        parse(): 前 7B 必须为 \x7fELF\x02\x01\x01；
                                          e_ident[8] 为 CUDA ABI 版本（7 或 8）
header[1]  0x10      u16   e_type         parse(): 必须等于 2（ET_EXEC 可执行文件）
header[2]  0x12      u16   e_machine      parse(): 必须等于 190（EM_CUDA）
header[5]  0x20      u64   e_phoff        to_bytes(): 当 changed 且 e_phnum!=0 时校验未截断
header[6]  0x28      u64   e_shoff        parse(): 校验 e_shoff + e_shnum*64 <= len(image)
header[7]  0x30      u32   e_flags        parse(): 按 ABI 版本提取主架构编号
header[9]  0x36      u16   e_phentsize    to_bytes(): 当 e_phnum!=0 时必须等于 56
header[10] 0x38      u16   e_phnum        to_bytes(): Program Header 条目数
header[11] 0x3A      u16   e_shentsize    parse(): 必须等于 64 字节
header[12] 0x3C      u16   e_shnum        parse(): 必须非 0
header[13] 0x3E      u16   e_shstrndx     parse(): 节名字符串表 .shstrtab 的节下标
```

排障时按阶段对照异常类型很快就能定位问题：
- 缺必需节（`.text.<kernel>`、`.nv.info.<kernel>`、`.nv.constant0.<kernel>`、`.nv.info`）→ `KeyError`；
- 在 `.symtab` 找不到内核符号，或在 `.nv.info` 找不到 `0x0A` / `0x19` / `0x2F` → `StopIteration`；
- 头字段非法、节内容截断、符号条目非 24 字节或参数元数据不一致 → `ValueError`（或解包越界触发 `struct.error`）。

### 为什么 CUDA ABI v7 和 v8 读 `e_flags` 的位域不同？

这是一个在真实 CUDA 13.1 输入中同时出现过、不看规范很难猜到的细节（见 [aiket/isa/elf.py](../../aiket/isa/elf.py#L184)，引用 LLVM `BinaryFormat/ELF.h` 中的 `ELFABIVERSION_CUDA_V1=7` 与 `V2=8`）：

```python
if header[0][8] == 8:
    architecture = (header[7] >> 8) & 0xFF
elif header[0][8] == 7:
    architecture = header[7] & 0xFF
else:
    raise ValueError(f'Unsupported CUDA ELF ABI version {header[0][8]}')
```

注意要把 **ELF ABI 版本** 与 **目标架构变体（如 `sm_90a` / `sm_120a`）** 分开看：
- **ABI v7**（`e_ident[8] == 7`）把目标 SM 架构号放在 `e_flags` 的低 8 位（`bits 0..7`），而 LLVM 定义的旧 ABI 架构加速位（accelerator / `a` 后缀标志）在 `0x800`；
- **ABI v8**（`e_ident[8] == 8`）把目标 SM 架构号整体移到了次低 8 位（`bits 8..15`），而新 ABI 的 accelerator 位位于低位 `0x8`；
- 如果写死成 `e_flags & 0xFF`，遇到 ABI v8 的 cubin 就会把低位标志误当成 SM 编号。AIKET 按 ABI 版本只提取主架构号（`90` / `120`），并在 `to_bytes()` 序列化时原封不动保留原始 64 字节 ELF 头的 `e_flags`（只回填 `e_phoff` 和 `e_shoff`），因此无论旧 ABI 还是新 ABI 的变体标志位都会完整保留。

### 从节名到符号表的「三级跳转」

读出节头表后，`Cubin.parse` 通过 `sh_link` 沿着指针链把分散在不同节里的信息串起来：

```text
e_shstrndx ──► .shstrtab（节名字符串表）
                  │  按名称查表
                  ├──► .text.<kernel>         (text_index)
                  │       └── sh_link ──► .symtab（ELF64 符号表，每条 24 B）
                  │                         ├── sh_link ──► .strtab（符号名字符串表）
                  │                         └── 查到 kernel 的 symbol_index
                  ├──► .nv.info.<kernel>      (info_index，本内核私有属性)
                  ├──► .nv.constant0.<kernel> (constant_index，常量 bank 0)
                  ├──► .nv.info               (全局属性，用 symbol_index 查 0x2F 寄存器数)
                  └──► .nv.shared.<kernel>    (若存在，取 sh_size 作为静态共享内存大小)
```

这里有一个经典陷阱：**`SHT_NOBITS`（`sh_type == 8`）**。静态共享内存节 `.nv.shared.<kernel>` 在运行期由硬件在 SMEM 里分配，在磁盘 `.cubin` 文件里**不占任何实体字节**，但它的 `sh_size` 非零。如果不区分 `sh_type == 8`，直接拿 `values[4] + values[5] > len(image)` 做边界检查就会误判截断（而在 Python 里切片超出文件末尾又会静默截短）。因此 [aiket/isa/elf.py](../../aiket/isa/elf.py#L165) 专门对 `values[1] == 8` 把 `body` 设为 `b""`，同时保留 `Section.size`。

---

## 4.4 解剖 `.nv.info`：NVIDIA 的 4 字节 TLV 属性流

`.nv.info` 和 `.nv.info.<kernel>` 是 CUDA 驱动加载内核的「说明书」。它的编码是一串首尾相连的 **4 字节头（`<BBH`）+ 可选变长载荷（TLV）**：

```text
字节偏移   0          1          2          3          4 .. (4 + value_size - 1)
         +----------+----------+----------+----------+--------------------------+
         | format   | kind     | uint16_t (LE)       | payload bytes ...        |
         +----------+----------+----------+----------+--------------------------+
         |<------------ 固定 4 字节头 (<BBH) --------->|<---- 仅 format == 4 ---->|
```

看清规范含义与 `decode_attributes()`（[aiket/isa/elf.py](../../aiket/isa/elf.py#L63)）当前解码行为的对应关系：
- `format == 4`（`EIFMT_SVAL`）：头里第 2–3 字节是后续载荷的字节长度 `value_size`，解码结果 `NvAttribute.value` 为 `bytes`；
- `format in (1, 2, 3)`（规范分别对应无值 `NVAL`、1 字节 `BVAL`、2 字节 `HVAL`）：`decode_attributes()` 统一把头里的完整 16-bit 无符号整数原样交给调用方（`NvAttribute.value` 为 `int`），由上层按 `kind` 解释。例如 `parse()` 对 `0x19` 只校验 `isinstance(parameter_size, int)` 且与 `0x0A` 内的 `bank_size` 相等。

下面这张表汇总了 AIKET 在 SM90 / SM120 真实内核中处理的关键 `EIATTR`，以及 `replace_text()` 重写代码时的精确策略：

| `kind` | 名称 | 载荷结构 | 在 `replace_text()` / 追加参数时如何处理 |
| :---: | :--- | :--- | :--- |
| `0x0A` | `EIATTR_PARAM_CBANK` | `<IHH`（8 B）：`(c0_sym_idx, param_base, param_size)` | 追加 `trace_buf` 时更新 `param_size`；`replace_text()` 原样保留 |
| `0x19` | `EIATTR_CBANK_PARAM_SIZE` | 整数：参数区总字节数 | 须与 `0x0A` 的 `param_size` 严格一致 |
| `0x17` | `EIATTR_KPARAM_INFO` | `<IHHI`（12 B）：`(index, ordinal, offset, flags)` | 传统参数描述，大小除以 4 编在 `flags` 的 `bits 20..31` |
| `0x45` | `EIATTR_KPARAM_INFO_V2` | `<IHHI`（12 B）：`(index, ordinal, offset, word2)` | 新版参数描述，追加 8 B 参数时 `word2` 直接写入 `8` |
| `0x2F` | `EIATTR_REGCOUNT`（全局 `.nv.info`） | `<II`（8 B）：`(kernel_sym_idx, register_count)` | 默认 `+0 GPR` 路径保持原值；显式 `extra_registers > 0` 路径才会更新它 |
| `0x10` | `EIATTR_REQNTID` | `<III`（12 B）：精确要求的 CTA 尺寸 `(x, y, z)` | 注意与 `__launch_bounds__` 的最大线程上限（`.maxntid`）不同；`required_cta_dims()` 缺失返回 `None`，重复或非 12 B 抛错 |
| `0x29` | 掩码寄存器 ID 等标量集合 | 属于 `scalar_attributes` | 存的是寄存器 ID 而非指令 PC，原样保留 |
| `0x1C` 等 6 种 | 纯 PC 列表（`0x1C, 0x1D, 0x25, 0x27, 0x28, 0x31`） | 4 B 整数倍的 `<I` 序列 | **全部旧 PC 用 `pc_map[old_pc]` 改写**（缺失键抛 `KeyError`） |
| `0x34` | `EIATTR_INDIRECT_BRANCH_TARGETS` | `<III` `(brx_pc, flags=0, count)` + `count × <I` 目标 PC | 要求传 `entry_map`；拒绝 `flags != 0`、`count == 0`、截断和重复 `brx_pc`（跨属性重复检查在 `indirect_targets()`）；**`brx_pc` 走 `pc_map`，目标表走 `entry_map`** |
| `0x39` / `0x40` / `0x44` | `MBARRIER`（16 B）/ `INSTR_REG_MAP`（12 B）/ `UNUSED_LOAD`（8 B） | 固定步长结构化记录，每条首 4 B 为旧 PC | 校验总长度为步长整数倍，**只改写每条前 4 B 为 `pc_map[old_pc]`** |
| `0x55` | `EIATTR_ANNOTATIONS` | 8 B 记录：`<II` `(tag, old_pc)` | 校验长度 8 B 整数倍且 `tag == 1`，改写 `old_pc -> pc_map[old_pc]` |
| 其他未识别 `kind` | 未知属性 | 未知是否含指令 PC | **`replace_text()` 遍历选中内核属性时立刻抛 `ValueError`（Fail-Closed）** |

### 为什么 `0x34` 必须同时用 `pc_map` 和 `entry_map`？手算一例

假设原内核 `0x00` 是一条间接跳转 `BRX`，合法目标之一是 `0x10`。现在我们在 `0x00` 前面插了 1 条探针（16 B），在 `0x10` 前面也插了 1 条探针（16 B）：

```text
原 PC    新布局中发生的事情
-----------------------------------------------------------------
(前探针)  新 0x00：插在旧 0x00 前的探针
旧 0x00   新 0x10：原 BRX 指令本体          ──► pc_map[0x00]    = 0x10
(前探针)  新 0x20：插在旧 0x10 前的探针      ──► entry_map[0x10] = 0x20
旧 0x10   新 0x30：原目标指令本体            ──► pc_map[0x10]    = 0x30
```

因此 `0x34` 记录改写后：分支指令位置写成 `pc_map[0x00] = 0x10`（指向真正的 `BRX` 机器字），但目标表写成 `entry_map[0x10] = 0x20`——这样跳转落地时会**先执行插在旧 `0x10` 前的探针，再执行旧 `0x10` 本体**，绝不漏记一次事件！

---

## 4.5 核心源码精读：`append_u64_parameter()` 如何「无中生有」加参数

Standalone 后端需要在内核运行时把事件写进设备显存 `trace_buf`，但用户原内核的参数签名里并没有 `trace_buf`：

```cpp
// 原内核参数区（假设 parameter_base = 0x160，总大小 20 = 0x14 字节）：
// arg 0 (0x00..0x0F, 16 B) + arg 1 (0x10..0x13, 4 B)
```

[aiket/isa/elf.py](../../aiket/isa/elf.py#L347) 的 `append_u64_parameter()` 直接改写 `.cubin` 的参数元数据与常量 bank 0，把内核变成原生多出 1 个 8 字节对齐 `uint64_t` 参数的函数：

```text
追加前（c[0x0] 参数区，parameter_base = 0x160，old_size = 20 = 0x14）：
  0x160..0x16F  arg 0 (16 B)
  0x170..0x173  arg 1 (4 B)
  0x174..0x177  [4 B 填充，用于 8 字节对齐]

追加后（aligned_offset = ((20 + 7) // 8) * 8 = 24 = 0x18，new_size = 32 = 0x20）：
  0x178..0x17F  arg 2 (trace_buf, 8 B)  ◄── c0_offset = 0x160 + 0x18 = 0x178
```

精读 [aiket/isa/elf.py](../../aiket/isa/elf.py#L347) 的核心逻辑：

```python
constant_symbol, parameter_base, old_size = struct.unpack('<IHH', bank_payload)
aligned_offset = ((old_size + 7) // 8) * 8          # 1. 参数区相对偏移做 8 字节对齐
new_size = aligned_offset + 8
new_ordinal = max(kparam_ordinals) + 1              # 2. 要求至少已有 1 条 12 B 的 KPARAM 记录

if uses_kparam_v2:
    # 3a. 原属性中只要任一条是 0x45，就发射 V2 记录（最后一个字段直接写字节大小 8）
    new_kparam = NvAttribute(4, 0x45, struct.pack('<IHHI', 0, new_ordinal, aligned_offset, 8))
else:
    # 3b. 传统 0x17：字节大小/4 编在 bits 20..31（8B => 2 << 20），配 64-bit 标量标志 0x0001F000
    kparam_flags = (2 << 20) | 0x0001F000
    new_kparam = NvAttribute(4, 0x17, struct.pack('<IHHI', 0, new_ordinal, aligned_offset, kparam_flags))

attributes[param_bank_index].value = struct.pack('<IHH', constant_symbol, parameter_base, new_size)
attributes[param_size_index].value = new_size
attributes.insert(first_kparam_index, new_kparam)   # 4. 插在首个 KPARAM 前以延续既有降序排列
self.sections[self.info_index].data = encode_attributes(attributes)

c0_offset = parameter_base + aligned_offset
needed_c0_size = parameter_base + new_size
c0_section = self.sections[self.constant_index]
if len(c0_section.data) < needed_c0_size:
    c0_section.data = c0_section.data + bytes(needed_c0_size - len(c0_section.data))
# 5. 同步扩充 .symtab 中 constant_symbol 的 st_size，保持节长度与符号范围一致
symbol_size_offset = constant_symbol * 24 + 16
old_sym_size = struct.unpack_from('<Q', symbols, symbol_size_offset)[0]
if old_sym_size < len(c0_section.data):
    struct.pack_into('<Q', symbols, symbol_size_offset, len(c0_section.data))
```

把这条设备侧坐标链和宿主侧注入器（[aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp#L594)）接起来看就完全通透了：
- **`kernelParams` 指针数组路径**：注入器先向驱动查询原内核参数个数 `N`，再构造长度为 `N + 1` 的新数组，把 `&g_tl_buf_ptr` 填进下标 `N`；
- **Packed `extra` 缓冲路径**：注入器把原始参数缓冲拷贝到更大缓冲中，在对齐后的 `aligned_offset` 处写入 `trace_buf` 指针并把总尺寸更新为 `new_size`；
- 最终驱动把这份值装进 `c[0x0][c0_offset]`，设备端 `INIT` 探针用 `ULDC.64` / `LDCU.64` 直接读出！

---

## 4.6 代码变长后，到底「谁改什么」？

很多读者容易把「机器码分支重定位」和「ELF 容器改写」混为一谈。下面这张分工表清楚标出三方各自的精确职责（见 [aiket/isa/elf.py](../../aiket/isa/elf.py#L406) 与 [aiket/instrumentation/relocation.py](../../aiket/instrumentation/relocation.py#L262)）：

| 阶段 / 负责方 | 改写什么 | 关键边界与拒绝条件 |
| :--- | :--- | :--- |
| **调用方（如 `standalone.py`）** | 重写 `.text` 机器字里的 `BRA` / `CALL.REL.NOINC` 相对偏移；调用 `rewrite_constant2_words()` 重写 `.nv.constant2.<kernel>` 跳表项 | 在调用 `replace_text()` 之前完成 |
| **`Cubin.replace_text(text, pc_map, entry_map)`** | 1. 按白名单改写 `.nv.info.<kernel>` 里的 PC 列表、结构化 PC 记录与 `0x34`；<br>2. 替换 `.text.<kernel>` 字节，更新内核主符号 `st_size`；<br>3. 更新同一 `.text` 节内其他 `STT_FUNC` 子函数符号的 `st_value`/`st_size`（优先 `entry_map`，回退 `pc_map`，并单独处理恰好等于旧节末尾的 `old_end`）；<br>4. 清空旧 `.debug_line` / `.debug_frame` / `.nv_debug_line_sass` 及其重定位节，记录 `dropped_debug_sections` | 拒绝非 16 B 整数倍的 `text`；拒绝任何以选中 `.text` 为 `sh_info` 的非空 `SHT_REL(9)`/`SHT_RELA(4)` 节；拒绝未知 `EIATTR` 种类 |
| **`Cubin.to_bytes()`** | 1. 保留原 64 B ELF 头，按节索引顺序遍历所有节（含空节与 `SHT_NOBITS`）按 `max(alignment, 1)` 补零对齐；<br>2. 写出新 `Section Header Table` 和 `Program Header Table`，回填 `e_phoff`（偏移 32）与 `e_shoff`（偏移 40）；<br>3. 重算 `PT_PHDR (6)`（及覆盖原段表的项）与 `PT_LOAD (1)` 边界：普通段按非空文件内容成员重算并保留原 `p_memsz - p_filesz` 差值；零文件 `SHT_NOBITS` 段校验总和或按序对齐后的 `p_memsz` 匹配且各节共享同一新偏移 | 若 `changed == False` 直接返回 `self.original`；`e_phnum != 0` 时要求 `e_phentsize == 56`；不支持的 `p_type` 或不匹配的段边界抛 `ValueError` |

---

## 4.7 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，使用 Python `>= 3.10`（无需 GPU 或 `nvcc`）。

下面这段脚本构造了一个**供 `Cubin.parse()` 往返测试的合成 ELF**（遵循 ELF gABI 符号表排序：`STB_LOCAL` 的 `c0_sym` 排在 `STB_GLOBAL` 的 `demo_kernel` 之前；参数区为 20 字节 = 16 B `arg0` + 4 B `arg1`；`.text` 用零字节占位且省略装载段）。运行它，亲眼验证：
1. `append_u64_parameter()` 把 20 B 参数区 8 字节对齐到 `0x18`，追加 8 B 指针到 `c0_offset = 0x178`；
2. `.symtab` 里 `c0_sym` 的 `st_size` 同步从 `0x174` 涨到 `0x180`；
3. `to_bytes()` 重新序列化后能无损再被 `Cubin.parse()` 解析回来。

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
    # 遵循 ELF 符号表排序：STB_LOCAL (c0_sym, idx=1, section=6) 在 STB_GLOBAL (demo_kernel, idx=2, section=7) 之前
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
        # CUDA 按参数序号降序存放 KPARAM（ordinal 1 在 ordinal 0 之前）
        NvAttribute(4, kparam_kind, struct.pack("<IHHI", 0, 1, 0x10, w_arg1)),
        NvAttribute(4, kparam_kind, struct.pack("<IHHI", 0, 0, 0x00, w_arg0)),
    ])
    specs = [
        (".shstrtab", 3, 0, 0, 0, 1, 0, shstrtab),
        (".strtab", 3, 0, 0, 0, 1, 0, strtab),
        (".symtab", 2, 0, 2, 2, 8, 24, symtab),  # sh_info=2 表示首个非局部符号下标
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

预期输出：

```text
Before: arch=SM120, regs=32, param_size=20, c0_sym_size=0x174
Appended: ordinal=2, c0_offset=0x178
After : param_size=32, c0_len=0x180, c0_sym_size=0x180
KPARAM(ord,off,sz)=[(2, '0x18', 8), (1, '0x10', 4), (0, '0x0', 16)]
```

留意输出里验证的三项联动：
1. 原来 `param_size = 20 (0x14)`，为了 8 字节对齐，新参数起点跳到 `0x18`（`c0_offset = 0x160 + 0x18 = 0x178`），总大小从 `20` 涨到 `32`；
2. `.symtab` 里 `c0_sym` 的 `st_size` 同步从 `0x174` 扩到 `0x180`，与 `.nv.constant0.demo_kernel` 节长度完全一致；
3. 新参数 `ordinal = 2` 自动插在原 `ordinal = 1` 之前，保持了 `2, 1, 0` 的降序排列与 `0x45` 编码风格。

---

## 小结与下一章

本章从字节级别拆解了 `.cubin` 容器：理清了五套地址坐标、看懂了 CUDA ABI v7/v8 与 `.nv.info` 的 `<BBH` TLV 属性流，验证了 `append_u64_parameter()` 的五项联动更新，并划清了调用方、`replace_text()` 与 `to_bytes()` 三方的重写职责。

有了能安全读写 `.cubin` 的「手术刀」，下一步要解决的是「刀该落到哪一行源码对应的哪条 SASS 指令上」。下一章 [05 `-lineinfo` 源码行表与编译器优化后的 `@OCC` 多区域](05-lineinfo-and-occ-regions.zh.md) 将带你读懂 `nvdisasm --print-line-info-inline` 输出，并看清优化器如何把一行代码拆解、交错和复制成多个机器码区域。
