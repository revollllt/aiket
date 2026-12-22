# 15 二进制重定位全解析：`pc_map` / `branch_entry_map`、`BRA` / `BSSY`、`CALL.REL` 与 `BRX` 跳转表

> 语言：**中文** | [English](15-binary-relocation-bra-call-brx.md) | [目录首页](README.zh.md)
>
> **本章目标**：彻底搞清插桩后为何必须同时维护 `pc_map` 与 `branch_entry_map` 两张地址映射表，逐位掌握四类 SM90/SM120 控制流指令（`BRA`、`BSSY`、`CALL.REL`/`MOV`/`RET.REL`、`BRX` + `.nv.constant2` 跳转表）的重定位公式与 fail-closed 准入条件，以及 `.text` 128 字节对齐与 ELF 元数据同步收尾。
>
> **对应源码**：[aiket/isa/common.py](../../aiket/isa/common.py)、[aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)、[aiket/isa/elf.py](../../aiket/isa/elf.py)

---

## 15.1 为什么一定要同时有 `entry_map`（`branch_entry_map`）和 `pc_map`？

假设我们在原内核的 `0x40` 之前插入了一段 5 条指令（`80 B`）的事件探针，又在内核入口 `0x00` 之前插入了一段 21 条指令（`336 B`）的 `INIT` 探针。新指令流里，每条原指令 `old_pc` 其实对应着**两个截然不同的新地址**：

```text
新 .text 布局示意（与 15.4 节算例一致：仅在 0x00 前插 21 条 INIT、在 0x40 前插 5 条 RECORD）：
  new_pc = 0x000 .. 0x140 : [INIT 探针 (21 条 = 0x150 B)]
  new_pc = 0x150          : 原指令 @0x00                ◄── branch_entry_map[0x00] = pc_map[0x00] = 0x150（跳过 INIT！）
  new_pc = 0x160 .. 0x180 : 原指令 @0x10 .. @0x30
  new_pc = 0x190 .. 0x1D0 : [原 0x40 的事件探针 (5 条 = 0x50 B)] ◄── branch_entry_map[0x40] = 0x190
  new_pc = 0x1E0          : 原指令 @0x40                ◄── pc_map[0x40]           = 0x1E0
  ...
  new_pc = 0x800          : [冷 EXIT 桩 0]              ◄── cold_stub_pcs[0]
  new_pc = 0x860          : [NOP 填充至 .text 节 alignment 倍数]
```

对照看这两张映射表各自管什么（见 [aiket/instrumentation/relocation.py](../../aiket/instrumentation/relocation.py#L262) 与 [aiket/isa/elf.py](../../aiket/isa/elf.py#L406)）：

| 映射表 | 指向的位置 | 谁必须查这张表？ |
| :--- | :--- | :--- |
| **`pc_map[old_pc]`** | **原指令本体**的新 PC | 重定位源指令自身的新位置（`new_pc`）、ELF 中指向某条特定原指令的属性（含 `pc_attributes` 与 `EIATTR_INDIRECT_BRANCH_TARGETS 0x34` 里的源跳转 PC） |
| **`branch_entry_map[old_pc]`** | **该原指令前的事件探针入口**（若无探针则等于 `pc_map[old_pc]`）；**特例：`branch_entry_map[0] = 16 * len(init_words)`**（严格落在 `INIT` 之后！） | **所有控制流跳转目标**（`BRA`、`BSSY`、`CALL.REL`、返回 PC `MOV`、`BRX` 跳转表、ELF `EIATTR 0x34` 目标列表以及 `.text` 内子函数符号偏移） |

> 注：`.debug_line` 等调试段及其对应重定位节会在 `container.replace_text()` 时被清空（见 [第 04 章](04-cubin-elf-and-params.zh.md)），不通过 `pc_map` 逐行重写。

想一想为什么跳转目标必须查 `branch_entry_map` 而不是 `pc_map`：
1. 如果循环回边跳往 `0x40`，而 `0x40` 处插了一个事件探针，查 `branch_entry_map[0x40]` 就能保证**每次循环跳回 `0x40` 都会先踩中探针，再执行原指令**；若误查 `pc_map[0x40]`，探针就只会被首次顺序进入时踩中一次，后面全漏掉了！
2. 反过来，如果循环回边直接跳往 `0x00`，`entry_map[0]` 指的是 `0x000`（`INIT` 开头）——如果跳回 `0x000`，每次循环都会把 `ur_cursor` 重新归零，把之前录的事件全冲掉！所以 [relocation.py:285](../../aiket/instrumentation/relocation.py#L285) 专门构造 **`branch_entry_map[0] = 16 * len(init_words)`**：回边精准跳过 `INIT`，既不重置游标，又不错过 `0x00` 上可能挂载的事件探针！

---

## 15.2 四类控制流重定位的逐位算例

新流排好后，[aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py) 逐条扫描原指令，按 4 种控制流分类重定位（全部实现在 [aiket/isa/common.py](../../aiket/isa/common.py)）：

### 类别 1：直接分支 `BRA` / `BRA.U` / `WARPSYNC.COLLECTIVE`（`0x947` / `0x1947` / `0x1547` / `0x348` / `0x948`）与收敛点 `BSSY`（`0x945`）

所有 PC 相对跳转的硬件计算基准都是**下一条指令地址 `new_pc + 16`**，所以通用位移都是（重定位前会严格检查 `old_pc`、`new_pc`、`new_target` 全部 16 字节对齐且位移不越界）：

$$\text{displacement} = \text{new\_target} - \text{new\_pc} - 16$$

区别在于两者的位域编码方式：
- **`BSSY`（`0x945`）**：直接把有符号 **32-bit 字节位移** 塞进 bits `32..63`（范围 `[-2 GiB, +2 GiB)`）；
- **`BRA`（`0x947`，冷 `EXIT` 桩改写也使用此编码）、`BRA.U`（`0x1947` / `0x1547`）、`WARPSYNC.COLLECTIVE`（`0x348` / `0x948`）**：把位移除以 4 得到有符号 **56-bit 字（4-byte）位移 `encoded = displacement // 4`**，再拆成两段拼接写回：
  - 低 8 位 `encoded & 0xFF` 写入 bits `16..23`；
  - 高 48 位 `(encoded >> 8)` 写入 bits `34..81`（横跨 `lo` 与 `hi`！）。

```text
56-bit 拆分位移在 128-bit BRA 指令中的位置：
  bit:   81 ............ 34 | 33..24 | 23 .. 16 | 15..12 | 11..0
        +-------------------+--------+----------+--------+-------+
        |  encoded[55..8]   |  ...   | enc[7..0]| guard  | 0x947 |
        +-------------------+--------+----------+--------+-------+
```

### 类别 2：设备函数调用 `CALL.REL.NOINC` + `MOV imm32` + `RET.REL.NODEC` 三方联动

在大型内联不完的 CUDA 内核里，编译器会生成**PC 相对无栈设备调用**——由三条指令互相配合完成调用与返回：

```text
  0x20: MOV R10, 0x40            (opcode 0x802: 把返回 PC 0x40 写进 R10，注意是绝对字节偏移！)
  0x30: CALL.REL.NOINC 0x200     (opcode 0x944: 跳往被调函数 0x200)
  0x40: ... 调用返回后继续执行 ...
  ...
  0x280: RET.REL.NODEC R10 0x0   (opcode 0x950: 跳往 runtime_base(0x0) + R10，即 0x40！)
```

把整段指令拉长后，这三条必须**步调完全一致**地重定位：
1. **`CALL.REL.NOINC`（`0x944`）**：调用 `relocate_call_rel(word, old_pc, new_pc, branch_entry_map[target])`（与 `BRA` 同样的 56-bit 拆分位移编码，并自带往返校验）；
2. **`MOV Rd, imm32`（`0x802`）**：当前 `plan_call_rel_returns()`（[relocation.py:116](../../aiket/instrumentation/relocation.py#L116)）采用的是**局部同块模式匹配**——在每条 `CALL.REL.NOINC` 之前最多回扫 16 条指令（遇到非 `fallthrough` 或非顺序 `branch_targets` 即停），要求找到且仅找到 1 条无谓词 `MOV imm32` 且立即数正好等于 `row.pc + 16`（找到 0 条或多条则直接 fail-closed 报错），随后调用 `relocate_mov_imm32()` 把 bits `32..63` 替换成 **`branch_entry_map[old_ret_pc]`**（注：这基于 `nvcc` 标准的紧邻立即数物化惯例，未做跨函数到 `RET` 源寄存器的完整定值流证明）；
3. **`RET.REL.NODEC`（`0x950`）**：调用 `relocate_ret_rel(word, old_pc, new_pc, 0)`（前置检查原 `RET` 基址为 `0` 且自带往返校验），使其 PC 相对基址依然准确指回内核起点 **`0x0`**，于是运行期 `0x0 + R10 = branch_entry_map[old_ret_pc]` 精确返回！

### 类别 3：间接跳转 `BRX`（`0x949`）+ `.nv.constant2.<kernel>` 跳转表重写

`switch-case` 或状态机在 SASS 里会编译成间接跳转 `BRX R_off, base`：硬件运行期算出目标 `target = runtime_base + R_off`，而 `R_off` 往往刚从内核专属的常量段 `.nv.constant2.<kernel>` 里通过 `LDC R_off, c[0x2][Ridx + table_off]` 查表读出！

盲目重定位 `BRX` 极易把内核跳飞，因此 `plan_brx_jump_tables()`（[relocation.py:45](../../aiket/instrumentation/relocation.py#L45)）在动刀前执行了 **6 项静态准入核验**：
1. **指令形态白名单**：`brx_base()`（[common.py](../../aiket/isa/common.py)）只放行 opcode `0x949`、bits `32..33 == 0`、bits `85..86 == 0`、bits `87..90 == 7`（无显式谓词）、且索引源寄存器为偶号且 `< 254` 的常规 `BRX`（`BRXU`/`JMX`/`JMXU`/`CAL` 全部拒绝）；
2. **存在干净的 `.nv.constant2.<kernel>` 段**：段必须存在且不含任何 ELF 重定位表（`not container.constant2_has_relocations`）；
3. **存在 `EIATTR_INDIRECT_BRANCH_TARGETS`（`0x34`）声明**：ELF 元数据必须明确列出该 `BRX` 的全部合法目标 PC；
4. **局部 `LDC c[0x2]` 溯源**：在 `BRX` 前最多 16 条同基本块指令里按 `C2_TABLE_LOAD_RE` 扫描加载 `R_target` 的 `LDC R_target, c[0x2][Ridx + table_offset]`（若中途被其他指令改写或未找到则拒绝；注：这是面向标准 `nvcc` 跳表序列的局部模式检查，未对跨基本块入边或 64-bit 高半符号扩展做全路径数据流证明）；
5. **表内容与 `EIATTR 0x34` 静态集合核对**：按 `len(targets)` 从 `c[0x2] + table_offset` 解出有符号 32-bit 整数数组 `raw_entries`，验证 **`{old_base + e for e in raw_entries} == set(declared_targets)`**；
6. **无冲突重写与范围校验**：重定位时让 `BRX` 的运行期基址保持 `new_base = plan.old_base`（调用 `relocate_brx(word, old_pc, new_pc, new_base)` 修正 `BRX` 自身的 PC 相对位移并往返校验），同时把 `.nv.constant2` 里每个表项重写为 **`branch_entry_map[old_target] - new_base`**（校验每个新偏移都在有符号 `int32` 范围内且 16 字节对齐），再经 `container.rewrite_constant2_words()` 写回 ELF！

---

## 15.3 别忘了 ELF 躯壳收尾：对齐、`replace_text()` 与 `EIATTR_REGCOUNT`

指令流全部重定位完毕并追加冷 `EXIT` 桩之后，[aiket/instrumentation/relocation.py](../../aiket/instrumentation/relocation.py#L339) 还要做最后 4 步收尾，缺一步都会被 CUDA 驱动拒载：

1. **`.text` 按输入节 `alignment` 补齐 `NOP`**：按输入 `.text.<kernel>` 节的 `alignment`（SM90 / SM120 通常为 128 字节 = `8` 条 16 字节指令）计算 `text_align_slots = max(1, alignment // 16)`，追加冷桩后若不足整数倍则末尾补足 `encode_nop(Control(stall=1, yield_flag=False))`；
2. **静态寄存器数更新（仅当 `extra_registers > 0`）**：在全局 `.nv.info` 段里定位 `EIATTR_REGCOUNT (0x2F)` 且符号索引匹配本内核的记录，更新为 `target_register_count`（同时第 04 章提过的 ELF 节头 `sh_info` 高 8 位同步由 `container` 处理）；
3. **`container.replace_text(new_text, pc_map, entry_map=branch_entry_map)`**：把 [第 04 章](04-cubin-elf-and-params.zh.md) 讲过的所有 PC 相关 ELF 属性一次性重映射（`EIATTR 0x34` 目标列表与 `.text` 子函数符号用 `branch_entry_map`，原指令本体偏移与 `0x34` 源 PC 用 `pc_map`），并同步更新内核符号 `st_size` 与所有后续节偏移；
4. **二次解析与 `nvdisasm` 反汇编验收**：立即调用 `Cubin.parse(output_bytes, kernel)` 自检新 ELF 结构完整；外层 `optimize_standalone()` 还会把生成的 `.cubin` 喂给 `nvdisasm --no-dataflow` 做反汇编层面的编码/截断验收（加载与运行期语义仍需真卡验证）。

---

## 15.4 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用 AIKET 的 5 个底层位域重定位函数，演示在 `0x00` 前插 21 条 `INIT`（`0x150` B）、在 `0x40` 前插 5 条 `RECORD`（`0x50` B）后，对 `BRA`、`BSSY`、`CALL.REL.NOINC` + `MOV imm32` + `RET.REL.NODEC` 与 `BRX` 逐一重定位并反向解码往返验证：

```python
from aiket.isa.emit import encode_bra
from aiket.isa import (
    Control,
    branch_target,
    brx_base,
    call_rel_target,
    relocate_branch,
    relocate_brx,
    relocate_call_rel,
    relocate_mov_imm32,
    relocate_ret_rel,
    ret_rel_base,
)

# 构造假设的 pc_map 与 branch_entry_map（0x00 前有 21 条 INIT = 0x150 B；0x40 前有 5 条 RECORD = 0x50 B）
pc_map           = {0x00: 0x150, 0x10: 0x160, 0x20: 0x170, 0x30: 0x180, 0x40: 0x1E0, 0x50: 0x1F0, 0x60: 0x200}
branch_entry_map = {0x00: 0x150, 0x10: 0x160, 0x20: 0x170, 0x30: 0x180, 0x40: 0x190, 0x50: 0x1F0, 0x60: 0x200}

# 1. BRA @0x10 -> 0x40（注意落点应为 branch_entry_map[0x40] = 0x190，踩中探针！）
old_bra = encode_bra(0, False, 0x10, 0x40, Control(stall=1, yield_flag=False))
new_bra = relocate_branch(old_bra, 0x10, pc_map[0x10], branch_entry_map[0x40])
print(f"BRA  : old_target={branch_target(old_bra, 0x10):#x} -> new_target={branch_target(new_bra, pc_map[0x10]):#x}")

# 2. BSSY @0x00 -> 0x40（opcode 0x945，32-bit 字节位移）
old_bssy = ((0x40 - 0x00 - 16) << 32) | 0x7945
new_bssy = relocate_branch(old_bssy, 0x00, pc_map[0x00], branch_entry_map[0x40])
print(f"BSSY : old_target={branch_target(old_bssy, 0x00):#x} -> new_target={branch_target(new_bssy, pc_map[0x00]):#x}")

# 3. CALL.REL.NOINC @0x30 -> 0x60 + MOV R10, 0x40 (@0x20) + RET.REL.NODEC @0x60 (base=0x0)
old_mov  = (0x40 << 32) | (10 << 16) | 0x7802
new_mov  = relocate_mov_imm32(old_mov, 0x40, branch_entry_map[0x40])
old_call = relocate_call_rel(0x7944, 0x30, 0x30, 0x60)  # 先构造有效原 CALL.REL
new_call = relocate_call_rel(old_call, 0x30, pc_map[0x30], branch_entry_map[0x60])
old_ret  = relocate_ret_rel(0x7950, 0x60, 0x60, 0x0)    # 原 RET.REL base=0x0
new_ret  = relocate_ret_rel(old_ret, 0x60, pc_map[0x60], 0x0)
ret_imm  = (new_mov >> 32) & 0xFFFFFFFF
print(f"CALL : target={call_rel_target(new_call, pc_map[0x30]):#x} | MOV_ret={ret_imm:#x} | RET_base={ret_rel_base(new_ret, pc_map[0x60]):#x} -> return_pc={ret_rel_base(new_ret, pc_map[0x60]) + ret_imm:#x}")

# 4. BRX @0x50 (old_base=0x60，c[0x2] 表原条目 -0x20 指向 0x40)
old_brx_template = (7 << 87) | (4 << 24) | 0x7949       # R4:R5 偶对，guard=PT
old_brx = relocate_brx(old_brx_template, 0x50, 0x50, 0x60)
new_brx = relocate_brx(old_brx, 0x50, pc_map[0x50], 0x60)
new_c2_entry = branch_entry_map[0x40] - 0x60
print(f"BRX  : new_base={brx_base(new_brx, pc_map[0x50]):#x} | new_c2_entry={new_c2_entry:#x} -> runtime_target={brx_base(new_brx, pc_map[0x50]) + new_c2_entry:#x}")
```

预期输出：

```text
BRA  : old_target=0x40 -> new_target=0x190
BSSY : old_target=0x40 -> new_target=0x190
CALL : target=0x200 | MOV_ret=0x190 | RET_base=0x0 -> return_pc=0x190
BRX  : new_base=0x60 | new_c2_entry=0x130 -> runtime_target=0x190
```

看这 4 行输出：无论通过 `BRA`、`BSSY`、设备调用返回 `RET.REL.NODEC`，还是 `.nv.constant2` 间接跳转表 `BRX`，最终落点全都不偏不倚地汇合在 **`0x190`（`branch_entry_map[0x40]`）**——既精准踩中了插在 `0x40` 前的探针，又无缝衔接 `0x1E0` 处的原指令！

---

## 小结与下一章

至此，Standalone 后端从机器码铸造（第 13 章）、探针编排（第 14 章）到四类控制流与 ELF 重定位（本章）的全链路已经彻底闭环。

不过 AIKET 还保留了另一条高阶路径——**官方 IKET 兼容后端（`restore_original_compute`）**，专为那些已经深度集成上游 IKET 收集器与事件声明、必须完全保留官方 `iket.Context` 元数据与解码协议的场景打造。下一章 [16 官方 IKET 兼容后端：`restore_original_compute()` 如何把 `U` 的计算流装回 `M` 的躯壳](16-official-iket-backend.zh.md) 将完整拆解这套「借壳还原」机制。
