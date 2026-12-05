# 15 二进制重定位全解析：`pc_map` / `branch_entry_map`、`BRA` / `BSSY`、`CALL.REL` 与 `BRX` 跳转表

> 语言：**中文**（英文版待全书定稿后同步） | [目录首页](README.zh.md)
>
> **本章目标**：彻底搞清插桩后为何必须同时维护 `pc_map` 与 `branch_entry_map` 两张地址映射表，逐位掌握四类 SM90/SM120 控制流指令（`BRA`、`BSSY`、`CALL.REL`/`MOV`/`RET.REL`、`BRX` + `.nv.constant2` 跳转表）的重定位公式与 fail-closed 准入条件，以及 `.text` 128 字节对齐与 ELF 元数据同步收尾。
>
> **对应源码**：[aiket/isa/sm90.py](../../aiket/isa/sm90.py)、[aiket/standalone.py](../../aiket/standalone.py)、[aiket/elf.py](../../aiket/elf.py)

---

## 15.1 为什么一定要同时有 `entry_map`（`branch_entry_map`）和 `pc_map`？

假设我们在原内核的 `0x40` 之前插入了一段 5 条指令（`80 B`）的事件探针，又在内核入口 `0x00` 之前插入了一段 21 条指令（`336 B`）的 `INIT` 探针。新指令流里，每条原指令 `old_pc` 其实对应着**两个截然不同的新地址**：

```text
新 .text 布局示意：
  new_pc = 0x000 .. 0x140 : [INIT 探针 (21 条)]
  new_pc = 0x150          : [原 0x00 的事件探针（若有）]  ◄── branch_entry_map[0x00] = 0x150（跳过 INIT！）
  new_pc = 0x1A0          : 原指令 @0x00                ◄── pc_map[0x00]           = 0x1A0
  ...
  new_pc = 0x220          : [原 0x40 的事件探针 (5 条)]   ◄── branch_entry_map[0x40] = 0x220
  new_pc = 0x270          : 原指令 @0x40                ◄── pc_map[0x40]           = 0x270
  ...
  new_pc = 0x800          : [冷 EXIT 桩 0]              ◄── cold_stub_pcs[0]
  new_pc = 0x860          : [NOP 对齐填充至 128B 倍数]
```

对照看这两张映射表各自管什么（见 [aiket/standalone.py](../../aiket/standalone.py#L1202-L1220)）：

| 映射表 | 指向的位置 | 谁必须查这张表？ |
| :--- | :--- | :--- |
| **`pc_map[old_pc]`** | **原指令本体**的新 PC | 重定位源指令自身的位置（`new_pc`）、ELF 中指向某条特定原指令的属性（如 `EIATTR_COOP_GROUP_INSTR_OFFSETS`、`.debug_line` / 符号偏移等） |
| **`branch_entry_map[old_pc]`** | **该原指令前的事件探针入口**（若无探针则等于 `pc_map[old_pc]`）；**特例：`branch_entry_map[0] = 16 * len(init_words)`**（严格落在 `INIT` 之后！） | **所有控制流跳转目标**（`BRA`、`BSSY`、`CALL.REL`、返回 PC `MOV`、`BRX` 跳转表、ELF `EIATTR_INDIRECT_BRANCH_TARGETS` 0x34） |

想一想为什么跳转目标必须查 `branch_entry_map` 而不是 `pc_map`：
1. 如果循环回边跳往 `0x40`，而 `0x40` 处插了一个事件探针，查 `branch_entry_map[0x40]` 就能保证**每次循环跳回 `0x40` 都会先踩中探针，再执行原指令**；若误查 `pc_map[0x40]`，探针就只会被首次顺序进入时踩中一次，后面全漏掉了！
2. 反过来，如果循环回边直接跳往 `0x00`，`entry_map[0]` 指的是 `0x000`（`INIT` 开头）——如果跳回 `0x000`，每次循环都会把 `ur_cursor` 重新归零，把之前录的事件全冲掉！所以 [standalone.py:1218-1219](../../aiket/standalone.py#L1218-L1219) 专门构造 **`branch_entry_map[0] = 16 * len(init_words)`**：回边精准跳过 `INIT`，既不重置游标，又不错过 `0x00` 上可能挂载的事件探针！

---

## 15.2 四类控制流重定位的逐位算例

新流排好后，[aiket/standalone.py](../../aiket/standalone.py#L1225-L1265) 逐条扫描原指令，按 4 种控制流分类重定位（全部实现在 [aiket/isa/sm90.py](../../aiket/isa/sm90.py#L91-L224)）：

### 类别 1：直接分支 `BRA`（`0x947` / `0x547` / `0x348`）与收敛点 `BSSY`（`0x945`）

所有 PC 相对跳转的硬件计算基准都是**下一条指令地址 `new_pc + 16`**，所以通用位移都是：

$$\text{displacement} = \text{new\_target} - \text{new\_pc} - 16$$

区别在于两者的位域编码方式：
- **`BSSY`（`0x945`）**：直接把有符号 **32-bit 字节位移** 塞进 bits `32..63`（范围 `[-2 GiB, +2 GiB)`）；
- **`BRA` / `BRA.U` / `EXIT`-to-cold-stub（`0x947`, `0x547`, `0x348`）**：把位移除以 4 得到有符号 **56-bit 字（4-byte）位移 `encoded = displacement // 4`**，再拆成两段拼接写回：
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
1. **`CALL.REL.NOINC`（`0x944`）**：调用 `relocate_call_rel(word, old_pc, new_pc, branch_entry_map[target])`（与 `BRA` 同样的 56-bit 拆分位移编码，并自带往返断言）；
2. **`MOV Rd, imm32`（`0x802`）**：由 `_plan_call_rel_returns()`（[standalone.py:678-726](../../aiket/standalone.py#L678-L726)）在每条 `CALL.REL.NOINC` 之前最多回扫 16 条同基本块指令（遇到非 `fallthrough` 或真正的非顺序 `branch_targets` 即停），**要求找到且仅找到 1 条无谓词 `MOV imm32` 且立即数正好等于 `row.pc + 16`**（找到 0 条或多条直接 fail-closed 报错！），然后调用 `relocate_mov_imm32()` 把 bits `32..63` 的旧返回 PC 替换成 **`branch_entry_map[old_ret_pc]`**；
3. **`RET.REL.NODEC`（`0x950`）**：调用 `relocate_ret_rel(word, old_pc, new_pc, 0)`，使其 PC 相对基址依然准确指回内核起点 **`0x0`**，于是运行期 `0x0 + R10 = branch_entry_map[old_ret_pc]` 精确返回！

### 类别 3：间接跳转 `BRX`（`0x949`）+ `.nv.constant2.<kernel>` 跳转表重写

`switch-case` 或状态机在 SASS 里会编译成间接跳转 `BRX R_off, base`：硬件运行期算出目标 `target = runtime_base + R_off`，而 `R_off` 往往刚从内核专属的常量段 `.nv.constant2.<kernel>` 里通过 `LDC R_off, c[0x2][Ridx + table_off]` 查表读出！

盲目重定位 `BRX` 极易把内核跳飞，因此 `_plan_brx_jump_tables()`（[standalone.py:591-665](../../aiket/standalone.py#L591-L665)）在动刀前强加了 **6 重 fail-closed 准入校验**：
1. **指令形态白名单**：`brx_base()` 只放行无 `INC`/`DEC`、无显式谓词、bit 33 为 0、且使用偶号 GPR 对的常规 `0x949` `BRX`（`BRXU`/`JMX`/`JMXU`/`CAL` 全部拒绝）；
2. **存在干净的 `.nv.constant2.<kernel>` 段**：段必须存在且不含任何 ELF 重定位表（`not container.constant2_has_relocations`）；
3. **存在 `EIATTR_INDIRECT_BRANCH_TARGETS`（`0x34`）声明**：ELF 元数据必须明确列出该 `BRX` 的全部合法目标 PC；
4. **同基本块 `LDC c[0x2]` 溯源**：在 `BRX` 前最多 16 条同基本块指令里，必须找到定义 `R_target` 的 `LDC R_target, c[0x2][Ridx + table_offset]`（若被其他指令改写或没找到，直接拒绝）；
5. **表内容与 `EIATTR 0x34` 逐项闭环核对**：按 `len(targets)` 从 `c[0x2] + table_offset` 解出有符号 32-bit 整数数组 `raw_entries`，验证 **`{old_base + e for e in raw_entries} == set(declared_targets)`**——哪怕差一个目标都绝不放行！
6. **无冲突重写**：重定位时让 `BRX` 的运行期基址保持 `new_base = plan.old_base`（调用 `relocate_brx(word, old_pc, new_pc, new_base)` 修正 `BRX` 自身的 PC 相对位移），同时把 `.nv.constant2` 里每个表项重写为 **`branch_entry_map[old_target] - new_base`**，再经 `container.rewrite_constant2_words()` 写回 ELF！

---

## 15.3 别忘了 ELF 躯壳收尾：对齐、`replace_text()` 与 `EIATTR_REGCOUNT`

指令流全部重定位完毕并追加冷 `EXIT` 桩之后，[aiket/standalone.py](../../aiket/standalone.py#L1266-L1297) 还要做最后 4 步收尾，缺一步都会被 CUDA 驱动拒载：

1. **`.text` 128 字节对齐补 `NOP`**：SM90 / SM120 的 `.text` 节对齐要求为 128 字节（`8` 条 16 字节指令）。追加冷桩后如果总指令数不是 `text_align_slots` 的整数倍，末尾自动补足 `encode_nop(Control(stall=1, yield_flag=False))`；
2. **静态寄存器数更新（仅当 `extra_registers > 0`）**：在全局 `.nv.info` 段里定位 `EIATTR_REGCOUNT (0x2F)` 且符号索引匹配本内核的记录，更新为 `target_register_count`（同时第 04 章提过的 ELF 节头 `sh_info` 高 8 位同步由 `container` 处理）；
3. **`container.replace_text(new_text, pc_map, entry_map=branch_entry_map)`**：把第 04 章讲过的所有 PC 相关 ELF 属性一次性重映射（`EIATTR_INDIRECT_BRANCH_TARGETS 0x34` 等跳转目标用 `branch_entry_map`，指令本体偏移用 `pc_map`），并同步更新内核符号 `st_size` 与所有后续节偏移；
4. **二次解析与 `nvdisasm` 往返验收**：立即调用 `Cubin.parse(output_bytes, kernel)` 自检新 ELF 结构完整；外层 `optimize_standalone()` 还会把生成的 `.cubin` 喂给 `nvdisasm --no-dataflow` 做一遍原生反汇编验收，确保没有任何非法编码或截断。

---

## 15.4 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

模拟一次真实的二进制拼接重定位：原内核在 `0x00..0x60` 之间插进了 21 条 `INIT` 指令（`0x150` 字节）并在 `0x40` 前插进了 5 条 `RECORD` 指令（`0x50` 字节）。我们用 AIKET 的 5 个真实重定位函数对 `BRA`、`BSSY`、`CALL.REL.NOINC` + `MOV imm32` + `RET.REL.NODEC` 与 `BRX` 逐一重定位，并反向解码验证所有目标毫厘不差：

```python
from aiket.isa import Control
from aiket.isa.emit import encode_bra
from aiket.isa.sm90 import (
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
