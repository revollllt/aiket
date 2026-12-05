# 05 `-lineinfo` 源码行表与编译器优化后的 `@OCC` 多区域

> 语言：**中文**（英文版待全书定稿后同步） | [目录首页](README.zh.md)
>
> **本章目标**：理解为什么 AIKET 要求 `-lineinfo` 而不是 `-G`，学会逐行读懂 `nvdisasm --print-line-info-inline` 里的内联调用栈与指令行，看清 `-O3` 编译器优化导致的「指令交错、循环展开多区域 `@OCC`、空行吸附、乱序重排与跨循环错位」五大现象，并亲手在 CPU 上运行站点解析器复现每一种场景。
>
> **对应源码**：[aiket/lineinfo.py](../../aiket/lineinfo.py)、[aiket/lines.py](../../aiket/lines.py)

---

## 5.1 为什么用 `-lineinfo`，而绝不能用 `-G`？

很多刚接触 CUDA 调试的工程师看到「要源码行号」会顺手给 `nvcc` 加上 `-G`（Device Debug）。**在性能剖析场景下，`-G` 是绝对禁区**：

| 编译选项 | 编译器优化等级 | 对寄存器与延迟的影响 | 产出内容 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `-G` | 强制降级（关闭大部分 `-O3` 调度、寄存器分配与内联） | 内核经常慢 **5×–20×**，完全不是线上形态 | 完整 DWARF 变量与单步调试信息 | `cuda-gdb` 查功能 Bug |
| **`-O3 -lineinfo`** | **保持完整 `-O3` 生产级优化**（Triton 默认开启） | **机器码 `.text` 几乎与纯 `-O3` 一致** | 仅额外写入 `.debug_line` / `.nv_debug_line_sass` 行号映射表 | **性能剖析与 AIKET 二进制拼接** |

打个比方：`-G` 就像为了方便拍教学视频，让大厨把大火炒菜改成慢动作一步一停，拍出来的耗时毫无参考价值；`-O3 -lineinfo` 则是大厨照常全速猛炒，只是在监控录像的时间码轨上同步标好「第 12 秒对应菜谱第 4 步」。

记住本章的核心直觉：
**`-lineinfo` 保留了「每条 SASS 指令源自哪份文件、哪一行、经过了几层内联」，但 `-O3` 编译器依然拥有彻底重排、交错、合并和复制指令的自由——所以「一行源码」在机器码里并不是一段干干净净的连续区间。**

---

## 5.2 逐行读懂 `nvdisasm --print-line-info-inline`

当 AIKET 调用 `line_info_listing(cubin_path)` 时，底层执行的命令只有一行（见 [aiket/lineinfo.py](../../aiket/lineinfo.py#L27-L34)）：

```bash
nvdisasm --print-line-info-inline mla_decode.cubin
```

下面是一段真实的（经简化的）`nvdisasm` 输出片段，注意注释行 `//##` 和指令行 `/*PC*/` 之间的对应关系：

```text
        .section .text.mla_decode_kernel,"ax",@progbits
mla_decode_kernel:
        //## File "/work/examples/mla_decode/mla_decode.cu", line 25
        /*0180*/                   LDC.64 R6, c[0x0][0x398] ;
        /*0190*/                   IMAD.WIDE R4, R0, 0x4, R6 ;
        //## File "/work/include/cute/tensor.hpp", line 112 inlined at "/work/attn.cu", line 38
        //## File "/work/attn.cu", line 38
        /*01a0*/               @P0 LDG.E.64 R8, [R4.64] ;
```

看懂 [aiket/lineinfo.py](../../aiket/lineinfo.py#L8-L78) 里两个正则表达式和 30 行状态机，你就彻底掌握了行号解析器：

```python
LINE_INFO_RE = re.compile(
    r'//##\s+File\s+"([^"]+)",\s+line\s+(\d+)(?:\s+inlined\s+at\s+"([^"]+)",\s+line\s+(\d+))?'
)
INSN_RE = re.compile(
    r'/\*([0-9a-fA-F]+)\*/\s+(?:(@!?P[0-6]|@!?PT)\s+)?([A-Z0-9_.]+)(?:\s+(.*?))?\s*;'
)
```

精读 `parse_source_rows()`（[aiket/lineinfo.py](../../aiket/lineinfo.py#L50-L78)）里的三个微妙设计：

1. **为什么需要一个 `new_location` 布尔开关？**
   在 `nvdisasm` 输出里，多条连续的 `//## File ...` 注释共同描述**紧接着下面那条指令**的完整内联调用栈（例如上面 `0x01a0` 头顶有两行 `//##`）；而如果紧接着有第二条指令 `/*01b0*/` 头顶没有新的 `//##`，表示它**继承上一条指令的源码位置**！因此：
   - 遇到指令行时：`new_location = True`，并把当前 `tuple(frames)` 冻结进 `SourceRow`；
   - 下一次再遇到 `//##` 时：如果 `new_location` 为 `True`，先清空旧 `frames` 再收集新栈，然后把 `new_location = False`；如果连续多行 `//##`，就继续往同一个 `frames` 里追加并做相邻去重！
2. **为什么保留完整绝对路径，而不是立刻截断成文件名？**
   同一个大项目（例如 FlashAttention + CUTLASS）里，不同目录下可能都有 `utils.h` 或 `softmax.h`。`SourceRow.frames` 完整保存 `(full_path, line_no)`，等到 `_frame_matches_file()` 匹配用户参数 `--range foo=dir/utils.h:42-50` 时既支持精确目录后缀，又能在用户只写 `42` 却撞上两个不同文件时明确报错（[aiket/lines.py](../../aiket/lines.py#L173-L178)）。
3. **为什么碰到 `//---------------------` 或下一个 `.section` 就停？**
   一个 cubin 里往往有多个内核函数；`parse_source_rows` 严格定位到 `.text.<kernel>` 才开始收集，碰到下一个节分隔符立刻停止，绝不串读隔壁内核的指令。

---

## 5.3 `-O3` 编译器对源码行号的四种「变形手术」

如果在 `-O0` 的理想世界里，源码第 25–33 行应该老老实实对应一段连续的 `0x180..0x240`。但在真实 `-O3` 生产内核（尤其是 CUTLASS / Triton）里，你会遇到四种高频现象——`aiket/lines.py` 的每一条规则都是为了正面解决它们：

### 现象 1：指令交错（Instruction Interleaving）→ `RUN_MERGE_GAP = 3`

为了隐藏内存延迟，编译器会把第 25 行的 `LDG` 和第 26、27 行的地址计算交叉排在一起：

```text
索引  PC     源码行     实际 SASS
-----------------------------------------
 0   0x100   line 25   LDG R4, [R2]      ◄── 属于第 25 行
 1   0x110   line 26   IMAD R8, R0, 4    ◄── 插进来的第 26 行（间隙 1 条）
 2   0x120   line 26   IADD3 R9, R8, R1  ◄── 插进来的第 26 行（间隙 2 条）
 3   0x130   line 25   FADD R6, R4, R5   ◄── 还是第 25 行的收尾！
 ...
20   0x240   line 25   LDG R14, [R12]    ◄── 隔了 16 条，这是循环展开的第 2 份副本！
```

如果机械地按「索引必须连续（`idx - prev == 1`）」分组，上面第 0 行和第 3 行会被误切成两个毫无意义的碎片区域。因此 `_group_runs()`（[aiket/lines.py](../../aiket/lines.py#L28) & [L183-L198](../../aiket/lines.py#L183-L198)）定义了 `RUN_MERGE_GAP = 3`：

```python
RUN_MERGE_GAP = 3  # 容忍 -O3 下最多 3 条穿插指令

for idx in indices[1:]:
    if idx - prev <= RUN_MERGE_GAP + 1:
        prev = idx               # 仍属于同一个逻辑代码区域，合并！
    else:
        runs.append((start, prev))  # 距离 >= 5 条，确认为独立的下一份区域
        start = idx
        prev = idx
```

于是 `[0, 3, 20]` 就会被优雅地分成两个区域：`@1 = (0..3)` 和 `@2 = (20..20)`！

### 现象 2：循环展开 / 模板特化 / 内联多副本 → `@OCC` 后缀

当一行源码因为 `#pragma unroll 4`、`if/else` 分支克隆或模板多次内联而生成了多个代码区域时，AIKET 不会悄悄糊弄过去：
- 默认使用 `@1`（第一个区域），同时往 `warnings` 里明确打印所有候选区域坐标：
  `line 446 appears in 4 code regions (using @1; candidates: @1=0x120..0x180, @2=0x340..0x3a0, ...)`
- 你在 `--dry-run` 预览里一眼看完每个区域的上下 SASS 指令，直接通过 `--range gating_norm=kernel.py:324-446@4` 精准锁定目标副本！

### 现象 3：起止语义不对称（`place_after=False` vs. `place_after=True`）与 `EXIT` 护栏

请画图体会一下 `--range foo=25-33` 应该把 `start` 和 `end` 探针插在哪里：

```text
  /*0170*/ ...  (line 24)
                  ◄── [start 探针] 插在 line 25 首条指令 0x180 之前（place_after=False）
  /*0180*/ ...  (line 25，区域起点 run_first)
  ...
  /*0650*/ ...  (line 33，区域末条指令 run_last)
                  ◄── [end 探针] 插在 line 33 末条指令 0x650 之后 = 0x660 之前（place_after=True）
  /*0660*/ ...  (line 37)
```

只有这样，`start` 到 `end` 才**完整包住**第 25 行到第 33 行的每一条指令（含 `0x650` 本身）！

但这里有一个致命边界情况：如果 `run_last` 恰好就是内核最后一条 `EXIT` 指令怎么办？如果还傻傻地取 `run_last + 1`，要么数组越界，要么探针被插到 `EXIT` 后面永远执行不到！所以 `_resolve_single_anchor()`（[aiket/lines.py](../../aiket/lines.py#L303-L310)）专门做了护栏：

```python
if place_after:
    if rows[run_last].opcode.split('.')[0] == 'EXIT' or run_last + 1 >= len(rows):
        target_idx = run_last
        warnings.append('end line ends at kernel EXIT; probe placed immediately before EXIT')
    else:
        target_idx = run_last + 1
else:
    target_idx = run_first
```

### 现象 4：空行 / 注释 / 宏行没有 SASS → 有界方向吸附（`snap_bounds`）

如果你写了 `--range qk=mla_decode.cu:24-34`，而第 24 行恰好是空行、大括号或被展开成 `do {} while (0)` 的 `AIKET_START` 宏行，`-lineinfo` 里压根不会出现第 24 行。AIKET 会按严格边界向区间**内侧**吸附（[aiket/lines.py](../../aiket/lines.py#L254-L278)）：
- `start` 行无指令：`snap_direction = +1`，只在 `[start_line + 1 .. end_line]` 内往后找第一行有 SASS 的源码；
- `end` 行无指令：`snap_direction = -1`，只在 `[start_line .. end_line - 1]` 内往前找最后一行有 SASS 的源码；
- 独立的源码点宏（`AIKET_POINT` / `AIKET_SYNC`）：`snap_direction = 0`，在 `[line - 6 .. line + 6]` 内优先向后、再向前找最近一行。
- 如果整个范围内都找不到任何指令，直接抛 `ValueError` 并贴心列出前后 ±10 行内实际存在 `-lineinfo` 的行号，绝不乱猜。

---

## 5.4 两道防止 `-O3` 测错区间的「安全雷达」

即使起止行都成功解析出了 PC，`-O3` 依然可能干出两件毁掉时间线的事。AIKET 在 `resolve_line_sites_from_listing()`（[aiket/lines.py](../../aiket/lines.py#L682-L695)）里内置了两道自动检测雷达：

### 雷达 1：乱序反转检测（`end_pc <= start_pc`）

如果编译器把第 33 行某个不依赖前置结果的纯地址计算提前调度到了第 25 行前面，就会出现 `end_pc <= start_pc`。AIKET 会立刻在 `--dry-run` 预览里亮出：
`WARNING : reordered under -O3: end PC (0x140) <= start PC (0x180); check SASS placement or pick @occ`

### 雷达 2：跨循环错位检测（`loop_mismatch`）

想象一个最隐蔽的陷阱：你的 `start` 写在 `for` 循环内部第 25 行，但编译器发现第 25 行是一条循环不变量（LICM，Loop-Invariant Code Motion），于是把它**提到了循环头外面**！

```text
  0x160  LDC.64 R6, c[0x0][0x398]  (line 25 被 LICM 提出循环外！)  ◄── start 落在这里（执行 1 次）
  ┌────► 0x180  ... 循环头 loop_head
  │      ...
  │      0x650  ... (line 33 留在循环内)                          ◄── end 落在这里（执行 8 次！）
  └───── 0x970  @P0 BRA 0x180  (回边 backedge)
```

如果放任不管，上卡跑完就会出现 **1 个 `start` 对 8 个 `end`（大量 `Unmatched`！）**。

AIKET 怎么在还没上卡时就提前抓住它？靠 `detect_natural_loops()`（[aiket/lines.py](../../aiket/lines.py#L125-L143)）：扫描所有机器字 opcode 为无条件/条件 `BRA`（`0x947` / `0x547`）的指令，调用 `branch_target(word, row.pc)` 算出跳转目标，凡是 **`target <= row.pc`** 的向后跳转，就构成一条自然循环 `(header_pc, backedge_pc)`！

接着分别计算 `start_pc` 和 `end_pc` 的包围循环集合 `enclosing_loops`，只要 **`start_loops != end_loops`**，立刻告警 `loop_mismatch`！你在 `--dry-run` 阶段就能把这类 LICM 错位消灭在萌芽里。

---

## 5.5 动手小实验（纯 CPU 即可运行）

下面这段纯 Python 脚本构造了一份包含**内联栈、`-O3` 穿插指令、双区域 `@1/@2` 复制、以及一条真实向后 `BRA` 循环**的模拟 `nvdisasm` 输出，直接调用 `resolve_line_sites_from_listing()` 和 `format_line_site_preview()`，亲眼验证：
1. `RUN_MERGE_GAP = 3` 自动把交错的第 25 行合并成 `@1`；
2. 选中 `@2` 时的精确坐标；
3. 当 `start` 被提出循环外时触发 `loop_mismatch` 告警！

```python
from aiket.isa.emit import Control, encode_bra
from aiket.lines import (
    LineRangeSpec,
    format_line_site_preview,
    resolve_line_sites_from_listing,
)

# 构造 10 条 16 字节指令：0x00..0x90，其中 0x80 是一条跳回 0x20 的循环回边 BRA
words = [0] * 10
words[8] = encode_bra(0, False, 0x80, 0x20, Control())
text_bytes = b"".join(w.to_bytes(16, "little") for w in words)

listing = """
        .section .text.demo_kernel,"ax",@progbits
demo_kernel:
        //## File "/src/kernel.cu", line 20
        /*0000*/ MOV R2, RZ ;
        //## File "/src/kernel.cu", line 25
        /*0010*/ LDC.64 R6, c[0x0][0x160] ;
        //## File "/src/kernel.cu", line 25
        /*0020*/ LDG.E R4, [R6.64] ;
        //## File "/src/kernel.cu", line 26
        /*0030*/ IADD3 R8, R8, 0x1, RZ ;
        //## File "/src/helper.cuh", line 9 inlined at "/src/kernel.cu", line 25
        /*0040*/ FADD R4, R4, R2 ;
        //## File "/src/kernel.cu", line 33
        /*0050*/ FFMA R2, R4, R4, R2 ;
        //## File "/src/kernel.cu", line 34
        /*0060*/ NOP ;
        //## File "/src/kernel.cu", line 35
        /*0070*/ NOP ;
        //## File "/src/kernel.cu", line 36
        /*0080*/ @P0 BRA `(.L_x_1) ;
        //## File "/src/kernel.cu", line 25
        /*0090*/ EXIT ;
"""

plan = resolve_line_sites_from_listing(
    listing,
    "demo_kernel",
    text_bytes,
    ranges=[LineRangeSpec("compute", "kernel.cu", start_line=25, end_line=33, start_occ=1, end_occ=1)],
)
print(format_line_site_preview(plan))
```

预期输出：

```text
AIKET Site Placement Preview (Source <-> SASS)
==============================================================================
Kernel : demo_kernel   Sites : 2

[1] compute start  (kernel.cu:25 (@1/2))
    PC      : 0x0010  (loop: outside loop)
    Prev    : /*0000*/ MOV R2, RZ  [kernel.cu:20]
    At PC   : /*0010*/ LDC.64 R6, c[0x0][0x160]  [kernel.cu:25]  <-- probe inserted BEFORE this
    WARNING : line 25 appears in 2 code regions (using @1; candidates: @1=0x10..0x40, @2=0x90..0x90)

[2] compute end  (kernel.cu:33)
    PC      : 0x0060  (loop: 0x20..0x80)
    Prev    : /*0050*/ FFMA R2, R4, R4, R2  [kernel.cu:33]
    At PC   : /*0060*/ NOP  [kernel.cu:34]  <-- probe inserted BEFORE this
    WARNING : loop_mismatch: start loops=[] != end loops=[[32, 128]]
```

仔细品味这份输出里同时验证的四个核心机制：
1. 第 25 行在 `0x10`、`0x20`、`0x40`（经 `helper.cuh:9` 内联而来）中间隔了一条第 26 行的 `0x30`，但因为间隔 `1 <= RUN_MERGE_GAP (3)`，全部被合并成了 `@1 = 0x10..0x40`，而远在 `0x90` 的另一次出现被正确拆成了 `@2`；
2. `end` 指定第 33 行（`0x50`），`place_after=True` 自动把探针落在了紧接着的 `0x60` 之前；
3. 因为第 25 行的 `0x10` 被提到了循环头 `0x20` 外面，AIKET 立刻在 `[2]` 下方拉响了 `WARNING : loop_mismatch: start loops=[] != end loops=[[32, 128]]`！

---

## 5.6 自检思考题

1. 在上面的实验脚本中，为什么 `0x0040` 虽然注释第一段写的是 `helper.cuh, line 9`，却依然被归入了 `kernel.cu:25` 的区域 `@1`？
2. 如果你把上面示例里第 25 行 `0x0010` 改成 `line 20`（模拟没有 LICM 提出循环外），`start` 探针会落到哪个 PC？`loop_mismatch` 告警是否会消失？
3. 为什么 `RUN_MERGE_GAP` 设为 `3` 而不是 `0` 或 `50`？如果设成 `50` 会破坏什么场景？

---

## 小结与下一章

本章拆解了 AIKET 把源码行号翻译成精确 SASS PC 的全套机制：从 `nvdisasm --print-line-info-inline` 的内联帧状态机，到应对 `-O3` 交错、多副本 `@OCC`、边界吸附以及乱序 / `loop_mismatch` 预警雷达。

现在我们已经能精准回答「探针插在哪个 PC」。但还有两个高频痛点没解决：第一，改源码时命令行里的行号老漂移怎么办？第二，循环体里每次迭代的 `kv = 0, 1, 2...`（Payload）在单编译模式下如何不改机器码就自动抓出来？下一章 [06 零侵入宏扫描与循环归纳变量（Payload）自动推断](06-macro-scan-and-loop-payloads.zh.md) 将彻底揭晓答案。
