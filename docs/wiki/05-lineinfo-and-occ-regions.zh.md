# 05 `-lineinfo` 源码行表与编译器优化后的 `@OCC` 多区域

> 语言：**中文** | [English](05-lineinfo-and-occ-regions.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解 `-lineinfo` 与 `-G` 在设备端优化上的区别，逐行读懂 `nvdisasm --print-line-info-inline` 的内联调用栈与指令行，看清优化器造成的「指令交错、多副本 `@OCC`、起止静态锚点、空行吸附」四种现象以及「乱序、跨循环错位与静态区间 SASS 核对」三道预警雷达，并在 CPU 上亲手复现 `@1` 与 `@2` 两种选点结果。
>
> **对应源码**：[aiket/isa/lineinfo.py](../../aiket/isa/lineinfo.py)、[aiket/placement/lines.py](../../aiket/placement/lines.py)

---

## 5.1 为什么性能剖析用 `-lineinfo`，而不用默认 `-G`？

很多刚接触 CUDA 工具链的工程师看到「需要源码行号」会顺手给 `nvcc` 加上 `-G`。这里要先分清 **Host 编译优化** 和 **Device 汇编优化**：`nvcc -O3` 控制的是宿主端优化，真正决定 GPU 机器码质量的是设备汇编器 `ptxas` 的优化等级（默认 `-O3`）。

| 编译选项 | 对设备端优化的影响 | 产出内容 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`-G`**（未额外指定 `-dopt` 时） | **关闭设备端优化**，大幅改变指令调度、内联与寄存器分配，不再代表线上执行形态 | 完整设备调试符号与变量位置信息 | `cuda-gdb` 单步调试功能 Bug |
| **`-lineinfo`**（配默认或显式设备优化） | **保留生产级设备优化**，仅额外写入源码行号与内联栈映射表 | `.debug_line` / `.nv_debug_line_sass` 行表 | **性能剖析与 AIKET 二进制拼接** |

打个比方：`-G` 就像为了拍教学视频，让大厨把大火连炒改成慢动作一步一停，拍出来的耗时已经失真；`-lineinfo` 则是大厨照常全速猛炒，只是在监控录像的时间码轨上同步标好「第 12 秒对应菜谱第 4 步」。

> **Triton 用户的确认方法**：Triton 的 NVIDIA 后端默认开启 `-lineinfo`（除非通过环境变量如 `TRITON_DISABLE_LINE_INFO=1` 显式关闭）。无论你是 CUDA 还是 Triton，只要对目标 cubin 跑一行 `nvdisasm --print-line-info-inline target.cubin | head -n 40`，看到 `//## File "...", line ...` 就说明行号表已就绪。

记住本章的核心直觉：
**`-lineinfo` 保留了「每条 SASS 指令源自哪份文件、哪一行、经过了几层内联」，但优化器依然拥有彻底重排、交错、合并和复制指令的自由——所以「一行源码」在机器码里并不是一段干干净净的连续区间。**

---

## 5.2 逐行读懂 `nvdisasm --print-line-info-inline`

当 AIKET 调用 `line_info_listing(cubin_path)` 时，底层执行的命令只有一行（见 [aiket/isa/lineinfo.py](../../aiket/isa/lineinfo.py#L60)）：

```bash
nvdisasm --print-line-info-inline mla_decode.cubin
```

下面是一段经简化的 `nvdisasm` 输出片段，注意注释行 `//##` 和指令行 `/*PC*/` 之间的对应关系：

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

看懂 [aiket/isa/lineinfo.py](../../aiket/isa/lineinfo.py#L11) 里两个正则表达式和 30 行状态机，你就彻底掌握了行号解析器：

```python
LINE_INFO_RE = re.compile(
    r'//##\s+File\s+"([^"]+)",\s+line\s+(\d+)(?:\s+inlined\s+at\s+"([^"]+)",\s+line\s+(\d+))?'
)
INSN_RE = re.compile(
    r'/\*([0-9a-fA-F]+)\*/\s+(?:(@!?U?P[0-6]|@!?U?PT)\s+)?([A-Z][A-Za-z0-9_.]*)(?:\s+(.*?))?\s*;'
)
```

> 留意 `INSN_RE` 的两个关键细节：谓词同时覆盖线程谓词 `@P0`/`@!PT` 与统一谓词 `@UP0`/`@!UPT`；操作码 `[A-Z][A-Za-z0-9_.]*` 刻意允许小写字母，才能正确匹配 Hopper 的 `HGMMA.64x64x16.F32.BF16`、`QGMMA.64x128x32.F32.E4M3.E4M3` 以及 `SYNCS.PHASECHK.TRANS64.tryWait` 这类带小写修饰符的真实 SASS 指令！

精读 `parse_source_rows()`（[aiket/isa/lineinfo.py](../../aiket/isa/lineinfo.py#L70)）的四个边界规则：

1. **用 `new_location` 处理帧栈的重置与继承**：
   - 多条连续 `//## File ...` 共同描述下面指令的完整内联栈，相邻重复帧会自动去重；
   - 遇到指令行时冻结 `tuple(frames)` 并置 `new_location = True`；
   - 如果下一条指令前**没有新的 `//##`**，它会继承上一条指令的 `frames`；如果内核开头第一条指令前就没有任何 `//##`，则它的 `frames` 为空元组 `()`；
   - 下一次再遇到 `//##` 且 `new_location == True` 时，先清空旧 `frames` 再收集新栈。
2. **原样保留 listing 里的文件路径**：
   `SourceRow.frames` 原样保留 `nvdisasm` 输出的路径字符串（可能是绝对路径，也可能是相对路径），不做提前截断。到了 `matching_indices()`（[aiket/placement/lines.py](../../aiket/placement/lines.py#L128)）：
   - 当用户**未写 `file_hint`**（如 `--range foo=42-50`）且同一行号命中了多个不同路径时，直接抛 `ValueError` 要求显式限定 `FILE:42`；
   - 当用户写了纯文件名 `utils.h` 时，`frame_matches_file()` 按 basename 匹配（注意：如果两个目录里都有同名 `utils.h`，此时会把两者合并，想严格区分必须写带目录后缀的 `dir_a/utils.h:42`！）。
3. **严格切分目标 `.text.<kernel>` 节**：
   必须精准找到 `.text.<kernel>:` 或 `.section .text.<kernel>` 声明后才开始解析，碰到 `//---------------------` 或下一个 `.section` 立刻停止。
4. **两种明确报错**：找不到 `.text.<kernel>` 报 `Could not locate .text.<kernel>`；找到了节但一条指令都没解析出来报 `No instructions parsed from .text.<kernel>`。

---

## 5.3 优化器对源码行号的四种「变形」与 AIKET 的处理边界

在真实生产内核（尤其是 CUTLASS / Triton）里，优化器会对源码行造成四种高频变形，理解每一条规则的边界，才能读懂 `--dry-run` 预览：

### 变形 1：指令交错（Instruction Interleaving）→ `RUN_MERGE_GAP = 3`

为了隐藏内存延迟，编译器会把第 25 行的 `LDG` 和第 26、27 行的地址计算交叉排在一起：

```text
索引  PC     源码行     实际 SASS
-----------------------------------------
 0   0x100   line 25   LDG R4, [R2]      ◄── 命中第 25 行
 1   0x110   line 26   IMAD R8, R0, 4    ◄── 穿插进来的第 26 行
 2   0x120   line 26   IADD3 R9, R8, R1  ◄── 穿插进来的第 26 行
 3   0x130   line 25   FADD R6, R4, R5   ◄── 还是第 25 行（与前一次间隔 2 条）
 ...
20   0x240   line 25   LDG R14, [R12]    ◄── 间隔 16 条，划入下一区域 @2
```

`group_runs()`（[aiket/placement/lines.py](../../aiket/placement/lines.py#L31) & [lines.py:148](../../aiket/placement/lines.py#L148)）用 `RUN_MERGE_GAP = 3` 逐次比较**相邻两次命中的行索引**：

```python
RUN_MERGE_GAP = 3  # 相邻两次命中之间最多容忍 3 条穿插指令

for idx in indices[1:]:
    if idx - prev <= RUN_MERGE_GAP + 1:
        prev = idx               # 合并进当前区域
    else:
        runs.append((start, prev))  # 切分为下一个独立区域
        start = idx
        prev = idx
```

留意两个细节：第一，这是**逐次相邻传递合并**——如果命中索引是 `[0, 4, 8]`，因为 `4 - 0 <= 4` 且 `8 - 4 <= 4`，三者会连成一个区域 `(0, 8)`；第二，远隔的区域可能是循环展开副本、也可能是分支克隆或多次内联，不能单凭距离臆断成因，必须看 `--dry-run` 的 PC 和上下文确认。

### 变形 2：多区域副本 → `START[@OCC]-END[@OCC]` 独立选点

当同一行源码拆出多个区域时，`parse_range_spec()`（[aiket/placement/lines.py](../../aiket/placement/lines.py#L61)）支持为**起点和终点各自独立指定 `@OCC`**（语法 `NAME=[FILE:]START[@OCC]-END[@OCC]`）：
- 例如 `gating_norm=kernel.py:324-446@4` 表示：**起点第 324 行取默认的 `@1`，终点第 446 行取 `@4`**；两个端点各自独立分组、甚至可以各自落到不同区域。
- 若省略 `@OCC` 且区域数 `> 1`，默认取 `@1` 并在 `warnings` 中列出所有候选区域坐标（`@1=0x...`, `@2=0x...`）；注意预览正文只展开当前选中点的 `Prev`/`At PC`，其他候选只列 PC 范围；若指定的 `@OCC` 超出总区域数，立刻抛 `ValueError` 报错。

### 变形 3：静态起止锚点（`place_after=False` vs. `place_after=True`）与末尾护栏

`--range foo=25-33` 本质上是帮你在反汇编里**选出两个静态插桩锚点**：

```text
  /*0170*/ ...  (line 24)
                  ◄── [start 锚点] 插在 line 25 选中区域首条指令 0x180 之前（place_after=False）
  /*0180*/ ...  (line 25，run_first)
  ...
  /*0650*/ ...  (line 33，run_last)
                  ◄── [end 锚点] 插在 line 33 选中区域末条指令 0x650 之后 = 0x660 之前（place_after=True）
  /*0660*/ ...  (line 37)
```

> **务必注意「静态锚点 ≠ 运行时必达覆盖」——这确实意味着有可能测偏或漏测，具体分两种情况**：
> 1. **跨行调度导致范围偏窄或偏宽（仍可配对、`Unmatched = 0`）**：`--range 25-33` 只依据第 25 行和第 33 行定出两个静态 PC。如果 `ptxas -O3` 把中间第 26–32 行的预取/加载指令提前调度到 `0x180` 之前、把收尾指令延后到 `0x660` 之后，或把第 24/34 行的无关指令穿插进中间，探针虽仍能正常配对，但量到的时长会漏掉被移走的指令或混进穿插指令；
> 2. **条件分支绕过锚点导致漏记（`Unmatched > 0`）**：如果第 25–33 行间存在 `if (...) continue/break/return`（例如 `0x300: @P0 BRA 0x700` 直接跳过 `0x660`），走该分支的 warp 只会踩到 `start` 却踩不到 `end`，导致事件无法配对。
>
> **为什么会有这个权衡？** 若想强制禁止编译器把任何指令跨过第 25–33 行重排，只能在源码里放 `asm volatile` 屏障——但那样会破坏 `-O3` 调度并扭曲内核原本的耗时。AIKET 优先保住原生生产机器码不被改写，因此选点本质上是在原生 SASS 上挑两个静态坐标。
>
> **实战避免测偏的三步检查**：
> - 尽量把起止行卡在**天然硬件同步或阶段边界**（如 `BAR.SYNC`、`WARPGROUP.DEPBAR.LE`、TMA barrier wait、循环体首尾），编译器本身无法把指令跨过这些同步墙重排；
> - 上卡前跑 `aiket trace --dry-run`，核对 `Prev` 与 `At PC` 对应的 SASS，确认真正关心的核心指令（`HGMMA`、`MUFU.EX2`、`UTMALDG` 等）确实夹在 `start` 与 `end` 之间，且无 `reordered` / `loop_mismatch` 告警；
> - 采集后看 `aiket show` 的 `Unmatched` 是否为 `0`；一旦 `> 0`，把起止点挪到同一分支内或同一汇聚点之后（或用 `--sites` 微调 PC）。

另外，当 `place_after=True` 时，只要 `run_last` 是 `EXIT`，或者它**本身就是解析到的最后一条指令**（`run_last + 1 >= len(rows)`，即便不是 `EXIT`），[aiket/placement/lines.py](../../aiket/placement/lines.py#L228) 都会把 `end` 回退放到 `run_last` 之前并给出告警，避免越界或插到退出指令之后。

### 变形 4：空行 / 注释 / 宏行无 SASS → 有界方向吸附（`snap_bounds`）

`resolve_single_anchor()`（[aiket/placement/lines.py](../../aiket/placement/lines.py#L228)）对不同来源的锚点采用精确区分的吸附规则：
- **`--range` 与范围宏的 `start`**：`snap_direction = +1`，仅在 `[start_line + 1 .. end_line]` 内向后找第一行有 SASS 的行；
- **`--range` 与范围宏的 `end`**：`snap_direction = -1`，仅在 `[start_line .. end_line - 1]` 内向前找最后一行有 SASS 的行；
- **源码单点宏（`AIKET_POINT` / `AIKET_SYNC`）**：`snap_direction = 0`，**先完整搜完后向窗口 `L+1 .. L+6`，若全空再搜前向窗口 `L-1 .. L-6`**（注意：这意味着如果 `L+6` 和 `L-1` 都有指令，会选 `L+6` 而非更近的 `L-1`！）；
- **CLI 直接传的 `--mark` / `--sync`**：**不做任何吸附**（`snap_bounds = None`），行号必须精确命中 SASS；
- 提示细节：源码宏触发吸附属于常态，不会额外刷 `WARNING`（只在预览标题中显示 `macro L24 -> L25`）；而找完全部候选仍无指令时，抛出 `ValueError` 并列出 ±10 行内最多 8 个实际存在 `-lineinfo` 的行号。

---

## 5.4 三道确定性预警雷达：`reordered`、`loop_mismatch` 与静态区间 SASS 核对

`resolve_line_sites_from_listing()`（[aiket/placement/lines.py](../../aiket/placement/lines.py#L388)）在选出 `start_pc` 与 `end_pc` 后，会自动跑三道确定性检查：

1. **乱序反转（`end_pc <= start_pc`）**：报告 `reordered under -O3: end PC (...) <= start PC (...); check SASS placement or pick @occ`；
2. **跨循环错位（`loop_mismatch`）**：典型场景是编译器把 `start` 行的循环不变量（LICM）提到了循环头外面，而 `end` 留在循环体里：

```text
  0x160  LDC.64 R6, c[0x0][0x398]  (line 25 被 LICM 提到循环外)   ◄── start 锚点（执行 1 次）
  ┌────► 0x180  ... 循环头 loop_head
  │      ...
  │      0x650  ... (line 33 末条业务指令)
  │      0x660  ... (line 37)                                    ◄── end 锚点在此之前（执行 8 次！）
  └───── 0x970  @P0 BRA 0x180  (回边 backedge)
```

`detect_natural_loops()`（[aiket/placement/lines.py](../../aiket/placement/lines.py#L100)）是这样快速近似检测循环的：
- 同时要求 listing 里该行的 opcode 族是 `BRA`、能在 `text_bytes` 里读出完整 16 字节机器字、且机器字低 12 位为 `0x947` 或 `0x547`（SM90/SM120 相对 `BRA` 编码）；
- 直接从机器字解出跳转目标 `target = branch_target(word, row.pc)`（因为反汇编文本里只写着 `.L_x_1` 标签，真正的 PC 偏移藏在 16 字节机器字里！）；
- 凡满足 `target <= row.pc` 的向后跳转，就记录闭区间 `(target, row.pc)`；只要 `start_pc` 和 `end_pc` 落入的闭区间列表不相等，就发出 `loop_mismatch` 告警。

3. **静态区间 SASS 指令核对与异步无等待提示（`audit_site_ranges()`，[aiket/placement/ranges.py](../../aiket/placement/ranges.py#L38)）**：
   AIKET 按声明顺序配对区间（`start`/`end` 按名称 FIFO、`push`/`pop` 按 LIFO），扫描原 `U` 二进制在静态半开区间 `[start_pc, end_pc)` 内的原始 SASS，并在预览末尾渲染 `Static SASS ranges [start_pc, end_pc)`（[aiket/placement/ranges.py](../../aiket/placement/ranges.py#L143)）：
   - 统计区间总指令数 `instructions=<N>`（当 `end_pc <= start_pc` 时标为 `(non-increasing, empty) instructions=0`）；
   - 汇总区间内关键硬件操作码计数：
     - **异步发射族**：`HGMMA`、`QGMMA`、`UTMALDG`、`UTMASTG`、`UTMAREDG`、`UBLKCP`、`UBLKRED`、`LDGSTS`；
     - **同步/等待族**：`WARPGROUP.DEPBAR*`（保留完整操作码，如 `WARPGROUP.DEPBAR.LE`）、`BAR`、`BSYNC`、`WARPSYNC`、`SYNCS`、`DEPBAR`、`LDGDEPBAR`、`MEMBAR`、`FENCE`、`UCGABAR_WAIT`、`ACQBULK`；
     - **其他关键算子**：`MUFU.<op>`（如 `MUFU.EX2`、`MUFU.RCP`）、`QMMA`、`HMMA`；
   - **异步发射无同步告警**：若区间内出现了任意异步发射族指令、却**不含任何同步/等待指令**，立刻输出提示 `Static range contains async issue instructions with no synchronization or wait. Timing may capture only issue latency, before the operations complete.`，防止把「发射耗时」误当成「计算/搬运完成耗时」。
   - **全前端共用**：除 `--range` / `--source` 外，`--marked --dry-run`（[aiket/placement/match.py](../../aiket/placement/match.py#L576)）与 `--sites --dry-run`（[aiket/__main__.py](../../aiket/__main__.py#L244)）均复用同一套 `audit_site_ranges()` 静态核对。

> **重要提醒（必须知晓的处理边界）**：
> 1. 这里的循环包围判定是基于 `head <= pc <= tail` 闭区间的快速近似，静态指令核对同样按线性 PC 区间 `[start_pc, end_pc)` 统计，均未做完整 CFG 支配树或动态分支频次分析（完整 CFG 与控制流分析在第 09 章展开）；其中异步无等待检查属于操作码存在性启发式——只要区间内出现任意已识别同步族操作码（含无关或带谓词的 `FENCE`）就不会报警，不验证指令先后顺序或特定异步操作是否真正等待完成，纯单点计划也不输出 `Static SASS ranges` 段；
> 2. 与第 07 章双编译的 `needs_review` 门禁不同，`reordered`、`loop_mismatch` 与静态异步无等待提示**只记录 warning 并在预览中打印，不会自动中断拼接**（见 [aiket/placement/plan.py](../../aiket/placement/plan.py#L34)）。因此务必先跑 `--dry-run`，逐项核对 `Static SASS ranges` 与告警后再上卡采集；采集完成后再结合硬件理论周期下界做闭环验真（详见 [第 22 章](22-reading-production-traces.zh.md) 与 [第 23 章](23-agent-optimization-loop.zh.md)）。

---

## 5.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，使用 Python `>= 3.10`。

下面这段脚本构造了一份包含**内联帧、穿插指令、双区域 `@1/@2`、以及真实向后 `BRA` 循环**的模拟反汇编，先后用 **`start_occ=1`** 和 **`start_occ=2`** 各解析一次，亲眼对比：
- `@1` 合并了穿插后的 `0x10..0x40`，并因 `0x10` 落在循环外触发 `loop_mismatch`；
- `@2` 选到远处的 `0x90`，同时触发 `reordered`（`end 0x60 <= start 0x90`）和 `loop_mismatch`！

```python
from aiket.isa.emit import Control, encode_bra
from aiket.lines import (
    LineRangeSpec,
    format_line_site_preview,
    resolve_line_sites_from_listing,
)

# 构造 10 条 16 字节指令：0x00..0x90，其中 0x80 是跳回 0x20 的真实 BRA 机器字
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

for occ in (1, 2):
    plan = resolve_line_sites_from_listing(
        listing,
        "demo_kernel",
        text_bytes,
        ranges=[LineRangeSpec("compute", "kernel.cu", start_line=25, end_line=33, start_occ=occ, end_occ=1)],
    )
    print(f"=== start_occ={occ} ===")
    print(format_line_site_preview(plan))
    print()
```

预期输出：

```text
=== start_occ=1 ===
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

Static SASS ranges [start_pc, end_pc)
  compute [0x10, 0x60)  instructions=5

=== start_occ=2 ===
AIKET Site Placement Preview (Source <-> SASS)
==============================================================================
Kernel : demo_kernel   Sites : 2

[1] compute start  (kernel.cu:25 (@2/2))
    PC      : 0x0090  (loop: outside loop)
    Prev    : /*0080*/ @P0 BRA `(.L_x_1)  [kernel.cu:36]
    At PC   : /*0090*/ EXIT  [kernel.cu:25]  <-- probe inserted BEFORE this
    WARNING : line 25 appears in 2 code regions (using @2; candidates: @1=0x10..0x40, @2=0x90..0x90)

[2] compute end  (kernel.cu:33)
    PC      : 0x0060  (loop: 0x20..0x80)
    Prev    : /*0050*/ FFMA R2, R4, R4, R2  [kernel.cu:33]
    At PC   : /*0060*/ NOP  [kernel.cu:34]  <-- probe inserted BEFORE this
    WARNING : reordered under -O3: end PC (0x60) <= start PC (0x90); check SASS placement or pick @occ
    WARNING : loop_mismatch: start loops=[] != end loops=[[32, 128]]

Static SASS ranges [start_pc, end_pc)
  compute [0x90, 0x60) (non-increasing, empty)  instructions=0
```

---

## 小结与下一章

本章拆解了 AIKET 把源码行号翻译成静态 SASS 锚点的全套机制：从 `nvdisasm --print-line-info-inline` 的帧栈与 `INSN_RE` 解析，到应对优化器交错、`@OCC` 独立选点、边界吸附，以及 `reordered`、`loop_mismatch` 与静态区间 SASS 核对三道预警雷达。

下一步要解决两个高频需求：第一，改源码时命令行行号漂移怎么办？第二，单编译模式下如何自动抓住循环迭代号（Payload）？下一章 [06 零侵入宏扫描与循环归纳变量（Payload）自动推断](06-macro-scan-and-loop-payloads.zh.md) 将逐行拆解源码宏扫描与归纳变量启发式推导。
