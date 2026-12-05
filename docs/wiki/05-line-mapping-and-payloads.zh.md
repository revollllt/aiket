# 05 把源码范围和循环变量落到 SASS

> 语言：**中文** | [English](05-line-mapping-and-payloads.md) | [目录首页](README.zh.md)
>
> **本章目标**：为一个范围选出两个原始 PC，判断循环计数器在边界处的值，并读懂双编译匹配报告。
>
> **对应源码**：[lines.py](../../aiket/lines.py)、[match.py](../../aiket/match.py)

把练习册里的「从第三题开始计时」贴到答案册上，先要找到对应题目。一道题的解法可能分散在两页，页末还可能提前写了下一题的编号。读编译后的循环时，既要找到源码行对应的指令段，也要确定采样时寄存器里装的是哪一轮编号。

## 两种定位材料

干净 cubin 记作 U。若保留了行信息，一份 U 就足以按源码取锚点。还可以额外编译一份含哨兵的 M，用 M 提供的标记位置和寄存器使用上下文，在 U 中找回对应边界。

```text
U + 请求的源码行 ------> 找帧、选区域 ----+
U + 源文件中的宏 ------> 扫宏、找区域 ----+--> U 中的 original_pc
U + M 的标记和反汇编 --> 两侧指令窗匹配 --+           |
                                                    +-- phase
                                                    +-- payload
```

`original_pc` 一律按 U 的代码节解释。后续拼接把探针放在该指令之前。因此「范围结束后记录」需要先把锚点平移到下一条可以执行的指令。

## 先把一行分成区域

假设 `kernel.cu` 第 24 行在下列行索引出现。这里的索引按反汇编指令行计数。

```text
索引          2  3  4  5  6  7  8  9 10 11 12 13
命中第 24 行  *           *                    *
              |-----------|                    |
                    @1                         @2
```

`RUN_MERGE_GAP` 为 3。索引 2 和 6 中间夹 3 条指令，仍归入同一区域。索引 6 与 13 中间夹 6 条，另起一区。这样可以容纳优化编译中的局部指令穿插。

```text
--range part=kernel.cu:24@2-31
                         |    |
                         |    +-- 结束行默认选 @1
                         +------- 开始行选第二个机器码区域
```

`@2` 表示静态代码出现的第二个区域。同一段循环机器码运行第二轮时，其 PC 不变。

| 请求 | 位置选择 |
| --- | --- |
| 范围开始 | 所选区域的第一条 |
| 范围结束 | 所选区域最后一条之后的下一条 |
| 结束行落在 `EXIT` 或清单末尾 | 改在最后一条之前记录，并附警告 |
| 普通点或同步点 | 所选区域的第一条 |

匹配会遍历内联帧。文件提示可用 basename 或带目录的路径后缀。只给行号且命中多个已识别文件时，解析器要求补充文件名。

如果范围的起始行没有指令，从起始行朝结束行找。结束行同理向前找。两个方向都局限在给定范围内。手写的 `--mark` 和 `--sync` 要求命中其行，剥离后的源码点宏则可在前后各 6 行内寻找，先看后面的行。

## 在 CPU 上生成一对锚点

下面构造一个最小清单。`text_bytes` 用于查找回边，这个例子没有分支。

```python
from aiket.lines import parse_range_spec, resolve_line_sites_from_listing

listing = """
.text.demo:
//## File "/src/demo.cu", line 12
/*0000*/ MOV R2, RZ ;
//## File "/src/demo.cu", line 13
/*0010*/ IADD3 R2, R2, 1, RZ ;
//## File "/src/demo.cu", line 14
/*0020*/ EXIT ;
"""
plan = resolve_line_sites_from_listing(
    listing, "demo", bytes(48),
    ranges=[parse_range_spec("body=demo.cu:11-13")],
)
for site in plan["sites"]:
    loc = site["source_resolution"]
    print(site["phase"], loc["requested_line"], loc["matched_line"],
          hex(site["original_pc"]), loc["target_sass"])
```

预期输出如下。

```text
start 11 12 0x0 MOV R2, RZ
end 13 13 0x20 EXIT
```

开始行从 11 移到 12。结束行仍为 13，采样边界却在 `0x20`。读 `matched_line` 可知匹配哪行，读 `target_sass` 可知实际将在哪条指令前计时。

报告还保留 `prev_sass`、`candidate_regions`、`target_call_stack` 和 `enclosing_loops`。遇到 `end_pc <= start_pc` 或两端所在循环不同，解析器会留下警告，值得对照两端清单。

## 在真实源码里找到 kv

仓库中的 MLA 示例按页处理 KV。外层 `kv` 每轮加 1，`qk_gemm` 内层还有用于点积的 `d`。若记录成 `d`，随后的时间分组就会落到错误的维度。见 [mla_decode.cu](../../examples/mla_decode/mla_decode.cu)。

```cpp
// 摘录，省略计算体
for (int kv = 0; kv < num_kv_blocks; ++kv) {
    AIKET_START("qk_gemm", kv);
    // ...
    AIKET_END("qk_gemm");

    AIKET_START("softmax", kv);
    // ...
    AIKET_END("softmax");
}
```

`scan_source_markers` 从源文本取名字、起止行与可选表达式。实际文件的三个范围只在开始宏传入 `kv`，结束宏没有这个实参。扫描器分别保存两端表达式。

以下代码直接读仓库里的文件。

```python
from pathlib import Path
from aiket.lines import scan_source_markers

ranges, points = scan_source_markers([Path("examples/mla_decode/mla_decode.cu")])
for region in ranges:
    print(region.name, region.start_payload_expr, region.end_payload_expr)
print([point.name for point in points])
```

预期输出如下。

```text
qk_gemm kv None
softmax kv None
pv_gemm kv None
['epilogue']
```

## 在 SM120 的实际清单上核对三个开始点

仓库的运行记录给出了同一份 `mla_decode_kernel` 的 7 个站点。循环范围为 `0x180..0x970`，`UR4` 的初始化在 `0x170`，自增位于 `0x210`。下表摘取其中三个带载荷的开始点。见[该构建的站点预览与采集结果](../../GETTING_STARTED.md#standalone-mla-decode-on-sm90-and-sm120)。

| 源码宏 | 实际匹配行 | U 的 PC | 取本轮 `kv` |
| --- | ---: | ---: | --- |
| 第 24 行 `qk_gemm` 开始 | 25 | `0x180` | `UR4` |
| 第 36 行 `softmax` 开始 | 37 | `0x660` | `UR4 - 1` |
| 第 48 行 `pv_gemm` 开始 | 49 | `0x730` | `UR4 - 1` |

沿一轮执行顺序看，`qk_gemm` 开始点先于自增，另外两个开始点都晚于自增。若本轮是第 7 页（从 0 编号），寄存器在三个开始点依次为 7、8、8，三个实际记录要表达的页号都是 7。

`qk_gemm` 的结束和 `softmax` 的开始同时落在 `0x660`。前者没有载荷，后者要把 `UR4` 减 1。PC 相同的两个事件由各自的站点 ID、阶段与载荷绑定区分。

## 为什么同一个变量有时要减 1

仓库另有一个缩小的 `qk_gemm` 测试，两端都写 `kv`。它把清单和回边机器字放在测试中，因此可以准确指出寄存器编号。下面是这个用例的指令顺序。实际 MLA cubin 的寄存器分配取决于编译结果。见[行映射测试](../../tests/test_lines_and_trace.py)。

```text
0x00   UMOV UR4, URZ
         |
         v
0x10   UI2FP.F32.U32 UR5, UR4       <-- start
0x20   UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ
0x30   STG.E [R2.64], R5
0x40   @!P0 BRA ...                 <-- end，随后可能回到 0x10
0x50   EXIT
```

假设进入本轮时 `kv = 7`。开始处 `UR4 = 7`，自增之后 `UR4 = 8`。结束探针若要报告本轮编号，需读 `UR4 - 1`。

| 边界 | `payload_ur` | `payload_addend` | 记录值 |
| --- | ---: | ---: | ---: |
| `0x10` | 4 | 0 | 7 |
| `0x40` | 4 | -1 | 7 |

解析器检查 `BRA` 的机器字，以回跳目标和回边 PC 定出候选循环。对包住站点的循环先试内层，再试外层。检查外层时会排除内层的自增和属于其他 `for` 变量的指令。

自增候选需要与源码常量初值对应。实现查看循环头之前最多 12 条指令内的初始化，寻找识别出的 `UIADD3`、`IADD3` 或 `VIADD` 非零常步长自增。优先采用对应 `for` 行的候选，并要求所选集合中只有一次符合条件的更新。

```text
site_pc <= inc_pc    addend = 0
site_pc >  inc_pc    addend = -step
```

等号归到第一行，因为探针位于原指令之前。若更新步长为 2，更新后的修正量就是 -2。

## 表达式不能唯一解释时

字面量可以直接放进 `payload_addend`。普通标识符可尝试循环推断。推断失败会在 `source_resolution.warnings` 中留下说明。带运算的任意 C++ 表达式没有通用的反向求值器。

```bash
aiket trace --cubin mla_decode.cubin \
  --source examples/mla_decode/mla_decode.cu --dry-run
```

有证据确认编号时，`--payload NAME=R12` 或 `--payload NAME=UR4-1` 可以显式指定绑定。覆盖按名字查找，同名范围的两端都会使用该覆盖。上例开始与结束需要不同加数，不能用同一个 `UR4-1` 同时表达两个答案。

## 在 M 中找到哨兵，再回到 U

双编译路径先从 M 中找 `PMTRIG 0x101` 至 `0x13f`。减去 `0x100` 可得标记编号。关联的字符串给出名字和阶段。带载荷的哨兵可借助谓词比较中的 `0x5A1E7000 | id` 识别载荷来源。

下面把匹配测试中同一个循环两份清单并排。保留的行足以看出为何直接抄 PC 或寄存器号都会出错。见[哨兵匹配测试](../../tests/test_match_and_show.py)。

```text
M                                      U
MOV R20, RZ                            MOV R3, RZ
VIADD R15, R20, 0xfffffffe
ISETP.NE.U32.AND ... R15, 0x5a1e7001 ...
@!P2 PMTRIG 0x101
0x60 LDG.E ...                         0x30 LDG.E ...
0x70 FFMA ...                          0x40 FFMA ...
0x80 PMTRIG 0x102
0x90 IADD3 R20, R20, 0x1, RZ           0x50 IADD3 R3, R3, 0x1, RZ
```

`VIADD` 把 `R20 - 2` 放在 `R15`。比较指令消费 `R15`。匹配器逆向识别这种简单的仿射关系，再从标记附近的对应操作数推断出 U 中的基寄存器。

```text
源标记         U 的 original_pc       U 的载荷
loop_body start      0x30             R3 - 2
loop_body end        0x50             无寄存器载荷
```

`match_sites_between_cubins` 先排除 M 中识别出的标记指令。连续相同的操作码和用户帧帮助估计两份清单间的粗略位置，再对每个候选边界的前后各至多 8 条指令打分。

| 分数来源 | 解释 |
| --- | --- |
| 后窗与前窗 | 权重分别为 0.32 和 0.23，比较结构签名、操作码或家族，容忍局部调度移动 |
| 源码帧和边界 | 分值最高 0.35，比较调用位置与标记所在行 |
| 接近粗略位置 | 最高 0.10，距预估位置越远得分越低 |

`margin` 是最佳与第二候选的分差。默认最佳分低于 0.72、分差低于 0.05，或 M 的基寄存器没有找到 U 中的对应寄存器，都会标为 `needs_review`。相同的两段展开体尤其容易出现高分而分差很小的情况。

```bash
aiket match U.cubin M.cubin --kernel demo_kernel -o sites.json
```

`sites.json` 保留最佳边界和至多三个候选。`matching.marker_pc_m` 使用 M 坐标，`original_pc` 使用 U 坐标。`trace --marked` 遇到待复核结果时会输出计划。`--allow-review` 是显式采用该结果的选项。

本章的双编译匹配生成 standalone 站点计划。第 09 章的官方 IKET 后端也读 U 和 M，但会移植 M 中的正式记录指令，保留官方采集格式。

## 小结与下一章

现在站点既有坐标，也有对载荷的解释。下一章在这些边界上沿控制流追踪寄存器，判断哪些值还需要留下。

[上一章 · 04](04-cubin-and-lineinfo.zh.md) · [下一章 · 06](06-sass-cfg-and-liveness.zh.md)
