# 09 官方 IKET 后端如何从 U 和 M 构造 A

> 语言：**中文** | [English](09-official-iket-backend.md) | [目录首页](README.zh.md)
>
> **本章目标**：用 affine 示例确定两个源码边界，读懂正式记录模板，并区分候选文件、实际采集与性能比较。
>
> **对应源码**：[restore.py](../../aiket/restore.py)、[native.py](../../aiket/native.py)、[pipeline.py](../../aiket/pipeline.py)、[affine 示例](../../examples/affine/README.md)

在一张总谱上加演出记号，希望乐手仍按原来的音符和节奏演奏，而录音师还能认出正式的提示。AIKET 有两份编译结果可参照。第一份保留原计算，第二份给出官方工具能识别的提示。把它们合在一起时，提示贴在哪个音符前后，与提示本身同样重要。

## 四份材料各回答一个问题

```text
原始 CUDA 源码
    |                     |
    | 关闭标记            | 启用正式 IKET 标记
    v                     v
U：原来的计算            M：已编译的正式观察点
    |                     |
    +----- sites.json ----+
              |
              v
          A.cubin
              |
              v
     官方 IKET patch / collect / decode
              |
              v
        实际记录与时间线
```

| 材料 | 在本流程中的用途 |
| --- | --- |
| U | 提供原指令顺序、寄存器分配、控制转移与资源信息 |
| M | 提供可识别的事件声明、真实记录模板及封装这些声明的 ELF |
| 计划 | 指明 U 哪个边界放置 M 的哪段模板，以及载荷的来源 |
| A | 可交回正式工具处理的候选 cubin |

记 `F(A)` 为官方工具实际 patch 后的 A 函数体。磁盘上的 A 仍保留供官方识别的占位 store 与 `PMTRIG`。想知道执行的是哪类 store，需要检查 `F(A)`。

## 先确定 affine 测的是什么

示例内核每个线程处理一个元素，执行 256 次融合乘加。范围名为 `affine_iterations`，类型为 `U32`。在进入循环前 PUSH 常量 `0u`，离开后 POP。见[示例源码](../../examples/affine/kernel.cu)。

```cpp
float value = input[index];
#ifdef IKET_ENABLE
IKET_RANGE_PUSH(example_compute, 0u);
#endif
#pragma unroll 1
for (unsigned iteration = 0; iteration < 256; ++iteration) {
    value = __fmaf_rn(value, 0.999f, 0.001f);
}
#ifdef IKET_ENABLE
IKET_RANGE_POP();
#endif
output[index] = value;
```

GPU 可以先发出输入 load，等到第一条依赖它的 FMA 再等待数据就绪。开始锚点位于 load 发出后，范围仍可能包含第一次使用的等待。单凭源码有 256 次 FMA，不能把测得时长解释为纯算术延迟。

```text
输入 load 发出
    |
  PUSH
    |
原乘数、计数准备
    |
第一次 FMA 可能等输入就绪
    |
余下迭代和回边
    |
  POP
    |
输出地址准备与 store
```

如果把入口移到回边的目标，每次迭代都可能多发一次 PUSH。这样的 A 即使算对 4096 个数，也已经改变了范围数量。

## 建立 U、M 两份可对照的输入

示例记录的构建环境为 CUDA 13.1.115、SM90a、IKET SDK 4.6.2。以下命令采用仓库示例的工作目录，`IKET_CUDA_ROOT` 指向安装环境使用的 iket-cuda 源目录。

```bash
cd examples/affine
mkdir -p artifacts
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90a --cubin \
  kernel.cu -o artifacts/U.cubin
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90a --cubin \
  -DIKET_ENABLE -I "$IKET_CUDA_ROOT/include" \
  kernel.cu -o artifacts/M.cubin
python run.py --image artifacts/U.cubin
```

启动器以 CuPy 的 `RawModule` 加载给定路径，从模块取得 `affine_iterations`。输出先填 NaN，启动同步完成后，逐元素与 host 上的 float32 参考值比较。见[启动器](../../examples/affine/run.py)。

```text
输入元素                   4096
每块线程                   128
CTA 数                     4096 / 128 = 32
每 CTA 的 warp 数          128 / 32 = 4
每 warp 一对 PUSH/POP      32 × 4 = 128 个范围
```

因此数值与事件有两个独立的预期。数值检查使用 `rtol=2e-5` 和 `atol=2e-5`。128 个范围与零载荷则需要用实际采集检查。

## 把计划中的三个 PC 放回正确的文件

在示例所检查的构建里，计划有两个站点。`template_end` 包含末尾那条指令。见[站点计划](../../examples/affine/sites.json)。

| 观察点 | U 的插入 PC | M 的模板首尾 PC | `payload_register` |
| --- | ---: | ---: | --- |
| PUSH | `0xc0` | `0xf0 .. 0x140` | 255 |
| POP | `0x120` | `0x1a0 .. 0x1d0` | `null` |

PUSH 的 255 对应零寄存器，表示模板带一个值为零的载荷。POP 的 `null` 对应无载荷。这两个值即使在展示上都很不起眼，官方事件的载荷数量却不同。

可以直接读回仓库计划，在 CPU 上复算模板覆盖多少条指令。

```python
from pathlib import Path
from aiket.pipeline import read_plan

kernel, sites, growth = read_plan(Path("sites.json"))
print(kernel, growth)
for site in sites:
    count = (site.template_end - site.template_start) // 16 + 1
    print(hex(site.original_pc), count, site.payload_register)
```

从 `examples/affine` 执行的预期输出如下。

```text
affine_iterations 0
0xc0 6 255
0x120 4 None
```

6 和 4 是 M 中所选窗口的槽数。迁移到新地址后还可能加入选举、等待等指令，A 的增量应读报告。更换编译器、宏或构建参数后，也要重新看 U、M 的边界。

## 后端如何认出一段正式模板

`optimize` 解析同名内核并取得 U、M 的反汇编。`restore_original_compute` 要求两者都是 SM90，参数区起点、大小、constant0 内容和静态共享内存大小相符。这样才能在 M 的容器里用 U 的计算和参数布局。

模板从受支持的时钟读取开始，以 `PMTRIG` 结束。中间要能辨认对时间戳读后回写的 `LOP3.LUT`、时间戳的 `STS`，以及该事件要求的载荷 store。

```text
M 的窗口（示意，具体寄存器由本次反汇编给出）
  读时钟
  对时间戳就地加标记
  将时间戳存到占位地址
  若有载荷，写到对应偏移
  PMTRIG
```

时间标签指令要求一条或两条。普通载荷模板查找 `+0x4` 的 `STS`。同步锚点有自己的规则，例如使用 `STS.64 [...+0x8]` 保存完整 globaltimer。窗口里混入普通计算时不能随意复制到新观察点。

时间源由模板的真实指令确定。普通 globaltimer、SM 本地时钟和同时取得两种读数的同步模板分别报告为 `global`、`sm`、`sync`。若计划声明的域与模板冲突会拒绝。

默认 `sm_first` 在存在 SM 本地时钟点时要求至少一个同步锚点。全部为 globaltimer 的计划无需因此新增同步点。这个规定针对官方模板。上一章的 standalone 头部采用另一套采样方式。

## 迁移时需要重建的依赖

第一类依赖是「谁写」。对于需要选举的模板，`native_election_form` 从 M 提取已经识别的 SM90 `ELECT Pd, URZ, PT` 形式，只替换目标谓词等必要字段。

`preserve_guard_readiness` 检查选举与第一个使用该结果的 guard 之间的发射间隔。对该特定形式，最小间隔为 13 个编码周期。若已有间隔为 9，还差 4，会尝试把差额加到选举指令的 stall 上。

```text
ELECT  -- 原编码间隔 9 -->  首个受保护的 recorder 指令
       -- 需要再补 4 -->
       -- 调整后至少 13 -->
```

这是由该 SM90 模板建立的规则。不能把 13 当成其他架构发射任何 `ELECT` 的通用延迟。

第二类依赖是「写什么」。若载荷来自 U 中的值，计划与分析要保证该值从定义一直可达观察点，且在此时已就绪。`reaching_register_definitions` 在带谓词写入时会保留未执行路径的旧定义。

第三类依赖是「何时能覆盖临时值」。后端沿各条后继路径找记录 store 的退役边界，在需要的位置增加 wait。某个后继还要用原谓词时，保存它所需的寄存器也要满足实际配额和硬件占用。

## 占位地址与实际游标

UR 地址模板可从 M 提取 cluster rank 读取与地址构造，在靠前位置计算一次占位地址，再在各站点复用。移除站点内重复的 `ULEA` 时，原发射间距也要处理。

```text
A 中：    选举、打时间戳、按原协议执行 STS / PMTRIG
            |
            v
官方 patch：识别原生记录序列，安装正式 store 与游标逻辑
            |
            v
F(A)：    由官方 collector 采集
```

官方 helper 使用 `UR0`、`UR1`。若 U 的计算使用了它们，当前恢复路径拒绝拼接。GPR 地址模板要求四组寄存器的 native effects，还需证明 PUSH 到配对 POP 的地址一直可用。`carried_address_lifetime` 会检查是否有绕过 PUSH 直接到 POP 的路径。

官方路径也拒绝 U 中未获支持的间接分支重定位或 constant4 访问。第 08 章的 standalone 可处理一类经核对的 constant2 跳表，两条路径的支持边界应分别阅读。

## 生成文件后检查哪些内容

```bash
python -m aiket artifacts/U.cubin artifacts/M.cubin sites.json \
  -o artifacts/A.cubin
```

预期得到 `artifacts/A.cubin` 与 `artifacts/A.json`。构造时选用 M 的容器，把 U 的内核资源与参数描述映射到该容器的符号索引，再装入新代码。插入点与原指令的新位置分别保存在报告中。

`metadata_snapshot` 使用正式 `iket.Context` 读取范围声明、事件声明及各内核静态站点的事件和载荷类型计数。M 与 A 的快照必须一致，候选也要能反汇编，之后才写最终文件。

| 报告字段 | 阅读方式 |
| --- | --- |
| `official_metadata_preserved` | 官方解析得到的两份静态快照一致 |
| `original_pc_map` | 去 A 找 U 中那条计算指令 |
| `branch_entry_map` | 去 A 找跳入该位置时应先执行的代码 |
| `original_control_wait_bits_added` | 哪些原指令的等待掩码增加了位 |
| `clock_summary` | 模板实际采用的时间域 |
| `candidate_register_count` | A 的静态寄存器声明 |

## 用同一个启动器采集 M 和 A

```bash
run-iket --log-level debug --output-dir artifacts/capture-M profile --keep \
  --max-ts-cnt-per-warp 16 --postprocess perfetto -- \
  python run.py --image artifacts/M.cubin

run-iket --log-level debug --output-dir artifacts/capture-A profile --keep \
  --max-ts-cnt-per-warp 16 --postprocess perfetto -- \
  python run.py --image artifacts/A.cubin
```

成功的启动器会打印形如 `A.cubin: all 4096 outputs match; max_abs=...` 的行。末尾数值是实际测得的最大绝对误差。时间线和记录由官方工具产生。

解释这次实验时，可以分别回答四个问题。加载后的函数体是否就是目标 `F(A)`？数值是否逐元素通过？32 个 CTA 是否各有 4 个 warp 贡献一个范围且载荷符合声明？若要评价扰动，是否还有同环境、同输入、同观测口径的计时对照？

前面三项解释观察是否成立。最后一项需要独立测量，示例的站点数与静态寄存器数不能换算成加速比。

## 小结与下一章

正式观测路径用 U 提供计算、用 M 提供协议，再由官方工具处理 A。下一章回到 standalone，看看不修改普通启动器源码时，应用的一次 launch 怎样交给带新参数的候选函数。

[上一章 · 08](08-standalone-splicing.zh.md) · [下一章 · 10](10-cupti-injection-and-cache.zh.md)
