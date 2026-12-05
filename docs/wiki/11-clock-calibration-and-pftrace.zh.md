# 11 从本地时钟读数到 Perfetto 时间线

> 语言：**中文** | [English](11-clock-calibration-and-pftrace.md) | [目录首页](README.zh.md)
>
> **本章目标**：手算一次 SM 时钟回绕，用 64 字节构造可解码的捕获，并解释跨 SM 校准和跨 GPU 时间对齐的不同依据。
>
> **对应源码**：[calibration.py](../../aiket/calibration.py)、[decode.py](../../aiket/decode.py)、[pftrace.py](../../aiket/pftrace.py)、[show.py](../../aiket/show.py)

两名裁判各带一块手表。即使各自都能准确测出一圈的时长，直接比较表盘读数也不能判断谁先经过终点。若每名裁判在起点、终点都记下「自己的表和场边标准钟各是多少」，就能把途中读数投到同一条时间轴上。

## 三种坐标

| 坐标 | 来源 | 用途 |
| --- | --- | --- |
| SM cycle | 每个 SM 的本地时钟 | 测本 warp 内的周期差 |
| GPU global ns | 同一 GPU 的 globaltimer | 在不同 SM 之间比较先后 |
| host ns | 启动和同步附近读取的 host 时钟 | 估计不同捕获在共同时间轴上的位置 |

普通站点写入截短的 cycle。入口、出口与可选的内联同步点提供配对读数。每一对都是先后执行的采样指令，采样间距本身也属于测量边界。

```text
SM 0:  cycle c0 ---- event a ---- cycle c1
             |                       |
GPU ns:      g0 -------------------- g1 --------- g2
                         |                         |
SM 1:                  cycle d0 --- event b --- cycle d1
```

先在 SM 0 的锚点间映射 a，再在 SM 1 的锚点间映射 b。现在可以比较两个以 GPU ns 表示的事件；直接比较 a 与 b 的原始 cycle 则没有共同起点。

## 两个锚点怎样变成一把尺

`ClockAnchor` 存 `sm_clock` 和 `global_ns`。`AnchorCalibrator` 按 globaltimer 排序，将相邻 32 位本地读数按模数展开，再为每对相邻锚点建一个线性段。

```text
anchor 0       (1000 cycles, 10_000 ns)
anchor 1       (1400 cycles, 10_200 ns)
段斜率         (10200 - 10000) / (1400 - 1000) = 0.5 ns/cycle
event          1100 cycles
映射结果       10000 + (1100 - 1000) * 0.5 = 10050 ns
```

如果再加入 `(1600, 10400)`，后一段斜率变为 1 ns/cycle。同样长的 100 个周期，落在不同段内会有不同的纳秒数。这使局部拟合可以反映锚点之间观测到的速率变化。

```python
from aiket import AnchorCalibrator, ClockAnchor

cal = AnchorCalibrator([
    ClockAnchor(1000, 10000),
    ClockAnchor(1400, 10200),
    ClockAnchor(1600, 10400),
])
print(cal.to_global_ns(1100), cal.to_global_ns(1500))
print(cal.calibrate_interval(1300, 1500))
```

```text
10050 10300
(10150, 10300)
```

区间跨过中间锚点，耗时 150 ns。对每个端点分别做映射，就能正确处理跨段范围。

接受的斜率为 0.1 至 5.0 ns/cycle，包含两端。无有效差分时使用回退速率。只有一个锚点仍可确定原点，斜率则必须靠回退。段外样本按首段或末段斜率外推。

`StandaloneScan` 从全设备可用锚点建立每个 SM 的校准器，取各 SM 有效斜率中位数的中位数作为可用的回退依据。没有有效速率时，默认频率为 1800 MHz。报告的 `effective_sm_clock_mhz` 是这种估计，不能据此声称设备锁频。

## 两种回绕要分别处理

锚点保存完整 32 位 cycle。若入口为 `0xfffffff0`、出口为 `0x00000010`，模 `2^32` 的差是 32 个周期。

```python
from aiket.calibration import u32_delta
print(u32_delta(0xfffffff0, 0x10))
```

```text
32
```

普通记录把低 6 位让给站点 ID，所以剩 26 位 cycle。解码按同一 warp 的记录顺序，使用前一次展开值作为参照。

```text
tag          = ((clock32 << 6) | site_id) & 0xffffffff
site_id      = tag & 63
sample26     = tag >> 6
next_clock   = previous_clock + ((sample26 - previous_clock) & ((1 << 26) - 1))
```

例如前一次展开值为 `2^26 - 3`，本次截短值为 2，差为 5，得到 `2^26 + 2`。若两次观察相隔一个完整模周期或更久，单凭这两个低位样本无法确定中间绕了几圈。

内联同步记录用后半槽保存完整 32 位 SM clock 与 globaltimer 高半字，可提供新的参照。它计入 `inline_sync_anchors`，占两个槽，不计入普通 `total_events`。

## 从字节复现一对范围

下面自己构造一份只有一个 warp 的捕获。无需 GPU，可在装有 AIKET 的 Python 环境中运行。示例在新的临时目录中写文件，后续命令使用实际打印的目录。

```text
32 B 头部                  4 × 8 B 记录槽
+-------------------------+---------+-------+-------+-------+
| entry / SM / exit / ... | start   | end   | empty | empty |
+-------------------------+---------+-------+-------+-------+
总长 64 B
```

```python
import json
import struct
import tempfile
from pathlib import Path

root = Path(tempfile.mkdtemp(prefix="aiket-clock-"))
report = {
    "kernel": "demo", "capacity_per_warp": 4, "warp_slab_bytes": 64,
    "warp_header_bytes": 32, "warp_record_bytes": 8, "overflow_mode": "stop",
    "sites": [
        {"site_id": 1, "name": "body", "phase": "start",
         "payload_register": 3, "payload_addend": -1},
        {"site_id": 2, "name": "body", "phase": "end"},
    ],
}
launch = {"grid": [1, 1, 1], "block": [32, 1, 1]}
header = struct.pack("<QIIQII", 10000, 1000, 2, 10200, 1400, 0)
records = struct.pack("<IIII", (1100 << 6) | 1, 8, (1300 << 6) | 2, 0)
(root / "trace.bin").write_bytes(header + records + bytes(16))
(root / "launch.json").write_text(json.dumps(launch))
(root / "patched.json").write_text(json.dumps(report))
print(root)
```

按头部顺序，本例记录了 `entry=10000`、`entry_clock=1000`、`sm_id=2`、`exit=10200`、`exit_clock=1400` 和未用的 ring head。这里用设备读回格式构造了输入。正常采集还会生成 `summary.json`。

在同一 Python 会话中继续。

```python
import aiket

decoded = aiket.load_trace(root, cta=(0, 0, 0), sm=2, warps=[0])
span = decoded["ranges"][0]
print(decoded["total_events"], decoded["total_ranges"], decoded["unmatched_events"])
print(span["start_ns"], span["end_ns"], span["duration_ns"], span["duration_sm_cycles"])
print(decoded["events"][0]["raw_payload"], span["payload"])
```

```text
2 1 0
10050 10150 100 200
8 7
```

载荷恢复使用 `(raw_payload + addend) & 0xffffffff`，无寄存器载荷时基数取 0。范围携带开始事件的载荷。用 `warps=[0]` 选择的是每个 CTA 内的局部 warp 号。

`load_trace` 默认提供事件明细。只关心区间时可传 `include_events=False`。未压缩的原始文件使用只读 `mmap`，可以按 CTA、SM、warp 选择具体记录。构建校准器时仍会收集设备上可用的锚点。

## 恢复记录的顺序与配对

在 `stop` 模式下，零 tag 结束当前 warp 的扫描。`ring` 根据头部保存的下一写入位置判断是否已绕回。若该槽已有非零 tag，就从该位置扫到末尾，再扫开头到该位置之前。

```text
物理槽     [新 C][新 D][旧 A][旧 B]
                          ^
                      下一写入位置
读取次序     旧 A -> 旧 B -> 新 C -> 新 D
```

每个 warp 独立配对。具名 `start`／`end` 对每个名字维护队列，从最早的未闭合 start 配起。`push`／`pop` 维护栈，从最近一次未闭合 push 配起。

| 输入顺序 | 产生的区间 |
| --- | --- |
| 同名 start A，start B，end C，end D | A 到 C，B 到 D |
| push A，push B，pop C，pop D | B 到 C，A 到 D |
| 只保留到 end，原 start 已被覆盖 | unmatched 加一 |

`overflow_warps` 对 `stop` 统计已用槽数达到容量的 warp。刚好写满也会触发，因此它表明容量边界已被触及，无法反推出具体丢失多少条。`ring_wrapped_warps` 则表示检测到环绕的 warp 数。

## 在终端与 Perfetto 中看到什么

假设已将上面打印的临时目录赋给 shell 变量 `CAPTURE`。

```bash
aiket show "$CAPTURE"
aiket export "$CAPTURE" -o trace.pftrace
aiket export "$CAPTURE" --cta 0,0,0 --sm 2 --json body.json --include-events
```

本例摘要应显示 `Events / Ranges: 2 / 1`，以及 `body` 的 p50 为 100 ns、200 cycles。时间范围 `body` 占据 warp 生命周期中的 100 ns。`show` 读采集目录时优先使用已有 `summary.json`。

`collect_trace` 聚合每个阶段的原始时长，将排序后的第 `n // 2` 项作为 p50，将第 `int(n * .95)` 项作为 p95。两者都是从 0 开始的索引。偶数个样本时 p50 取中间两项中较大的一项。

`TrackWriter` 直接向 `.pftrace` 流写入 Perfetto TrackEvent 的 protobuf 数据包。每个 SM 对应一组轨道，每个 CTA 内的 warp 有自己的轨道。有退出锚点时可画出完整生命周期。

```text
SM 2
  CTA (0,0,0) W0
  warp_lifetime   [10000 ------------------------------------ 10200]
  body                       [10050 ----------- 10150]
```

嵌套区间可在一条轨道上用开始／结束栈表示。若 A 开始后 B 开始，两者按 A、B 的顺序结束（A 开始 < B 开始 < A 结束 < B 结束），两段区间交叉。writer 为这类范围开额外轨道，保留真实端点。点标记写为瞬时事件。

输出路径以 `.gz` 结尾时，writer 写 gzip 压缩流。二进制 `trace.bin` 保留原始记录，`.pftrace` 用于可视化。选择过滤条件后可以从同一捕获反复导出。

## 两块 GPU 的 globaltimer 需要另选原点

一块 GPU 上各 SM 的 globaltimer 可作共同参考。合并两个捕获时还要定义两个 GPU 的时间轴如何摆放。`align_trace_clocks` 根据 `--align` 与 launch 元数据决定每个 rank 的偏移。

```bash
aiket merge capture_rank0 capture_rank1 -o merged.pftrace --summary merged.json
```

| 请求 | 实际行为 |
| --- | --- |
| `none` | 所有偏移为零，保留设备原始时间 |
| `global_timer` | 所有 rank 同减最早设备时间 |
| `auto`，host 同步锚点可用且满足条件 | 以 host 同步时间近似对齐各 GPU 的末端 |
| `auto`，不能采用 host 锚点 | 各 rank 的开始时间分别置零 |

相同主机比较 host 单调时钟，不同主机采用 realtime。实现估计 `slack = (host_sync - host_launch) - (gpu_end - gpu_start)`。要求所有捕获的同步锚点都存在。有可计算的 slack 时，其最大值不得超过 50 ms 才采用 host 对齐。

```text
某 rank 的 GPU 窗口     [1000, 1200] ns
host 同步时刻            5000 ns
原始平移量               5000 - 1200 = 3800 ns
平移后窗口               [4800, 5000] ns
再与其他 rank 一起减去最早起点
```

这是用 host 包围区间推得的近似位置，精度受同步延迟和主机时钟关系影响。若退回各自从零开始，叠在一起的起点只是显示约定，无法据此认定两个 kernel 同时启动。

合并摘要保存 `align_requested`、`align_resolved`、`align_reason`，以及每个 rank 的 `offset_applied_ns` 和 `host_bracket_slack_ns`。解释跨卡重叠前先看实际采用的方式。

## 小结与下一章

从二进制头到一段可读时间线，现在可以逐步复算所在 warp、事件配对、周期差、纳秒差与跨 rank 偏移。下一章回到机器指令层，对照 SM90 与 SM120 的实现，说明新增架构需要哪些证据。

[上一章 · 10](10-cupti-injection-and-cache.zh.md) · [下一章 · 12](12-sm90-vs-sm120-and-extending.zh.md)
