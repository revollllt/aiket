# 19 多 SM 时钟同步与 26-bit / 32-bit 计数器回绕还原：`AnchorCalibrator` 数学全解

> 语言：**中文**（英文版待全书定稿后同步） | [目录首页](README.zh.md)
>
> **本章目标**：理解为何热路径优先采 32-bit SM 本地时钟 `SR_CLOCKLO` 而非 64-bit `SR_GLOBALTIMER`，彻底掌握 `u32_delta` / `s32_delta` 与 26-bit 增量解卷算术，精读 `AnchorCalibrator` 分段线性校准模型（自动跟踪 DVFS 漂移与跨回绕插值），以及多卡 / 跨节点 `align_trace_clocks()` 的四级时间轴对齐策略。
>
> **对应源码**：[aiket/calibration.py](../../aiket/calibration.py)、[aiket/clock_sync.py](../../aiket/clock_sync.py)、[aiket/decode.py](../../aiket/decode.py)

---

## 19.1 为什么热路径采 `%clock`（`SR_CLOCKLO`），而只在锚点采 `%globaltimer`？

在 NVIDIA GPU 上，有两种常用的硬件计时器：
- **`SR_CLOCKLO`（32-bit，每 SM 独立）**：读取开销极低、只需 **1 个 32-bit GPR**，精度高达单周期（~0.5–0.7 ns）；但不同 SM 的计数器起点毫无关系、频率会随功耗/温控动态漂移（Boost / DVFS），且 32-bit 计数器在 1.5 GHz 下约 2.86 秒回绕一次（Standalone 打包进低 26 位后约 **44.7 ms** 回绕一次）；
- **`SR_GLOBALTIMER`（64-bit，全 GPU 统一纳秒）**：天然跨 SM 同步、永不回绕；但读取需要占一对 **64-bit 偶数 GPR 对**（在 240/255 寄存器吃满的核上很难腾出连续偶对）、指令发射延迟更高（`stall=13, yield=True`），且粒度通常较粗（几十纳秒级更新步长）。

AIKET 取两者之长：**热路径只读低开销的 `SR_CLOCKLO`（1 个 GPR）**，而在 **`INIT`（入口）、`EXIT`（出口）以及可选的内联 `SYNC` 站点**背靠背成对采集 `(SR_CLOCKLO, SR_GLOBALTIMER)` 锚点，最后在 CPU 离线解码阶段通过分段线性校准把每条 SM 本地周期无缝投影回 GPU 全局纳秒时间轴！

---

## 19.2 两种 32-bit 回绕算术与 26-bit 单调增量解卷

在 [aiket/calibration.py](../../aiket/calibration.py#L47-L53) 中，短短两行位运算构成了全部防回绕算术的基础：

```python
MASK32 = 0xFFFFFFFF
HALF32 = 1 << 31

def u32_delta(start: int, end: int) -> int:
    """无符号前向模差：适合已知时间单调向前的相邻锚点或 [start, end] 区间"""
    return (end - start) & MASK32

def s32_delta(reference: int, sample: int) -> int:
    """有符号最近模差（范围 [-2^31, 2^31 - 1]）：适合找任意采样离参考锚点的最近位移"""
    return ((sample - reference + HALF32) & MASK32) - HALF32
```

而在 Standalone 模式（[aiket/decode.py](../../aiket/decode.py#L214-L234)）里，事件槽位里的 `tag` 把 `SR_CLOCKLO` 左移了 6 位，实际保留了低 **26 位**（`MASK26 = (1 << 26) - 1`）。同一个 warp 内的事件按时间单调写入，因此解码器只需维护一个 64-bit 单调绝对周期游标 `previous`：
1. 进入 warp 时，先用头部完整的 32-bit `entry_sm_clock` 初始化 `previous = cal.unwrap_sample(entry_sm_clock)`；
2. 每扫到一条普通事件 `word`，用 **26-bit 无符号前向模差**向前推进：
   ```python
   previous += ((word >> SITE_ID_BITS) - previous) & MASK26
   ```
   只要同一个 warp 相邻两条事件间隔小于 **`2^26` 周期（1.5 GHz 下约 44.7 ms）**，即使跨过多次 26-bit 边界也绝对无损！
3. 如果中途遇到内联 **`SYNC` 锚点**（自带完整的 32-bit `sync_clock`），则用 32-bit 模差刷新 `previous += (sync_clock - previous) & 0xFFFFFFFF`，哪怕前后间隔超过 44.7 ms 也能立刻重新锁死相位！

---

## 19.3 `AnchorCalibrator`：分段线性校准与三级斜率回退

同一个 SM 上，可能运行着几十个 warp，每个 warp 在 `INIT`、`SYNC`、`EXIT` 都会贡献 `(sm_clock, global_ns)` 锚点——合起来就是一条覆盖整个核函数生命周期的密集采样轨迹。

打开 [aiket/calibration.py](../../aiket/calibration.py#L59-L152)，`AnchorCalibrator` 按 4 步完成精准建模：

### 第 1 步：去重排序与 32-bit 锚点解卷（`L75-L91`）
按 `global_ns` 升序排列该 SM 的全部锚点；丢弃 `global_ns <= prev_gt` 的非单调重复项；相邻锚点用 `delta_sm = u32_delta(prev_sm & MASK32, anchor.sm_clock & MASK32)` 累加成严格递增的绝对周期轴 `unwrapped = [(sm_abs, gt_ns), ...]`。同时记录每个原始 32-bit 值首次出现的绝对周期 `first_clock` 并排序 `raw_clocks`，为后续二分查找做准备。

### 第 2 步：构造分段斜率与物理合法性过滤（`L93-L106`）
相邻两个解卷后的锚点 `(sm0, gt0)`、`(sm1, gt1)` 构成一个 `CalibratedSegment`：

$$\text{rate} = \frac{\text{gt}_1 - \text{gt}_0}{\text{sm}_1 - \text{sm}_0} \quad (\text{ns / cycle})$$

为了防止两个紧挨着的锚点因为 `globaltimer` 量化步长抖动算出离谱斜率，AIKET 用物理边界 **`valid_rate(rate): 0.1 <= rate <= 5.0`**（对应 **200 MHz ~ 10 GHz** 的 SM 频率）做守门员：
- 落在合法区间内的斜率记入 `measured_rates`；
- 越界或零差分的退化段回退使用 `fallback_ns_per_cycle`。

在 `StandaloneScan.__init__()`（[decode.py:140-153](../../aiket/decode.py#L140-L153)）里，还实现了优雅的**三级斜率回退**：
1. 优先用本 SM 自己测得的相邻段斜率；
2. 如果某个 SM 上只有 1 个锚点或部分段斜率异常，用**全 Launch 所有 SM 实测斜率的中位数**重算该 SM 的回退率；
3. 若整个 Launch 都没有有效实测段（例如极短单锚点核），才退回名义默认频率 `DEFAULT_SM_CLOCK_MHZ = 1800.0`（可通过参数覆盖）。

### 第 3 步：任意 32-bit 采样解卷（`unwrap_sample`，`L119-L129`）
- 如果调用方给了 `hint_unwrapped_sm`，直接 `hint + s32_delta(hint & MASK32, raw)`；
- 否则在排好序的环形 `raw_clocks` 里做 `bisect_left`，只比对左右两个环形紧邻锚点，挑出 **`abs(s32_delta(c, raw))` 最小**（平手取更早的 `c`）的那个锚点作为基准，算出精确的绝对 64-bit 周期数！

### 第 4 步：分段线性插值与首尾外推（`unwrapped_to_ns`，`L131-L144`）
- 若 `unwrapped_sm` 落在 `[first.sm_start, last.sm_end]` 内，用 `bisect_left(self.segment_ends, unwrapped_sm)` 在 $O(\log M)$ 时间内定位所属区间 `segment`，线性插值：
  $$\text{ns} = \text{gt}_{\text{start}} + \operatorname{round}\!\bigl((\text{sm} - \text{sm}_{\text{start}}) \cdot \text{rate}\bigr)$$
- 若落在首锚点之前或末锚点之后，分别沿首段或末段的实测斜率线性外推；
- 若全 SM 仅 1 个锚点（无分段），以该锚点为原点按 `fallback_rate` 外推。

---

## 19.4 多卡 / 跨节点时间轴对齐（`align_trace_clocks()`）

单张 GPU 上，`SR_GLOBALTIMER` 是全卡统一的；但到了 **8 卡 NVLink 或多机分布式推理**场景，不同 GPU 各自拥有独立的硬件 `globaltimer` 晶体振荡器，彼此之间存在几秒甚至数小时的固定偏置！

[aiket/decode.py](../../aiket/decode.py#L456-L559) 的 `align_trace_clocks()` 用注入器在 CPU 侧采到的宿主锚点（`host_launch_*_ns` 与 `host_sync_*_ns`），把多张卡的 trace 统一到同一条时间轴上（通过 `aiket merge --align auto|global_timer|none` 控制）：

| 模式 / 解析结果 | 触发条件 | 偏移量公式与含义 |
| :--- | :--- | :--- |
| **`host_sync`**（`auto` 首选） | 所有 rank 都有 `host_sync`，且最大宿主括号松弛度 `slack = (host_sync - host_launch) - kernel_span <= 50 ms` | 同机用 `CLOCK_MONOTONIC_RAW`、跨机用 `CLOCK_REALTIME`；把每张卡的 GPU 结束时刻 `hi_ns` 锚定到 `host_sync`，再整体平移使最早起点归零！ |
| **`launch_start`**（`auto` 安全回退） | 缺少宿主同步时间戳，或 `max_slack > 50 ms`（说明发射后等了很久才调 sync，用 `host_sync` 锚定会引入大误差） | 各 rank 分别减掉各自的 `lo_ns`，把所有卡的启动起点对齐到 `0 ns` 便于并排对比阶段耗时 |
| **`global_timer`** | 用户显式指定 `--align global_timer` | 所有 rank 统一减去全局最小 `lo_ns`（仅适用于已硬件同步 `globaltimer` 的系统） |
| **`none`** | 用户显式指定 `--align none` | 偏移量全为 `0`，原样保留设备原始纳秒值 |

同时 `combined_phase_statistics()`（[decode.py:562-596](../../aiket/decode.py#L562-L596)）会直接算出每个阶段的跨卡慢节点比 **`straggler_ratio = max(rank_median_ns) / min(rank_median_ns)`**，一眼揪出拖慢整场 AllReduce / MoE Dispatch 的木桶 GPU！

---

## 19.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

构造一组极具代表性的极端测试数据：
1. **SM 锚点同时跨越 32-bit 回绕 + 中途 DVFS 升频**：
   - 锚点 0：`sm = 0xFFFF_FC00`, `gt = 10_000 ns`；
   - 锚点 1：`sm = 0x0000_03D0`（前进 `2000` 周期，跨越 `2^32`！），`gt = 11_000 ns`（即 **`0.5 ns/cyc` = 2.0 GHz**）；
   - 锚点 2：`sm = 0x0000_0BA0`（再前进 `2000` 周期），`gt = 13_000 ns`（降频到 **`1.0 ns/cyc` = 1.0 GHz**）；
   我们分别校准第一段中点（恰好跨回绕！）和第二段中点，观察 `AnchorCalibrator` 如何毫厘不差地分段还原；
2. **多卡 `align_trace_clocks()`**：对比 `slack = 2 ms`（触发 `host_sync`）与 `slack = 80 ms`（超过 `50 ms` 阈值自动回退 `launch_start`）两种情况。

```python
from aiket.calibration import AnchorCalibrator, ClockAnchor
from aiket.decode import align_trace_clocks

anchors = [
    ClockAnchor(sm_clock=0xFFFF_FC00, global_ns=10_000),
    ClockAnchor(sm_clock=0x0000_03D0, global_ns=11_000),  # +2000 cyc, +1000 ns -> 0.5 ns/cyc
    ClockAnchor(sm_clock=0x0000_0BA0, global_ns=13_000),  # +2000 cyc, +2000 ns -> 1.0 ns/cyc
]
cal = AnchorCalibrator(anchors)
# 采样 A: 0xFFFF_FFE8 (距离锚点 0 正好 +1000 cyc -> 应为 10_500 ns)
# 采样 B: 0x0000_07B8 (距离锚点 1 正好 +1000 cyc -> 应为 12_000 ns)
ns_a = cal.to_global_ns(0xFFFF_FFE8)
ns_b = cal.to_global_ns(0x0000_07B8)
s_ns, e_ns = cal.calibrate_interval(0xFFFF_FFE8, 0x0000_07B8)
print(f"rates={[round(s.ns_per_cycle, 3) for s in cal.segments]} | ns_a={ns_a} | ns_b={ns_b} | interval=({s_ns}, {e_ns}) dur={e_ns - s_ns}ns")

def fake_rank(rank: int, lo: int, hi: int, h_launch: int, h_sync: int) -> dict:
    return {
        "kernel": "demo", "clock_bounds": {"min_ts_ns": lo, "max_ts_ns": hi},
        "launch_meta": {
            "rank": rank, "device": rank, "hostname": "node0",
            "host_launch_monotonic_ns": h_launch, "host_sync_monotonic_ns": h_sync,
        },
    }

tight = align_trace_clocks([
    fake_rank(0, 1000, 5000, 1_000_000, 1_010_000),  # slack = 6 us
    fake_rank(1, 9000, 14000, 1_002_000, 1_015_000), # 晚结束 5 us
], align="auto")
loose = align_trace_clocks([
    fake_rank(0, 1000, 5000, 1_000_000, 90_000_000), # slack ~ 89 ms > 50 ms
    fake_rank(1, 9000, 14000, 1_002_000, 90_005_000),
], align="auto")
print(f"tight -> resolved={tight['align_resolved']} | starts={[r['aligned_start_ns'] for r in tight['ranks']]}")
print(f"loose -> resolved={loose['align_resolved']} | starts={[r['aligned_start_ns'] for r in loose['ranks']]}")
```

预期输出：

```text
rates=[0.5, 1.0] | ns_a=10500 | ns_b=12000 | interval=(10500, 12000) dur=1500ns
tight -> resolved=host_sync | starts=[0, 4000]
loose -> resolved=launch_start | starts=[0, 0]
```

看 `tight` 那一行：虽然 Rank 1 的 GPU 硬件 `globaltimer` 偏置了 `8000 ns`，但因为它在宿主 `CLOCK_MONOTONIC_RAW` 上只比 Rank 0 晚结束 `5000 ns` 且自身多跑了 `1000 ns`（`5000 ns` vs `4000 ns`），`host_sync` 精准还原出 Rank 1 实际比 Rank 0 晚启动 **`4000 ns`**；而当 `slack` 膨胀到 `89 ms` 时，`auto` 诚实地拒绝不可信的宿主同步锚点，安全回退到 `launch_start`！

---

## 小结与下一章

本章把 AIKET 从每 SM 本地 26/32-bit 周期数到单卡统一纳秒、再到多卡分布式时间轴的数学校准体系完整拆解了一遍。

现在我们能精准算出每一条事件的绝对纳秒时间戳了——最后一步，如何把几十万条 warp 事件在几百毫秒内从原始二进制 `trace.bin` 零拷贝解码、配对区间、统计分位数，并以**零第三方依赖**直接流式编码成 Perfetto 原生二进制 `.pftrace` 文件？下一章 [20 紧凑二进制存储、零依赖 Protobuf `.pftrace` 渲染与多卡合并](20-compact-binary-pftrace-and-merge.zh.md) 将揭晓答案。
