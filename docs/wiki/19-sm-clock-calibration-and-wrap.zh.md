# 19 多 SM 时钟同步与 26-bit / 32-bit 计数器回绕还原：`AnchorCalibrator` 数学全解

> 本章涉及的旧版兼容接口已归档至 `archive/official-iket-compat`。当前用法见[入门指南](../../GETTING_STARTED.md)。

> 语言：**中文** | [English](19-sm-clock-calibration-and-wrap.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解为何热路径优先采 32-bit SM 本地时钟 `SR_CLOCKLO` 而非 64-bit `SR_GLOBALTIMER`，彻底掌握 `u32_delta` / `s32_delta` 与 26-bit 增量解卷算术，精读 `AnchorCalibrator` 分段线性校准模型（自动跟踪 DVFS 漂移与跨回绕插值），以及多卡 / 跨节点 `align_trace_clocks()` 的四级时间轴对齐策略。
>
> **对应源码**：[aiket/timeline/calibration.py](../../aiket/timeline/calibration.py)、[aiket/analysis/decode.py](../../aiket/analysis/decode.py)

---

## 19.1 为什么热路径采 `%clock`（`SR_CLOCKLO`），而只在锚点采 `%globaltimer`？

在 NVIDIA GPU 上，有两种常用的硬件计时器：
- **`SR_CLOCKLO`（32-bit，每 SM 独立）**：读取开销极低、只需 **1 个 32-bit GPR**，精度高达单周期（~0.5–0.7 ns）；但不同 SM 的计数器起点毫无关系、频率会随功耗/温控动态漂移（Boost / DVFS），且 32-bit 计数器在 1.5 GHz 下约 2.86 秒回绕一次（Standalone 打包进低 26 位后约 **44.7 ms** 回绕一次）；
- **`SR_GLOBALTIMER`（64-bit，全 GPU 统一纳秒）**：天然跨 SM 同步、永不回绕；但读取需要占一对 **64-bit 偶数 GPR 对**（在 240/255 寄存器吃满的核上很难腾出连续偶对），在 Standalone 探针中为其编码了更保守的 `Control(stall=13, yield_flag=True)`，且硬件更新步长视目标架构而定（例如 Hopper 上通常粗于单周期 `SR_CLOCKLO`）。

AIKET 取两者之长：**热路径只读低开销的 `SR_CLOCKLO`（1 个 GPR）**，而在 **`INIT`（入口）、`EXIT`（出口）以及可选的内联 `SYNC` 站点**背靠背成对采集 `(SR_CLOCKLO, SR_GLOBALTIMER)` 锚点，最后在 CPU 离线解码阶段通过分段线性校准把每条 SM 本地周期无缝投影回 GPU 全局纳秒时间轴！

---

## 19.2 两种 32-bit 回绕算术与 26-bit 单调增量解卷

在 [aiket/timeline/calibration.py](../../aiket/timeline/calibration.py#L47-L53) 中，短短两行位运算构成了全部防回绕算术的基础：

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

而在 Standalone 模式（[aiket/timeline/scan.py](../../aiket/timeline/scan.py#L209)）里，事件槽位里的 `tag` 把 `SR_CLOCKLO` 左移了 6 位，实际保留了低 **26 位**（`MASK26 = (1 << 26) - 1`）。同一个 warp 内的事件按时间单调写入，解码器维护一个 64-bit 单调绝对周期游标 `previous`：
1. 进入 warp 时，先用头部完整的 32-bit `entry_sm_clock` 初始化 `previous = cal.unwrap_sample(entry_sm_clock)`；
2. 每扫到一条普通事件 `word`，用 **26-bit 无符号前向模差**向前推进：
   ```python
   previous += ((word >> SITE_ID_BITS) - previous) & MASK26
   ```
   **精确前提**：仅当「入口时钟到第一条存活记录」以及「任意相邻两条存活记录之间」的间隔都小于一整圈（**`< 2^26` 周期**，1.5 GHz 下约 44.7 ms）时，26-bit 模差才唯一无歧义！注意在 `ring` 环绕模式中，如果早期被覆写掉的前缀跨度本身已经超过 `2^26` 周期，从 `entry_sm_clock` 起步的第一跳就会少算一整圈（`67,108,864` 周期）；
3. 如果中途遇到内联 **`SYNC` 锚点**（自带完整的 32-bit `sync_clock`），解码器会按 32-bit 模差推进 `previous += (sync_clock - previous) & 0xFFFFFFFF`（仅更新后续事件的基准，不会回溯修正此前已经输出的记录；且相邻 `SYNC` 间隔也需 `< 2^32` 周期）。

---

## 19.3 `AnchorCalibrator`：分段线性校准与三级斜率回退

同一个 SM 上，可能运行着几十个 warp，每个 warp 在 `INIT`、`SYNC`、`EXIT` 都会贡献 `(sm_clock, global_ns)` 锚点——合起来就是一条覆盖整个核函数生命周期的密集采样轨迹。

打开 [aiket/timeline/calibration.py](../../aiket/timeline/calibration.py#L61-L193)，`AnchorCalibrator` 按 4 步完成校准建模：

### 第 1 步：去重排序、防偏斜回绕与 32-bit 锚点解卷（`L93-L112`）
按 `(global_ns, sm_clock)` 升序排列该 SM 的全部锚点；丢弃 `delta_gt <= 0` 的重复项，并且当相邻 `globaltimer` 跨度较短（`delta_gt < HALF32 * MIN_NS_PER_CYCLE`）而跨 warp 偏斜导致 `s32_delta(prev_sm, anchor.sm_clock) <= 0` 时一并跳过，防止把微小乱序误判成一整圈 `2^32` 回绕。其余相邻锚点用 `u32_delta(prev_sm, anchor.sm_clock)` 累加成单调递增的绝对周期轴 `unwrapped = [(sm_abs, gt_ns), ...]`（相邻锚点间隔须 `< 2^32` 周期）。同时用 `setdefault` 记录每个原始 32-bit 值**首次出现**的绝对周期 `first_clock` 并排序 `raw_clocks`，为后续二分查找做准备。

### 第 2 步：构造分段斜率、跨度合并与单刻度量化限幅（`L114-L152`）
相邻两个解卷后的锚点 `(sm0, gt0)`、`(sm1, gt1)` 构成一个 `CalibratedSegment`：

$$\text{rate} = \frac{\text{gt}_1 - \text{gt}_0}{\text{sm}_1 - \text{sm}_0} \quad (\text{ns / cycle})$$

为了防止入口/出口紧挨着的 warp 锚点或密集 `32 ns` 刻度因 `SR_GLOBALTIMER` 硬件量化步长扭曲频率估计，AIKET 实施三层机制：
- **物理边界过滤**：`valid_rate(rate): 0.1 <= rate <= 5.0`（对应 **200 MHz ~ 10 GHz** SM 频率）；合法相邻斜率记入 `measured_rates`，越界或零差分的退化段回退使用 `fallback_ns_per_cycle`；
- **长跨度合并与周期加权中位数（`MIN_RATE_SPAN_NS = 1000`）**：对于 `delta_gt >= 1000 ns` 的长段直接独立采样（避免邻近入口/出口头锚点污染主体段）；较短的相邻段则向后累加合并，直到跨度达到 `min_span_ns = min(1000, total_gt_span)`（总跨度不足 `1000 ns` 的短内核合并为整条 SM 全跨度）。所有合法合并跨度 `rate_spans` 用 **`cycle_weighted_median_exact()`**（精确 `Fraction` 按 SM 周期数加权的中位数）算出 `measured_ns_per_cycle`；
- **单刻度量化段一致性限幅（`GLOBALTIMER_TICK_NS = 32`）**：对连续单刻度段块（`delta_gt == 32 ns`、`cycles > 0` 且不快于物理上限 `0.1 ns/cycle`），使用精确 `Fraction` 前缀势能在 $O(n)$ 内校验块内全部连续子窗口均符合 `min(5.0, 1.5 * body_rate)` 与单刻度量化不确定性。校验通过时，仅将斜率慢于 `body_rate` 的段向下替换为 `measured_ns_per_cycle` 并记为 `quantized=True`（清除 `fallback` 标记，计入 `clock_summary.quantized_calibration_segments`）；校验不通过（如连续异常 32 ns 段）或多刻度异常段保留 `fallback=True` 并触发 `fidelity: caution`。

在 `StandaloneScan.__init__()`（[scan.py:154](../../aiket/timeline/scan.py#L154)）里，实现了**三级斜率回退**：
1. 优先用本 SM 自己测得的 `measured_ns_per_cycle` 与分段斜率；
2. 取全部存在有效 `measured_ns_per_cycle` 的 SM 的中位数作为全 Launch 回退斜率 `fallback`：当 `fallback != nominal` 时，所有段均有效（包括无分段的单锚点 SM）的校准器会直接就地更新 `cal.fallback_rate = fallback`，含退化段的 SM 则用 `fallback` 重建校准器；
3. 若整个 Launch 都没有有效实测段，才退回调用方传入的 `sm_clock_mhz`（默认 `DEFAULT_SM_CLOCK_MHZ = 1800.0`）。

> 顺带一提，[aiket/clock_sync.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/clock_sync.py)（调用 `calibration.py:calibrate_decoded_results()`）是另一条独立入口，用于对已解码的官方 IKET JSON 做离线校准：按每个 warp（`locIdx`）优先建独立 `AnchorCalibrator`，缺失时再回退到同 SM 校准器。

### 第 3 步：任意 32-bit 采样解卷（`unwrap_sample`，`L159-L169`）
- 如果调用方给了 `hint_unwrapped_sm`，直接 `hint + s32_delta(hint & MASK32, raw)`；
- 否则在排好序的环形 `raw_clocks` 里做 `bisect_left`，只比对左右两个环形紧邻锚点，挑出 **`abs(s32_delta(c, raw))` 最小**（平手取更早的 `c`）的锚点作基准（注意若总跨度超过一圈 32-bit 且未传 `hint_unwrapped_sm`，`first_clock` 只保留首次出现值，重复 raw clock 会落到更早一圈）。

### 第 4 步：分段线性插值、单调钳制与首尾外推（`unwrapped_to_ns`，`L171-L185`）
- 若 `unwrapped_sm` 落在 `[first.sm_start, last.sm_end)` 内，用 `bisect_right(self.segment_ends, unwrapped_sm)` 在 $O(\log M)$ 时间内定位所属区间 `segment`，线性插值并用 `min(segment.gt_end, ...)` 钳制上界（防止非法锚点对回退到 `fallback_ns_per_cycle` 时越过段末 `gt_end` 破坏跨段单调性）：
  $$\text{ns} = \min\!\Bigl(\text{gt}_{\text{end}},\; \text{gt}_{\text{start}} + \operatorname{round}\!\bigl((\text{sm} - \text{sm}_{\text{start}}) \cdot \text{rate}\bigr)\Bigr)$$
- 若落在首锚点之前，沿 `first` 段的斜率以 `first.gt_start` 为原点外推；落在末锚点及之后（含正好等于 `last.sm_end`），沿 `last` 段的斜率以 **`last.gt_end`** 为原点外推；
- 若全 SM 仅 1 个锚点（无分段），以该锚点为原点按 `fallback_rate` 外推。

---

## 19.4 多卡 / 跨节点时间轴对齐（`align_trace_clocks()`）

单张 GPU 上，`SR_GLOBALTIMER` 是全卡统一的；但到了 **8 卡 NVLink 或多机分布式推理**场景，不同 GPU 各自拥有独立的硬件 `globaltimer` 晶体振荡器，彼此之间存在固定偏置。

[aiket/analysis/decode.py](../../aiket/analysis/decode.py#L190) 的 `align_trace_clocks()` 用注入器在 CPU 侧采到的宿主锚点（`host_launch_*_ns` 与 `host_sync_*_ns`），把多张卡的 trace 统一到同一条时间轴上（通过 `aiket merge --align auto|global_timer|none` 控制）：

| 模式 / 解析结果 | 触发条件 | 偏移量公式与含义 |
| :--- | :--- | :--- |
| **`host_sync`**（`auto` 首选） | 所有 rank 都有正值 `host_sync`，且已计算出的最大括号松弛度 `max_slack <= 50 ms`（当前实现中若全部 `slack` 缺失或为负也会放行，实际使用应保证 `host_launch <= host_sync` 且非空采集） | 通过 `hostname` 集合大小是否为 1 判定同机（用 `CLOCK_MONOTONIC_RAW`）或跨机（用 `CLOCK_REALTIME`，依赖节点间 NTP/PTP 同步）；将每张卡的 GPU 结束时刻 `hi_ns` 锚定到 `host_sync`，再整体平移使最早估计起点归零 |
| **`launch_start`**（`auto` 安全回退） | 缺少有效 `host_sync`，或 `max_slack > 50 ms`（`50 ms` 为策略阈值，避免松弛括号引入大误差） | 各 rank 分别减掉各自的 `lo_ns`，把所有卡的启动起点对齐到 `0 ns` 便于并排对比阶段耗时 |
| **`global_timer`** | 用户显式指定 `--align global_timer` | 所有 rank 统一减去全局最小 `lo_ns`（仅适用于已硬件同步 `globaltimer` 的系统） |
| **`none`** | 用户显式指定 `--align none` | 偏移量全为 `0`，原样保留设备原始纳秒值 |

同时 `combined_phase_statistics()`（[decode.py:299](../../aiket/analysis/decode.py#L299)）仅在包含该阶段的 rank 上汇总，且当最小 rank 中位数 `> 0` 时计算保留 3 位小数的跨卡慢节点比 **`straggler_ratio = round(max(rank_median_ns) / min(rank_median_ns), 3)`**，一眼揪出拖慢整场 AllReduce / MoE Dispatch 的木桶 GPU！

---

## 19.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

构造一组极具代表性的极端测试数据：
1. **SM 锚点同时跨越 32-bit 回绕 + 中途 DVFS 降频（2.0 GHz → 1.0 GHz）**：
   - 锚点 0：`sm = 0xFFFF_FC00`, `gt = 10_000 ns`；
   - 锚点 1：`sm = 0x0000_03D0`（与锚点 0 跨越 `2^32` 边界，前进 `2000` 周期），`gt = 11_000 ns`（即 **`0.5 ns/cyc` = 2.0 GHz**）；
   - 锚点 2：`sm = 0x0000_0BA0`（再前进 `2000` 周期），`gt = 13_000 ns`（降频到 **`1.0 ns/cyc` = 1.0 GHz**）；
   我们分别校准第一段中点 `0xFFFF_FFE8`（回绕前）、第二段中点 `0x0000_07B8`（回绕后），以及横跨回绕的区间 `[0xFFFF_FFE8, 0x0000_07B8]`，观察 `AnchorCalibrator` 如何分段还原；
2. **多卡 `align_trace_clocks()`**：对比紧括号（最大 `slack = 8 µs` → 选中 `host_sync`）与宽括号（`slack ≈ 89 ms > 50 ms` → 自动回退 `launch_start`）两种情况。

```python
from aiket.calibration import AnchorCalibrator, ClockAnchor
from aiket.decode import align_trace_clocks

anchors = [
    ClockAnchor(sm_clock=0xFFFF_FC00, global_ns=10_000),
    ClockAnchor(sm_clock=0x0000_03D0, global_ns=11_000),  # +2000 cyc, +1000 ns -> 0.5 ns/cyc (2.0 GHz)
    ClockAnchor(sm_clock=0x0000_0BA0, global_ns=13_000),  # +2000 cyc, +2000 ns -> 1.0 ns/cyc (1.0 GHz)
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
    fake_rank(1, 9000, 14000, 1_002_000, 1_015_000), # slack = 8 us, 晚结束 5 us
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

看 `tight` 那一行：虽然 Rank 1 的 GPU 硬件 `globaltimer` 偏置了 `8000 ns`，但按宿主 `CLOCK_MONOTONIC_RAW` 同步出口估计，Rank 1 晚结束 `5000 ns` 且自身多跑了 `1000 ns`（`5000 ns` vs `4000 ns`），因此 `host_sync` 估出 Rank 1 的相对起点为 **`4000 ns`**；而当 `max_slack` 超过 `50 ms` 策略阈值（`≈ 89 ms`）时，`auto` 自动回退到 `launch_start`！

---

## 小结与下一章

本章把 AIKET 从每 SM 本地 26/32-bit 周期数到单卡统一纳秒、再到多卡分布式时间轴的数学校准体系完整拆解了一遍。

现在我们能精准算出每一条事件的绝对纳秒时间戳了——最后一步，如何把几十万条 warp 事件在几百毫秒内从原始二进制 `trace.bin` 零拷贝解码、配对区间、统计分位数，并以**零第三方依赖**直接流式编码成 Perfetto 原生二进制 `.pftrace` 文件？下一章 [20 紧凑二进制存储、零依赖 Protobuf `.pftrace` 渲染与多卡合并](20-compact-binary-pftrace-and-merge.zh.md) 将揭晓答案。
