# 22 实战案例拆解：像专家一样读懂 FA3 / FlashMLA / KDA 生产 Trace

> 语言：**中文**（英文版待全书定稿后同步） | [目录首页](README.zh.md)
>
> **本章目标**：学会像 GPU 性能专家一样「看图说话」——结合仓库中 4 个真实生产 LLM 内核的实测时间线（H100 上的 FlashAttention-3、FlashMLA Dense、FlashMLA Sparse FP8，以及 SM120 上的 Kimi KDA Triton），掌握定位流水线错峰、生产者瓶颈、跨波次 HBM 读长尾、以及排查 `unmatched` / `overflow` 的完整实战方法，并用 Python 脚本自动量化空等气泡。
>
> **对应资源**：[docs/images/](../images/)、[aiket/decode.py](../../aiket/decode.py)、[aiket/show.py](../../aiket/show.py)

---

## 22.1 读懂一张 AIKET Warp 时间线的「四步读图法」

拿到一张多 warp 时间线（或在 Perfetto UI 打开 `trace.pftrace`）时，不要一上来就迷失在密密麻麻的色块里。养成从宏观到微观的 **四步读图法**：

1. **先看最外层总跨度与灰色底条（`warp_lifetime`）**：哪几个 warp 活着、哪几个 warp 早早退出、整条波形总跨度与无插桩 `Stock U` 的偏差有多大（核实观测扰动在可控范围内）；
2. **再看不同 Warpgroup（水平分割线上下）的忙闲比例**：有没有某个班组被色块填满（100% 饱和），而另一个班组大片留灰（说明正在等屏障或等数据）？**全满的那个班组才是决定端到端吞吐的关键路径！**
3. **放大 3–5 个稳态迭代**：把相邻两个班组的颜色垂直对齐——Tensor Core 阶段（青色/蓝色）有没有和 ALU/SFU 阶段（紫色 `max`、橙色 `exp`）真正错峰重叠？每一拍的节拍周期由谁卡住？
4. **最后看首尾与跨 SM 分布**：第 0 轮有没有冷缓存拉长，epilogue `final_rescale` 写回占了多少比例，不同 SM 之间是否存在长尾波次（Wave 0 → Wave 1 切换间隙或个别 SM HBM 读抖动）？

下面我们用这四步，逐一拆解仓库里的 4 个真实生产 LLM 内核案例。

---

## 22.2 案例一：H100 FlashAttention-3 Forward（`H=64, D=128`, Causal BF16）

这是 Llama-3 70B / Qwen-72B prefill 的典型形状（`B=1, S=4096, H=64, D=128`，2,048 个动态 causal Q-tile 铺满 H100 全部 132 个 SM，每 CTA 12 个 warp = 1,584 个活跃 warp）。AIKET 以 **`GPR 168 → 168 (+0)`、`Unmatched = 0`、`max_abs_diff = 0.0`** 录下了全部 6 个阶段（总耗时 `417.2 µs` vs. Stock `U` `393.8 µs`，仅 `+5.9%`）：

![H100 FlashAttention-3 Forward 全 12 Warp 时间线](../images/trace_fa3_fwd_h100.png)

用四步读图法立刻能看到三个教科书级微架构现象：

1. **生产者班组（`WG0 W0–W3`）的真实形态**：`W1–W3` 在执行第 12 章讲过的 `USETMAXREG.DEALLOC 24` 释放寄存器后立刻提前退出（因此 `W1–W3` 几乎空白），只留下 **`W0` 单个 warp 专职发异步 TMA K/V 加载**（灰蓝色块，中位数 `1,327 ns`）；
2. **16 个动态 Causal Q-Tile 的长短变化**：全图能清晰数出 16 条玫红色竖带（`final_rescale`，中位数 `938 ns`），每条竖带代表一个 Q-tile 完成 `1/L` 归一化与 TMA-O 写回；因为是 causal mask，不同 Q-tile 的 KV 块数随位置动态变化，持续长度差异显著；
3. **2-WG Ping-Pong 完美错峰（看底部放大图 `180..189 µs`）**：当 `WG1`（`W4–W7`）正在做 `softmax_max`（紫色 `199 ns`）+ `softmax_exp`（橙色 `116 ns`）+ `pv_wait_rescale`（蓝色 `491 ns`）时，`WG2`（`W8–W11`）恰好正在 Tensor Core 上执行 `qk_pv_wgmma`（青色 `566 ns`）；下一拍两者精准互换角色。同时在 `186 µs` 处，Tile #5 刚做完 `final_rescale`，`W0` 立刻无缝开始为 Tile #6 预取 TMA K/V。

---

## 22.3 案例二：H100 FlashMLA Dense Decode（`B=32, Q=1, H=128, KV=8192`）

DeepSeek-V3/R1 解码服务典型 batch（4,096 个 64-token KV 块打满 132 个 H100 SM，每 CTA 8 个 warp = `WG0 W0–W3` + `WG1 W4–W7`）。AIKET 以 **`GPR 240 → 240 (+0)`、`+4.7%` 开销（`130.3 µs` vs. `124.5 µs`）、`Unmatched = 0`** 捕获了 128,000 个细粒度区间：

![H100 FlashMLA Dense 全 8 Warp 时间线](../images/trace_flashmla_dense_h100.png)

从底部放大图（`111.5..125.8 µs`，最后 3 轮 KV 迭代 + epilogue）可以看到：
- **双 WG 紧密协作的稳态节拍**：每个 CTA 跑 31 轮 KV 块（每轮 `~3.6 µs`），`WG0` 与 `WG1` 各自执行 `QK WGMMA`（`1.82 / 2.04 µs`）→ `softmax_max`（`233 / 230 ns`）→ `softmax_exp`（`205 / 293 ns`）→ `PV WGMMA`（`1.07 / 0.71 µs`），并且 `WG1` 的 `softmax_exp` 与 `WG0` 的 `PV WGMMA` 精准重叠；
- **Split-KV Epilogue 角色分化**：最后 `122.1 µs` 进入 `final_rescale`（玫红色），`WG1` 在 `862 ns` 完成寄存器归一化，而 `WG0 W0–W1` 额外承担了 split-KV 部分结果与 LSE 写回，持续 `3.23 µs`。

---

## 22.4 案例三：H100 FlashMLA Sparse FP8（`B=16, Q=1, S=32768, top-k=2048`）

DeepSeek-V3.2 Cluster `2×1` 稀疏 FP8 解码内核（132 个 SM × 12 warp = 1,584 warps，`GPR 168 → 168 (+0)`，`+2.9%` 开销 `35.3 µs` vs. `34.3 µs`，`Unmatched = 0`）：

![H100 FlashMLA Sparse FP8 全 12 Warp 时间线](../images/trace_flashmla_sparse_h100.png)

这张图是**「一眼定位结构性瓶颈」**的最佳教材：
- **`WG2`（`W8–W11`）完全打满**：灰蓝色的 `wg2_prepare_kv`（FP8 稀疏索引 gather + 反量化）背靠背连着跑，每块耗时 `2.56 µs`（占满整轮节拍）；
- **`WG0`（`W0–W3`）和 `WG1`（`W4–W7`）大片留灰**：`WG0` 整套计算（`QK 709 ns` + `max 175 ns` + `exp 289 ns` + `PV 275 ns`）加起来只要 `1.45 µs`，每轮被迫在 `bar_k_local_ready` 上干等 **`~1.1 µs`**；`WG1` 只跑 `511 ns` 的 `peer_pv`，**约 79% 的时间处于空等**；
- **优化结论直接落地**：在这个 workload 下，继续微调 `WG0` 的 softmax 或 `WG1` 的 PV 对端到端延迟几乎没有帮助，唯一能撬动吞吐的是压缩 `WG2` 的 FP8 访存与反量化路径（以及收尾 `3.31 µs` 的 split-KV `final_rescale`）。

---

## 22.5 案例四：SM120 Kimi KDA Triton Decode（255 GPR 零源码修改）

这个案例证明 AIKET 同样能一行源码不改直接切进 **255 GPR 硬件极限的 Triton 内核**（`B=64, H=8, HV=8, K=128, V=128`，2,048 个 warp 跑在 RTX PRO 6000D 的 156 个 SM 上，16,384 条事件、`0` unmatched）：

![SM120 Kimi KDA Triton 时间线](../images/trace_kda_triton_sm120.png)

这张图揭示了两个宏观 + 微观问题：
- **2-Wave 驻留（Wave 0 → Wave 1）**：每个 SM 驻留 8 个 CTA，分两波调度，两波之间有约 `0.4 µs` 的启动切换间隔；
- **严重的 HBM 读长尾**：`state_load`（青色）中位数 `3.54 µs`，但在 `SM17 S0` 上长尾飙到 **`9.36 µs`**（几乎是中位数的 2.7 倍），直接拖慢整波结束时间；相比之下写回 `state_store`（浅蓝）命中 L2 缓冲，仅 `622 ns`。

---

## 22.6 实战排障速查：遇到异常指标怎么办？

| 现象 | 常见根因 | 排查与修复步骤 |
| :--- | :--- | :--- |
| **`Unmatched > 0`** | 起止点跨过了条件分支（例如 `start` 在 `if (cond)` 外、`end` 在 `if (cond)` 内），或环绕缓冲截断了某对区间 | 1. 跑 `aiket trace --dry-run` 检查起止 PC 所在的基本块与 `@OCC` 区域；<br>2. 把 `start` 和 `end` 放到同一分支内部或同一汇聚点之后；<br>3. 若开了 `--overflow-mode ring`，环绕边界截断的那 1 对属于正常现象 |
| **`Overflow warps > 0`** | 默认 `--overflow-mode stop` 下单 warp 事件数超过了 `--capacity` | 估算单 warp 最大事件数 `2 × 迭代次数 + mark 数 + 2 × sync 数`，调大 `--capacity`（如 `512` / `4096`）；或对超长未知迭代循环改用 `--overflow-mode ring` |
| **某阶段耗时明显偏短或为 0** | 编译器把循环体代码提到了行号之前，或该行拆成了多个 `@OCC` 区域，你选中了只含地址计算的 `@1` | 看 `--dry-run` 输出的 `At PC` 与 `Prev` SASS 汇编，确认起止 PC 真正包裹了 `HGMMA` / `MUFU.EX2` / `UTMALDG` 等核心计算指令，用 `@OCC` 切到正确区域 |
| **导出 `.pftrace` 文件过大拖动卡顿** | 132 SM × 全量数百万事件全部展开后浏览器压力大 | 先看 `summary.json` 里的 `cta_summary.median_cta`，再用 `aiket pftrace out_dir -o cta.pftrace --cta X,Y,Z` 只导出代表 CTA（几十毫秒、几十 KB 级，Perfetto UI 丝滑缩放） |

---

## 22.7 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用 Python 写一段极短的「生产者-消费者空等气泡自动诊断脚本」：构造一个复现案例三（FlashMLA Sparse）结构的微型二进制 `trace.bin`（`W0` 消费者每轮干 `1,400 ns` 却要等 `1,100 ns` 气泡，`W1` 生产者连续跑 `2,500 ns` 无空等），调用 `StandaloneScan` 与 `collect_trace(detailed=True)` 自动计算每个 warp 的**有效工作占比（Busy %）与轮间气泡中位数**：

```python
from aiket.decode import HEADER, RECORD, StandaloneScan, collect_trace

def tag(clk: int, site_id: int) -> int:
    return ((clk << 6) & 0xFFFFFFFF) | site_id

cap = 8
slab = HEADER.size + cap * RECORD.size
buf = bytearray(2 * slab)  # 1 CTA × 2 warps: W0=consumer, W1=producer (1000 MHz -> 1 cyc = 1 ns)

# W0 (consumer): 3 轮计算，每轮仅占 1400 ns，中间留出 1100 ns 空等气泡！
HEADER.pack_into(buf, 0, 1000, 1000, 0, 8600, 8600, 0)
w0_events = [(1100, 1), (2500, 2), (3600, 1), (5000, 2), (6100, 1), (7500, 2)]
for i, (t, sid) in enumerate(w0_events):
    RECORD.pack_into(buf, HEADER.size + i * RECORD.size, tag(t, sid), i // 2)

# W1 (producer): 3 轮连续干活，每轮 2500 ns，几乎 0 气泡！
HEADER.pack_into(buf, slab, 1000, 1000, 0, 8600, 8600, 0)
w1_events = [(1050, 3), (3550, 4), (3580, 3), (6080, 4), (6110, 3), (8580, 4)]
for i, (t, sid) in enumerate(w1_events):
    RECORD.pack_into(buf, slab + HEADER.size + i * RECORD.size, tag(t, sid), i // 2)

report = {
    "kernel": "producer_consumer_diag",
    "warp_header_bytes": 32, "warp_record_bytes": 8,
    "capacity_per_warp": cap, "warp_slab_bytes": slab, "overflow_mode": "stop",
    "sites": [
        {"site_id": 1, "name": "consumer_compute", "phase": "start"},
        {"site_id": 2, "name": "consumer_compute", "phase": "end"},
        {"site_id": 3, "name": "producer_prepare", "phase": "start"},
        {"site_id": 4, "name": "producer_prepare", "phase": "end"},
    ],
}

scan = StandaloneScan(bytes(buf), report, grid=(1, 1, 1), block=(64, 1, 1))
detailed = collect_trace(scan, detailed=True)

for w in (0, 1):
    life = next(x for x in detailed["warp_lifetimes"] if x["warp_in_cta"] == w)["duration_ns"]
    rs = [r for r in detailed["ranges"] if r["warp_in_cta"] == w]
    busy = sum(r["duration_ns"] for r in rs)
    gaps = [b["start_ns"] - a["end_ns"] for a, b in zip(rs, rs[1:])]
    print(f"W{w} ({rs[0]['name']:16s}) | busy={busy:4d}/{life} ns ({100*busy/life:5.1f}%) | inter-iter gaps={gaps} ns")
```

预期输出：

```text
W0 (consumer_compute) | busy=4200/7600 ns ( 55.3%) | inter-iter gaps=[1100, 1100] ns
W1 (producer_prepare) | busy=7470/7600 ns ( 98.3%) | inter-iter gaps=[30, 30] ns
```

仅仅 10 行分析代码，不需要肉眼翻百万条日志，就已经用无可辩驳的数字证明：`W1` 生产者 `98.3%` 饱和是真正瓶颈，而 `W0` 消费者每轮白白卡住 `1,100 ns`！

---

## 小结与下一章

通过 4 个真实生产 LLM 内核案例和这段 10 行气泡诊断脚本，你已经看到 AIKET 输出的结构化数据有多适合程序自动消费。

全书最后一章 [23 Code-as-Policy：配合 Coding Agent 做自动化内核优化与规则沉淀闭环](23-agent-optimization-loop.zh.md) 将完整拆解如何把这套能力接进 Codex / Claude Code 等 Coding Agent，既能自动化调优业务算子，又能按 `AGENTS.md` 与 `SKILL.md` 的工程纪律持续进化 AIKET 自身！
