# 13 实战案例拆解：读懂 FA3 / FlashMLA / KDA Trace

> 语言：**中文** | [English](13-reading-production-traces.md) | [目录首页](README.zh.md)
>
> **本章目标**：学会像性能专家一样「看图说话」——结合仓库中 4 个真实生产 LLM 内核的实测时间线（H100 上的 FlashAttention-3、FlashMLA Dense、FlashMLA Sparse FP8，以及 SM120 上的 Kimi KDA Triton），掌握定位流水线错峰、生产者瓶颈、跨波次尾延迟，以及排查 `unmatched` / `overflow` 的实战方法。
> **对应资源**：[docs/images/](../images/)、[GETTING_STARTED.md](../../GETTING_STARTED.md)

---

## 13.1 读懂一张 AIKET Warp 时间线的四个抓手

拿到一张多 warp 时间线（或在 Perfetto UI 打开 `trace.pftrace`）时，不要一上来就迷失在密密麻麻的色块里。养成从宏观到微观的 **四步读图法**：

1. **先看最外层总跨度与灰色底条（Warp Lifetime）**：哪几个 warp 活着、哪几个 warp 早早退出、总耗时与 `Stock U` 的偏差有多大。
2. **再看不同 Warpgroup（水平分割线上下）的忙闲比例**：有没有某个班组被色块填满（100% 饱和），而另一个班组大片留灰（说明正在等屏障/等数据）？
3. **放大 3–5 个稳态迭代**：把相邻两个班组的颜色对齐看——Tensor Core 阶段（青色/蓝色）有没有和 ALU/SFU 阶段（紫色 `max`、橙色 `exp`）真正错峰重叠？
4. **最后看首尾（冷启动与 `final_rescale` 收尾）**：第 0 轮有没有明显拉长（冷缓存未命中），epilogue 写回占了多大比例？

下面我们用这四步，逐一拆解仓库里的真实生产内核案例。

---

## 13.2 案例一：H100 FlashAttention-3 Forward（`H=64, D=128`, Causal BF16）

这是 Llama-3 70B / Qwen-72B prefill 的典型形状（`B=1, S=4096, H=64, D=128`，2,048 个动态 causal Q-tile 铺满 H100 全部 132 个 SM，每 CTA 12 个 warp = 1,584 个活跃 warp）。AIKET 以 **`GPR 168 → 168 (+0)`、`Unmatched = 0`、`max_abs_diff = 0.0`** 录下了全部 6 个阶段（总耗时 `417.2 µs` vs. Stock `U` `393.8 µs`，仅 `+5.9%`）：

![H100 FlashAttention-3 Forward 全 12 Warp 时间线](../images/trace_fa3_fwd_h100.png)

用四步读图法立刻能看到三个教科书级微架构现象：

1. **生产者班组（`WG0 W0–W3`）的真实形态**：`W1–W3` 在 `USETMAXREG.DEALLOC 24` 释放寄存器后立刻提前退出（所以 `W1–W3` 几乎是空白），只留下 **`W0` 一个 warp 专职发异步 TMA K/V 加载**（灰蓝色块，中位数 `1327 ns`）。
2. **16 个动态 Causal Q-Tile 的长短变化**：全图上能清晰数出 16 条玫红色竖带（`final_rescale`，中位数 `938 ns`），每条竖带代表一个 Q-tile 完成 `1/L` 归一化与 TMA-O 写回；因为是 causal mask，不同 Q-tile 的 KV 块数从少到多动态调度，长度各不相同。
3. **2-WG Ping-Pong 完美错峰（看底部放大图 `180..189 µs`）**：当 `WG1`（`W4–W7`）正在做 `softmax_max`（紫色 `199 ns`）+ `softmax_exp`（橙色 `116 ns`）+ `pv_wait_rescale`（蓝色 `491 ns`）时，`WG2`（`W8–W11`）恰好正在 Tensor Core 上执行 `qk_pv_wgmma`（青色 `566 ns`）；下一拍两者精准互换角色。同时在 `186 µs` 处，Tile #5 刚做完 `final_rescale`，`W0` 立刻开始为 Tile #6 预取 TMA K/V。

---

## 13.3 案例二：H100 FlashMLA Dense Decode（`B=32, Q=1, H=128, KV=8192`）

DeepSeek-V3/R1 解码服务典型 batch（4,096 个 64-token KV 块打满 132 个 H100 SM，每 CTA 8 个 warp = `WG0 W0–W3` + `WG1 W4–W7`）。AIKET 以 **`GPR 240 → 240 (+0)`、`+4.7%` 开销（`130.3 µs` vs. `124.5 µs`）、`Unmatched = 0`** 捕获了 128,000 个细粒度区间：

![H100 FlashMLA Dense 全 8 Warp 时间线](../images/trace_flashmla_dense_h100.png)

从底部放大图（`111.5..125.8 µs`，最后 3 轮 KV 迭代 + epilogue）可以看到：
- **双 WG 紧密协作的稳态节拍**：每个 CTA 跑 31 轮 KV 块（每轮 `~3.6 µs`），`WG0` 与 `WG1` 各自执行 `QK WGMMA`（`1.82 / 2.04 µs`）→ `softmax_max`（`233 / 230 ns`）→ `softmax_exp`（`205 / 293 ns`）→ `PV WGMMA`（`1.07 / 0.71 µs`），并且 `WG1` 的 `softmax_exp` 与 `WG0` 的 `PV WGMMA` 精准重叠。
- **Split-KV Epilogue 差异**：最后 `122.1 µs` 进入 `final_rescale`（玫红色），`WG1` 在 `862 ns` 完成寄存器归一化，而 `WG0 W0–W1` 额外承担了 split-KV 部分结果与 LSE 写回，持续 `3.23 µs`。

---

## 13.4 案例三：H100 FlashMLA Sparse FP8（`B=16, Q=1, S=32768, top-k=2048`）

DeepSeek-V3.2 Cluster `2×1` 稀疏 FP8 解码内核（132 个 SM × 12 warp = 1,584 warps，`GPR 168 → 168 (+0)`，`+2.9%` 开销 `35.3 µs` vs. `34.3 µs`，`Unmatched = 0`）：

![H100 FlashMLA Sparse FP8 全 12 Warp 时间线](../images/trace_flashmla_sparse_h100.png)

这张图是**「一眼定位结构性瓶颈」**的最佳教材：
- **`WG2`（`W8–W11`）完全打满**：灰蓝色的 `wg2_prepare_kv`（FP8 稀疏索引 gather + 反量化）背靠背连着跑，每块耗时 `2.56 µs`（占满整轮节拍）。
- **`WG0`（`W0–W3`）和 `WG1`（`W4–W7`）大片留灰**：`WG0` 整套计算（`QK 709 ns` + `max 175 ns` + `exp 289 ns` + `PV 275 ns`）加起来只要 `1.45 µs`，每轮被迫在 `bar_k_local_ready` 上干等 **`~1.1 µs`**；`WG1` 只跑 `511 ns` 的 `peer_pv`，**约 79% 的时间处于空等**。
- **优化结论直接落地**：在这个 workload 下，继续微调 `WG0` 的 softmax 或 `WG1` 的 PV 对端到端延迟几乎没有帮助，唯一能撬动吞吐的是压缩 `WG2` 的 FP8 访存与反量化路径（以及收尾 `3.31 µs` 的 split-KV `final_rescale`）。

---

## 13.5 案例四：SM120 Kimi KDA Triton Decode（255 GPR 零源码修改）

这个案例证明 AIKET 同样能一行源码不改直接切进 **255 GPR 硬件极限的 Triton 内核**（`B=64, H=8, HV=8, K=128, V=128`，2,048 个 warp 跑在 RTX PRO 6000D 的 156 个 SM 上，16,384 条事件、`0` unmatched）：

![SM120 Kimi KDA Triton 时间线](../images/trace_kda_triton_sm120.png)

这张图揭示了两个宏观+微观问题：
- **2-Wave 驻留（Wave 0 → Wave 1）**：每个 SM 驻留 8 个 CTA，分两波调度，两波之间有约 `0.4 µs` 的启动切换间隔。
- **严重的 HBM 读长尾**：`state_load`（青色）中位数 `3.54 µs`，但在 `SM17 S0` 上长尾飙到 **`9.36 µs`**（几乎是中位数的 2.7 倍），直接拖慢整波结束时间；相比之下写回 `state_store`（浅蓝）命中 L2 缓冲，仅 `622 ns`。

---

## 13.6 实战排障速查：遇到异常指标怎么办？

| 现象 | 常见根因 | 排查与修复步骤 |
| :--- | :--- | :--- |
| **`Unmatched > 0`** | 起止点跨过了条件分支（例如 `start` 在 `if (cond)` 外、`end` 在 `if (cond)` 内），或环绕缓冲截断了某对区间 | 1. 跑 `aiket trace --dry-run` 检查起止 PC 所在的基本块与 `@OCC` 区域；<br>2. 把 `start` 和 `end` 放到同一分支内部或同一汇聚点之后；<br>3. 若开了 `--overflow-mode ring`，环绕边界截断的那 1 对属于正常现象 |
| **`Overflow warps > 0`** | 默认 `--overflow-mode stop` 下单 warp 事件数超过了 `--capacity` | 估算单 warp 最大事件数 `2 × 迭代次数 + mark 数 + 2 × sync 数`，调大 `--capacity`（如 `512` / `4096`）；或对超长未知迭代循环改用 `--overflow-mode ring` |
| **某阶段耗时明显偏短或为 0** | 编译器把循环体代码提到了行号之前，或该行拆成了多个 `@OCC` 区域，你选中了只含地址计算的 `@1` | 看 `--dry-run` 输出的 `At PC` 与 `Prev` SASS 汇编，确认起止 PC 真正包裹了 `HGMMA` / `MUFU.EX2` / `UTMALDG` 等核心计算指令，用 `@OCC` 切到正确区域 |
| **大内核 `aiket export` 导出 `.pftrace` 太大** | 132 SM × 全量 200 万事件全部展开后浏览器拖动卡顿 | 先看 `summary.json` 里的 `cta_summary.median_cta`，再用 `aiket export out_dir -o cta.pftrace --cta X,Y,Z` 只导出代表 CTA（几十毫秒、百 KB 级，在 Perfetto UI 丝滑缩放） |

---

## 小结与下一章

通过 4 个真实生产内核案例，你已经掌握了如何把时间线里的色块与空白直接翻译成可执行的优化结论。

更进一步：既然 AIKET 的 `summary.json` 只有 3 KB、结构完全确定，而且 `aiket.load_trace(cta=...)` 能在十几毫秒内拉出任意 CTA 的精确区间，我们能不能把这套「定位瓶颈 → 提出改动 → 自动验证」的流程交给 Coding Agent 跑成自动化闭环？下一章 [14 配合 Coding Agent 做自动化内核优化闭环](14-agent-optimization-loop.zh.md) 将完整拆解这套工作流与工程铁律。
