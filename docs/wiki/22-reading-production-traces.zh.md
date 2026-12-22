# 22 实战案例拆解：像专家一样读懂 FA3 / FlashMLA / KDA 生产 Trace

> 语言：**中文** | [English](22-reading-production-traces.md) | [目录首页](README.zh.md)
>
> **本章目标**：学会像 GPU 性能专家一样「看图说话」——结合仓库中 4 个真实生产 LLM 内核的实测时间线（H100 上的 FlashAttention-3、FlashMLA Dense、FlashMLA Sparse FP8，以及 SM120 上的 Kimi KDA Triton），掌握定位流水线错峰、生产者瓶颈、跨波次 HBM 读长尾、用「静态指令核对 + 硬件理论周期下界」验证选点准确性、以及排查 `unmatched` / `overflow` 的完整实战方法，并用 Python 脚本自动量化空等气泡。
>
> **对应资源**：[docs/images/](../images/)、[aiket/placement/lines.py](../../aiket/placement/lines.py)、[aiket/analysis/decode.py](../../aiket/analysis/decode.py)、[aiket/views/show.py](../../aiket/views/show.py)

---

## 22.1 读懂一张 AIKET Warp 时间线的「四步读图法」

拿到一张多 warp 时间线（或在 Perfetto UI 打开 `trace.pftrace`）时，不要一上来就迷失在密密麻麻的色块里。养成从宏观到微观的 **四步读图法**：

1. **先看最外层总跨度与灰色底条（`warp_lifetime`）**：`warp_lifetime` 来自入口/出口锚点，用来观察哪几个 warp 活跃或提前退出；注意核实观测扰动时应使用**同口径的整次 kernel 计时**对比无插桩 `Stock U`（不要把单个代表 CTA 的生命周期直接拿去和整次 launch 耗时作比）；
2. **再看不同 Warpgroup（水平分割线上下）的已标记区间覆盖比例**：色块反映的是**已标记观测区间**，灰色空隙既可能是等屏障/空闲，也可能包含未插桩的计算或同步。如果某个班组的标记区间几乎连续铺满、而依赖它的下游班组大片留灰，往往构成**首要瓶颈假设**（最终归因仍需结合源码依赖与同口径 A/B 改动验证）；
3. **放大 3–5 个稳态迭代**：把相邻两个班组的颜色垂直对齐——Tensor Core 阶段（青色/蓝色）有没有和 ALU/SFU 阶段（紫色 `max`、橙色 `exp`）真正错峰重叠？每一拍的节拍周期由谁主导？
4. **最后看首尾与跨 SM 分布**：第 0 轮有没有冷缓存拉长，epilogue `final_rescale` 写回占了多少比例，不同 SM 之间是否存在局部波次交接间隔或个别 SM 的长尾抖动？

下面我们用这四步，逐一拆解仓库里的 4 个真实生产 LLM 内核案例（以下实测数字对应 [docs/images/](../images/) 截图与 [GETTING_STARTED.md](../../GETTING_STARTED.md) 留档摘要）。

---

## 22.2 案例一：H100 FlashAttention-3 Forward（`H=64, D=128`, Causal BF16）

这是 Llama-3 70B / Qwen-72B prefill 的典型形状（`B=1, S=4096, H=64, D=128`，2,048 个动态 causal Q-tile 铺满 H100 全部 132 个 SM，每 CTA 12 个 warp = 1,584 个活跃 warp）。AIKET 以 **`GPR 168 → 168 (+0)`、`Unmatched = 0`、`max_abs_diff = 0.0`** 录下了与 Official IKET 严格对齐的 5 个阶段共 **`809,984`** 个动态区间（5 轮热身 GPU 跨度中位数 `409.2 µs` vs. Stock `U` 前后夹心 CUPTI 中位数 `393.5 µs`，`+4.0%`；同批 Official IKET 为 `432.0 µs`，`+9.8%`；有效 SM 频率 `1678.6 MHz`，各阶段周期中位数与纳秒中位数的内部一致性偏差均 `≤ 0.13%`）：

![H100 FlashAttention-3 Forward 全 12 Warp 时间线](../images/trace_fa3_fwd_h100.png)

用四步读图法立刻能看到三个教科书级微架构现象：

1. **生产者班组（`WG0 W0–W3`）的真实形态**：`W1–W3` 在执行第 12 章讲过的 `USETMAXREG.DEALLOC 24` 释放寄存器后立刻提前退出（因此 `W1–W3` 几乎空白），只留下 **`W0` 单个 warp 专职发异步 TMA K/V 加载**（灰蓝色块，中位数 `1,295 ns` / `2,174 cyc`，须落在 3 个 Lane-0 专属展开块内以避开 `W0` 子 warp 分叉）；
2. **动态 Causal Q-Tile 的长短变化**：代表 CTA `#59`（`SM29`）清晰可见 16 条玫红色竖带（`final_rescale`，全采集 p50 `850 ns` / `1,428 cyc`），每条竖带代表一个 Q-tile 完成 `1/L` 归一化与 TMA-O 写回；因为是 causal mask，不同 Q-tile 的 KV 块数随位置动态变化，持续长度差异显著；
3. **2-WG Ping-Pong 完美错峰与 `MUFU.EX2` 跨屏障流水（看底部放大图 `176.2..186.0 µs`）**：在干净 `U.cubin` 中，`nvcc` 将稳态循环的 `66` 条 `MUFU.EX2` 跨 `WARPGROUP.DEPBAR.LE` 软流水拆分（`13` 条落在 `softmax_online`，橙色 `309 ns` / `518 cyc ≥ 104` 下界；`53` 条落在 `pv_wait_rescale`，蓝色 `488 ns` / `819 cyc ≥ 424` 下界）。当 `WG1`（`W4–W7`）执行这两段 softmax/rescale 时，`WG2`（`W8–W11`）恰好在 Tensor Core 上执行 `qk_pv_wgmma`（青色 `530 ns` / `889 cyc`），下一拍精准互换角色；在 Tile #5 的粉色 `final_rescale` 于约 `181.7 µs` 结束后，约 `182.6 µs` 处 `W0` 开启下一轮 Tile #6 的 TMA K/V 预取。

---

## 22.3 案例二：H100 FlashMLA Dense Decode（`B=32, Q=1, H=128, KV=8192`）

DeepSeek-V3/R1 解码服务典型 batch（4,096 个 64-token KV 块打满 132 个 H100 SM，每 CTA 8 个 warp = `WG0 W0–W3` + `WG1 W4–W7`）。AIKET 以 **`GPR 240 → 240 (+0)`、`+3.5%`（`128.5 µs` GPU 跨度 vs. `124.1 µs` Stock `U` CUPTI）、`Unmatched = 0`、`Effective SM clock = 1756.1 MHz`** 捕获了 128,000 个细粒度区间：

![H100 FlashMLA Dense 全 8 Warp 时间线](../images/trace_flashmla_dense_h100.png)

从底部代表 CTA `(1,0,54)` 放大图（`110.5..124.7 µs`，最后 3 轮 KV 迭代 + epilogue）可以看到：
- **双 WG 紧密协作的稳态节拍**：该代表 CTA 跑 31 轮 KV 块（每轮 `~3.6 µs`），`WG0` 与 `WG1` 各自执行 `QK WGMMA`（`1.84 / 2.14 µs`）→ `softmax_max`（`185 / 247 ns`）→ `softmax_exp`（`193 / 236 ns`，`339 / 416 cyc`，均通过 `34 × 8 = 272 cyc` 的 H100 SFU 下界）→ `PV WGMMA`（蓝色，`395 / 647 ns`），并且 `WG1` 的 `softmax_exp` 与 `WG0` 的 `PV WGMMA` 及屏障同步精准重叠；
- **Split-KV Epilogue 角色分化**：最后 `120.6 µs` 进入 `final_rescale`（玫红色，全采集汇总 p50 为 `1,351 ns`），图示代表 CTA 中 `WG1` 约 `0.98 µs` 完成寄存器归一化，而 `WG0 W0–W1` 额外承担 split-KV 部分结果与 LSE 写回，持续约 `3.76 µs`。

---

## 22.4 案例三：H100 FlashMLA Sparse FP8（`B=16, Q=1, S=32768, top-k=2048`）

DeepSeek-V3.2 Cluster `2×1` 稀疏 FP8 解码内核（132 个 SM × 12 warp = 1,584 warps，`GPR 168 → 168 (+0)`，单次采集 GPU 跨度 `35.2 µs` vs. `34.4 µs` Stock `U` CUPTI 中位数 `+2.6%`，`Unmatched = 0`，`Effective SM clock = 1811.5 MHz`，各阶段周期与纳秒中位数内部一致性偏差 `≤ 0.33%`）：

![H100 FlashMLA Sparse FP8 全 12 Warp 时间线](../images/trace_flashmla_sparse_h100.png)

这张图是**「快速建立首要瓶颈假设」**的最佳教材：
- **`WG2`（`W8–W11`）的 `wg2_prepare_kv` 连续铺满**：灰蓝色的 `wg2_prepare_kv`（从 6 条 `LDG.E.128` 稀疏 gather 到反量化写 SMEM）背靠背连着跑，每块中位数耗时 `2.64 µs`（覆盖了整轮节拍的大部分时间）；
- **`WG0`（`W0–W3`）和 `WG1`（`W4–W7`）大片留灰**：`WG0` 已标记阶段中位数之和（`QK 707 ns` + `max 185 ns` + `exp 191 ns` [`346 cyc ≥ 272` 下界] + `PV 343 ns`）约 `1.43 µs`，与 `WG2` 节拍差出约 **`1.2 µs`** 的未标记间隙（与源码中等待 `bar_k_local_ready` 吻合）；`WG1` 已标记 `peer_pv` 约 `506 ns`，其余约 81% 位于未标记间隙中；
- **优化假设落地**：结合源码里 `WG0`/`WG1` 等待 `WG2` 供给 KV 的生产者-消费者依赖，该图将 `WG2` 的 FP8 访存与反量化路径（以及收尾 `3.46 / 2.55 µs` 的 split-KV `final_rescale`）锁定为该 workload 的**首要优化候选**（比先微调 `WG0` softmax 或 `WG1` PV 的收益预期高得多；最终净收益仍以同口径 A/B 实测为准）。

---

## 22.5 案例四：SM120 Kimi KDA Triton Decode（255 GPR 零源码修改）

这个案例证明 AIKET 同样能一行源码不改直接切进 **255 GPR 硬件上限的 Triton 解码特化**（`B=64, H=8, HV=8, K=128, V=128`，2,048 个 warp 跑在 RTX PRO 6000D 的 156 个 SM 上，16,384 条事件、`0` unmatched；注：第 21 章 ISA 笔记中的 `regs=238` 是另一编译特化的 KDA cubin 样本）：

![SM120 Kimi KDA Triton 时间线](../images/trace_kda_triton_sm120.png)

这张图揭示了两个宏观 + 微观现象：
- **多 CTA 驻留与局部交接间隔**：每个 SM 驻留多个 CTA，图示局部波次交接处可观察到约 `0.4 µs` 的启动间隔（注意图中部分后续 CTA 启动时，`SM17 S0` 的首个 CTA 仍在执行）；
- **显著的 `state_load` 长尾**：采集摘要显示 `state_load`（青色）p50 为 `3.54 µs`，但在 `SM17 S0` 上最大值飙到 **`9.36 µs`**（约为中位数的 2.6 倍），而 `state_store`（浅蓝）p50 仅 `622 ns`（两者差异可能源于 HBM 读拥塞 vs L2 写缓冲命中，具体硬件级归因需结合硬件计数器进一步核实）。

---

## 22.6 选点准确性验真：静态指令核对 + 硬件理论周期下界

在做任何性能归因之前，必须先回答一个更根本的问题：**「你量到的区间，真的是你以为的那段计算吗？」** 遵照 AIKET 的 Code-as-Policy 分工，选点验真由**上卡前确定性静态检查（Code）**与**采集后硬件物理下界交叉验真（Semantic / Agent）**共同构成闭环：

### 第一步：上卡前确定性检查（Code）——`--dry-run` 静态 SASS 区间审计

无论站点来自 `--range`、`--source`、`--marked` 还是手工/Agent 修订的 `--sites sites.json`，跑 `--dry-run` 时，[aiket/placement/ranges.py](../../aiket/placement/ranges.py#L38) 的 `audit_site_ranges()` 都会在预览末尾输出 `Static SASS ranges [start_pc, end_pc)`：

```text
Static SASS ranges [start_pc, end_pc)
  qk_wgmma [0x1200, 0x1640)  instructions=68  HGMMA=8 WARPGROUP.DEPBAR.LE=1
  softmax_exp [0x1780, 0x1a00)  instructions=40  MUFU.EX2=16
  tma_issue [0x0900, 0x0940)  instructions=4  UTMALDG=2
    WARNING : Static range contains async issue instructions with no synchronization or wait. Timing may capture only issue latency, before the operations complete.
```

核对三件事：
1. **区间是否非空且顺序递增**：若出现 `(non-increasing, empty) instructions=0`，说明起止点已反转，必须先修正 `@OCC` 或 `sites.json`；
2. **关键算子指令是否真在 `[start_pc, end_pc)` 内**：例如声称测 `softmax_exp` 却 `MUFU.EX2=0`，或声称测 `qk_wgmma` 却 `HGMMA`/`QGMMA` 为 `0`，说明编译器把核心指令移出了静态锚点区间或选错了 `@OCC`；
3. **是否触发异步无等待告警**：只要区间含 `HGMMA`、`QGMMA`、`UTMALDG`、`UTMASTG`、`UTMAREDG`、`UBLKCP`、`UBLKRED`、`LDGSTS` 却不含 `WARPGROUP.DEPBAR*`、`BAR`、`BSYNC`、`WARPSYNC`、`SYNCS`、`DEPBAR`、`LDGDEPBAR`、`MEMBAR`、`FENCE`、`UCGABAR_WAIT`、`ACQBULK` 等同步等待指令，就会提示你可能只量到了异步发射耗时，而不是操作真正完成的耗时（注意这是基于操作码存在性的静态提示：只要区间含任一同步族操作码就不会报警，不证明先后顺序或对应等待已完成）。

### 第二步：采集后硬件理论周期下界交叉验真（Semantic / Agent）

静态区间核对通过后，上卡拿到 `summary.json` / `aiket show` 的实测 `p50_cycles`（来自解码后的 SM 时钟计数器差值，终端表的 `p50 cyc` 列），立刻与**目标架构的硬件物理吞吐下界**交叉核对：

- **典型算例（H100 SM90 的 SFU `MUFU.EX2`）**：在 H100（SM90）上，每个 SM 有 4 个 SMSP，每个 SMSP 仅有 4 条 SFU（XU）流水线；一个 32 线程 warp 固定在一个 SMSP 上发射，因此在 32 条 lane 满活跃的前提下，**单个 warp 执行 1 条 `MUFU.EX2` 的纯吞吐物理下界至少为 `32 / 4 = 8 cycles`**（套用 `8K` 下界前，需核实该阶段在真实采样 warp 群体上的**动态**执行条数 `K`、活跃 lane 掩码、以及起止点是否覆盖到完成边界；换用不同 SFU 宽度的微架构也需按目标架构吞吐率折算）。当确认每次执行必经 `K` 条满活跃 `MUFU.EX2`（例如 `K = 16`）时，其物理周期下界至少为 `8K = 128 cycles`。
- **一票否决门禁（`measured_cycles < theoretical_floor`）**：一旦实测 `p50_cycles` **低于**确认后的物理吞吐下界，**严禁直接下结论称「该阶段很快」或继续做性能归因**！先核对你的下界模型与采样假设，再按以下四类常见测量失真排查并修正 `sites.json`（或采集配置）：
  1. **选点漏指令**：编译器把部分核心计算指令提到了 `start_pc` 之前或推到了 `end_pc` 之后；
  2. **选错 `@OCC` 区域**：同一源码行有多份展开/内联副本，实际圈住的只是少量标量或地址指令；
  3. **测成发射而非完成**：异步 Tensor Core / TMA 区间未把对应的 `WARPGROUP.DEPBAR.LE` / barrier wait 包进 `[start_pc, end_pc)`；
  4. **SM 周期计数器回绕或时钟换算异常**：若原始 `p50_cycles` 异常偏低，排查超长区间是否跨 26-bit SM 计数器回绕而缺少 `--sync` 锚点；若 `p50_cycles` 正常但折算出的 `ns` 异常，再排查 `effective_sm_clock_mhz` 校准斜率。

> **真实 H100 审计教训（`MUFU.EX2` 拆分与 `BAR.SYNC.DEFER_BLOCKING`）**：在 H100 生产内核复核中，这套闭环直接揪出了两类肉眼极难发现的选点陷阱：(1) FA3 `U.cubin` 将 66 条 `MUFU.EX2` 跨 `WARPGROUP.DEPBAR.LE` 拆成 `13 + 53`，若把 `softmax_exp` 终点止于 `DEPBAR`，实测仅 `~195 cyc`（远低于 `64 × 8 = 512 cyc`），静态审计立即暴露出 `80%` 的 `exp2` 被归进了下游阶段；(2) 在 FlashMLA Sparse 中，把 `wg1_peer_pv` 起点紧贴 `BAR.SYNC.DEFER_BLOCKING` 之后（位于后续 `LDS` 之前）时，实测区间中位数高达 `2.74 µs`，把起点后移到 `LDS` 消费指令之后则降为 `506 ns`——这一现象与 `BAR.SYNC.DEFER_BLOCKING` 将屏障阻塞推迟到共享内存访存处生效的行为一致，提醒我们在该指令附近选点时务必核对同步生效位置。

---

## 22.7 实战排障速查：遇到异常指标怎么办？

| 现象 | 常见根因与精确语义 | 排查与修复步骤 |
| :--- | :--- | :--- |
| **`measured_cycles < theoretical_floor`** | 实测 `p50_cycles` 违背已核实的硬件物理吞吐下界（如 H100 上满活跃 warp 每条动态执行的 `MUFU.EX2` 低于 `8 cycles`）：源于漏指令、选错 `@OCC`、异步发射未包等待、或 26-bit SM 计数器回绕（注：`effective_sm_clock_mhz` 影响的是 `ns` 换算而非原始周期差） | 1. 复核下界假设（动态指令数、活跃 lane 掩码、采样 warp 群体），并看 `--dry-run` 的 `Static SASS ranges` 核对关键指令计数与异步无等待告警；<br>2. 对照 `nvdisasm` 修正 `sites.json`（或调整 `@OCC`），把漏掉的计算/等待指令纳入区间；<br>3. 超长区间补 `--sync` 锚点防 26-bit 回绕（若仅 `ns` 异常再查 `effective_sm_clock_mhz`）；**未通过下界验真前不做性能归因** |
| **`Unmatched > 0`** | 起止点跨过了条件分支（例如 `start` 在 `if (cond)` 外、`end` 在 `if (cond)` 内），或 `ring` 环绕覆盖截断了已开区间（可能留下**多个**未配对端点） | 1. 跑 `aiket trace --dry-run` 检查起止 PC 所在的基本块与 `@OCC` 区域；<br>2. 把 `start` 和 `end` 放到同一分支内部或同一汇聚点之后；<br>3. 若需完整无截断对比，**绝不能把 `ring` 截断当成完整采集**，应改用 `stop` 并按实际总槽数扩大 `--capacity` 重采 |
| **`Overflow warps > 0`** | `stop` 模式下单 warp 已用槽数 **`used >= capacity`**（包括恰好写满都会触发警告；注意设备端并不停写，超出 `capacity` 会写穿相邻 slab！） | 按每条普通区间端点 1 槽、每条 `mark` 1 槽、每条 `sync` **2 槽**核算单 warp 峰值槽数，留足余量调大 `--capacity`（如 `512` / `4096`）后重采 |
| **`ring_wrapped_warps > 0`（即使 `overflow_warps == 0`）** | `ring` 模式下游标已绕满至少一圈并覆盖了最早历史记录 | 这说明仅保留了最近一圈窗口而非全程历史；若要对比全程事件总数或首尾迭代，应切回足够容量的 `stop` 模式 |
| **某阶段耗时明显偏短或为 0** | 编译器把循环体代码提到了行号之前，或该行拆成了多个 `@OCC` 区域，你选中了只含地址计算的 `@1` | 看 `--dry-run` 输出的 `Static SASS ranges`、`At PC` 与 `Prev` SASS 汇编，确认起止 PC 真正包裹了 `HGMMA` / `MUFU.EX2` / `UTMALDG` 等核心计算指令，用 `@OCC` 切到正确区域 |
| **导出 `.pftrace` 文件过大拖动卡顿** | 132 SM × 全量数百万事件全部展开后浏览器压力大 | 先看 `summary.json` 里的 `cta_summary.median_cta`，再用 `aiket export out_dir -o cta.pftrace --cta X,Y,Z` 只导出代表 CTA（体积大幅缩小，便于 Perfetto UI 缩放排查） |

---

## 22.8 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用 Python 写一段极短的「已标记区间覆盖率与轮间间隙诊断脚本」：构造一个复现案例三结构的合成二进制 `trace.bin`（`W0` 消费者每轮干 `1,400 ns` 中间留 `1,100 ns` 间隙，`W1` 生产者连续运行 `2,500 ns` 间隙仅 `30 ns`），调用 `StandaloneScan` 与 `collect_trace(detailed=True)`，**先按起点排序并合并重叠区间**再计算每个 warp 的**已标记区间覆盖率（Marked Cov %）**与轮间间隙中位数（本实验仅验证合成数据上的统计计算逻辑）：

```python
import statistics
from aiket.decode import collect_trace
from aiket.timeline.scan import HEADER, RECORD, StandaloneScan

def tag(clk: int, site_id: int) -> int:
    return ((clk << 6) & 0xFFFFFFFF) | site_id

def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged

cap = 8
slab = HEADER.size + cap * RECORD.size
buf = bytearray(2 * slab)  # 1 CTA × 2 warps: W0=consumer, W1=producer (1000 MHz -> 1 cyc = 1 ns)

# W0 (consumer): 3 轮已标记区间，每轮 1400 ns，中间留 1100 ns 间隙
HEADER.pack_into(buf, 0, 1000, 1000, 0, 8600, 8600, 0)
w0_events = [(1100, 1), (2500, 2), (3600, 1), (5000, 2), (6100, 1), (7500, 2)]
for i, (t, sid) in enumerate(w0_events):
    RECORD.pack_into(buf, HEADER.size + i * RECORD.size, tag(t, sid), i // 2)

# W1 (producer): 3 轮连续已标记区间，每轮 2500 ns，间隙仅 30 ns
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
    merged = merge_intervals([(r["start_ns"], r["end_ns"]) for r in rs])
    covered = sum(e - s for s, e in merged)
    gaps = [b[0] - a[1] for a, b in zip(merged, merged[1:])]
    gap_p50 = int(statistics.median(gaps)) if gaps else 0
    print(f"W{w} ({rs[0]['name']:16s}) | marked_cov={covered:4d}/{life} ns ({100*covered/life:5.1f}%) | gap_p50={gap_p50:4d} ns (gaps={gaps})")
```

预期输出：

```text
W0 (consumer_compute) | marked_cov=4200/7600 ns ( 55.3%) | gap_p50=1100 ns (gaps=[1100, 1100])
W1 (producer_prepare) | marked_cov=7470/7600 ns ( 98.3%) | gap_p50=  30 ns (gaps=[30, 30])
```

在这组合成数据上，短短几行脚本就合并区间并准确量化出：`W1` 的已标记区间覆盖率达 `98.3%`（`gap_p50 = 30 ns`），而 `W0` 每轮存在 `1,100 ns` 的未标记间隙！

---

## 小结与下一章

通过 4 个真实生产 LLM 内核案例和这段 10 行气泡诊断脚本，你已经看到 AIKET 输出的结构化数据有多适合程序自动消费。

全书最后一章 [23 Code-as-Policy：配合 Coding Agent 做自动化内核优化与规则沉淀闭环](23-agent-optimization-loop.zh.md) 将完整拆解如何把这套能力接进 Codex / Claude Code 等 Coding Agent，既能自动化调优业务算子，又能按 `AGENTS.md` 与 `SKILL.md` 的工程纪律持续进化 AIKET 自身！
