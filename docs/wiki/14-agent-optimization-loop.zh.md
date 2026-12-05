# 14 配合 Coding Agent 做自动化内核优化闭环

> 语言：**中文** | [English](14-agent-optimization-loop.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解 AIKET「Code-as-Policy」设计如何与 Coding Agent（如 Codex、Claude Code 等）深度协同——既用于**自动优化内核本身**，也用于**在遇到新架构/新边界时把验证过的通用规则沉淀回 AIKET**，同时守住「不硬编码、不造假、数值与观测保真」的工程底线。
> **对应源码**：[AGENTS.md](../../AGENTS.md)、[.agents/skills/optimize-iket/SKILL.md](../../.agents/skills/optimize-iket/SKILL.md)、[aiket/decode.py](../../aiket/decode.py)

---

## 14.1 为什么传统的 Profiler 很难被 Coding Agent 直接消费？

很多团队尝试把 `nsys` 或 `ncu` 接给 Coding Agent 做自动内核调优，但往往很快撞上三堵墙：

1. **输出体积爆炸，塞不进上下文**：一个生产级内核的完整 Chrome Trace JSON 动辄 `500 MB – 1 GB`，Agent 根本无法直接读；如果只截断前 100 行，看到的又全是冷启动噪音。
2. **统计与源码脱节**：`ncu` 给出的硬件计数器（如 `smsp__warp_issue_stalled_wait`）无法直接告诉 Agent「具体是 CUDA 第 246 行的 softmax 还是第 486 行的 FP8 反量化在拖后腿」。
3. **让 Agent 直接手改 SASS 极其脆弱**：让大模型针对单个内核手工重写机器码，换个 shape、换个编译器版本或寄存器多 1 个就会立刻炸掉。

AIKET **原生按 Agent 友好接口**设计，恰好补齐这三块短板：

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │                  AIKET × Coding Agent 自动化闭环                     │
  │                                                                     │
  │   ① 设定观测点        ② 低扰动实测采集         ③ 低 Token 精准诊断   │
  │   Agent 读源码/       aiket trace --dry-run    Agent 先读 3 KB       │
  │   nvdisasm，生成 ───► 确认 PC 与 payload ───►  summary.json 锁定瓶颈  │
  │   --range / sites     上卡跑出 trace.bin       必要时调 load_trace() │
  │         ▲                                      仅拉取 1 个代表 CTA    │
  │         │                                              │            │
  │         │             ⑤ 严格回归门禁           ④ 提出并实施改动      │
  │         └───────────  同口径对比 Stock U  ◄─── 改内核源码/调度策略   │
  │                       数值误差 + 延迟收益      或沉淀通用 SASS 规则  │
  └─────────────────────────────────────────────────────────────────────┘
```

---

## 14.2 三个专为 Agent 设计的低 Token 数据接口

AIKET 把「机器可读、体积极小、按需下钻」做成了默认契约：

### 接口 1：`summary.json`（约 3 KB，直接放进 Agent 上下文）

每次 `aiket trace` / `aiket profile` 结束后自动落盘，包含 Agent 做第一轮瓶颈定位所需的全部结构化证据，大约只占 **800–1,000 个 token**：
- 全局健康度：`active_warps`、`anchored_sms`、`unmatched_events`、`overflow_warps`、`effective_sm_clock_mhz`；
- 按阶段延迟分布：`phase_stats`（每个阶段的 `count`、`min_ns`、`p50_ns`、`p95_ns`、`max_ns`、`p50_cycles`）；
- 代表 CTA 锚点：`cta_summary.median_cta` 与 `cta_summary.median_sm`；
- 长尾异常锚点：`top_slowest`（Top-K 最慢实例的精确 SM、CTA、Warp、Payload 与周期数）。

### 接口 2：`aiket.load_trace(out_dir, cta=..., sm=...)`（十几毫秒按需下钻）

当 Agent 从 `summary.json` 发现「`WG0` 每轮被阻塞」或「某个 SM 长尾异常」后，不必解析全卡 200 万条事件，只需写 5 行 Python 只拉出那个异常 CTA 或 `median_cta`：

```python
import json, aiket

summary = json.loads(open("sparse_out/summary.json").read())
cta = summary["cta_summary"]["median_cta"]
t = aiket.load_trace("sparse_out", cta=cta, include_events=False)

# 计算 WG0 相邻两次 qk_gemm 之间的空等间隙
w0_qk = [r for r in t["ranges"] if r["warp_in_cta"] == 0 and r["name"] == "wg0_qk_gemm"]
gaps = [(b["start_ns"] - a["end_ns"]) for a, b in zip(w0_qk, w0_qk[1:])]
print(f"WG0 QK-to-QK turn gap p50 = {sorted(gaps)[len(gaps)//2]:.0f} ns")
```

### 接口 3：`aiket trace --dry-run`（零 GPU 消耗的源码 ↔ SASS 预审）

Agent 在真正抢占 GPU 卡跑实验前，先在 CPU 上跑 `--dry-run`，通过打印出的 `At PC`、`Prev`、`enclosing_loops` 和推断出的 `Payload` 寄存器，提前发现：
- 起止点是不是落在了不同分支里（会触发 `Unmatched > 0`）；
- 同一源码行是不是被编译器展开成了 `@1/@2/@3` 多个区域；
- 拼接后寄存器是否真的保持 `GPR X → X (+0)`。

---

## 14.3 两条实战闭环：优化业务内核 vs. 进化 AIKET 自身

在日常工程中，Coding Agent 配合 AIKET 有两种截然不同但高度互补的使用模式：

### 闭环 A：自动优化你的业务 CUDA / Triton 内核

假设你要让 Agent 自动优化一个自定义 FlashMLA 或 Triton 解码内核，最稳妥的 Prompt 结构如下：

```text
目标：在不损失数值精度（max_abs_err <= 1e-3）的前提下降低 kernel 延迟。
约束：
1. 先用 `aiket trace --dry-run` 确认观测区间覆盖 QK / softmax_max / softmax_exp / PV / final_rescale，
   保证 Unmatched = 0 且 GPR +0。
2. 跑一次基线采集，读取 `summary.json`（并用 `aiket.load_trace(cta=median_cta)` 检查 warp 间空等），
   先给出基于真实时间戳的瓶颈诊断，再提出改动方案。
3. 每次改动后必须在同一张 GPU 上跑同口径对比：
   - 数值校验（相对原版 Stock U）
   - 纯 GPU kernel 延迟（CUPTI / CUDA Event，预热后取中位数，不含 profiler 写盘）
   - 若收益未超过测量噪声，回滚该改动并记录负结果。
```

以第 13 章的 FlashMLA Sparse 为例，Agent 读完 `summary.json` 就能立刻看到 `wg2_prepare_kv = 2561 ns` 远大于 `wg0` 合计 `1448 ns` 与 `wg1_peer_pv = 511 ns`，不会盲目去调 `WG0` 的 softmax 数学近似，而是精准把精力集中在 `WG2` 的 FP8 访存合并、prefetch 流水深度或反量化指令排布上。

### 闭环 B：Code-as-Policy——进化 AIKET 自身的通用拼接能力

当你在新内核或新编译器版本上遇到 AIKET 显式拒绝的情况（例如我们在 H100 FA3 `D=128` 实测中真实遇到过的 `ValueError: Unsupported predicate destination at 0x9fe0: VOTEU.ANY UR8, UPT, PT`），AIKET 的标准 Agent Skill（[.agents/skills/optimize-iket/SKILL.md](../../.agents/skills/optimize-iket/SKILL.md)）规定了严格的四步演进流程：

1. **隔离最小复现**：用 `nvdisasm -c` 定位那条触发报错的真实 SASS 指令（如 `VOTEU.ANY UR8, UPT, PT`），核实它的真实寄存器读写语义（写 `UR8` ballot 掩码和 `UPT` 谓词）。
2. **抽象成通用规则，绝不特化**：在 [aiket/isa/sm90.py](../../aiket/isa/sm90.py) 和 [aiket/operands.py](../../aiket/operands.py) 中按指令族通用解码规则实现，**严禁按内核名、固定 PC、输入 shape 或硬编码寄存器号做分派**（[AGENTS.md](../../AGENTS.md) 铁律）。
3. **固化纯 CPU 回归测试**：在 [tests/test_dependency_models.py](../../tests/test_dependency_models.py) 加上覆盖全部变体（`VOTEU.ANY UR8, UPT, PT`、`VOTEU.ALL UR12, UP2, P3`、`VOTEU.ANY UP1, !P4`）的单元测试。
4. **真机全量验证**：重新拼接完整生产内核并在目标 GPU 上核对 `max_abs_diff = 0.0`、`Unmatched = 0` 与 `+0` GPR。

---

## 14.4 让 Agent 闭环不翻车的五条工程铁律

根据本仓库的实践经验（汇总自 [AGENTS.md](../../AGENTS.md) 与 [SKILL.md](../../.agents/skills/optimize-iket/SKILL.md)），让 Agent 自主跑 GPU 性能闭环时必须守住五条红线：

1. **区分「纯内核执行时间」与「外围调用时间」**：`aiket profile` 的 CUPTI 回调在每次 launch 前会做 `cuMemsetD8Async`，因此测「优化是否变快」时，必须在**无注入的干净 Stock `U`** 上用 CUPTI Activity 或预热后的 CUDA Event 测纯 GPU kernel 耗时，不要把注入器清零缓冲的时间误算进 kernel 收益。
2. **禁止放行歧义匹配与未配对事件**：遇到 `trace --marked` 报 `needs_review` 或 `Unmatched > 0` 时，必须先修正站点计划，绝不允许 Agent 为了「让数字好看」截断范围或忽略溢出。
3. **保持观测定义一致**：对比优化前后的各阶段耗时，必须确保两版内核的起止语义一致（例如都以 `WARPGROUP.DEPBAR.LE` 等待完成为终点，不能一版测「发射耗时」另一版测「等待完成耗时」）。
4. **只保留经实证有净收益的通用规则**：无收益、回退或仅对单个测试集有效的实验性改动必须留在主代码仓之外。
5. **诚实区分验证层级**：向人类汇报结论时，明确区分「纯静态检查 / 纯 CPU 单元测试 / 真机数值校验 / 真机同口径延迟测量」，绝不把 CPU 冒烟测试当成真卡性能结论。

---

## 小结与附录

本章完整梳理了 AIKET 如何通过「3 KB `summary.json` + 毫秒级 `load_trace()` + `--dry-run` 预审 + Code-as-Policy 沉淀规则」与 Coding Agent 形成可靠、低 Token、可回归验证的自动化内核优化闭环。

如果在阅读全书过程中遇到任何陌生缩写或 GPU 底层名词，可以随时查阅附录 [99 GPU 底层与 AIKET 术语速查表](99-glossary.zh.md)。
