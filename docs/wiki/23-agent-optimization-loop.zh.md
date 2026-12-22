# 23 Code-as-Policy：配合 Coding Agent 做自动化内核优化与规则沉淀闭环

> 语言：**中文** | [English](23-agent-optimization-loop.md) | [目录首页](README.zh.md)
>
> **本章目标**：深入理解 AIKET 最核心的「Code-as-Policy」架构哲学——如何把 Coding Agent 的语义理解/探索能力与确定性 Python/C++ 规则引擎解耦协作，掌握面向 Agent 的三大低 Token 数据接口，跑通「优化业务算子」与「进化 AIKET 规则库」两条实战闭环，并牢记不造假、不硬编码、区分验证层级的五条工程铁律。
>
> **对应源码**：[AGENTS.md](../../AGENTS.md)、[.agents/skills/optimize-kernel/SKILL.md](../../.agents/skills/optimize-kernel/SKILL.md)、[aiket/analysis/decode.py](../../aiket/analysis/decode.py)

---

## 23.1 为什么 AIKET 选择「Code-as-Policy」，而不是让 Agent 逐核手写汇编？

直接把传统 Profiler（`nsys` / `ncu`）或者原始 SASS 反汇编扔给 Coding Agent 做自动化调优，通常会撞上三堵墙：

1. **输出体积爆炸，塞不进上下文**：完整 Chrome Trace JSON 动辄 `500 MB – 1 GB`，Agent 根本无法直接通读；截断前 100 行又全是冷启动噪音；
2. **统计与源码语义脱节**：硬件计数器（如 `smsp__warp_issue_stalled_wait`）无法直接告诉 Agent「到底是第 246 行的 softmax 还是第 486 行的 FP8 反量化在拖后腿」；
3. **让 Agent 针对单个内核直接吐 SASS 极其脆弱**：换个输入 shape、升一次 `nvcc` 版本、或者寄存器多 1 个就会立刻崩溃，而且无法复用和做回归测试！

AIKET 的 **Code-as-Policy** 分工正好把两者各自最擅长的事拆开：
- **Agent 负责语义与探索**：读懂业务源码与阶段边界、识别 `nvdisasm` 里的未知指令/边角控制流、根据低 Token 摘要诊断瓶颈并提出假设；
- **确定性代码负责证明与发射**：一切经过验证的通用规则（操作数解码、CFG/活性/冒险不动点、128-bit 编码、重定位与校准）全部沉淀成**不含任何内核名/PC/shape/寄存器号硬编码**的确定性模块，并配齐纯 CPU 单元测试与 fail-closed 报错门禁！

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │                  AIKET × Coding Agent 自动化闭环                     │
  │                                                                     │
  │   ① 设定观测点        ② 静态核对 + 实测采集      ③ 理论下界验真 & 诊断│
  │   常规核用确定性 CLI   aiket trace --dry-run     先核对 p50_cycles >=│
  │   极端大核由 Agent ──► 核对 Static SASS ranges ─►硬件理论下界，再读  │
  │   精调 sites.json      与异步无等待提示再上卡    summary / load_trace│
  │         ▲                    ▲                           │          │
  │         │                    └─ 若低于下界：先修 sites.json          │
  │         │             ⑤ 严格回归门禁             ④ 提出并实施改动   │
  │         └───────────  同口径对比 Stock U  ◄───── 改内核源码/调度策略│
  │                       数值误差 + 延迟收益        或沉淀通用 SASS 规则│
  └─────────────────────────────────────────────────────────────────────┘
```

---

## 23.2 三个专为 Agent 设计的低 Token 数据接口

AIKET 把「机器可读、体积极小、按需下钻」做成了默认契约：

1. **`summary.json`（成功完成的单次 Standalone capture 约 3 KB / ~800–1,000 tokens）**：
   单卡顶层直接包含全局健康度（`active_warps`、`unmatched_events`、`overflow_warps`、`effective_sm_clock_mhz`）、按阶段分位数 `phase_stats`、代表 CTA 锚点 `cta_summary.median_cta` 以及长尾异常表 `top_slowest`（多 rank 合并摘要中，逐卡明细位于 `ranks` 数组，跨卡统计位于 `combined_phase_stats`）；
2. **`aiket.load_trace(out_dir, cta=..., sm=..., include_events=False)`（按需局部下钻）**：
   未压缩 `trace.bin` 通过只读 `mmap` 映射（`.bin.gz` 会先整份解压）；校准阶段仍会扫描全设备 warp 头（含内联 `sync` 时也会扫描活跃 warp 记录），随后第二遍仅解码选中的 `cta` / `sm` 区间，便于 Agent 快速拉出 `median_cta` 或异常 SM 量化轮间间隙；
3. **`aiket trace --cubin U.cubin <站点来源> --dry-run`（离线零 GPU 消耗的源码 ↔ SASS 预审与静态指令核对）**：
   需传入 `--cubin U.cubin`（不支持仅传 `--kernel` 的离线 dry-run），统一覆盖 `--range`、`--source`、`--marked` 与 `--sites sites.json`。其中 `--range` / `--source` 会附带 `source_resolution` 详细展示 `At PC`、`Prev`、`enclosing_loops` 与推断的 `Payload` 寄存器；`--marked --dry-run` 与手工/Agent 编写的 `--sites --dry-run` 则展示站点 PC、静态拼接报告的寄存器声明，以及末尾的 **`Static SASS ranges [start_pc, end_pc)` 关键指令计数与异步无等待提示**（见 [第 05 章](05-lineinfo-and-occ-regions.zh.md)）。常规内核直接一键生成 `sites.json`，仅当极端模板展开或多分支汇聚的大核触发告警或运行期 `Unmatched > 0` 时，才由 Agent 审阅 `nvdisasm` 精调 `sites.json`（注意 `Unmatched` 属于运行期配对指标，需在实际采集后检查）。

---

## 23.3 两条实战闭环：优化业务算子 vs 进化 AIKET 自身

### 闭环 A：自动优化你的业务 CUDA / Triton 内核

让 Coding Agent 自主优化自定义 FlashMLA / Triton 解码核时，一套久经考验的 Prompt 约束模板如下：

```text
目标：在不损失数值精度（max_abs_err <= 1e-3）的前提下降低 kernel 延迟。
约束：
1. 先用 `aiket trace --cubin U.cubin <站点来源> --dry-run` 核对起止 PC、静态 GPR 声明，
   以及 `Static SASS ranges [start_pc, end_pc)` 内的关键指令计数与异步无等待告警。
2. 跑一次基线采集，确认 Unmatched = 0、Overflow = 0；再把各阶段实测 `p50_cycles` 与
   实际执行路径上指令对应的硬件理论周期下界交叉比对（例如 H100 单 SMSP 4 条 SFU → 满活跃 warp
   每条动态执行的 `MUFU.EX2` 至少 `8 cycles`）。只要出现 `measured_cycles < theoretical_floor`，
   先复核下界模型与活跃 lane/采样群体，再排查选点漏指令/选错 `@OCC`/测成发射而非完成/SM 计数器回绕，
   修正 `sites.json` 或 `--sync` 并重采通过验真，再读取 `summary.json` 与 `aiket.load_trace("out_dir", cta=median_cta)`
   给出基于时间戳证据的瓶颈假设与改动方案。
3. 每次改动后在同一张 GPU 上跑同口径对比：
   - 数值校验（相对原版 Stock U）
   - 纯 GPU kernel 延迟（无注入 Stock U，预热后用 CUDA Event / CUPTI Activity 取中位数）
   - 若净收益未超过测量噪声，回滚该改动并如实记录负结果。
```

### 闭环 B：Code-as-Policy——进化 AIKET 自身的通用规则（含官方 IKET 验收路径）

当 AIKET 在新内核或新编译器版本上遇到 fail-closed 报错时（例如 H100 FA3 `D=128` 实测曾触发 `ValueError: Unsupported predicate destination at 0x9fe0: VOTEU.ANY UR8, UPT, PT`，以及编写本手册时通过 Codex 审查发现的 `aiket/isa/lineinfo.py` 小写 `HGMMA.64x64x16` 正则与 `aiket/instrumentation/standalone.py` 顺序边堵塞 `±window_shift` bug），[AGENTS.md](../../AGENTS.md) 与 [.agents/skills/optimize-kernel/SKILL.md](../../.agents/skills/optimize-kernel/SKILL.md) 规定了严格的四步演进与验收纪律：

1. **隔离最小复现**：从现有的人类命名观测点与原始内核出发，用 `nvdisasm -c` 定位触发报错的真实指令或控制流形态，核实寄存器读写与硬件冒险语义；
2. **抽象为通用规则，严禁特化**：在 `aiket/isa/`、`aiket/isa/operands.py`、`aiket/isa/hazards.py`、`aiket/instrumentation/standalone.py` 或 `aiket/restore.py` 中按指令族/结构规律实现，**严禁按内核名、固定 PC、输入 shape 或已知寄存器编号做分派**；
3. **固化纯 CPU 回归单测**：在 `tests/` 补充覆盖所有变体与反例的单元测试，确保未来永不回退；
4. **真机全量与同口径验收（官方 IKET 路径 `U + M → A` vs `F(M)` / `F(A)`）**：
   - 在官方 IKET 后端路径下，通过 `U + M → A` 生成候选镜像，先确认应用**实际加载了什么**，再对比经官方 collector 修补后的实际可执行态 **`F(M)` 与 `F(A)`**：逐项核对事件含义、参与 warp/lane、payload、逻辑访问次数、缓冲保证、完整官方记录与数值输出；
   - 计时必须保留 **`U`、普通 IKET（`F(M)`）、候选（`F(A)`）三组**，在未改动负载上采用配对换序与 A/A 噪声基线测量，并明确标注量的是目标 kernel 还是完整调用；
   - Standalone 路径同样需验证数值一致、完整记录（`Unmatched = 0`、`Overflow = 0`）及同口径延迟；任何无净收益或仅单样本有效的探索代码一律不留进产品仓！

---

## 23.4 让 Agent 闭环绝不翻车的五条工程铁律

汇总自 [AGENTS.md](../../AGENTS.md) 与 [SKILL.md](../../.agents/skills/optimize-kernel/SKILL.md)：

1. **严格区分「纯内核耗时」与「注入器外围耗时」**：`aiket profile` 每次发射前会做 `cuMemsetD8Async` 清零缓冲，因此评判业务优化是否提速，必须在**无注入的干净 Stock `U`** 上用预热后的 CUDA Event 或 CUPTI Activity 测纯 GPU 耗时；
2. **禁止放行歧义匹配、未配对事件与违背硬件物理下界的采集**：遇到 `trace --marked` 报 `needs_review`、`--dry-run` 静态核对发现漏指令/异步无等待、`Unmatched > 0`、`Overflow warps > 0`，或实测 `p50_cycles < theoretical_floor`（见 [第 22.6 节](22-reading-production-traces.zh.md#226-选点准确性验真静态指令核对--硬件理论周期下界)），必须先修正 `sites.json` 或容量并重新验真，绝不允许在选点失真的前提下做性能归因或静默丢弃事件；
3. **保持观测语义完全一致**：对比优化前后各阶段耗时，起止点的硬件含义必须同口径（例如都以 `WARPGROUP.DEPBAR.LE` 等待完成为终点，绝不能一版测发射时间、一版测等待完成时间）；
4. **只沉淀经实证有净收益的通用规则**：所有失败实验、无收益补丁、原始 trace 和实验日志全部留在仓库之外；
5. **诚实区分验证层级**：汇报结果时必须明确标出哪些结论来自 **源码检查 / 纯 CPU 单测 / 真机原生采集 / 二进制保真度核验 / 同口径扰动实测**，绝不把 CPU 冒烟测试包装成真卡性能保证！

---

## 23.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用 15 行 Python 直观感受 AIKET 的 **Fail-Closed + 通用规则** 边界（此处 `word=0` 仅演示支持形态的静态文本读写投影）：分别喂给 `decode_register_instruction()` 已建模的通用规则指令（`VOTEU.ANY UR8, UPT, PT` 与 `HGMMA.64x64x16.F32.BF16`）以及一条未知的假想指令（`FICTIONAL_OP R1, R2`），观察它如何对已建模指令给出精确读写集、而对未建模指令立即抛出 `UnsupportedStaticDecodeError`：

```python
from aiket.isa import UnsupportedStaticDecodeError
from aiket.operands import decode_register_instruction

samples = [
    (0x00, "VOTEU.ANY UR8, UPT, PT"),
    (0x10, "HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0"),
    (0x20, "FICTIONAL_OP R1, R2"),
]

for pc, asm in samples:
    try:
        row = decode_register_instruction(pc, 0, asm)
        print(f"OK   {pc:#04x} {asm:56s} -> reads={len(row.reads):2d}, writes={len(row.writes):2d}")
    except UnsupportedStaticDecodeError as exc:
        print(f"FAIL {pc:#04x} {asm:56s} -> {type(exc).__name__}: {exc}")
```

预期输出：

```text
OK   0x00 VOTEU.ANY UR8, UPT, PT                                   -> reads= 0, writes= 1
OK   0x10 HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0  -> reads= 4, writes=32
FAIL 0x20 FICTIONAL_OP R1, R2                                      -> UnsupportedStaticDecodeError: Unsupported predicate/control semantics at 0x20: FICTIONAL_OP
```

看最后一行：遇到未知指令 `FICTIONAL_OP`，AIKET 宁可立刻抛 `UnsupportedStaticDecodeError`（在 Standalone 路径 `optimize_standalone()` 中，仅当允许自动回退且捕获到 `UnsupportedStaticDecodeError` 时，才会切换至 `nvdisasm --print-life-ranges` 重试；若仍不安全则诚实中止），也绝不会假装它「不读不写寄存器」把生产内核改炸——这就是 Code-as-Policy 最硬核的安全底线！

---

## 全书完结与附录

恭喜你走完了整套 **23 章 AIKET 完整技术手册**！从最基础的 GPU 执行层级与第一次零代码追踪，一路深入到 ELF `.cubin` 参数追加、SASS 静态数据流与 OPEX/WGMMA/配额分析、128-bit 机器码铸造与四类重定位、CUPTI 零 Trampoline 注入、多 SM 时钟校准、零依赖 `.pftrace` 渲染，一直到 SM90/SM120 实证差异、真实大模型算子读图和 Coding Agent 自动化闭环。

阅读过程中如需快速反查任意底层缩写或专有概念，随时查阅附录 [99 GPU 底层与 AIKET 术语速查表](99-glossary.zh.md)。
