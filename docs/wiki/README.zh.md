# AIKET 技术手册：从零读懂零侵入 GPU 内核级 Tracing（23 章完整教程）

> 本章涉及的旧版兼容接口已归档至 `archive/official-iket-compat`。当前用法见[入门指南](../../GETTING_STARTED.md)。

> 语言：**中文** | [English](README.md) | 快速命令参考：[GETTING_STARTED.md](../../GETTING_STARTED.md) | 架构 ISA 笔记：[docs/isa_notes/](../isa_notes/README.md)

本手册面向两类读者：一类是日常编写 CUDA、CuTe 或 Triton 内核、希望看清每个 warp 内部阶段耗时与流水线气泡的 GPU 工程师；另一类是对 GPU 底层 SASS 机器码还不熟悉、但想一步步看懂「二进制无侵入插桩」究竟如何工作的开发者。

全书共 **6 篇 23 章 + 术语速查表**，采用教程书的渐进写法：每一章先建立直觉与心智模型，再落到仓库真实源代码、SASS 机器码位域与可复跑的纯 CPU 动手实验（第 04–23 章全部自带实测核对的 Python 实验），没有架空伪代码。如果你只想在 5 分钟内跑出第一条 trace，可以直接跳到 [GETTING_STARTED.md](../../GETTING_STARTED.md) 或 [第 02 章](02-setup-and-first-trace.zh.md)；如果你想从零吃透并扩展 AIKET，建议按顺序通读。

---

## 阅读路线

先看[执行模型图解](00-execution-model.zh.md)，从 GPU 分配线程块、SM 内指令调度，读到 H100 上一个 CTA 的 12 条 Warp 时间线，再了解 AIKET 各组件的职责。

| 你当前的诉求 | 推荐阅读顺序 |
| :--- | :--- |
| **只想快速上手追踪自己的 CUDA / Triton 内核** | [01](01-intro.zh.md) → [02](02-setup-and-first-trace.zh.md) → [03](03-tracing-modes.zh.md) → [22](22-reading-production-traces.zh.md) |
| **想搞懂源码行号、宏标记与双编译对齐怎么落到 PC** | [04](04-cubin-elf-and-params.zh.md) → [05](05-lineinfo-and-occ-regions.zh.md) → [06](06-macro-scan-and-loop-payloads.zh.md) → [07](07-sentinel-and-fingerprint-match.zh.md) |
| **想吃透 AIKET 如何做到静态 `+0` GPR 与物理安全分析** | [08](08-reading-sass-and-operands.zh.md) → [09](09-sass-cfg-and-convergence.zh.md) → [10](10-liveness-and-fixed-point.zh.md) → [11](11-opex-scoreboard-and-wgmma-hazards.zh.md) → [12](12-usetmaxreg-roles-and-predicate-borrow.zh.md) |
| **想学手搓 128-bit SASS、探针拼接与四类重定位** | [13](13-encoding-128bit-sass.zh.md) → [14](14-standalone-probes-and-ring.zh.md) → [15](15-binary-relocation-bra-call-brx.zh.md) → [16](16-official-iket-backend.zh.md) |
| **想研究 CUPTI 注入、CUDA Graph / CuTe、时钟校准与 `.pftrace`** | [17](17-cupti-injection-and-cache.zh.md) → [18](18-jit-cuda-graph-and-cute.zh.md) → [19](19-sm-clock-calibration-and-wrap.zh.md) → [20](20-compact-binary-pftrace-and-merge.zh.md) |
| **想扩展新 GPU 架构（如 SM100）或接入 Coding Agent 闭环** | [21](21-sm90-vs-sm120-and-extending.zh.md) → [22](22-reading-production-traces.zh.md) → [23](23-agent-optimization-loop.zh.md) → [docs/isa_notes/](../isa_notes/README.md) |

---

## 全书目录与源码映射

### Part 1：起步与心智模型（第 01–03 章）

| 章节 | 核心内容 | 对应源码 / 资源 |
| :--- | :--- | :--- |
| [01 为什么需要内核内细粒度 Tracing](01-intro.zh.md) | 从 SM/CTA/Warp 讲起，`nsys`/`ncu` 的观测盲区、源码插桩为何扭曲内核，以及 AIKET 二进制拼接思路与 H100 FA3 实测对比 | [README.md](../../README.md)、[aiket_vs_iket_fa3_h100.png](../images/aiket_vs_iket_fa3_h100.png) |
| [02 环境搭建与第一个 Trace](02-setup-and-first-trace.zh.md) | 安装、编译并运行内置 `mla_decode` 示例，认识 4 件套产物与 `aiket show` / `aiket export` / `aiket.load_trace` | [examples/mla_decode/](../../examples/mla_decode/README.md)、[aiket/__main__.py](../../aiket/__main__.py) |
| [03 三种接入方式如何选](03-tracing-modes.zh.md) | 零改动行号（Option 1）、零编译侵入宏（Option 2）、兼容 `iket-cuda` 宏（Option 3）对比与选型清单 | [aiket_markers.cuh](../../aiket/include/aiket_markers.cuh)、[aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh) |

### Part 2：前端——从 `.cubin` 与源码到精确 SASS PC（第 04–07 章）

| 章节 | 核心内容 | 对应源码 |
| :--- | :--- | :--- |
| [04 Cubin ELF 剖析、EIATTR 属性与内核参数追加](04-cubin-elf-and-params.zh.md) | 64-bit CUDA ELF 布局、ABI v7/v8 `e_flags`、`.nv.info` 与 `EIATTR` 四类属性、`append_u64_parameter()` 追加隐藏指针参数 | [aiket/isa/elf.py](../../aiket/isa/elf.py) |
| [05 `-lineinfo` 解析、`@OCC` 多区域切分与静态落点预览](05-lineinfo-and-occ-regions.zh.md) | `nvdisasm --print-line-info-inline` 行号映射、`-O3` 循环展开拆出的 `@1/@2` 区域、`reordered`/`loop_mismatch` 告警与静态锚点权衡 | [aiket/isa/lineinfo.py](../../aiket/isa/lineinfo.py)、[aiket/placement/lines.py](../../aiket/placement/lines.py) |
| [06 零编译侵入宏扫描与循环变量 Payload 自动推断](06-macro-scan-and-loop-payloads.zh.md) | `aiket_markers.cuh` 纯编译期零指令宏、沿循环回边逆向识别诱导变量与提前自增 `payload_addend = -1` 补偿 | [aiket_markers.cuh](../../aiket/include/aiket_markers.cuh)、[aiket/placement/lines.py](../../aiket/placement/lines.py) |
| [07 双编译 `U <-> M` 哨兵匹配与操作码指纹对齐](07-sentinel-and-fingerprint-match.zh.md) | `aiket_iket_compat.cuh` `PMTRIG` 哨兵识别、前后上下文操作码指纹打分、贪心二分对齐与 `needs_review` 歧义拦截 | [aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh)、[aiket/placement/match.py](../../aiket/placement/match.py) |

### Part 3：SASS 静态分析与物理安全证明（第 08–12 章）

| 章节 | 核心内容 | 对应源码 |
| :--- | :--- | :--- |
| [08 读懂 SASS 指令与宽操作数语义：`operands.py` 如何精确提取读写集](08-reading-sass-and-operands.zh.md) | 宽访存/张量/描述符多寄存器展开、`HGMMA`/`QGMMA` 白名单、未知指令 fail-closed 与 `nvdisasm --print-life-ranges` 生命表回退 | [aiket/isa/operands.py](../../aiket/isa/operands.py)、[aiket/isa/sm90.py](../../aiket/isa/sm90.py) |
| [09 控制流图（CFG）与 `BSSY` / `BSYNC` / `BREAK` 可达收敛栈](09-sass-cfg-and-convergence.zh.md) | 直接跳转、间接 `BRX`（`EIATTR 0x34`）、`CALL.REL`/`RET.REL` 有限返回匹配与 `BSSY`/`BSYNC`/`BREAK` 显式收敛栈建模 | [aiket/isa/flow.py](../../aiket/isa/flow.py)、[aiket/isa/common.py](../../aiket/isa/common.py) |
| [10 寄存器活性分析与反向数据流不动点迭代](10-liveness-and-fixed-point.zh.md) | `use`/`def` 与带谓词指令不杀死的保守转移、循环回边不动点收敛、Payload 虚拟读注入与 `PC 0x0` 回边特例 | [aiket/isa/flow.py](../../aiket/isa/flow.py)、[aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py) |
| [11 为什么「逻辑死 ≠ 物理可用」：OPEX 控制字、Scoreboard 6 号牌与异步 WGMMA 冒险](11-opex-scoreboard-and-wgmma-hazards.zh.md) | 20-bit OPEX 位域、Scoreboard `SB0..SB5` 读写锁、WGMMA `open`/`committed`、`tensor_fence_uses` 反向栅栏与无屏障异步指令防护 | [aiket/isa/hazards.py](../../aiket/isa/hazards.py)、[aiket/isa/flow.py](../../aiket/isa/flow.py)、[aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py) |
| [12 Hopper `USETMAXREG` Warp 角色配额、末尾保留 GPR 与全谓词借用](12-usetmaxreg-roles-and-predicate-borrow.zh.md) | 路径敏感 `register_budgets()` 状态机、末尾 2 个保留 GPR（`guaranteed_cap - 2`）、记分牌回收、7 谓词全活借用与 ±3 局部窗口微移 | [aiket/isa/roles.py](../../aiket/isa/roles.py)、[aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py) |

### Part 4：二进制拼接、重定位与官方后端（第 13–16 章）

| 章节 | 核心内容 | 对应源码 |
| :--- | :--- | :--- |
| [13 手搓 128-bit SM90 / SM120 SASS 机器码：`aiket/isa/emit.py` 编码器全解](13-encoding-128bit-sass.zh.md) | 128-bit 机器字三段布局、探针编码器与 `ArchSpec` 封装的 SM90/SM120 硬件编码和时序差异 | [aiket/isa/emit.py](../../aiket/isa/emit.py)、[aiket/isa/arch.py](../../aiket/isa/arch.py) |
| [14 Standalone 零原子无外部运行时探针：`INIT`、`RECORD`、`SYNC`、冷 `EXIT` 与环形缓冲](14-standalone-probes-and-ring.zh.md) | Per-warp slab 内存布局、双持久 UR 对、`INIT`/`RECORD`/`SYNC`/冷 `EXIT` 去重、`stop` 线性前提与无分支 3 指令 `ring` 回绕 | [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)、[aiket/timeline/trace_format.py](../../aiket/timeline/trace_format.py) |
| [15 二进制重定位全解析：`pc_map` / `branch_entry_map`、`BRA` / `BSSY`、`CALL.REL` 与 `BRX` 跳转表](15-binary-relocation-bra-call-brx.zh.md) | 双地址映射表、`BRA`/`BSSY`/`CALL.REL`+`MOV`+`RET.REL`/`BRX`+`.nv.constant2` 四类重定位与 ELF 躯壳收尾 | [aiket/isa/common.py](../../aiket/isa/common.py)、[aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)、[aiket/isa/elf.py](../../aiket/isa/elf.py) |
| [16 官方 IKET 兼容后端：`restore_original_compute()` 如何把 `U` 的计算流装回 `M` 的躯壳](16-official-iket-backend.zh.md) | `U + M -> A` 借壳还原、`UR` 缓存 vs `R` 簇地址搬运、观测态 `ELECT` 13 周期规则、`store_retirement_frontier()` 与元数据守恒 | [aiket/restore.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py)、[aiket/native.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/native.py)、[aiket/pipeline.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/pipeline.py) |

### Part 5：运行期拦截、校准与可视化（第 17–20 章）

| 章节 | 核心内容 | 对应源码 |
| :--- | :--- | :--- |
| [17 零代码入侵的秘密：CUPTI C++ 注入器、参数追加改写与内容哈希自动缓存](17-cupti-injection-and-cache.zh.md) | `CUDA_INJECTION64_PATH` 自编译、`EAGER` 模块捕获与 FNV-1a 自动拼接缓存、`kernelParams`/`extra` 双传参改写与多 Rank 落盘 | [aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp)、[aiket/runtime/profile.py](../../aiket/runtime/profile.py) |
| [18 现代 AI 框架实战：Triton / DeepGEMM JIT、CUDA Graph 与 CuTe DSL 适配](18-jit-cuda-graph-and-cute.zh.md) | JIT 子串首锁、Standalone CUDA Graph 拦截与 `include/aiket/graph.hpp` 节点替换、`aiket/cute.py` Host-only MLIR 替换 | [aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp)、[graph.hpp](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/include/aiket/graph.hpp)、[aiket/cute.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/cute.py) |
| [19 多 SM 时钟同步与 26-bit / 32-bit 计数器回绕还原：`AnchorCalibrator` 数学全解](19-sm-clock-calibration-and-wrap.zh.md) | `u32_delta`/`s32_delta` 与 26-bit 增量解卷、`AnchorCalibrator` 分段线性校准与 DVFS 跟踪、多卡 `align_trace_clocks()` 与 `straggler_ratio` | [aiket/timeline/calibration.py](../../aiket/timeline/calibration.py)、[aiket/analysis/decode.py](../../aiket/analysis/decode.py) |
| [20 紧凑二进制存储、零依赖 Protobuf `.pftrace` 渲染与多卡合并](20-compact-binary-pftrace-and-merge.zh.md) | `StandaloneScan` 两遍扫描与 `ring` 环绕展开、18 行纯 Python Perfetto Protobuf 编码器、交叉区间 LIFO 分道与 `show`/`export`/`merge` | [aiket/analysis/decode.py](../../aiket/analysis/decode.py)、[aiket/views/pftrace.py](../../aiket/views/pftrace.py)、[aiket/views/show.py](../../aiket/views/show.py) |

### Part 6：架构扩展、实战读图与 Agent 闭环（第 21–23 章）

| 章节 | 核心内容 | 对应源码 / 资源 |
| :--- | :--- | :--- |
| [21 SM90（Hopper）与 SM120（Blackwell）微架构实测差异及新架构扩展指南](21-sm90-vs-sm120-and-extending.zh.md) | 六大实证差异、三大 `nvdisasm` 不可见硬件冒险（`LDCU`/`STG`/死 `LDC`）与面向 SM100 等新架构的 6 步验证清单 | [aiket/isa/arch.py](../../aiket/isa/arch.py)、[docs/isa_notes/](../isa_notes/README.md) |
| [22 实战案例拆解：像专家一样读懂 FA3 / FlashMLA / KDA 生产 Trace](22-reading-production-traces.zh.md) | 四步读图法，精析 H100 FA3、FlashMLA Dense/Sparse FP8 与 SM120 KDA Triton 实测图，排障速查与区间覆盖率诊断脚本 | [docs/images/](../images/)、[aiket/analysis/decode.py](../../aiket/analysis/decode.py) |
| [23 Code-as-Policy：配合 Coding Agent 做自动化内核优化与规则沉淀闭环](23-agent-optimization-loop.zh.md) | 低 Token 数据接口、`U + M -> A` / `F(M)` vs `F(A)` 规则沉淀验收流程与五条工程铁律 | [AGENTS.md](../../AGENTS.md)、[SKILL.md](../../.agents/skills/optimize-kernel/SKILL.md) |

### 附录

| 章节 | 核心内容 |
| :--- | :--- |
| [99 AIKET 术语表](99-glossary.zh.md) · [English](99-glossary.md) | GPU 执行、插桩与性能测量的中英术语对照，以及 AIKET 采集摘要字段的定义与解释范围 |

---

## 与仓库其他文档的分工

- **[README.md](../../README.md)**：30 秒了解项目定位、核心实测对比图与安装入口。
- **[GETTING_STARTED.md](../../GETTING_STARTED.md)**：面向日常使用的命令速查与端到端示例。
- **[docs/isa_notes/](../isa_notes/README.md)**：面向维护者的 SM90 / SM120 硬件编码、微架构冒险与工具链实证记录。
- **`docs/wiki/`（本手册）**：系统化、人类可读的 23 章原理教程与源码导读。
