# AIKET 技术手册：从零读懂零侵入 GPU 内核级 Tracing

> 语言：**中文** | [English](README.md) | 快速命令参考：[GETTING_STARTED.md](../../GETTING_STARTED.md) | 架构 ISA 笔记：[docs/isa_notes/](../isa_notes/README.md)

本手册面向两类读者：一类是日常编写 CUDA、CuTe 或 Triton 内核、希望看清每个 warp 内部阶段耗时与流水线气泡的 GPU 工程师；另一类是对 GPU 底层 SASS 机器码还不熟悉、但想一步步看懂「二进制无侵入插桩」究竟如何工作的开发者。

手册借鉴教程书的写法，每一章都先用生活化的类比建立直觉，再落地到本仓库真实的源代码、SASS 指令片段与可验证输出，没有架空示例。如果你只想在 5 分钟内跑出第一条 trace，可以直接跳到 [GETTING_STARTED.md](../../GETTING_STARTED.md) 或本手册 [第 02 章](02-setup-and-first-trace.zh.md)；如果你想深入理解并扩展 AIKET，建议按顺序通读。

---

## 阅读路线

| 你当前的诉求 | 推荐阅读顺序 |
| :--- | :--- |
| **只想快速上手追踪自己的 CUDA / Triton 内核** | [01](01-intro.zh.md) → [02](02-setup-and-first-trace.zh.md) → [03](03-tracing-modes.zh.md) → [13](13-reading-production-traces.zh.md) |
| **想搞懂 AIKET 如何做到 `+0` GPR 与低扰动** | [04](04-cubin-and-lineinfo.zh.md) → [05](05-line-mapping-and-payloads.zh.md) → [06](06-sass-cfg-and-liveness.zh.md) → [07](07-hazards-roles-and-zero-gpr.zh.md) → [08](08-standalone-splicing.zh.md) |
| **想研究运行时注入、时钟校准与 `.pftrace` 格式** | [10](10-cupti-injection-and-cache.zh.md) → [11](11-clock-calibration-and-pftrace.zh.md) |
| **想为新 GPU 架构（如 SM100）扩展后端** | [06](06-sass-cfg-and-liveness.zh.md) → [07](07-hazards-roles-and-zero-gpr.zh.md) → [12](12-sm90-vs-sm120-and-extending.zh.md) → [docs/isa_notes/](../isa_notes/README.md) |
| **想让 Coding Agent 自动分析 trace 并优化内核** | [11](11-clock-calibration-and-pftrace.zh.md) → [13](13-reading-production-traces.zh.md) → [14](14-agent-optimization-loop.zh.md) |

---

## 全书目录与源码映射

### Part 1：起步与心智模型

| 章节 | 核心内容 | 对应源码 / 资源 |
| :--- | :--- | :--- |
| [01 为什么需要内核内细粒度 Tracing](01-intro.zh.md) | 从 SM/CTA/Warp 讲起，`nsys`/`ncu` 的观测盲区、源码插桩为何会扭曲内核，以及 AIKET 的二进制拼接思路与 H100 FA3 实测对比 | [README.md](../../README.md)、[aiket_vs_iket_fa3_h100.png](../images/aiket_vs_iket_fa3_h100.png) |
| [02 环境搭建与第一个 Trace](02-setup-and-first-trace.zh.md) | 安装、编译并运行内置 `mla_decode` 示例，认识 4 件套默认产物与 `aiket show` / `aiket export` / `aiket.load_trace` | [examples/mla_decode/](../../examples/mla_decode/README.md)、[aiket/__main__.py](../../aiket/__main__.py) |
| [03 三种接入方式如何选](03-tracing-modes.zh.md) | 零改动行号（Option 1）、零编译侵入宏（Option 2）、兼容 `iket-cuda` 宏（Option 3）的完整对比与选型清单 | [aiket_markers.cuh](../../aiket/include/aiket_markers.cuh)、[aiket_iket_compat.cuh](../../aiket/include/aiket_iket_compat.cuh) |

### Part 2：前端——源码如何精确落到 SASS PC

| 章节 | 核心内容 | 对应源码 |
| :--- | :--- | :--- |
| [04 Cubin ELF 结构与 `-lineinfo` 解析](04-cubin-and-lineinfo.zh.md) | `.text.<kernel>`、`EIATTR`、常量 bank、参数表布局，以及编译器循环展开后 `@OCC` 多区域的成因 | [aiket/elf.py](../../aiket/elf.py)、[aiket/lineinfo.py](../../aiket/lineinfo.py) |
| [05 源码行号映射、循环变量推断与哨兵匹配](05-line-mapping-and-payloads.zh.md) | 如何自动推断循环变量寄存器（如 `UR4` / `UR4 - 1`）、双编译 `U <-> M` 哨兵对齐与 `needs_review` 拦截保护 | [aiket/lines.py](../../aiket/lines.py)、[aiket/match.py](../../aiket/match.py) |

### Part 3：静态分析与零侵入 SASS 拼接核心

| 章节 | 核心内容 | 对应源码 |
| :--- | :--- | :--- |
| [06 SASS 指令语义、控制流与活性分析](06-sass-cfg-and-liveness.zh.md) | 指令读写效果、CFG 构建、`BSSY`/`BSYNC`/`BREAK` 收敛、`BRX` 跳表与寄存器活性分析 | [aiket/operands.py](../../aiket/operands.py)、[aiket/flow.py](../../aiket/flow.py) |
| [07 硬件冒险、Warp 角色与零额外寄存器分配](07-hazards-roles-and-zero-gpr.zh.md) | 逻辑死寄存器为何不等于物理可用、Scoreboard 与异步 WGMMA hold、Hopper `USETMAXREG` 动态配额、全 predicate 借用 | [aiket/hazards.py](../../aiket/hazards.py)、[aiket/roles.py](../../aiket/roles.py) |
| [08 Standalone SM-Clock 探针拼接与重定位](08-standalone-splicing.zh.md) | `INIT` / `EVENT` / `SYNC` / `EXIT` 探针汇编拆解、无额外 GPR 的 `ring` 环形缓冲区与分支/子调用重定位 | [aiket/standalone.py](../../aiket/standalone.py)、[aiket/isa/emit.py](../../aiket/isa/emit.py)、[aiket/trace_format.py](../../aiket/trace_format.py) |
| [09 官方 IKET 优化后端（`U + M -> A`）](09-official-iket-backend.zh.md) | 如何把官方 `M.cubin` 的记录点搬回干净的 `U.cubin`，何时拒绝变换，以及 `examples/affine/` 端到端走读 | [aiket/restore.py](../../aiket/restore.py)、[aiket/native.py](../../aiket/native.py)、[aiket/pipeline.py](../../aiket/pipeline.py) |

### Part 4：运行时注入、时钟校准与可视化

| 章节 | 核心内容 | 对应源码 |
| :--- | :--- | :--- |
| [10 零 Trampoline CUPTI 注入与缓存机制](10-cupti-injection-and-cache.zh.md) | 业务代码免改 launch 的实现原理、参数追加、SHA-256 缓存防陈旧复用、CUDA Graph 与 CuTe 绑定 | [aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp)、[aiket/profile.py](../../aiket/profile.py)、[aiket/cute.py](../../aiket/cute.py)、[graph.hpp](../../include/aiket/graph.hpp) |
| [11 跨 SM 时钟校准、紧凑二进制与 Perfetto `.pftrace`](11-clock-calibration-and-pftrace.zh.md) | `SR_CLOCKLO` vs `SR_GLOBALTIMER`（32 ns 量化台阶）、26-bit wrap 解缠、流式 `summary.json`、`aiket.load_trace`、零依赖 `.pftrace` 与多卡 `aiket merge` | [aiket/calibration.py](../../aiket/calibration.py)、[aiket/decode.py](../../aiket/decode.py)、[aiket/pftrace.py](../../aiket/pftrace.py)、[aiket/show.py](../../aiket/show.py) |

### Part 5：跨架构、实战读图与 Agent 闭环

| 章节 | 核心内容 | 对应源码 / 资源 |
| :--- | :--- | :--- |
| [12 Hopper (SM90) 与 Blackwell (SM120) 差异及扩展指南](12-sm90-vs-sm120-and-extending.zh.md) | `ArchSpec` 抽象、`ULDC` vs `LDCU`、常量 bank 偏移、`UR63–UR254`、`STG` stall、`regs=255` 限制与新架构接入清单 | [aiket/isa/arch.py](../../aiket/isa/arch.py)、[docs/isa_notes/](../isa_notes/README.md) |
| [13 实战案例拆解：读懂 FA3 / FlashMLA / KDA Trace](13-reading-production-traces.zh.md) | 基于 6 张真实 H100 / SM120 trace 图，拆解 warp 分工错峰、生产者饥饿、HBM 尾延迟与常见异常排查 | [docs/images/](../images/) |
| [14 配合 Coding Agent 做自动化内核优化闭环](14-agent-optimization-loop.zh.md) | Code-as-Policy 分工、低 Token 反馈接口（`summary.json` + `load_trace`）、`optimize-iket` Skill 与端到端优化闭环 | [SKILL.md](../../.agents/skills/optimize-iket/SKILL.md)、[AGENTS.md](../../AGENTS.md) |

### 附录

| 章节 | 核心内容 |
| :--- | :--- |
| [99 GPU 底层与 AIKET 术语速查表](99-glossary.zh.md) | SM、CTA、Warp、Warpgroup、SASS、GPR、UR、Predicate、Scoreboard、WGMMA、TMA、`USETMAXREG`、`CS2R`、`EIATTR`、`.pftrace` 等通俗解释与精准定义 |

---

## 与仓库其他文档的分工

- **[README.md](../../README.md)**：30 秒了解项目定位、核心实测对比图与安装入口。
- **[GETTING_STARTED.md](../../GETTING_STARTED.md)**：面向日常使用的命令速查与端到端示例。
- **[docs/isa_notes/](../isa_notes/README.md)**：面向维护者的 SM90 / SM120 硬件编码、微架构冒险与工具链实证记录。
- **`docs/wiki/`（本手册）**：系统化、人类可读的原理教程与源码导读。
