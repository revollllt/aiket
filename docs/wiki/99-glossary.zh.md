# 99 GPU 底层与 AIKET 术语速查表

> 语言：**中文** | [English](99-glossary.md) | [目录首页](README.zh.md)
>
> **本页用途**：按主题速查本手册和 AIKET 源码中出现的所有 GPU 硬件、SASS 汇编、CUDA 工具链与追踪领域术语。每一条都给出「一句大白话 + 精确技术定义 + 关联章节」。

---

## 一、GPU 执行层级与硬件单元

| 术语 | 一句大白话 | 精确定义 | 关联章节 |
| :--- | :--- | :--- | :---: |
| **SM**（Streaming Multiprocessor） | GPU 里一间独立的「后厨」 | GPU 的基本多核计算单元（H100 有 132 个 SM，RTX PRO 6000D 有 156 个 SM），拥有独立的寄存器文件、共享内存、指令发射器和局部周期时钟 | [01](01-intro.zh.md) |
| **CTA**（Cooperative Thread Array） | 派给一间后厨的一张「订单」 | CUDA 编程中的 Thread Block（线程块）；同一 CTA 内的线程可共享 SMEM 并执行 `__syncthreads()` | [01](01-intro.zh.md) |
| **Warp** | 步调完全一致的 32 人「作业小队」 | NVIDIA GPU 硬件调度的最小执行单元，固定包含 32 个线程（Lane `0..31`），锁步执行同一条 SASS 指令 | [01](01-intro.zh.md) |
| **Warpgroup（WG）** | 4 个 warp 组成的 128 人「大班组」 | Hopper（SM90）引入的 4 个连续 warp（128 线程）协同单位，是 WGMMA 异步张量指令和 `USETMAXREG` 动态配额的最小分配粒度 | [01](01-intro.zh.md)、[07](07-hazards-roles-and-zero-gpr.zh.md) |
| **Cluster** | 几间相邻后厨组成的「联排厨房」 | Hopper 起支持的 Thread Block Cluster（如 FlashMLA Sparse 的 `2×1` Cluster），Cluster 内不同 CTA 可通过分布式共享内存（DSMEM）直接交换数据 | [13](13-reading-production-traces.zh.md) |
| **TMA**（Tensor Memory Accelerator） | 专门跑腿搬运多维张量的「传送带」 | Hopper 起内置的硬件异步张量搬运引擎（对应 SASS `UTMALDG` / `UTMASTG`），由单个选举线程发射即可把多维块从 HBM 搬进 SMEM | [01](01-intro.zh.md)、[13](13-reading-production-traces.zh.md) |
| **WGMMA / HGMMA / QGMMA** | 大火猛炒的异步矩阵灶台 | Hopper Warpgroup 级异步 Tensor Core 矩阵乘累加指令（FP16/BF16 常编码为 `HGMMA`，FP8 常编码为 `QGMMA`），发射后与标量指令异步并行，需靠 `WARPGROUP.DEPBAR.LE` 等待完成 | [07](07-hazards-roles-and-zero-gpr.zh.md)、[13](13-reading-production-traces.zh.md) |

---

## 二、寄存器、指令集与二进制格式

| 术语 | 一句大白话 | 精确定义 | 关联章节 |
| :--- | :--- | :--- | :---: |
| **SASS** | GPU 真正执行的原生机器汇编 | NVIDIA GPU 的底层硬件指令集架构（区别于虚拟中间表示 PTX）；在 SM90/SM120 上每条指令宽 128 bit（16 字节，含控制字 OPEX） | [06](06-sass-cfg-and-liveness.zh.md)、[08](08-standalone-splicing.zh.md) |
| **Cubin** | 编译好的 GPU ELF 二进制可执行文件 | `nvcc` 或 Triton JIT 生成的 CUDA Binary（ELF 格式），内含 `.text.<kernel>` 机器码段、`.nv.info` 属性段、常量段与 `-lineinfo` 调试行号段 | [04](04-cubin-and-lineinfo.zh.md) |
| **GPR（`R0..R254`、`RZ`）** | 每个线程私有的「小工作台」 | General-Purpose Register，32-bit 每线程通用寄存器；`RZ` 为恒零寄存器。单线程上限 255 个，超限会触发 Local Memory 栈溢出（Spill） | [06](06-sass-cfg-and-liveness.zh.md)、[07](07-hazards-roles-and-zero-gpr.zh.md) |
| **UR / UGPR（`UR0..UR62` / `UR254`、`URZ`）** | 全 warp 32 人共用的「小白板」 | Uniform Register，32-bit 每 warp 标量寄存器。SM90 最多 `UR0..UR62`（`URZ = 63`），SM120 扩展至 `UR0..UR254`（`URZ = 255`） | [08](08-standalone-splicing.zh.md)、[12](12-sm90-vs-sm120-and-extending.zh.md) |
| **Predicate（`P0..P6`、`PT` / `UP0..UP6`、`UPT`）** | 控制指令「做还是不做」的布尔开关 | 谓词寄存器，写在指令前（如 `@P0 STG.E`）实现无分支条件执行；`PT`/`UPT` 恒为真 | [06](06-sass-cfg-and-liveness.zh.md)、[07](07-hazards-roles-and-zero-gpr.zh.md) |
| **`USETMAXREG`** | 班组之间互相「借/还工作台」 | Hopper 动态寄存器重分配指令（PTX `setmaxnreg`）：Producer 班组用 `DEALLOC` 释放多余 GPR 给池子，Consumer 班组用 `TRY_ALLOC` 扩容到更高配额（如 232/240） | [07](07-hazards-roles-and-zero-gpr.zh.md) |
| **Scoreboard（记分牌屏障 `SB0..SB5`）** | 餐厅的「取餐叫号牌」 | 每条 SASS 控制字里的 6 组硬件依赖屏障：`write_barrier` 标记写入完成、`read_barrier` 标记源寄存器已读取、`wait_mask` 阻塞后续消费者直到对应号牌归还 | [07](07-hazards-roles-and-zero-gpr.zh.md)、[12](12-sm90-vs-sm120-and-extending.zh.md) |
| **`BSSY` / `BSYNC` / `BREAK`** | 分叉路口的「集合点」 | 现代 NVIDIA GPU 显式维护线程发散（Divergence）后重新收敛的同步栈指令；AIKET 的 CFG 分析必须正确跟踪它们的配对与复用 | [06](06-sass-cfg-and-liveness.zh.md) |
| **`BRX`** | 查表跳转（`switch-case` 的机器码） | 间接跳转指令，从 `.nv.constant2` 常量表读取目标偏移；AIKET 通过 `EIATTR 0x34` 解析所有合法跳转目标并同步重定位常量表 | [06](06-sass-cfg-and-liveness.zh.md)、[08](08-standalone-splicing.zh.md) |
| **`EIATTR`** | 藏在 `.nv.info` 里的「二进制说明书」 | ELF Info Attributes，记录内核参数表（`KPARAM_INFO` / `KPARAM_INFO_V2`）、寄存器映射（`INSTR_REG_MAP`）、间接跳转目标（`0x34`）等驱动加载必填元数据 | [04](04-cubin-and-lineinfo.zh.md) |
| **`-lineinfo`** | 机器码与源码行号的「目录索引」 | `nvcc` 编译选项（Triton 默认开启），在不牺牲 `-O3` 优化的前提下往 cubin 写入轻量行号表，供 `nvdisasm --print-line-info-inline` 解析 | [04](04-cubin-and-lineinfo.zh.md)、[05](05-line-mapping-and-payloads.zh.md) |

---

## 三、时钟、采集与 AIKET 专用概念

| 术语 | 一句大白话 | 精确定义 | 关联章节 |
| :--- | :--- | :--- | :---: |
| **`SR_CLOCKLO`** | 每间后厨墙上的「高精度秒表」 | SM 局部 32-bit 时钟周期计数器，单周期精度（H100 上约 `0.56 ns`），通过 `CS2R.32` 读取；不同 SM 之间零点不同，需线性校准 | [08](08-standalone-splicing.zh.md)、[11](11-clock-calibration-and-pftrace.zh.md) |
| **`SR_GLOBALTIMER`** | 全餐厅统一的「挂钟」（但只有 32 ns 刻度） | 全 GPU 统一的 64-bit 纳秒时间戳，跨 SM 对齐；在 Hopper 上步进粒度为 `32 ns`，AIKET 仅在入口、退出和可选 `SYNC` 锚点读取它用来校准 `SR_CLOCKLO` | [01](01-intro.zh.md)、[11](11-clock-calibration-and-pftrace.zh.md) |
| **U / M / A** | 原版 / 带宏版 / 拼接优化版 | `U` = 未插桩的原版 `U.cubin`；`M` = 带 `iket-cuda` 宏（对接官方 IKET Profiler）或哨兵指令的 `M.cubin`；`A` = AIKET 拼接优化后产出的候选 cubin | [01](01-intro.zh.md)、[09](09-official-iket-backend.zh.md) |
| **Binary Splicing（二进制拼接）** | 不动源码、直接往编译好的机器码里「插针」 | AIKET 的核心变换：在干净 `U.cubin` 的目标 PC 处插入探针指令，同时重定位所有分支/调用/跳表并修补 ELF 元数据 | [08](08-standalone-splicing.zh.md) |
| **CUPTI 零 Trampoline 注入** | 截胡启动请求、透明换掉内核文件 | `libaiket_inject.so` 通过 CUPTI Driver API 回调拦截 `cuLaunchKernel`，把原函数替换成 `patched.cubin` 并追加隐藏的 `trace_buf` 参数，业务代码无需改写 launch | [10](10-cupti-injection-and-cache.zh.md) |
| **Payload** | 贴在时间戳上的「业务标签」 | 随单次事件记录写入的 32-bit 整数（例如循环迭代号 `kv = 0..7` 或请求 ID），便于在 trace 里区分不同轮次 | [05](05-line-mapping-and-payloads.zh.md) |
| **Ring Mode（`--overflow-mode ring`）** | 循环覆盖的「行车记录仪」 | 固定容量的每 warp 环形缓冲模式，用 1 个额外 UR 和 1 个额外 UP（0 额外 GPR）实现，适合迭代次数未知或超长的循环 | [08](08-standalone-splicing.zh.md) |
| **`trace.bin` / `summary.json` / `.pftrace`** | 原始底片 / 3 KB 体检报告 / 交互时间线 | `trace.bin` 是 100% 无损的原始二进制缓冲；`summary.json` 是 Agent/终端秒读的紧凑摘要；`.pftrace` 是流式导出的 Perfetto 原生二进制 protobuf 时间线 | [02](02-setup-and-first-trace.zh.md)、[11](11-clock-calibration-and-pftrace.zh.md) |
| **Code-as-Policy** | Agent 探索规则、确定性代码执行规则 | AIKET 的架构哲学：由 Agent 解决源码语义与新边角问题，验证通过的通用策略沉淀进确定性 Python/C++ 代码并配单测，不让 Agent 逐核手写汇编 | [01](01-intro.zh.md)、[14](14-agent-optimization-loop.zh.md) |
