# 99 GPU 底层与 AIKET 术语速查表

> 语言：**中文** | [English](99-glossary.md) | [目录首页](README.zh.md)
>
> **本页用途**：按主题速查本手册 23 章与 AIKET 源码中出现的所有 GPU 硬件、SASS 汇编、CUDA 工具链与追踪领域术语。每一条都给出「一句大白话 + 精确技术定义 + 关联章节」。

---

## 一、GPU 执行层级与硬件单元

| 术语 | 一句大白话 | 精确定义 | 关联章节 |
| :--- | :--- | :--- | :---: |
| **SM**（Streaming Multiprocessor） | GPU 里一间独立的「后厨」 | GPU 的基本多核计算单元（H100 有 132 个 SM，RTX PRO 6000D 有 156 个 SM），拥有独立的寄存器文件、共享内存、指令发射器和局部周期时钟 | [01](01-intro.zh.md)、[19](19-sm-clock-calibration-and-wrap.zh.md) |
| **CTA**（Cooperative Thread Array） | 派给一间后厨的一张「订单」 | CUDA 编程中的 Thread Block（线程块）；同一 CTA 内的线程可共享 SMEM 并执行 `__syncthreads()` | [01](01-intro.zh.md)、[14](14-standalone-probes-and-ring.zh.md) |
| **Warp** | 32 人一组的「基本作业小队」 | NVIDIA GPU 硬件调度的最小执行单元，固定包含 32 个线程（Lane `0..31`），自 Volta 独立线程调度（ITS）起每次由当前活跃子集参与执行同一条指令 | [01](01-intro.zh.md) |
| **Warpgroup（WG）** | 4 个 warp 组成的 128 人「大班组」 | Hopper（SM90）引入的 4 个连续 warp（128 线程）协同单位，是 WGMMA 异步张量指令和 `USETMAXREG` 动态配额的最小分配粒度 | [01](01-intro.zh.md)、[11](11-opex-scoreboard-and-wgmma-hazards.zh.md)、[12](12-usetmaxreg-roles-and-predicate-borrow.zh.md) |
| **Cluster** | 几间相邻后厨组成的「联排厨房」 | Hopper 起支持的 Thread Block Cluster（如 FlashMLA Sparse 的 `2×1` Cluster），Cluster 内不同 CTA 可通过分布式共享内存（DSMEM）直接交换数据 | [22](22-reading-production-traces.zh.md)、[16](16-official-iket-backend.zh.md) |
| **TMA**（Tensor Memory Accelerator） | 专门跑腿搬运多维张量的「传送带」 | Hopper 起内置的硬件异步张量搬运引擎（`UTMALDG` / `UTMASTG`），由单个选举线程发射即可在全局内存（Global）与共享内存（SMEM）之间双向异步搬运多维张量块 | [01](01-intro.zh.md)、[22](22-reading-production-traces.zh.md) |
| **WGMMA / HGMMA / QGMMA / QMMA** | 大火猛炒的矩阵灶台 | Hopper Warpgroup 级异步 Tensor Core 矩阵乘累加指令（`HGMMA` / `QGMMA`，走独立队列 `gsb0`，需 `WARPGROUP.DEPBAR.LE` 等待）；Blackwell SM120 另增 warp 级块缩放 `QMMA`（走普通记分牌） | [08](08-reading-sass-and-operands.zh.md)、[11](11-opex-scoreboard-and-wgmma-hazards.zh.md)、[21](21-sm90-vs-sm120-and-extending.zh.md) |

---

## 二、寄存器、指令集与二进制格式

| 术语 | 一句大白话 | 精确定义 | 关联章节 |
| :--- | :--- | :--- | :---: |
| **SASS** | GPU 真正执行的原生机器汇编 | NVIDIA GPU 的底层硬件指令集架构（区别于虚拟中间表示 PTX）；在 SM90/SM120 上每条指令定长 128 bit（16 字节，含 21-bit 控制字 OPEX） | [08](08-reading-sass-and-operands.zh.md)、[13](13-encoding-128bit-sass.zh.md) |
| **OPEX（调度控制字）** | 粘在每条指令高位的「交通信号灯」 | 128-bit SASS 指令的 bits `105..125`（共 21 bit），编码 `stall`（4b）、`!yield`（1b）、`write_barrier`（3b）、`read_barrier`（3b）、`wait_mask`（6b）与 `reuse`（4b） | [11](11-opex-scoreboard-and-wgmma-hazards.zh.md)、[13](13-encoding-128bit-sass.zh.md) |
| **Cubin** | 编译好的 GPU ELF 二进制可执行文件 | `nvcc` 或 Triton JIT 生成的 CUDA Binary（ELF64 格式），内含 `.text.<kernel>` 机器码段、`.nv.info` / `.nv.info.<kernel>` 属性段、`.nv.constant0/2` 常量段，启用 `-lineinfo` 等调试选项时另含行号表段 | [04](04-cubin-elf-and-params.zh.md) |
| **GPR（`R0..R254`、`RZ`）** | 每个线程私有的「小工作台」 | General-Purpose Register，32-bit 每线程通用寄存器；`RZ` 为恒零寄存器。单线程上限 255，SM90/SM120 实证保留名义配额的末尾 2 个编号不作借用 | [08](08-reading-sass-and-operands.zh.md)、[12](12-usetmaxreg-roles-and-predicate-borrow.zh.md) |
| **UR / UGPR（`UR0..UR62` / `UR254`、`URZ`）** | 全 warp 32 人共用的「小白板」 | Uniform Register，32-bit 每 warp 标量寄存器。SM90 为 `UR0..UR62`（`URZ = 63`），SM120 可编码范围扩至 `UR0..UR254`（`URZ = 255`），Standalone 用 `UR0..UR61` 零 GPR 驻留 `ur_base` / `ur_cursor` | [13](13-encoding-128bit-sass.zh.md)、[14](14-standalone-probes-and-ring.zh.md)、[21](21-sm90-vs-sm120-and-extending.zh.md) |
| **Predicate（`P0..P6`、`PT` / `UP0..UP6`、`UPT`）** | 控制指令「做还是不做」的布尔开关 | 谓词寄存器，写在指令前（如 `@P0 STG.E`）实现无分支条件执行；`PT`/`UPT` 恒为真。7 谓词全活时 AIKET 通过 `SEL` + `ISETP` 零 GPR 临时借用 | [10](10-liveness-and-fixed-point.zh.md)、[12](12-usetmaxreg-roles-and-predicate-borrow.zh.md) |
| **`USETMAXREG`** | 班组之间互相「借/还工作台」 | Hopper 动态寄存器重分配指令（PTX `setmaxnreg`）：Producer 用 `DEALLOC` 释放多余 GPR，Consumer 用 `TRY_ALLOC` + 重试循环动态扩容 | [12](12-usetmaxreg-roles-and-predicate-borrow.zh.md) |
| **Scoreboard（记分牌屏障 `SB0..SB5`）** | 餐厅的「取餐叫号牌」 | OPEX 里的 6 组硬件依赖屏障：`write_barrier` 锁写入、`read_barrier` 锁源读、`wait_mask` 阻塞后续消费者直到号牌归还 | [11](11-opex-scoreboard-and-wgmma-hazards.zh.md)、[21](21-sm90-vs-sm120-and-extending.zh.md) |
| **`BSSY` / `BSYNC` / `BREAK`** | 分叉路口的「绑定、集合与跳出」 | 现代 NVIDIA GPU 显式收敛同步指令：`BSSY` 绑定收敛目标、`BSYNC` 在屏障处重新收敛、`BREAK` 离开收敛集合；AIKET CFG 对可达 `BSSY` 绑定取并集并保守补齐 `BSYNC` 边，遇未解析绑定即报错 | [09](09-sass-cfg-and-convergence.zh.md)、[15](15-binary-relocation-bra-call-brx.zh.md) |
| **`BRX` / `CALL.REL.NOINC` / `RET.REL.NODEC`** | 查表间接跳转与相对无栈调用 | `BRX` 按寄存器位移跳转，AIKET 仅核准前置 `LDC c[0x2]` 跳表并与 `EIATTR 0x34` 核对的常规形态；`CALL.REL.NOINC` / `RET.REL.NODEC` 仅核准配合同块 `MOV imm32` 的相对调用形态 | [09](09-sass-cfg-and-convergence.zh.md)、[15](15-binary-relocation-bra-call-brx.zh.md) |
| **`EIATTR`** | 藏在 `.nv.info` 里的「二进制说明书」 | ELF Info Attributes，分全局 `.nv.info`（如 `EIATTR_REGCOUNT 0x2F`）与每内核 `.nv.info.<kernel>`（如参数表 `0x17`/`0x45`、间接跳转目标 `0x34`） | [04](04-cubin-elf-and-params.zh.md)、[15](15-binary-relocation-bra-call-brx.zh.md) |
| **`-lineinfo` 与 `@OCC`** | 机器码目录索引与同行出现区域 | `-lineinfo` 在不牺牲 `-O3` 优化的前提下往 cubin 写入行号表；同一源码行被展开或内联到多段不连续 PC 时，AIKET 按出现顺序编号为 `@1`、`@2`… | [05](05-lineinfo-and-occ-regions.zh.md) |
| **`LDCU` vs `ULDC`** | SM120 升级版的统一常量加载 | SM90 用 `ULDC`（`0x7AB9`），SM120 改用 `LDCU`（`0x77AC`）且在实卡上要求与后续 `wait_mask` 之间至少留足 6 周期布防延迟 | [13](13-encoding-128bit-sass.zh.md)、[21](21-sm90-vs-sm120-and-extending.zh.md) |

---

## 三、时钟、采集与 AIKET 专用概念

| 术语 | 一句大白话 | 精确定义 | 关联章节 |
| :--- | :--- | :--- | :---: |
| **`SR_CLOCKLO`** | 每间后厨墙上的「高精度秒表」 | SM 局部 32-bit 时钟周期计数器，单周期精度（~0.5–0.7 ns），通过 `CS2R.32` 读取；不同 SM 起点不同，需通过 `AnchorCalibrator` 线性校准 | [14](14-standalone-probes-and-ring.zh.md)、[19](19-sm-clock-calibration-and-wrap.zh.md) |
| **`SR_GLOBALTIMER`** | 全餐厅统一的「挂钟」 | 全 GPU 统一的 64-bit 纳秒时间戳，跨 SM 对齐但步长视架构较粗且占偶对 GPR；在 **Standalone** 模式下仅在 `INIT`、`EXIT` 和可选内联 `SYNC` 锚点采集它用来校准 `SR_CLOCKLO` | [14](14-standalone-probes-and-ring.zh.md)、[19](19-sm-clock-calibration-and-wrap.zh.md) |
| **U / M / A 与 `F(M)` / `F(A)`** | 原版 / 标记版 / 候选版及其运行态 | **官方 IKET 后端**：`U` = 未插桩原版，`M` = 普通 IKET 标记版，`A` = 还原优化候选，`F(M)` / `F(A)` = 经官方 collector 打补丁后的实际可执行体；**Standalone 后端**则直接从 `U` 拼接产出 `patched.cubin` | [01](01-intro.zh.md)、[07](07-sentinel-and-fingerprint-match.zh.md)、[16](16-official-iket-backend.zh.md)、[23](23-agent-optimization-loop.zh.md) |
| **Binary Splicing（二进制拼接）** | 不动源码、直接往编译好的机器码里「插针」 | AIKET 的核心变换：在干净 `U.cubin` 的目标 PC 处缝入 128-bit 探针指令，同时重定位分支/调用/跳表并同步修补 ELF 元数据 | [13](13-encoding-128bit-sass.zh.md)、[14](14-standalone-probes-and-ring.zh.md)、[15](15-binary-relocation-bra-call-brx.zh.md) |
| **`pc_map` vs `branch_entry_map`** | 原指令地址表 vs 跳转落点表 | `pc_map[old_pc]` 指向原指令本体新 PC；`branch_entry_map[old_pc]` 指向该 PC 前的事件探针入口（特例 `branch_entry_map[0]` 跳过 `INIT`） | [10](10-liveness-and-fixed-point.zh.md)、[15](15-binary-relocation-bra-call-brx.zh.md) |
| **CUPTI 零 Trampoline 注入** | 截胡启动请求、透明换掉内核文件 | `libaiket_inject.so` 通过 CUPTI Driver API 回调拦截 `cuLaunchKernel`/`Ex`/`cuGraphAddKernelNode`，替换为 `patched.cubin` 并追加隐藏的 `trace_buf` 参数 | [17](17-cupti-injection-and-cache.zh.md)、[18](18-jit-cuda-graph-and-cute.zh.md) |
| **Payload** | 贴在时间戳上的「业务标签」 | 随单次事件记录写入的 32-bit 整数（例如循环迭代号 `kv = 0..7` 或请求 ID），可由 AIKET 自动沿循环回边推断寄存器 | [06](06-macro-scan-and-loop-payloads.zh.md)、[14](14-standalone-probes-and-ring.zh.md) |
| **Ring Mode（`--overflow-mode ring`）** | 循环覆盖的「行车记录仪」 | 固定容量的每 warp 环形缓冲模式，用 3 条无分支统一指令（1 额外 UR + 1 额外 UP，0 额外 GPR）实现回绕，退出时在 `+0x1C` 写 `ring_head_offset` | [14](14-standalone-probes-and-ring.zh.md)、[20](20-compact-binary-pftrace-and-merge.zh.md) |
| **`trace.bin` / `summary.json` / `.pftrace`** | 原始留存缓冲 / 紧凑摘要 / 交互时间线 | **Standalone 产物**：`trace.bin` 保存设备实际留存的原始 per-warp 缓冲（受 `stop` 容量上限或 `ring` 覆盖窗口约束，未压缩支持只读 `mmap`）；`summary.json` 是 Agent/终端快读的紧凑摘要；`.pftrace` 是零依赖流式导出的 Perfetto Protobuf 时间线 | [02](02-setup-and-first-trace.zh.md)、[20](20-compact-binary-pftrace-and-merge.zh.md) |
| **Code-as-Policy** | Agent 探索规则、确定性代码执行规则 | AIKET 的架构哲学：由 Agent 解决源码语义与新边角问题，验证通过的通用策略沉淀进确定性 Python/C++ 代码并配单测，不让 Agent 逐核手写汇编 | [01](01-intro.zh.md)、[23](23-agent-optimization-loop.zh.md) |
