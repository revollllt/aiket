# 99 AIKET 术语表

[English](99-glossary.md) · [技术手册](README.zh.md) · [入门指南](../../GETTING_STARTED.md)

[执行模型](#1-执行模型) · [存储、计算与同步](#2-存储计算与同步) · [指令与二进制文件](#3-指令与二进制文件) · [插桩与追踪](#4-插桩与追踪) · [性能测量](#5-性能测量) · [名称与文件](#6-aiket-名称与文件) · [采集摘要字段](#7-采集摘要字段)

编写文档、解释采集结果或为新指标命名时，优先使用下表中的术语。前五节给出通用术语及其在 AIKET 中的用法，最后两节解释项目名称、文件和字段。

- 首次使用缩写时给出全称。中文没有通行译名时保留英文，用一句话说明含义。
- 命令、助记符和 JSON 字段保留原样。解释指标时写清观测对象、时间范围、单位和分母。
- 区分直接观测、计算结果和性能推断。例如，写「未记录到复制事件」比推断「CTA 空闲」更准确。
- 使用「零侵入」时明确说明已验证的性质，例如「无需修改源码」「无需重新编译」或「通用寄存器数量不变」。运行时开销需单独报告。

## 1. 执行模型

执行单元的定义参见 [CUDA 编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)，指令的作用范围参见 [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。

| 中文 | English | 定义与用法 |
| --- | --- | --- |
| 内核 | kernel | 由一个线程网格执行的设备函数。同一内核可以多次启动。 |
| 内核启动 | kernel launch | 在特定网格、线程块大小和流上启动内核的一次操作。报告测量结果时应说明采集的是哪一次启动。 |
| 线程网格 | grid | 一次内核启动包含的全部线程块。网格各维的大小以线程块为单位。 |
| 线程块（CTA） | thread block / cooperative thread array (CTA) | CUDA 中的 thread block 对应 PTX 中的 CTA。块内线程可以使用共享内存并进行同步。 |
| 线程块簇 | thread block cluster | 可协同调度的一组线程块。簇内线程块可以同步并访问分布式共享内存。 |
| 线程束（warp） | warp | 同一线程块内的 32 个线程。执行某条指令时可能只有部分线程参与。 |
| 线程束内的线程位置（lane） | lane | 线程在线程束内的位置，编号为 0 至 31。 |
| 线程束组（warpgroup） | warpgroup | 同一 CTA 内连续的 4 个线程束，第一个线程束的编号是 4 的倍数。 |
| 流式多处理器（SM） | streaming multiprocessor (SM) | 容纳驻留线程块的 GPU 执行单元。SM 编号与 `sm_90` 这类编译目标含义不同。 |
| 驻留 | residency | 线程块占用某个 SM 上的资源。多个线程块可以同时驻留在同一 SM 上。 |
| 占用率 | occupancy | 每个 SM 的驻留线程束数与硬件支持的最大驻留线程束数之比。应注明理论占用率或实际占用率。 |
| 线程束分工（warp specialization） | warp specialization | 同一 CTA 中的不同线程束承担不同任务，例如加载数据块和执行计算。 |

## 2. 存储、计算与同步

参见 [Hopper 调优指南](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)和 [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。

| 中文 | English | 定义与用法 |
| --- | --- | --- |
| 全局内存 | global memory | 所有线程都能访问的设备地址空间。全局加载可能命中缓存，不能据此认定发生了显存读取。 |
| 共享内存 | shared memory (SMEM) | 分配给线程块的片上存储。支持分布式共享内存时，同簇的其他线程块也可访问。 |
| 数据块（tile） | tile | 一次处理的张量子块。描述时给出子块尺寸和参与计算的线程范围。 |
| 张量内存加速器（TMA） | Tensor Memory Accelerator (TMA) | 执行异步批量数据传输的硬件，支持多维张量复制。 |
| 矩阵乘累加（MMA） | matrix multiply-accumulate (MMA) | 把矩阵乘积累加到另一个矩阵中。应注明输入类型和累加类型。 |
| 线程束组矩阵乘累加（WGMMA） | warpgroup matrix multiply-accumulate (WGMMA) | PTX 指令 `wgmma.mma_async` 由整个线程束组协同发射。确认异步操作完成还需要相应的同步操作。 |
| 指令发射 | instruction issue | 调度器将指令送入执行单元。发射点前后的探针测量的是这两个位置之间的时间。 |
| 操作完成 | completion | 操作达到指令语义规定的完成条件。等待成功返回可证明相关操作至迟在此时已完成，但无法给出准确的完成时刻。 |
| 屏障 | barrier | 具有明确参与者和完成条件的同步机制。 |
| 等待区间 | wait interval | 从观测到等待开始到等待成功返回的时间，可能包括轮询和调度延迟。 |
| 生产者 / 消费者 | producer / consumer | 生产者提供数据，消费者使用数据。应针对具体缓冲区说明各自的角色。 |
| 流水线阶段 | pipeline stage | 流水线中的一个处理阶段。涉及多级缓冲时，分别说明缓冲槽位和使用它的操作。 |
| 缓冲槽位 / 复用代次 | buffer slot / generation | 槽位标识存储位置，代次区分同一位置的历次使用。 |
| 反压 | backpressure | 下游依赖阻碍上游继续执行。例如，生产者必须等消费者释放槽位后才能写入。 |
| 时间重叠 | overlap | 同一时间轴上两个区间的交集。仅凭时间重叠无法判断依赖关系。 |
| 关键路径 | critical path | 以持续时间为权重的依赖图中的最长路径。单个较长的等待区间不足以确定关键路径。 |

## 3. 指令与二进制文件

反汇编术语参见 [CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)。下列特定架构的编码说明以 [AIKET ISA 笔记](../isa_notes/README.md)为准。

| 中文 | English | 定义与用法 |
| --- | --- | --- |
| 并行线程执行指令集（PTX） | Parallel Thread Execution (PTX) | NVIDIA 的虚拟指令集。编译器针对目标架构将 PTX 转换为原生指令。 |
| GPU 原生汇编（SASS） | SASS | GPU 原生机器指令的汇编表示。讨论反汇编结果时保留实际指令助记符。 |
| 矩阵乘累加指令助记符 | `HGMMA`, `QGMMA`, `QMMA` | AIKET 区分 Hopper 上的 `HGMMA`、`QGMMA` 和 SM120 上的 `QMMA`。判断协作范围前应核对目标架构和同步指令。 |
| CUDA 二进制文件（cubin） | CUDA binary (cubin) | 包含设备原生代码和元数据的 ELF 文件。格式名写作 cubin，扩展名写作 `.cubin`。 |
| CUDA 二进制属性 | `EIATTR` | 在 `.nv.info` 区段中标识参数、寄存器数量等属性。 |
| 程序计数器（PC） | program counter (PC) | 在 AIKET 反汇编列表中表示内核代码段内的字节偏移。应说明对应原始二进制还是插桩后的二进制。 |
| 基本块 | basic block | 只有一个入口且内部没有分支的直线指令序列。 |
| 控制流图（CFG） | control-flow graph (CFG) | 节点表示指令或基本块，边表示可能的控制转移。 |
| 重新汇合 | reconvergence | 发生分歧的执行路径再次汇合。AIKET 在构建控制流图时分析 `BSSY`、`BSYNC` 和 `BREAK`。 |
| 间接分支 / 调用 / 返回 | indirect branch / call / return | 对应的指令包括 `BRX`、`CALL.REL.NOINC` 和 `RET.REL.NODEC`。AIKET 支持[部分指令形式](15-binary-relocation-bra-call-brx.zh.md)。 |
| 通用寄存器（GPR） | general-purpose register (GPR) | 每个线程独立使用的寄存器，例如 `R4`。`RZ` 的读取值恒为零。 |
| 统一寄存器（UR） | uniform register (UR) | 保存线程束内统一标量值的寄存器，例如 `UR4`。`URZ` 的读取值恒为零。 |
| 谓词寄存器 | predicate register | 控制指令是否执行。`P` 为线程谓词，`UP` 为统一谓词，`PT` 和 `UPT` 恒为真。 |
| 寄存器活跃性 | register liveness | 如果某条后续指令可能在寄存器被覆盖前读取当前值，则该寄存器处于活跃状态。 |
| 动态寄存器分配 | `setmaxnreg` / `USETMAXREG` | 前者为 PTX 指令，后者为相应的 SASS 助记符，用于调整参与线程的寄存器数量上限。 |
| 记分牌 | scoreboard | 跟踪尚未满足的指令依赖的硬件机制。等待依赖满足可能推迟指令发射。 |
| 指令控制字段 | instruction control fields | 105–124 位编码发射间隔、让出控制、记分牌和复用提示或调度标记。127–125 位保留。 |
| 操作数复用掩码 | operand reuse mask | 为后续指令保留源操作数的提示。与调度标记共用 124–122 位。 |
| 调度标记 | scheduling mark | 指令上的 START、TILE、END 或 EXEMPT，必须结合指令形式和让出位识别。 |
| 屏障豁免 | barrier exemption | 允许符合条件的单条指令在延迟屏障尚未满足时发射。 |
| 线程束优先级 | warp priority | 调度器从就绪 Warp 中选择下一条指令时使用的优先级。
| 统一寄存器常量加载指令 | `ULDC` / `LDCU` | 把常量加载到统一寄存器的 SASS 指令。编码参见[架构差异](21-sm90-vs-sm120-and-extending.zh.md)。 |

## 4. 插桩与追踪

回调机制参见 [CUPTI 文档](https://docs.nvidia.com/cupti/main/main.html)，采集模式和文件参见 [AIKET 入门指南](../../GETTING_STARTED.md)。

| 中文 | English | 定义与用法 |
| --- | --- | --- |
| 性能分析 / 性能分析工具 | profiling / profiler | 性能分析用于测量程序的执行特征。性能分析工具负责采集或分析这些数据。 |
| 追踪 / 追踪记录 | tracing / trace | 追踪按时间记录事件。追踪记录保留事件时间及其执行上下文。 |
| 插桩 | instrumentation | 添加用于观测执行过程的代码。应注明是源码插桩还是二进制插桩。 |
| 标记 | marker | 在源码中声明要观测的阶段或事件位置。编译时移除的标记本身不记录时间。 |
| 插桩点 | instrumentation site | 选定的静态插桩位置。位置发生偏移时，应核对请求的 PC 和实际 PC。 |
| 探针 | probe | 在插桩点执行并记录观测结果的指令。同一插桩点可执行多次。 |
| 事件 | event | 一次执行到插桩点所产生的记录。在 AIKET 中，每条事件记录归属于一个线程束。 |
| 载荷 | payload | 事件携带的 32 位值，例如迭代编号。根据载荷匹配事件前应明确其含义。 |
| 区间 | range / interval | 区间由两个端点指定。一次实际观测从开始事件延续到与之配对的结束事件。 |
| 执行阶段 | phase | 计算过程中的一个逻辑部分，例如归约。同一阶段可能对应多个不连续的指令区间。 |
| 源码行号信息 | source line information (`-lineinfo`) | 记录机器指令与源码位置的对应关系。内联或循环展开可使一行源码对应多个指令区域。 |
| 二进制插桩 | binary instrumentation (`--backend sass`) | AIKET 向编译后的 cubin 插入探针，对代码和元数据进行重定位。原始内核无需重新编译。 |
| 源码插桩 | source instrumentation (`--backend source`) | AIKET 在 CUDA 源码副本中加入记录代码并重新编译。寄存器用量和指令调度可能改变。 |
| CUDA 性能分析工具接口（CUPTI） | CUDA Profiling Tools Interface (CUPTI) | AIKET 通过驱动 API 回调拦截受支持的内核启动，替换为插桩后的二进制文件。 |
| 时钟校准 | clock calibration | AIKET 配对读取 SM 周期计数器 `SR_CLOCKLO` 和设备计时器 `SR_GLOBALTIMER`，将各 SM 的事件映射到同一时间轴。 |
| 时钟周期 | clock cycle | 同一 SM 上的时间差可以用周期数表示。跨 SM 比较使用校准后的时间戳。以纳秒为单位不代表具有纳秒级分辨率。 |
| 缓冲区溢出 / 环形缓冲区回绕 | buffer overflow / ring buffer wraparound | 在 `stop` 模式下，达到容量上限会触发警告，后续事件不再保留。在 `ring` 模式下，缓冲区回绕后新事件可能覆盖旧记录。 |

## 5. 性能测量

硬件指标参见 [Nsight Compute 性能分析指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)，模型浮点运算利用率的定义参见 [PaLM](https://arxiv.org/pdf/2204.02311#page=9)。

| 中文 | English | 定义与用法 |
| --- | --- | --- |
| 内核执行时间 | kernel duration | 内核在 GPU 上执行一次的耗时。应注明是否插桩。 |
| 延迟 | latency | 指定起止点之间的耗时。应区分单个内核、一次完整算子调用和端到端请求。 |
| 吞吐量 | throughput | 单位时间完成的工作量。应注明单位和计数方式，例如计算 TFLOP/s 时将一次 FMA 计为两次浮点运算。 |
| 内存带宽 | memory bandwidth | 单位时间传输的字节数。应注明存储层级，以及字节数来自硬件计数器还是估算。 |
| 算术强度 | arithmetic intensity | 在指定存储层级，每传输一个字节所对应的算术运算次数。 |
| Roofline 性能模型 | Roofline model | 取峰值计算吞吐量与带宽乘以算术强度两者中的较小值，估算吞吐量上界。应说明数据类型和流量假设。 |
| 模型浮点运算利用率（MFU） | model FLOPs utilization (MFU) | 模型所需浮点运算量除以耗时，再除以相应的硬件峰值吞吐量。单个内核宜报告峰值吞吐量占比，并说明运算量如何计算。 |
| 负载不均衡 | load imbalance | 各执行单元承担的工作量不均。分析时分别比较工作量和执行时间。 |
| 性能差距 | performance gap | 相同工作负载下与指定参考实现的差异。应注明指标、单位和相减顺序。 |
| 插桩开销 | instrumentation overhead | 开启插桩后增加的成本。应在相同条件下与未插桩版本配对测量。 |
| 测量扰动 | measurement perturbation | 测量本身引起的执行行为变化。即使平均开销很小，两个实现的性能排序也可能改变。 |
| 测量噪声 | measurement noise | 相同条件下重复测量产生的波动。解释微小差异时应报告波动范围。 |

## 6. AIKET 名称与文件

以下名称用于 [AIKET](../ARCHITECTURE.md)。引用命令、文件名和标识符时保留原拼写和大小写。

| 中文 | 名称或标识符 | 定义与用法 |
| --- | --- | --- |
| AIKET | AIKET | 全称为 Agentic In-Kernel Execution Toolkit。中文可表述为「用于分析 GPU 内核内部执行时间线的工具」。 |
| 自动选择区间 / 仅采集生命周期 | `--auto skeleton` / `--auto cta` | 默认的 `--auto` 尽可能选择内核内部区间。`--auto cta` 只记录线程束的进入和退出。 |
| 源码行对应的区域序号 | `@OCC` | 当一行源码对应多个指令区域时，用序号选择其中一个。序号从 `@1` 开始。 |
| 原始二进制 / 带标记的辅助二进制 / 插桩后的二进制 | `U.cubin` / `M.cubin` / `patched.cubin` | SASS 后端以 U 为插桩输入。可选的 M 包含编号标记，供 `--marked` 匹配。注入器加载插桩后的文件。 |
| 通用寄存器数量增量为零 | `+0 GPR` | 插桩前后声明的每线程通用寄存器数相同。探针仍需执行指令并写入记录。 |
| 原指令地址映射 / 分支目标地址映射 | `pc_map` / `branch_entry_map` | 前者指向重定位后的原指令。后者指向包含前置探针的入口，跳回 PC 0 时跳过初始化。 |
| 插桩点配置文件 | `sites.json` | 记录选定的插桩点及其含义。实际位置见 `patched.json`。 |
| 追踪数据 / 启动信息 | `trace.bin` / `launch.json` | 分别保存各线程束的原始缓冲区内容和内核启动信息。启动信息包含网格和线程块尺寸。 |
| 插桩元数据 / 采集摘要 | `patched.json` / `summary.json` | 前者描述实际插入的探针，后者汇总解码后的观测结果，包括覆盖情况与时间统计。 |
| Perfetto 追踪文件 | `.pftrace` | 供 Perfetto 查看时间线的导出文件。后续分析仍需保留原始采集文件。 |
| Code-as-Policy（项目设计原则） | Code-as-Policy | AIKET 的设计原则。智能体选择观测位置并提出修改，确定性代码检查插桩位置并计算诊断指标。 |
| 旧版 IKET 兼容流程中的符号 | `A`, `F(M)`, `F(A)` | 在[已归档的兼容流程](16-official-iket-backend.zh.md)中，A 表示还原后的候选版本，F 表示采集器执行的二进制修改。仅在讨论旧版结果时使用这些符号。 |

## 7. 采集摘要字段

以下释义依据[摘要生成代码](../../aiket/analysis/decode.py)和[诊断指标计算代码](../../aiket/analysis/diagnostics.py)。测量字段缺失或值为 `null` 时，结果未知。比较前先核对筛选条件和覆盖范围。

| 中文 | 名称或标识符 | 定义与用法 |
| --- | --- | --- |
| 采集质量检查状态 | `fidelity.status` | `ok` 表示现有检查没有报告异常。遇到 `caution` 或 `incomplete` 时应查看 `issues`。运行时扰动需要单独测量。 |
| 启动的 CTA 数 / 观测到的 CTA 数 | `cta_work.launched_ctas` / `cta_work.observed_ctas` | 前者是网格各维大小的乘积，后者是至少观测到一个有效线程束生命周期的 CTA 数。 |
| 命中观测区间的 CTA 数 | `cta_work.active_ctas` | 统计有区间记录的 CTA。未筛选且整份记录没有区间时，改按非同步事件统计。只采集生命周期时返回 `null`。 |
| 未命中观测条件的 CTA 数 | `cta_work.idle_ctas` | 观测到的 CTA 数减去满足上述条件的 CTA 数。未命中的 CTA 仍可能执行其他工作。只采集生命周期时返回 `null`。 |
| 按区间数比较最后退出的 CTA | `cta_work.equal_work_tail` | 选取最后退出且命中观测条件的 CTA（最多 3 个），分别与区间记录数相同的其他 CTA 比较。区间数相同无法证明工作量相同。 |
| 各 SM 上同时驻留的 CTA 数峰值分布 | `cta_work.co_residency_peaks` | 按每个 SM 上同时重叠的 CTA 生命周期数量峰值统计 SM 个数。并发驻留情况由时间戳估算。 |
| 观测到的内核执行跨度 | `launch_tail.kernel_span_ns` | 插桩后从最早观测到的线程束进入到最晚退出的时间，单位为 ns。未插桩版本的性能需单独计时。 |
| 首个与末个 CTA 的退出时间差 | `launch_tail.drain_tail_ns` | 最后一个 CTA 的退出时间减去第一个 CTA 的退出时间，可能跨越多批线程块。 |
| 同时存在活跃线程束的 SM 数峰值 | `launch_tail.peak_active_sms` | 同一时刻有线程束处于观测生命周期内的 SM 数量最大值。线程束可能正在等待，未必在发射指令。 |
| 时间加权平均活跃 SM 数占观测峰值的比例 | `launch_tail.time_weighted_active_sm_pct` | 时间加权平均活跃 SM 数除以本次观测的峰值，再乘以 100%。即使全程只有一个 SM 参与，也可以得到 100%。 |
| 分阶段耗时统计 | `phase_stats` | 按名称汇总区间耗时。[比较工具](../../aiket/views/compare.py)按名称匹配两次采集的区间。解释差异前应核对指令与起止位置。 |
| 重复执行的耗时统计 | `visit_dynamics` | 同一线程束对同一对插桩点至少访问 3 次时，分别统计首次、中间各次和末次耗时。仅凭中间各次的中位数无法确认流水线已进入稳态。 |
