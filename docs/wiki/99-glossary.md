# 99 AIKET glossary

[中文](99-glossary.zh.md) · [Handbook](README.md) · [Getting started](../../GETTING_STARTED.md)

[Execution](#1-execution-model) · [Synchronization](#2-memory-computation-and-synchronization) · [Instructions](#3-instructions-and-binaries) · [Tracing](#4-instrumentation-and-tracing) · [Performance](#5-performance-measurement) · [Files](#6-aiket-names-and-files) · [Summary fields](#7-reading-summary-fields)

Use these terms in documentation, measurement reports and new metric names. The first five sections cover standard terminology and its use in AIKET. The final two document project names, files and fields.

- Expand abbreviations on first use. Where no established Chinese equivalent exists, keep the English term and explain it briefly.
- Preserve commands, mnemonics and JSON keys verbatim. State the population, time window, unit and denominator of a metric.
- Distinguish observations, calculations and interpretations. For example, report “no copy event recorded” when the trace cannot establish that a CTA was idle.
- Be specific about “zero intrusion”. Use “no source edits”, “no recompilation” or “unchanged GPR count” for the property verified. Report runtime overhead separately.

## 1. Execution model

Use the [CUDA programming model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) for execution units and the [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) for instruction scope.

| English | 中文 | Definition and usage |
| --- | --- | --- |
| kernel | 内核 | A device function executed by a grid of threads. One kernel can run many times. |
| kernel launch | 内核启动 | One invocation with a particular grid, block size and stream. Identify the invocation when reporting a measurement. |
| grid | 线程网格 | All thread blocks in one launch. Grid dimensions count blocks. |
| thread block / cooperative thread array (CTA) | 线程块（CTA） | CUDA calls it a thread block and PTX calls it a CTA. Threads in the block can share memory and synchronize. |
| thread block cluster | 线程块簇 | A group of blocks scheduled together that can synchronize and access distributed shared memory. |
| warp | 线程束（warp） | A group of 32 threads in one block. A subset may participate in a particular instruction. |
| lane | 线程束内的线程位置（lane） | A position within a warp, numbered 0 through 31. |
| warpgroup | 线程束组（warpgroup） | Four consecutive warps in a CTA. The first warp index is a multiple of four. |
| streaming multiprocessor (SM) | 流式多处理器（SM） | GPU execution unit that hosts resident thread blocks. Distinguish an SM identifier from an architecture target such as `sm_90`. |
| residency | 驻留 | A block occupies resources on an SM. Multiple blocks can reside on the same SM concurrently. |
| occupancy | 占用率 | Resident warps divided by the maximum warps supported per SM. Specify theoretical or achieved occupancy. |
| warp specialization | 线程束分工（warp specialization） | Different warps in a CTA perform different tasks, such as loading tiles and computing results. |

## 2. Memory, computation and synchronization

See the [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) and the [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html).

| English | 中文 | Definition and usage |
| --- | --- | --- |
| global memory | 全局内存 | Device address space accessible to all threads. A global load can hit a cache, so it need not read device DRAM. |
| shared memory (SMEM) | 共享内存 | On-chip memory allocated to a thread block. Cluster peers can access it through distributed shared memory where supported. |
| tile | 数据块（tile） | A subset of a tensor processed as a unit. Give the dimensions and the participating threads. |
| Tensor Memory Accelerator (TMA) | 张量内存加速器（TMA） | Hardware for asynchronous bulk transfers, including multidimensional tensor copies. |
| matrix multiply-accumulate (MMA) | 矩阵乘累加（MMA） | A matrix product accumulated into another matrix. State the input and accumulator types. |
| warpgroup matrix multiply-accumulate (WGMMA) | 线程束组矩阵乘累加（WGMMA） | PTX `wgmma.mma_async` issues an asynchronous operation across a warpgroup. Completion requires separate synchronization. |
| instruction issue | 指令发射 | The scheduler dispatches an instruction for execution. A probe around issue measures the enclosing interval. |
| completion | 操作完成 | The operation has finished under the relevant instruction semantics. A successful wait can establish completion by that point, without identifying the exact completion time. |
| barrier | 屏障 | A synchronization mechanism with a defined set of participants and completion conditions. |
| wait interval | 等待区间 | Time from the observed start of a wait to its successful return. It can include polling and scheduling delays. |
| producer / consumer | 生产者 / 消费者 | The producer makes data available to the consumer. Identify each role for the buffer being discussed. |
| pipeline stage | 流水线阶段 | A step in a pipeline. In a multistage buffer, specify the storage slot separately from the operation it serves. |
| buffer slot / generation | 缓冲槽位 / 复用代次 | The slot identifies storage. The generation distinguishes successive uses of that slot. |
| backpressure | 反压 | A downstream dependency prevents upstream progress, for example when a producer must wait for a consumer to release a slot. |
| overlap | 时间重叠 | The intersection of two intervals on a common time axis. Overlap alone does not establish a dependency. |
| critical path | 关键路径 | The longest path through a dependency graph weighted by duration. A long wait alone cannot identify this path. |

## 3. Instructions and binaries

Use [CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html) for disassembly terminology. Architecture-specific encodings below follow the [AIKET ISA notes](../isa_notes/README.md).

| English | 中文 | Definition and usage |
| --- | --- | --- |
| Parallel Thread Execution (PTX) | 并行线程执行指令集（PTX） | NVIDIA’s virtual instruction set. Compiling PTX for a target architecture produces native instructions. |
| SASS | GPU 原生汇编（SASS） | Assembly representation of native GPU instructions. Use the actual mnemonic when discussing a disassembly. |
| `HGMMA`, `QGMMA`, `QMMA` | 矩阵乘累加指令助记符 | AIKET distinguishes Hopper `HGMMA` and `QGMMA` from SM120 `QMMA`. Check the target and synchronization instructions before inferring scope. |
| CUDA binary (cubin) | CUDA 二进制文件（cubin） | An ELF file containing native device code and metadata. Use `cubin` for the file format and `.cubin` for the extension. |
| `EIATTR` | CUDA 二进制属性 | Attribute identifiers in `.nv.info` sections describe parameters, register counts and other properties. |
| program counter (PC) | 程序计数器（PC） | In AIKET listings, a byte offset in the kernel code section. Specify the original or instrumented binary. |
| basic block | 基本块 | A straight-line sequence of instructions with one entry and no internal branches. |
| control-flow graph (CFG) | 控制流图（CFG） | Nodes represent instructions or basic blocks. Edges represent possible transfers of control. |
| reconvergence | 重新汇合 | Divergent paths meet again. AIKET models `BSSY`, `BSYNC` and `BREAK` when constructing the CFG. |
| indirect branch / call / return | 间接分支 / 调用 / 返回 | Examples include `BRX`, `CALL.REL.NOINC` and `RET.REL.NODEC`. AIKET supports a [subset of these forms](15-binary-relocation-bra-call-brx.md). |
| general-purpose register (GPR) | 通用寄存器（GPR） | A per-thread register such as `R4`. `RZ` reads as zero. |
| uniform register (UR) | 统一寄存器（UR） | A warp-wide scalar register such as `UR4`. `URZ` reads as zero. |
| predicate register | 谓词寄存器 | Controls conditional execution. `P` is per thread, `UP` is uniform, and `PT` and `UPT` are always true. |
| register liveness | 寄存器活跃性 | A register is live if a later instruction may read its current value before it is overwritten. |
| `setmaxnreg` / `USETMAXREG` | 动态寄存器分配 | The PTX instruction and the corresponding SASS mnemonic adjust the register limit for participating threads. |
| scoreboard | 记分牌 | Hardware that tracks outstanding dependencies. A scoreboard wait can delay instruction issue. |
| instruction control fields | 指令控制字段 | Bits 105–124 encode issue spacing, yield, scoreboards and reuse or a scheduling mark. Bits 127:125 are reserved. |
| operand reuse mask | 操作数复用掩码 | Hints which source operands to cache. Shares bits 124:122 with scheduling marks. |
| scheduling mark | 调度标记 | START, TILE, END or EXEMPT, interpreted using the instruction form and yield. |
| barrier exemption | 屏障豁免 | Allows an eligible instruction to issue while a deferred barrier remains pending. |
| warp priority | 线程束优先级 | Priority used when selecting a ready warp for instruction issue.
| `ULDC` / `LDCU` | 统一寄存器常量加载指令 | SASS mnemonics for constant loads into uniform registers. Check the [architecture-specific encoding](21-sm90-vs-sm120-and-extending.md). |

## 4. Instrumentation and tracing

See the [CUPTI documentation](https://docs.nvidia.com/cupti/main/main.html) for callbacks and the [AIKET guide](../../GETTING_STARTED.md) for capture modes and files.

| English | 中文 | Definition and usage |
| --- | --- | --- |
| profiling / profiler | 性能分析 / 性能分析工具 | Profiling measures execution characteristics. A profiler collects or analyzes those measurements. |
| tracing / trace | 追踪 / 追踪记录 | Tracing records individual events in time order. A trace preserves event timing and context. |
| instrumentation | 插桩 | Adding code to observe execution. Specify source or binary instrumentation. |
| marker | 标记 | A declaration of where to observe a phase or event. A stripped source marker emits no timing code. |
| instrumentation site | 插桩点 | A static location selected for a probe. Check the requested and actual PCs if placement shifts. |
| probe | 探针 | The instructions executed at a site to record an observation. One site can execute many times. |
| event | 事件 | One recorded occurrence at a site. In AIKET, an event belongs to a warp. |
| payload | 载荷 | A 32-bit value attached to an event, such as an iteration number. Document its meaning before matching events. |
| range / interval | 区间 | A range specifies a pair of endpoints. An observed interval runs from one start event to the matching end event. |
| phase | 执行阶段 | A logical part of the computation, such as a reduction. Several disjoint ranges may implement one phase. |
| source line information (`-lineinfo`) | 源码行号信息 | Maps instructions to source locations. Inlining and unrolling can produce multiple instruction regions for one line. |
| binary instrumentation (`--backend sass`) | 二进制插桩 | AIKET inserts probes into a compiled cubin and relocates code and metadata. The original kernel needs no recompilation. |
| source instrumentation (`--backend source`) | 源码插桩 | AIKET compiles a temporary CUDA source copy with recording code. Register use and instruction scheduling may change. |
| CUDA Profiling Tools Interface (CUPTI) | CUDA 性能分析工具接口（CUPTI） | AIKET uses driver callbacks to intercept supported launches and substitute an instrumented binary. |
| clock calibration | 时钟校准 | AIKET uses paired readings of the SM cycle counter (`SR_CLOCKLO`) and the device timer (`SR_GLOBALTIMER`) to place events on a common time axis. |
| clock cycle | 时钟周期 | Report cycles on the same SM. Compare events across SMs using calibrated timestamps. A nanosecond unit does not guarantee nanosecond resolution. |
| buffer overflow / ring buffer wraparound | 缓冲区溢出 / 环形缓冲区回绕 | In `stop` mode, reaching capacity triggers a warning and later events are discarded. In `ring` mode, new events can overwrite earlier records. |

## 5. Performance measurement

See the [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) for hardware metrics and [PaLM](https://arxiv.org/pdf/2204.02311#page=9) for model FLOPs utilization.

| English | 中文 | Definition and usage |
| --- | --- | --- |
| kernel duration | 内核执行时间 | Elapsed GPU time for one kernel execution. State whether instrumentation was enabled. |
| latency | 延迟 | Elapsed time between stated endpoints. Distinguish one kernel, a full operator call and an end-to-end request. |
| throughput | 吞吐量 | Work completed per unit time. Give the unit and counting convention, such as TFLOP/s counting one FMA as two operations. |
| memory bandwidth | 内存带宽 | Bytes transferred per unit time. Specify the memory level and whether bytes are measured or estimated. |
| arithmetic intensity | 算术强度 | Arithmetic operations per byte transferred at a specified memory level. |
| Roofline model | Roofline 性能模型 | Bounds throughput by the smaller of peak compute throughput and bandwidth times arithmetic intensity. State the assumed data type and traffic. |
| model FLOPs utilization (MFU) | 模型浮点运算利用率（MFU） | Model FLOPs per second divided by the relevant hardware peak. For a kernel alone, report the fraction of peak throughput and define the operation count. |
| load imbalance | 负载不均衡 | Uneven work distribution among execution units. Compare work counts and durations separately. |
| performance gap | 性能差距 | Difference from a specified reference on the same workload. Give the metric, units and subtraction order. |
| instrumentation overhead | 插桩开销 | Change in cost with instrumentation enabled. Measure it against the uninstrumented version under matched conditions. |
| measurement perturbation | 测量扰动 | A change in observed behavior caused by measurement. Even a small average overhead can alter the ranking of two implementations. |
| measurement noise | 测量噪声 | Variation across repeated measurements under nominally identical conditions. Report the spread when interpreting small differences. |

## 6. AIKET names and files

These names belong to [AIKET](../ARCHITECTURE.md). Keep spelling and case when quoting commands, filenames and identifiers.

| Name or identifier | 中文 | Definition and usage |
| --- | --- | --- |
| AIKET | AIKET | Agentic In-Kernel Execution Toolkit. In prose, describe it as an in-kernel GPU timeline profiler. |
| `--auto skeleton` / `--auto cta` | 自动选择区间 / 仅采集生命周期 | The default `--auto` selects internal ranges when possible. The CTA mode records warp entry and exit only. |
| `@OCC` | 源码行对应的区域序号 | Selects one of several instruction regions associated with a source line. Numbering starts at `@1`. |
| `U.cubin` / `M.cubin` / `patched.cubin` | 原始二进制 / 带标记的辅助二进制 / 插桩后的二进制 | The SASS backend inserts probes into U. Optional M contains numbered sentinels for matching with `--marked`. The injector loads the patched image. |
| `+0 GPR` | 通用寄存器数量增量为零 | The declared per-thread GPR count is unchanged. Probes still execute instructions and write records. |
| `pc_map` / `branch_entry_map` | 原指令地址映射 / 分支目标地址映射 | The first maps to the relocated instruction. The second maps to the entry that includes any preceding probes and skips initialization on a branch to PC zero. |
| `sites.json` | 插桩点配置文件 | The selected sites and their intended meanings. Inspect the final locations in `patched.json`. |
| `trace.bin` / `launch.json` | 追踪数据 / 启动信息 | The retained per-warp records and the launch metadata, including grid and block dimensions. |
| `patched.json` / `summary.json` | 插桩元数据 / 采集摘要 | The former describes emitted probes. The latter summarizes decoded observations, including coverage and timing. |
| `.pftrace` | Perfetto 追踪文件 | A timeline exported for Perfetto. Retain the capture files for further analysis. |
| Code-as-Policy | Code-as-Policy（项目设计原则） | An AIKET design principle. The agent selects observations and proposes edits. Deterministic code checks placement and computes diagnostics. |
| `A`, `F(M)`, `F(A)` | 旧版 IKET 兼容流程中的符号 | In the [archived workflow](16-official-iket-backend.md), A denotes the restored candidate and F denotes collector patching. Reserve this notation for historical results. |

## 7. Reading summary fields

The following labels describe [summary generation](../../aiket/analysis/decode.py) and [diagnostic calculations](../../aiket/analysis/diagnostics.py). A missing or null measurement is unknown. Check filters and coverage before comparing captures.

| Name or identifier | 中文 | Definition and usage |
| --- | --- | --- |
| `fidelity.status` | 采集质量检查状态 | `ok` indicates no reported issues in the implemented checks. Review `issues` for `caution` or `incomplete`. Runtime perturbation requires a separate measurement. |
| `cta_work.launched_ctas` / `cta_work.observed_ctas` | 启动的 CTA 数 / 观测到的 CTA 数 | The product of grid dimensions and the number of CTAs with a valid observed warp lifetime, respectively. |
| `cta_work.active_ctas` | 命中观测区间的 CTA 数 | Counts CTAs with a recorded range. For an unfiltered trace with no ranges, non-sync events count instead. Lifetime-only captures report `null`. |
| `cta_work.idle_ctas` | 未命中观测条件的 CTA 数 | Observed CTAs minus those counted as active. A CTA can do useful work outside the selected sites. Lifetime-only captures report `null`. |
| `cta_work.equal_work_tail` | 按区间数比较最后退出的 CTA | Compares up to three last-exiting active CTAs with peers having the same recorded range count. Equal counts do not establish equal work. |
| `cta_work.co_residency_peaks` | 各 SM 上同时驻留的 CTA 数峰值分布 | Groups SMs by the maximum number of overlapping observed CTA lifetimes. This estimates concurrent residency from timestamps. |
| `launch_tail.kernel_span_ns` | 观测到的内核执行跨度 | Time in ns from the earliest observed warp entry to the latest exit in the instrumented launch. Use separate timing for uninstrumented performance. |
| `launch_tail.drain_tail_ns` | 首个与末个 CTA 的退出时间差 | Last CTA exit minus first CTA exit. This can include several waves of blocks. |
| `launch_tail.peak_active_sms` | 同时存在活跃线程束的 SM 数峰值 | Maximum number of SMs simultaneously covered by observed warp lifetimes. Activity here means a warp is present, regardless of instruction issue. |
| `launch_tail.time_weighted_active_sm_pct` | 时间加权平均活跃 SM 数占观测峰值的比例 | 100 × time-weighted mean active SM count / peak active SM count in this trace. One SM present throughout can yield 100%. |
| `phase_stats` | 分阶段耗时统计 | Groups recorded intervals by name. [Compare](../../aiket/views/compare.py) matches names across captures. Verify the instructions and endpoints before interpreting a difference. |
| `visit_dynamics` | 重复执行的耗时统计 | For at least three visits per warp and site pair, compares first, interior and last visits. The interior median alone cannot establish steady state. |
