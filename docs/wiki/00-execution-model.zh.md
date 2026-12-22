# 从 GPU 调度到逐 Warp 执行时间线

[English](../ARCHITECTURE.md) · [技术手册](README.zh.md) · [术语表](99-glossary.zh.md)

读一份 AIKET 追踪记录，可以先问三个问题。这个 CTA 在哪个 SM 上运行？每个 Warp 依次执行了哪些区间？哪些操作之间有足够的证据建立依赖？

## 谁在调度什么

| 层次 | 调度对象 | 关键问题 |
| --- | --- | --- |
| GPU 硬件 | 线程块（CTA） | 哪些 SM 有资源接收下一批 CTA？ |
| SM 子分区（SMSP）内的硬件 Warp 调度器 | 驻留 Warp 的下一条指令 | 本周期哪些 Warp 就绪？调度器选择了谁？ |
| 内核中的软件调度逻辑 | tile、任务描述符、队列项 | 哪个 CTA 或 Warp 领取下一份工作？ |

![GPU 分配 CTA、SM 内部的四个 Warp 调度器，以及 AIKET 观测到的 12 条 Warp 时间线](../images/warp-execution-zh.png)

**图的上半部是硬件示意。** 以 H100 为例，一次内核启动产生一个网格。GPU 把线程块分配到有可用资源的 SM。一个 SM 可以同时驻留多个 CTA，具体数量受寄存器、共享内存、线程数和硬件驻留上限等约束。一个 CTA 的线程按每 32 个一组划分为 Warp。

SM 有四个子分区。每个子分区的调度器从自己管理的驻留 Warp 中选择就绪的 Warp。指令已解码、输入依赖已满足、所需执行资源可用，才具备发射条件。图中调度器 0 可选 A 或 B，本周期选择 B。调度器 2 管理的 Warp 全在等待，因此这个发射机会空过。其他分区仍可继续发射。详见 [Nsight Compute 的硬件模型和 Scheduler Statistics](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

**图的下半部来自 H100 上的 FlashAttention-3 历史采集。** 网格有 132 个 CTA。这里只看 SM 124 上的 CTA (0, 0, 0)，共 384 个线程、12 个 Warp。横轴零点是这个 CTA 中最早的观测区间起点。每个色块的宽度来自同一 SM 上两个探针的周期差。

- W0 的 `tma_k_wait` 从第 14,591 周期持续到第 16,769 周期，共 2,178 周期。同期 W4 与 W8 都经过了多个计算区间。优化这段等待能节省多少时间，需要结合依赖和未插桩计时判断。
- W4 的 `pv_gemm_wait` 覆盖 [15,258, 15,294)，W8 的 `pv_wgmma` 从 15,286 开始。两段记录重叠 8 周期，仍无法据此认定 W4 在等待 W8。
- W1–W3 记录了进入和退出，但没有命中内部区间。空白可能包含未插桩的代码。

### 如何识别一个 Warp

同一次启动内，用 CTA 坐标和 CTA 内的 Warp 编号标识执行上下文，再用事件序号区分同一位置的多次执行。SM 编号说明执行位置。SM90 上的 `--hw-warpid` 还可以采样进入内核时的硬件 Warp 编号。根据 [PTX 对 %warpid 的说明](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#special-registers-warpid)，该值只代表读取时的位置。

图中的 W4 是块内编号。不能据此把它分配给某个调度器，也无法从区间时间线恢复逐周期发射顺序。比较不同 SM 上的事件时，应使用校准后的时间戳。一个 Warp 的区间持续了 500 周期，也不代表调度器连续 500 周期都选择了它。

## 内核怎么分工，AIKET 就怎么观察

![常规网格、持久化 CTA、Warp 分工，以及 AIKET 从选点到依赖分析的组件关系](../images/warp-model-zh.png)

持久化描述 CTA 在完成一份任务后是否继续领取工作。Warp 分工描述同一个 CTA 内不同 Warp 是否承担不同任务。二者可以独立选择，也可以组合使用。[CUTLASS](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) 给出了组合使用的实例。

| 内核组织方式 | 先看什么 | 需要什么证据 |
| --- | --- | --- |
| 常规网格，每个 CTA 处理一个 tile | CTA 进入和退出、SM 覆盖、最后一批 CTA | 生命周期和实际工作标记 |
| 持久化 CTA，各 Warp 执行相同循环 | 同一个 CTA 连续处理哪些 tile，耗时如何变化 | 任务边界、迭代编号或 tile ID |
| Warp 分工，不同 Warp 执行不同代码 | 数据传输、计算和等待如何交错 | 分阶段区间、屏障地址、成功返回或提交组 |
| 带软件调度的 Megakernel | 任务读取、分配、执行和完成通知怎样衔接 | 队列或任务标识，以及能配对的同步事件 |

例如，负责读取任务描述符的 Warp 执行的是内核代码。它仍然由硬件 Warp 调度器调度。软件调度任务和硬件发射指令可以同时存在。AIKET 允许用源码标记描述这些任务，不会根据某条加载指令自动把整个 Warp 命名为「取指 Warp」。

## 哪个组件回答哪个问题

| 问题 | AIKET 组件 | 结果 |
| --- | --- | --- |
| 编译后的代码在哪里可以安全插桩？ | [指令解码](../../aiket/isa/)、[控制流与活跃性](../../aiket/isa/flow.py)、[依赖检查](../../aiket/isa/hazards.py) | 控制流、寄存器与插桩限制 |
| 观测哪些区间，要带什么载荷？ | [自动选点](../../aiket/placement/auto_sites.py)、[异步选点](../../aiket/placement/async_sites.py)、[源码映射](../../aiket/placement/lines.py) | `sites.json` |
| 每个 Warp 实际记录了什么？ | [二进制插桩](../../aiket/instrumentation/standalone.py)、[运行时注入](../../aiket/runtime/)、[解码](../../aiket/analysis/decode.py) | `patched.json`、`launch.json`、`trace.bin` 和解码后的事件 |
| 哪些区间重叠，哪些操作有依赖？ | [时钟校准](../../aiket/timeline/calibration.py)、[时间线](../../aiket/analysis/diagnostics.py)、[异步分析](../../aiket/analysis/async_trace.py) | 逐 Warp 区间、可确认的依赖和证据不足的项目 |
| 怎么查看结果？ | [终端](../../aiket/views/show.py)、[比较](../../aiket/views/compare.py)、[HTML](../../aiket/views/report.py)、[Perfetto](../../aiket/views/pftrace.py) | 采集摘要、版本差异与时间线 |

`--pipeline` 默认按线程束组与区间名称序列选择至多 8 条代表轨道。要看图中的全部 Warp，在具有相同布局的采集目录上运行以下命令。

```bash
aiket show OUT --pipeline --cta 0,0,0 --warps 0,1,2,3,4,5,6,7,8,9,10,11 --window 14000:18000 --width 92
```

终端按列中点采样，窄区间可能落在相邻采样点之间。图中使用原始端点。需要判断依赖时，使用[异步分析](../../GETTING_STARTED.md#async-waits-and-slot-reuse)。证据缺失时保留 `unknown`。

图的布局参考了 lecste 的[《NVIDIA 异步 Tensor Core 解读》](https://zhuanlan.zhihu.com/p/2085869693445858024)。原文中的 H100 和 B200 微架构图包含作者根据微基准推断的内部实现。本页使用公开调度模型，不把推测的内部队列、仲裁策略或 B200 的 UMMA 路径当作 AIKET 实测结果。
