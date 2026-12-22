# 01 为什么需要内核内细粒度 Tracing

> 语言：**中文** | [English](01-intro.md) | [目录首页](README.zh.md)
>
> **本章目标**：即使没有写过底层 SASS 汇编，也能在 10 分钟内建立完整的 GPU 执行与观测心智模型——看清 `nsys` / `ncu` 为什么不够、源码插桩（官方 IKET）为什么会拖慢内核，以及 AIKET 为什么选择「在干净机器码上做二进制拼接」。
> **对应源码**：[README.md](../../README.md)、[aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)

---

## 1.1 先用餐厅后厨理解 GPU 内核是怎么跑的

在现代大语言模型（LLM）推理和训练里，一个 Attention 内核（例如 FlashAttention-3 或 FlashMLA）在 NVIDIA H100 上往往只需要几百微秒就能算完。对习惯写 CPU 程序的开发者来说，理解这几百微秒内部发生了什么，最直观的办法是把一张 GPU 想象成一座 **132 间独立后厨（SM，Streaming Multiprocessor）** 组成的巨型餐厅：

```text
一张 NVIDIA H100 GPU（132 个 SM）
┌───────────────────────────┐  ┌───────────────────────────┐
│ SM 0                      │  │ SM 1                      │  ... × 132
│  ┌─────────────────────┐  │  │  ┌─────────────────────┐  │
│  │ CTA (Thread Block)  │  │  │  │ CTA (Thread Block)  │  │
│  │  WG0 (W0..W3) 备菜  │  │  │  │  WG0 (W0..W3) 备菜  │  │
│  │  WG1 (W4..W7) 炒菜A │  │  │  │  WG1 (W4..W7) 炒菜A │  │
│  │  WG2 (W8..W11) 炒菜B│  │  │  │  WG2 (W8..W11) 炒菜B│  │
│  └─────────────────────┘  │  │  └─────────────────────┘  │
└───────────────────────────┘  └───────────────────────────┘
```

把三个最常听到的 GPU 名词放进这个类比里，立刻就清楚了：

- **CTA（Cooperative Thread Array / Thread Block）**：派给某间后厨的一整张大订单。订单里的厨师可以共享这间后厨的「料理台」（Shared Memory，SMEM），并通过响铃（Barrier）互相等待。
- **Warp（32 个线程）**：后厨里**步调完全一致的最小作业小队**。硬件调度器不是逐个线程发指令，而是以 32 个线程为一组（1 个 warp）同步取指和执行。
- **Warpgroup（WG，4 个连续 warp = 128 个线程）**：Hopper（SM90）引入的「班组」概念。现代高性能内核普遍采用 **Warp Specialization（角色分工）**：比如在 FlashAttention-3 里，`WG0`（`W0–W3`）专门负责用 TMA 引擎把 K/V 食材从仓库（HBM）搬到料理台（SMEM），`WG1`（`W4–W7`）和 `WG2`（`W8–W11`）轮流抢占大火灶台（Tensor Core）做矩阵乘（`QK`、`PV`）和在普通灶台上做 `softmax`。

如果把一个 GPU 内核的生命周期画成时间轴，**性能瓶颈几乎从来不是某一条算术指令慢，而是班组之间的协同失衡**：例如备菜组（Producer）搬运跟不上导致炒菜组（Consumer）反复干等，或者 `softmax` 的 `exp2` 没能和 Tensor Core 的 `WGMMA` 完美错峰。

---

## 1.2 为什么 `nsys` 和 `ncu` 看不清内核内部？

大多数 GPU 工程师手边已经有两件官方利器，但它们在「看清单个内核内部发生了什么」这件事上各有盲区：

| 工具 | 观测视角 | 能回答什么问题 | 为什么还不够 |
| :--- | :--- | :--- | :--- |
| **Nsight Systems (`nsys`)** | 主机与 GPU 宏观时间线 | 哪个内核跑了 `393.8 µs`、kernel launch 间隙有多大 | 一个内核在时间轴上只是**一块实心色块**，点不开里面 `W0` 和 `W4` 在第 180 µs 各自在干什么 |
| **Nsight Compute (`ncu`)** | 单个内核的硬件计数器聚合 | Tensor Core 利用率、HBM 带宽、寄存器数、stall 原因占比 | 给出的是**整个内核平均下来的一锅粥统计**；无法还原「第 0 块 KV 冷启动慢了 140 ns，而第 1–7 块很稳」或「`WG1` 与 `WG2` 怎么交错抢灶台」的时间顺序 |

打个比方：`nsys` 告诉你「这桌菜从下单到上齐花了 10 分钟」；`ncu` 告诉你「这 10 分钟里后厨平均有 35% 的时间在等食材」；但你想真正优化掉那 35% 的等待，必须拿出一张**按秒精确到每个班组、每道工序的甘特图**——这就是 **In-Kernel Event Tracing（内核内事件追踪）** 要解决的问题。

---

## 1.3 为什么直接在 CUDA 源码里插计时宏会「测不准」？

最自然的想法是：既然想看每个阶段耗时，我在 CUDA 源码里自己加几行 `clock()` / `globaltimer()`，或者插上配合官方 IKET Profiler 使用的 `iket-cuda` 宏（`IKET_RANGE_PUSH` / `IKET_RANGE_POP`），重新用 `nvcc` 编译不就行了吗？

在 CPU 上这通常问题不大，但在 **寄存器吃满、指令排布严丝合缝的 GPU 高性能内核** 上，源码级插桩会立刻引发「观察者效应」（Observer Effect）：

1. **编译器优化被硬生生打断**：为了保证你的计时点不被乱序移动，源码宏必须包含 `asm volatile` 屏障。编译器（`ptxas`）看到这道墙后，不能再把屏障前后的访存和计算交错隐藏延迟。
2. **寄存器压力上升甚至溢出（Spill）**：每个插桩点都要保存时间戳、事件 ID、写缓冲区地址，多占几个通用寄存器（GPR）就可能突破硬件配额（例如 H100 上 `168` 或 `240` 个寄存器），迫使编译器把寄存器溢写到慢速 Local Memory（栈溢出），直接改变内核原有的执行形态。
3. **全局时钟量化台阶**：如果在每个记录点都直接读 GPU 全局时钟 `SR_GLOBALTIMERLO`，在 Hopper（SM90）上该计数器的硬件步进粒度是 **`32 ns`**。对于 `softmax_exp` 这样只有 `~190 ns` 的微阶段，时间读数会被粗糙地量化为 `192 ns` / `224 ns`，带来明显的台阶量化误差。

我们在同一张 **NVIDIA H100 80GB HBM3（132 个 SM，CUDA 13.1，同一 Slurm 作业）** 上，对生产级 **FlashAttention-3 Forward**（`B=1, S=4096, H=64, D=128`, Causal BF16，覆盖全部 12 个 warp = `1,584` 个活跃 warp）做了严格控制变量的同口径实测：**完全相同的 5 个源码阶段**与**完全相同的 `809,984` 个动态区间**（`tma_kv_load` `31,744`、`qk_pv_wgmma` `253,952`、`softmax_online` `253,952`、`pv_wait_rescale` `253,952`、`final_rescale` `16,384`；Stock `U` 为前后夹心预热后各测 30 次 CUPTI 中位数 `393.36 / 393.56 µs`，前后仅差 `0.20 µs` / `0.05%`；AIKET 与 Official IKET 均取 5 轮热身后的同口径 GPU `SR_GLOBALTIMER` 全核跨度中位数）：

| 方案 | 构建与工作流 | GPR / Spill | 动态区间数 | 时间戳分辨率 | H100 内核耗时 | 相对原版 `U` |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: |
| **原版 `U`**（CUPTI 中位数） | 未修改的 `U.cubin` | `168` / `0 B` | — | — | `393.5 µs` | `0.0%` |
| **AIKET**（standalone） | 零源码改动，单份 `U.cubin` | `168 → 168 (+0)` / `0 B` | `809,984` | `~0.60 ns`（1 个 SM 周期） | **`409.2 µs`** | **`+4.0%`** |
| **Official IKET**（`run-iket`） | 相同 5 组宏重编 `M.cubin` + 两遍 `run-iket` | `168` / `0 B` | `809,984` | `32 ns`（`globaltimer` 台阶） | **`432.0 µs`** | **`+9.8%`**（额外开销为 AIKET 的 `2.4×`） |

下面这张实测对比图把两份采集各自的中位代表 CTA（AIKET `SM29 CTA #59` 与 Official IKET `SM86 CTA #66`，均含 16 个动态 causal Q-tile、相同 5 阶段配色）放在完全相同的 `0..462 µs` 横轴上，底部 4.8 µs 放大窗更直接暴露出：Official IKET 插在 `warpgroup_wait<0>()` 前的源码宏屏障使 `nvcc` 将全部 `66` 条 `MUFU.EX2` 排在 `softmax_online` 内（两阶段中位数之和 `768 + 160 = 928 ns`），而 AIKET 保留了干净 `U.cubin` 的 `13 + 53` 跨屏障排布（两阶段中位数之和 `309 + 488 = 797 ns`，相差 `131 ns`）：

![AIKET 与 Official IKET 在 H100 FlashAttention-3 上的同口径对比](../images/aiket_vs_iket_fa3_h100.png)

---

## 1.4 AIKET 的核心思路：编译之后再动「外科手术」

既然「让编译器看到计时宏」是扰动的根源，AIKET 换了一条完全不同的路：**先让 `nvcc` 或 Triton 毫无顾忌地编译出最优、最干净的原生二进制 `U.cubin`，再在汇编（SASS）机器码层面做精准的二进制拼接（Binary Splicing）**。

整个端到端数据流只有五步：

```text
  源码 / 行号 / 宏          原生编译器 (nvcc / Triton)
  kernel.cu + -lineinfo ──────────────────────────────► 干净的 U.cubin（0 编译侵入）
                                                              │
               ┌──────────────────────────────────────────────┘
               ▼
  [1] 前端定位 (elf.py / lineinfo.py / lines.py)
      把源码行号或零侵入宏解析成 U.cubin 中精确的 SASS PC 与 payload 寄存器
               ▼
  [2] 静态分析 (operands.py / flow.py / hazards.py / roles.py)
      分析控制流、活变量、scoreboard/WGMMA 冒险与 warp 角色配额，
      在不增加 GPR 的前提下找到当前 PC 物理空闲的临时寄存器
               ▼
  [3] 机器码拼接 (standalone.py / isa/emit.py)
      把极短的 SM-clock 探针直接拼进 U.cubin，自动重定位所有分支与跳表 → patched.cubin
               ▼
  [4] 运行时注入 (runtime/aiket_inject.cpp)
      通过 CUPTI 拦截 cuLaunchKernel，把 U 透明替换成 patched.cubin 并追加 trace_buf 指针
               ▼
  [5] 校准与紧凑产出 (calibration.py / decode.py / pftrace.py)
      保留无损 trace.bin + 几 KB summary.json；按需毫秒级 load_trace 或流式导出 .pftrace
```

你可以把它想象成给一辆已经调校到极限的 F1 赛车装遥测传感器：
- **源码插桩**相当于重新画底盘图纸、把传感器焊进发动机缸体，结果整台车变重、重心变了；
- **AIKET** 相当于保持原厂发动机和底盘一颗螺丝不动，先测出每个舱室的闲置缝隙，把微型无线传感器贴进去，跑完再把原始遥测带回来统一对表。

---

## 1.5 Code-as-Policy：为什么还需要与 Coding Agent 协同？

名字里的 **AI** 并不是让大模型去「逐条手写或猜 SASS 机器码」——让 Agent 为每个内核临场拼汇编既慢又脆，一旦漏掉一个分支偏移或 scoreboard 依赖就会在真卡上崩溃。

AIKET 坚持 **Code-as-Policy（代码即策略）** 分工（详见 [AGENTS.md](../../AGENTS.md) 与 [第 23 章](23-agent-optimization-loop.zh.md)）：
- **Agent 负责语义发现与边角问题**：读源码与反汇编确定观测边界、解读 `summary.json` 里的瓶颈、提出新优化假设；
- **确定性代码负责执行已验证的通用规则**：所有活变量分析、冒险检查、机器码编码、重定位与时钟校准全部沉淀在 `aiket/` 可复用代码中，由纯 CPU 单元测试严密守卫；
- **不安全或无收益时明确拒绝**：遇到未建模的间接跳转（如 `BRXU`/`JMX`）或外部设备调用，AIKET 会显式报错，绝不静默产出错误二进制。

---

## 小结与下一章

本章我们建立了三个核心直觉：GPU 内核的瓶颈藏在 warp 协同的时间轴里；源码级插桩会干扰编译器导致高扰动和 32 ns 量化；AIKET 通过「先编干净 `U.cubin`，再静态分析 + 机器码拼接 + 每 SM 周期时钟校准」把开销压低了 3 倍以上。

下一章 [02 环境搭建与第一个 Trace](02-setup-and-first-trace.zh.md) 将带你真正动手，用仓库自带的零外部依赖示例 `examples/mla_decode/` 跑出第一份 trace，并逐项看懂生成的 4 个文件。
