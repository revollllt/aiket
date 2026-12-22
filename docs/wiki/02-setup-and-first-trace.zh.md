# 02 环境搭建与第一个 Trace

> 语言：**中文** | [English](02-setup-and-first-trace.md) | [目录首页](README.zh.md)
>
> **本章目标**：完成 AIKET 安装，编译并运行仓库内置的零外部依赖示例 `examples/mla_decode/`，完整走通 `aiket trace` → `aiket show` → `aiket export` → `aiket.load_trace()` 四个核心步骤，并看懂输出目录中的每一个文件。
> **对应源码**：[examples/mla_decode/](../../examples/mla_decode/README.md)、[aiket/__main__.py](../../aiket/__main__.py)、[aiket/runtime/profile.py](../../aiket/runtime/profile.py)、[aiket/views/show.py](../../aiket/views/show.py)

---

## 2.1 运行前提与安装

AIKET 的核心 Python 包**不依赖 PyTorch、Triton 或任何第三方 Python 库**（纯 Python 标准库实现）。要在真实 GPU 上采集 trace，只需要标准的 Linux + CUDA 工具链：

| 依赖项 | 要求 | 用途 |
| :--- | :--- | :--- |
| **GPU 架构** | NVIDIA **SM90**（H20 / H100 / H200）或 **SM120**（Blackwell / RTX PRO 6000D） | 机器码拼接与采集目标架构 |
| **Python** | `>= 3.10` | 运行 `aiket` CLI 与解码器 |
| **CUDA Toolkit** | `nvcc`、`nvdisasm`、`cuobjdump`、CUPTI 头文件与 `libcupti.so`、`libcuda.so.1` | 反汇编、静态分析与运行时注入 |
| **C++17 编译器** | `g++` 或 `clang++` | 首次运行时自动编译 `libaiket_inject.so` 并缓存 |

在仓库根目录执行可编辑安装（或从已构建的 wheel 安装）：

```bash
python3 -m pip install -e .
```

安装完成后检查 CLI 入口是否生效：

```bash
aiket --version
aiket --help
```

预期输出：

```text
aiket 0.0.1
usage: aiket [-h] [-V] {trace,splice,match,profile,decode,export,show,merge} ...

AIKET CLI: match, splice, profile, decode, export, and show GPU kernel traces.
```

> 提示：命令 `aiket ...` 与 `python3 -m aiket ...` 完全等价。如果机器上没有 GPU，也可以随时运行 `python3 -m unittest discover -s tests -q` 验证全部纯 CPU 静态分析、编码、重定位与 `.pftrace` 单元测试。

---

## 2.2 认识我们的第一个实验内核：`mla_decode_kernel`

为了让你不需要配 PyTorch、FlashAttention 或任何重型框架就能上手，仓库内置了 [examples/mla_decode/mla_decode.cu](../../examples/mla_decode/mla_decode.cu) 和纯标准库 `ctypes` 启动器 [examples/mla_decode/run.py](../../examples/mla_decode/run.py)。

这个 62 行的小内核模拟了大语言模型解码阶段一个经典的 KV-cache 注意力循环：16 个 CTA，每个 CTA 有 4 个 warp（128 个线程），循环遍历 `num_kv_blocks = 8` 个 KV block，每轮依次执行三个阶段，最后写出结果：

```cpp
#include "aiket_markers.cuh"

extern "C" __global__ void mla_decode_kernel(/* ... */) {
    // ... 初始化 q_val, m_i, l_i, acc ...
    #pragma unroll 1
    for (int kv = 0; kv < num_kv_blocks; ++kv) {
        AIKET_START("qk_gemm", kv);   // 第 24 行：标记 QK^T 开始，并附带循环变量 kv
        // ... 25–33 行：读取 block_pages[kv]，计算 score + __syncthreads() ...
        AIKET_END("qk_gemm");         // 第 34 行

        AIKET_START("softmax", kv);   // 第 36 行
        // ... 37–45 行：online softmax 更新 m_i, l_i + __syncthreads() ...
        AIKET_END("softmax");         // 第 46 行

        AIKET_START("pv_gemm", kv);   // 第 48 行
        // ... 49–57 行：P * V 累加 + __syncthreads() ...
        AIKET_END("pv_gemm");         // 第 58 行
    }
    AIKET_POINT("epilogue");          // 第 60 行：单点时间戳
    out[bid * head_dim + tid] = acc / (l_i + 1e-6f);
}
```

留意一个关键细节：打开 [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh#L88-L91)，你会看到这四个宏的定义极其「朴素」：

```cpp
#define AIKET_START(...) do {} while (0)
#define AIKET_END(...)   do {} while (0)
#define AIKET_POINT(...) do {} while (0)
#define AIKET_SYNC(...)  do {} while (0)
```

也就是说，在 `nvcc` 眼里，这些宏在预处理阶段就**彻底消失了**——编译出来的 `mla_decode.cubin` 与完全没写宏的原生内核一模一样。唯一的要求是编译时带上 `-lineinfo`，把「哪条 SASS 对应哪一行源码」的行号表保留在 cubin 里。

---

## 2.3 第一步：编译干净的 `U.cubin` 并做 `--dry-run` 预演

根据你的 GPU 架构选择 `-arch=sm_90a`（H100 / H20 / H200）或 `-arch=sm_120a`（Blackwell / RTX PRO 6000D），先编译出干净的 cubin：

```bash
# Hopper (H100/H20/H200) 用 -arch=sm_90a；Blackwell 用 -arch=sm_120a
nvcc -arch=sm_120a -O3 --use_fast_math -lineinfo -I aiket/include \
  -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin
```

在真正上卡跑之前，养成先加 `--dry-run` 预演的好习惯。这一步不会启动 GPU，而是做完「源码扫描 → `-lineinfo` 对齐 → 静态分析 → SASS 拼接」，并把每个探针将要插入的精确 PC 和推导出的 payload 寄存器打印出来给你核对：

```bash
aiket trace \
  --cubin mla_decode.cubin \
  --source examples/mla_decode/mla_decode.cu \
  --capacity 128 \
  --dry-run \
  --out-dir mla_trace_out
```

预期终端输出：

```text
AIKET Site Placement Preview (Source <-> SASS)
==============================================================================
Kernel : mla_decode_kernel   Sites : 7

[1] qk_gemm start  (mla_decode.cu:macro L24 -> L25)
    PC      : 0x0180  (loop: 0x180..0x970)
    Prev    : /*0170*/ UMOV UR4, URZ  [mla_decode.cu:14]
    At PC   : /*0180*/ LDC.64 R6, c[0x0][0x398]  [mla_decode.cu:25]  <-- probe inserted BEFORE this
    Source  : 25 | int page_id = block_pages[kv];
    Payload : UR4 (inferred from loop 'kv' at mla_decode.cu:23 (inc@0x210))

[2] qk_gemm end    (mla_decode.cu:macro L34 -> L33)  PC: 0x0660
[3] softmax start  (mla_decode.cu:macro L36 -> L37)  PC: 0x0660  Payload: UR4 -1 (inc@0x210)
[4] softmax end    (mla_decode.cu:macro L46 -> L45)  PC: 0x0720
[5] pv_gemm start  (mla_decode.cu:macro L48 -> L49)  PC: 0x0730  Payload: UR4 -1 (inc@0x210)
[6] pv_gemm end    (mla_decode.cu:macro L58 -> L57)  PC: 0x0950
[7] epilogue mark  (mla_decode.cu:macro L60 -> L61)  PC: 0x0980  (outside loop)

Spliced mla_trace_out/patched.cubin (mode=native_effects, slots=168->248, GPR=30->30, slab=1056B)
```

看懂这几行输出就等于掌握了一半 AIKET：
- **`GPR=30->30`**：插了 7 个记录点（含 3 个带 payload 的区间和 1 个单点），通用寄存器数量一点没涨。
- **`Payload: UR4` 与 `UR4 -1`**：编译器在 `0x210` 处提前把循环计数器 `UR4`（即 `kv`）加了 1，所以 `0x180` 处直接读 `UR4`，而在 `0x660`、`0x730` 处 AIKET 自动记下「解码时减 1」，确保三段区间拿到的 `kv` 都是 `0..7`（详细原理见 [第 06 章](06-macro-scan-and-loop-payloads.zh.md)）。

---

## 2.4 第二步：上卡采集并看懂终端摘要

去掉 `--dry-run`，在 `--` 后面接上你的运行命令：

```bash
aiket trace \
  --cubin mla_decode.cubin \
  --source examples/mla_decode/mla_decode.cu \
  --capacity 128 \
  --out-dir mla_trace_out \
  -- python3 examples/mla_decode/run.py mla_decode.cubin
```

预期终端输出（SM120 实测）：

```text
mla_decode.cubin: blocks=16 kv=8 max_abs_err=5.394e-07
AIKET Standalone Trace Summary
==============================================================================
Kernel         : mla_decode_kernel
Active warps   : 64   Anchored SMs : 16   Effective SM clock : 2346.93 MHz
Events / Ranges: 3136 / 1536   Unmatched : 0   Overflow warps : 0

Phase Latencies (calibrated SM clock -> ns)
Phase                      Count        Min        p50        p95        Max   p50 cyc
--------------------------------------------------------------------------------------
qk_gemm                      512     360 ns     387 ns     531 ns     545 ns       908
pv_gemm                      512     156 ns     190 ns     202 ns     208 ns       445
softmax                      512      44 ns      46 ns      47 ns      48 ns       109

Top 5 Slowest Instances
Phase                    Duration   Cycles   SM CTA          Warp  Payload
--------------------------------------------------------------------------
qk_gemm                    545 ns     1280   14 14,0,0          0        0
qk_gemm                    545 ns     1279   14 14,0,0          1        0
qk_gemm                    543 ns     1276    0 0,0,0           0        0
qk_gemm                    543 ns     1275    0 0,0,0           1        0
qk_gemm                    541 ns     1269   14 14,0,0          3        0

Payload summary: 8 unique values (min=0, max=7, total=1536)
```

只看这 20 行摘要，已经能得出两条硬结论：
1. **数值与结构双健康**：`max_abs_err = 5.394e-07`（与 CPU 参考结果一致），`Unmatched : 0`，`Overflow warps : 0`，`64` 个 warp 全部录全。
2. **冷启动特征一眼暴露**：`Top 5 Slowest Instances` 里的 `Payload` 全是 `0`（即 `kv = 0` 首轮 KV 块加载遇到冷缓存未命中，`~543 ns`），而进入稳态后 `qk_gemm` 的中位数回落到 `387 ns`。

---

## 2.5 认识输出目录的「紧凑四件套」

打开 `mla_trace_out/`，你会发现里面非常清爽，没有几百 MB 的巨型 JSON：

```text
mla_trace_out/
├── sites.json      # 源码 -> SASS PC 站点计划（离线 --cubin 模式生成）
├── patched.cubin   # 拼接探针后的可执行 cubin
├── patched.json    # 探针元数据（site_id 映射、slab 大小、overflow_mode）
├── launch.json     # 实际拦截到的 grid / block / rank / device 信息
├── trace.bin       # 原始紧凑二进制事件缓冲（100% 无损的唯一真相源）
└── summary.json    # 仅 2–4 KB 的结构化摘要（phase_stats / top_slowest / median_cta）
```

> 为什么默认不写全量明文事件 JSON？在 H100 FA3 200 万事件规模下，把每条事件展开成缩进 JSON 会膨胀到约 1 GB 文本、耗时 30 秒以上；而保留 `trace.bin` + `launch.json` + `patched.json` + 几 KB 的 `summary.json` 做到 **0 信息损失、体积缩小 24×–35×、后处理提速 17× 以上**（详见 [第 20 章](20-compact-binary-pftrace-and-merge.zh.md)）。

---

## 2.6 第三步：随时查看摘要、导出 Perfetto 或按 CTA 局部画图

采集完后，所有二次分析都直接基于 `mla_trace_out/` 完成：

1. **毫秒级重看终端摘要（直接读 `summary.json`）**：
   ```bash
   aiket show mla_trace_out --top 10
   ```

2. **按需流式导出二进制 `.pftrace`，拖进 [ui.perfetto.dev](https://ui.perfetto.dev) 交互浏览**：
   ```bash
   # 全卡导出（支持 .pftrace 或自动 gzip 压缩的 .pftrace.gz）
   aiket export mla_trace_out -o mla_trace_out/trace.pftrace

   # 如果是大内核，也可以只导出某 1 个 CTA（几十毫秒完成、体积只有几十 KB）
   aiket export mla_trace_out -o mla_trace_out/cta0.pftrace --cta 0,0,0
   ```

3. **在 Python 中按需只加载 1 个代表 CTA 做自定义画图**：
   ```python
   import json
   import aiket

   # 1. 先读 3 KB 的 summary.json 拿到中位耗时的代表 CTA
   summary = json.loads(open("mla_trace_out/summary.json").read())
   median_cta = summary["cta_summary"]["median_cta"]

   # 2. 只解码这 1 个 CTA（仍然使用全卡 SM 时钟校准，耗时仅十几毫秒）
   trace = aiket.load_trace("mla_trace_out", cta=median_cta, include_events=False)
   print("CTA:", median_cta, "ranges:", len(trace["ranges"]))
   ```

把 `mla_decode_kernel` 的多 SM 时间线与稳态放大图画出来，就能直观看到跨 SM 结束偏斜和每轮 `kv = 0..7` 的精确同步对齐：

![SM120 mla_decode_kernel 实测时间线](../images/trace_mla_decode_sm120.png)

---

## 小结与下一章

本章我们从安装到跑通 `examples/mla_decode/`，完整体验了 `aiket trace`（含 `--dry-run` 预演）→ `aiket show` → `aiket export -o trace.pftrace` → `aiket.load_trace(cta=...)` 的标准工作流。

在真实工程里，你面对的内核可能来自 Triton Python、第三方预编译 cubin，或者已经写满 `iket-cuda` 宏的老代码。下一章 [03 三种接入方式如何选](03-tracing-modes.zh.md) 将系统对比 AIKET 提供的三种前端接入模式与选型边界。
