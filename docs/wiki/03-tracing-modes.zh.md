# 03 三种接入方式如何选

> 本章涉及的旧版兼容接口已归档至 `archive/official-iket-compat`。当前用法见[入门指南](../../GETTING_STARTED.md)。

> 语言：**中文** | [English](03-tracing-modes.md) | [目录首页](README.zh.md)
>
> **本章目标**：清晰掌握 AIKET 的三种观测点接入方式（源码行号、零侵入 CUDA 宏、兼容 `iket-cuda` 宏），明确每种方式如何指定起止点、如何捕获 payload、以及在什么工程场景下该选哪一种。
> **对应源码**：[aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh)、[aiket/include/aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh)、[aiket/placement/lines.py](../../aiket/placement/lines.py)、[aiket/placement/match.py](../../aiket/placement/match.py)

---

## 3.1 一张表先看懂三种方式的区别

给内核加观测点就像给房子装电表，有三种常见处境：房子是别人建好的或由前端 DSL 现场生成的（Triton / CuTe DSL / TileLang / 第三方库）、房子是自己正在画图纸的（CUDA C++ / CUTLASS & CuTe C++）、房子里已经装过一套老电表只想换表芯（已有 `iket-cuda` 宏）。AIKET 恰好对应这三种接入方式：

| 接入方式 | 需要改内核源码？ | 需要额外编译 `M.cubin`？ | Payload 捕获方式 | 最适合的场景 |
| :--- | :---: | :---: | :--- | :--- |
| **方式 1：源码行号（`--range` / `--mark`）** | 否 | 否 | 默认为 `0`，可用 `--payload NAME=UR4-1` 显式绑定 | **Triton / CuTe DSL（Python）/ TileLang** 等 JIT 前端、FlashAttention / FlashMLA / FlashInfer 等第三方源码或现成 cubin |
| **方式 2：零编译侵入宏（`aiket_markers.cuh`）** | 轻度加宏（编译前变空操作） | 否（单次 `U.cubin`） | 自动推断简单循环计数器与整型常量 | **自研 CUDA C++ 与 CUTLASS / CuTe C++ 内核（推荐）**，改完行号也不会漂移 |
| **方式 3：`iket-cuda` / 哨兵宏（`aiket_iket_compat.cuh` / `aiket_markers.cuh`）** | 仅替换 `#include` 或加带 ID 宏 | 可选（离线双编译 `M.cubin`，**不上 GPU 执行**） | 单编译同方式 2；双编译可从 `U` 中找回非循环 GPR 及其单层仿射偏移 | 已有 `iket-cuda` 宏的存量核，或可控制构建、需要高精度确定性选点 / 非循环 GPR payload 的自研 CUDA / CUTLASS 内核 |

**统一中间契约 `sites.json`**：无论来自 `--range`、`--source`、`--marked M.cubin`，还是由人工 / Coding Agent 审阅 `nvdisasm` 后微调出的站点计划，所有前端最终都汇聚成同一份标准的 **`sites.json`**。常规内核用确定性 CLI 一键生成即可；只有在面对极端模板展开或多分支汇聚的第三方大核、触发预览告警或运行期 `Unmatched > 0` 时，才需要由人或 Agent 读反汇编精调 `sites.json` 并通过 `--sites sites.json` 传入。下游的 `--dry-run` 静态指令核对、SASS 拼接、CUPTI 注入与 `.pftrace` 导出完全共用同一条流水线。

---

## 3.2 方式 1：零源码修改——按 `-lineinfo` 行号追踪

只要内核编译时保留了 `-lineinfo`（**Triton 默认自带**，CUDA 加 `-lineinfo`），你可以一行源码都不改，直接用 `--range`、`--mark`、`--sync` 圈定观测区间。

### 场景 A：Triton / CuTe DSL / TileLang / PyTorch JIT 内核（省略 `--cubin`，运行时自动拦截）

当 cubin 是运行期由 Triton、CuTe DSL（Python）、TileLang 或 PyTorch JIT 现场编出来的，你手头并没有现成的 `.cubin` 文件。此时省略 `--cubin`，改传 `--kernel <内核名或子串>`：

```bash
aiket trace \
  --kernel fused_sigmoid_gating_delta_rule_update_kernel \
  --range state_load=fused_sigmoid_gating_recurrent.py:271-280 \
  --range gating_norm=fused_sigmoid_gating_recurrent.py:324-446@4 \
  --range delta_and_out=fused_sigmoid_gating_recurrent.py:467@3-490@2 \
  --range state_store=fused_sigmoid_gating_recurrent.py:527@2-535 \
  --capacity 64 \
  --out-dir kda_trace_out \
  -- python3 run_kda_decode.py
```

运行时发生的事情（详见 [第 17 章](17-cupti-injection-and-cache.zh.md)）：CUPTI 在驱动加载 JIT 模块的瞬间截获原始 cubin 字节，调用 AIKET 现场完成行号解析与拼接，把补丁后的 cubin 缓存在 `~/.cache/aiket/spliced`，再无缝继续执行。第二次跑同一内核时直接命中缓存。

### 场景 B：离线 cubin + 行号范围

如果你手头已经有 `mla_decode.cubin`，也可以直接用行号方式追踪它，完全不用依赖源码里的宏：

```bash
aiket trace \
  --cubin mla_decode.cubin \
  --range qk_gemm=mla_decode.cu:25-33 \
  --range softmax=mla_decode.cu:37-45 \
  --range pv_gemm=mla_decode.cu:49-57 \
  --mark epilogue=mla_decode.cu:61 \
  --capacity 128 \
  --out-dir mla_line_out \
  -- python3 examples/mla_decode/run.py mla_decode.cubin
```

### 行号语法速查

| 参数 | 语法 | 含义 |
| :--- | :--- | :--- |
| `--range` | `NAME=[FILE:]START[@OCC]-END[@OCC]` | 在 `START` 区域首条指令前插 `start`，在 `END` 区域末条指令后插 `end` |
| `--mark` | `NAME=[FILE:]LINE[@OCC]` | 在 `LINE` 处记录单点时间戳（Perfetto instant event） |
| `--sync` | `NAME=[FILE:]LINE[@OCC]` | 在 `LINE` 处插入中段 `(globaltimer64, sm_clock32)` 校准锚点（消耗 2 个槽位，适合超长/跨 26-bit wrap/DVFS 内核） |
| `--payload` | `NAME=UR4` 或 `NAME=UR4-1` 或 `NAME=R12+0` | 为指定站点显式绑定 32-bit 寄存器 payload（支持常量加减偏移） |

> 为什么会有 `@4`、`@3` 这种后缀？当编译器把一段循环展开成多份副本，或将一条 Python/CUDA 语句拆散调度到多个基本块时，同一行源码在反汇编里会出现多次。用 `--dry-run` 预览时，AIKET 会把所有候选区域（`@1=0x...`, `@2=0x...`）列出来，让你用 `@OCC` 精确指定目标区域（原理见 [第 05 章](05-lineinfo-and-occ-regions.zh.md)）。

---

## 3.3 方式 2：零编译侵入宏（`aiket_markers.cuh`，推荐）

方式 1 的唯一小缺点是：当你频繁修改自己的 `.cu` 文件增删代码行时，命令行里的行号会跟着漂移。对于自研 CUDA 内核，推荐使用 [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh)：

```cpp
#include "aiket_markers.cuh"

__global__ void attention_kernel(/* ... */) {
    for (int kv = 0; kv < num_kv_blocks; ++kv) {
        AIKET_START("qk_gemm", kv);
        // ... QK^T ...
        AIKET_END("qk_gemm");

        AIKET_START("softmax", kv);
        // ... online softmax ...
        AIKET_END("softmax");
    }
    AIKET_POINT("epilogue");
}
```

它的两个核心优势：
1. **对 `nvcc` 零影响**：四个宏在编译时全部展开为 `do {} while (0)`，单次编译得到的 `U.cubin` 就是生产发布版二进制，不需要维护「带 profiling 的测试构建」和「生产构建」两套 binary。
2. **自动跟随源码行号 + 自动推断循环 payload**：`aiket trace --cubin U.cubin --source kernel.cu` 会自己扫描源码里的 `AIKET_START`/`AIKET_END` 位置（如果 `-lineinfo` 记录的源码路径在本机直接可读，连 `--source` 都可以省略），并自动把 `kv` 绑定到对应的循环归纳寄存器上。

---

## 3.4 方式 3：兼容 `iket-cuda` 宏（`aiket_iket_compat.cuh`）

如果你的代码库已经写好了 [`iket-cuda`](https://github.com/revollllt/iket-cuda) 宏（我们基于官方 IKET Profiler 协议实现的 CUDA 宏封装，包含 `IKET_DECLARE_RANGE`、`IKET_RANGE_START/END`、`IKET_RANGE_PUSH/POP`），不需要逐行改写，只要把头文件替换成 [aiket/include/aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh)：

```cpp
#include "aiket_iket_compat.cuh"

IKET_DECLARE_START_END(EVT_QK, 1, "qk_gemm");
IKET_DECLARE_RANGE(EVT_SOFTMAX, 3, "softmax");

__global__ void attention_kernel(/* ... */) {
    for (int kv = 0; kv < num_kv; ++kv) {
        IKET_RANGE_START(EVT_QK, kv);
        // ... QK ...
        IKET_RANGE_END(EVT_QK, kv);

        IKET_RANGE_PUSH(EVT_SOFTMAX, kv);
        // ... softmax ...
        IKET_RANGE_POP();
    }
}
```

方式 3 支持两种构建模式：

1. **单编译模式（默认 `-DAIKET_ENABLE=0 -lineinfo`）**：宏全部展开为空操作，走和方式 2 完全一样的源码扫描 + `-lineinfo` 路径。
2. **双编译哨兵模式（可选 `-DAIKET_ENABLE=1 -lineinfo`——零额外 GPU 运行时开销）**：如果你能控制自研 CUDA / CUTLASS 内核的编译流程，希望获得更高精度的确定性落点，或者要捕获非循环变量的 GPR payload（例如内核本身已算好的 `req_id` 或其单层仿射偏移 `tile_idx + 1`，详见 [第 07 章](07-sentinel-and-fingerprint-match.zh.md) 的恢复边界），可以额外编一份 `M.cubin`（`aiket_markers.cuh` 的带 ID 宏同样支持该模式）：
   ```bash
   nvcc -arch=sm_90a -O3 -lineinfo -DAIKET_ENABLE=0 -I aiket/include -cubin attn.cu -o U.cubin
   nvcc -arch=sm_90a -O3 -lineinfo -DAIKET_ENABLE=1 -I aiket/include -cubin attn.cu -o M.cubin

   aiket trace --cubin U.cubin --marked M.cubin --capacity 128 --out-dir attn_out -- ./run_attn
   ```
   在 `M.cubin` 中，每个带 payload 的站点只发射 1–2 条非访存哨兵指令（无 payload 为单条 `pmevent.mask`，带 payload 为 `setp.eq.u32` 加谓词 `pmevent.mask`；不碰共享内存、不依赖官方 IKET 运行时）；`aiket match` 通过比对 `U.cubin` 和 `M.cubin` 的上下文指令指纹，把精确 PC 和 payload 寄存器映射回干净的 `U.cubin` 并产出 `sites.json`。
   - **关键特性：在 Standalone 双编译模式（`trace --marked` / `match`）下，`M.cubin` 绝不上 GPU 执行！** 真正被拼接探针并加载到 GPU 运行的仍然是未经哨兵改动的干净 `U.cubin`（注：仅在官方 IKET `U + M -> A` 对比基线时，才会把 `M.cubin` 交给 `run-iket` 跑对照组）。因此在同等探针布局与载荷下，Standalone 双编译只多了一次离线主机端编译，**GPU 运行时开销与单编译（`--source`）或 `--range` 模式完全一致**。

> 安全保护与上卡前验真：如果 `U <-> M` 匹配出现置信度偏低的歧义站点（`needs_review`），`aiket trace --marked` 会把候选计划写进 `sites.json` 并**默认拒绝继续拼接**，防止静默测错区间。此外，无论是 `--range`、`--source`、`--marked` 还是 `--sites`，上卡前都建议先跑 `--dry-run`：AIKET 会在预览末尾确定性审计每个配对区间 `[start_pc, end_pc)` 内的关键 SASS 指令数（如 `HGMMA`/`QGMMA`、`MUFU.EX2`、`UTMALDG`/`UTMASTG` 与同步等待指令），并在区间含异步发射却缺少同步等待时发出提示；上卡采集后再结合硬件理论周期下界交叉验真（完整闭环见 [第 05 章](05-lineinfo-and-occ-regions.zh.md) 与 [第 22](22-reading-production-traces.zh.md)/[23 章](23-agent-optimization-loop.zh.md)）。

---

## 3.5 一分钟选型决策树与常见框架对照

```text
你想追踪的内核属于哪类前端？（所有路径最终统一汇聚为 sites.json）
 ├── Python DSL / 第三方库 / 现成 cubin（Triton、CuTe DSL Python、TileLang、预编译库）
 │     └── 选【方式 1】：--range / --mark（JIT 内核用 --kernel，离线用 --cubin）
 │           └── 若极端模板展开 / 多分支汇聚触发告警或 Unmatched > 0：
 │               由人或 Agent 读 nvdisasm 精调 sites.json，再传 --sites sites.json
 └── 可控构建的自研 CUDA C++（含 CUTLASS / CuTe C++ 模板核）
       ├── 已有 iket-cuda 宏，或需要高精度确定性选点 / 非循环 GPR payload？
       │     └── 选【方式 3】：#include "aiket_iket_compat.cuh" 或带 ID 的 aiket_markers.cuh
       │           ├── 简单循环 payload → 单编译 (-DAIKET_ENABLE=0)
       │           └── 更高确定性 / 非循环 GPR payload → 双编译 (--marked M.cubin；M.cubin 不上卡，GPU 开销同单编译)
       └── 新加常规观测点？
             └── 选【方式 2】：#include "aiket_markers.cuh" + AIKET_START / AIKET_END
                   （打包在 .so / PyTorch 扩展里时，直接用 --kernel 走 CUPTI 运行时拦截）
```

不同开发生态的实操要点速查：

| 内核前端 | 推荐接入方式 | 关键注意点 |
| :--- | :--- | :--- |
| **CUDA C++** | 方式 2（或方式 1） | 编译加 `-lineinfo`；离线 cubin 用 `--cubin`，内嵌在可执行文件/`.so` 里用 `--kernel` |
| **CUTLASS / CuTe C++** | 方式 2 / 方式 1（已有宏用方式 3） | 本质仍是 `nvcc` 编译的 CUDA C++；模板深层内联或循环展开易产生多份 `@OCC` 区域，先用 `--dry-run` 核对落点；已在 `U` 中算好的 `cute` 坐标寄存器（或单层仿射偏移）可用 `--payload` 或方式 3 双编译补绑 |
| **Triton（Python）** | 方式 1（`--kernel` + `--range`/`--mark`） | Triton 默认带 `-lineinfo`，直接按 `.py` 行号追踪，CUPTI 自动拦截 JIT cubin |
| **CuTe DSL（Python）** | 方式 1（`--kernel` + `--range`/`--mark`） | Python JIT 走 CUPTI 自动拦截；若需在 Python 侧显式替换（例如对接官方 IKET 后端），编译加 `--keep-cubin` 后用 [aiket/cute.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/cute.py) 的 `bind_transformed_cute()`（见 [第 18 章](18-jit-cuda-graph-and-cute.zh.md)） |
| **TileLang（Python → CUDA）** | 方式 1（`--kernel` + `--range`/`--mark`） | 编译参数需确保开启 `-lineinfo`；先检查目标 cubin 的 `-lineinfo` 指向生成后的 CUDA 文件还是源码行，再用 `--dry-run` 确认起止 PC 后上卡采集 |

---

## 小结与下一章

本章梳理了 AIKET 三种接入模式的用法、payload 捕获能力与适用边界。从下一章开始，我们正式掀开引擎盖，进入 Part 2——首先在 [04 Cubin ELF 剖析、EIATTR 属性与内核参数追加](04-cubin-elf-and-params.zh.md) 中看看一个 `.cubin` 文件内部究竟长什么样，以及 AIKET 如何从二进制里准确读出内核代码段并安全追加隐藏追踪参数。
