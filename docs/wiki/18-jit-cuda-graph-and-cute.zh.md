# 18 现代 AI 框架实战：Triton / DeepGEMM JIT、CUDA Graph 与 CuTe DSL 适配

> 语言：**中文** | [English](18-jit-cuda-graph-and-cute.md) | [目录首页](README.zh.md)
>
> **本章目标**：理解 Triton / DeepGEMM 运行期 JIT 内核、CUDA Graph 静态图录制/回放，以及 CUTLASS CuTe DSL 主机 MLIR 内嵌二进制三大现代 AI 框架的加载机制，掌握 AIKET 为它们分别设计的三条精准介入通道（CUPTI 自动拼接、`include/aiket/graph.hpp` 图节点替换、以及 `aiket/cute.py` Host-only IR 替换）。
>
> **对应源码**：[aiket/runtime/aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp)、[include/aiket/graph.hpp](../../include/aiket/graph.hpp)、[aiket/cute.py](../../aiket/cute.py)

---

## 18.1 为什么现代 AI 算子框架很难「先离线编译 cubin 再替换」？

手写简单 `.cu` 文件时，你可以轻松 `nvcc -cubin` 拿到一份静态 `.cubin`。但在现代大模型训练与推理栈（PyTorch / SGLang / vLLM / DeepGEMM / FlashAttention）里，常见的三种执行模式会把传统离线工具直接挡在门外：

1. **运行期 JIT 框架（Triton、DeepGEMM、NVRTC）**：内核直到 Python 运行到第一批数据时才根据张量形状、dtype、tile 大小现场编译出 cubin，而且经常直接从内存调用 `cuModuleLoadData`，磁盘上未必留有独立 `.cubin` 文件，符号名还带着模板参数或哈希后缀；
2. **CUDA Graph 录制与高频回放**：推理引擎把解码步的所有内核录进一张 `CUgraph`，实例化成 `CUgraphExec` 后反复 `cuGraphLaunch`——回放阶段根本不再调用 `cuLaunchKernel`，且如果每次回放不清空 `trace_buf`，多轮回放的事件会混杂在一起；
3. **CUTLASS CuTe DSL（MLIR CUDA dialect）**：编译产物直接嵌在主机侧 MLIR `llvm.mlir.global` 常量数组里，由 SDK 自己的初始化例程调用 `cudaLibraryLoadData` 加载——就算你手动替换了磁盘上的导出 cubin 文件，SDK 依然只认内存里那个 LLVM global！

下面我们逐一拆解 AIKET 针对这三种场景给出的精准工程解法。

---

## 18.2 Triton / DeepGEMM 等 JIT 框架：子串首锁 + 内存模块捕获

当你不传 `--cubin` 直接运行 `aiket trace --kernel flash_fwd --range ... -- python bench.py` 时，[aiket/profile.py](../../aiket/profile.py#L292-L373) 默认打开 **`match_substr=True`**（设置 `AIKET_KERNEL_MATCH_SUBSTR=1`）和 **`AIKET_AUTO_SPLICE=1`**。

看看 C++ 注入器如何优雅地跟 JIT 框架配合（[aiket_inject.cpp:433-490](../../aiket/runtime/aiket_inject.cpp#L433-L490) & [L763-L792](../../aiket/runtime/aiket_inject.cpp#L763-L792)）：
1. **JIT 编译完成加载瞬间抓包**：无论是 Triton 调用 `cuModuleLoadData` 还是 DeepGEMM 加载缓存 cubin，驱动一触发 `CUPTI_CBID_RESOURCE_MODULE_LOADED`，注入器就检查前 4 字节为 `\x7fELF` 且缓冲区内包含目标子串，把原始 cubin 字节拷进 `g_captured_cubins`；
2. **首次启动锁定唯一符号（`g_locked_kernel`）**：你不必手抄 200 个字符的 C++ mangled 名字，只需给 `--kernel` 传一个足够独特的子串（如 `sm90_fwd_kernel`）。首次在 `cuLaunchKernel` 匹配到完整符号名后，`name_matches_target_locked()` 会立刻把 `g_locked_kernel` 锁定为该精确符号；如果后续还有另一个无关内核也包含该子串，注入器会打印提示并跳过（防止两个不同签名/参数的内核错用同一份 `patched_func`！）；
3. **跨运行命中缓存**：首次拼接结果按 `(cubin_bytes, exact_kernel, splice_config)` 的 128-bit FNV-1a 哈希缓存在 `~/.cache/aiket/spliced/`；后续命中时跳过 `nvdisasm` 与 Python 拼接，直接读取缓存 cubin 并加载模块。

> **实战提示（Triton 与 CuTe 编译开关）**：使用 `--range` / `--mark` 时，目标内核必须保留可被 `nvdisasm --print-line-info-inline` 解析的行号表——对 `nvcc` 加 `-lineinfo`；对 Triton 请检查编译产物确实保留了 `.debug_line`（不同版本可通过 `TRITON_DEBUG` 等开关控制）；对于想用源码宏标记的 C++ 核，直接 `#include <aiket_markers.cuh>` 并在 `-lineinfo` 下编译即可。

---

## 18.3 CUDA Graph 的双轨支持：自动拦截 vs `include/aiket/graph.hpp`

### 路径 A：Standalone CUPTI 显式图节点拦截（零代码改动）

针对 Standalone 模式，[aiket/runtime/aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp#L903-L988) 显式拦截了 CUDA Graph 显式建图与回放的两个入口（注：流捕获走的是普通 `cuLaunchKernel` 回调，当前未做专门的 stream-capture 识别）：
1. **显式建图阶段（`cuGraphAddKernelNode` 与 `cuGraphAddKernelNode_v2`）**：
   - 识别目标 `nodeParams->func`（v2 分支同样基于 `nodeParams->func`，未单独解析 `CUkernel kern`）后，加载 `patched_func`、拷贝动态共享内存和簇属性、分配 `trace_buf` 并用同步 `cuMemsetD8` 清零；
   - 把修改后的 `func`、`kernelParams` / `extra` 写入 `thread_local CUDA_KERNEL_NODE_PARAMS_v1/v2`，并把 `params->nodeParams` 指向它——CUDA Driver 会把这份包含追加 `trace_buf` 参数的节点录进图里；
2. **回放阶段（`cuGraphLaunch` 与 `cuGraphLaunch_ptsz`）**：
   - 每次调用 `cuGraphLaunch` 进入 `CUPTI_API_ENTER` 时，注入器在该上下文的 `hStream` 上先插一条 **`cuMemsetD8Async(trace_buf, 0, last_trace_bytes, hStream)`**，同时刷新 `host_launch_mono_ns` / `host_launch_real_ns` 与 `dirty = true`；
   - **适用范围边界**：由于图节点在建图时按值拷贝了当时的 `trace_buf` 设备地址，且 `cuGraphLaunch` 按 `CUcontext` 清理当前 `trace_buf`，因此「自动捕获最后一轮完整回放」适用于**单目标节点、缓冲大小不再增长重分配、串行回放**的受限图场景（同一图内多目标节点或中途触发更大 launch 重分配 `trace_buf` 均会破坏该假设）。

### 路径 B：Official IKET / C++ 图节点原地替换（[include/aiket/graph.hpp](../../include/aiket/graph.hpp)）

在官方 IKET 后端（第 16 章）里，改造后的 `A.cubin` **不增加任何参数**（ABI 与原内核完全一致）。此时如果 C++ 宿主程序已经通过流捕获拿到了 `CUgraph`，可以直接 `#include <aiket/graph.hpp>`，在 `cuGraphInstantiate` 之前调用单头文件函数 `aiket::replace_kernel(graph, symbol, cubin_path, module, operation)`：

1. **唯一顶层节点定位**：遍历 `cuGraphGetNodes`，只认恰好 1 个名称等于 `symbol` 的 `CU_GRAPH_NODE_TYPE_KERNEL` 节点，且要求使用未打包的 `kernelParams != nullptr`（0 个或多个匹配直接返回 `CUDA_ERROR_INVALID_VALUE`）；
2. **逐参数 ABI 守恒校验**：循环调 `cuFuncGetParamInfo` 逐一核对原函数与新函数的每个参数的 `offset` 与 `size` 完全一致，并校验新函数没有多出额外参数，同时把所有实参按字节深拷贝出来；
3. **函数属性与动态共享内存迁移**：迁移 `NON_PORTABLE_CLUSTER_SIZE_ALLOWED`、`PREFERRED_SHARED_MEMORY_CARVEOUT` 与 `MAX_DYNAMIC_SHARED_SIZE_BYTES`（按 `parameters.sharedMemBytes`）；
4. **节点更新与字节回读校验**：调用 `cuGraphKernelNodeSetParams` 替换节点函数，立刻再调 `cuGraphKernelNodeGetParams` 逐个 `std::memcmp` 核对所有原参数字节未被改动（注意：回读校验发生在 `SetParams` 之后，若回读失败不会自动回滚已修改的节点）。

> **调用方生命周期与前置硬约束**（见 [graph.hpp:10-16](../../include/aiket/graph.hpp#L10-L16)）：① 当前 CUDA context 必须是该图的 context；② 保持原始捕获、输入/输出与工作区缓冲存活；③ 传入一个空的 `CUmodule&`，一旦 `cuModuleLoad` 成功（即使后续校验失败）均由调用方负责释放，且须保留至所有依赖该图的 `CUgraph` 与 `CUgraphExec` 销毁；④ 已实例化的旧 `CUgraphExec` 不会被更新，必须重新 `cuGraphInstantiate`。

---

## 18.4 CuTe DSL 适配：`aiket/cute.py` 如何只重跑 Host JIT 替换内嵌 cubin？

CUTLASS 4 的 Python **CuTe DSL**（`CudaDialectJitCompiledFunction`）把设备端编译好的 fatbin / cubin 作为一个 `!llvm.array<N x i8>` 类型的 `llvm.mlir.global` 字节串直接嵌进了主机端 MLIR 模块里，主机代码通过 `cudaLibraryLoadData` 加载它。

[aiket/cute.py](../../aiket/cute.py#L18-L82) 的 `bind_transformed_cute(compiled, selected_function, replacement)` 要求输入满足以下前置条件：必须是默认的 `CudaDialectJitCompiledFunction`、尚未首次加载（`compiled.jit_module is None`）、具备 `compiled.ir_module`、编译时开启 `--keep-cubin` 保留了字节型 `compiled.artifacts.CUBIN`，且 `selected_function` 位于 `compiled.kernel_info` 中。满足后，它借用 SDK 缓存命中时的同一条 **Host-only JIT 接缝**，完全不重编设备端代码（`device_recompiled = False`）：

```text
compiled (CudaDialectJitCompiledFunction，尚未首次 launch)
  │
  ├─ 1. 函数名集合门禁：elf_function_names(source) == elf_function_names(replacement)，且含 selected_function
  ├─ 2. 克隆 MLIR 模块，扫描顶层字符串属性（StringAttr）的 llvm.mlir.global，定位恰好 1 个包含 source cubin 字节的 global
  ├─ 3. 直接把该 global 的 value 替换为 raw cubin replacement，同步改写 global_type 为 !llvm.array<len(replacement) x i8>
  │      （利用 cudaLibraryLoadData 原生同时接受 raw cubin 和 fatbin，避开重造 fatbin 头部）
  ├─ 4. rewritten.operation.verify() 校验 IR 合法性
  └─ 5. 调用 owner.compiler_provider.jit(rewritten, ...) 仅重编译主机端胶水代码，更新 compiled.engine / capi_func / artifacts.CUBIN
```

这样一来，后续调用 `compiled(...)` 时会复用原 SDK 下沉后的主机 LLVM 程序、CU 属性与参数适配路径，而设备端加载的是 AIKET 改造后的 cubin（注意函数名集合一致不等于自动验证参数 ABI 或官方 collector 记录，仍需真卡核对输出与采集结果）。

---

## 18.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用 [aiket/elf.py](../../aiket/elf.py) 的 `elf_function_names()` 模拟 `bind_transformed_cute()` 的第一步 ELF 函数名集合门禁（仅校验 `.text.<name>` 名称集合，不包含参数 ABI 校验）：对比同符号集合与符号漂移两种输入，观察门禁如何拦截名称不匹配：

```python
import struct
from aiket.elf import elf_function_names

def make_minimal_cubin(func_names: list[str]) -> bytes:
    # elf_function_names() 扫描非空 .text.<name> 节名列表
    sec_names = [".shstrtab"] + [f".text.{n}" for n in func_names]
    shstr = bytearray(b"\x00")
    name_offs = {}
    for s in sec_names:
        name_offs[s] = len(shstr)
        shstr.extend(s.encode() + b"\x00")
    datas = [bytes(shstr)] + [b"\x00" * 16 for _ in func_names]
    offsets = []
    cur = 64
    for d in datas:
        offsets.append(cur)
        cur += len(d)
    shoff = cur
    n_secs = 1 + len(sec_names)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        2, 190, 1, 0, 0, shoff, 0, 64, 0, 0, 64, n_secs, 1,
    )
    shdrs = [struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    shdrs.append(struct.pack("<IIQQQQIIQQ", name_offs[".shstrtab"], 3, 0, 0, offsets[0], len(datas[0]), 0, 0, 1, 0))
    for i, s in enumerate(sec_names[1:], start=1):
        shdrs.append(struct.pack("<IIQQQQIIQQ", name_offs[s], 1, 6, 0, offsets[i], len(datas[i]), 0, 0, 16, 0))
    return ehdr + b"".join(datas) + b"".join(shdrs)

def check_cute_function_identity(selected: str, src_cubin: bytes, repl_cubin: bytes) -> str:
    src_fns = elf_function_names(src_cubin)
    repl_fns = elf_function_names(repl_cubin)
    if selected not in src_fns or set(src_fns) != set(repl_fns):
        return f"REJECT: src={src_fns} vs repl={repl_fns}"
    return f"ACCEPT: functions={src_fns}"

src = make_minimal_cubin(["cute_gemm_sm90", "cute_epilogue"])
good_repl = make_minimal_cubin(["cute_gemm_sm90", "cute_epilogue"])
bad_repl = make_minimal_cubin(["cute_gemm_sm90_other"])

print("same symbol set :", check_cute_function_identity("cute_gemm_sm90", src, good_repl))
print("symbol mismatch :", check_cute_function_identity("cute_gemm_sm90", src, bad_repl))
```

预期输出：

```text
same symbol set : ACCEPT: functions=['cute_gemm_sm90', 'cute_epilogue']
symbol mismatch : REJECT: src=['cute_gemm_sm90', 'cute_epilogue'] vs repl=['cute_gemm_sm90_other']
```

---

## 小结与下一章

至此，无论是 PyTorch / Triton / DeepGEMM 的运行期 JIT 内核、高频回放的 CUDA Graph，还是内嵌 MLIR 全局常量的 CuTe DSL，我们都已经彻底打通了把改造后的 `.cubin` 安全送进 GPU 并回收 `trace.bin` 的全部路径。

但从 GPU 拷回来的 `trace.bin` 里，每个事件记录的只是各自 SM 本地的 26-bit 截断周期数（`SR_CLOCKLO << 6`），不同 SM 之间的时钟起点互不对齐，长内核运行中还会发生 26-bit / 32-bit 计数器回绕甚至 DVFS 频率波动！下一章 [19 多 SM 时钟同步与 26-bit / 32-bit 计数器回绕还原：`AnchorCalibrator` 数学全解](19-sm-clock-calibration-and-wrap.zh.md) 将彻底解开 AIKET 如何把这些本地周期数严丝合缝地校准到全局纳秒时间轴上。
