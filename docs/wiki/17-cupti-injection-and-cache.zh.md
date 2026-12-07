# 17 零代码入侵的秘密：CUPTI C++ 注入器、参数追加改写与内容哈希自动缓存

> 语言：**中文** | [English](17-cupti-injection-and-cache.md) | [目录首页](README.zh.md)
>
> **本章目标**：揭开 `aiket trace` / `aiket profile` 无需改动用户一行宿主代码即可拦截并替换 GPU 内核的底层机制——精读 `libaiket_inject.so` 的 CUPTI 回调链路、两套 CUDA 参数约定（`kernelParams` 与打包 `extra`）的透明追加改写、SHA-256/FNV-1a 自动拼接缓存与防递归 `fork`/`exec`，以及多 Rank / 多卡落盘流程。
>
> **对应源码**：[aiket/runtime/aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp)、[aiket/profile.py](../../aiket/profile.py)

---

## 17.1 不改一行代码怎么截胡 GPU 内核？`CUDA_INJECTION64_PATH`

NVIDIA CUDA 驱动内建了一个官方扩展入口：只要进程启动时环境变量 **`CUDA_INJECTION64_PATH`** 指向一个动态库，CUDA Driver 在初始化阶段就会自动 `dlopen` 该库并调用其导出的 `extern "C" int InitializeInjection(void)`。

[aiket/profile.py](../../aiket/profile.py#L62-L100) 的 `build_injector_library()` 利用这一机制实现了按需编译：
1. 读取 [aiket/runtime/aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp)，再依文件名排序读取同目录的头文件。拼接这些文件的字节，取 SHA-256 的前 **12 个十六进制字符**作为摘要；
2. 检查 `~/.cache/aiket/libaiket_inject_<digest>.so` 是否已存在——命中则直接复用，未命中则定位 `CUDA_HOME` 与 CUPTI 头文件/库，用宿主 C++ 编译器（`g++` / `c++`）执行 `-O2 -std=c++17 -shared -fPIC` 编译到该路径（首次构建依赖本机安装 CUDA、CUPTI 与 C++ 编译器，且并发构建写同一路径）；
3. 子进程启动时由 Python 注入 `CUDA_INJECTION64_PATH` 及 `AIKET_*` 环境变量，**完全无需修改目标程序、无需重编 PyTorch / Triton / C++ 应用**！

---

## 17.2 双运行模式：预拼接 vs 运行期自动拼接（`AIKET_AUTO_SPLICE=1`）

`InitializeInjection()`（[aiket_inject.cpp:1478](../../aiket/runtime/aiket_inject.cpp#L1478)）支持两种模式：

| 维度 | 预拼接模式（`aiket profile`） | 运行期自动拼接模式（`aiket trace` 无 `--cubin`；注：CLI 要求 `--marked` 搭配 `--cubin`） |
| :--- | :--- | :--- |
| **开关变量** | `AIKET_PATCHED_CUBIN=/path/to/patched.cubin` | `AIKET_AUTO_SPLICE=1` |
| **捕获时机** | 启动时直接读入已改好的 cubin 字节 | 订阅 `CUPTI_CBID_RESOURCE_MODULE_LOADED`，捕获模块镜像以便在启动时确认归属 |
| **拼接触发** | 离线已完成 | 目标内核**首次启动**时在 `ensure_auto_spliced_cubin_locked()` 中使用已确认归属的模块镜像，再按内容哈希查 `~/.cache/aiket/spliced/` |
| **缓存键** | 无 | `<64-hex cubin SHA-256>-<16-hex FNV-1a>`。后缀涵盖版本前缀、精确符号名和序列化的拼接配置。 |

注意自动拼接模式里的三个关键工程细节与边界：
1. **模块加载方式**：两种模式均继承 `CUDA_MODULE_LOADING`，未设置时使用 CUDA 默认值。在 CUDA 13.1 上，CUDART 直接启动内核时，`LAZY` 允许注入器在查询函数时确认模块归属。显式使用 `EAGER` 时，模块可能在主上下文初始化期间加载，此时无法确定其归属。如果遇到 `unresolved owning cubin`，可用 `CUDA_MODULE_LOADING=LAZY` 重试。
2. **缓存失效边界**：Python 在写 `splice_config.json` 前会把显式输入文件（`sources`、`sites`、`marked`）的 **SHA-256 摘要**写进 `input_digests` 并以 `sort_keys=True` 确定性序列化，C++ 将其并入 `h2`。但注意：**磁盘缓存键目前不包含拼接器代码版本号**，多卡汇总仍假定各 rank 共享同一内核镜像与布局，升级 AIKET 代码后建议清理 `~/.cache/aiket/spliced/`；
3. **如何防递归注入地回调 Python 拼接器？**（[aiket_inject.cpp:398](../../aiket/runtime/aiket_inject.cpp#L398)）
   缓存未命中时，C++ `fork()` 出子进程，在 `execvp(python, "-m", "aiket", "_runtime_splice", ...)` **之前立刻调用 `unsetenv("CUDA_INJECTION64_PATH")`**，避免子进程误加载注入库；拼接产物分别通过带 PID 后缀的 `.tmp.<pid>` 文件与 `std::rename()` 写入缓存目录。

---

## 17.3 拦截全家族启动 API 与两套参数约定的透明改写

Standalone 拼接器在 `.cubin` 里给目标内核末尾追加了 1 个 `uint64_t trace_buf` 参数（第 04 章），所以注入器必须在每次启动目标内核的 **`CUPTI_API_ENTER`** 阶段做四件事：

```text
用户调用 cuLaunchKernel / cuLaunchKernelEx / cuLaunchCooperativeKernel / cuGraphAddKernelNode[_v2]
  │
  ▼ [CUPTI_API_ENTER 回调]
  1. is_target_function()（内部独立持 g_mutex）：确认符号及其所属镜像后锁定目标；旧版仅按符号匹配时，每次启动都核对符号名
  2. 获取 g_mutex 并置 thread_local g_in_internal_call = true，进入 ensure_patched_context():
       - 在每个 CUcontext 内按源镜像加载 patched_func，调用 copy_func_attributes() 尽力复制 4 项属性：
         * CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES（防止 >48KB 动态共享内存启动失败）
         * CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
         * CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
         * CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
       - 计算 needed = total_warps * g_slab_bytes，按需 cuMemAlloc / 复用该 context 的 state.trace_buf
       - 记录宿主单调时间（优先 CLOCK_MONOTONIC_RAW，不可用回退 CLOCK_MONOTONIC）与 CLOCK_REALTIME
  3. rewrite_launch_arguments(): 在 thread_local 缓冲里把 trace_buf 追加到参数列表末尾
  4. 发起 cuMemsetD8Async(trace_buf, 0, trace_bytes, hStream) 清零（建图阶段用同步 cuMemsetD8），
     然后就地改写 params->f / params->kernelParams / params->extra
  │
  ▼ 驱动直接发射 patched_func（无需任何 trampoline 包装核）
```

看看 `rewrite_launch_arguments()`（[aiket_inject.cpp:799](../../aiket/runtime/aiket_inject.cpp#L799)）如何同时兼容 CUDA 的**两种底层传参约定**（`kernelParams` 优先；其中 `cuLaunchCooperativeKernel` 只走指针数组路径）：
1. **标准指针数组 `kernelParams`（`void**`，大多数 CUDA Runtime / PyTorch / CUTLASS 使用）**：
   把原 `orig_n` 个参数指针拷入 `thread_local std::vector<void*> g_tl_params`，把 `g_tl_buf_ptr = state->trace_buf` 的地址塞到 `g_tl_params[orig_n]`，直接令 `params->kernelParams = g_tl_params.data()`；
2. **打包字节缓冲 `extra`（`CU_LAUNCH_PARAM_BUFFER_POINTER` + `CU_LAUNCH_PARAM_BUFFER_SIZE`，常见于部分 Driver API / JIT 框架）**：
   扫描 `orig_extra` 键值对找到原缓冲指针与字节长度 `orig_size`；仅当 `cuFuncGetParamInfo(patched_func, orig_n, ...)` 成功且返回大小等于 `sizeof(CUdeviceptr)` 时采用其偏移，否则用元数据 `AIKET_APPENDED_PARAM_OFFSET`，最后才用 8 字节对齐 `(orig_size + 7) & ~7` 推算 `appended_offset`；拷贝原缓冲进 `g_tl_extra_buf`（扩大到 `max(orig_size, appended_offset + 8)` 并零填充对齐间隙），在 `+appended_offset` 处写入 `trace_buf`，再写回 `g_tl_extra_kv`。

> 为什么用 **`thread_local` 变量**（`g_tl_params`、`g_tl_extra_buf` 等）？因为 CUPTI `CUPTI_API_ENTER` 回调返回后，CUDA Driver 会立刻在当前线程读取 `params->kernelParams` / `params->extra`；`thread_local` 保护宿主侧参数暂存不被并发发射线程互相覆写（注意 GPU 侧 `trace_buf` 仍按 `CUcontext` 共享）。而 `g_in_internal_call` 同样是 `thread_local`，用于在注入器内部调用 CUDA Driver API 时让本工具的嵌套回调提前返回（但仍须遵循 CUPTI 回调内调用 CUDA API 的一般约束）。

---

## 17.4 自动回传与多 Rank 落盘（`flush_context_locked`）

内核发射后，注入器订阅了两类同步与销毁事件来触发 `flush_context_locked()`（[aiket_inject.cpp:883](../../aiket/runtime/aiket_inject.cpp#L883)）：
- **显式同步退出时（`CUPTI_API_EXIT`）**：`cuStreamSynchronize[_ptsz]`、`cuCtxSynchronize[_v2]`、`cuEventSynchronize`——当该 `CUcontext` 处于 `dirty` 状态时，记录 `host_sync_monotonic_ns` / `host_sync_realtime_ns` 并调用 `cuMemcpyDtoH` 落盘（注意当前实现不检查原同步 API 返回值或流/事件与目标 launch 的精确绑定关系，默认要求目标 launch 已在同步前完成）；
- **上下文销毁/重置前（`CUPTI_API_ENTER`）**：`cuCtxDestroy[_v2]`、`cuDevicePrimaryCtxRelease[_v2]`、`cuDevicePrimaryCtxReset[_v2]`——若仍有 `dirty` 上下文，尝试执行 `cuCtxSynchronize()` 并回传（针对单 context 进程有效；多 context 场景下建议显式在对应流上同步）。

在多卡分布式任务（如 `torchrun` / `mpirun` / Slurm）下，每个进程按优先级检测 `RANK` → `SLURM_PROCID` → `OMPI_COMM_WORLD_RANK` → `PMI_RANK` → `LOCAL_RANK`（均未设置时记为 `ru`），落盘为 `ranks/trace_r<rank|u>_d<dev>_p<pid>.bin` 与 `ranks/launch_r<rank|u>_d<dev>_p<pid>.json`（同时也会写根目录的 `trace.bin` / `launch.json`；结束后 [profile.py:119-149](../../aiket/profile.py#L119-L149) 会将单 rank 文件移回根目录，或多 rank 场景下用首份完整 rank 硬链重建根目录文件对）。 JSON 中记录的宿主时间戳字段为 `host_launch_monotonic_ns`、`host_sync_monotonic_ns`、`host_launch_realtime_ns` 与 `host_sync_realtime_ns`。

---

## 17.5 动手小实验（纯 CPU 即可运行）

> 运行前提：从仓库根目录执行，Python `>= 3.10`。

用 Python 1:1 复现 `aiket_inject.cpp` 的 `fnv1a_64()` 与 `make_cache_key()`（含 `profile.py` 的 `input_digests` 注入），验证哪怕仅仅改动 1 字节源文件或修改一次 `--capacity`，缓存键都会立刻变化，且对同样输入保持 100% 确定性命中：

```python
import hashlib
import json

def fnv1a_64(data: bytes, seed: int = 14695981039346656037) -> int:
    h = seed
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h

def make_cache_key(cubin: bytes, kernel_name: str, splice_cfg: dict) -> str:
    cubin_digest = hashlib.sha256(cubin).hexdigest()
    cfg_text = json.dumps(splice_cfg, indent=2, sort_keys=True) + "\n"
    config_bytes = ("kernel-identity-v1-bank-check\n" + kernel_name + "\n" + cfg_text).encode()
    h2 = fnv1a_64(config_bytes, seed=0x9E3779B97F4A7C15)
    return f"{cubin_digest}-{h2:016x}"

fake_cubin = b"\x7fELF" + b"\x00" * 60 + b"_Z4demoPf\x00"
src_v1 = b"AIKET_RANGE_START(gemm);\n"
src_v2 = b"AIKET_RANGE_START(gemm_v2);\n"

cfg1 = {"capacity": 128, "overflow_mode": "stop", "input_digests": {"k.cu": hashlib.sha256(src_v1).hexdigest()}}
cfg1_repeat = {"overflow_mode": "stop", "input_digests": {"k.cu": hashlib.sha256(src_v1).hexdigest()}, "capacity": 128}
cfg2_src = {"capacity": 128, "overflow_mode": "stop", "input_digests": {"k.cu": hashlib.sha256(src_v2).hexdigest()}}
cfg3_cap = {"capacity": 256, "overflow_mode": "stop", "input_digests": {"k.cu": hashlib.sha256(src_v1).hexdigest()}}

k1 = make_cache_key(fake_cubin, "_Z4demoPf", cfg1)
k1_rep = make_cache_key(fake_cubin, "_Z4demoPf", cfg1_repeat)
k2 = make_cache_key(fake_cubin, "_Z4demoPf", cfg2_src)
k3 = make_cache_key(fake_cubin, "_Z4demoPf", cfg3_cap)

print(f"base key        : {k1}")
print(f"reordered keys  : {k1_rep} (hit={k1 == k1_rep})")
print(f"source edited   : {k2} (hit={k1 == k2})")
print(f"capacity edited : {k3} (hit={k1 == k3})")
```

预期输出：

```text
base key        : 71bdd283f9f4e66eadbf0f117ac0cb24dbcbeb5178d024727572fde94634c27d-cb69d320c8f7f109
reordered keys  : 71bdd283f9f4e66eadbf0f117ac0cb24dbcbeb5178d024727572fde94634c27d-cb69d320c8f7f109 (hit=True)
source edited   : 71bdd283f9f4e66eadbf0f117ac0cb24dbcbeb5178d024727572fde94634c27d-b1150338800e186d (hit=False)
capacity edited : 71bdd283f9f4e66eadbf0f117ac0cb24dbcbeb5178d024727572fde94634c27d-49b207bd3fc5a14d (hit=False)
```

仔细看三组对比：字典键顺序打乱后因为 `sort_keys=True` 仍然命中同一缓存键；而只要显式记录在 `input_digests` 里的源码摘要或配置容量改动，16 位十六进制后缀随之变化，前面的 cubin SHA-256 保持不变。

---

## 小结与下一章

本章拆透了 AIKET CUPTI 注入器的底层运行机制：源码哈希自编译、按归属捕获模块与防递归自动拼接缓存、两套传参约定（`kernelParams` 与打包 `extra`）的无痛改写，以及同步/销毁兜底回传。

不过在真实生产环境中，很多推理框架并不会只发一次普通的 `cuLaunchKernel`——它们可能用 Triton / DeepGEMM 动态 JIT 生成带哈希后缀的符号名、用 **CUDA Graph** 把几十个内核录成静态图反复回放，或者用 **CuTe DSL** 把 cubin 直接硬编码进 MLIR LLVM IR。下一章 [18 现代 AI 框架实战：Triton / DeepGEMM JIT、CUDA Graph 与 CuTe DSL 适配](18-jit-cuda-graph-and-cute.zh.md) 将逐一攻克这三大硬骨头。
