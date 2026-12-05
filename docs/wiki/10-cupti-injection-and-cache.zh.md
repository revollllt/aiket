# 10 在 launch 边界替换函数与参数

> 语言：**中文** | [English](10-cupti-injection-and-cache.md) | [目录首页](README.zh.md)
>
> **本章目标**：沿一次 cuLaunchKernel 跟踪 CUPTI 回调、两种传参方式和缓存命中，并识别 CuTe 与 CUDA Graph 的不同替换位置。
>
> **对应源码**：[aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp)、[profile.py](../../aiket/profile.py)、[cute.py](../../aiket/cute.py)、[graph.hpp](../../include/aiket/graph.hpp)

剧院换了一份带提示的乐谱，售票、入场和开演时间仍由原班人马负责。最省事的交接点是指挥拿谱的一刻。在普通 CUDA launch 中，这个交接点就是 driver 即将收到函数句柄与参数的时候。

## 一次启动的两侧

所谓「零 trampoline」，这里指在 host 端改写这次 driver 调用，直接启动拼接后的函数。GPU 执行的函数体里已经放好探针，无须先进入一段跳板再跳回原内核。

```text
应用：加载 U，拿到 CUfunction f
             |
             v
cuLaunchKernel(f, grid, block, shared, stream, params, extra)
             |
        CUPTI_API_ENTER
             |
             +-- 识别目标名称
             +-- 在当前 context 取得 patched_func
             +-- 准备 trace_buf 和追加参数
             |
             v
driver 启动 patched_func，使用本次 grid / block / stream
             |
             v
同步回调 -> 把设备缓冲区复制到 host
```

这条路径仍有 host 回调、模块加载、设备清零与回读等成本。观察 kernel 内部范围和测量整条应用命令用时，包含的工作不同。

## 已有 patched.cubin 时

`run_standalone_profile` 读拼接报告里的 `kernel`、`warp_slab_bytes`、`appended_param_ordinal`。Python 为目标子进程设置 `CUDA_INJECTION64_PATH` 和 AIKET 参数，CUDA 加载共享库并调用 `InitializeInjection`。

假设已经为原始 `mla_decode.cubin` 生成了候选及配套报告，在仓库根目录执行以下命令。

```bash
aiket profile --cubin patched.cubin --meta patched.json \
  --out-dir capture_mla -- \
  python3 examples/mla_decode/run.py mla_decode.cubin
```

前一个 cubin 参数给 AIKET，命令分隔符 `--` 后的原始 cubin 参数给示例启动器。若两个文件都传给启动器，就改变了要验证的正常加载路径。

| 从报告取出的值 | 注入端怎样使用 |
| --- | --- |
| `kernel` | 确认本次 launch 是目标 |
| `appended_param_ordinal` | 指针数组中已有多少项 |
| `appended_param_offset` | packed 参数的相对字节偏移备选值 |
| `warp_slab_bytes` | 计算本次 launch 所需设备内存 |

`ensure_patched_context` 按 `CUcontext` 保存模块、函数、设备指针和容量。首次使用时调用 `cuModuleLoadData`，再用准确的名字调用 `cuModuleGetFunction`。后续在同一 context 中可复用。

函数属性也会影响启动。注入器尝试复制动态共享内存上限、carveout 偏好、非便携 cluster 大小许可及 cluster 调度偏好。不能只把同名函数指针换掉就假定启动条件相同。

## 手算一次分配

host 端用每块的 warp 数向上取整，乘上 CTA 数与报告所给的 slab 字节数。取一个完整 warp 的例子，grid 为 `(32,1,1)`，block 为 `(128,1,1)`。

```text
threads_per_cta = 128
warps_per_cta   = (128 + 31) // 32 = 4
total_warps     = 32 * 4 = 128

stop，capacity = 128
slab_bytes      = 32 + 128 * 8 = 1056
trace_bytes     = 128 * 1056 = 135168
```

如果同一计划用 ring 且含同步点，每个 slab 增加一个保护槽，结果为 `128 × 1064 = 136192` 字节。注入器复用容量足够的分配，只有容量不够时才重新分配。

设备侧 INIT 按全局线性线程号右移 5 计算 slab 编号，host 则逐块向上取整。两式在块大小为 32 的整数倍时一致。跨多个非整 warp 的块时，不能据 host 分配了足够空间就断言每个 warp 得到独立 slab。见 [standalone.py](../../aiket/standalone.py)。

换用 MLA 示例启动器的默认参数，实际 grid 为 `(16,1,1)`，block 为 `(128,1,1)`。同样使用容量 128 的线性记录区时，`launch.json` 中的 `trace_bytes` 应为 `16 × 4 × 1056 = 67584`。每个 warp 经过三对范围边界各 8 轮，末尾另有一个点，预期用掉 49 个槽。可以对照[启动器](../../examples/mla_decode/run.py)和[已记录的 SM120 输出](../../GETTING_STARTED.md#standalone-mla-decode-on-sm90-and-sm120)。

## kernelParams 是「指向值的指针」数组

以原函数 `f(input, output, size)` 为例。`input` 本身是设备地址，但 driver 收到的是存放这个设备地址的 host 变量的地址。新参数也遵循同一层间接寻址。

```text
原 kernelParams                         host 变量内容
[0] ----------------------------------> input_device_ptr
[1] ----------------------------------> output_device_ptr
[2] ----------------------------------> size

改写后的 kernelParams
[0] ----------------------------------> 同一个 input_device_ptr
[1] ----------------------------------> 同一个 output_device_ptr
[2] ----------------------------------> 同一个 size
[3] --> &g_tl_buf_ptr ----------------> trace_buf 设备地址值
```

`rewrite_launch_arguments` 把前三项原样复制到线程局部的 `g_tl_params`，末项设为 `&g_tl_buf_ptr`。若末项直接放设备地址，driver 就会把那块设备内存当成 host 端的参数存储。

普通 `cuLaunchKernel` 路径在改写成功后，先在原 stream 上提交 `cuMemsetD8Async` 清零，再替换 `f`、`kernelParams` 与 `extra`。从回调返回，原来的 driver 调用继续。

## packed extra 把值排在一段内存里

另一种调用用 `CU_LAUNCH_PARAM_BUFFER_POINTER` 和 `CU_LAUNCH_PARAM_BUFFER_SIZE` 指出整个参数字节区。此时不能简单地给指针数组多加一项。

```text
例：已有参数区长 20 字节，新参数位于偏移 24

byte offset     0                     20      24                32
                +---------------------+-------+-----------------+
new buffer      | 原始参数的 20 字节   |  补零 | trace_ptr，8 B  |
                +---------------------+-------+-----------------+

extra[指针项] -> new buffer
extra[大小项] -> 保存新长度 32 的 host 变量
```

注入端优先用 `cuFuncGetParamInfo` 查询候选函数第 `orig_n` 个参数，要求返回的大小与 `CUdeviceptr` 一致。其次使用报告的相对参数偏移，最后才按原参数长度向上对齐到 8 字节。

复制原缓冲区后，再把设备指针的字节写入相应偏移。输入 `extra` 缺少指针项、大小项或结束符等情况会使重写失败。带参数的目标函数既没有 `kernelParams` 也没有 `extra` 时，同样无法完成追加。

## 没有独立 U 文件时

一些应用在运行时才产生 cubin。省略 `--cubin` 时可以让 `trace` 订阅模块加载事件，再从首次命中的目标启动找到准确的内核名。

```bash
aiket trace --kernel mla_decode_kernel \
  --source examples/mla_decode/mla_decode.cu --capacity 128 \
  --cache-dir .aiket-cache --out-dir capture_runtime -- \
  python3 examples/mla_decode/run.py mla_decode.cubin
```

这里的 launcher 仍有自己的原文件，便于与上一条命令复现相同操作。使用运行时 JIT 的应用只需在 `--` 后换成实际启动命令。

```text
Python 写 splice_config.json，指定 CUDA_MODULE_LOADING=EAGER
             |
MODULE_LOADED -> 保存符合初筛条件的 ELF 字节
             |
目标 launch  -> 锁定精确名称，在已保存的 cubin 中逆序查找
             |
             +-- 命中缓存 -> 加载候选与报告
             |
             +-- 缺失 -> 子进程调用 _runtime_splice
                           |
                           +-- 解析 sites / 行范围 / 宏
                           +-- 生成候选与报告，再放入缓存
```

资源回调先检查 ELF 魔数与目标名字节片段。选择候选时进一步查找前后都有零字节的精确名字。允许子串匹配时，第一次匹配会锁定实名，随后只接受同一名称。因此过短的提示可能锁定另一个特化内核。

内部拼接子进程清除 `CUDA_INJECTION64_PATH` 后执行 Python，避免在 helper 中递归注入。拼接在 host 上完成，候选随后加载到对应 context。

## 两种缓存有不同的键

| 缓存对象 | 默认位置 | 键的来源 |
| --- | --- | --- |
| 注入共享库 | `~/.cache/aiket/libaiket_inject_<digest>.so` | C++ 源码 SHA-256 的前 12 个十六进制字符 |
| 运行时拼接产物 | `~/.cache/aiket/spliced/<key>.cubin` 与 `<key>.json` | 两段 64 位 FNV-1a 结果拼接 |

`build_injector_library` 遇到已有同名库会直接返回。构建时才查找 CUDA、CUPTI 头文件与库，以及 host C++ 编译器。这个文件名的摘要没有覆盖工具链版本。

`make_cache_key` 的两段输入值得分开看。

```text
h1 = FNV-1a(实际捕获的 cubin 字节)
h2 = FNV-1a(准确内核名 + 换行 + splice_config.json 的全文，使用另一初值)
key = hex16(h1) + hex16(h2)
```

Python 将显式列出的输入文件摘要放入 `input_digests`，并对配置键排序后序列化。因此相同原始 cubin 改 `capacity`，会改变第二段。同名源码文件内容变了，只要它作为显式输入传入，也会改变配置。

| 举例 | 哪部分会变 |
| --- | --- |
| 完全相同的 cubin、名字、配置文本 | 可复用同一键 |
| 同名内核重新编译出不同机器字 | 第一段 |
| `stop` 改 `ring` | 第二段 |
| 更换 Python 拼接实现、输入与配置文本保持相同 | 键的两个输入均可相同 |

命中需要能读回候选，并能从 JSON 取得 slab 大小和参数序号。缺失时使用进程号区分临时文件，再分别重命名两个产物。开启 `AIKET_INJECT_DEBUG=1` 时可看到 `runtime splice HIT` 或 `runtime splice MISS`。

## 从同步回调回到文件

目标 context 使用一块可复用 trace buffer。普通目标 launch 开始前会清零。后续同步的 API 退出回调对 dirty 状态进行回读，`flush_context_locked` 复制 `last_trace_bytes` 字节并写元数据。

```text
capture_runtime/
  patched.json        拼接时的布局和站点
  trace.bin           回读的设备字节
  launch.json         grid、block、设备、host 时钟和 launch_count
  summary.json        解码后得到的统计
```

根目录还可能有 `patched.cubin`、`splice_config.json` 等构建产物。`launch_count` 是状态计数，不能把同一缓冲区解释成每次启动都有一份连续历史。对多 stream 的重叠启动，同样不能从一个 context 缓冲区推断出独立的逐启动快照。

有多份 rank 捕获时，注入器以 rank、设备和 PID 区分文件，Python 汇总这些捕获。根目录的 `trace.bin` 和 `launch.json` 指向第一份完整捕获，跨 rank 统计需要读取全部 rank 文件。

## CUDA Graph 有两个不同的替换位置

注入库处理 driver 的 `cuGraphAddKernelNode` 及其 v2 入口，可以在构建节点时改写函数与实参。图 replay 的 `cuGraphLaunch` 回调在已具备跟踪状态时清零并记录 host 时间。

仓库还提供显式 C++ 接口 `aiket::replace_kernel`。它处理调用方已经拿到的顶层 `CUgraph`，按符号找唯一内核节点，在实例化或重新实例化前替换。

| 属性 | `graph.hpp` 的显式接口 |
| --- | --- |
| 匹配 | 恰好一个顶层同名节点，且要有展开的 `kernelParams` |
| 参数 | 逐项对比原函数与候选的偏移、大小和参数数量 |
| 节点 | 在同一个节点上设置函数，读取并核对保存的实参字节 |
| 生命周期 | 模块由调用者持有，已有 graph executable 需要重新实例化 |

显式接口要求参数个数完全相同。因而可用于 ABI 一致的候选。直接拿追加了 trace 指针的 standalone 候选交给它，会触发参数数目检查。例子见 [graph.cpp](../../examples/flashmla/graph.cpp)。

## CuTe 在首次启动前替换内嵌映像

`bind_transformed_cute` 面向默认 CUDA dialect 的 JIT 函数，需要用 `--keep-cubin` 保留实际 cubin，并在第一次 launch 之前执行。实现查找保存该二进制的 LLVM global。

```text
原 host IR -> 找到唯一包含 source cubin 的 llvm.mlir.global
           -> 替换二进制字符串及 LLVM 数组长度
           -> 验证改写后的模块
           -> 只重新 JIT host IR，沿用 SDK 的加载与启动入口
```

选定函数必须出现在 SDK 和原 ELF 中，原始与候选的函数名集合必须相等。若有零个或多个匹配 global，接口报错。返回的 `device_recompiled` 为 `False`，表明这一步没有重新编译设备代码。

CUPTI、显式 graph 接口与 CuTe host JIT 分别持有不同的替换机会。实际启用了哪个候选，以及哪一次 launch 产生了可解码记录，要结合函数身份、启动元数据和回读内容判断。

## 小结与下一章

现在可以把设备端的字节与实际 launch、函数和参数对应起来。下一章从这份二进制捕获恢复每个 warp 的时间线，并解释同一 GPU 的 SM 校准与跨设备对时的区别。

[上一章 · 09](09-official-iket-backend.zh.md) · [下一章 · 11](11-clock-calibration-and-pftrace.zh.md)
