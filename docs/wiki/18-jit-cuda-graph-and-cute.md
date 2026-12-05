# 18 Modern AI Framework Integration: Triton / DeepGEMM JIT, CUDA Graphs, and CuTe DSL

> Language: **English** | [中文](18-jit-cuda-graph-and-cute.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand how three modern AI kernel execution models—Triton / DeepGEMM runtime JIT, CUDA Graph capture/replay, and CUTLASS CuTe DSL host-MLIR embedded binaries—load and launch device code, and master the three targeted integration paths AIKET provides (CUPTI auto-splicing, `include/aiket/graph.hpp` graph-node replacement, and `aiket/cute.py` host-only IR replacement).
>
> **Source**: [aiket/runtime/aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp), [include/aiket/graph.hpp](../../include/aiket/graph.hpp), [aiket/cute.py](../../aiket/cute.py)

---

## 18.1 Why Modern AI Frameworks Resist Offline "Compile Cubin Then Swap"

With a standalone `.cu` file, `nvcc -cubin` hands you a static `.cubin` on disk. In modern LLM training and serving stacks (PyTorch / SGLang / vLLM / DeepGEMM / FlashAttention), however, three execution patterns routinely break offline binary tools:

1. **Runtime JIT Frameworks (Triton, DeepGEMM, NVRTC)**: Kernels are compiled on the fly once the first tensor shapes, dtypes, and tile sizes arrive at runtime—often loaded directly from memory via `cuModuleLoadData` with no standalone `.cubin` file on disk and with template-mangled or hash-suffixed symbol names;
2. **CUDA Graph Capture & High-Frequency Replay**: Serving engines capture an entire decode step into a `CUgraph`, instantiate it into a `CUgraphExec`, and replay it via `cuGraphLaunch`—the replay loop never calls `cuLaunchKernel` again, and without resetting `trace_buf` before each replay, events from multiple replays bleed together;
3. **CUTLASS CuTe DSL (MLIR CUDA Dialect)**: Compiled device code is embedded directly inside a host-side MLIR `llvm.mlir.global` byte array and loaded by the SDK's own initialization routine via `cudaLibraryLoadData`—replacing an exported `.cubin` on disk has no effect because the SDK only loads that in-memory LLVM global!

Below, we break down AIKET's dedicated engineering solution for each of these three cases.

---

## 18.2 Triton / DeepGEMM JIT Frameworks: First-Match Symbol Lock + In-Memory Module Capture

When you run `aiket trace --kernel flash_fwd --range ... -- python bench.py` without `--cubin`, [aiket/profile.py](../../aiket/profile.py#L292-L373) enables **`match_substr=True`** (`AIKET_KERNEL_MATCH_SUBSTR=1`) and **`AIKET_AUTO_SPLICE=1`** by default.

Here is how the C++ injector coordinates cleanly with JIT frameworks ([aiket_inject.cpp:433-490](../../aiket/runtime/aiket_inject.cpp#L433-L490) and [L763-L792](../../aiket/runtime/aiket_inject.cpp#L763-L792)):
1. **Capture on Module Load**: Whether Triton calls `cuModuleLoadData` or DeepGEMM loads a cached cubin, the moment the driver fires `CUPTI_CBID_RESOURCE_MODULE_LOADED`, the injector checks for the 4-byte `\x7fELF` header and the target substring inside the image, copying the raw cubin bytes into `g_captured_cubins`;
2. **Lock a Single Symbol on First Launch (`g_locked_kernel`)**: You do not need to paste a 200-character C++ mangled symbol—any unique substring passed to `--kernel` (such as `sm90_fwd_kernel`) suffices. On the first matching `cuLaunchKernel`, `name_matches_target_locked()` locks `g_locked_kernel` to that exact symbol; if a different kernel later also contains the substring, the injector logs a notice and skips it (preventing two kernels with different signatures or argument layouts from sharing one `patched_func`!);
3. **Cross-Run Cache Hits**: The first splice is cached in `~/.cache/aiket/spliced/` under the 128-bit FNV-1a hash of `(cubin_bytes, exact_kernel, splice_config)`. Subsequent runs skip both `nvdisasm` and Python splicing, loading the cached cubin straight into the module.

> **Practical Tip (Triton & CuTe Compiler Flags)**: `--range` / `--mark` requires a line-number table readable by `nvdisasm --print-line-info-inline`. Pass `-lineinfo` to `nvcc`; for Triton, verify that compiled artifacts retain `.debug_line` (controlled via switches such as `TRITON_DEBUG` depending on Triton version); for C++ kernels using source macros, `#include <aiket_markers.cuh>` and compile with `-lineinfo`.

---

## 18.3 Dual-Track CUDA Graph Support: Automatic Interception vs. `include/aiket/graph.hpp`

### Path A: Standalone CUPTI Explicit Graph-Node Interception (Zero Code Changes)

For Standalone mode, [aiket/runtime/aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp#L903-L988) intercepts both explicit graph-node construction and graph replay (note: stream capture flows through ordinary `cuLaunchKernel` callbacks and currently has no dedicated stream-capture detection):
1. **Explicit Node Construction (`cuGraphAddKernelNode` and `cuGraphAddKernelNode_v2`)**:
   - After recognizing target `nodeParams->func` (the v2 branch likewise inspects `nodeParams->func` and does not separately resolve `CUkernel kern`), the injector loads `patched_func`, copies dynamic shared-memory and cluster attributes, allocates `trace_buf`, and zeroes it synchronously with `cuMemsetD8`;
   - Writes the modified `func` and `kernelParams` / `extra` into a `thread_local CUDA_KERNEL_NODE_PARAMS_v1/v2` and redirects `params->nodeParams` to it—recording the node with the appended `trace_buf` parameter directly into the graph;
2. **Replay (`cuGraphLaunch` and `cuGraphLaunch_ptsz`)**:
   - On every `cuGraphLaunch` `CUPTI_API_ENTER`, the injector enqueues **`cuMemsetD8Async(trace_buf, 0, last_trace_bytes, hStream)`** on the launch stream, refreshing `host_launch_mono_ns` / `host_launch_real_ns` and marking `dirty = true`;
   - **Applicability Boundary**: Because the graph node captures the `trace_buf` device pointer by value at node-creation time and `cuGraphLaunch` clears the context's current `trace_buf`, "automatically capturing the last complete replay" applies to **constrained graphs with a single target node, no subsequent buffer growth/reallocation, and serialized replays** (multiple target nodes in one graph or a larger intervening launch that reallocates `trace_buf` both break this assumption).

### Path B: Official IKET / C++ In-Place Graph-Node Replacement ([include/aiket/graph.hpp](../../include/aiket/graph.hpp))

In the official IKET backend (Chapter 16), the transformed `A.cubin` **adds zero extra parameters** (preserving the original kernel ABI exactly). When a C++ host program already holds a stream-captured `CUgraph`, it can simply `#include <aiket/graph.hpp>` and call the header-only helper `aiket::replace_kernel(graph, symbol, cubin_path, module, operation)` before `cuGraphInstantiate`:

1. **Unique Top-Level Node Lookup**: Enumerates `cuGraphGetNodes` and requires **exactly 1** `CU_GRAPH_NODE_TYPE_KERNEL` node matching `symbol` with unpacked `kernelParams != nullptr` (0 or multiple matches return `CUDA_ERROR_INVALID_VALUE`);
2. **Per-Parameter ABI Identity Verification**: Loops over `cuFuncGetParamInfo` to verify that every parameter's `offset` and `size` match identically between old and new functions, confirms the new function has no extra parameters, and deep-copies every argument byte-for-byte;
3. **Function Attribute & Dynamic Shared-Memory Migration**: Copies `NON_PORTABLE_CLUSTER_SIZE_ALLOWED`, `PREFERRED_SHARED_MEMORY_CARVEOUT`, and `MAX_DYNAMIC_SHARED_SIZE_BYTES` (sized to `parameters.sharedMemBytes`);
4. **Node Update & Byte-Level Read-Back Verification**: Calls `cuGraphKernelNodeSetParams` to swap the node function, then immediately calls `cuGraphKernelNodeGetParams` and checks every original parameter buffer with `std::memcmp` (note: read-back verification runs after `SetParams`, and a read-back failure does not automatically roll back the modified node).

> **Caller Lifetime & Hard Preconditions** (see [graph.hpp:10-16](../../include/aiket/graph.hpp#L10-L16)): (1) the current CUDA context must match the graph's context; (2) original captured input, output, and workspace buffers must remain alive; (3) pass an empty `CUmodule&`—once `cuModuleLoad` succeeds (even if a later check fails), the caller owns unloading it and must keep it alive until every dependent `CUgraph` and `CUgraphExec` is destroyed; (4) previously instantiated `CUgraphExec` objects are not updated and must be re-instantiated with `cuGraphInstantiate`.

---

## 18.4 CuTe DSL Integration: How `aiket/cute.py` Replaces an Embedded Cubin via Host-Only JIT

CUTLASS 4's Python **CuTe DSL** (`CudaDialectJitCompiledFunction`) embeds compiled device fatbin/cubin bytes directly into its host-side MLIR module as an `!llvm.array<N x i8>` `llvm.mlir.global`, which host glue code loads via `cudaLibraryLoadData`.

`bind_transformed_cute(compiled, selected_function, replacement)` in [aiket/cute.py](../../aiket/cute.py#L18-L82) enforces these preconditions: `compiled` must be the default `CudaDialectJitCompiledFunction`, not yet loaded (`compiled.jit_module is None`), possess `compiled.ir_module`, have been compiled with `--keep-cubin` so byte-valued `compiled.artifacts.CUBIN` is present, and contain `selected_function` in `compiled.kernel_info`. Once verified, it reuses the SDK's own cache-hit **Host-only JIT seam**, never recompiling device code (`device_recompiled = False`):

```text
compiled (CudaDialectJitCompiledFunction, prior to first launch)
  │
  ├─ 1. Function-set gate: elf_function_names(source) == elf_function_names(replacement), containing selected_function
  ├─ 2. Clones the MLIR module and scans top-level StringAttr llvm.mlir.global ops for exactly 1 global containing the source cubin bytes
  ├─ 3. Replaces that global's value directly with raw cubin replacement and updates global_type to !llvm.array<len(replacement) x i8>
  │      (leveraging cudaLibraryLoadData's native acceptance of both raw cubin and fatbin to avoid synthesizing fatbin headers)
  ├─ 4. Calls rewritten.operation.verify() to validate IR integrity
  └─ 5. Calls owner.compiler_provider.jit(rewritten, ...) to re-JIT host glue only, updating compiled.engine / capi_func / artifacts.CUBIN
```

Subsequent calls to `compiled(...)` then reuse the SDK's lowered host LLVM wrapper, CU attributes, and argument marshaling path while loading AIKET's transformed cubin onto the GPU (note that matching function-name sets does not automatically verify parameter ABI or official collector records—outputs and collected traces still require live GPU validation).

---

## 18.5 Hands-On Lab (CPU Only)

> Prerequisites: Run from the repository root with Python `>= 3.10`.

Use `elf_function_names()` from [aiket/elf.py](../../aiket/elf.py) to simulate `bind_transformed_cute()`'s first-stage ELF function-set gate (checking `.text.<name>` symbol sets only, without parameter ABI verification): compare matching and drifted symbol sets to see how the gate rejects mismatches:

```python
import struct
from aiket.elf import elf_function_names

def make_minimal_cubin(func_names: list[str]) -> bytes:
    # elf_function_names() scans non-empty .text.<name> section names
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

Expected output:

```text
same symbol set : ACCEPT: functions=['cute_gemm_sm90', 'cute_epilogue']
symbol mismatch : REJECT: src=['cute_gemm_sm90', 'cute_epilogue'] vs repl=['cute_gemm_sm90_other']
```

---

## Summary & Next Chapter

Whether dealing with runtime JIT kernels from PyTorch / Triton / DeepGEMM, high-frequency CUDA Graph replay loops, or MLIR-embedded CuTe DSL binaries, we now have every pathway covered to deliver a patched `.cubin` onto the GPU and bring `trace.bin` safely back to the host.

Inside the retrieved `trace.bin`, however, each event only records its local SM's 26-bit truncated cycle counter (`SR_CLOCKLO << 6`)—clocks across SMs are unaligned, and long-running kernels can experience 26-bit / 32-bit counter wraparound or DVFS frequency shifts! The next chapter, [19 Multi-SM Clock Synchronization & 26-Bit / 32-Bit Counter Unwrapping: The Math of `AnchorCalibrator`](19-sm-clock-calibration-and-wrap.md), unpacks how AIKET aligns every local cycle reading onto a unified global nanosecond timeline.
