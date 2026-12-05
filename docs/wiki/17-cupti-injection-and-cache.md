# 17 Zero-Code-Intrusion Interception: The C++ CUPTI Injector, Parameter Appending, and Content-Hashed Auto-Caching

> Language: **English** | [中文](17-cupti-injection-and-cache.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Uncover how `aiket trace` / `aiket profile` intercepts and replaces GPU kernels without changing a single line of user host code—walking through `libaiket_inject.so`'s CUPTI callback pipeline, transparent parameter-appending across both CUDA calling conventions (`kernelParams` and packed `extra`), FNV-1a content-hashed auto-caching with anti-recursion `fork`/`exec`, and multi-rank / multi-GPU trace flushing.
>
> **Source**: [aiket/runtime/aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp), [aiket/profile.py](../../aiket/profile.py)

---

## 17.1 Intercepting GPU Kernels Without Touching User Code: `CUDA_INJECTION64_PATH`

The NVIDIA CUDA Driver exposes a built-in extension hook: whenever the environment variable **`CUDA_INJECTION64_PATH`** points to a shared library at process startup, the CUDA Driver automatically `dlopen`s that library during initialization and invokes its exported `extern "C" int InitializeInjection(void)`.

`build_injector_library()` in [aiket/profile.py](../../aiket/profile.py#L62-L100) builds on this hook for transparent on-demand compilation:
1. Reads the source bytes of [aiket/runtime/aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp) and takes the first **12 hex characters** of its SHA-256 digest;
2. Checks whether `~/.cache/aiket/libaiket_inject_<digest>.so` already exists—reusing it on a hit, or locating `CUDA_HOME` and the CUPTI headers/libraries and invoking the host C++ compiler (`g++` / `c++`) with `-O2 -std=c++17 -shared -fPIC` to build it at that path (the first build requires local CUDA, CUPTI, and a C++ compiler, and concurrent builds write to the same target path);
3. Launches the target subprocess with `CUDA_INJECTION64_PATH` and `AIKET_*` environment variables injected by Python—**requiring zero modifications to the target program and zero recompilation of PyTorch, Triton, or C++ applications**!

---

## 17.2 Two Runtime Modes: Pre-Spliced vs. Runtime Auto-Splicing (`AIKET_AUTO_SPLICE=1`)

`InitializeInjection()` ([aiket_inject.cpp:1028-1144](../../aiket/runtime/aiket_inject.cpp#L1028-L1144)) supports two operating modes:

| Dimension | Pre-Spliced Mode (`aiket profile`) | Runtime Auto-Splice Mode (`aiket trace` without `--cubin`; note: the CLI requires `--marked` to be paired with `--cubin`) |
| :--- | :--- | :--- |
| **Trigger Variables** | `AIKET_PATCHED_CUBIN=/path/to/patched.cubin` | `AIKET_AUTO_SPLICE=1` + `CUDA_MODULE_LOADING=EAGER` |
| **Capture Timing** | Reads the pre-patched cubin bytes at startup | Subscribes to `CUPTI_CBID_RESOURCE_MODULE_LOADED`, capturing module images of length `>= 64` bytes with `\x7fELF` magic containing the target substring into `g_captured_cubins` |
| **Splice Trigger** | Already completed offline | On the target kernel's **first launch**, `ensure_auto_spliced_cubin_locked()` searches captured ELFs in reverse order by symbol name, then queries `~/.cache/aiket/spliced/` by content hash |
| **Cache Key** | None | `make_cache_key(cubin, exact_kernel)` (internally folds in `g_splice_config_text`; two 64-bit FNV-1a hashes concatenated into **32 hex characters**) |

Keep three key engineering details and boundaries of auto-splice mode in mind:
1. **Why Force `CUDA_MODULE_LOADING=EAGER`?** ([profile.py:341-343](../../aiket/profile.py#L341-L343))
   Starting with CUDA 12.2 on Linux (and 12.3 across platforms), CUDA defaults to `LAZY` module loading, deferring module load until kernel launch—which can prevent `MODULE_LOADED` from firing before the first `cuLaunchKernel` enters `CUPTI_API_ENTER`. Forcing `EAGER` materializes modules upfront, though capture still requires the callback image to pass the `>= 64 B`, ELF magic, and target-substring filters;
2. **Cache Invalidation Boundary**: Before writing `splice_config.json`, Python embeds the **SHA-256 digests** of explicit input files (`sources`, `sites`, `marked`) into `input_digests` and serializes deterministically with `sort_keys=True`, which C++ folds into `h2`. Note, however, that **the on-disk cache key does not currently include a splicer code version**, and auto-splicing scans captured ELFs in reverse order by symbol name (same-name kernels across distinct modules or differing kernel layouts across ranks are not supported, and multi-GPU merge likewise assumes all ranks share the same kernel image and layout; clearing `~/.cache/aiket/spliced/` is recommended after upgrading AIKET);
3. **Preventing Recursive Injection When Calling Back into Python** ([aiket_inject.cpp:323-333](../../aiket/runtime/aiket_inject.cpp#L323-L333)):
   On a cache miss, C++ `fork()`s a child process and **immediately calls `unsetenv("CUDA_INJECTION64_PATH")`** before `execvp(python, "-m", "aiket", "_runtime_splice", ...)` so the splicer subprocess never loads the injector library. Spliced artifacts are written into the cache directory via PID-suffixed `.tmp.<pid>` files and `std::rename()`.

---

## 17.3 Intercepting the Launch API Family and Transparently Rewriting Both Calling Conventions

Because the Standalone splicer appends one `uint64_t trace_buf` parameter to the target kernel in the `.cubin` (Chapter 04), the injector performs four steps during **`CUPTI_API_ENTER`** on every launch of the target kernel:

```text
User invokes cuLaunchKernel / cuLaunchKernelEx / cuLaunchCooperativeKernel / cuGraphAddKernelNode[_v2]
  │
  ▼ [CUPTI_API_ENTER callback]
  1. is_target_function() (independently locks g_mutex): locks g_locked_kernel on exact or first substring match, caches CUfunction handle
  2. Acquires g_mutex, sets thread_local g_in_internal_call = true, enters ensure_patched_context():
       - Loads patched_func once per CUcontext; calls copy_func_attributes() on a best-effort basis for 4 attributes:
         * CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES (prevents >48 KB dynamic shared-memory launch failures)
         * CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
         * CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
         * CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
       - Computes needed = total_warps * g_slab_bytes, allocates or reuses that context's state.trace_buf via cuMemAlloc
       - Records host monotonic time (preferring CLOCK_MONOTONIC_RAW, falling back to CLOCK_MONOTONIC) and CLOCK_REALTIME
  3. rewrite_launch_arguments(): appends trace_buf to the parameter list inside thread_local buffers
  4. Zeroes trace_buf via cuMemsetD8Async(trace_buf, 0, trace_bytes, hStream) (synchronous cuMemsetD8 during graph construction),
     then rewrites params->f / params->kernelParams / params->extra in place
  │
  ▼ Driver launches patched_func directly (no wrapper trampoline kernel)
```

Look closely at how `rewrite_launch_arguments()` ([aiket_inject.cpp:594-676](../../aiket/runtime/aiket_inject.cpp#L594-L676)) handles **both CUDA low-level parameter-passing conventions** (`kernelParams` takes precedence; `cuLaunchCooperativeKernel` uses only the pointer-array path):
1. **Standard Pointer Array `kernelParams` (`void**`, used by most CUDA Runtime / PyTorch / CUTLASS launches)**:
   Copies the original `orig_n` parameter pointers into `thread_local std::vector<void*> g_tl_params`, stores the address of `g_tl_buf_ptr = state->trace_buf` at `g_tl_params[orig_n]`, and points `params->kernelParams = g_tl_params.data()`;
2. **Packed Byte Buffer `extra` (`CU_LAUNCH_PARAM_BUFFER_POINTER` + `CU_LAUNCH_PARAM_BUFFER_SIZE`, common in some Driver API / JIT frameworks)**:
   Scans the `orig_extra` key-value list to locate the original buffer pointer and byte size `orig_size`. Determines `appended_offset` by preferring `cuFuncGetParamInfo(patched_func, orig_n, ...)` only if it succeeds and reports size `sizeof(CUdeviceptr)`, falling back to `AIKET_APPENDED_PARAM_OFFSET`, and finally to 8-byte alignment `(orig_size + 7) & ~7`. Copies the original buffer into `g_tl_extra_buf` (growing to `max(orig_size, appended_offset + 8)` with zero-filled alignment padding), writes `trace_buf` at `+appended_offset`, and repopulates `g_tl_extra_kv`.

> Why **`thread_local` buffers** (`g_tl_params`, `g_tl_extra_buf`, etc.)? Immediately after the `CUPTI_API_ENTER` callback returns, the CUDA Driver reads `params->kernelParams` / `params->extra` on the calling thread; `thread_local` storage prevents concurrent launch threads from clobbering one another's host-side argument staging (note that GPU-side `trace_buf` is still shared per `CUcontext`). Likewise, `g_in_internal_call` is `thread_local` so nested callbacks triggered by the injector's own Driver API calls return early (while still remaining subject to the general constraints on invoking CUDA APIs from within CUPTI callbacks).

---

## 17.4 Automatic Device-to-Host Flush and Multi-Rank Output (`flush_context_locked`)

After kernel launch, the injector subscribes to two categories of synchronization and teardown events to trigger `flush_context_locked()` ([aiket_inject.cpp:990-1023](../../aiket/runtime/aiket_inject.cpp#L990-L1023)):
- **On Explicit Synchronization Exit (`CUPTI_API_EXIT`)**: `cuStreamSynchronize[_ptsz]`, `cuCtxSynchronize[_v2]`, `cuEventSynchronize`—whenever the `CUcontext` is marked `dirty`, records `host_sync_monotonic_ns` / `host_sync_realtime_ns` and flushes to disk via `cuMemcpyDtoH` (note that the current implementation does not inspect the return status of the synchronization call or verify exact stream/event binding to the target launch, assuming the target launch has completed before the sync);
- **Before Context Teardown / Reset (`CUPTI_API_ENTER`)**: `cuCtxDestroy[_v2]`, `cuDevicePrimaryCtxRelease[_v2]`, `cuDevicePrimaryCtxReset[_v2]`—if any context remains `dirty`, attempts `cuCtxSynchronize()` and flushes (effective for single-context processes; in multi-context workloads, explicit stream synchronization is recommended).

In distributed multi-GPU jobs (`torchrun` / `mpirun` / Slurm), each process resolves its rank in priority order `RANK` → `SLURM_PROCID` → `OMPI_COMM_WORLD_RANK` → `PMI_RANK` → `LOCAL_RANK` (falling back to `ru` if unset) and writes `ranks/trace_r<rank|u>_d<dev>_p<pid>.bin` alongside `ranks/launch_r<rank|u>_d<dev>_p<pid>.json` (while also writing root-level `trace.bin` / `launch.json`; upon completion, [profile.py:119-149](../../aiket/profile.py#L119-L149) moves a single-rank pair back to the root directory, or hard-links the first complete rank into the root pair in multi-rank runs). The JSON metadata records host timestamps under `host_launch_monotonic_ns`, `host_sync_monotonic_ns`, `host_launch_realtime_ns`, and `host_sync_realtime_ns`.

---

## 17.5 Hands-On Lab (CPU Only)

> Prerequisites: Run from the repository root with Python `>= 3.10`.

Reproduce `aiket_inject.cpp`'s `fnv1a_64()` and `make_cache_key()` 1:1 in Python (including `profile.py`'s `input_digests` injection) to verify that even a 1-byte source edit or a `--capacity` change immediately invalidates the cache key while identical inputs hit deterministically:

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
    h1 = fnv1a_64(cubin)
    cfg_text = json.dumps(splice_cfg, indent=2, sort_keys=True) + "\n"
    h2 = fnv1a_64((kernel_name + "\n" + cfg_text).encode(), seed=0x9E3779B97F4A7C15)
    return f"{h1:016x}{h2:016x}"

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

Expected output:

```text
base key        : 45e83728172750f963c7a7c463d438bf
reordered keys  : 45e83728172750f963c7a7c463d438bf (hit=True)
source edited   : 45e83728172750f98f3b4ec635a45fbb (hit=False)
capacity edited : 45e83728172750f914523528fd1ca3ff (hit=False)
```

Look at all three comparisons: shuffling dictionary keys still hits the exact same cache key thanks to `sort_keys=True`; modifying either a source file digest tracked in `input_digests` or the configured capacity immediately changes the low 64 bits `h2` (while the high 64 bits `h1` remain anchored to the same cubin).

---

## Summary & Next Chapter

This chapter unpacked the internals of AIKET's CUPTI injector: source-hashed on-demand compilation, `EAGER` module capture with recursion-safe auto-splicing cache, seamless rewriting of both calling conventions (`kernelParams` and packed `extra`), and sync/teardown trace flushing.

In production, however, inference and training frameworks rarely issue a lone `cuLaunchKernel`—they JIT-compile hash-suffixed Triton or DeepGEMM symbols on the fly, capture dozens of kernels into **CUDA Graphs** for tight replay loops, or embed cubins inside **CuTe DSL** MLIR LLVM IR. The next chapter, [18 Modern AI Framework Integration: Triton / DeepGEMM JIT, CUDA Graphs, and CuTe DSL](18-jit-cuda-graph-and-cute.md), tackles all three.
