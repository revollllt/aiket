# 17 Zero-Code-Intrusion Interception: The C++ CUPTI Injector, Parameter Appending, and Content-Hashed Auto-Caching

> Language: **English** | [中文](17-cupti-injection-and-cache.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Uncover how `aiket trace` / `aiket profile` intercepts and replaces GPU kernels without changing a single line of user host code—walking through `libaiket_inject.so`'s CUPTI callback pipeline, transparent parameter-appending across both CUDA calling conventions (`kernelParams` and packed `extra`), SHA-256/FNV-1a splice caching with anti-recursion `fork`/`exec`, and multi-rank / multi-GPU trace flushing.
>
> **Source**: [aiket/runtime/aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp), [aiket/profile.py](../../aiket/profile.py)

---

## 17.1 Intercepting GPU Kernels Without Touching User Code: `CUDA_INJECTION64_PATH`

The NVIDIA CUDA Driver exposes a built-in extension hook: whenever the environment variable **`CUDA_INJECTION64_PATH`** points to a shared library at process startup, the CUDA Driver automatically `dlopen`s that library during initialization and invokes its exported `extern "C" int InitializeInjection(void)`.

`build_injector_library()` in [aiket/profile.py](../../aiket/profile.py#L62-L100) builds on this hook for transparent on-demand compilation:
1. Reads [aiket/runtime/aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp) followed by the runtime headers in sorted filename order and takes the first **12 hex characters** of the SHA-256 of their concatenated bytes;
2. Checks whether `~/.cache/aiket/libaiket_inject_<digest>.so` already exists—reusing it on a hit, or locating `CUDA_HOME` and the CUPTI headers/libraries and invoking the host C++ compiler (`g++` / `c++`) with `-O2 -std=c++17 -shared -fPIC` to build it at that path (the first build requires local CUDA, CUPTI, and a C++ compiler, and concurrent builds write to the same target path);
3. Launches the target subprocess with `CUDA_INJECTION64_PATH` and `AIKET_*` environment variables injected by Python—**requiring zero modifications to the target program and zero recompilation of PyTorch, Triton, or C++ applications**!

---

## 17.2 Two Runtime Modes: Pre-Spliced vs. Runtime Auto-Splicing (`AIKET_AUTO_SPLICE=1`)

`InitializeInjection()` ([aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp)) supports two operating modes:

| Dimension | Pre-Spliced Mode (`aiket profile`) | Runtime Auto-Splice Mode (`aiket trace` without `--cubin`; note: the CLI requires `--marked` to be paired with `--cubin`) |
| :--- | :--- | :--- |
| **Trigger Variables** | `AIKET_PATCHED_CUBIN=/path/to/patched.cubin` | `AIKET_AUTO_SPLICE=1` |
| **Capture Timing** | Reads the pre-patched cubin bytes at startup | Subscribes to `CUPTI_CBID_RESOURCE_MODULE_LOADED`, capturing module images for launch-time owner resolution |
| **Splice Trigger** | Already completed offline | On the target kernel's **first launch**, `ensure_auto_spliced_cubin_locked()` receives the resolved module image and queries `~/.cache/aiket/spliced/` by content hash |
| **Cache Key** | None | `<64-hex cubin SHA-256>-<16-hex FNV-1a>`. The suffix covers the version prefix, exact symbol and serialized splice configuration. |

Keep three key engineering details and boundaries of auto-splice mode in mind:
1. **Module loading.** Both profiling modes inherit `CUDA_MODULE_LOADING`. Leaving it unset uses the CUDA default. On CUDA 13.1, a direct CUDART launch with `LAZY` loading lets the injector associate the module image with the launching kernel during function lookup. With explicit `EAGER`, the image can load during primary-context initialization without an identifiable owner. If the injector reports `unresolved owning cubin` in this case, rerun with `CUDA_MODULE_LOADING=LAZY`.
2. **Cache invalidation.** The key includes `sm90-stop-clamp-v9`, the exact symbol and the serialized configuration with explicit file digests in `input_digests`. The prefix prevents reuse of binaries built under older payload rules.
3. **Preventing Recursive Injection When Calling Back into Python** ([aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp)):
   On a cache miss, C++ `fork()`s a child process and **immediately calls `unsetenv("CUDA_INJECTION64_PATH")`** before `execvp(python, "-m", "aiket", "_runtime_splice", ...)` so the splicer subprocess never loads the injector library. Spliced artifacts are written into the cache directory via PID-suffixed `.tmp.<pid>` files and `std::rename()`.

---

## 17.3 Intercepting the Launch API Family and Transparently Rewriting Both Calling Conventions

At `CUPTI_API_ENTER` a direct launch resolves the symbol and image, reuses the parameter layout and refreshes dynamic shared memory, carveout, required cluster dimensions, nonportable cluster permission and scheduling preference. Attribute reproduction failures prevent replacement.

The injector selects a stream buffer, includes the host thread in per-thread default stream identity, clears the buffer and appends its pointer. Only a successful launch exit publishes timing and geometry. Graph executables own separate buffers as described in [Chapter 18](18-jit-cuda-graph-and-cute.md).

Look closely at how `rewrite_launch_arguments()` ([aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp)) handles **both CUDA low-level parameter-passing conventions** (`kernelParams` takes precedence; `cuLaunchCooperativeKernel` uses only the pointer-array path):
1. **Standard Pointer Array `kernelParams` (`void**`, used by most CUDA Runtime / PyTorch / CUTLASS launches)**:
   Copies the original `orig_n` parameter pointers into `thread_local std::vector<void*> g_tl_params`, stores the address of `g_tl_buf_ptr = trace_buf` at `g_tl_params[orig_n]`, and points `params->kernelParams = g_tl_params.data()`;
2. **Packed Byte Buffer `extra` (`CU_LAUNCH_PARAM_BUFFER_POINTER` + `CU_LAUNCH_PARAM_BUFFER_SIZE`, common in some Driver API / JIT frameworks)**:
   Scans the `orig_extra` key-value list to locate the original buffer pointer and byte size `orig_size`. Determines `appended_offset` by preferring `cuFuncGetParamInfo(patched_func, orig_n, ...)` only if it succeeds and reports size `sizeof(CUdeviceptr)`, falling back to `AIKET_APPENDED_PARAM_OFFSET`, and finally to 8-byte alignment `(orig_size + 7) & ~7`. Copies the original buffer into `g_tl_extra_buf` (growing to `max(orig_size, appended_offset + 8)` with zero-filled alignment padding), writes `trace_buf` at `+appended_offset`, and repopulates `g_tl_extra_kv`.

> Why **`thread_local` buffers** (`g_tl_params`, `g_tl_extra_buf`, etc.)? Immediately after the `CUPTI_API_ENTER` callback returns, the CUDA Driver reads `params->kernelParams` / `params->extra` on the calling thread; `thread_local` storage prevents concurrent launch threads from clobbering one another's host-side argument staging. Likewise, `g_in_internal_call` is `thread_local` so nested callbacks triggered by the injector's own Driver API calls return early (while still remaining subject to the general constraints on invoking CUDA APIs from within CUPTI callbacks).

---

## 17.4 Automatic Device-to-Host Flush and Multi-Rank Output (`flush_context_locked`)

Successful stream and event synchronization callbacks check that the selected stream is ready. Context destruction uses the context argument. Primary release and reset use the device's primary context. The injector publishes launch metadata after writing the trace and keeps the capture dirty on write or rename failure.

In distributed multi-GPU jobs (`torchrun` / `mpirun` / Slurm), each process resolves its rank in priority order `RANK` → `SLURM_PROCID` → `OMPI_COMM_WORLD_RANK` → `PMI_RANK` → `LOCAL_RANK` (falling back to `ru` if unset) and writes `ranks/trace_r<rank|u>_d<dev>_p<pid>.bin` alongside `ranks/launch_r<rank|u>_d<dev>_p<pid>.json` (while also writing root-level `trace.bin` / `launch.json`; upon completion, [collect_and_write_outputs](../../aiket/__main__.py) moves a single-rank pair back to the root directory, or hard-links the first complete rank into the root pair in multi-rank runs). The JSON metadata records host timestamps under `host_launch_monotonic_ns`, `host_sync_monotonic_ns`, `host_launch_realtime_ns`, and `host_sync_realtime_ns`.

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
    cubin_digest = hashlib.sha256(cubin).hexdigest()
    cfg_text = json.dumps(splice_cfg, indent=2, sort_keys=True) + "\n"
    config_bytes = ("sm90-stop-clamp-v9\n" + kernel_name + "\n" + cfg_text).encode()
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

Expected output:

```text
base key        : 71bdd283f9f4e66eadbf0f117ac0cb24dbcbeb5178d024727572fde94634c27d-f8081a34bfe5cba7
reordered keys  : 71bdd283f9f4e66eadbf0f117ac0cb24dbcbeb5178d024727572fde94634c27d-f8081a34bfe5cba7 (hit=True)
source edited   : 71bdd283f9f4e66eadbf0f117ac0cb24dbcbeb5178d024727572fde94634c27d-dfdfc256822777f3 (hit=False)
capacity edited : 71bdd283f9f4e66eadbf0f117ac0cb24dbcbeb5178d024727572fde94634c27d-6e86b833bb38b337 (hit=False)
```

Look at all three comparisons: shuffling dictionary keys still hits the exact same cache key thanks to `sort_keys=True`; modifying either a source file digest tracked in `input_digests` or the configured capacity immediately changes the 16-hex suffix while the cubin SHA-256 stays the same.

---

## Summary & Next Chapter

This chapter unpacked the internals of AIKET's CUPTI injector: source-hashed on-demand compilation, owner-resolved module capture with recursion-safe auto-splicing cache, seamless rewriting of both calling conventions (`kernelParams` and packed `extra`), and sync/teardown trace flushing.

In production, however, inference and training frameworks rarely issue a lone `cuLaunchKernel`—they JIT-compile hash-suffixed Triton or DeepGEMM symbols on the fly, capture dozens of kernels into **CUDA Graphs** for tight replay loops, or embed cubins inside **CuTe DSL** MLIR LLVM IR. The next chapter, [18 Modern AI Framework Integration: Triton / DeepGEMM JIT, CUDA Graphs, and CuTe DSL](18-jit-cuda-graph-and-cute.md), tackles all three.
