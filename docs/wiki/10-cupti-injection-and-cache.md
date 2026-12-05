# 10 Swapping Functions and Arguments at the Launch Boundary

> Language: **English** | [中文](10-cupti-injection-and-cache.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Follow a `cuLaunchKernel` call through CUPTI callbacks, both argument-passing conventions, and cache hits, and distinguish the different replacement points used by CuTe and CUDA Graphs.
>
> **Source Code**: [aiket_inject.cpp](../../aiket/runtime/aiket_inject.cpp), [profile.py](../../aiket/profile.py), [cute.py](../../aiket/cute.py), [graph.hpp](../../include/aiket/graph.hpp)

A theater swaps in an annotated score while the same staff handles ticketing, seating, and curtain time. The cleanest handoff point is the moment the conductor picks up the score. In an ordinary CUDA launch, that handoff is right before the driver receives the function handle and its arguments.

## Two Sides of a Launch

"Zero-trampoline" here means rewriting the driver call on the host so the spliced function launches directly. The function body executing on the GPU already contains the probes, with no trampoline stub jumping into the original kernel.

```text
Application: loads U, obtains CUfunction f
             |
             v
cuLaunchKernel(f, grid, block, shared, stream, params, extra)
             |
        CUPTI_API_ENTER
             |
             +-- match target kernel name
             +-- retrieve patched_func in current context
             +-- prepare trace_buf and appended parameter
             |
             v
Driver launches patched_func with the same grid / block / stream
             |
             v
Sync callback -> copy device buffer back to host
```

This path still incurs host callback, module load, device zero-fill, and readback costs. Observing ranges inside a kernel and timing the entire application command measure different sets of work.

## When patched.cubin Already Exists

`run_standalone_profile` reads `kernel`, `warp_slab_bytes`, and `appended_param_ordinal` from the splice report. Python sets `CUDA_INJECTION64_PATH` and AIKET parameters for the target subprocess; CUDA loads the shared library and invokes `InitializeInjection`.

Assuming you have already generated a candidate and its report for the original `mla_decode.cubin`, run the following from the repository root:

```bash
aiket profile --cubin patched.cubin --meta patched.json \
  --out-dir capture_mla -- \
  python3 examples/mla_decode/run.py mla_decode.cubin
```

The first cubin argument belongs to AIKET, while the original cubin after the `--` separator belongs to the example launcher. Passing the patched cubin to the launcher itself would alter the normal loading path you intend to verify.

| Value read from report | How the injector uses it |
| --- | --- |
| `kernel` | Confirms this launch matches the target |
| `appended_param_ordinal` | How many entries already exist in the pointer array |
| `appended_param_offset` | Fallback relative byte offset for packed parameters |
| `warp_slab_bytes` | Computes device memory needed for this launch |

`ensure_patched_context` caches the module, function, device pointer, and capacity keyed by `CUcontext`. On first use it calls `cuModuleLoadData` and `cuModuleGetFunction` with the exact symbol name, then reuses them within the same context.

Function attributes also affect launchability. The injector attempts to copy the dynamic shared memory limit, carveout preference, non-portable cluster size allowance, and cluster scheduling preference. Swapping the function pointer alone is not enough to assume identical launch conditions.

## Computing One Allocation by Hand

On the host, the injector rounds warps per block up, then multiplies by the CTA count and the reported slab byte size. Take a full-warp example with grid `(32,1,1)` and block `(128,1,1)`:

```text
threads_per_cta = 128
warps_per_cta   = (128 + 31) // 32 = 4
total_warps     = 32 * 4 = 128

stop, capacity = 128
slab_bytes      = 32 + 128 * 8 = 1056
trace_bytes     = 128 * 1056 = 135168
```

If the same plan uses `ring` mode with sync points, each slab adds one guard slot, yielding `128 × 1064 = 136192` bytes. The injector reuses an existing allocation whenever its capacity is sufficient and reallocates only when it is too small.

Device-side `INIT` computes the slab index by right-shifting the global linear thread ID by 5, whereas the host rounds up per block. Both formulas agree whenever block size is a multiple of 32. Across multiple blocks whose sizes are not multiples of 32, having enough host-allocated bytes does not guarantee every warp receives an isolated slab. See [standalone.py](../../aiket/standalone.py).

With the MLA example launcher's default arguments, the grid is `(16,1,1)` and the block is `(128,1,1)`. Using the same 128-slot linear record region, `trace_bytes` in `launch.json` should be `16 × 4 × 1056 = 67584`. Each warp passes three range-boundary pairs for 8 rounds plus one trailing point, consuming 49 slots. Compare with [launcher](../../examples/mla_decode/run.py) and [recorded SM120 output](../../GETTING_STARTED.md#standalone-mla-decode-on-sm90-and-sm120).

## kernelParams Is an Array of Pointers to Values

Consider an original function `f(input, output, size)`. Although `input` itself is a device address, the driver receives the address of the host variable holding that device address. The appended parameter follows the exact same level of indirection.

```text
Original kernelParams                   Host variable contents
[0] ----------------------------------> input_device_ptr
[1] ----------------------------------> output_device_ptr
[2] ----------------------------------> size

Rewritten kernelParams
[0] ----------------------------------> same input_device_ptr
[1] ----------------------------------> same output_device_ptr
[2] ----------------------------------> same size
[3] --> &g_tl_buf_ptr ----------------> trace_buf device address value
```

`rewrite_launch_arguments` copies the first three pointers verbatim into thread-local `g_tl_params` and sets the final slot to `&g_tl_buf_ptr`. Placing the device address directly in the final slot would cause the driver to dereference device memory as host parameter storage.

On the normal `cuLaunchKernel` path, once argument rewriting succeeds, the injector queues `cuMemsetD8Async` on the original stream to zero the buffer, then replaces `f`, `kernelParams`, and `extra`. When the callback returns, the original driver call proceeds.

## Packed extra Lays Out Values in One Buffer

An alternative calling convention uses `CU_LAUNCH_PARAM_BUFFER_POINTER` and `CU_LAUNCH_PARAM_BUFFER_SIZE` to pass a contiguous parameter byte buffer. In that case you cannot simply append another entry to a pointer array.

```text
Example: existing parameter buffer is 20 bytes; new parameter starts at offset 24

byte offset     0                     20      24                32
                +---------------------+-------+-----------------+
new buffer      | 20 bytes of orig    | zeros | trace_ptr, 8 B  |
                +---------------------+-------+-----------------+

extra[pointer item] -> new buffer
extra[size item]    -> host variable holding new length 32
```

The injector first queries the candidate function's `orig_n`-th parameter with `cuFuncGetParamInfo` and verifies its size matches `CUdeviceptr`. If unavailable, it falls back to the report's relative parameter offset, and finally to rounding the original buffer size up to an 8-byte boundary.

After copying the original buffer, it writes the device pointer bytes at the resolved offset. An input `extra` array missing its pointer item, size item, or end sentinel causes rewriting to fail. Likewise, if a target function expects parameters but receives neither `kernelParams` nor `extra`, appending cannot proceed.

## When There Is No Standalone U File

Some applications generate cubins only at runtime. Omitting `--cubin` lets `trace` subscribe to module-load events and resolve the exact kernel name on the first matching target launch.

```bash
aiket trace --kernel mla_decode_kernel \
  --source examples/mla_decode/mla_decode.cu --capacity 128 \
  --cache-dir .aiket-cache --out-dir capture_runtime -- \
  python3 examples/mla_decode/run.py mla_decode.cubin
```

This launcher still reads its own original file so you can reproduce the same run as the command above. For a runtime-JIT application, simply put its real launch command after `--`.

```text
Python writes splice_config.json and sets CUDA_MODULE_LOADING=EAGER
             |
MODULE_LOADED -> retain ELF bytes passing initial screening
             |
Target launch -> lock exact name, search saved cubins in reverse order
             |
             +-- cache HIT -> load candidate and report
             |
             +-- cache MISS -> subprocess invokes _runtime_splice
                                 |
                                 +-- resolve sites / line ranges / macros
                                 +-- generate candidate and report, populate cache
```

The resource callback first screens for ELF magic bytes and the target name byte fragment. Candidate selection then searches for the exact name bounded by NUL bytes on both sides. When substring matching is allowed, the first match locks onto the full symbol name and only that name is accepted thereafter—so an overly short hint may lock onto a different kernel specialization.

The internal splice subprocess clears `CUDA_INJECTION64_PATH` before launching Python so the helper never recursively injects into itself. Splicing finishes on the host, and the candidate is then loaded into the target context.

## Two Caches, Two Keying Schemes

| Cached artifact | Default location | Key source |
| --- | --- | --- |
| Injector shared library | `~/.cache/aiket/libaiket_inject_<digest>.so` | First 12 hex characters of the C++ source SHA-256 |
| Runtime-spliced outputs | `~/.cache/aiket/spliced/<key>.cubin` and `<key>.json` | Concatenation of two 64-bit FNV-1a hashes |

`build_injector_library` returns immediately when a library with the matching filename already exists. CUDA/CUPTI headers and libraries and the host C++ compiler are only probed during a build; the filename digest does not include the toolchain version.

The two inputs to `make_cache_key` are worth examining separately.

```text
h1 = FNV-1a(captured cubin bytes)
h2 = FNV-1a(exact kernel name + newline + full text of splice_config.json, using a second seed)
key = hex16(h1) + hex16(h2)
```

Python records digests of explicitly listed input files in `input_digests` and serializes the configuration with sorted keys. Changing `capacity` on the same raw cubin therefore alters the second half. Modifying a source file with the same path also changes the configuration as long as it is passed as an explicit input.

| Example | Which part changes |
| --- | --- |
| Identical cubin, kernel name, and config text | Same key is reused |
| Same-named kernel recompiled to different machine words | First half |
| Changing `stop` to `ring` | Second half |
| Changing Python splicer code while inputs and config text stay identical | Both key inputs can remain unchanged |

A cache hit requires reading back the candidate cubin and extracting slab size and parameter ordinal from its JSON. On a miss, temporary files tagged with the process ID are written and renamed into place. Setting `AIKET_INJECT_DEBUG=1` logs `runtime splice HIT` or `runtime splice MISS`.

## From Synchronization Callbacks Back to Files

Each target context holds one reusable trace buffer. It is zero-filled before an ordinary target launch. When a subsequent synchronization API exits, the callback flushes dirty state via `flush_context_locked`, copying `last_trace_bytes` bytes and writing metadata.

```text
capture_runtime/
  patched.json        layout and sites from splicing
  trace.bin           raw device bytes read back
  launch.json         grid, block, device, host clocks, and launch_count
  summary.json        statistics produced after decoding
```

The root directory may also contain build artifacts such as `patched.cubin` and `splice_config.json`. `launch_count` is a state counter; a single reusable buffer cannot be read as a continuous history across every launch. Likewise, overlapping multi-stream launches cannot be separated into independent per-launch snapshots from one per-context buffer.

When multiple ranks capture traces, the injector separates files by rank, device, and PID, and Python aggregates them. The root `trace.bin` and `launch.json` point to the first complete capture; cross-rank statistics must read all rank files.

## Two Distinct Replacement Points for CUDA Graphs

The injector hooks the driver's `cuGraphAddKernelNode` and its v2 entry point, allowing it to rewrite the function and arguments as nodes are built. During graph replay, the `cuGraphLaunch` callback zeroes the buffer and records host timestamps when tracking state is present.

The repository also provides an explicit C++ interface, `aiket::replace_kernel`. It operates on a top-level `CUgraph` already held by the caller, finds the unique kernel node matching a symbol, and swaps it before instantiation or re-instantiation.

| Property | Explicit interface in `graph.hpp` |
| --- | --- |
| Matching | Exactly one top-level node with the matching name, using unpacked `kernelParams` |
| Parameters | Compares offset, size, and parameter count element-by-element between original and candidate |
| Node update | Sets the candidate function on the same node, reading and verifying stored argument bytes |
| Lifetime | Caller owns the module; any existing graph executable must be re-instantiated |

Because the explicit interface requires an exact parameter-count match, it fits ABI-compatible candidates. Handing it a standalone candidate with an appended trace pointer will trip the parameter-count check. See [graph.cpp](../../examples/flashmla/graph.cpp).

## CuTe Replaces the Embedded Image Before First Launch

`bind_transformed_cute` targets default CUDA-dialect JIT functions, requires `--keep-cubin` so the actual cubin is retained, and must run before the first launch. The implementation locates the LLVM global holding that binary.

```text
Original host IR -> find unique llvm.mlir.global containing the source cubin
                 -> replace binary string and LLVM array length
                 -> verify rewritten module
                 -> re-JIT host IR only, keeping SDK load and launch entry points
```

The selected function must exist in both the SDK and the original ELF, and the original and candidate function-name sets must be identical. Finding zero or more than one matching global raises an error. The returned `device_recompiled` flag is `False`, confirming that no device code was recompiled during this step.

CUPTI injection, the explicit graph interface, and CuTe host JIT each occupy a different replacement point. Determining which candidate actually ran and which launch produced decodable records requires checking function identity, launch metadata, and readback contents together.

## Summary and Next Chapter

Device bytes can now be tied directly back to an actual launch, function, and argument list. The next chapter reconstructs per-warp timelines from that binary capture and explains how single-GPU SM calibration differs from cross-device clock alignment.

[Previous · 09](09-official-iket-backend.md) · [Next · 11](11-clock-calibration-and-pftrace.md)
