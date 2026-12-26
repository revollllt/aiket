# 7. Binary Patching and Runtime Injection

## 7.1. Control-Flow, Liveness, and Explicit Refusal

Before splicing a single instruction into a compiled CUBIN, AIKET constructs a deterministic analysis of the target kernel's machine code:

- **Control-flow graph (CFG)**: Decodes direct branches, conditional branches, convergence targets, fallthrough edges, and exit instructions across SM90 and SM120 instruction sets.
- **Basic block and dominator analysis**: Identifies straight-line single-entry/single-exit regions, loop nests, and post-`TRY_ALLOC` role dominator regions for warpgroup-specialized kernels.
- **Register liveness and native life-range integration**: Computes per-PC live GPR, UR, predicate, and UP sets. When static decoding encounters an unsupported instruction form, AIKET invokes `nvdisasm --print-life-ranges` automatically (or on explicit `--native-effects`). A malformed life table stops analysis immediately.
- **Hazard and deferred-barrier tracking**: Records scoreboard dependencies, WGMMA group waits, and reachable CTA barriers in `patched.json` under `sass.encoding` v1 and `probe_barriers` v1. Potential deferred barrier interactions emit a fidelity caution without silently altering synchronization semantics.

Whenever a site placement, branch relocation, or register transfer cannot be proven safe—for example, unsupported `LEPC`/indirect jump tables or ambiguous convergence targets—the splicer refuses explicitly with the exact PC and reason.

## 7.2. Probe Schedules: `immediate`, `sink`, and `packed`

AIKET exposes three SM90 writeback schedules via `--probe-schedule`:

- `immediate` (default): Samples `CS2R SR_CLOCKLO` and immediately stores the 8-byte record to the warp slab at the probe PC. Simple, minimal GPR footprint, works across all basic block shapes.
- `sink` (Store Sinking): Keeps only timestamp sampling (`CS2R`) at the probe PC and sinks the `STG` store downstream inside the same straight-line basic block (no branch splits, no side-entry edges) to reduce back-to-back LSU/store contention while hiding `ELECT` latency. Falls back cleanly per site to `immediate` when no safe sink target or dead temporary GPR exists.
- `packed`: Deduplicates shared adjacent boundaries and compacts isolated SM90 `WARPGROUP.DEPBAR.LE` wait pairs into uniform 8-byte `STG.E.64` slots. Useful when adding dense targeted ranges via Multi-Pass Refinement.

All relocated PCs, inserted instructions, sample PCs, and store PCs are stored in `patched.json` under `probe_layout` v1 so interactive tools and `aiket inspect` can verify every probe boundary directly against the original SASS.

## 7.3. Runtime Injection via CUPTI

When `--cubin` is omitted, `aiket trace` runs transparently against JIT and compiled workloads using `libaiket_inject.so` loaded via `CUDA_INJECTION64_PATH`:

1. **Multi-kernel overview mode (`AIKET_OVERVIEW_ONLY=1`)**: Subscribes to CUPTI Activity records (`CONCURRENT_KERNEL` with `KERNEL` fallback), performs zero CUBIN patching and zero kernel replay, and flushes `overview.json` (plus per-rank files under `ranks/`) on both context destruction and process exit.
2. **PC Sampling mode (`AIKET_PCSAMP_ONLY=1`)**: Uses native `cuptiPCSampling*` APIs for a single uninstrumented pass (`pcsamp.json`). Supports `KERNEL_SERIALIZED` and `CONTINUOUS` collection modes.
3. **Runtime auto-splice mode (`AIKET_AUTO_SPLICE=1`)**: Intercepts module loads via `CUPTI_CBID_RESOURCE_MODULE_LOADED`, computes content SHA-256 keys, invokes `python -m aiket _runtime_splice` on cache miss, caches patched CUBINs under `~/.cache/aiket/spliced` (or `--cache-dir`), and swaps the launch target transparently.
4. **Pre-spliced mode (`AIKET_PATCHED_CUBIN`)**: Loads an offline-spliced CUBIN produced by `aiket splice` or `aiket trace --cubin`.

The injector supports both `kernelParams` (`void**`) and packed `extra` (`CU_LAUNCH_PARAM_BUFFER_POINTER`) argument conventions across direct launches (`cuLaunchKernel`, `cuLaunchCooperativeKernel`, `cuLaunchKernelEx`, including `_ptsz` variants) and single-target host-launched CUDA Graphs.

## 7.4. Multi-Rank and Framework Integration

- **Multi-GPU / multi-process runs**: Rank detection writes per-rank captures into `ranks/trace_r<rank>_d<dev>_p<pid>.bin`, `ranks/launch_*.json`, `ranks/pm_*.json`, `ranks/pcsamp_*.json`, and `ranks/overview_*.json`. Only rank 0 (or unranked single-process runs) publishes the shared root files.
- **Warmup skipping (`--skip-launches N`)**: Skips capturing and sampling the first `N` target launches while allowing one-time splicing, module loading, and CUPTI initialization to finish during warmup—preventing launch skew on synchronized 4x/8x GPU NVLink persistent kernels.
- **JIT frameworks**: Works directly with Triton, CuTe DSL, CUTLASS, FlashAttention, FlashMLA, FlashKDA, and PyTorch extensions without modifying framework source code.
- **Toolkit library matching**: Automatically prepends the build-time CUDA toolkit `libcupti.so` to `LD_PRELOAD` on Linux so bundled older PyTorch CUPTI libraries cannot shadow required APIs.
