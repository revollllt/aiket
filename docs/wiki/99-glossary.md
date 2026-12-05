# 99 GPU Low-Level & AIKET Glossary

> Language: **English** | [中文](99-glossary.zh.md) | [Handbook Home](README.md)
>
> **Purpose**: Quick topic-grouped reference for GPU hardware, SASS assembly, CUDA toolchain, and tracing terms used throughout this handbook and AIKET's codebase—each with a plain-language analogy, a precise definition, and chapter links.

---

## 1. GPU Execution Hierarchy & Hardware Units

| Term | Plain-Language Analogy | Precise Definition | Chapters |
| :--- | :--- | :--- | :---: |
| **SM** (Streaming Multiprocessor) | One independent "kitchen" inside the GPU | Fundamental compute core on an NVIDIA GPU (132 SMs on H100, 156 SMs on RTX PRO 6000D), with private register file, shared memory, schedulers, and local cycle clock | [01](01-intro.md) |
| **CTA** (Cooperative Thread Array) | One full "order" assigned to a kitchen | CUDA Thread Block; threads within one CTA share SMEM and synchronize with `__syncthreads()` | [01](01-intro.md) |
| **Warp** | A lockstep 32-person "crew" | Smallest hardware scheduling unit on NVIDIA GPUs, consisting of 32 threads (Lanes `0..31`) executing the same SASS instruction in lockstep | [01](01-intro.md) |
| **Warpgroup (WG)** | A 128-thread "team" of 4 warps | Four consecutive warps (128 threads) introduced on Hopper (SM90); the minimum granularity for async WGMMA instructions and `USETMAXREG` register quotas | [01](01-intro.md), [07](07-hazards-roles-and-zero-gpr.md) |
| **Cluster** | A "row of linked kitchens" | Hopper+ Thread Block Cluster (e.g., FlashMLA Sparse's `2×1` Cluster) allowing peer CTAs to exchange data directly through Distributed Shared Memory (DSMEM) | [13](13-reading-production-traces.md) |
| **TMA** (Tensor Memory Accelerator) | A dedicated "conveyor belt" for multidimensional tiles | Hopper+ hardware async bulk tensor copy engine (SASS `UTMALDG` / `UTMASTG`); issued by one elected thread to move multidimensional blocks between HBM and SMEM | [01](01-intro.md), [13](13-reading-production-traces.md) |
| **WGMMA / HGMMA / QGMMA** | High-heat asynchronous matrix wok | Hopper warpgroup-level async Tensor Core matrix multiply-accumulate instructions (FP16/BF16 `HGMMA`, FP8 `QGMMA`); run asynchronously alongside scalar code until awaited via `WARPGROUP.DEPBAR.LE` | [07](07-hazards-roles-and-zero-gpr.md), [13](13-reading-production-traces.md) |

---

## 2. Registers, ISA & Binary Formats

| Term | Plain-Language Analogy | Precise Definition | Chapters |
| :--- | :--- | :--- | :---: |
| **SASS** | Native machine assembly the GPU actually runs | NVIDIA's hardware instruction set architecture (distinct from virtual PTX); 128-bit (16-byte) instructions including OPEX control words on SM90/SM120 | [06](06-sass-cfg-and-liveness.md), [08](08-standalone-splicing.md) |
| **Cubin** | Compiled GPU ELF executable | CUDA Binary (ELF container) produced by `nvcc` or Triton JIT holding `.text.<kernel>`, `.nv.info` attributes, constant banks, and `-lineinfo` sections | [04](04-cubin-and-lineinfo.md) |
| **GPR (`R0..R254`, `RZ`)** | Each thread's private "workbench" | 32-bit per-thread General-Purpose Register (`RZ` is hardwired zero). Hardware limit is 255/thread; exceeding budgets causes slow Local Memory spills | [06](06-sass-cfg-and-liveness.md), [07](07-hazards-roles-and-zero-gpr.md) |
| **UR / UGPR (`UR0..UR62` / `UR254`, `URZ`)** | Shared "whiteboard" for all 32 threads in a warp | 32-bit per-warp Uniform scalar register. SM90 supports `UR0..UR62` (`URZ = 63`); SM120 expands to `UR0..UR254` (`URZ = 255`) | [08](08-standalone-splicing.md), [12](12-sm90-vs-sm120-and-extending.md) |
| **Predicate (`P0..P6`, `PT` / `UP0..UP6`, `UPT`)** | Boolean on/off guard on an instruction | Per-thread or uniform predicate register guarding predicated execution (e.g., `@P0 STG.E`); `PT`/`UPT` are always true | [06](06-sass-cfg-and-liveness.md), [07](07-hazards-roles-and-zero-gpr.md) |
| **`USETMAXREG`** | Teams lending/borrowing workbenches dynamically | Hopper dynamic register reallocation instruction (PTX `setmaxnreg`): producers release GPRs with `DEALLOC`, consumers expand quotas (e.g., to 232/240) with `TRY_ALLOC` | [07](07-hazards-roles-and-zero-gpr.md) |
| **Scoreboard (`SB0..SB5`)** | Restaurant order-pickup buzzers | Six hardware dependency barriers encoded in SASS control words: `write_barrier` signals write completion, `read_barrier` signals operand consumption, and `wait_mask` stalls consumers until cleared | [07](07-hazards-roles-and-zero-gpr.md), [12](12-sm90-vs-sm120-and-extending.md) |
| **`BSSY` / `BSYNC` / `BREAK`** | Rally points after a fork in the road | Explicit thread-divergence reconvergence stack instructions on modern NVIDIA GPUs; AIKET's CFG analysis tracks their pairing and reuse | [06](06-sass-cfg-and-liveness.md) |
| **`BRX`** | Jump-table branch (`switch-case` in SASS) | Indirect branch reading target offsets from `.nv.constant2`; AIKET resolves legal targets via `EIATTR 0x34` and relocates jump-table words | [06](06-sass-cfg-and-liveness.md), [08](08-standalone-splicing.md) |
| **`EIATTR`** | The binary "spec sheet" inside `.nv.info` | ELF Info Attributes recording parameter layout (`KPARAM_INFO` / `KPARAM_INFO_V2`), indirect branch targets (`0x34`), required block dimensions (`0x10`), etc. | [04](04-cubin-and-lineinfo.md) |
| **`-lineinfo`** | Index mapping machine code back to source lines | `nvcc` flag (enabled by default in Triton) embedding lightweight source-line tables without disabling `-O3`, read via `nvdisasm --print-line-info-inline` | [04](04-cubin-and-lineinfo.md), [05](05-line-mapping-and-payloads.md) |

---

## 3. Clocks, Capture & AIKET-Specific Concepts

| Term | Plain-Language Analogy | Precise Definition | Chapters |
| :--- | :--- | :--- | :---: |
| **`SR_CLOCKLO`** | High-precision "stopwatch" on each kitchen's wall | Per-SM 32-bit cycle counter with single-cycle resolution (~`0.56 ns` on H100), read via `CS2R.32`; offsets differ across SMs and require linear calibration | [08](08-standalone-splicing.md), [11](11-clock-calibration-and-pftrace.md) |
| **`SR_GLOBALTIMER`** | One building-wide "wall clock" (32 ns ticks) | GPU-wide 64-bit nanosecond clock aligned across SMs; `32 ns` granularity on Hopper. AIKET reads it only at entry, exit, and optional `SYNC` anchors to calibrate `SR_CLOCKLO` | [01](01-intro.md), [11](11-clock-calibration-and-pftrace.md) |
| **U / M / A** | Unmodified / Marked / AIKET candidate | `U` = clean uninstrumented `U.cubin`; `M` = `M.cubin` with `iket-cuda` macros (for the official IKET profiler) or sentinel instructions; `A` = AIKET-spliced candidate cubin | [01](01-intro.md), [09](09-official-iket-backend.md) |
| **Binary Splicing** | Inserting tiny sensors directly into compiled machine code | AIKET's core transform: splicing probe instructions at target PCs inside clean `U.cubin`, relocating all branches/calls/jump tables, and updating ELF metadata | [08](08-standalone-splicing.md) |
| **Zero-Trampoline CUPTI Injection** | Intercepting launch transparently and swapping the kernel | `libaiket_inject.so` hooks `cuLaunchKernel` via CUPTI Driver API callbacks, swaps in `patched.cubin`, and appends the hidden `trace_buf` parameter without launcher edits | [10](10-cupti-injection-and-cache.md) |
| **Payload** | Business "tag" stamped onto an event | 32-bit integer stored alongside an event timestamp (e.g., loop iteration `kv = 0..7` or request ID) to distinguish rounds in the trace | [05](05-line-mapping-and-payloads.md) |
| **Ring Mode (`--overflow-mode ring`)** | Loop-recording "dashcam" | Fixed-capacity per-warp ring buffer implemented with 1 extra UR and 1 extra UP (`+0` GPR), suited to long or unbounded loops | [08](08-standalone-splicing.md) |
| **`trace.bin` / `summary.json` / `.pftrace`** | Raw negative / 3 KB health card / interactive timeline | `trace.bin` is the 100% lossless binary buffer; `summary.json` is the compact CLI/agent summary; `.pftrace` is the streamed native Perfetto protobuf timeline | [02](02-setup-and-first-trace.md), [11](11-clock-calibration-and-pftrace.md) |
| **Code-as-Policy** | Agents discover rules, deterministic code executes them | AIKET's core split: agents handle source semantics and new edge cases, while verified general strategies live in deterministic Python/C++ guarded by unit tests | [01](01-intro.md), [14](14-agent-optimization-loop.md) |
