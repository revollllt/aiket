# 03 Choosing Among the Three Tracing Modes

> Compatibility examples in this chapter refer to `archive/official-iket-compat`. See [Getting Started](../../GETTING_STARTED.md) for current commands.

> Language: **English** | [中文](03-tracing-modes.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Master AIKET's three observation frontends (source line ranges, zero-intrusion CUDA macros, and `iket-cuda` macro compatibility), understand how each binds start/end sites and payloads, and know which mode fits each GPU kernel ecosystem.
> **Source**: [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh), [aiket/include/aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh), [aiket/lines.py](../../aiket/placement/lines.py), [aiket/placement/match.py](../../aiket/placement/match.py)

---

## 3.1 Comparing the Three Modes at a Glance

Adding probes to a GPU kernel is like installing electric meters in a building. Three situations show up in practice: the building was built by someone else or generated on the fly by a DSL (Triton / CuTe DSL / TileLang / third-party libraries), you are drawing the blueprints yourself (CUDA C++ / CUTLASS & CuTe C++), or an older meter socket is already wired in and you just want to swap the core (existing `iket-cuda` macros). AIKET maps one-to-one onto those three cases:

| Tracing Mode | Source Edits? | Extra `M.cubin` Build? | Payload Capture | Best For |
| :--- | :---: | :---: | :--- | :--- |
| **Option 1: Source line ranges (`--range` / `--mark`)** | None | None | Defaults to `0`; bind explicitly with `--payload NAME=UR4-1` | **Triton / CuTe DSL (Python) / TileLang** JIT frontends, third-party FlashAttention / FlashMLA / FlashInfer source or prebuilt cubins |
| **Option 2: Zero-intrusion macros (`aiket_markers.cuh`)** | Light macros (compile to no-ops) | None (single `U.cubin`) | Auto-infers simple loop induction counters and integer constants | **In-house CUDA C++ and CUTLASS / CuTe C++ kernels (recommended)**—no line-number drift as you edit code |
| **Option 3: `iket-cuda` / sentinel macros (`aiket_iket_compat.cuh` / `aiket_markers.cuh`)** | Swap `#include` or add ID macros | Optional (offline dual-build `M.cubin`, **never runs on GPU**) | Single-build matches Option 2; dual-build recovers non-loop GPRs and single-layer affine offsets already in `U` | Existing `iket-cuda` kernels, or self-owned CUDA / CUTLASS builds wanting high-precision deterministic anchoring or non-loop GPR payloads |

**`sites.json` as the unified intermediate contract**: Whether sites come from `--range`, `--source`, `--marked M.cubin`, or a plan refined by an engineer or Coding Agent reading `nvdisasm`, every frontend converges on the exact same **`sites.json`** schema. Routine kernels generate `sites.json` in one deterministic CLI command; only when extreme template unrolling or multi-branch convergence in large third-party kernels triggers preview warnings or runtime `Unmatched > 0` does an engineer or Agent inspect disassembly to refine `sites.json` and pass `--sites sites.json`. Downstream `--dry-run` static SASS range auditing, SASS splicing, CUPTI injection, and `.pftrace` export share the exact same pipeline.

---

## 3.2 Option 1: Zero Source Edits — Tracing by `-lineinfo` Line Ranges

As long as the kernel was compiled with `-lineinfo` (**Triton emits it by default**; pass `-lineinfo` to `nvcc`), you can define observation intervals without editing a single line of kernel source via `--range`, `--mark`, and `--sync`.

### Scenario A: Triton / CuTe DSL / TileLang / PyTorch JIT Kernels (Omit `--cubin`, Auto-Intercept at Runtime)

When a cubin is JIT-compiled at runtime by Triton, CuTe DSL (Python), TileLang, or PyTorch, there is no standalone `.cubin` file on disk. Omit `--cubin` and pass `--kernel <exact-name-or-substring>` instead:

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

What happens under the hood (see [Chapter 17](17-cupti-injection-and-cache.md)): CUPTI intercepts the raw JIT cubin bytes as the CUDA driver loads the module, invokes AIKET on the fly to resolve lines and splice probes, caches the patched binary in `~/.cache/aiket/spliced`, and resumes execution seamlessly. Subsequent runs hit the cache immediately.

### Scenario B: Offline Cubin + Line Ranges

If you already have `mla_decode.cubin`, you can trace it purely by source lines without relying on macros:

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

### Line-Range Syntax Cheat Sheet

| Flag | Syntax | Meaning |
| :--- | :--- | :--- |
| `--range` | `NAME=[FILE:]START[@OCC]-END[@OCC]` | Insert `start` before the first instruction of `START` and `end` after the last instruction of `END` |
| `--mark` | `NAME=[FILE:]LINE[@OCC]` | Record a single-point timestamp (Perfetto instant event) at `LINE` |
| `--sync` | `NAME=[FILE:]LINE[@OCC]` | Insert a mid-kernel `(globaltimer64, sm_clock32)` calibration anchor at `LINE` (uses 2 slots; useful for ultra-long / 26-bit wrap / DVFS kernels) |
| `--payload` | `NAME=UR4`, `NAME=UR4-1`, or `NAME=R12+0` | Explicitly bind a 32-bit register payload (with optional constant delta) to a site |

> Why suffixes like `@4` or `@3`? When the compiler unrolls a loop into multiple copies or splits a Python/CUDA statement across multiple basic blocks, the same source line appears multiple times in disassembly. Running `--dry-run` lists every candidate region (`@1=0x...`, `@2=0x...`) so you can select the exact occurrence with `@OCC` (see [Chapter 05](05-lineinfo-and-occ-regions.md)).

---

## 3.3 Option 2: Zero-Compiler-Intrusion Macros (`aiket_markers.cuh`, Recommended)

Option 1's only friction is that CLI line numbers shift whenever you add or delete lines while iterating on your `.cu` file. For in-house CUDA C++ kernels, use [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh):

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

Two key advantages:
1. **Zero impact on `nvcc`**: All four macros expand to `do {} while (0)` during preprocessing. The single `U.cubin` you build *is* your production binary—no need to maintain separate "profiling" and "release" builds.
2. **Automatic line tracking + loop payload inference**: `aiket trace --cubin U.cubin --source kernel.cu` scans the source for `AIKET_START`/`AIKET_END` (you can even omit `--source` when the paths recorded in `-lineinfo` are readable on disk) and automatically binds `kv` to its loop induction register.

---

## 3.4 Option 3: `iket-cuda` Macro Compatibility (`aiket_iket_compat.cuh`)

If your codebase already uses [`iket-cuda`](https://github.com/revollllt/iket-cuda) macros (our CUDA macro wrapper built for the official IKET profiler protocol: `IKET_DECLARE_RANGE`, `IKET_RANGE_START/END`, `IKET_RANGE_PUSH/POP`), you do not need to rewrite a single call site—just swap the header to [aiket/include/aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh):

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

Option 3 supports two build modes:

1. **Single-build mode (default, `-DAIKET_ENABLE=0 -lineinfo`)**: Macros expand to no-ops and follow the exact same source-scan + `-lineinfo` path as Option 2.
2. **Dual-build sentinel mode (optional, `-DAIKET_ENABLE=1 -lineinfo` — zero extra GPU runtime overhead)**: When you control the build of an in-house CUDA / CUTLASS kernel and want higher-precision deterministic placement or non-loop GPR payloads (for example, a `req_id` already computed by the kernel or a single-layer affine offset like `tile_idx + 1`; see [Chapter 07](07-sentinel-and-fingerprint-match.md) for exact recovery boundaries), compile a companion `M.cubin` (explicit-ID macros in `aiket_markers.cuh` support this mode too):
   ```bash
   nvcc -arch=sm_90a -O3 -lineinfo -DAIKET_ENABLE=0 -I aiket/include -cubin attn.cu -o U.cubin
   nvcc -arch=sm_90a -O3 -lineinfo -DAIKET_ENABLE=1 -I aiket/include -cubin attn.cu -o M.cubin

   aiket trace --cubin U.cubin --marked M.cubin --capacity 128 --out-dir attn_out -- ./run_attn
   ```
   In `M.cubin`, each site emits only 1–2 non-memory sentinel instructions (a bare `pmevent.mask` without payload, or `setp.eq.u32` plus a predicated `pmevent.mask` with payload; zero shared memory, no official IKET runtime required). `aiket match` compares surrounding instruction fingerprints between `U.cubin` and `M.cubin` to map exact PCs and payload registers back onto clean `U.cubin` as `sites.json`.
   - **Key property: in standalone dual-build mode (`trace --marked` / `match`), `M.cubin` NEVER executes on the GPU.** The binary actually spliced and launched on the GPU is still the completely clean `U.cubin` (only when benchmarking the official IKET `U + M -> A` baseline does `run-iket` execute `M.cubin`). For equivalent spliced probes and payloads, standalone dual-build adds only one extra offline host compilation—its **GPU runtime overhead is identical to single-build (`--source`) and `--range` mode**.

> Safety gate & pre-capture verification: If `U <-> M` matching flags any low-confidence or ambiguous site (`needs_review`), `aiket trace --marked` writes the candidate `sites.json` and **refuses to splice by default** so it never silently traces the wrong interval. Across all frontends (`--range`, `--source`, `--marked`, and `--sites`), run `--dry-run` before touching the GPU: AIKET deterministically audits key SASS instruction counts inside each paired `[start_pc, end_pc)` range (`HGMMA`/`QGMMA`, `MUFU.EX2`, `UTMALDG`/`UTMASTG`, and sync/wait opcodes) and warns if a range contains async issue instructions without any wait; after GPU capture, cross-check measured cycles against hardware throughput floors (see [Chapter 05](05-lineinfo-and-occ-regions.md) and Chapters [22](22-reading-production-traces.md)/[23](23-agent-optimization-loop.md)).

---

## 3.5 One-Minute Decision Tree & Framework Quick Reference

```text
What kind of kernel frontend are you tracing? (All paths converge on sites.json)
 ├── Python DSL / third-party library / prebuilt cubin (Triton, CuTe DSL Python, TileLang, AOT libs)
 │     └── Pick [Option 1]: --range / --mark (use --kernel for JIT, --cubin for offline)
 │           └── If extreme template unrolling / multi-branch convergence triggers warnings or Unmatched > 0:
 │               have an engineer or Agent read nvdisasm to refine sites.json, then pass --sites sites.json
 └── Editable CUDA C++ where you control the build (including CUTLASS / CuTe C++ template kernels)
       ├── Already using iket-cuda macros, or want high-precision deterministic placement / non-loop GPR payloads?
       │     └── Pick [Option 3]: #include "aiket_iket_compat.cuh" or ID macros in aiket_markers.cuh
       │           ├── Simple loop payloads only → single-build (-DAIKET_ENABLE=0)
       │           └── Higher determinism / non-loop GPR payloads → dual-build (--marked M.cubin; M.cubin never runs on GPU, identical GPU overhead)
       └── Adding routine observation points?
             └── Pick [Option 2]: #include "aiket_markers.cuh" + AIKET_START / AIKET_END
                   (If packaged inside a .so / PyTorch extension, omit --cubin and pass --kernel)
```

Practical checklist across GPU kernel ecosystems:

| Kernel Frontend | Recommended Mode | Key Practical Notes |
| :--- | :--- | :--- |
| **CUDA C++** | Option 2 (or Option 1) | Compile with `-lineinfo`; pass `--cubin` for standalone cubins or `--kernel` for binaries embedded in executables / `.so` files |
| **CUTLASS / CuTe C++** | Option 2 / Option 1 (Option 3 if already using `iket-cuda`) | Still compiled by `nvcc` as CUDA C++; deep template inlining and loop unrolling often produce multiple `@OCC` regions—always preview with `--dry-run`; bind `cute` coordinate registers already computed in `U` (or single-layer affine offsets) via `--payload` or Option 3 dual-build |
| **Triton (Python)** | Option 1 (`--kernel` + `--range`/`--mark`) | Triton emits `-lineinfo` by default; trace directly by `.py` line numbers while CUPTI intercepts the JIT cubin |
| **CuTe DSL (Python)** | Option 1 (`--kernel` + `--range`/`--mark`) | Python JIT kernels use CUPTI auto-interception; for explicit Python-side cubin replacement (e.g., official IKET backend), compile with `--keep-cubin` and call `bind_transformed_cute()` in [aiket/cute.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/cute.py) (see [Chapter 18](18-jit-cuda-graph-and-cute.md)) |
| **TileLang (Python → CUDA)** | Option 1 (`--kernel` + `--range`/`--mark`) | Ensure `-lineinfo` is enabled in compilation flags; inspect whether `-lineinfo` points to generated CUDA files or frontend lines, then confirm start/end PCs with `--dry-run` before capturing |

---

## Summary & Next Chapter

This chapter mapped AIKET's three tracing modes, payload capabilities, and ecosystem boundaries. Starting in Part 2, we open the hood—beginning with [Chapter 04: Cubin ELF Anatomy, EIATTR Attributes & Parameter Appending](04-cubin-elf-and-params.md), which shows what lives inside a `.cubin` binary and how AIKET parses kernel sections and safely appends a hidden trace-buffer parameter.
