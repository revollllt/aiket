# 02 Environment Setup & Your First Trace

> Language: **English** | [中文](02-setup-and-first-trace.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Install AIKET, compile and run the zero-external-dependency fixture `examples/mla_decode/`, walk end to end through `aiket trace` → `aiket show` → `aiket export` → `aiket.load_trace()`, and understand every file written to the output directory.
> **Source**: [examples/mla_decode/](../../examples/mla_decode/README.md), [aiket/__main__.py](../../aiket/__main__.py), [aiket/runtime/profile.py](../../aiket/runtime/profile.py), [aiket/views/show.py](../../aiket/views/show.py)

---

## 2.1 Prerequisites & Installation

AIKET's core Python package **has zero third-party Python dependencies** (no PyTorch or Triton required—pure Python standard library). Collecting live traces on a GPU only needs a standard Linux + CUDA toolchain:

| Requirement | Specification | Purpose |
| :--- | :--- | :--- |
| **GPU Architecture** | NVIDIA **SM90** (H20 / H100 / H200) or **SM120** (Blackwell / RTX PRO 6000D) | Target architecture for binary splicing and capture |
| **Python** | `>= 3.10` | Running the `aiket` CLI and decoder |
| **CUDA Toolkit** | `nvcc`, `nvdisasm`, `cuobjdump`, CUPTI headers + `libcupti.so`, `libcuda.so.1` | Disassembly, static analysis, and runtime injection |
| **C++17 Compiler** | `g++` or `clang++` | Compiles and caches `libaiket_inject.so` on first run |

Install in editable mode from the repository root (or install a built wheel):

```bash
python3 -m pip install -e .
```

Verify that the CLI entry point works:

```bash
aiket --version
aiket --help
```

Expected output:

```text
aiket 0.0.1
usage: aiket [-h] [-V] {trace,splice,match,profile,decode,export,show,merge} ...

AIKET CLI: match, splice, profile, decode, export, and show GPU kernel traces.
```

> Tip: `aiket ...` and `python3 -m aiket ...` are completely interchangeable. On a CPU-only machine, you can still run `python3 -m unittest discover -s tests -q` at any time to verify all static analysis, ISA encoding, relocation, and `.pftrace` unit tests.

---

## 2.2 Meet Your First Kernel: `mla_decode_kernel`

So you can try AIKET without setting up PyTorch, FlashAttention, or any large framework, the repository ships [examples/mla_decode/mla_decode.cu](../../examples/mla_decode/mla_decode.cu) alongside a pure-stdlib `ctypes` launcher [examples/mla_decode/run.py](../../examples/mla_decode/run.py).

This 62-line kernel models a classic paged KV-cache LLM decode loop: 16 CTAs, 4 warps per CTA (128 threads), looping over `num_kv_blocks = 8` KV blocks through three phases before writing the final normalized output:

```cpp
#include "aiket_markers.cuh"

extern "C" __global__ void mla_decode_kernel(/* ... */) {
    // ... initialize q_val, m_i, l_i, acc ...
    #pragma unroll 1
    for (int kv = 0; kv < num_kv_blocks; ++kv) {
        AIKET_START("qk_gemm", kv);   // Line 24: mark QK^T start with loop payload kv
        // ... lines 25–33: load block_pages[kv], compute score + __syncthreads() ...
        AIKET_END("qk_gemm");         // Line 34

        AIKET_START("softmax", kv);   // Line 36
        // ... lines 37–45: online softmax update m_i, l_i + __syncthreads() ...
        AIKET_END("softmax");         // Line 46

        AIKET_START("pv_gemm", kv);   // Line 48
        // ... lines 49–57: accumulate P * V + __syncthreads() ...
        AIKET_END("pv_gemm");         // Line 58
    }
    AIKET_POINT("epilogue");          // Line 60: single-point instant timestamp
    out[bid * head_dim + tid] = acc / (l_i + 1e-6f);
}
```

Check [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh#L88-L91) and notice how plain these four macros really are:

```cpp
#define AIKET_START(...) do {} while (0)
#define AIKET_END(...)   do {} while (0)
#define AIKET_POINT(...) do {} while (0)
#define AIKET_SYNC(...)  do {} while (0)
```

To `nvcc`, all four macros **vanish completely during preprocessing**—the compiled `mla_decode.cubin` is byte-for-byte identical to an uninstrumented production kernel. The only build requirement is `-lineinfo`, which preserves the source-line-to-SASS table inside the cubin.

---

## 2.3 Step 1: Compile Clean `U.cubin` and Preview with `--dry-run`

Pick `-arch=sm_90a` (Hopper: H100 / H20 / H200) or `-arch=sm_120a` (Blackwell / RTX PRO 6000D) and compile the clean cubin:

```bash
# Use -arch=sm_90a on Hopper (H100/H20/H200) or -arch=sm_120a on Blackwell
nvcc -arch=sm_120a -O3 --use_fast_math -lineinfo -I aiket/include \
  -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin
```

Before running on GPU, get into the habit of running `--dry-run` first. It executes the full frontend and splicer on CPU ("source scan → `-lineinfo` alignment → static analysis → SASS splicing") and prints the exact PC and inferred payload register for every site:

```bash
aiket trace \
  --cubin mla_decode.cubin \
  --source examples/mla_decode/mla_decode.cu \
  --capacity 128 \
  --dry-run \
  --out-dir mla_trace_out
```

Expected terminal output:

```text
AIKET Site Placement Preview (Source <-> SASS)
==============================================================================
Kernel : mla_decode_kernel   Sites : 7

[1] qk_gemm start  (mla_decode.cu:macro L24 -> L25)
    PC      : 0x0180  (loop: 0x180..0x970)
    Prev    : /*0170*/ UMOV UR4, URZ  [mla_decode.cu:14]
    At PC   : /*0180*/ LDC.64 R6, c[0x0][0x398]  [mla_decode.cu:25]  <-- probe inserted BEFORE this
    Source  : 25 | int page_id = block_pages[kv];
    Payload : UR4 (inferred from loop 'kv' at mla_decode.cu:23 (inc@0x210))

[2] qk_gemm end    (mla_decode.cu:macro L34 -> L33)  PC: 0x0660
[3] softmax start  (mla_decode.cu:macro L36 -> L37)  PC: 0x0660  Payload: UR4 -1 (inc@0x210)
[4] softmax end    (mla_decode.cu:macro L46 -> L45)  PC: 0x0720
[5] pv_gemm start  (mla_decode.cu:macro L48 -> L49)  PC: 0x0730  Payload: UR4 -1 (inc@0x210)
[6] pv_gemm end    (mla_decode.cu:macro L58 -> L57)  PC: 0x0950
[7] epilogue mark  (mla_decode.cu:macro L60 -> L61)  PC: 0x0980  (outside loop)

Spliced mla_trace_out/patched.cubin (mode=native_effects, slots=168->248, GPR=30->30, slab=1056B)
```

Reading those few lines unlocks half of AIKET:
- **`GPR=30->30`**: Seven instrumentation sites (three payload-bearing ranges plus one instant mark) were spliced in with **zero extra GPRs**.
- **`Payload: UR4` vs. `UR4 -1`**: The compiler incremented loop counter `UR4` (`kv`) early at `0x210`, so `0x180` reads `UR4` directly while `0x660` and `0x730` automatically record a `-1` decode adjustment so all three phases report `kv = 0..7` (see [Chapter 06](06-macro-scan-and-loop-payloads.md)).

---

## 2.4 Step 2: Capture on GPU and Read the Terminal Summary

Drop `--dry-run` and pass your target command after `--`:

```bash
aiket trace \
  --cubin mla_decode.cubin \
  --source examples/mla_decode/mla_decode.cu \
  --capacity 128 \
  --out-dir mla_trace_out \
  -- python3 examples/mla_decode/run.py mla_decode.cubin
```

Expected terminal output (measured on SM120):

```text
mla_decode.cubin: blocks=16 kv=8 max_abs_err=5.394e-07
AIKET Standalone Trace Summary
==============================================================================
Kernel         : mla_decode_kernel
Active warps   : 64   Anchored SMs : 16   Effective SM clock : 2346.93 MHz
Events / Ranges: 3136 / 1536   Unmatched : 0   Overflow warps : 0

Phase Latencies (calibrated SM clock -> ns)
Phase                      Count        Min        p50        p95        Max   p50 cyc
--------------------------------------------------------------------------------------
qk_gemm                      512     360 ns     387 ns     531 ns     545 ns       908
pv_gemm                      512     156 ns     190 ns     202 ns     208 ns       445
softmax                      512      44 ns      46 ns      47 ns      48 ns       109

Top 5 Slowest Instances
Phase                    Duration   Cycles   SM CTA          Warp  Payload
--------------------------------------------------------------------------
qk_gemm                    545 ns     1280   14 14,0,0          0        0
qk_gemm                    545 ns     1279   14 14,0,0          1        0
qk_gemm                    543 ns     1276    0 0,0,0           0        0
qk_gemm                    543 ns     1275    0 0,0,0           1        0
qk_gemm                    541 ns     1269   14 14,0,0          3        0

Payload summary: 8 unique values (min=0, max=7, total=1536)
```

Two hard conclusions jump straight out of those 20 lines:
1. **Both numerical and structural integrity check out**: `max_abs_err = 5.394e-07` against the CPU reference, `Unmatched : 0`, `Overflow warps : 0`, and all `64` warps recorded cleanly.
2. **Cold-start behavior is immediately visible**: every entry in `Top 5 Slowest Instances` has `Payload = 0` (`kv = 0`, first KV-page load suffering a cold cache miss at `~543 ns`), whereas steady-state `qk_gemm` settles at a `387 ns` median.

---

## 2.5 Meet the Compact Output Directory

Inside `mla_trace_out/`, there are no multi-hundred-MB text JSON dumps:

```text
mla_trace_out/
├── sites.json      # Source -> SASS PC site plan (written in offline --cubin mode)
├── patched.cubin   # Spliced executable cubin
├── patched.json    # Probe metadata (site_id table, slab size, overflow_mode)
├── launch.json     # Intercepted grid / block / rank / device metadata
├── trace.bin       # Raw compact binary event buffer (100% lossless source of truth)
└── summary.json    # Tiny 2–4 KB structured summary (phase_stats / top_slowest / median_cta)
```

> Why doesn't AIKET write full text-JSON event dumps by default? At H100 FA3 scale (~2M events), expanding every record to text JSON balloons to ~1 GB and takes over 30 seconds. Keeping `trace.bin` + `launch.json` + `patched.json` + a few-KB `summary.json` loses **zero information**, shrinks disk footprint by **24×–35×**, and cuts post-processing time by **17×+** (see [Chapter 20](20-compact-binary-pftrace-and-merge.md)).

---

## 2.6 Step 3: Re-Read Summaries, Export `.pftrace`, or Load One CTA in Python

All downstream analysis operates directly on `mla_trace_out/`:

1. **Re-inspect the summary in milliseconds (reads `summary.json`)**:
   ```bash
   aiket show mla_trace_out --top 10
   ```

2. **Stream a binary `.pftrace` on demand and open it in [ui.perfetto.dev](https://ui.perfetto.dev)**:
   ```bash
   # Full-GPU export (.pftrace or auto-gzipped .pftrace.gz)
   aiket export mla_trace_out -o mla_trace_out/trace.pftrace

   # For large kernels, export a single CTA in tens of milliseconds (a few dozen KB)
   aiket export mla_trace_out -o mla_trace_out/cta0.pftrace --cta 0,0,0
   ```

3. **Decode just one representative CTA in Python for custom plotting**:
   ```python
   import json
   import aiket

   # 1. Read the ~3 KB summary.json to get the median-duration CTA
   summary = json.loads(open("mla_trace_out/summary.json").read())
   median_cta = summary["cta_summary"]["median_cta"]

   # 2. Decode only that CTA (still calibrated with full-GPU SM clock anchors, ~10 ms)
   trace = aiket.load_trace("mla_trace_out", cta=median_cta, include_events=False)
   print("CTA:", median_cta, "ranges:", len(trace["ranges"]))
   ```

Rendering the multi-SM timeline alongside a zoomed steady-state view reveals cross-SM finish skew and lockstep `kv = 0..7` alignment across warps:

![SM120 mla_decode_kernel live timeline](../images/trace_mla_decode_sm120.png)

---

## Summary & Next Chapter

You installed AIKET, ran `examples/mla_decode/`, and walked through the canonical workflow: `aiket trace` (with `--dry-run`) → `aiket show` → `aiket export -o trace.pftrace` → `aiket.load_trace(cta=...)`.

In real projects, your kernel might be Triton Python, CuTe DSL, TileLang, a third-party precompiled cubin, or a codebase already using `iket-cuda` macros. [Chapter 03: Choosing Among the Three Tracing Modes](03-tracing-modes.md) compares all three frontend modes and maps each framework to its best path.
