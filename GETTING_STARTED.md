# Getting Started

> Quick CLI & workflow reference. For a chapter-by-chapter tutorial on how AIKET
> works under the hood (ELF/`-lineinfo`, SASS liveness & hazards, SM-clock
> splicing, CUPTI injection, `.pftrace`, and Coding Agent loops), see the
> [AIKET Technical Handbook (English)](docs/wiki/README.md) or
> [中文技术手册](docs/wiki/README.zh.md).

AIKET adds per-warp SM-clock tracing to compiled NVIDIA SM90 (Hopper) and
SM120 (Blackwell) kernels. The standalone splicer appends a trace-buffer
pointer to the kernel parameters. The CUPTI injector intercepts launches and
rewrites the kernel arguments to pass that pointer, so the application's
launch code stays unchanged.

## Prerequisites & Installation

- **Platform:** Linux with an NVIDIA **SM90** (H20 / H100 / H200) or **SM120**
  (Blackwell / RTX PRO 6000D) GPU.
- **Toolchain:** Python ≥ 3.10, a C++17 host compiler (`g++` or `clang++`, used
  to build the CUPTI injector shared library on first run), the CUDA driver
  (`libcuda.so.1`), and CUDA Toolkit (`nvdisasm`, `cuobjdump`, CUPTI headers and
  `libcupti.so`).
- **Install:**

```bash
python3 -m pip install -e .
```

The installed `aiket` command and `python3 -m aiket` accept the same arguments.
Use `aiket --help` for the command list and `aiket trace --help` for trace options.
The wheel installs the CUDA marker headers in the Python package at
`aiket/include/*.cuh`. To locate the include directory for your compiler, run
`python3 -c "from importlib.resources import files; print(files('aiket') / 'include')"`.
The C++ graph helper installs at `<prefix>/include/aiket/graph.hpp`.

> **Line info required:** Compile target CUDA kernels with `-lineinfo` (Triton
> emits `-lineinfo` by default). For Hopper WGMMA/TMA kernels use `-arch=sm_90a`
> (or `-arch=sm_90` for general Hopper); on Blackwell use `-arch=sm_120a`
> (or `-arch=sm_120` for general SM120 kernels).

---

## Choose One of Three Ways to Trace

| Mode | Source edits? | Extra compile? | Best for |
| :--- | :---: | :---: | :--- |
| **Option 1: Source line ranges (`--range` / `--mark`)** | None | None | Triton Python kernels, third-party CUDA / FlashInfer cubins |
| **Option 2: Zero-intrusion CUDA macros (`aiket_markers.cuh`)** | Lightweight macros | None (single `U.cubin`) | Your own CUDA C++ kernels (recommended) |
| **Option 3: `iket-cuda` / sentinel macros (`aiket_iket_compat.cuh` / `aiket_markers.cuh`)** | Swap `#include` or add ID macros | Optional offline `M.cubin` (**never runs on GPU**) | Existing `iket-cuda` kernels, or controlled CUDA / CUTLASS builds needing high-precision deterministic anchoring or non-loop GPR payloads |

**Unified `sites.json` contract & `--dry-run` static audit:** All frontends (`--range`, `--source`, `--marked`, or a manually/Agent-refined `--sites sites.json` plan) converge on the same `sites.json` contract and share the exact same downstream splicer, CUPTI injector, and decoder. Routine kernels generate `sites.json` in one deterministic CLI command; only when extreme template unrolling or multi-branch convergence in large third-party kernels triggers warnings or `Unmatched > 0` do you (or a Coding Agent) inspect `nvdisasm` to refine `sites.json`. Running `--dry-run` offline with `--cubin U.cubin` on any of those four frontends also prints `Static SASS ranges [start_pc, end_pc)` with key SASS opcode counts and async-without-wait warnings before touching the GPU (`At PC`/`Prev`/loop notes are included when `source_resolution` is present).

---

### Option 1: Zero Source Edits — Trace by Source Line (`--range` / `--mark`)

Works for both **Triton Python** and **CUDA C++** without editing kernel source
code. AIKET maps `-lineinfo` line ranges onto exact SASS PCs
([aiket/lines.py](aiket/lines.py), [aiket/__main__.py](aiket/__main__.py)).

#### Triton / PyTorch / JIT kernels (runtime auto-interception)

Omit `--cubin` and pass `--kernel NAME` (exact symbol or substring). AIKET
intercepts the JIT-compiled cubin at runtime via CUPTI, splices the probes,
caches the patched binary, and decodes the trace.

Template using SGLang's production Kimi KDA Triton decode kernel (run with your
own Triton/SGLang launcher):

```bash
python3 -m aiket trace \
  --kernel fused_sigmoid_gating_delta_rule_update_kernel \
  --range state_load=fused_sigmoid_gating_recurrent.py:271-280 \
  --range gating_norm=fused_sigmoid_gating_recurrent.py:324-446@4 \
  --range delta_and_out=fused_sigmoid_gating_recurrent.py:467@3-490@2 \
  --range state_store=fused_sigmoid_gating_recurrent.py:527@2-535 \
  --capacity 64 \
  --out-dir kda_trace_out \
  -- python3 run_kda_decode.py
```

#### Offline cubin + dry-run preview (CUDA C++ or extracted cubin)

Using the self-contained fixture in [examples/mla_decode/](examples/mla_decode/README.md):

```bash
nvcc -arch=sm_120a -O3 --use_fast_math -lineinfo -I aiket/include \
  -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin

# Disassemble, resolve sites, splice, and write sites.json + patched.cubin without running GPU
python3 -m aiket trace \
  --cubin mla_decode.cubin \
  --range qk_gemm=mla_decode.cu:25-33 \
  --range softmax=mla_decode.cu:37-45 \
  --range pv_gemm=mla_decode.cu:49-57 \
  --mark epilogue=mla_decode.cu:61 \
  --dry-run \
  --out-dir mla_line_out

# Run on GPU and collect trace
python3 -m aiket trace \
  --cubin mla_decode.cubin \
  --range qk_gemm=mla_decode.cu:25-33 \
  --range softmax=mla_decode.cu:37-45 \
  --range pv_gemm=mla_decode.cu:49-57 \
  --mark epilogue=mla_decode.cu:61 \
  --capacity 128 \
  --out-dir mla_line_out \
  -- python3 examples/mla_decode/run.py mla_decode.cubin
```

Line spec syntax:
- `--range NAME=[FILE:]START[@OCC]-END[@OCC]` (repeatable; use `@OCC` to pick a
  specific SASS code region when the compiler splits or unrolls a source line)
- `--mark NAME=[FILE:]LINE[@OCC]` (single-point timestamp, repeatable)
- `--sync NAME=[FILE:]LINE[@OCC]` (mid-kernel `(globaltimer64, sm_clock32)`
  calibration anchor, repeatable; consumes 2 buffer slots per execution)
- Plain `--range` / `--mark` specs carry no source payload expression (payload
  defaults to `0`). Bind a register explicitly with `--payload NAME=UR4-1` if
  needed.

---

### Option 2: Zero-Compiler-Intrusion CUDA Macros (`aiket_markers.cuh`, Recommended)

Include [aiket/include/aiket_markers.cuh](aiket/include/aiket_markers.cuh) and
place `AIKET_START`, `AIKET_END`, `AIKET_POINT`, or `AIKET_SYNC` directly in
`.cu` source.

During `nvcc` compilation, all four macros expand to `do {} while (0)`—leaving
register allocation, instruction scheduling, and code layout untouched.
`aiket trace` scans the source file, maps each macro to its exact SASS PC via
`-lineinfo`, and uses best-effort loop-induction analysis to bind simple loop
counter payloads (or constant integer literals) automatically
([aiket/lines.py](aiket/lines.py)).

Excerpt from [examples/mla_decode/mla_decode.cu](examples/mla_decode/mla_decode.cu):

```cpp
#include "aiket_markers.cuh"

__global__ void mla_decode_kernel(/* ... */) {
    for (int kv = 0; kv < num_kv_blocks; ++kv) {
        AIKET_START("qk_gemm", kv);   // Best-effort auto-capture of loop counter kv
        // ... QK^T dot product + __syncthreads() ...
        AIKET_END("qk_gemm");

        AIKET_START("softmax", kv);
        // ... online softmax + __syncthreads() ...
        AIKET_END("softmax");

        AIKET_START("pv_gemm", kv);
        // ... P * V accumulation + __syncthreads() ...
        AIKET_END("pv_gemm");
    }
    AIKET_POINT("epilogue");          // Single-point timestamp (Perfetto instant event)
}
```

Copy-and-run using the checked-in zero-dependency fixture
[examples/mla_decode/](examples/mla_decode/README.md) (`run.py` uses Python
stdlib `ctypes` + `libcuda.so.1` and verifies numerical accuracy against a CPU
reference):

```bash
nvcc -arch=sm_120a -O3 --use_fast_math -lineinfo -I aiket/include \
  -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin

python3 -m aiket trace \
  --cubin mla_decode.cubin \
  --source examples/mla_decode/mla_decode.cu \
  --capacity 128 \
  --out-dir mla_trace_out \
  -- python3 examples/mla_decode/run.py mla_decode.cubin
```

- `--source` can be omitted when the source file paths recorded in `-lineinfo`
  are directly readable on disk.
- Omit `--cubin` and pass `--kernel mla_decode_kernel` instead if your cubin is
  embedded inside an AOT executable or shared library.

---

### Option 3: Drop-In `iket-cuda` Macro Compatibility (`aiket_iket_compat.cuh`)

If your kernel already uses [iket-cuda](https://github.com/revollllt/iket-cuda)
macros (our CUDA macro wrapper targeting the official IKET profiler), replace
only the header include with
[aiket/include/aiket_iket_compat.cuh](aiket/include/aiket_iket_compat.cuh):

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

Two build modes are supported:

1. **Single-build mode (default, `-DAIKET_ENABLE=0 -lineinfo`):**
   Macros expand to no-ops (`do {} while (false)`), identical to Option 2:
   ```bash
   nvcc -arch=sm_120a -O3 -lineinfo -DAIKET_ENABLE=0 \
     -I aiket/include -cubin attn.cu -o U.cubin

   python3 -m aiket trace --cubin U.cubin --source attn.cu \
     --capacity 128 --out-dir attn_trace_out -- ./run_attn
   ```

2. **Dual-build sentinel mode (optional, `-DAIKET_ENABLE=1 -lineinfo` — zero extra GPU runtime overhead in standalone mode):**
   For self-owned CUDA / CUTLASS builds where you want high-precision
   deterministic site anchoring or non-loop GPR payloads (values already
   computed in `U` or single-layer affine offsets; explicit-ID macros in
   `aiket_markers.cuh` support this mode as well), compile a companion `M.cubin`
   with `-DAIKET_ENABLE=1 -lineinfo`. Each site emits only 1–2 non-memory
   sentinel instructions (a bare `pmevent.mask`, or `setp.eq.u32` plus a
   predicated `pmevent.mask` when carrying a payload; zero shared memory, zero
   runtime collector), and `--marked M.cubin` runs deterministic `U <-> M`
   context fingerprint matching ([aiket/match.py](aiket/match.py)) to bind PCs
   and payload registers back onto clean `U.cubin`. **In standalone `trace --marked`
   / `match`, `M.cubin` never executes on the GPU**—AIKET still splices and runs
   clean `U.cubin`, so for equivalent spliced probes and payloads, GPU runtime
   overhead is identical to single-build (`--source`) and `--range` mode (by
   contrast, only the official IKET `U + M -> A` comparison path runs `M.cubin`
   under `run-iket` as its baseline). If any site needs review, AIKET writes the
   candidate `sites.json`, prints the flagged sites and exits before splicing.
   Inspect or edit the file (run `--cubin U.cubin --sites attn_trace_out/sites.json --dry-run`
   to inspect static SASS range opcode counts and async-without-wait warnings)
   and re-run with `--sites attn_trace_out/sites.json`. To accept the inferred
   placements directly, add `--allow-review` to the marked command.
   ```bash
   nvcc -arch=sm_120a -O3 -lineinfo -DAIKET_ENABLE=0 \
     -I aiket/include -cubin attn.cu -o U.cubin
   nvcc -arch=sm_120a -O3 -lineinfo -DAIKET_ENABLE=1 \
     -I aiket/include -cubin attn.cu -o M.cubin

   python3 -m aiket trace --cubin U.cubin --marked M.cubin \
     --capacity 128 --out-dir attn_trace_out -- ./run_attn
   ```

---

## Output Files & Viewing Traces

Use a fresh `--out-dir DIR` per run (default: `aiket_trace_out/`) so files from
earlier runs are not reused or confused with a new capture.

Single-rank captures contain `trace.bin` (the original device buffer),
`launch.json` (launch dimensions and host clocks), `patched.json` (site
metadata), and `summary.json` (counts, percentiles, payloads and slowest
ranges). Multi-rank captures keep each binary and launch in `ranks/` and
write the aligned summary at the root. The root binary and launch metadata
refer to the first rank in rank/device order. `aiket export` on that directory
exports the merged timeline. When merging separate capture directories, `--align auto`
uses host synchronization timestamps where available and falls back to a
per-rank zero origin when the host bracket slack exceeds 50 ms or sync
timestamps are missing. Use `--align none` to retain device timestamps or
`--align global_timer` to subtract the earliest timestamp across all ranks.

```bash
aiket show trace_out
aiket export trace_out -o trace.pftrace
aiket export trace_out --cta 0,0,0 --sm 7 --json cta.json --include-events
```

Open `trace.pftrace` in [Perfetto UI](https://ui.perfetto.dev). Use
`-o trace.pftrace.gz` for compressed output. To write `trace.pftrace` during
capture, add `--pftrace` to `trace` or `profile` before the target command.

For a multi-rank directory, `--json` and `aiket.load_trace` read the first
rank in rank/device order. To inspect another rank, select its buffer and
matching launch metadata. Run this command from the capture directory,
substituting the tag from the filenames in `ranks/`:

```bash
aiket decode ranks/trace_TAG.bin --meta patched.json --launch ranks/launch_TAG.json \
  --cta 0,0,0 --json cta.json --include-events
```

```python
import aiket

warp_rows = aiket.load_trace("trace_out", cta=(0, 0, 0), warps=[0])
```

Warp indices in this API are relative to the CTA. Filtering retains all SM
clock anchors, including inline sync records from other CTAs. CTA durations
span the earliest entry through latest exit among warps with complete lifetime
headers. Payload statistics count paired ranges using their start payload.
The upper median selects the representative CTA, with coordinates breaking ties.

The figures below are rendered from captures on **NVIDIA H100
  80GB HBM3 (SM90)** and **RTX PRO 6000D (SM120)** so full-kernel and zoomed
  steady-state views can be read side by side.

---

## Runnable Checked-In Examples

### Standalone MLA decode on SM90 and SM120

Run the commands from the repository root. Use `-arch=sm_90a` on Hopper.
The command and recorded output below use SM120.

The single-build example uses [examples/mla_decode/](examples/mla_decode/README.md)
(`16` CTAs × `4` warps/CTA = `64` warps across `16` SMs, `8` KV blocks per warp,
`8 × 3 × 2 + 1 = 49` records/warp ≤ `--capacity 128`):

```bash
nvcc -arch=sm_120a -O3 --use_fast_math -lineinfo -I aiket/include \
  -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin

aiket trace \
  --cubin mla_decode.cubin \
  --source examples/mla_decode/mla_decode.cu \
  --capacity 128 \
  --out-dir mla_trace_out \
  -- python3 examples/mla_decode/run.py mla_decode.cubin
```

Actual terminal output:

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

Notice what the trace immediately reveals at `GPR=30->30 (+0)` and `Unmatched: 0`:
- AIKET automatically inferred `UR4` (`kv`) before the compiler's `UIADD3` loop
  increment (`0x210`) and `UR4 - 1` after it, yielding all 8 payloads `kv = 0..7`.
- Every entry in `Top 5 Slowest Instances` has `Payload = 0`—exposing the cold
  first-block KV cache miss (`525 ns` median at `kv = 0` vs `386 ns` steady
  state for `kv = 1..7`).

Run `aiket export mla_trace_out -o mla.pftrace` and open the result in
[Perfetto UI](https://ui.perfetto.dev) to explore each warp and the 64
`epilogue` instant markers.

![SM120 mla_decode_kernel intra-kernel trace timeline](docs/images/trace_mla_decode_sm120.png)

### Official IKET affine example

The [affine example](examples/affine/README.md) includes the CUDA kernel,
CuPy launcher, two-site plan and build commands. With the IKET SDK installed,
build the unmarked and marked images, generate A, and collect it with
`run-iket`. From `examples/affine/`, the transformation is:

```bash
aiket artifacts/U.cubin artifacts/M.cubin sites.json -o artifacts/A.cubin
```

## Measured Production Kernel Showcases

These four traces were captured from unmodified upstream builds with external
launchers. The commands document the measured workloads and use cubins, site
plans or launch scripts supplied by those environments. The first three ran
on H100 (SM90), and the Kimi KDA Triton kernel ran on RTX PRO 6000D (SM120).

### Canonical H100 (SM90) Production Kernels

All three H100 examples below were captured live on an **NVIDIA H100 80GB HBM3**
(132 SMs, CUDA 13.1) using realistic LLM serving/prefill workloads that saturate
all **132 SMs** and profile **every warp** (producer and consumer) with
fine-grained `QK`, `softmax` (split or combined per compiler schedule), `PV`,
and `final_rescale` phases—at `+0` GPRs, `0` unmatched events, `0` overflow
warps, and `0.0` max numerical error against unmodified Stock `U`.

#### 1. FlashAttention-3 Forward (`B=1, S=4096, H=64, D=128`, Causal BF16, All 12 Warps + Official IKET Comparison)

Trace Dao-AILab's warp-specialized persistent FlashAttention-3 forward
kernel for Llama-3 70B / Qwen-72B prefill (`Tile<128, 128, 128>`,
`DynamicPersistentTileScheduler`, `block=(384,1,1)` = 12 warps across
`WG0 W0–W3` Producer + `WG1 W4–W7` Consumer + `WG2 W8–W11` Consumer across all
132 SMs = `1,584` active warps) directly against unmodified `U.cubin`:

```bash
python3 -m aiket splice fa3_fwd_hdim128_U.cubin fa3_d128_sites.json \
  --capacity 4096 -o fa3_out/patched.cubin

python3 -m aiket profile \
  --cubin fa3_out/patched.cubin --meta fa3_out/patched.json \
  --out-dir fa3_out \
  -- python3 run_fa3_d128.py --B 1 --S 4096 --H 64 --D 128 --causal
```

Actual terminal output:

```text
{"backend": "standalone", "original_slots": 3216, "new_slots": 3336,
 "original_register_count": 168, "candidate_register_count": 168, "warp_slab_bytes": 32800}
AIKET Standalone Trace Summary
==============================================================================
Kernel         : _ZN7cutlass13device_kernelIN5flash11enable_sm90INS1_16FlashAttnFwdSm90INS1_...
Active warps   : 1584   Anchored SMs : 132   Effective SM clock : 1678.62 MHz
Events / Ranges: 1619968 / 809984   Unmatched : 0   Overflow warps : 0

Phase Latencies (calibrated SM clock -> ns)
Phase                      Count        Min        p50        p95        Max   p50 cyc
--------------------------------------------------------------------------------------
tma_kv_load                31744     116 ns    1295 ns    1473 ns    8209 ns      2174
final_rescale              16384     420 ns     850 ns    1293 ns    1602 ns      1428
qk_pv_wgmma               253952     370 ns     530 ns     728 ns    3290 ns       889
pv_wait_rescale           253952     286 ns     488 ns     524 ns     590 ns       819
softmax_online            253952     259 ns     309 ns     333 ns     518 ns       518

Top 5 Slowest Instances
Phase                    Duration   Cycles   SM CTA          Warp  Payload
--------------------------------------------------------------------------
tma_kv_load               8209 ns    13908  121 73,0,0          0        0
tma_kv_load               8088 ns    13702  120 72,0,0          0        0
tma_kv_load               7940 ns    13321   31 77,0,0          0        0
tma_kv_load               7821 ns    13122  119 89,0,0          0        0
tma_kv_load               7725 ns    13091   89 67,0,0          0        0
```

Export the timeline with `aiket export fa3_out -o fa3.pftrace`.
The capture traces all 12 warps (`WG0 W0` Lane-0 TMA producer,
`W1–W3` early-exit producer warps, and `WG1`/`WG2` `W4–W11` ping-pong consumers).
In the consumer steady-state loop (`W4–W11`), `nvcc` places the 66 `MUFU.EX2`
instructions across `WARPGROUP.DEPBAR.LE` (`13` inside `softmax_online`,
`p50 = 518 cyc ≥ 104` floor, and `53` inside `pv_wait_rescale`,
`p50 = 819 cyc ≥ 424` floor).
In the strictly controlled same-GPU, same-job comparison over the exact same 5
phases and `809,984` ranges, Stock `U` runs in `393.5 µs` (mean of sandwiched
30-iter post-warmup CUPTI medians: `393.36` before / `393.56` after), AIKET runs
in `409.2 µs` (5-run median GPU span, `+4.0%`), and Official IKET runs in
`432.0 µs` (5-run median GPU span, `+9.8%`, `2.4×` AIKET's excess—see the
[AIKET vs. Official IKET comparison](docs/images/aiket_vs_iket_fa3_h100.png) in
[README.md](README.md)):

![SM90 H100 FlashAttention-3 forward intra-kernel trace timeline](docs/images/trace_fa3_fwd_h100.png)

#### 2. FlashMLA Dense Decode (`B=32, Q=1, H=128, D_qk=576, D_v=512, KV=8192`, Causal BF16, All 8 Warps)

Trace DeepSeek-V3/R1's BF16 Hopper dense split-KV [FlashMLA](examples/flashmla/README.md)
kernel at a realistic decode serving batch (`B=32, Q=1, KV=8192` → `4,096`
64-token KV blocks distributed across all **132 H100 SMs**, `block=(256,1,1)` =
all 8 warps across cooperating `WG0 W0–W3` and `WG1 W4–W7`):

```bash
python3 -m aiket splice flashmla_dense_U.cubin k01_allwarp_sites.json \
  --capacity 512 -o flashmla_dense_out/patched.cubin

python3 -m aiket profile \
  --cubin flashmla_dense_out/patched.cubin --meta flashmla_dense_out/patched.json \
  --out-dir flashmla_dense_out \
  -- python3 run_flashmla_dense.py --B 32 --Q 1 --KV 8192
```

Actual terminal output:

```text
{"backend": "standalone", "original_slots": 7496, "new_slots": 7640,
 "original_register_count": 240, "candidate_register_count": 240, "warp_slab_bytes": 4128}
AIKET Standalone Trace Summary
==============================================================================
Kernel         : _ZN4sm906decode5dense28flash_fwd_splitkv_mla_kernelINS1_6TraitsIN7cutlass10...
Active warps   : 1056   Anchored SMs : 132   Effective SM clock : 1756.08 MHz
Events / Ranges: 256000 / 128000   Unmatched : 0   Overflow warps : 0

Phase Latencies (calibrated SM clock -> ns)
Phase                      Count        Min        p50        p95        Max   p50 cyc
--------------------------------------------------------------------------------------
wg1_qk_gemm                15616    1345 ns    2144 ns    2945 ns    3901 ns      3762
wg0_qk_gemm                16128    1101 ns    1835 ns    2418 ns    3431 ns      3220
final_rescale               1024     961 ns    1351 ns    3845 ns    4149 ns      2377
wg1_pv_gemm                15616     618 ns     647 ns     691 ns     838 ns      1137
wg0_pv_gemm                16128     339 ns     395 ns     431 ns     636 ns       693
wg1_softmax_max            15616     137 ns     247 ns     493 ns    1331 ns       433
wg1_softmax_exp            15616     190 ns     236 ns     249 ns     393 ns       416
wg0_softmax_exp            16128     174 ns     193 ns     242 ns     347 ns       339
wg0_softmax_max            16128     117 ns     185 ns     324 ns     400 ns       324
```

At `GPR=240->240 (+0)` (`124.1 µs` Stock `U` CUPTI median vs. `128.5 µs` AIKET
GPU span, `+3.5%`, `out/lse max_abs_diff = 0.0`, both `softmax_exp` stages
passing the `34×8 = 272 cyc` H100 SFU floor at `339/416 cyc`), the timeline
exported with `aiket export flashmla_dense_out -o dense.pftrace` shows the
median CTA `(1,0,54)` executing 31 KV turns (`~3.6 µs/turn`), the fine-grained
`QK` → `softmax_max` (`185/247 ns`) → `softmax_exp` (`193/236 ns`) → `PV`
(`395/647 ns`) overlap between `WG0` and `WG1`, and the split-KV `final_rescale`
epilogue (`1.35 µs` launch-wide p50, `~0.98 µs` on `WG1`, `~3.76 µs` including
partial-O/LSE writeback on `WG0 W0–W1`):

![SM90 H100 FlashMLA dense intra-kernel trace timeline](docs/images/trace_flashmla_dense_h100.png)

#### 3. FlashMLA Sparse FP8 Decode (`B=16, Q=1, H=128, S=32768, top-k=2048`, DeepSeek-V3.2 Cluster 2×1, All 12 Warps)

Trace DeepSeek-V3.2's cluster-cooperative FP8 FlashMLA Sparse
kernel at serving batch `B=16, Q=1, S=32768, top-k=2048` (`cluster=(2,1,1)`,
`block=(384,1,1)` = all 12 warps across `WG0` QK/softmax/PV, `WG1` peer PV, and
`WG2` FP8 gather/dequant producer across all **132 H100 SMs** = `1,584` active
warps):

```bash
python3 -m aiket splice flashmla_sparse_U.cubin k02_allwarp_sites.json \
  --capacity 512 -o flashmla_sparse_out/patched.cubin

python3 -m aiket profile \
  --cubin flashmla_sparse_out/patched.cubin --meta flashmla_sparse_out/patched.json \
  --out-dir flashmla_sparse_out \
  -- python3 run_flashmla_sparse.py --B 16 --Q 1 --S 32768 --topk 2048
```

Actual terminal output:

```text
{"backend": "standalone", "original_slots": 3544, "new_slots": 3680,
 "original_register_count": 168, "candidate_register_count": 168, "warp_slab_bytes": 4128}
AIKET Standalone Trace Summary
==============================================================================
Kernel         : _ZN4sm906decode6sparse39flash_fwd_splitkv_mla_fp8_sparse_kernelINS1_14Kerne...
Active warps   : 1584   Anchored SMs : 132   Effective SM clock : 1811.49 MHz
Events / Ranges: 51200 / 25600   Unmatched : 0   Overflow warps : 0

Phase Latencies (calibrated SM clock -> ns)
Phase                      Count        Min        p50        p95        Max   p50 cyc
--------------------------------------------------------------------------------------
wg0_final_rescale            512    3041 ns    3457 ns    4572 ns    5014 ns      6256
wg2_prepare_kv              4096    1880 ns    2642 ns    3130 ns    3722 ns      4777
wg1_final_rescale            512    2234 ns    2550 ns    3761 ns    4093 ns      4604
wg0_qk_gemm                 4096     682 ns     707 ns     732 ns     757 ns      1280
wg1_peer_pv                 4096     459 ns     506 ns     530 ns     574 ns       914
wg0_pv_gemm                 4096     317 ns     343 ns     400 ns     534 ns       621
wg0_softmax_exp             4096     179 ns     191 ns     254 ns     348 ns       346
wg0_softmax_max             4096     155 ns     185 ns     217 ns     302 ns       335
```

At `GPR=168->168 (+0)` (`34.4 µs` Stock `U` CUPTI median vs. `35.2 µs` AIKET
GPU span, `+2.6%`, `Unmatched: 0`, `out/lse max_abs_diff = 0.0`,
`wg0_softmax_exp = 346 cyc ≥ 272` floor), the all-12-warp
timeline exported with `aiket export flashmla_sparse_out -o sparse.pftrace`
highlights the primary bottleneck hypothesis: `WG2` FP8 gather
+ dequantization (`2.64 µs/block`) runs nearly back-to-back, whereas `WG0`'s
marked phases (`QK 707 ns` + `max 185 ns` + `exp 191 ns` + `PV 343 ns` =
`1.43 µs/block`) leave ~`1.2 µs/block` of unmarked gap (consistent with waiting
on `bar_k_local_ready`) and `WG1`'s marked `peer_pv` (`506 ns/block`) accounts
for ~19% of each turn (~81% unmarked gap), followed by the `3.46 / 2.55 µs`
split-KV `final_rescale` epilogue across `WG0` and `WG1`:

![SM90 H100 FlashMLA sparse FP8 intra-kernel trace timeline](docs/images/trace_flashmla_sparse_h100.png)

---

### Kimi KDA Decode (Option 1, Zero Source Edits)

Running Option 1 directly against SGLang's unmodified **255-GPR** Triton kernel
`fused_sigmoid_gating_delta_rule_update_kernel` (`B=64, H=8, HV=8, K=128, V=128`,
`grid=(4, 64, 8)`, `block=(32, 1, 1)` = `2,048` warps across `156` SMs):

```bash
python3 -m aiket trace \
  --kernel fused_sigmoid_gating_delta_rule_update_kernel \
  --range state_load=fused_sigmoid_gating_recurrent.py:271-280 \
  --range gating_norm=fused_sigmoid_gating_recurrent.py:324-446@4 \
  --range delta_and_out=fused_sigmoid_gating_recurrent.py:467@3-490@2 \
  --range state_store=fused_sigmoid_gating_recurrent.py:527@2-535 \
  --capacity 64 \
  --out-dir kda_trace_out \
  -- python3 run_kda_decode.py
```

Actual terminal output:

```text
AIKET Site Placement Preview (Source <-> SASS)
==============================================================================
Kernel : fused_sigmoid_gating_delta_rule_update_kernel   Sites : 8

[1] state_load start    (fused_sigmoid_gating_recurrent.py:271)        PC: 0x0090 (outside loop)
[2] state_load end      (fused_sigmoid_gating_recurrent.py:280)        PC: 0x1540 (outside loop)
[3] gating_norm start   (fused_sigmoid_gating_recurrent.py:324)        PC: 0x1c10 (loop: 0x1be0..0x80e0)
[4] gating_norm end     (fused_sigmoid_gating_recurrent.py:446 @4/4)   PC: 0x2bd0 (loop: 0x1be0..0x80e0)
[5] delta_and_out start (fused_sigmoid_gating_recurrent.py:467 @3/8)   PC: 0x2d40 (loop: 0x1be0..0x80e0)
[6] delta_and_out end   (fused_sigmoid_gating_recurrent.py:490 @2/2)   PC: 0x7d30 (loop: 0x1be0..0x80e0)
[7] state_store start   (fused_sigmoid_gating_recurrent.py:527 @2/2)   PC: 0x80f0 (outside loop)
[8] state_store end     (fused_sigmoid_gating_recurrent.py:535)        PC: 0x8c00 (outside loop)

kda_decode: B=64 H=8 HV=8 K=128 V=128 out=(1, 64, 8, 128) nans=0
AIKET Standalone Trace Summary
==============================================================================
Kernel         : fused_sigmoid_gating_delta_rule_update_kernel
Active warps   : 2048   Anchored SMs : 156   Effective SM clock : 2300.19 MHz
Events / Ranges: 16384 / 8192   Unmatched : 0   Overflow warps : 0

Phase Latencies (calibrated SM clock -> ns)
Phase                      Count        Min        p50        p95        Max   p50 cyc
--------------------------------------------------------------------------------------
state_load                  2048     763 ns    3542 ns    5889 ns    9361 ns      8211
delta_and_out               2048    1590 ns    2812 ns    5476 ns    8589 ns      6452
gating_norm                 2048     175 ns    1954 ns    3858 ns    5791 ns      4508
state_store                 2048     263 ns     622 ns    2336 ns    4682 ns      1430

Top 5 Slowest Instances
Phase                    Duration   Cycles   SM CTA          Warp  Payload
--------------------------------------------------------------------------
state_load                9361 ns    21410   17 1,9,4           0        0
state_load                9260 ns    21201   93 1,42,4          0        0
state_load                9186 ns    20946   27 3,53,3          0        0
delta_and_out             8589 ns    19731   31 3,61,3          0        0
state_load                8571 ns    19621   34 2,5,4           0        0

Payload summary: 1 unique values (min=0, max=0, total=8192)
```

Even at the hardware maximum **255 GPRs** (`GPR: 255 -> 255 (+0)`), AIKET
instruments all 156 SMs (`16,384` events, `8,192` ranges, `0` unmatched) with
zero edits to Triton source—exposing both **2-wave occupancy** (8 resident
CTAs/SM with ~0.4 µs Wave 1 launch turnaround) and the dominant **HBM
`state_load` tail** (`3.54 µs` p50, reaching `9.36 µs` on `SM17 S0` vs `622 ns`
L2-buffered `state_store`). Run `aiket export kda_trace_out -o kda.pftrace` to inspect
the per-warp timeline in [Perfetto UI](https://ui.perfetto.dev).

![SM120 KDA Triton intra-kernel trace timeline](docs/images/trace_kda_triton_sm120.png)

---

## Buffer Sizing, Overflow Modes & Useful Subcommands

### Choosing `--capacity` and `--overflow-mode`

- **`--overflow-mode stop` (default):** High-speed **linear writer** (no
  device-side bounds clamping). Set `--capacity` (default `128` in `trace`, `64`
  in `splice`) ≥ the maximum number of events a single warp will emit:
  `2 × (range iterations) + (mark/point count) + 2 × (sync anchor count)`.
- **`--overflow-mode ring`:** Fixed-size circular buffer per warp (uses 1 extra
  UR and 1 extra UP, zero extra GPRs). Required for long or unbounded loops
  whose event count exceeds `--capacity`. Retains the latest `--capacity`
  records per warp; a range split across the wrap boundary is reported as
  unmatched.

### Common CLI Recipes

```bash
# Circular ring buffer for long or unbounded loops
python3 -m aiket trace --cubin U.cubin --source kernel.cu \
  --overflow-mode ring --capacity 128 --out-dir ring_out -- ./my_app

# Explicit payload register binding (--source or --range/--mark/--sync only; R0..R254 / UR0..UR62)
python3 -m aiket trace --cubin U.cubin --source kernel.cu \
  --payload qk_gemm=UR4-1 --out-dir pay_out -- ./my_app

# Allow extra static GPR headroom if a kernel has no dead scratch GPR at a site
# (rejected on kernels using dynamic register reallocation via USETMAXREG)
python3 -m aiket trace --cubin U.cubin --source kernel.cu \
  --extra-registers 4 --out-dir reg_out -- ./my_app

# Re-render terminal summary from a saved trace (show top 10 slowest instances)
python3 -m aiket show mla_trace_out --top 10

# Align and merge multi-GPU / multi-rank traces onto one Perfetto timeline
aiket merge rank0 rank1 -o merged.pftrace --summary merged_summary.json
```

For step-by-step control, the same pipeline is available as individual
subcommands: `match`, `splice`, `profile`, `decode`, `show`, `export`, and `merge` (run
`python3 -m aiket <subcommand> --help`).

---

## Scope & Known Limits

- **Supported architectures:** SM90 (Hopper) and SM120 (Blackwell). Per-ISA
  encodings, constant-bank layouts, hazard rules, and toolchain notes are
  documented in [docs/isa_notes/README.md](docs/isa_notes/README.md)
  ([SM90](docs/isa_notes/sm90.md), [SM120](docs/isa_notes/sm120.md)).
- **Control flow & relocations:** Direct branches, loops, `BSSY`/`BSYNC`/`BREAK`,
  internal `CALL.REL.NOINC`/`RET.REL.NODEC`, and `.nv.constant2` table-backed
  `BRX` are supported. Unmodeled indirect jumps (`BRXU`/`JMX`, non-table `BRX`)
  and external `.rela.text` device calls are explicitly refused.
- **`regs=255` cubins under `nvdisasm --print-life-ranges`:** CUDA 13.0/13.2
  `nvdisasm --print-life-ranges` fails on cubins declaring exactly 255 GPRs
  (`Invalid register count : '255'`). AIKET's static analyzer (`parse_listing`)
  handles qualified SM90/SM120 instructions directly without `--print-life-ranges`
  (as in the Kimi KDA showcase above); see [docs/isa_notes/sm120.md](docs/isa_notes/sm120.md)
  for ISA details.
- **Scientific scope:** Binary fidelity measures instruction and register
  preservation, not unbiased phase timestamps or tensor-core busy-time accuracy.
  The [H100 comparison](README.md) reports kernel duration and tracing overhead for one workload.

---

## Advanced: Official IKET SDK Optimization Path (`U + M -> A`)

If you are optimizing an existing official IKET SDK 4.6.2 collection pipeline
(retaining official IKET collection, record formats, and `run-iket`
postprocessing instead of using the standalone backend):

```bash
python3 -m aiket U.cubin M.cubin sites.json -o A.cubin
```

- Start with the minimal [CUDA C++ affine example](examples/affine/README.md) or
  the [FlashMLA example](examples/flashmla/README.md).
- To substitute `A.cubin` into an embedded AOT CUDA Graph or CuTe DSL launch,
  use `aiket::replace_kernel` in [include/aiket/graph.hpp](include/aiket/graph.hpp)
  or `bind_transformed_cute` in [aiket/cute.py](aiket/cute.py).
