# Getting Started

> Quick CLI & workflow reference. For the structured 11-chapter specification
> (goals, profiling workflow, timing and overhead model, diagnostics, probe
> site contracts, buffering, patching, schemas, CLI, troubleshooting, and
> verified benchmarks), see the [AIKET Reference Manual](docs/manual/index.md).
> For a chapter-by-chapter tutorial on how AIKET works under the hood
> (ELF/`-lineinfo`, SASS liveness & hazards, SM-clock splicing, CUPTI injection,
> `.pftrace`, and Coding Agent loops), see the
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
- **Toolchain:** Python ≥ 3.10, a C++17 compiler (`g++` or `c++`), the CUDA
  driver (`libcuda.so.1`) and CUDA Toolkit (`nvdisasm`, `cuobjdump`, CUPTI
  headers and `libcupti.so`). Each run checks the compiler and CUPTI paths
  to select a cached injector. Builds are published atomically. Install
  `libstdc++.a` for your compiler to isolate the injector from older C++
  runtimes loaded by applications such as PyTorch.
- **Install:**

```bash
python3 -m pip install -e .
```

The installed `aiket` command and `python3 -m aiket` accept the same arguments.
Use `aiket --help` for the command list and `aiket trace --help` for trace options.
The wheel installs the CUDA marker headers in the Python package at
`aiket/include/*.cuh`. To locate the include directory for your compiler, run
`python3 -c "from importlib.resources import files; print(files('aiket') / 'include')"`.

> **For line and marker resolution:** Compile target CUDA kernels with `-lineinfo` (Triton
> emits `-lineinfo` by default). For Hopper WGMMA/TMA kernels use `-arch=sm_90a`
> (or `-arch=sm_90` for general Hopper); on Blackwell use `-arch=sm_120a`
> (or `-arch=sm_120` for general SM120 kernels).

---

## Choose a tracing mode

These options use the SASS splicer. To compile the recorder directly
into CUDA C++, see the [nvcc source recorder](#nvcc-source-recorder).

| Mode | Source edits? | Extra compile? | Best for |
| :--- | :---: | :---: | :--- |
| **Automatic tracing (default)** | None | None | Unmodified kernels with or without line information |
| **Option 1: Source line ranges (`--range` / `--mark`)** | None | None | Triton Python kernels, third-party CUDA / FlashInfer cubins |
| **Option 2: Zero-intrusion CUDA macros (`aiket_markers.cuh`)** | Lightweight macros | None (single `U.cubin`) | Your own CUDA C++ kernels (recommended) |
| **Option 3. Numbered AIKET sentinels (`--marked`)** | Explicit marker IDs | Companion `M.cubin` | Offline site and payload matching against `U.cubin` |

Each SASS frontend resolves sites to the same `sites.json` format. For an
existing plan use `--sites sites.json`. Run `--dry-run` with `--cubin U.cubin`
to inspect the half-open SASS ranges, opcode counts and warnings about
async issues without a wait. Check the actual placement in `patched.json`
if the splicer shifted a requested site. Static counts describe the code
between endpoints. Executed paths and completion depend on the workload.

AIKET reads a supplied plan without rewriting it. Offline, omit `--kernel` to
use the plan's symbol or supply the exact same symbol. During runtime capture,
`--kernel` may be a substring. AIKET checks the full intercepted symbol against
the plan before splicing. Use `--payload` with line or macro selection. For
`--sites` or `--marked`, specify bindings in the reviewed plan instead.
Use `aiket match U.cubin M.cubin -o sites.json` to generate one for review.

---

### Automatic tracing

Start with the target symbol and the original workload. If the SASS frontend
finds AIKET macros in readable sources referenced by line information, it
uses them (128 records per warp). Otherwise it selects a skeleton (1024).
Malformed or ambiguous markers still fail. An explicit site source or
`--capacity` takes precedence. Offline and intercepted cubins share this logic.

```bash
# No site flags needed. The capture prints its own summary.
aiket trace --kernel my_kernel -o work -- python3 run_workload.py
aiket show work --brief

# Inspect sites.json, the SASS preview and the verified splice without launching a kernel.
aiket trace --cubin U.cubin --dry-run --out-dir preview

# Trace the same cubin with a smaller probe budget.
aiket trace --cubin U.cubin --auto skeleton --max-auto-ranges 4 --out-dir smaller -- ./launcher

# Intercept a JIT launch and record warp entry and exit only.
aiket trace --kernel my_kernel --auto cta --out-dir lifetimes -- python3 run_workload.py
aiket show lifetimes
```

Only the implicit skeleton can remove a range on a local record allocation
failure. It drops dependent async histories together, retaining independent
bindings. A missing UR or UP for record bounds triggers a fresh check of
the 32-byte lifetime layout. Unsupported instruction effects, unsafe control
flow or unavailable header resources still fail. Selection happens before
execution without replay, added GPRs or moved boundaries. Check
`patched.json` for the emitted IDs (possibly sparse), `auto_selection`
and warnings. The offline `sites.json` describes the original proposal.

`show` groups complete CTA histories within each launch by the observed
counts of each non-SYNC site per local warp. The counts can include retries.
They do not establish equal useful work. `work_groups` lists coverage, ties,
the latest complete exits, and duration and entry differences against the
other group members. The latest exit with a hit can differ from the last
exit overall. `cta_work.equal_work_tail` retains its historical range-count
definition. The SM activity percentage uses the observed peak as denominator.
For complete lifetime coverage, `launch_tail.largest_exit_gap` describes
the widest positive spacing between adjacent CTA exits. Tied maxima leave
`later_ctas` unknown. An exit gap can also reflect launch order or multiple
waves. It does not identify a stalled phase. Inspect `latest_ctas` in
`--brief` or raise `--top` for more examples.
For unfiltered launches, `launch_tail.exit_ctas` counts the CTAs with all
warp lifetimes and a consistent SM. Exit quantiles and `last_exit_ctas`
use that population. Partial or mixed-SM CTAs can still contribute valid
individual warp observations. Missing lifetimes or a mixed SM suppress
the largest-gap estimate.

Use `aiket show work --brief --work-sites 1,2` to regroup a single raw
capture using IDs verified in its site table. Use
`aiket show work --async --brief` for a selected SM90 CTA when bindings
exist. Pass `representative_visit` (nearest the median) or `max_wait_visit`
to `--visit` with the same CTA and bindings. These queries only
read existing records. Older complete directories can be analyzed in place.
Filtered or standalone summaries cannot recover missing event histories.
After overflow or ring wrap, `suggested_capacity` is a trial size for a
separate run. Verify coverage again. AIKET never relaunches the target to
size its trace buffer.

Both `trace.bin` and its `.gz` archive are readable in a capture directory.
For one rank of a multi-GPU capture, pair the rank's `launch_TAG.json`
with `aiket show OUT/ranks/trace_TAG.bin.gz --brief` (or its uncompressed
file). This same path accepts `--async` or `--work-sites`. Keep the
directory's `patched.json` in place. When both files exist for the same
tag, directory queries prefer the uncompressed version.

All automatic modes require `nvdisasm`. Use an explicit mode to bypass
marker discovery and request a specific layout.

- **`--auto` or `--auto skeleton`** picks up to three loops by exclusive
  work, or straight-line work when no substantive loop is available. The
  default budget is eight ranges (16 sites), adjustable from 1 to 31.
  On SM90, complete sets of WGMMA commit/wait and TMA issue/wait sites
  take priority within that site budget. The remaining sites cover work ranges.
  `loop0_mma_0` labels a matrix work span, `body_wait_0` a wait outside loops.
  For kernels without reachable MMA, TMA, LDGSTS or LDSM instructions,
  contiguous arithmetic runs such as `FADD` followed by `FFMA` are also
  candidates. A straight-line `LDG → FADD → FFMA → STG` can yield
  `body_mem_0`, `body_arith_0` and `body_mem_1`. Integer operations such as
  `IMAD` and `IADD3` may compute addresses. Check the instructions before
  interpreting the interval as application math.
  The suffix counts all candidate spans in PC order, so lowering the budget
  can leave gaps in the numbering. Read `auto_resolution` in `patched.json`
  for loop bounds, opcode counts and the nearest source location when available.
  A range around async issue can end before completion.
  The splicer keeps the exact verified endpoints. If scratch registers are
  unavailable, try `--auto cta`. Repeated visits consume capacity. Check
  overflow and fidelity in the summary.
- **`--auto async`** dedicates up to 63 sites to SM90 WGMMA and TMA
  observations. See [Async waits and slot reuse](#async-waits-and-slot-reuse).
- **`--auto cta`** uses just the 32-byte entry and exit header per warp.
  Inspect `launch_tail` and `cta_work.co_residency_peaks`.
  Interior activity metrics such as `active_ctas` are `null`. Comparisons
  with interior traces retain launch and tail metrics and omit activity deltas.
  Skeleton mode warns and falls back to lifetime capture if it finds no safe
  ranges. Binary safety checks still apply.

### Experimental probe scheduling

`trace` and `splice` default to `--probe-schedule immediate`. To compare
writeback schedules on SM90, keep the original cubin and sites fixed.

```bash
aiket trace --cubin U.cubin --auto --dry-run -o preview
aiket trace --cubin U.cubin --sites preview/sites.json --capacity 1024 \
  --probe-schedule deferred -o deferred -- ./launcher
aiket trace --cubin U.cubin --sites preview/sites.json --capacity 1024 \
  --probe-schedule interleaved -o interleaved -- ./launcher
```

With `deferred`, AIKET keeps two clock reads at their resolved boundaries
and writes both records in order after the second read. `interleaved`
also packs the second timestamp between the first store and its source
wait. This can shift work into the following region. Check the
[enclosing interval](docs/LOW_PERTURBATION_PLAN.md#3-evaluate-local-perturbation)
and [paired kernel timings](#measurement-perturbation) before drawing a
performance conclusion.

If a deferred CTA barrier can still reach the second clock, a probe
store can absorb a wait that the original program would encounter later.
For eligible arithmetic pairs, both optional schedules can leave the
stores until after the original blocking `NOP`. This requires a
straight-line continuation with unchanged scratch registers, predicates
and store slot. See the [controlled H100 measurements](docs/LOW_PERTURBATION_PLAN.md#deferred-cta-barriers).

The splicer pairs adjacent sites in original PC order. Each clock and its
guard need a free GPR and predicate from that sample through writeback.
The second clock can reuse a register released after the first sample.
Both values must coexist at writeback. Besides
straight-line register arithmetic, SM90 can carry a timestamp from a dense
BF16 HGMMA with both operands in shared memory (SS) through the final
commit of a straight-line sequence. If the second clock is just before
the last HGMMA and the next boundary is unmarked, both writes can go
there without adding a clock. A commit alone does not release the
accumulator registers. The splicer preserves all requested observations.
Pairs cannot cross branches, side entries, explicit wait instructions,
fences or ordinary memory operations. A stored payload, SYNC, ring
recording or SM120 keeps the entire capture on immediate stores. The source
backend does not accept these experimental schedules.

The default is still `+0` GPR. A numeric `--extra-registers N` applies to
the entire static kernel and can be combined with either schedule. Check
occupancy separately for this manual override. For ordinary direct launches,
the [experimental Python API](docs/PROBE_REGISTER_PLAN.md#direct-launch-api)
can select an increase only after checking the loaded kernel's CTA capacity.
It also avoids adding a pair that moves a store past a potentially pending
scoreboard wait. The CLI accepts integers only.

For consecutive HGMMA instructions, first compare clocks before the first
and after the last instruction. This choice of sites is explicit. Keep
the confirming wait when interpreting completion. If the second clock
marks wait entry, the wait interval can include both writes.
Check [the HGMMA experiments](docs/HGMMA_PROBE_PLAN.md#5-h100-results)
before interpreting the order of competing warpgroups.

Check the **actual** pair count in the dry run, `show` or the report.
`patched.json` includes `probe_schedule.version = 1` for opt-in requests.
Each pair lists `site_ids` in execution order and `clock_pcs` and `store_pcs`
in the patched kernel. Each site retains its original observation PC and
counts the probe instructions physically inserted there. `fallback` maps
unpaired site IDs to reasons. Unsafe original sites still fail splicing.

### Option 1: Zero Source Edits — Trace by Source Line (`--range` / `--mark`)

Works for both **Triton Python** and **CUDA C++** without editing kernel source
code. AIKET uses `-lineinfo` to select candidate SASS regions
([aiket/placement/lines.py](aiket/placement/lines.py), [aiket/__main__.py](aiket/__main__.py)).

For line specs and stripped `AIKET_START` / `AIKET_END` markers, AIKET splits
regions at waits on other lines. Default starts and points skip setup hoisted
above an earlier line's barrier only along a straight-line path in the same
loop. With a branch or side entry, inspect the warning and select `@OCC`.
A default end uses the first matching region whose end PC follows the start.
If none qualifies, resolution fails. The preview shows both PCs. An explicit
`@1` pins the first region even when it precedes a barrier. Check `barrier_line_leak` for waits outside the
matched line interval. If a requested line has no SASS, use the nearby
opcodes and region counts in the error to choose another line.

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
`aiket trace` scans the source and uses `-lineinfo` to find nearby instructions.
A missing range start snaps forward and a missing end snaps backward within
the requested lines. The end probe normally follows the selected region.
Stripped point and sync macros search up to six lines forward, then up to six
lines backward. Explicit CLI point sites require a matching line. Inspect
the requested and matched lines and the surrounding SASS in `--dry-run`.
A source line alone cannot prove that a range includes an async wait.
The resolver accepts integer literals and supported loop induction variables
([aiket/placement/lines.py](aiket/placement/lines.py)).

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

### Option 3. Anchor numbered markers with a companion cubin

Declare explicit IDs from 1 through 63 in `aiket_markers.cuh`. For example,
place these calls around work inside a kernel in `attn.cu`.

```cpp
#include "aiket_markers.cuh"
AIKET_DECLARE_RANGE(1, 2, "qk_gemm");

// Inside the kernel, with kv in scope
AIKET_RANGE_START_PAYLOAD(1, kv);
// ... QK work ...
AIKET_RANGE_END(2);
```

Compile the same source twice. The companion image contains `pmevent.mask`
sentinels and site declarations. [The matcher](aiket/placement/match.py) uses them to
identify original PCs and payload registers. Only U is spliced for capture.

```bash
nvcc -arch=sm_90a -O3 -lineinfo -DAIKET_ENABLE=0 -I aiket/include -cubin attn.cu -o U.cubin
nvcc -arch=sm_90a -O3 -lineinfo -DAIKET_ENABLE=1 -I aiket/include -cubin attn.cu -o M.cubin
aiket trace --cubin U.cubin --marked M.cubin --out-dir attn_trace_out --dry-run
aiket trace --cubin U.cubin --sites attn_trace_out/sites.json --out-dir attn_trace_out -- ./run_attn
```

If any site needs review, the marked command writes candidate sites and
stops before splicing. Inspect flagged candidates and correct the plan before
using it. To generate just the plan, run `aiket match U.cubin M.cubin -o sites.json`.

---

## nvcc source recorder

Write the same markers once for both backends. From the checked-in
[MLA example](examples/mla_decode/mla_decode.cu), a range around the QK work
and a point after the loop look like this.

```cpp
AIKET_START("qk_gemm", kv);
// QK work
AIKET_END("qk_gemm");
// ... remaining stages and loop exit ...
AIKET_POINT("epilogue");
```

Use `--backend sass` (the default) to keep the compiled schedule and
resolve these markers through line info. Use `--backend source` to evaluate
a side-effect-free 32-bit CUDA expression such as `(tile << 8) | slot`.
If SASS cannot bind a requested payload, supply a verified `--payload`
override or explicitly choose source recording.

Run both from the repository root on Hopper. Both commands launch the same
application with the same original cubin.

```bash
src=examples/mla_decode/mla_decode.cu
build="nvcc -arch=sm_90a -std=c++17 -O3 --use_fast_math -lineinfo -I aiket/include -cubin $src -o U.cubin"
$build
aiket trace --backend sass --source "$src" --cubin U.cubin --out-dir sass_out \
  -- python3 examples/mla_decode/run.py U.cubin
aiket trace --backend source --source "$src" --cubin U.cubin --out-dir source_out \
  --nvcc-command "$build" -- python3 examples/mla_decode/run.py U.cubin
aiket show source_out
aiket report source_out -o source_out/report.html
```

Omit `--nvcc-command` when an ancestor of the source contains a
`compile_commands.json` with one matching nvcc invocation, or point to the
file with `--compile-commands PATH`. Use the original flags, working directory
and headers. Supply a direct nvcc command without wrappers or shell expansion.
`--dry-run` compiles a temporary CUDA copy and checks its argument layout
without launching the application. It prints the selected sites, payloads,
buffer capacity, build command and register counts.

AIKET assigns IDs in source order, inserts the recorder before early returns
and appends one pointer to the temporary kernel. The CUPTI injector supplies
the buffer and captures the last matching direct launch. Each stream has
separate storage. The compiler can change the schedule, resource use and
floating-point rounding. Compare outputs against the original and judge
performance on uninstrumented builds.

The source backend currently targets direct calls in one
`extern "C" __global__ void` kernel in a single CUDA file. Use whole warps
and at most 63 static marker calls. Use direct Driver API launches.
Conditional preprocessing inside the kernel, marker wrappers, templates,
JIT and CUDA Graph replay are outside this path. Lane 0 records its own
progress. An early return closes its clock lifetime but leaves an unfinished
range unmatched. Stop mode counts one slot per ordinary event and two for
an optional `AIKET_SYNC("middle")`. Entry and exit already calibrate the
SM clock against the global timer without a grid barrier.

Two consecutive standalone statements such as `AIKET_END("qk");` followed by
`AIKET_START("softmax", kv);` can share one SM clock read. Both events keep
their IDs and consume one slot each. A zero gap here means the recorder used
a common boundary. It says nothing about when asynchronous work completed.
Sharing requires a payload-free end and a start with no payload, a simple
identifier or a decimal integer. Intervening work, explicit syncs and
unbraced conditional ends keep separate readings.

### Advanced use with a caller-owned buffer

Explicit IDs and `AIKET_TRACE_SCOPE` remain available for applications that
manage their own buffer and launch the recorded image directly without CUPTI.

Save the following as `source.cu`. Place one scope in the kernel body before
any early return. Use the explicit-ID macros with IDs 1–63 unique across
the cubin. Keep payload expressions free of side effects.

```cpp
#include "aiket_markers.cuh"
AIKET_DECLARE_RANGE(1, 2, "square");
AIKET_DECLARE_PAYLOAD(1);

extern "C" __global__ void square(float* values, void* trace) {
    AIKET_TRACE_SCOPE(trace);
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    AIKET_RANGE_START_PAYLOAD(1, index);
    values[index] *= values[index];
    AIKET_RANGE_END(2);
}
```

Compile and run from the repository root with CuPy installed. Use the same
grid, block and cubin for allocation and launch. Each launch needs a zeroed
buffer and a new output directory.

```bash
nvcc -std=c++17 -arch=sm_90a -O3 -I aiket/include -DAIKET_SOURCE_CAPACITY=2 \
    -cubin source.cu -o source.cubin
python3 - <<'PY'
from pathlib import Path
import cupy as cp
from aiket import SourceTrace

image = Path("source.cubin").resolve()
trace = SourceTrace(image, grid=(32, 1, 1), block=(128, 1, 1))
buffer = cp.zeros(trace.nbytes, dtype=cp.uint8)
values = cp.arange(4096, dtype=cp.float32)
kernel = cp.RawModule(path=str(image)).get_function("square")
kernel(trace.grid, trace.block, (values, buffer))
summary = trace.save("source_trace_out", buffer.get().tobytes())
assert summary["total_ranges"] == 128
assert summary["overflow_warps"] == summary["unmatched_events"] == 0
cp.testing.assert_array_equal(values, cp.arange(4096, dtype=cp.float32) ** 2)
PY
aiket show source_trace_out
aiket export source_trace_out -o source_trace_out/trace.pftrace
```

Declare each manual payload site with `AIKET_DECLARE_PAYLOAD(id)`. The named
source backend generates these declarations automatically. A payload-free
site cannot identify a slot, even if the raw record contains zero.

Use whole warps per block. Lane 0 records its own progress and 32-bit
payload (zero by default). It cannot see paths taken only by other lanes.
Each warp samples `%globaltimer` and `%clock` at scope entry and exit,
including normal C++ returns. These pairs calibrate each SM offline without
a grid barrier. Ordinary events read only `%clock`. Use raw cycle differences
for local durations. Cross-SM timestamps are estimates subject to timer
quantization, sampling skew and clock changes.

Capacity counts 8-byte slots per warp in stop mode. Each range needs two
slots. A point needs one. Keep adjacent ordinary readings within 2^26
cycles, including the gap from entry. For long gaps or additional calibration,
declare `AIKET_DECLARE_SYNC(3, "middle")` and call `AIKET_SYNC_ANCHOR(3)`
at the desired boundary (two slots). Use the existing `aiket.load_trace`,
`show`, `report` and `export` readers. The `backend` in `patched.json` is
`source_sm_clock` for the source recorder and `standalone_sm_clock` for SASS.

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

The summary includes `clock_summary` (anchor coverage and drift where
resolvable), `launch_tail` (observed SM activity and last-exiting CTAs)
and `visit_dynamics` (first, interior and last cycles by site pair and
warp role). Repeated-visit statistics require at least three visits and
exclude truncated histories. Check partial observation reasons and clock
coverage before comparing CTAs. Use NCU for device-level counters.

```bash
aiket show trace_out
aiket export trace_out -o trace.pftrace
aiket export trace_out --cta 0,0,0 --sm 7 --json cta.json --include-events
```

Open `trace.pftrace` in [Perfetto UI](https://ui.perfetto.dev). Use
`-o trace.pftrace.gz` for compressed output. To write `trace.pftrace` during
capture, add `--pftrace` to `trace` or `profile` before the target command.

### Reading a pipeline and comparing captures

```bash
aiket show trace_out --pipeline
aiket show trace_out --pipeline --cta tail
aiket show trace_out --pipeline --cta 0,0,0 --warps 0,4,8 --window 2000:9200 --width 72
aiket compare trace_out candidate_out --label-a stock --label-b tuned
aiket compare trace_out/summary.json candidate_out/summary.json --json
```

Summary schema 2 adds `fidelity`, `cta_work` and register counts. Check
`incomplete` records for lost events or lifetimes and `caution` for backend,
clock, site or register changes. Even `ok` cannot establish probe overhead.
A CTA is active when a warp with a valid lifetime recorded a range. Only
an unfiltered capture with zero paired ranges uses non-sync events as
evidence of activity. A filtered subset with no ranges cannot establish
mark-only mode. Tail peers exclude the selected CTA and match its exact
valid range count. Equal counts need not mean equal work. CTAs spanning
multiple SMs are excluded from per-SM loads and invalidate co-residency
peaks. Check fallback calibration segments even when every SM has a fit.

The pipeline needs a single capture directory. It selects the upper median
active CTA by duration, or the latest active exit with `--cta tail`. The
default lanes represent distinct phase sequences within each four-warp
group, up to eight lanes. Cycle zero is the first recorded range start
across the CTA. The window is half-open. Long loops zoom to repeated work
near the middle. Each column samples its midpoint, so short intervals may
disappear. Blank cells indicate unmarked time. The HTML **SM cycles**
view shows exact intervals, with pan, zoom, site IDs on hover and
click-through to the existing selection token. Both views refuse a CTA
with mixed SM clocks or ambiguous 26-bit event clocks. Record SYNC anchors
on each warp so every gap from entry through exit is below 2²⁶ cycles.
Automatic CTA selection always uses the full capture.

`aiket compare` accepts single captures or individual rank summaries.
For a merged multi-GPU summary, extract the desired object from `ranks`
first. A filtered summary triggers a warning and omits subset-derived
launch and tail measurements. Its phase statistics describe the selection.
Comparison uses B − A and matches phase names, ordered by absolute change
in p50 cycles. Percent changes are undefined for a zero baseline. Check
visit counts, instrumentation and effective clocks before interpreting
changes. Use uninstrumented benchmarks to measure performance.

Two captures are comparable when both ran the same kernel symbol. Otherwise
the command prints **NOT COMPARABLE** with the reason and shows both sides
without deltas. After a change that renames the symbol, such as a new
template argument, state that both are versions of one kernel with
`--same-kernel`. With `--json`, `comparability.comparable` says which case it
is. Every delta is null when it is false. Each phase row also says
whether the static `instructions` between its probes are the same, and
grades each side in `grade_a` and `grade_b`.

**Compare** in the viewer follows the same rule. It starts from the pass on
the screen, and A and B name every open pass and rank. Warnings about either
capture stay above the numbers. Kernel times are left out when a side does
not hold the whole launch, such as an export of one CTA.

### Local timeline viewer

```sh
aiket ui
aiket ui run_a run_b --no-open --port 8765
aiket ui sparse stages fine --combine --task-key tile_idx
```

The first command starts a loopback server and opens a browser. Leave it
running while you work. Drop one or more capture folders into the page, or
use **Open folders**. A parent directory can contain several captures.
Each run opens in its own tab. Switch tabs to revisit a time window or a
pinned warp. Refreshing the page discards dropped files and reopens only
the directories on the command line. Stop the server with Ctrl+C.

* A capture contains `patched.json`, `launch.json` and `trace.bin` or
  `trace.bin.gz`, with optional `pm.json`. For multiple ranks, drop the root
  containing `patched.json` and `ranks/`. The browser sends the capture files
  to the local decoder. Temporary copies are removed after decoding. Use
  trusted captures. No CUDA installation is needed on the viewing machine.
* The decoded result stays in `$XDG_CACHE_HOME/aiket/decoded`, or
  `~/.cache/aiket/decoded`, so the next open is fast. It is reused only
  while the capture, the decode options and the AIKET sources are unchanged.
  The cache holds at most 2 GB. A damaged entry is decoded again. If the
  folder cannot be written, the viewer says so and decodes at every open.
  Use `aiket ui --no-cache` to bypass it.
* **Reconstruct passes** opens a new tab for the selected runs, starting
  with the fewest recorded events. Check that the binary, launch and input
  are the same. The viewer checks saved binary identity and geometry. It
  cannot verify the input. For a dynamic work queue, select the payload
  markers carrying the work ID, and optionally enter end PCs before an
  epilogue. Without a key, comparison stays within the same rank, CTA and
  local warp. **Edit matching** lets you change the selection and load
  `NAME=0xPC-0xPC` labels as a JSON list, a decimal work-ID dictionary, or a
  `{"roles":{"4":"Compute"}}` mapping. See [warp tasks](#warp-tasks-across-profiling-passes)
  for what the striped projections can establish.
* The third command opens a joint view in the order given. Task and async
  options apply to the startup directories. With no startup paths they
  become defaults for dropped raw captures.
* For frequent use, predecode a trace once with
  `aiket report sparse --pass fine --task-key tile_idx -o run.aiket.jsonl.gz`.
  Reopen it with `aiket ui run.aiket.jsonl.gz`. **Open trace files** accepts that compressed data or a recent AIKET HTML
  report. The worker reads the report's JSON records without executing its
  scripts. The separate `export --ui-json` format targets external frontends.
  Open `.pftrace` in [Perfetto](https://ui.perfetto.dev).

The page is one window. The tree is on top and the details of your selection
are below. Clicking an interval never scrolls, zooms or resizes the tree.
Drag the divider to resize the details, or choose **Hide**.

**Findings** are the first rows of the tree. Each one is a single recorded
interval, SM or CTA whose time is furthest above the median of this launch.
The number is that excess and its share of the launch. It is not a cause and
not a saving. Click a row, or press **N** and **Shift+N**, to open its warps
and its evidence. A kind without a finding says whether it was checked. A kind
that the code of this kernel can never show is left out.

In many kernels every CTA is equally slow, and nothing stands out. The rows
then list the code between two probes that takes the most warp time, with its
share. Each bar is the longest such interval. With findings, one line named
**Most warp time** lists the same code. A share is no saving either.
**Incomplete records** means that some warps filled their buffer. Capture again
with a larger `--capacity` before you read an absence as good news.

| Finding | Meaning | Needs |
| --- | --- | --- |
| Late CTA | Exits well after the median CTA | Warp lifetimes |
| Idle SM | Holds no CTA while the median SM still has work | Warp lifetimes |
| Long wait, or Long wait or TMA | A wait far longer than the median CTA's longest one. The second name means that the code also issues transfers | Adjacent probes around a wait, such as `--auto async` or `--sync` |
| WGMMA gap | No WGMMA window on the CTA for unusually long. Other math can run in the gap | `--auto async` |

**Color** is the kind of work: compute, data movement, wait / sync, control,
other or unknown. It comes from the SASS between two probes and never from a
phase name. A collapsed SM or CTA row stacks the share of warp time of each
kind, and stays empty where no probe covers a warp. Point at it for the
percentages. When many CTAs run on an SM at once, its row adds them up, so its
height shows how full the SM is. Confirmed WGMMA windows are blue even while
the warps wait for them. In the overview each SM is one line with the color of
its largest share, and a smaller share is paler. **Texture** is how far to trust the interval. Solid is measured.
Hatched is bounded: a probe sits a few instructions away, or a barrier or
scoreboard wait moved slightly. A dashed outline means that the time cannot
be attributed to the code between the probes. Collapsed rows show no grade. Open a CTA for it. The grade does not say how much
the probes slowed the kernel. **Not graded** means an older file. Export it
again.

Use **W** and **S** to zoom, **A** and **D** to pan, **F** to frame the
selection, and **0** or **Home** to reset. Drag to measure a time window, or
drag with Shift or the middle mouse button to pan. The wheel scrolls the
tree. **Esc** clears the selection. Use **/** to find an SM, CTA or warp, for
example `SM 26` or `CTA 58,0,0 W4`. Pin rows to keep them in view, also in the
other passes and ranks of the trace.

**Export figure** draws a paper or slide figure of a selection, a finding, a
measured or visible window, or a whole CTA, as SVG with editable text or PNG at 3x. Its
caption states the window, what the colors mean and the trust of the capture.

### Interactive report

Run `aiket report trace_out -o report.html` and open the file locally.
The file contains a launch index, one block of events per recorded CTA and
a shared instruction table per profiling pass. It needs no server. Use `--title "Run A"` to
label a capture for a talk. The page is the same as in `aiket ui`, without the
trace tabs. The **Trust** button shows the original kernel symbol, coverage
warnings and any paired timings.

1. The **GPU map** tab shows one lane per observed SM. Choose **Warp tasks**
   to follow the same local warp number across all SMs. Click a colored
   interval to inspect that CTA and its clocks. Other choices include CTA
   lifetimes, the union of recorded ranges, or WGMMA windows from the first MMA marker
   to the latest confirming warp return. The curve counts overlapping CTAs,
   averaged within each pixel column. Neither the curve nor the windows
   measure physical Tensor Core utilization. Click a lane or drag a window
   to inspect a CTA. Scroll to zoom and use Shift + scroll to pan.
2. **Longest gap** selects the largest internal gap between merged WGMMA
   windows in a single recorded CTA. The arrows step through gaps by length.
   For the linked TMA transfer with the largest wait overlap, the report
   shows the union and intersection of its recorded waits inside that gap.
   **Trace wait** follows the dependency. Overlap alone cannot establish
   the cause of a gap, other CTAs' activity or recoverable latency.
3. In the tree, expand an SM and then a CTA to see all its warps on a
   shared axis. Multiple CTAs can stay open. When CTAs overlap on an SM,
   click the stripe at the time of interest to choose the resident CTA.
   Drag to select a time range and press **F** to zoom.
   In the **CTAs** tab, select an SM and sort its CTAs by entry, duration
   or exit. An asterisk marks partial records. **All ranks** compares captures
   relative to each rank's first recorded warp. **Exit detail** magnifies
   the tail. The aligned starts cannot establish cross-device event order.
4. In the **CTA timeline** tab, gray shows the lifetime. **Tasks** partitions
   successive probe reads. **Probes** restores explicit ranges and point
   markers. Blue MMA-to-commit
   intervals bracket submission when the corresponding markers are available.
   Missing records and lifetimes without interior events have distinct labels.
   Use **SM cycles** for a common cycle axis within a single SM. The SM button
   opens that SM's CTAs. `--cta X,Y,Z` exports a subset only.
5. Click an interval or drag within one warp to inspect the enclosing
   samples in **Clocks**, **SASS** and **Dependencies**. **Expand SASS** shows the patched clock reads and stores at
   both boundaries. Use **Jump to A** and **Jump to B** to inspect the
   intervening static SASS for a forward interval. An isolated point has
   one reading. **At cursor** selects among overlapping visits. Follow
   a register link to its local definition or a confirmed async
   link to another warp. **Inspect wait** also works for waits bound to two
   separate marks. The report uses automatic bindings when present.
6. For SM90 dense BF16 WGMMA, select a hatched interval in **WGMMA completion bounds**
   or use **Group** and **Focus group**. Follow the four first MMA markers,
   commits and confirming returns. Clicking a wait highlights only the groups
   it confirms. **At cursor** distinguishes overlapping occurrences.

Hatching bounds the possible **end** of a group's computation. Its width
expresses uncertainty. For example, eight `64×128×16` MMAs need 512
peak-equivalent cycles at the assumed H100 rate of 4,096 FLOP/SM/cycle.
The report counts each collective once. After a partial wait, it also shows
how much work could remain after accounting for groups already due.
Cycle zero is the CTA's first recorded event when these bounds are present.
See [WGMMA execution](docs/WGMMA_EXECUTION_PLAN.md) for the assumptions.

Use `--auto async` to capture these boundaries. A supported first MMA,
original SASS and a confirming wait are required for a bound. Missing
markers or inconsistent times leave the estimate unknown. Confirmed
dependencies remain available. A subset or an SM with several CTAs shows
local evidence only. The report makes no claim about shared SM activity
in those cases.

#### Tensor activity and WGMMA

Each WG row identifies the four issuing warps. **Tensor active** is the
device-wide PM metric. For a full launch with a compatible single-pass
Tensor Active counter and resolved SM90 BF16 groups, **WGMMA / µs** bins
each group's original SASS operation count once at its earliest first-MMA
probe across the four warps. It includes only confirmed groups with bounds.
Submission and execution can span several bins. The rate cannot establish
physical Tensor Core assignment or the fraction of cycles each WG kept busy.

Click either row to inspect a sample, then use **Inspect group** to open
one example and its clocks. Choose 5 or 15 contiguous samples for a
duration-weighted activity average. **Clock sensitivity** counts operations
inside the window after shrinking or expanding both outer edges by the PM
anchor uncertainty. It excludes other uncertainty such as probe overhead
and the time between the marker and the actual operation. Within a narrow
warp window, the hardware counter can be too coarse to order events.

#### Warp tasks across profiling passes

Start with `--auto async` for supported asynchronous operations. Use the
original SASS and source to identify the remaining work. Keep common
boundaries in each layout, then add `--range`, `--mark` or explicit sites
in separate captures. For example, bracket a reduction, an exponential
sequence and the update of an accumulator. Reuse the same original binary,
launch geometry, input and workload. Check output correctness in every pass.

```sh
aiket report fine --pass stages --pass sparse --task-key tile_idx \
  --task 'Row max + shuffle=0x6700-0x6960' \
  --task 'PV rescale + pack=0x6f00-0x72b0' -o tasks.html
```

The names and PCs above illustrate one binary. Use the **resolved original
PCs** of adjacent events in your own capture. A repeated `--task` labels a
pair wherever it occurs. It adds no probes. Explicit labels take precedence
over the innermost recorded range and static classification. **Breakdown**
counts each adjacent interval once from the first to last probe of the
selected warp or task. Click the warp number to switch rows, or a task name
to inspect its longest interval. Static SASS counts include predicated
instructions. Mixed regions containing `MUFU.EX2` can include reductions,
conversions, stalls and probe overhead. The elapsed time cannot isolate
the latency of one opcode.

* Each `--pass` adds another capture of the same work. The comparison uses
  the saved original binary identity, rank, CTA, local warp and the sequence
  of common original PC and phase pairs, including repeated visits. Without
  a work ID, matching is structural. Check the input and scheduling policy
  independently. A changed path can still support per-pass distributions.
  Warp role labels from `--async-plan` apply across layouts. Its site
  bindings apply only to the first capture. Each additional pass reads
  its own saved asynchronous bindings.
* For dynamic queues, place one payload-bearing mark at the start of each
  task. Pass its name as `--task-key`. Repeat the flag if different warp roles
  observe the ID at different sites. The payload must uniquely identify
  the work per rank and local warp. The ID strip lists tasks in execution
  order. Click an ID or use **Locate** to follow that work across CTAs
  and SMs. The scope runs up to the next such mark or the end of that warp's
  events. If the warp switches to a separate epilogue, specify its recorded
  original PC with `--task-end 0xPC`. The boundary and subsequent events
  stay on the warp timeline, outside the preceding task. Add `--task-names
  names.json` for a display-only mapping such as `{"513":"Head 17 · Q31"}`.
  Matching uses the raw ID. Other payloads, such as buffer addresses, can vary. Missing or
  duplicate IDs, incomplete traces and differing shared paths prevent
  alignment. A CTA subset can omit the peer that received the work.
* **Across passes** starts each bar at its own left clock read and compares
  actual elapsed cycles. Click a segment to open that run's SASS. **Aligned**
  can refine a coarse interval when another run records more boundaries
  between the same two anchors. It uses the most finely split matching
  interval. Stripes show estimated positions from the other run's cycle
  fractions. Clicking a stripe returns to its measured source. Totals,
  device samples, selection tokens and dependency edges stay local to a run.

The clock window distinguishes immediate and delayed writebacks, a shared
clock read, packed stores and fallback schedules. Check the patched PC of
each clock and where its store occurs. Original PCs alone cannot establish
these positions. When the archived layout or disassembly is missing, the
window reports the available evidence. Measure final performance separately
with the original uninstrumented variants.

#### Hardware tracks

Add `--pm` to `aiket trace` or `aiket profile` when
collecting the launch. The report automatically reads `pm.json` or the
matching per-rank PM file. **Device counters** repeats these tracks in the
zoomed launch window. Hover to inspect a full metric name, sample interval,
value and clock anchor uncertainty. Empty sample windows remain blank.
Device activity can include concurrent work from other contexts.

The default set requests SM and Tensor active cycles, L2 sectors and DRAM
throughput as percentages of sustained peak. For NVLink, check whether
`nvltx__bytes.avg.pct_of_peak_sustained_elapsed` and
`nvlrx__bytes.avg.pct_of_peak_sustained_elapsed` are available in the
target device's single-pass metric set. Pass the **complete** comma-separated
set to `--pm-metrics` to override the defaults. Only byte rates in bytes
per second are converted to GB/s. A missing clock mapping or mismatched
device UUID leaves the hardware overlay unavailable.

New SASS captures with interior sites save original instruction text and
local register definitions in `patched.json` under `sass.version = 1`.
Select an instruction or its **Control** comment to inspect the original
128-bit word. Expand **Opcode, guard and operands** for the lower 105
bits. The [field reference](docs/isa_notes/sm90.md#1-instruction-word-and-control-fields)
describes which positions depend on the instruction form.

When the word and instruction family identify one entry in the
[generated tables](docs/DENVDIS_PLAN.md), the inspector shows its SM and
denvdis class. Otherwise it uses the saved fields. Re-export an existing
capture to see the new labels. No separate denvdis installation is needed.
The register links still use the dependencies recorded at splice time.

The optional `sass.encoding.version = 1` section records original words
and their static interpretation. Inspect a scoreboard wait to see possible
pending register reads and writes. A warpgroup wait lists its separate
limit on outstanding groups. Stall describes issue spacing. Warp priority
concerns ready warps. Neither determines elapsed time or Tensor Core grants.

Follow a deferred CTA barrier link to its origin and back to possible
blocking instructions. When `probe_barriers` v1 is present, the report
separates clock reads from stores at that boundary. A store before the
original instruction can move the wait into the measured interval. A
fidelity caution flags this risk even when the register count is unchanged.
Compare the same sites with a different writeback schedule and an enclosing
interval. Missing control fields or writeback positions remain unknown.

The PC is the actual probe boundary in the original code. A shifted site
also shows the requested PC. The static address span excludes the end
instruction. Predication and branches can change which instructions ran.
Register links stop at ambiguous writes and basic block boundaries. They
do not establish memory dependencies or the cause of a stall.

For an older SASS capture, use `aiket report trace_out --cubin U.cubin -o report.html`
with `nvdisasm` and the original cubin matching the recorded
`original_cubin_sha256`. Without that identity, omit `--cubin` to see
the available site and PC evidence. Source recording lacks this mapping.

Choose a phase and warp and use **Find longest in capture** to rank decoded
intervals by SM cycles. Scroll vertically to zoom, horizontally or with
Shift to pan. Drag across rows and time to select a window, then copy it.

```bash
aiket show trace_out --select "$TOKEN"
```

Use the same capture directory that produced the HTML. The JSON includes each
intersecting interval (its full cycle count and overlap in nanoseconds), plus
the original events inside the window, including both endpoints. Match the
zero-based event `order` or interval `start_order` and `end_order` to the
inspector when several occurrences share a timestamp. The time
axis is calibrated nanoseconds relative to the selected capture's earliest
warp entry. Ranks have separate axes. The event timestamps in SM cycles
are meaningful on their own SM. Overflow, wrap and unmatched counts remain
visible in the report so that partial observations can be identified.

For a unique named interval, add the reference warp number to compare its
four-warp group in the same CTA.

```bash
aiket show trace_out --select "$TOKEN" --peers 4
```

`peer_comparison` uses the selected warp's unwrapped SM clock window. For each
peer it reports the measured start and end offsets (peer minus reference),
overlapping named ranges, point marks and uncovered windows in cycles. Coverage
is the union of complete observed ranges, so nested ranges count once. Unmarked
time can contain useful uninstrumented work.

The selected endpoints must identify one complete range on the reference warp.
The group comparison matches the same start/end sites, using shared unique
payloads when available and temporal clustering otherwise. Temporal matches
are inferred; `temporal_exact` means clusters are complete among participating
rows, not that a logical iteration ID was recorded. `observed_visit` counts from
one within each warp's recorded site pair, including only retained visits.
Missing warp headers, partial records and absent matches are reported separately.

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

### Measurement perturbation

Measure whole-kernel device latency with and without instrumentation. Keep
the GPU, input, kernel build, stream, launch configuration, warm-up and
timing method fixed. Check outputs. Alternate execution order, pair rounds
within a process and exclude setup, buffer copies and report generation.
Repeat for different probe locations and densities. Compare marker counts
and shifts alongside overhead. A trace alone leaves perturbation unknown.

Pass one CSV row per matched round for a single capture. This illustrative
example includes optional candidate columns. Omit both for overhead alone.

```csv
uninstrumented_us,instrumented_us,candidate_uninstrumented_us,candidate_instrumented_us
10,11,11,10
20,24,21,23
30,32,31,30
```

```bash
aiket report trace_out --timings pairs.csv -o report.html
```

The report and CLI JSON show medians of the two latency columns and of
the paired differences `instrumented − uninstrumented` in µs and percent
of each uninstrumented time. MAD is the median absolute deviation of the
paired differences in µs. The CSV belongs to the supplied workload and
probe layout by caller assertion. AIKET cannot verify this from the trace.

For a candidate measured in the same rounds, keep the same observation
strategy on both versions. The tool compares the median paired
candidate-minus-reference delta with and without probes. Opposite signs
indicate a median ranking reversal. A tie leaves the ranking unknown.
Inspect the underlying noise before acting on small differences. Use the
uninstrumented measurements for final performance.

### Async waits and slot reuse

On SM90, start with an existing `--auto` capture and run `aiket show trace_out --async`.
If the default budget omitted a family, collect a dedicated trace. No plan file is required.

```bash
aiket trace --kernel my_kernel --auto async -o async_out -- python3 run_workload.py
aiket show async_out --async
aiket report async_out --async -o async.html
aiket export async_out --async --json async.json -o async.pftrace
```

Read `inference` and `findings` before interpreting a visit. Automatic
captures store versioned `async_bindings` in `patched.json`. The reader
uses numeric site IDs and checks the selected CTA's execution history.
Older captures without bindings return `unknown`. Recapture to record
missing events or payloads.

- **WGMMA.** AIKET identifies unconditional HGMMA/QGMMA commits and
  `WARPGROUP.DEPBAR.LE` waits. All four warp histories must agree for
  a complete depth curve. `wgmma_issue` stays `unknown` if the first MMA
  cannot be identified or its probes do not fit. A wait return bounds
  completion time even when the first MMA was recorded.
- **TMA.** Automatic matching covers unpredicated, unicast SM90
  `UTMALDG.2D` and `UTMALDG.4D` loads and supported phase checks with a
  uniform barrier address. The wait spans the retry loop through success.
  For a direct loop back to the check, the start probe includes the last
  instruction of the loop preheader. Within a CTA, the reader groups
  events by barrier address (`slot`) and orders issues at that address
  by SM cycle. Each issue starts a new observed `generation`. A wait
  may begin before issue. Its successful return must follow that issue
  and precede the next one at the same address, if present.
  The same site can serve multiple warps and addresses. Different warps
  can wait at different sites or change tasks between fills. Tied boundaries,
  a fill with no return, or repeated returns by one warp in a generation
  leave that address unresolved. Other addresses retain their matches.
  A track with incomplete coverage has no depth curve.
  Automatic captures do not identify release and acquire, so `tma_reuse`
  stays `unknown`.

Use `aiket show async_out --async --visit 0` to inspect `dependencies`.
Each entry links the recorded source events to the successful wait returns
that confirm them. The pair `(warp, order)` identifies an event within the
selected CTA. WGMMA commits retain all four warp events in one group.
Timing alone cannot establish how much latency an optimization would save.

Warp labels such as `scheduler` and `instruction fetch` are optional.
The reader lists observed sites even for warps with no matched dependency.
Use marker names to describe tasks. A site hit by itself cannot establish
a queue handoff or the task identity of another warp.

Use `--async-plan` instead of `--async` to supply explicit bindings,
including release and acquire when those sites were recorded.
The report analyzes each recorded CTA separately. The async `show` and
`export` commands choose the first active CTA with complete depth evidence,
falling back to the CTA with the most resolved visits. Specify `--cta X,Y,Z`
to inspect a particular path.

```bash
aiket show trace_out --async-plan plan.json
aiket show trace_out --async-plan plan.json --visit 0
aiket report trace_out --async-plan plan.json -o async.html
aiket export trace_out --async-plan plan.json --json async.json -o async.pftrace
```

Omit `--visit` for all visits, role evidence, record health, coverage findings
and depth samples. The leading `wait_summary` gives visits, p50 and max
cycles per track, warp and component. The marker is the producer issue or
the last confirmed group's latest commit. Without a marker the wait is
uncovered. Verified prior releases and the next acquire allow the pre-issue
portion to be split into overlap with the acquire, acquire return to issue,
and uncovered cycles. Otherwise it is reported as `before_marker`. Component
sample counts can differ and medians need not add to the total.
Visit and event ordinals start at zero. The HTML visit
selector links a wait to the recorded boundaries. **Select related warps**
includes the corresponding producer, consumer and reuse observations in the
selection token, even if the main timeline is filtered.

For a two-slot producer and two consumers, record the slot on the issue
point, the start of the successful wait range, and the release point. The
producer can also record a range around its wait for a previously filled
slot to become reusable. Use distinct names for these four operations.

```json
{
  "roles": {"0": "loader", "1": "reader A", "2": "reader B"},
  "tma": [{
    "name": "tiles", "producer": 0, "consumers": [1, 2],
    "issue": "issue", "wait": "ready", "release": "release", "acquire": "acquire"
  }]
}
```

The declaration asserts one logical issue per fill, a known start and one
successful wait per listed consumer per generation in slot order. Cover the
entire retry loop through success. Single polls, rotating participants,
multicast and separately marked pieces of a fill require more evidence.
The default matches the kth occurrence per slot independently on each warp.
An acquire precedes each reuse, skipping the first fill. For explicit
generations set `"slot_bits": 1` for two slots and record
`(generation << 1) | slot` at each identifying endpoint. Use the upcoming
generation for acquire. A repeating parity bit alone cannot identify a
generation. Source markers must supply the payload explicitly because the
recorder also writes zero for an omitted value.

Without release and acquire, reuse stays unknown. Omitting `wait` diagnoses
producer-only coverage. A skipped or reversed generation on one slot suppresses
depth for that transfer. Missing consumer evidence suppresses the combined
depth even when individual edges remain available. TMA depth counts fills
from issue until the last declared successful wait return. Waiting may start
before issue. A coincident cross-warp depth change leaves entry depth unknown.

For WGMMA use a plan like this, independently or alongside `tma`.

```json
{
  "wgmma": {
    "commits": ["commit_qk", "commit_pv"],
    "waits": [
      {"begin": "commit_pv", "end": "ret1", "keep": 1},
      {"begin": "drain", "end": "ret0", "keep": 0}
    ]
  }
}
```

Bind every commit and wait. A shared site commits before entering the wait.
An optional `starts` list identifies one first MMA per group before commit.
Without it the issue time remains unknown. Use unique site names or numeric
IDs. For named TMA ranges the reader resolves start and end by phase, or
accepts an explicit pair such as `[7, 8]`.

Four matching warp histories produce one sequence. In this example the first
return confirms QK and leaves PV unconfirmed. The drain confirms PV. After a
disagreement a matching full drain can restore subsequent visits. A group
without confirmation can already have finished. Depth is an upper bound at
logical boundaries, with all four raw cycle readings retained. The plot uses
the last member boundary. The mean weights each depth by calibrated time
between the first and last changes. Entry depth and peak are separate.

Wait totals union overlapping ranges per warp against that warp's anchored
lifetime. The ranges include probe and scheduling effects. Unmarked time
may contain useful work. Use the explicit role `idle` only for independently
known idle paths. Compare candidate latency on paired uninstrumented runs
before attributing a gain. The async plan changes no capture files.

The following figures show recorded H100 (SM90) and RTX PRO 6000D (SM120) traces.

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

#### 1. FlashAttention-3 Forward (`B=1, S=4096, H=64, D=128`, Causal BF16, All 12 Warps)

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
In that H100 run the unmodified kernel measured 393.5 µs using bracketing
CUPTI medians. The instrumented kernel's median span over five runs was
409.2 µs (+4.0%) for 809,984 recorded ranges.

![SM90 H100 FlashAttention-3 forward intra-kernel trace timeline](docs/images/trace_fa3_fwd_h100.png)

#### 2. FlashMLA Dense Decode (`B=32, Q=1, H=128, D_qk=576, D_v=512, KV=8192`, Causal BF16, All 8 Warps)

Trace DeepSeek-V3/R1's BF16 Hopper dense split-KV FlashMLA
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

`aiket trace --auto skeleton` (also spelled `--auto`) and `--auto async` default to 1024 records
per warp. Other `trace` modes default to 128, and `aiket splice` defaults to 64.
With no interior sites, `--auto cta` stores only the 32-byte warp header.

- **`--overflow-mode stop` (default)** retains records that start below the
  logical capacity. The SASS writer clamps its cursor at a per-warp overflow
  sink. Later writes reuse that sink. A sync starting in the final slot can
  finish in the first padding slot. SASS reserves one extra slot without
  syncs and three with syncs. Set `--capacity` to at least the maximum number
  of records a single warp will emit, counting all ranges together.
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

# Explicit payload register binding (--source or --range/--mark only; R0..R254, UR0..UR62 on SM90 or UR0..UR79 on SM120)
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
subcommands: `match`, `splice`, `profile`, `decode`, `show`, `report`, `export`, and `merge` (run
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
- **Timing.** Check instruction and register preservation, numerical results
  and measurement perturbation separately. Use the original uninstrumented
  binary to benchmark a change.
