# 6. Probe Sites and Plan Contract

A **site** identifies an observation at an instruction boundary in the original image. An **event** is one visit to that site by one warp. A loop can create thousands of events from two sites. The SASS frontends share one plan format, `sites.json`. The source recorder has a separate build path.

## 6.1. How the binary frontend selects sites

[`resolve_sites`](../../aiket/placement/plan.py) handles both an offline CUBIN and an image intercepted by the runtime. With no selectors or payload override, the resolver first tries readable AIKET source markers. Absence of markers selects a skeleton. Invalid declarations are errors. Bare `--auto` explicitly forces the skeleton.

| Mode | Selection rule |
| --- | --- |
| `--auto cta` | No interior sites. Retain warp entry and exit. |
| `--auto skeleton` | Search the control-flow graph for loops and straight-line work. Reserve room for eligible async boundaries. |
| `--auto ranges` | Discover SASS ranges with paired starts and ends only. Emit no instant events. An interval around an async issue measures the issue instructions, without establishing completion. |
| `--auto async` | Spend the site budget on supported async observations. A TMA wait needs evidence of a retry path and successful return. |
| `--auto pcsamp` | Run the uninstrumented target first. Use sampled stalls to weight candidates before the usual placement checks. Missing samples can leave only static evidence. |

For `--auto skeleton`, `--auto ranges` and `--auto pcsamp`, `--max-auto-ranges N` sets the range budget (default 8, allowed 1–31). A budget of eight permits up to 16 sites. Each visit to a selected range consumes more buffer space.

`--pcsamp` alone also selects PC-guided discovery. It can accompany `--auto cta`, `--auto ranges` or `--auto async` to collect a histogram while retaining that mode. A hot PC cannot override a failed safety check.

**Requested and retained sites can differ.** When the register-budget analysis proves a site unreachable, an eligible automatic plan can lose the affected observation unit. With an implicit skeleton or `--auto ranges`, a scratch allocation conflict can also remove a complete range and its dependent async observations before retrying. Explicit `--auto skeleton` can fail on that same conflict. Explicit user sites are checked as requested. Read `patched.json` for the emitted sites, the effective mode and reported omissions. A successful launch may have only lifetimes.

## 6.2. Select by line or original PC

Use one site source per invocation. The supported combination is a saved plan with additional line or PC selectors. These are examples of syntax. The addresses and register choices must come from the image under investigation.

| Selector | Example | Interpretation |
| --- | --- | --- |
| Source range | `--range score=kernel.cu:24-31` | Resolve a start and end from line information. Inspect both compiled boundaries. |
| Checked copy | `--range tile=op.cuh:24@1/3-31@2/4` | Require exactly three compiled regions at line 24 and four at line 31. Select regions one and two respectively. |
| Repeated source line | `--mark tile=kernel.cu:40@2` | Select the second occurrence, counting from one. |
| PC range | `--range math=0x80-0xc0` | Measure from the boundary before 0x80 to the boundary before 0xc0. |
| Point | `--mark tile=0x80` | Record one observation each time execution reaches that site. |
| Address or register | `--mark load=0x40@addr`, `--mark tile=0x80@reg=R8` | Bind a supported address operand or a verified register expression. |
| Sync | `--sync middle=0xb0` | Pair the SM clock and global timer. A sync takes no extra payload. |

A checked endpoint uses `@OCC/TOTAL`, with one-based occurrence numbers counted
after grouping neighboring instructions. It must resolve on the requested
line. A missing line, a changed count or a non-increasing range fails placement.
In timeline mode a checked range keeps the selected PCs and requires the
control-flow graph to pair the two boundaries. A plan containing checked
ranges disables local site shifts. These checks cannot establish source
identity. Use matching headers and inspect the resolved instruction spans.

PC selectors require 16-byte alignment. A hex range requires a strictly increasing pair. A line can have several compiled copies or none. An explicit point needs a matching instruction. Source ranges and markers can resolve to nearby boundaries under the resolver's rules. Check the preview and range audits before assigning a semantic label. For example, a line containing both address arithmetic and a load may land on the address arithmetic.

`--payload NAME=EXPR` supports registers such as `R8` or `UR4`, constant offsets, consecutive even/odd pairs such as `R8:R9` and `UR4:UR5`, and `mem_addr` on supported instructions. Inspect operands and register lifetimes. A register name alone cannot prove that it still denotes a tile index. See the [payload resolver](../../aiket/placement/payload.py).

## 6.3. Extend a previous plan

![A load range retains IDs 1 and 2. An adjacent math range receives IDs 3 and 4. The end and start at 0x80 remain separate.](figures/fig6-sites-contract.svg)

*Figure 6. The merge key includes original PC, name and phase. Two distinct observations at 0x80 survive the merge.*

```bash
aiket inspect BASE --uncovered --top 5
aiket trace --cubin U.cubin --sites BASE --range math=0x80-0xc0 --dry-run -o preview
```

`BASE` can be a directory, a plan or a splice report. A directory lookup prefers `sites.json` over `patched.json`. For the example, the base image must contain the illustrated load range and the new PCs. Preview on a CPU host with the necessary CUDA binary tools. This dry run resolves the sites and splices a candidate without launching the workload. The marked-image preview stops after matching. Neither preview measures GPU execution.

The [merger](../../aiket/placement/plan.py) requires the same kernel symbol. It preserves valid unique base IDs, assigns the lowest free positive IDs to additions and deduplicates equal keys with equal payload bindings. Conflicting bindings fail. There are at most 63 nonzero site IDs. A base automatic plan keeps its `auto_` prefix with an `_incremental` suffix so automatic boundaries cannot shift. Reuse a plan only with the original build. Matching symbols alone cannot establish that two binaries have the same instructions.

`inspect --uncovered` can group by leaf source lines or by SASS regions when line information is absent. `--by-sass` forces instruction grouping. The [classifier](../../aiket/placement/inspect.py) distinguishes `wgmma`, `mma`, `tma`, `sfu`, `fp_math`, `reduce`, `sys_mem`, `memory`, `sync`, `control` and `int_addr`. This is static coverage with optional PC sample weights. It does not measure how long an uninstrumented region ran.

## 6.4. Source declarations and marked images

### Declare events once

Include [`aiket_markers.cuh`](../../aiket/include/aiket_markers.cuh) and declare a scoped enum before its first use. This excerpt from [MLA decode](../../examples/mla_decode/mla_decode.cu) records the KV iteration on the QK range and brackets the final normalization and output store after the loop.

```cpp
#include "aiket_markers.cuh"
enum class Event { qk_scores, softmax_weights, pv_reduce, normalize_output };

// Inside the kernel's KV loop
AIKET_BEGIN(Event::qk_scores, kv);
// Compute scores and synchronize the CTA.
AIKET_END(Event::qk_scores);

// After the loop
AIKET_BEGIN(Event::normalize_output);
const float result = acc / (l_i + 1e-6f);
out[bid * head_dim + tid] = result;
AIKET_END(Event::normalize_output);
```

The [shared scanner](../../aiket/placement/markers.py) uses the member name as the timeline label. AIKET assigns site IDs and saves the name and phase with the capture. Python needs no second name list.

- Declare `enum class Type { A, B };` once in the same file as the direct `Type::Member` calls. Keep the declaration in scope. Use plain member names up to 128 bytes. Omit explicit values, underlying types, macro wrappers and conditional compilation.
- Give each label one meaning across the scanned files. Pair each begin with an end for the same member before reusing it. Different ranges may nest or overlap. Each call accepts one optional payload.
- Budget 63 static sites per kernel. Each range uses two sites. The four MLA ranges use eight sites. Each loop visit adds records to the buffer without consuming more IDs.
- For a single timestamp, the lower-level `AIKET_INSTANT(Event::ready)` interface remains available. Declare a separate member for that instant. It uses one site.

### Choose a recording path

The default SASS path resolves stripped markers with `--source kernel.cu` and `-lineinfo`. Inspect the requested lines, resolved lines and PCs with `--dry-run`. AIKET must be able to bind a requested payload to the original instructions.

A source loop index can resolve to a uniform or lane register. Supported constant-step self-increments include `UIADD3`, `IADD3`, `IADD` and `VIADD`. Check the initial value, the unique unconditional increment and the absence of other writes to the counter in the loop. For an observation after the increment, the reader subtracts the step from the raw value.

For an arbitrary 32-bit C++ expression, use `--backend source` with the original CUBIN and direct markers in one `extern "C" __global__ void` kernel in a single CUDA file. The source recorder recompiles a temporary copy. Its `source_sm_clock` records are distinguishable in the capture. Use a SASS capture for a reusable binary placement plan.

Existing `AIKET_START("score", tile)`, `AIKET_END("score")`, `AIKET_POINT("epilogue")`, bare names and `AIKET_SYNC` anchors remain supported. For a numbered sentinel build, compile a companion image with `-DAIKET_ENABLE=1 -lineinfo` and the corresponding numbered declarations. Match it with `--cubin U.cubin --marked M.cubin`. Review `needs_review` matches before accepting them. The [marker guide](../../GETTING_STARTED.md) provides complete examples.

### Capture the last launch from Python

After [building the MLA example](../../examples/mla_decode/README.md), run either command from the repository root. Both warm up the kernel and check the same inputs against a CPU reference.

```bash
python3 examples/mla_decode/run.py mla_decode.cubin
python3 examples/mla_decode/run.py mla_decode.cubin --use-profiler
```

The [wrapper](../../examples/mla_decode/wrapper.py) loads the original CUBIN by default. Call `wrapper.plan(blocks=16, num_kv=8, use_profiler=True)` to prepare the instrumented image once. Each profiled `wrapper.run(q, k, v, pages)` clears the recording buffer before launch and returns the usual output. `wrapper.reset_profiler()` discards the last recording. Call `wrapper.export_trace("trace.pftrace")` after a successful profiled run and outside timing.

With `--use-profiler`, the launcher saves the last launch in a fresh `mla_trace_out` directory. Open `mla_trace_out/trace.pftrace` in [Perfetto UI](https://ui.perfetto.dev). Each warp should visit `qk_scores`, `softmax_weights` and `pv_reduce` with KV indices 0 through 7, then one `normalize_output` without a payload. Expect 1,600 ranges across 64 warps and zero instants, excluding warp lifetimes.

Pass `--out-dir NEW_DIR` for another capture. The launcher uses SASS by default. Supply the original build command via `--nvcc-command` to select source recording. Use `--benchmark` only with profiling off.

### Adapt a CUDA Driver launcher

Use [`aiket.Profiler`](../../aiket/profiler.py) inside the wrapper that owns
the current CUDA context. Here `device_ptr` is an existing device address
and the example kernel takes a pointer and a 32-bit count. Supply the exact
kernel symbol. Match each argument's type and size to the original ABI.

```python
import ctypes as ct
from pathlib import Path
from aiket import Profiler

def run(device_ptr: int, count: int, use_profiler: bool = False) -> None:
    with Profiler(Path("scale.cubin"), kernel="scale", source=Path("scale.cu"),
                  grid=((count + 127) // 128, 1, 1), block=(128, 1, 1),
                  use_profiler=use_profiler) as kernel:
        kernel.launch(ct.c_uint64(device_ptr), ct.c_int32(count))
        if use_profiler:
            kernel.export_trace("scale.pftrace", capture_dir=Path("scale_capture"))
```

Pass a stream handle with `stream=` when using a nondefault stream.
`launch` enqueues work and appends the recorder pointer internally when
enabled. `export_trace` synchronizes that stream before copying the buffer.
Omit `capture_dir` for just the Perfetto file. Use the [external launcher
examples](../../examples/README.md) for calls owned by a library.

## 6.5. Plan fields

| Field | Meaning |
| --- | --- |
| `kernel` | Full compiled symbol. A runtime substring is resolved before this point. |
| `resolution_mode` | Placement provenance when available, for example `auto_skeleton`. |
| `sites[]` | Ordered observations with `original_pc` as a byte offset, `name`, `phase` and a site ID when assigned. JSON uses integer PCs, so 0x80 is 128. |
| Payload fields | Optional `payload_register`, `payload_ur`, `payload_expr`, `payload_width`, `payload_addend` and predicate preservation information |
| `async_bindings` | Optional relationships between site IDs used to test candidate dependencies against recorded visits |
| `range_audits`, `warnings`, `auto_selection` | Optional placement explanations and limitations |

For a concrete plan, the JSON in [Chapter 11](11-cli-examples-and-transcripts.md) reproduces the two original sites and the added point from an archived comparison. Always use the emitted report to interpret the corresponding binary trace.

---

[Manual](index.md)  ·  [Previous](05-bottleneck-analysis-and-diagnostics.md)  ·  [Next](07-buffering-aggregation-and-registers.md)
