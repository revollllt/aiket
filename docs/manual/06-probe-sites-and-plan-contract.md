# 6. Probe Sites and Plan Contract

A **site** identifies an observation at an instruction boundary in the original image. An **event** is one visit to that site by one warp. A loop can create thousands of events from two sites. The SASS frontends share one plan format, `sites.json`. The source recorder has a separate build path.

## 6.1. How the binary frontend selects sites

[`resolve_sites`](../../aiket/placement/plan.py) handles both an offline CUBIN and an image intercepted by the runtime. With no selectors or payload override, the resolver first tries readable AIKET source markers. Absence of markers selects a skeleton. Invalid declarations are errors. Bare `--auto` explicitly forces the skeleton.

| Mode | Selection rule |
| --- | --- |
| `--auto cta` | No interior sites. Retain warp entry and exit. |
| `--auto skeleton` | Search the control-flow graph for loops and straight-line work. Reserve room for eligible async boundaries. The default range budget is eight. |
| `--auto async` | Spend the site budget on supported async observations. A TMA wait needs evidence of a retry path and successful return. |
| `--auto pcsamp` | Run the uninstrumented target first. Use sampled stalls to weight candidates before the usual placement checks. Missing samples can leave only static evidence. |

`--pcsamp` alone also selects PC-guided discovery. It can accompany `--auto cta` or `--auto async` to collect a histogram while retaining that mode. A hot PC cannot override a failed safety check.

**Requested and retained sites can differ.** When the register-budget analysis proves a site unreachable, an eligible automatic plan can lose the affected observation unit. With an implicit skeleton, a scratch allocation conflict can also remove a range and its dependent async observations before retrying. Explicit `--auto skeleton` can fail on that same conflict. Explicit user sites are checked as requested. Read `patched.json` for the emitted sites, the effective mode and reported omissions. A successful launch may have only lifetimes.

## 6.2. Select by line or original PC

Use one site source per invocation. The supported combination is a saved plan with additional line or PC selectors. These are examples of syntax. The addresses and register choices must come from the image under investigation.

| Selector | Example | Interpretation |
| --- | --- | --- |
| Source range | `--range score=kernel.cu:24-31` | Resolve a start and end from line information. Inspect both compiled boundaries. |
| Repeated source line | `--mark tile=kernel.cu:40@2` | Select the second occurrence, counting from one. |
| PC range | `--range math=0x80-0xc0` | Measure from the boundary before 0x80 to the boundary before 0xc0. |
| Point | `--mark tile=0x80` | Record one observation each time execution reaches that site. |
| Address or register | `--mark load=0x40@addr`, `--mark tile=0x80@reg=R8` | Bind a supported address operand or a verified register expression. |
| Sync | `--sync middle=0xb0` | Pair the SM clock and global timer. A sync takes no extra payload. |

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

With [`aiket_markers.cuh`](../../aiket/include/aiket_markers.cuh), the following standalone statements describe an interval and a point.

```cpp
AIKET_START("score", tile);
compute_score(tile);
AIKET_END("score");
AIKET_POINT("epilogue");
```

The default binary path can resolve stripped markers with `--source kernel.cu` and line information. It must be able to bind a requested payload to the original instructions. For a numbered sentinel build, compile a companion image with `-DAIKET_ENABLE=1 -lineinfo` and the corresponding numbered declarations. Match it with `--cubin U.cubin --marked M.cubin`. Review `needs_review` matches before accepting them. The [marker guide](../../GETTING_STARTED.md) provides complete examples.

For an arbitrary 32-bit C++ expression, use `--backend source` with one CUDA file and the original CUBIN. The source recorder recompiles a temporary copy. Its `source_sm_clock` records are distinguishable in the capture. A source capture is not a reusable binary placement plan.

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
