# 05 Mapping Source Ranges and Loop Variables to SASS

> Language: **English** | [中文](05-line-mapping-and-payloads.zh.md) | [Handbook Home](README.md)
>
> **Chapter goal**: Select two original PCs for a range, determine a loop counter's value at each boundary, and read a dual-compile matching report.
>
> **Source files**: [lines.py](../../aiket/lines.py), [match.py](../../aiket/match.py)

Before sticking a "start timing at Problem 3" tab onto an answer key, you first have to locate that problem. One solution may span two pages, and the bottom of a page may already print the number of the next problem. Reading a compiled loop poses both questions at once: which instruction spans belong to a source line, and which iteration number is sitting in a register when the probe fires.

## Two Kinds of Localization Input

Call the clean cubin `U`. When line info is preserved, `U` alone is enough to pick source-level anchors. Alternatively, you can compile a second cubin `M` containing sentinels, then use the marker positions and register-usage context from `M` to recover the matching boundaries in `U`.

```text
U + requested source lines ------> find frames, pick region ---+
U + macros in source file -------> scan macros, pick region ---+--> original_pc in U
U + M markers & disassembly -----> match instruction windows --+          |
                                                                          +-- phase
                                                                          +-- payload
```

`original_pc` is always interpreted relative to `U`'s text section. Subsequent splicing places the probe *before* that instruction. Consequently, "record after a range ends" first advances the anchor to the next executable instruction.

## Grouping One Source Line into Regions

Suppose line 24 of `kernel.cu` appears at the following instruction indices, counted across disassembly rows:

```text
index          2  3  4  5  6  7  8  9 10 11 12 13
hits line 24   *           *                    *
               |-----------|                    |
                     @1                         @2
```

`RUN_MERGE_GAP` is 3. Indices 2 and 6 have 3 intervening instructions, so they merge into a single region. Indices 6 and 13 have 6 intervening instructions, which starts a new region. This tolerates local instruction interleaving introduced by the optimizing compiler.

```text
--range part=kernel.cu:24@2-31
                         |    |
                         |    +-- end line defaults to @1
                         +------- start line picks the second machine-code region
```

`@2` means the second static code region in the binary. When the same loop body executes its second dynamic iteration, its PC does not change.

| Request | Boundary selection |
| --- | --- |
| Range start | First instruction of the chosen region |
| Range end | The instruction immediately following the last instruction of the chosen region |
| End line lands on `EXIT` or end of listing | Records before that last instruction instead, with a warning |
| Plain point or sync point | First instruction of the chosen region |

Matching walks the full inline frame stack. File hints can be a basename or a path suffix containing directories. If you supply only a line number and it matches multiple recognized files, the resolver asks you to specify the filename.

If a range's start line owns no instructions, the resolver searches forward toward the end line. The end line searches backward in the same way. Both searches stay within the requested line range. Hand-written `--mark` and `--sync` specs must hit their exact line, whereas stripped source point macros may search up to 6 lines before or after, checking following lines first.

## Generating a Pair of Anchors on the CPU

The example below builds a minimal listing. `text_bytes` is used to detect back-edges; this snippet has no branches.

```python
from aiket.lines import parse_range_spec, resolve_line_sites_from_listing

listing = """
.text.demo:
//## File "/src/demo.cu", line 12
/*0000*/ MOV R2, RZ ;
//## File "/src/demo.cu", line 13
/*0010*/ IADD3 R2, R2, 1, RZ ;
//## File "/src/demo.cu", line 14
/*0020*/ EXIT ;
"""
plan = resolve_line_sites_from_listing(
    listing, "demo", bytes(48),
    ranges=[parse_range_spec("body=demo.cu:11-13")],
)
for site in plan["sites"]:
    loc = site["source_resolution"]
    print(site["phase"], loc["requested_line"], loc["matched_line"],
          hex(site["original_pc"]), loc["target_sass"])
```

Expected output:

```text
start 11 12 0x0 MOV R2, RZ
end 13 13 0x20 EXIT
```

The start line shifts from 11 to 12. The end line remains 13, yet the sampling boundary lands on `0x20`. Check `matched_line` to see which source line matched, and check `target_sass` to see which instruction the probe will actually execute before.

The report also records `prev_sass`, `candidate_regions`, `target_call_stack`, and `enclosing_loops`. Whenever `end_pc <= start_pc` or the two endpoints sit inside different loops, the resolver attaches a warning so you can inspect both sides of the listing.

## Finding `kv` in Real Source Code

The repository's MLA example processes KV pages in an outer loop. The outer counter `kv` increments once per page, while `qk_gemm` contains an inner dot-product loop over `d`. Recording `d` instead of `kv` would group timestamps along the wrong dimension. See [mla_decode.cu](../../examples/mla_decode/mla_decode.cu).

```cpp
// Excerpt; computation body omitted
for (int kv = 0; kv < num_kv_blocks; ++kv) {
    AIKET_START("qk_gemm", kv);
    // ...
    AIKET_END("qk_gemm");

    AIKET_START("softmax", kv);
    // ...
    AIKET_END("softmax");
}
```

`scan_source_markers` extracts names, start/end lines, and optional expressions straight from source text. In the actual file, all three ranges pass `kv` only to the start macro and leave the end macro without an argument. The scanner stores the start and end expressions separately.

The snippet below reads the repository file directly:

```python
from pathlib import Path
from aiket.lines import scan_source_markers

ranges, points = scan_source_markers([Path("examples/mla_decode/mla_decode.cu")])
for region in ranges:
    print(region.name, region.start_payload_expr, region.end_payload_expr)
print([point.name for point in points])
```

Expected output:

```text
qk_gemm kv None
softmax kv None
pv_gemm kv None
['epilogue']
```

## Checking Three Start Sites on an Actual SM120 Listing

The repository's recorded run documents all 7 sites of `mla_decode_kernel`. The loop spans `0x180..0x970`, `UR4` is initialized at `0x170`, and its increment sits at `0x210`. The table below extracts the three payload-carrying start sites. See [the site preview and capture results for that build](../../GETTING_STARTED.md#standalone-mla-decode-on-sm90-and-sm120).

| Source macro | Matched line | PC in U | Expression for current `kv` |
| --- | ---: | ---: | --- |
| Line 24 `qk_gemm` start | 25 | `0x180` | `UR4` |
| Line 36 `softmax` start | 37 | `0x660` | `UR4 - 1` |
| Line 48 `pv_gemm` start | 49 | `0x730` | `UR4 - 1` |

Following execution order within one iteration, `qk_gemm` starts before the increment, whereas both `softmax` and `pv_gemm` start after it. On 0-indexed page 7, the register holds 7, 8, and 8 at those three boundaries respectively, yet all three records must report page 7.

Notice that the end of `qk_gemm` and the start of `softmax` both land on `0x660`. The first carries no payload, while the second subtracts 1 from `UR4`. Two events sharing a PC are distinguished by their site ID, phase, and payload binding.

## Why the Same Variable Sometimes Needs `- 1`

The repository also includes a reduced `qk_gemm` test that passes `kv` at both ends. Because the test embeds both the listing and the back-edge machine word directly, we can point to exact register numbers. (In a real MLA cubin, register assignment depends on the build.) See [the line-mapping tests](../../tests/test_lines_and_trace.py).

```text
0x00   UMOV UR4, URZ
         |
         v
0x10   UI2FP.F32.U32 UR5, UR4       <-- start
0x20   UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ
0x30   STG.E [R2.64], R5
0x40   @!P0 BRA ...                 <-- end, may branch back to 0x10
0x50   EXIT
```

Suppose execution enters this iteration with `kv = 7`. At `start`, `UR4 = 7`; after the increment, `UR4 = 8`. To report the current iteration at `end`, the probe must record `UR4 - 1`.

| Boundary | `payload_ur` | `payload_addend` | Recorded value |
| --- | ---: | ---: | ---: |
| `0x10` | 4 | 0 | 7 |
| `0x40` | 4 | -1 | 7 |

The resolver inspects `BRA` machine words to identify candidate loops from their backward target and back-edge PC. For loops enclosing a site, it tries inner loops before outer loops. When checking an outer loop, it excludes inner-loop increments as well as instructions belonging to other `for` variables.

An increment candidate must match a constant initial value from source. The implementation looks up to 12 instructions before the loop header for initialization, and searches the loop for a recognized `UIADD3`, `IADD3`, or `VIADD` increment with a non-zero constant step. Candidates tied to the `for` header line take priority, and the chosen set must contain exactly one qualifying update.

```text
site_pc <= inc_pc    addend = 0
site_pc >  inc_pc    addend = -step
```

Equality belongs to the first line because the probe executes before the target instruction. If the induction step is 2, the post-increment adjustment is `-2`.

## When an Expression Cannot Be Uniquely Inferred

Integer literals go straight into `payload_addend`. Plain identifiers go through loop-counter inference, and any failure is logged under `source_resolution.warnings`. Arbitrary C++ expressions with arithmetic have no general reverse evaluator.

```bash
aiket trace --cubin mla_decode.cubin \
  --source examples/mla_decode/mla_decode.cu --dry-run
```

Once you have verified the register assignment, `--payload NAME=R12` or `--payload NAME=UR4-1` binds it explicitly. Overrides match by event name, so both ends of a named range receive the same override. In the example above, where start and end require different addends, a single `UR4-1` override cannot express both answers at once.

## Finding Sentinels in M and Mapping Back to U

The dual-compile path first searches `M` for `PMTRIG 0x101` through `0x13f`. Subtracting `0x100` yields the marker ID, and the associated strings supply the name and phase. For sentinels with a payload, the matcher identifies the payload source from a predicate comparison against `0x5A1E7000 | id`.

Below are the two listings for the same loop from the matching test, side by side. Even these few lines show why copying PCs or register numbers directly from `M` to `U` fails. See [the sentinel-matching tests](../../tests/test_match_and_show.py).

```text
M                                      U
MOV R20, RZ                            MOV R3, RZ
VIADD R15, R20, 0xfffffffe
ISETP.NE.U32.AND ... R15, 0x5a1e7001 ...
@!P2 PMTRIG 0x101
0x60 LDG.E ...                         0x30 LDG.E ...
0x70 FFMA ...                          0x40 FFMA ...
0x80 PMTRIG 0x102
0x90 IADD3 R20, R20, 0x1, RZ           0x50 IADD3 R3, R3, 0x1, RZ
```

`VIADD` stores `R20 - 2` into `R15`, and the comparison consumes `R15`. The matcher unwinds this simple affine relation, then infers the corresponding base register in `U` from matching operands around the marker.

```text
Source marker        original_pc in U   Payload in U
loop_body start      0x30               R3 - 2
loop_body end        0x50               no register payload
```

`match_sites_between_cubins` first strips the recognized marker instructions from `M`. Runs of matching opcodes and user frames estimate a coarse alignment between the two listings, after which each candidate boundary is scored using up to 8 instructions before and after it.

| Score component | Explanation |
| --- | --- |
| Post-window and pre-window | Weighted 0.32 and 0.23 respectively; compares structural signatures, opcodes, or opcode families while tolerating local scheduling shifts |
| Source frames and boundary | Worth up to 0.35; compares call-site frames and the marker's source line |
| Proximity to coarse estimate | Worth up to 0.10; decays with distance from the estimated alignment |

`margin` is the score gap between the best and second-best candidates. By default, a best score below 0.72, a margin below 0.05, or a base register in `M` with no resolved counterpart in `U` flags the site as `needs_review`. Two identical unrolled loop bodies are especially prone to producing high scores with a tiny margin.

```bash
aiket match U.cubin M.cubin --kernel demo_kernel -o sites.json
```

`sites.json` keeps the best boundary along with up to three candidates. `matching.marker_pc_m` uses `M` coordinates, while `original_pc` uses `U` coordinates. When `trace --marked` encounters sites flagged for review, it writes out the plan; `--allow-review` explicitly opts in to accepting those matches.

Dual-compile matching in this chapter produces a standalone site plan. The official IKET backend in Chapter 09 also reads `U` and `M`, but transplants `M`'s official recording instructions to preserve the official collection format.

## Summary and Next Chapter

Each site now has both a coordinate and a payload interpretation. The next chapter traces registers across the control-flow graph at these boundaries to determine which values must remain untouched.

[Previous · 04](04-cubin-and-lineinfo.md) · [Next · 06](06-sass-cfg-and-liveness.md)
