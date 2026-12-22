# 05 `-lineinfo` Line Tables and Compiler-Optimized `@OCC` Regions

> Language: **English** | [中文](05-lineinfo-and-occ-regions.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand how `-lineinfo` differs from `-G` for device-side optimization, read `nvdisasm --print-line-info-inline` inline call stacks and instruction lines line by line, master four optimizer transformations (interleaving, multiple `@OCC` regions, static start/end anchors, and blank-line snapping) plus three deterministic warning radars (`reordered`, `loop_mismatch`, and static SASS range auditing), and reproduce `@1` vs. `@2` placement on CPU.
>
> **Source**: [aiket/isa/lineinfo.py](../../aiket/isa/lineinfo.py), [aiket/placement/lines.py](../../aiket/placement/lines.py)

---

## 5.1 Why Profiling Uses `-lineinfo` Instead of Default `-G`

Engineers new to the CUDA toolchain often add `-G` to `nvcc` as soon as they hear "source line numbers." Start by separating **host compilation optimization** from **device assembly optimization**: `nvcc -O3` controls host-side optimization, whereas GPU machine-code quality is governed by the device assembler `ptxas` optimization level (default `-O3`).

| Compiler Flag | Effect on Device Optimization | Output Emitted | Intended Use |
| :--- | :--- | :--- | :--- |
| **`-G`** (without an explicit `-dopt`) | **Disables device optimization**, drastically altering instruction scheduling, inlining, and register allocation so it no longer reflects production execution | Full device debug symbols and variable location metadata | Single-stepping functional bugs in `cuda-gdb` |
| **`-lineinfo`** (with default or explicit device optimization) | **Preserves production device optimization**, emitting only source-line and inline-stack mapping tables | `.debug_line` / `.nv_debug_line_sass` line tables | **Performance profiling and AIKET binary splicing** |

Think of it this way: `-G` is like asking a chef to stop stir-frying on high heat and pause after every single motion to film a tutorial—the elapsed time is completely distorted. `-lineinfo` lets the chef cook at full speed while simply stamping "second 12 = recipe step 4" onto the timecode track of the recording.

> **How Triton users can verify**: Triton's NVIDIA backend enables `-lineinfo` by default (unless explicitly disabled via an environment variable such as `TRITON_DISABLE_LINE_INFO=1`). Whether you use CUDA or Triton, running `nvdisasm --print-line-info-inline target.cubin | head -n 40` and seeing `//## File "...", line ...` confirms that the line table is present.

Keep this chapter's core intuition in mind:
**`-lineinfo` records which file, which line, and which inline call stack produced every SASS instruction, but the optimizer still has full freedom to reorder, interleave, merge, and duplicate instructions—so "one line of source code" is rarely a single clean contiguous range in machine code.**

---

## 5.2 Reading `nvdisasm --print-line-info-inline` Line by Line

When AIKET calls `line_info_listing(cubin_path)`, the underlying command is a single invocation (see [aiket/isa/lineinfo.py](../../aiket/isa/lineinfo.py#L60)):

```bash
nvdisasm --print-line-info-inline mla_decode.cubin
```

Here is a simplified excerpt of `nvdisasm` output—notice the relationship between `//##` annotation lines and `/*PC*/` instruction lines:

```text
        .section .text.mla_decode_kernel,"ax",@progbits
mla_decode_kernel:
        //## File "/work/examples/mla_decode/mla_decode.cu", line 25
        /*0180*/                   LDC.64 R6, c[0x0][0x398] ;
        /*0190*/                   IMAD.WIDE R4, R0, 0x4, R6 ;
        //## File "/work/include/cute/tensor.hpp", line 112 inlined at "/work/attn.cu", line 38
        //## File "/work/attn.cu", line 38
        /*01a0*/               @P0 LDG.E.64 R8, [R4.64] ;
```

Once you understand the two regular expressions and 30-line state machine in [aiket/isa/lineinfo.py](../../aiket/isa/lineinfo.py#L11), you know the entire line-table parser:

```python
LINE_INFO_RE = re.compile(
    r'//##\s+File\s+"([^"]+)",\s+line\s+(\d+)(?:\s+inlined\s+at\s+"([^"]+)",\s+line\s+(\d+))?'
)
INSN_RE = re.compile(
    r'/\*([0-9a-fA-F]+)\*/\s+(?:(@!?U?P[0-6]|@!?U?PT)\s+)?([A-Z][A-Za-z0-9_.]*)(?:\s+(.*?))?\s*;'
)
```

> Note two important details in `INSN_RE`: predicates cover both thread predicates (`@P0`/`@!PT`) and uniform predicates (`@UP0`/`@!UPT`), and the opcode pattern `[A-Z][A-Za-z0-9_.]*` intentionally permits lowercase letters so it matches real Hopper/Blackwell SASS mnemonics with lowercase modifiers such as `HGMMA.64x64x16.F32.BF16`, `QGMMA.64x128x32.F32.E4M3.E4M3`, and `SYNCS.PHASECHK.TRANS64.tryWait`.

Study the four boundary rules of `parse_source_rows()` ([aiket/isa/lineinfo.py](../../aiket/isa/lineinfo.py#L70)):

1. **Resetting and inheriting frame stacks via `new_location`**:
   - Multiple consecutive `//## File ...` lines together describe the complete inline stack of the instruction below them, with adjacent duplicate frames deduplicated automatically;
   - On seeing an instruction line, the parser freezes `tuple(frames)` and sets `new_location = True`;
   - If the next instruction has **no new `//##`** preceding it, it inherits the previous instruction's `frames`; if the very first instruction in the kernel has no `//##` above it, its `frames` is the empty tuple `()`;
   - The next time a `//##` appears while `new_location == True`, the parser clears the old `frames` first and starts collecting a fresh stack.
2. **Preserving listing file paths verbatim**:
   `SourceRow.frames` retains the exact path string emitted by `nvdisasm` (whether absolute or relative) without premature truncation. Downstream in `matching_indices()` ([aiket/placement/lines.py](../../aiket/placement/lines.py#L128)):
   - If the user **omits `file_hint`** (e.g., `--range foo=42-50`) and that line number hits multiple distinct paths, AIKET raises `ValueError` asking for an explicit `FILE:42` qualifier;
   - If the user passes a bare filename like `utils.h`, `frame_matches_file()` matches by basename (note: if two directories both contain a `utils.h`, both are merged—to distinguish them strictly, pass a directory suffix like `dir_a/utils.h:42`).
3. **Strict scoping to `.text.<kernel>`**:
   Parsing starts only after matching the exact `.text.<kernel>:` or `.section .text.<kernel>` header, and stops immediately at `//---------------------` or the next `.section`.
4. **Two explicit error messages**: missing `.text.<kernel>` raises `Could not locate .text.<kernel>`; finding the section with zero parsed instructions raises `No instructions parsed from .text.<kernel>`.

---

## 5.3 Four Optimizer Deformations of Source Lines and AIKET's Boundaries

In real production kernels (especially CUTLASS and Triton), the optimizer routinely introduces four deformations to source-line mappings. Knowing each rule's boundary lets you read `--dry-run` previews accurately:

### Deformation 1: Instruction Interleaving → `RUN_MERGE_GAP = 3`

To hide memory latency, the compiler interleaves `LDG` instructions from line 25 with address arithmetic from lines 26 and 27:

```text
Index  PC     Source Line  Actual SASS
-----------------------------------------
 0    0x100   line 25      LDG R4, [R2]      ◄── hits line 25
 1    0x110   line 26      IMAD R8, R0, 4    ◄── interleaved line 26
 2    0x120   line 26      IADD3 R9, R8, R1  ◄── interleaved line 26
 3    0x130   line 25      FADD R6, R4, R5   ◄── still line 25 (gap of 2 instructions)
 ...
20    0x240   line 25      LDG R14, [R12]    ◄── gap of 16 instructions → next region @2
```

`group_runs()` ([aiket/placement/lines.py](../../aiket/placement/lines.py#L31) & [lines.py:148](../../aiket/placement/lines.py#L148)) compares **adjacent matched instruction indices** against `RUN_MERGE_GAP = 3`:

```python
RUN_MERGE_GAP = 3  # Tolerate up to 3 interleaved instructions between consecutive hits

for idx in indices[1:]:
    if idx - prev <= RUN_MERGE_GAP + 1:
        prev = idx                  # Merge into current region
    else:
        runs.append((start, prev))  # Split into a new independent region
        start = idx
        prev = idx
```

Keep two subtleties in mind: first, merging is **pairwise transitive**—matched indices `[0, 4, 8]` satisfy `4 - 0 <= 4` and `8 - 4 <= 4`, so all three coalesce into one region `(0, 8)`; second, distant regions can come from loop unrolling, branch cloning, or multiple inline sites—never guess the cause from distance alone, and always check the PCs and surrounding instructions in `--dry-run`.

### Deformation 2: Multiple Code Regions → Independent `START[@OCC]-END[@OCC]` Selection

When a single source line splits into multiple regions, `parse_range_spec()` ([aiket/placement/lines.py](../../aiket/placement/lines.py#L61)) lets you specify **`@OCC` independently for start and end** using `NAME=[FILE:]START[@OCC]-END[@OCC]`:
- For example, `gating_norm=kernel.py:324-446@4` selects **default `@1` for start line 324 and `@4` for end line 446**; each endpoint is grouped independently and can land in different regions.
- If `@OCC` is omitted and more than one region exists, AIKET defaults to `@1` and lists every candidate range in `warnings` (`@1=0x...`, `@2=0x...`). Note that the preview body expands `Prev`/`At PC` only for the selected site while listing other candidates as PC ranges. Requesting an `@OCC` larger than the total number of regions raises `ValueError` immediately.

### Deformation 3: Static Start/End Anchors (`place_after=False` vs. `place_after=True`) and End-of-Kernel Guard

At bottom, `--range foo=25-33` selects **two static instrumentation anchors** in the disassembly:

```text
  /*0170*/ ...  (line 24)
                  ◄── [start anchor] inserted BEFORE first instruction 0x180 of line 25's selected run (place_after=False)
  /*0180*/ ...  (line 25, run_first)
  ...
  /*0650*/ ...  (line 33, run_last)
                  ◄── [end anchor] inserted AFTER last instruction 0x650 of line 33's selected run = BEFORE 0x660 (place_after=True)
  /*0660*/ ...  (line 37)
```

> **Crucial caveat: "Static anchor ≠ guaranteed runtime coverage"—this really can skew measurements or drop pairs in two distinct ways**:
> 1. **Cross-line scheduling narrows or widens the measured window (pairs still match, `Unmatched = 0`)**: `--range 25-33` determines only two static PCs from lines 25 and 33. If `ptxas -O3` hoists prefetch/load instructions from lines 26–32 ahead of `0x180`, sinks cleanup instructions past `0x660`, or interleaves unrelated instructions from lines 24/34 in between, the probes still pair cleanly, but the measured duration excludes moved instructions or absorbs interleaved ones;
> 2. **Conditional branches bypassing an anchor drop pairs (`Unmatched > 0`)**: if lines 25–33 contain `if (...) continue/break/return` (for example, `0x300: @P0 BRA 0x700` jumping right over `0x660`), warps taking that branch hit `start` without hitting `end`, leaving unmatched events.
>
> **Why does this tradeoff exist?** Forcing the compiler never to reorder any instruction across lines 25–33 would require inserting `asm volatile` barriers in source—which disrupts `-O3` scheduling and distorts the kernel's true runtime. AIKET prioritizes keeping native production machine code untouched, so site selection inherently picks two static coordinates on native SASS.
>
> **Three-step practical checklist to avoid skewed measurements**:
> - Place start and end lines on **natural hardware synchronization or phase boundaries** (such as `BAR.SYNC`, `WARPGROUP.DEPBAR.LE`, TMA barrier waits, or loop body boundaries), across which the compiler cannot hoist or sink instructions;
> - Run `aiket trace --dry-run` before touching the GPU, inspect `Prev` and `At PC` SASS lines, and confirm that the core instructions you care about (`HGMMA`, `MUFU.EX2`, `UTMALDG`, etc.) actually sit between `start` and `end` with no `reordered` or `loop_mismatch` warnings;
> - After capture, check that `Unmatched` in `aiket show` is `0`; if it is `> 0`, move both endpoints inside the same branch or after the reconvergence point (or fine-tune PCs with `--sites`).

In addition, when `place_after=True`, if `run_last` is `EXIT` or **is itself the very last parsed instruction** (`run_last + 1 >= len(rows)`, even if it is not `EXIT`), [aiket/placement/lines.py](../../aiket/placement/lines.py#L228) falls back to placing `end` *before* `run_last` with a warning, preventing out-of-bounds placement or splicing after exit.

### Deformation 4: Blank / Comment / Macro Lines with No SASS → Bounded Directional Snapping (`snap_bounds`)

`resolve_single_anchor()` ([aiket/placement/lines.py](../../aiket/placement/lines.py#L228)) applies distinct snapping rules depending on where an anchor originated:
- **`start` of `--range` or a range macro**: `snap_direction = +1`, searching forward within `[start_line + 1 .. end_line]` for the first line that has SASS;
- **`end` of `--range` or a range macro**: `snap_direction = -1`, searching backward within `[start_line .. end_line - 1]` for the last line that has SASS;
- **Single-point source macros (`AIKET_POINT` / `AIKET_SYNC`)**: `snap_direction = 0`, **exhausting the entire forward window `L+1 .. L+6` first, and only searching backward `L-1 .. L-6` if all forward lines are empty** (note: if both `L+6` and `L-1` have SASS, this picks `L+6` rather than the closer `L-1`!);
- **Explicit CLI `--mark` / `--sync`**: **no snapping at all** (`snap_bounds = None`); the line number must hit SASS directly;
- Diagnostics detail: snapping triggered by source macros is normal and does not spam `WARNING` (the preview header simply displays `macro L24 -> L25`); if every candidate line still has no SASS, AIKET raises `ValueError` and lists up to 8 nearby lines within ±10 lines that actually carry `-lineinfo`.

---

## 5.4 Three Deterministic Warning Radars: `reordered`, `loop_mismatch`, and Static SASS Range Auditing

After picking `start_pc` and `end_pc`, `resolve_line_sites_from_listing()` ([aiket/placement/lines.py](../../aiket/placement/lines.py#L388)) automatically runs three deterministic checks:

1. **Reordered inversion (`end_pc <= start_pc`)**: reports `reordered under -O3: end PC (...) <= start PC (...); check SASS placement or pick @occ`;
2. **Cross-loop mismatch (`loop_mismatch`)**: the classic case where LICM hoists a loop-invariant instruction from the `start` line outside the loop header while `end` stays inside the loop body:

```text
  0x160  LDC.64 R6, c[0x0][0x398]  (line 25 hoisted outside loop by LICM)  ◄── start anchor (runs 1x)
  ┌────► 0x180  ... loop_head
  │      ...
  │      0x650  ... (last work instruction of line 33)
  │      0x660  ... (line 37)                                              ◄── end anchor BEFORE here (runs 8x!)
  └───── 0x970  @P0 BRA 0x180  (backedge)
```

`detect_natural_loops()` ([aiket/placement/lines.py](../../aiket/placement/lines.py#L100)) performs a fast approximate loop check as follows:
- It requires the listing row's opcode family to be `BRA`, a full 16-byte word to be readable from `text_bytes`, and the word's low 12 bits to equal `0x947` or `0x547` (SM90/SM120 relative `BRA` encodings);
- It decodes the branch target directly from the machine word via `target = branch_target(word, row.pc)` (because disassembly text only prints labels like `.L_x_1`, whereas the true PC offset lives in the 16-byte instruction word);
- Any backward branch with `target <= row.pc` records the closed interval `(target, row.pc)`; whenever the enclosing interval lists for `start_pc` and `end_pc` differ, it emits a `loop_mismatch` warning.

3. **Static SASS range opcode audit & async-without-wait warning (`audit_site_ranges()`, [aiket/placement/ranges.py](../../aiket/placement/ranges.py#L38))**:
   AIKET pairs ranges in declaration order (`start`/`end` FIFO by name, `push`/`pop` LIFO), scans the original `U` SASS inside each static half-open interval `[start_pc, end_pc)`, and renders `Static SASS ranges [start_pc, end_pc)` at the end of the preview ([aiket/placement/ranges.py](../../aiket/placement/ranges.py#L143)):
   - Reports total instruction count `instructions=<N>` (flagging `end_pc <= start_pc` as `(non-increasing, empty) instructions=0`);
   - Tallies key hardware opcode families inside the span:
     - **Async issue families**: `HGMMA`, `QGMMA`, `UTMALDG`, `UTMASTG`, `UTMAREDG`, `UBLKCP`, `UBLKRED`, `LDGSTS`;
     - **Sync/wait families**: `WARPGROUP.DEPBAR*` (preserving full opcode such as `WARPGROUP.DEPBAR.LE`), `BAR`, `BSYNC`, `WARPSYNC`, `SYNCS`, `DEPBAR`, `LDGDEPBAR`, `MEMBAR`, `FENCE`, `UCGABAR_WAIT`, `ACQBULK`;
     - **Other key compute opcodes**: `MUFU.<op>` (e.g., `MUFU.EX2`, `MUFU.RCP`), `QMMA`, `HMMA`;
   - **Async-without-wait warning**: whenever a range contains any async issue instruction but **zero** synchronization or wait instructions, it emits `Static range contains async issue instructions with no synchronization or wait. Timing may capture only issue latency, before the operations complete.`, helping prevent mistaking issue latency for completion time.
   - **Shared across all frontends**: in addition to `--range` and `--source`, both `--marked --dry-run` ([aiket/placement/match.py](../../aiket/placement/match.py#L576)) and `--sites --dry-run` ([aiket/__main__.py](../../aiket/__main__.py#L244)) run the exact same `audit_site_ranges()` check.

> **Important caveats (known enforcement boundaries)**:
> 1. Loop containment here is a fast approximation based on `head <= pc <= tail` closed intervals, and static range auditing similarly inspects the linear PC span `[start_pc, end_pc)` without full CFG dominator-tree or dynamic branch-frequency analysis (full CFG and control-flow analysis are covered in Chapter 09). In particular, the async-without-wait check is an opcode-presence heuristic: any recognized sync-family opcode inside `[start_pc, end_pc)` (even an unrelated or predicated `FENCE`) suppresses the warning without proving ordering or completion of a specific async op, and point-only plans emit no `Static SASS ranges` block;
> 2. Unlike Chapter 07's dual-build `needs_review` gate, `reordered`, `loop_mismatch`, and static async-without-wait hints **only record warnings and print them in the preview—they do not abort splicing automatically** (see [aiket/placement/plan.py](../../aiket/placement/plan.py#L34)). Always run `--dry-run` first to inspect `Static SASS ranges` and warnings before capturing on GPU, then cross-check measured cycles against hardware throughput floors after capture (see [Chapter 22](22-reading-production-traces.md) and [Chapter 23](23-agent-optimization-loop.md)).

---

## 5.5 Hands-On Lab (CPU Only)

> Prerequisites: run from the repository root with Python `>= 3.10`.

The script below constructs a synthetic disassembly containing **an inline frame, an interleaved instruction, two `@1/@2` regions, and a real backward `BRA` loop**, and resolves it twice with **`start_occ=1`** and **`start_occ=2`** so you can compare firsthand:
- `@1` merges interleaved `0x10..0x40` and triggers `loop_mismatch` because `0x10` sits outside the loop;
- `@2` selects the distant `0x90`, triggering both `reordered` (`end 0x60 <= start 0x90`) and `loop_mismatch`.

```python
from aiket.isa.emit import Control, encode_bra
from aiket.lines import (
    LineRangeSpec,
    format_line_site_preview,
    resolve_line_sites_from_listing,
)

# Build 10 16-byte instructions (0x00..0x90), with a real backward BRA word at 0x80 -> 0x20
words = [0] * 10
words[8] = encode_bra(0, False, 0x80, 0x20, Control())
text_bytes = b"".join(w.to_bytes(16, "little") for w in words)

listing = """
        .section .text.demo_kernel,"ax",@progbits
demo_kernel:
        //## File "/src/kernel.cu", line 20
        /*0000*/ MOV R2, RZ ;
        //## File "/src/kernel.cu", line 25
        /*0010*/ LDC.64 R6, c[0x0][0x160] ;
        //## File "/src/kernel.cu", line 25
        /*0020*/ LDG.E R4, [R6.64] ;
        //## File "/src/kernel.cu", line 26
        /*0030*/ IADD3 R8, R8, 0x1, RZ ;
        //## File "/src/helper.cuh", line 9 inlined at "/src/kernel.cu", line 25
        /*0040*/ FADD R4, R4, R2 ;
        //## File "/src/kernel.cu", line 33
        /*0050*/ FFMA R2, R4, R4, R2 ;
        //## File "/src/kernel.cu", line 34
        /*0060*/ NOP ;
        //## File "/src/kernel.cu", line 35
        /*0070*/ NOP ;
        //## File "/src/kernel.cu", line 36
        /*0080*/ @P0 BRA `(.L_x_1) ;
        //## File "/src/kernel.cu", line 25
        /*0090*/ EXIT ;
"""

for occ in (1, 2):
    plan = resolve_line_sites_from_listing(
        listing,
        "demo_kernel",
        text_bytes,
        ranges=[LineRangeSpec("compute", "kernel.cu", start_line=25, end_line=33, start_occ=occ, end_occ=1)],
    )
    print(f"=== start_occ={occ} ===")
    print(format_line_site_preview(plan))
    print()
```

Expected output:

```text
=== start_occ=1 ===
AIKET Site Placement Preview (Source <-> SASS)
==============================================================================
Kernel : demo_kernel   Sites : 2

[1] compute start  (kernel.cu:25 (@1/2))
    PC      : 0x0010  (loop: outside loop)
    Prev    : /*0000*/ MOV R2, RZ  [kernel.cu:20]
    At PC   : /*0010*/ LDC.64 R6, c[0x0][0x160]  [kernel.cu:25]  <-- probe inserted BEFORE this
    WARNING : line 25 appears in 2 code regions (using @1; candidates: @1=0x10..0x40, @2=0x90..0x90)

[2] compute end  (kernel.cu:33)
    PC      : 0x0060  (loop: 0x20..0x80)
    Prev    : /*0050*/ FFMA R2, R4, R4, R2  [kernel.cu:33]
    At PC   : /*0060*/ NOP  [kernel.cu:34]  <-- probe inserted BEFORE this
    WARNING : loop_mismatch: start loops=[] != end loops=[[32, 128]]

Static SASS ranges [start_pc, end_pc)
  compute [0x10, 0x60)  instructions=5

=== start_occ=2 ===
AIKET Site Placement Preview (Source <-> SASS)
==============================================================================
Kernel : demo_kernel   Sites : 2

[1] compute start  (kernel.cu:25 (@2/2))
    PC      : 0x0090  (loop: outside loop)
    Prev    : /*0080*/ @P0 BRA `(.L_x_1)  [kernel.cu:36]
    At PC   : /*0090*/ EXIT  [kernel.cu:25]  <-- probe inserted BEFORE this
    WARNING : line 25 appears in 2 code regions (using @2; candidates: @1=0x10..0x40, @2=0x90..0x90)

[2] compute end  (kernel.cu:33)
    PC      : 0x0060  (loop: 0x20..0x80)
    Prev    : /*0050*/ FFMA R2, R4, R4, R2  [kernel.cu:33]
    At PC   : /*0060*/ NOP  [kernel.cu:34]  <-- probe inserted BEFORE this
    WARNING : reordered under -O3: end PC (0x60) <= start PC (0x90); check SASS placement or pick @occ
    WARNING : loop_mismatch: start loops=[] != end loops=[[32, 128]]

Static SASS ranges [start_pc, end_pc)
  compute [0x90, 0x60) (non-increasing, empty)  instructions=0
```

---

## Summary & Next Chapter

This chapter unpacked how AIKET translates source lines into static SASS anchors: from `nvdisasm --print-line-info-inline` inline frame stacks and `INSN_RE` parsing, to handling optimizer interleaving, independent `@OCC` selection, bounded snapping, and the three deterministic warning radars (`reordered`, `loop_mismatch`, and static SASS range auditing).

Two everyday needs remain: first, how do you stop CLI line numbers from drifting as you edit kernel source? Second, how can single-build mode capture loop iteration numbers (payloads) automatically? The next chapter, [06 Zero-Intrusion Macro Scanning and Loop Induction Payload Inference](06-macro-scan-and-loop-payloads.md), walks line by line through the source macro scanner and the induction-variable heuristic.
