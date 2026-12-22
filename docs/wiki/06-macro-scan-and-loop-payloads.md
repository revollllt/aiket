# 06 Zero-Intrusion Macro Scanning and Loop Induction Payload Inference

> Compatibility examples in this chapter refer to `archive/official-iket-compat`. See [Getting Started](../../GETTING_STARTED.md) for current commands.

> Language: **English** | [中文](06-macro-scan-and-loop-payloads.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand how AIKET lets you place semantic macros in kernel source while emitting zero sentinel instructions in the default build, distinguish how the three macro families handle payload argument evaluation, dissect `scan_source_markers()`'s comment stripping, cross-file declarations, and single-line syntax boundaries, and trace the **loop induction-variable heuristic** step by step (including why it derives `UR4 - 1` and when it can silently misinfer).
>
> **Source**: [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh), [aiket/include/aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh), [aiket/placement/lines.py](../../aiket/placement/lines.py)

---

## 6.1 Two Seemingly Contradictory Goals: Semantic Stability Without Emitting Macro Instructions

Chapter 05's `--range qk_gemm=mla_decode.cu:25-33` already requires zero source changes, but when iterating on an in-house CUDA / CUTLASS kernel you quickly hit two friction points:

1. **Line numbers drift on every edit**: adding or deleting a few lines near the top of a file invalidates every `--range` argument on the command line;
2. **Missing loop iteration numbers (payloads)**: an attention loop iterating over 32 KV blocks records payload `0` everywhere under plain `--range`, making it hard to tell whether a latency spike happened on cold-start iteration 0 or steady-state iteration 17.

Putting live timing macros directly into source code, on the other hand, injects PTX instructions that disrupt `ptxas` scheduling and increase register pressure. AIKET takes an "invisible ink" approach:
**In the default single-build flow, the macros expand in the C++ preprocessor to empty statements that emit zero instructions (note: adding macro lines still shifts the line numbers of subsequent source lines in `-lineinfo`); after compilation, AIKET scans the source for macro line numbers and variable names, then uses `-lineinfo` and SASS loop patterns to recover both the PCs and the loop counter register.**

---

## 6.2 Distinguish the Three Macro Families: Which Drop Arguments Completely, and Which Still Evaluate Them?

Inspecting [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh#L61-L91) and [aiket/include/aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh#L101-L114), even under the default single-build mode (`-DAIKET_ENABLE=0`), the three macro families do not treat `payload` arguments identically:

| Macro Family | Default Expansion (`-DAIKET_ENABLE=0`) | Emits Sentinel Instructions? | Evaluates `payload` Expression? |
| :--- | :--- | :---: | :---: |
| **`AIKET_START/END/POINT/SYNC`** (recommended named macros) | `do {} while (0)` | No | **No** (arguments are discarded during preprocessing) |
| **`IKET_RANGE_START/END/PUSH/POP/MARK/SYNC`** (compat macros) | `do {} while (false)` | No | **No** (arguments are discarded) |
| **`AIKET_MARK_PAYLOAD` and `AIKET_*_PAYLOAD`** (ID macros) | `((void)(payload_u32))` | No | **Yes! If `payload_u32` has side effects (e.g., `f(++i)`), the expression still executes** |

This boundary is immediately practical: if you want a guarantee that payload expressions are never evaluated, prefer `AIKET_START/END/POINT/SYNC` or disabled `IKET_RANGE_*`; if you use `AIKET_*_PAYLOAD`, never pass an expression with side effects into the macro argument.

---

## 6.3 Source Scanner: How `scan_source_markers()` Works and Its Syntax Boundaries

When you run `aiket trace --cubin U.cubin --source kernel.cu` (or omit `--source`), AIKET translates source macros into `LineRangeSpec` / `LinePointSpec` in four stages:

```text
  U.cubin (-lineinfo)
        │  When --source is omitted, calls discover_source_files_from_listing()
        ▼  Collects readable files via is_file(), skipping /cuda/, /usr/, and 3 exact header basenames
  Read source text
        │  _strip_c_comments()
        ▼  Tracks string/char literals while stripping // and /* ... */, strictly preserving every \n
  Pass 1: Collect declarations across all files (later entry wins on duplicate key)
        │  AIKET_DECLARE_RANGE / AIKET_DECLARE_POINT / IKET_DECLARE_*
        ▼  Builds ID / identifier ──► human-readable phase name
  Pass 2: Line-by-line regex scan per file, sorted by column and paired
        │  AIKET_START / END (per-file FIFO queue by name)
        │  IKET_RANGE_PUSH / POP (per-file LIFO stack)
        ▼  AIKET_POINT / AIKET_SYNC (single points)
  Emits LineRangeSpec[] + LinePointSpec[] (origin='source_macro', file_hint = basename)
```

Five implementation boundaries in [aiket/placement/lines.py](../../aiket/placement/lines.py#L540) govern real-world behavior:

1. **Auto-discovery has no file-extension filter**: `discover_source_files_from_listing()` checks `Path(full_path).is_file()` and skips only paths containing `/cuda/`, paths starting with `/usr/`, or files whose basename is exactly `aiket_markers.cuh`, `aiket_iket_compat.cuh`, or `iket.cuh`. If no readable files are found, it raises `ValueError` instructing you to pass `--source` or `--range` explicitly.
2. **Comment-stripping details**: `_strip_c_comments()` maintains an `in_str` / `in_chr` state machine so `"http://..."` or `"/*...*/"` inside ordinary string literals are left intact; `/* ... */` block comments are replaced with equal-length spaces while preserving internal `\n` characters, whereas `//` line comments drop the `//` characters, replace the rest of the line with spaces, and keep the trailing `\n` (line numbers remain strictly invariant).
3. **Pass 2 is a line-by-line regex scan (it does not run the C preprocessor)**:
   - **Supported forms**: each macro invocation sits on a **single line**, and the payload argument contains **no nested closing parentheses `)`** (because the invocation regex `([^)]+?)` stops at the first `)`);
   - **Known boundaries (counterexamples)**: macros inside `#if 0` blocks or C++ `R"(...)"` raw strings are still scanned; multi-line wrapped macro calls are missed; writing `AIKET_START("p", f(x) + y)` truncates the payload to `f(x`.
4. **Declarations span files, but pairing is per-file**: Pass 1 declaration tables are shared across all passed source files (later entries overwrite earlier ones on the same key), whereas Pass 2's `open_named` (FIFO) and `open_push_stack` (LIFO) are **reset for every file**, so splitting `START` and `END` across two different files is not supported. Putting `AIKET_START("a"); work(); AIKET_END("a");` on one line pairs cleanly by column, but downstream `-lineinfo` resolves only at **line granularity** and cannot isolate `work()` in the middle.
5. **Unclosed and unmatched end errors**: any recognized macro with an extra `END`/`POP` or an unclosed `START`/`PUSH` at EOF raises `ValueError` immediately; scanning zero macros across all files also raises `ValueError`. In addition, `clean_payload_expr()` normalizes `0`, `0u`, and `0UL` to `None` (default zero payload).

---

## 6.4 Core Algorithm Walkthrough: Loop Induction-Variable Heuristic (and Where It Holds)

Look at the loop skeleton in the repository's built-in fixture [examples/mla_decode/mla_decode.cu](../../examples/mla_decode/mla_decode.cu#L23-L58):

```cpp
#pragma unroll 1
for (int kv = 0; kv < num_kv_blocks; ++kv) {     // Line 23
    AIKET_START("qk_gemm", kv);                  // Line 24
    int page_id = block_pages[kv];               // Line 25
    // ... line 27 score calculation also reads kv ...
    AIKET_END("qk_gemm");                        // Line 34

    AIKET_START("softmax", kv);                  // Line 36
    // ... softmax ...
    AIKET_END("softmax");                        // Line 46

    AIKET_START("pv_gemm", kv);                  // Line 48
    // ... PV accumulation ...
    AIKET_END("pv_gemm");                        // Line 58
}
```

In Chapter 02's live SM120 preview, `AIKET_START("qk_gemm", kv)` vanished before compilation and `-lineinfo` carries no DWARF variable-location table, yet AIKET automatically inferred:
- `qk_gemm start (0x0180)` → **`Payload : UR4`**
- `softmax start (0x0660)` → **`Payload : UR4 -1 (inc@0x210)`**
- `pv_gemm start (0x0730)` → **`Payload : UR4 -1 (inc@0x210)`**

Here are the **five heuristic steps** inside `infer_loop_payload_register()` and `infer_single_loop_payload_register()` ([aiket/placement/payload.py](../../aiket/placement/payload.py#L125)):

### Step 1: Try Enclosing Loops from Innermost to Outermost

Enclosing loop intervals around `site_pc` are sorted by `tail - head` ascending and tried in order. If an inner loop **fails at any inference step** (not just when a `for` statement is missing), the search continues outward, recording previously inspected intervals strictly contained within the current outer loop in `inner_loops` so their instructions do not interfere.

### Step 2: Find `for (... <var> = <int_init>; ...)` in Referenced Source Lines

`find_for_loop_init_line()` scans the loop body first (excluding `inner_loops`), then a linear `12 × 16`-byte window before the loop header, reads the disk source lines referenced by `row.frames`, and requires a **single-line regex match for an integer-literal initializer followed by a semicolon** (such as `for (int kv = 0;`).

### Step 3: Collect Initialized Registers in the Pre-Header `12 × 16`-Byte Linear Window

Scanning `[max(0, loop_head - 12*16), loop_head)` recognizes three constant-initialization forms—`UMOV URd, URZ|imm`, `MOV Rd, RZ|imm`, and `IMAD.MOV* Rd, RZ, RZ, RZ|imm`—and records `(kind, reg) -> init_val`.

### Step 4: Filter for a Unique Constant-Step Increment Inside the Loop Body

Inside `[loop_head .. loop_tail]` (skipping `inner_loops` and lines belonging to other `for` variables), AIKET recognizes only three opcodes, allowing 0–2 predicate destination operands on `UIADD3` / `IADD3` (e.g., `UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ`):
- `UIADD3 URd, [UP?, [UP?,]] URd, ±step, URZ` (requires `step != 0`)
- `IADD3 Rd, [P?, [P?,]] Rd, ±step, RZ` (requires `step != 0`)
- `VIADD Rd, Rd, ±step` (requires `step != 0`)

The register's Step 3 pre-header initial value must equal `init_val`. Candidates attributed by `-lineinfo` to `for_line` (`on_for_line`) are tried first; if empty and `for_line` appears in the loop body, `any_in_loop` is used as a fallback. **There must be strictly one candidate (`len(unique_regs) == 1 and len(chosen_pool) == 1`)**—even two increments of the *same* register inside the loop cause immediate rejection, returning `None` (keeping default zero payload and emitting a warning).

### Step 5: Why It Derives `UR4 - 1`—and When That Holds vs. Breaks

The core delta calculation is a single line ([aiket/placement/payload.py](../../aiket/placement/payload.py#L223)):

```python
kind, reg_num, inc_pc, step = chosen_pool[0]
addend = -step if site_pc > inc_pc else 0
```

In `mla_decode.cu`, once the last real use of `kv` in the current iteration completes, the compiler schedules `UIADD3 UR4, UR4, 0x1, URZ` early in the loop body (e.g., `0x210`) to prepare the next iteration's branch condition ahead of time:

```text
Loop entry (0x180): UR4 was just initialized to 0
  ├──► [Site 1] qk_gemm start (site_pc = 0x180 <= 0x210)  ──► addend = 0 (reads UR4 = 0 → decoded 0)
  ├──  /*0210*/ UIADD3 UR4, UR4, 0x1, URZ                  ◄── early increment! UR4 is now 1
  ├──► [Site 3] softmax start (site_pc = 0x660 > 0x210)   ──► addend = -1 (reads UR4 = 1 → decoded 1 + (-1) = 0)
  ├──► [Site 5] pv_gemm start (site_pc = 0x730 > 0x210)   ──► addend = -1 (reads UR4 = 1 → decoded 1 + (-1) = 0)
  └──  /*0970*/ @P0 BRA 0x180
```

This avoids emitting an extra runtime arithmetic instruction on the GPU to subtract `1` (note: reading a `UR` payload still requires a `UR → GPR` move, and normal event records are written as usual); instead, `addend = -1` is stored in `patched.json` and the offline decoder uniformly reconstructs `((raw_payload if has_payload else 0) + addend) & 0xffffffff` (ranges take their payload from the `start`/`push` endpoint).

> **Important boundary (validity conditions and counterexamples)**:
> `site_pc > inc_pc` **compares raw linear PC addresses only**—it does not check whether `inc_pc` carries an execution predicate, whether `inc_pc` dominates `site_pc`, or whether another instruction between `inc_pc` and `site_pc` overwrites the same register!
> The heuristic is therefore accurate only when **every relevant iteration path unconditionally executes that single increment and no other instruction clobbers the register before `site_pc` reads it**.
> Counterexample: if `0x20` becomes predicated (`@UP0 UIADD3 UR4, UR4, 0x1, URZ`) or `0x40` inserts `UMOV UR4, 0x7`, the heuristic currently still binds `UR4 -1` silently with no warning. On complex control flow, always inspect `--dry-run` alongside `nvdisasm`, override with `--payload` when needed, or switch to Chapter 07's dual-build sentinels.

---

## 6.5 Two Other Payload Paths: Integer Literals and `--payload` Overrides

In `apply_payload_binding()` ([aiket/placement/payload.py](../../aiket/placement/payload.py#L254)) and `resolve_line_sites_from_listing()` ([lines.py:388](../../aiket/placement/lines.py#L388)), priority runs from highest to lowest:

1. **Explicit CLI override `--payload NAME=UR4-1` / `NAME=R12+0`**: overrides by site `name` (if the same `name` is passed multiple times, the last one wins), applying to both `start`/`end` endpoints of a range and to non-`sync` single points; validates register encodability via `validate_register(arch)` (SM90 `UR0..UR62`, SM120 `UR0..UR79`, GPR `R0..R254`);
2. **Pure integer literal (e.g., `AIKET_POINT("done", 99)`)**: sets `payload_register=None, payload_ur=None, payload_addend=99`, reads no GPU register, and decodes offline as `0 + 99` (note: whether the device-side probe can omit storing the payload word also depends on whether the entire plan satisfies `stop` mode, zero `sync` sites, and zero register payloads across all sites—see Chapter 14);
3. **Automatic loop-variable inference**: runs only when a source macro carries a payload expression (which is why only the two `start` sites passing `kv` in the lab below bind `UR4`, while the argument-free `end` sites stay at default zero payload); on failure, falls back to zero payload and emits a `WARNING`.

---

## 6.6 Hands-On Lab (CPU Only)

> Prerequisites: run from the repository root with Python `>= 3.10` and a writable temporary directory. The snippet uses a synthetic fixture (only the `BRA` instruction word is encoded; all other slots use placeholder `0` words so we can focus purely on the scanner and inferrer).

The lab runs two rounds:
- **Round 1 (normal unconditional increment)**: verifies that commented-out fake macros are ignored, `qk_gemm` infers `UR4`, `softmax` infers `UR4 -1`, and `done` infers `const 99`;
- **Round 2 (two boundary demos)**: (a) adding `@UP0` to `0x20` demonstrates that the heuristic **does not check predicates** and still returns `UR4 -1`; (b) adding a second `UIADD3 UR4` in the loop demonstrates that **multiple candidates degrade safely to a warning**.

```python
from pathlib import Path
import tempfile
from aiket.isa.emit import Control, encode_bra
from aiket.lines import (
    format_line_site_preview,
    resolve_line_sites_from_listing,
    scan_source_markers,
)

cuda_src = """\
// AIKET_START("fake_in_comment", kv);
__global__ void demo(int n) {
    /* AIKET_START("fake_block", kv); */
    for (int kv = 0; kv < n; ++kv) {
        AIKET_START("qk_gemm", kv);
        int x = kv;
        AIKET_END("qk_gemm");

        AIKET_START("softmax", kv);
        int y = x + 1;
        AIKET_END("softmax");
    }
    AIKET_POINT("done", 99);
}
"""

with tempfile.TemporaryDirectory() as tmp:
    cu_path = Path(tmp) / "demo.cu"
    cu_path.write_text(cuda_src)
    ranges, points = scan_source_markers([cu_path])
    print("Scanned ranges:", [(r.name, r.start_line, r.end_line, r.start_payload_expr) for r in ranges])
    print("Scanned points:", [(p.name, p.phase, p.line, p.payload_expr) for p in points])

    words = [0] * 7
    words[5] = encode_bra(0, False, 0x50, 0x10, Control())
    text_bytes = b"".join(w.to_bytes(16, "little") for w in words)

    def make_listing(inc_line: str, extra_inc: str = "FADD R7, R6, R4 ;") -> str:
        return f"""
        .section .text.demo,"ax",@progbits
demo:
        //## File "{cu_path}", line 4
        /*0000*/ UMOV UR4, URZ ;
        //## File "{cu_path}", line 6
        /*0010*/ LDG.E R4, [R2.64] ;
        //## File "{cu_path}", line 4
        /*0020*/ {inc_line}
        //## File "{cu_path}", line 10
        /*0030*/ MUFU.EX2 R6, R4 ;
        //## File "{cu_path}", line 4
        /*0040*/ {extra_inc}
        //## File "{cu_path}", line 4
        /*0050*/ @P0 BRA `(.L_x_1) ;
        //## File "{cu_path}", line 14
        /*0060*/ EXIT ;
"""

    plan = resolve_line_sites_from_listing(
        make_listing("UIADD3 UR4, UR4, 0x1, URZ ;"), "demo", text_bytes, ranges=ranges, points=points
    )
    print("\n--- Round 1: Normal unconditional increment ---")
    print(format_line_site_preview(plan))

    # Counterexample A: predicate the increment with @UP0; heuristic still returns UR4 -1 (no warning)
    plan_pred = resolve_line_sites_from_listing(
        make_listing("@UP0 UIADD3 UR4, UR4, 0x1, URZ ;"), "demo", text_bytes, ranges=ranges, points=points
    )
    sm_pred = plan_pred["sites"][2]
    print("\n--- Round 2A: Predicated @UP0 UIADD3 (heuristic caveate) ---")
    print("softmax start:", sm_pred.get("payload_ur"), sm_pred.get("payload_addend"), sm_pred["source_resolution"]["warnings"])

    # Counterexample B: two UIADD3 UR4 candidates in the loop; uniqueness check rejects safely with warning
    plan_dup = resolve_line_sites_from_listing(
        make_listing("UIADD3 UR4, UR4, 0x1, URZ ;", "UIADD3 UR4, UR4, 0x1, URZ ;"),
        "demo", text_bytes, ranges=ranges, points=points,
    )
    sm_dup = plan_dup["sites"][2]
    print("--- Round 2B: Two UIADD3 UR4 candidates (rejected safely) ---")
    print("softmax start:", sm_dup.get("payload_ur"), sm_dup.get("payload_addend"), sm_dup["source_resolution"]["warnings"])
```

Expected output:

```text
Scanned ranges: [('qk_gemm', 5, 7, 'kv'), ('softmax', 9, 11, 'kv')]
Scanned points: [('done', 'mark', 13, '99')]

--- Round 1: Normal unconditional increment ---
AIKET Site Placement Preview (Source <-> SASS)
==============================================================================
Kernel : demo   Sites : 5

[1] qk_gemm start  (demo.cu:macro L5 -> L6)
    PC      : 0x0010  (loop: 0x10..0x50)
    Prev    : /*0000*/ UMOV UR4, URZ  [demo.cu:4]
    At PC   : /*0010*/ LDG.E R4, [R2.64]  [demo.cu:6]  <-- probe inserted BEFORE this
    Source  : 6 | int x = kv;
    Payload : UR4 (inferred from loop 'kv' at demo.cu:4 (inc@0x20))

[2] qk_gemm end  (demo.cu:macro L7 -> L6)
    PC      : 0x0020  (loop: 0x10..0x50)
    Prev    : /*0010*/ LDG.E R4, [R2.64]  [demo.cu:6]
    At PC   : /*0020*/ UIADD3 UR4, UR4, 0x1, URZ  [demo.cu:4]  <-- probe inserted BEFORE this
    Source  : 6 | int x = kv;

[3] softmax start  (demo.cu:macro L9 -> L10)
    PC      : 0x0030  (loop: 0x10..0x50)
    Prev    : /*0020*/ UIADD3 UR4, UR4, 0x1, URZ  [demo.cu:4]
    At PC   : /*0030*/ MUFU.EX2 R6, R4  [demo.cu:10]  <-- probe inserted BEFORE this
    Source  : 10 | int y = x + 1;
    Payload : UR4 -1 (inferred from loop 'kv' at demo.cu:4 (inc@0x20))

[4] softmax end  (demo.cu:macro L11 -> L10)
    PC      : 0x0040  (loop: 0x10..0x50)
    Prev    : /*0030*/ MUFU.EX2 R6, R4  [demo.cu:10]
    At PC   : /*0040*/ FADD R7, R6, R4  [demo.cu:4]  <-- probe inserted BEFORE this
    Source  : 10 | int y = x + 1;

[5] done mark  (demo.cu:macro L13 -> L14)
    PC      : 0x0060  (loop: outside loop)
    Prev    : /*0050*/ @P0 BRA `(.L_x_1)  [demo.cu:4]
    At PC   : /*0060*/ EXIT  [demo.cu:14]  <-- probe inserted BEFORE this
    Source  : 14 | }
    Payload : const 99 (zero-overhead literal payload)

Static SASS ranges [start_pc, end_pc)
  qk_gemm [0x10, 0x20)  instructions=1
  softmax [0x30, 0x40)  instructions=1  MUFU.EX2=1

--- Round 2A: Predicated @UP0 UIADD3 (heuristic caveate) ---
softmax start: 4 -1 []
--- Round 2B: Two UIADD3 UR4 candidates (rejected safely) ---
softmax start: None 0 ["payload expr 'kv' could not be uniquely inferred from -lineinfo; pass --payload softmax=R<n>|UR<n> or --marked M.cubin"]
```

Notice the `Static SASS ranges [start_pc, end_pc)` block appended at the end of Round 1: `softmax [0x30, 0x40)` deterministically counts `MUFU.EX2=1`, supplying the static opcode inventory used later for hardware cycle-floor cross-checking (see [Chapter 22](22-reading-production-traces.md)).

---

## Summary & Next Chapter

This chapter walked through the entire single-build zero-intrusion macro chain: the evaluation boundaries of the three macro families, the capabilities and limits of the line-by-line source scanner, and the five-step loop induction-variable heuristic together with its validity conditions. Like Chapter 05's `--range`, its output converges onto the exact same `sites.json` contract.

When you want higher-precision deterministic anchoring, need a non-loop GPR payload already computed inside `U` (or an affine `+imm` offset of one), or already have an `M.cubin` compiled with `iket-cuda`, turn to [07 Dual-Build `pmevent.mask` Sentinels and `U <-> M` Context Fingerprint Matching](07-sentinel-and-fingerprint-match.md)—keeping in mind that `M.cubin` is used solely offline for matching and never executes on the GPU, so runtime overhead matches single-build mode exactly.
