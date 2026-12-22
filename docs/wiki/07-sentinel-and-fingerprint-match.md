# 07 Dual-Build `pmevent.mask` Sentinels and `U <-> M` Context Fingerprint Matching

> Compatibility examples in this chapter refer to `archive/official-iket-compat`. See [Getting Started](../../GETTING_STARTED.md) for current commands.

> Language: **English** | [中文](07-sentinel-and-fingerprint-match.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand when single-build `-lineinfo` inference reaches its limit, master the minimal dual-build recipe (`U.cubin` + `M.cubin`) and `pmevent.mask` sentinel mechanism (including which payloads can and cannot be recovered), work through `match.py`'s four-stage deterministic scoring formula by hand, run a three-round CPU lab demonstrating register-renaming votes, silent payload loss on magic mismatch, and `needs_review=True` on duplicated copies, and inspect the standard `sites.json` contract passed from Part 2 to the Part 3 splicer.
>
> **Source**: [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh), [aiket/include/aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh), [aiket/placement/match.py](../../aiket/placement/match.py)

---

## 7.1 Zero-Extra-GPU-Overhead Dual-Build Sentinels: Positioning and Capability Boundaries

Chapter 06's loop-variable heuristic recognizes only constant-step `for` counters. When you control the build of an in-house CUDA / CUTLASS kernel and face any of the scenarios below, dual-build sentinel mode (`aiket trace --cubin U.cubin --marked M.cubin` or standalone `aiket match U.cubin M.cubin -o sites.json`) is the high-precision deterministic frontend of choice:

1. **High-precision deterministic anchoring for controlled builds**: `pmevent.mask` sentinels pin semantic sites directly in `M.cubin`, resisting cross-line code motion better than bare line ranges and enforcing a strict `needs_review` gate on ambiguous copies;
2. **Non-loop GPR payloads**: recording a task ID `req_id` already computed by the kernel (or a single-layer affine offset such as `tile_idx + 1`) that is not a `for` loop counter and cannot be inferred from `-lineinfo` alone;
3. **Existing `iket-cuda` `M.cubin` binaries**: extracting recording shapes automatically from an existing `iket-cuda` `M.cubin` as candidate standalone sites.

> **Core positioning: in standalone dual-build mode, `M.cubin` NEVER executes on the GPU — zero extra GPU runtime overhead**
> Readers seeing "dual-build" often worry that `M.cubin`'s sentinels will slow down the GPU or alter register allocation. In fact, on the standalone dual-build path (`aiket trace --cubin U.cubin --marked M.cubin` / `aiket match`), **`M.cubin` is used solely offline on the host for `U <-> M` context fingerprint matching to produce `sites.json`, and is never loaded onto the GPU**. The binary actually spliced and launched on the GPU is still the completely clean `U.cubin` (only when benchmarking the official IKET `U + M -> A` baseline does `run-iket` run `M.cubin`). For equivalent spliced probes and payloads, standalone dual-build costs only one extra offline host compilation—its **GPU runtime overhead is identical to single-build (`--source`) and `--range` mode**.

At the same time, establish one essential **payload-recovery boundary** up front—dual-build matching is not magic: it can **only recover a value in `U.cubin` that `U` itself already computes and holds in some GPR (or differs from by a single `MOV`/`VIADD`/`IADD3` constant add/sub)**:

| Case | Source Example | Recoverable via `U <-> M` Voting? | Why |
| :--- | :--- | :---: | :--- |
| **Value (or affine offset) already exists in `U`** | `req_id` or `tile_idx + 1` (where `tile_idx` participates in kernel math/addressing) | **Yes** | `M` passes that register into the sentinel (or backtraces one `IADD3` layer to the base register), and structurally matched neighbor instructions vote out the corresponding GPR in `U` |
| **Expression computed solely for the sentinel** | `page_table[idx]` (`U` never looks up this table) or `req_id * 1024 + split_idx` (`U` never forms that combination) | **No!** | The `"r"` constraint forces that value to exist only in **`M`** (and evaluating the expression itself may touch memory); clean `U` holds no register with that value, so neighborhood voting either finds no match or votes the wrong register |

---

## 7.2 Minimal Dual-Build Recipe and `pmevent.mask` Sentinel Mechanics

Note that Chapter 06's named macros (`AIKET_START/END`) always expand to `do {} while (0)` and **cannot** be turned into sentinels by setting `-DAIKET_ENABLE=1`. To use the dual-build sentinel path, source code must use explicit site IDs (`1..63`) via `AIKET_DECLARE_*` + `AIKET_RANGE_*`/`AIKET_MARK*` (see [aiket_markers.cuh](../../aiket/include/aiket_markers.cuh#L20-L59)) or the `iket-cuda` compatibility macros ([aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh#L45-L99), where ID `63` is reserved by default for `IKET_RANGE_POP()`'s LIFO stack):

```cpp
#include "aiket_markers.cuh"
AIKET_DECLARE_RANGE(1, 2, "qk_wgmma");  // 1 -> start, 2 -> end

__global__ void attn_kernel(/* ... */) {
    // ...
    AIKET_RANGE_START_PAYLOAD(1, tile_idx + 1);
    // ...
    AIKET_RANGE_END(2);
}
```

Compile two cubins from the **same source, same architecture, and same optimization flags** (both with `-lineinfo`):

```bash
nvcc -arch=sm_90a -O3 -lineinfo -DAIKET_ENABLE=0 -I aiket/include -cubin attn.cu -o U.cubin
nvcc -arch=sm_90a -O3 -lineinfo -DAIKET_ENABLE=1 -I aiket/include -cubin attn.cu -o M.cubin

# Emit candidate sites.json directly, or pass straight to aiket trace --cubin U.cubin --marked M.cubin
aiket match U.cubin M.cubin -o sites.json
```

Look at [aiket/include/aiket_markers.cuh](../../aiket/include/aiket_markers.cuh#L22-L59) to see exactly what `-DAIKET_ENABLE=1` emits into `M.cubin`:

```cpp
// 1. Embed metadata string in ELF constant memory (note: IKET_DECLARE_START_END also writes "_END:end:" for id+1):
//    matched by regex AIKET_SITE:(\d+)(_END)?:([a-zA-Z_]+):([^\x00]{1,128})\x00
__device__ __constant__ __attribute__((used)) const char
    __aiket_site_meta_1[] = "AIKET_SITE:1:start:qk_wgmma";

// 2. The sentinel itself touches no global/shared memory (aside from evaluating the user's payload expression):
unsigned int _aiket_payload_val = (unsigned int)(payload_u32);
asm volatile(
    "{\n\t"
    ".reg .pred %%aiket_p;\n\t"
    "setp.eq.u32 %%aiket_p, %0, %1;\n\t"
    "@%%aiket_p pmevent.mask %2;\n\t"
    "}\n\t"
    : : "r"(_aiket_payload_val),
        "n"(0x5a1e7000u | (unsigned int)(id)),
        "n"(0x100u | (unsigned int)(id)));
```

Compiled to SASS, those two sentinel instructions look like this:

```text
/*0040*/  ISETP.EQ.U32.AND P0, PT, R9, 0x5a1e7001, PT ;   ◄── "r" constraint forces M to place payload in GPR R9
/*0050*/  @P0 PMTRIG 0x101 ;                              ◄── marker_id = 0x101 - 0x100 = 1
```

A few metadata-extraction details in [aiket/placement/match.py](../../aiket/placement/match.py#L139):
- `AIKET_SITE:<id>_END:<phase>:<name>\0` automatically maps its site ID to `id + 1`;
- On duplicate IDs, later occurrences overwrite earlier ones; if no metadata matches an ID, it falls back to `('point', f'site_{marker_id}')` (with ID `63` defaulting to `('pop', 'iket_pop')`).

### Bounded Windows: Tracing One Affine Layer Back and Stripping Temporary Instructions

When the user passes `tile_idx + 1`, the compiler typically inserts `IADD3 R9, R7, 0x1, RZ` ahead of `ISETP`. `detect_markers_in_m()` ([aiket/placement/match.py](../../aiket/placement/match.py#L150)) handles this with three bounded scans (without building a full basic-block or whole-function dataflow graph):

```text
  [Backward <= 16: _trace_affine_payload]     [Backward <= 15: pair ISETP]      [Forward <= 24: _reg_read_after]
  Stops at BRA/RET/EXIT/BSSY/BSYNC/JMP/CALL   Runs only when PMTRIG is pred'd   Stops early on unpredicated write to R9
  Matches 1-layer VIADD / IADD3(...,RZ) / MOV Checks pred + magic 0x5a1e7000|id If R9 is never read after, adds R9's def
  ──► extracts (base=R7, addend=+1, def_idx)  ──► finds payload_reg_m = R9      to span_indices to strip from m_clean
```

> **One source detail worth remembering**: `_reg_read_after()` ([aiket/placement/match.py](../../aiket/placement/match.py#L189)) currently tests `reg_token in tok` as a substring check (for example, searching for `R9` when a later operand contains `R90` conservatively treats `R9` as read later, leaving its defining instruction unstripped without affecting extraction of `(base=R7, addend=+1)`).

### Pass 2 Fallback: Capabilities and Limits of Legacy `iket-cuda` Windows

Only when Pass 1 finds **zero** lightweight `PMTRIG 0x101..0x13f` sentinels does `detect_markers_in_m()` enter Pass 2 (the two modes are never mixed; see [aiket/placement/match.py](../../aiket/placement/match.py#L204)):
- Scans `CS2R`-family instructions referencing `SR_GLOBALTIMERLO`, then searches up to 11 instructions forward for `STS [UR...]` or `STS [R...]` and `PMTRIG` (also absorbing an immediately preceding `ELECT` if it belongs to the IKET frame);
- Extracts a payload only from the source register of an `STS` containing `+0x4]`;
- **Boundary**: Pass 2 recognizes recording window shapes only—it does not recover original `iket-cuda` event names or paired phases, emitting synthetic `iket_site_*` / `iket_evt_*` names with `phase='point'`. If you need full official IKET protocol and collection fidelity, use the official `U + M -> A` backend in Chapter 16 rather than the standalone `--marked` frontend.

---

## 7.3 Four-Stage Deterministic Fingerprint Matching (With a Full Hand Calculation at `U@0x30`)

Adding sentinels to `M` often causes the compiler to renumber registers (`R7` in `M` becomes `R14` in `U`), rename branch labels, and perturb local scheduling. `match_sites_between_cubins()` ([aiket/placement/match.py](../../aiket/placement/match.py#L404)) sees through these perturbations in four stages:

### Stage 1: Operand Normalization (`_normalize_operands`)

Each instruction is compressed to `structural_sig = f'{opcode}|{_normalize_operands(operands)}'` (note: **leading execution predicates are excluded from the signature**):
- Strips `.reuse`; maps `R<n>→R`, `UR<n>→UR`, `P0..P6→P`, `B<n>→B`, and parenthesized `(.L_x_N)→LBL`;
- **Preserves immediates and constant bank offsets** (matching `CONST_RE = c\[0x...\]\[0x...\]` adds `+0.5` to that instruction's scoring weight).

### Stage 2: Coarse `difflib` Alignment After Sentinel Stripping (`_build_coarse_anchor_map`)

Stripping `marker_indices` from `m_rows` yields `m_clean` (note: if every instruction were stripped so `m_clean=[]`, this raises `IndexError`; a trailing sentinel with no following clean instruction falls back to the last index of `m_clean`).

Both `m_clean` and `u_rows` are then projected onto `(opcode, first user frame's (basename, line_no))` sequences and aligned with `difflib.SequenceMatcher(None, m_tokens, u_tokens, autojunk=False)`. Endpoints of all matching blocks of length `>= 2` define a piecewise-linear anchor map (falling back to proportional length scaling if no such blocks exist), producing an expected position `expected_u` for each site.

### Stage 3: Three-Term Weighted Scoring Formula (Hand-Computing `U@0x30 = 1.00`)

Around `M`'s anchor `clean_after`, AIKET extracts **up to 8** forward instructions (`after_window`) and **up to 8** reverse-ordered preceding instructions (`before_window`), then evaluates every candidate `u_idx` in `U`:

```text
total(u_idx) = sass_score (max 0.55) + line_score (max 0.35) + prox_score (max 0.10)
```

1. **`sass_score = 0.32 * after_sim + 0.23 * before_sim`**:
   - Per-step weight `w = (2.0 if in HIGH_SIGNAL_FAMILIES else 1.0) + (0.5 if CONST_RE matches else 0.0)`, with step `0` immediately adjacent to the anchor multiplied by `1.5×`;
   - Greedily picks the best unused `U` instruction across `slack ∈ (0, 1, -1, 2, -2, 3)` with offset penalty `1.0 - 0.12 * |slack|`; three similarity tiers: exact `structural_sig` = `1.0`, same `opcode` = `0.78`, same `family` = `0.45`.
2. **`line_score = min(0.35, 0.20 * stack_after_sim + 0.12 * stack_before_sim + boundary_bonus)`**:
   - `_call_stack_similarity(a, b)`: `1.0` if identical; if outermost frames `a[-1] == b[-1]` match, `0.45 + 0.50 * (common / max(len(a), len(b)))` from the shared suffix; if first frames share the same file, `0.72 * exp(-dist / 4.0)`;
   - When the first frames of `u_before`, `u_after`, and `marker_user_stack` share the same file and satisfy `u_before_line <= marker_line <= u_after_line`, `boundary_bonus = 0.08`.
3. **`prox_score = 0.10 * exp(-|u_idx - expected_u| / radius)`** (`radius = max(32.0, 0.05 * len(u_rows))`): supplies a bounded global position prior.

Hand-check `U@0x30` (index `3`) in Section 7.5's lab below:
- Both before and after windows match verbatim at `slack=0` → `sass_score = 0.32 * 1.0 + 0.23 * 1.0 = 0.55`;
- Both user stacks match verbatim and line `12 <= 14 <= 15` → `line_score = min(0.35, 0.20 + 0.12 + 0.08) = 0.35`;
- `expected_u = 3.0 == u_idx` → `prox_score = 0.10 * exp(0) = 0.10`;
- **Total score `= 0.55 + 0.35 + 0.10 = 1.00`**!

### Stage 4: Neighborhood Register-Slot Voting (`_infer_u_payload_register`)

Once `best_u_idx` is chosen, AIKET scans every instruction containing `payload_base_reg_m` in `m_clean[anchor-40 : anchor+40]` (half-open), looking in `u_rows[u_anchor-50 : u_anchor+50]` for the highest-scoring `U` instruction with the same opcode and GPR count:

```text
sim = (0.55 if structural_sig matches else 0.35) + 0.30 * stack_sim + 0.15 * exp(-|(u_idx - u_anchor) - rel| / 10.0)
```

Whenever `best_sim >= 0.65`, it casts `weight = max(1, round(best_sim * 10))` votes for the register at the matching 0-based GPR slot in `best_u`. In the lab below, `M`'s `IMAD R8, R7, 0x40, R2` has `R7` at 0-based slot `1`, matching `U`'s `IMAD R18, R14, 0x40, R4` (`sim = 1.0`), immediately casting `10` votes for `R14`. Note: if any votes exist, the highest-voted register wins (**ties do not emit an extra warning**); only zero votes return `None` and trigger `needs_review`.

---

## 7.4 What Triggers Review (and Which Silent Boundary Still Needs Human Verification)

`match_sites_between_cubins()` ([aiket/placement/match.py](../../aiket/placement/match.py#L404)) sets `needs_review = True` whenever any of the following holds:

| Trigger Condition | Default Threshold | Meaning |
| :--- | :---: | :--- |
| **`confidence < 0.72`** | `confidence_threshold = 0.72` | Context diverges too much between `U` and `M` |
| **`margin < 0.05`** | `margin_threshold = 0.05` | Top two candidates score too close together (e.g., symmetric unrolled copies where the bounded proximity prior cannot separate them cleanly) |
| **`payload_base_reg_m` present but voting failed** | `u_payload_reg is None` | `M` extracted a payload register, but neighborhood voting found no matching GPR in `U` |

**Note the Python API vs. CLI split**: `match_sites_between_cubins()` and the standalone command `aiket match` only emit `sites.json` annotated with `needs_review` and `top_candidates` (top 3); the gate that actually prints the warning and exits before splicing lives in **`aiket trace --marked`** (see [aiket/__main__.py](../../aiket/__main__.py#L233)). Passing `--dry-run` also runs Chapter 05's `audit_site_ranges()` static SASS opcode audit over the matched pairs and prints the placement preview (see [aiket/placement/match.py](../../aiket/placement/match.py#L576)). After an engineer or Agent inspects/edits `sites.json`, pass it directly with `--sites sites.json`, or override the gate with `--allow-review`.

> **A silent boundary you must know (magic mismatch drops payload)**:
> `detect_markers_in_m()` accepts any in-range `PMTRIG 0x101..0x13f` as a site; **it populates `payload_base_reg_m` only when `PMTRIG` is predicated and an `ISETP` matching the exact magic `0x5a1e7000 | id` appears within 15 instructions before it**. If a compiler rewrite or manual typo breaks the magic constant (e.g., `0x5a1e7002` instead of `0x5a1e7001`), `payload_base_reg_m` stays `None`—the site still matches its PC with a high score and `needs_review=False`, yet **`payload_register` silently becomes `None`**! When reviewing `sites.json`, always check the expected site count, phases, and that every payload-bearing site actually has a non-null `payload_register`.

---

## 7.5 Hands-On Lab (CPU Only)

> Prerequisites: run from the repository root with Python `>= 3.10`. In this lab, `R14` (`U`) and `R7` (`M`) are assumed live on entry, and the listing uses the real Hopper instruction `HGMMA.64x64x16.F32.BF16` with lowercase `x` (relying on `INSN_RE` in `aiket/isa/lineinfo.py`).

Three rounds show every core mechanism and boundary in one run:
- **Round 1**: clean unique match + affine `+1` backtrace + `R7 → R14` renaming vote (`confidence=1.0`);
- **Round 2**: duplicate all 7 instructions of `U` at `+0x70` (simulating two symmetric unrolled loop copies), triggering `confidence=1.0, margin=0.0196, needs_review=True`;
- **Round 3**: deliberately change `M`'s magic from `0x5a1e7001` to `0x5a1e7002`, reproducing the silent boundary where `needs_review=False` yet `payload_register=None`.

```python
from aiket.match import match_sites_between_cubins

u_body = """
        //## File "/work/attn.cu", line 10
        /*0000*/ LDC.64 R4, c[0x0][0x160] ;
        //## File "/work/attn.cu", line 11
        /*0010*/ IMAD R18, R14, 0x40, R4 ;
        //## File "/work/attn.cu", line 12
        /*0020*/ LDG.E.64 R20, [R18.64] ;
        //## File "/work/attn.cu", line 15
        /*0030*/ HGMMA.64x64x16.F32.BF16 R32, desc[UR4], desc[UR6] ;
        //## File "/work/attn.cu", line 16
        /*0040*/ IADD3 R14, R14, 0x1, RZ ;
        //## File "/work/attn.cu", line 17
        /*0050*/ STG.E.64 [R18.64], R20 ;
        //## File "/work/attn.cu", line 18
        /*0060*/ EXIT ;
"""

u_listing = '.section .text.attn_kernel,"ax",@progbits\nattn_kernel:\n' + u_body

def make_m_listing(magic_hex: str = "0x5a1e7001") -> str:
    return f"""
        .section .text.attn_kernel,"ax",@progbits
attn_kernel:
        //## File "/work/attn.cu", line 10
        /*0000*/ LDC.64 R2, c[0x0][0x160] ;
        //## File "/work/attn.cu", line 11
        /*0010*/ IMAD R8, R7, 0x40, R2 ;
        //## File "/work/attn.cu", line 12
        /*0020*/ LDG.E.64 R10, [R8.64] ;
        //## File "/work/attn.cu", line 14
        /*0030*/ IADD3 R9, R7, 0x1, RZ ;
        //## File "/work/aiket_markers.cuh", line 52 inlined at "/work/attn.cu", line 14
        /*0040*/ ISETP.EQ.U32.AND P0, PT, R9, {magic_hex}, PT ;
        //## File "/work/aiket_markers.cuh", line 53 inlined at "/work/attn.cu", line 14
        /*0050*/ @P0 PMTRIG 0x101 ;
        //## File "/work/attn.cu", line 15
        /*0060*/ HGMMA.64x64x16.F32.BF16 R32, desc[UR4], desc[UR6] ;
        //## File "/work/attn.cu", line 16
        /*0070*/ IADD3 R7, R7, 0x1, RZ ;
        //## File "/work/attn.cu", line 17
        /*0080*/ STG.E.64 [R8.64], R10 ;
        //## File "/work/attn.cu", line 18
        /*0090*/ EXIT ;
"""

m_meta = b"\x00AIKET_SITE:1:start:qk_wgmma\x00"

# Round 1: unique match + affine backtrace + R7 -> R14 voting
p1 = match_sites_between_cubins(u_listing, make_m_listing(), m_meta, "attn_kernel")
s1 = p1["sites"][0]
print("Round 1:", p1["matching_summary"])
print(f"  PC={s1['original_pc']:#06x} payload=R{s1['payload_register']}{s1['payload_addend']:+d} conf={s1['matching']['confidence']} margin={s1['matching']['margin']} review={s1['matching']['needs_review']}")

# Round 2: duplicate U into two symmetric copies (+0x70) to trigger narrow-margin gate
import re
u_copy2 = re.sub(r"/\*([0-9a-fA-F]+)\*/", lambda m: f"/*{int(m.group(1), 16) + 0x70:04x}*/", u_body)
p2 = match_sites_between_cubins(u_listing + u_copy2, make_m_listing(), m_meta, "attn_kernel")
s2 = p2["sites"][0]
cands = [(hex(c["original_pc"]), c["score"]) for c in s2["matching"]["top_candidates"][:2]]
print(f"Round 2 (duplicated U): review={s2['matching']['needs_review']} margin={s2['matching']['margin']} reason={s2['matching']['reason']!r} top2={cands}")

# Round 3: wrong magic 0x5a1e7002 demonstrates silent payload drop
p3 = match_sites_between_cubins(u_listing, make_m_listing("0x5a1e7002"), m_meta, "attn_kernel")
s3 = p3["sites"][0]
print(f"Round 3 (wrong magic) : PC={s3['original_pc']:#06x} payload={s3['payload_register']} conf={s3['matching']['confidence']} margin={s3['matching']['margin']} review={s3['matching']['needs_review']}")
```

Expected output:

```text
Round 1: {'total_sites': 1, 'auto_resolved': 1, 'needs_review': 0, 'u_instructions': 7, 'm_instructions': 10, 'm_clean_instructions': 7}
  PC=0x0030 payload=R14+1 conf=1.0 margin=0.2661 review=False
Round 2 (duplicated U): review=True margin=0.0196 reason='narrow margin (0.020 < 0.05)' top2=[('0x30', 1.0), ('0xa0', 0.9804)]
Round 3 (wrong magic) : PC=0x0030 payload=None conf=0.8648 margin=0.1517 review=False
```

---

## 7.6 Unified Intermediate Contract `sites.json`: Where Every Frontend and Agent Refinement Converges

`sites.json` is the **unified intermediate contract** for AIKET's entire frontend layer—whether produced by Chapter 05's `--range`, Chapter 06's zero-intrusion macros (`--source`), this chapter's dual-build `--marked` / `aiket match`, or an engineer / Coding Agent refining PCs from `nvdisasm`, every path converges on the same splice input JSON containing top-level `kernel` and `sites` (with frontend-specific optional metadata such as `source_resolution` or `matching`; see [aiket/placement/lines.py](../../aiket/placement/lines.py#L388), [aiket/placement/match.py](../../aiket/placement/match.py#L404), and [aiket/instrumentation/standalone.py](../../aiket/instrumentation/standalone.py)):

```json
{
  "site_id": 1,
  "original_pc": 48,
  "meaning": "qk_wgmma start",
  "name": "qk_wgmma",
  "phase": "start",
  "payload_register": 14,
  "payload_ur": null,
  "payload_addend": 1,
  "matching": { "confidence": 1.0, "margin": 0.2661, "needs_review": false }
}
```

This contract defines a clean split between deterministic tooling and agentic judgment:
- **One-shot deterministic generation for routine kernels**: standard CUDA, CUTLASS, and Triton kernels generate `sites.json` directly via `--source`, `--marked`, or `--range` without manual disassembly reading;
- **On-demand Agent refinement for extreme kernels**: only when extreme template unrolling, heavy cross-line code motion, or multi-branch convergence in large third-party kernels triggers `--dry-run` warnings (`reordered`, `loop_mismatch`, `needs_review`, async-without-wait) or post-capture anomalies (`Unmatched > 0` or measured cycles below hardware throughput floors) does an engineer or Coding Agent read `nvdisasm` to refine `sites.json`;
- **Identical downstream engine**: passing a refined plan (preserving top-level exact `kernel` and per-site `original_pc`/`meaning`) via `aiket trace --cubin U.cubin --sites sites.json --dry-run` runs the exact same `audit_site_ranges()` static SASS audit (see [aiket/__main__.py](../../aiket/__main__.py#L244)) and feeds the identical SASS splicer, CUPTI injector, and trace decoder downstream.

Two schema details: first, when a site has no register payload, both `payload_register` and `payload_ur` are `null` (pure literals populate only `payload_addend`); second, when downstream `standalone.py` encounters full register saturation at `original_pc` and nudges the probe within its local ±3-instruction window, the splice report records both the user-requested `requested_pc` and the final placed `original_pc` (see [`RecordProbe.to_report()`](../../aiket/instrumentation/schedule.py#L34)).

---

## Summary & Part 3 Preview

This completes **Part 2 (Frontend Localization, Chapters 04–07)**! Starting from the `.cubin` ELF64 container, we traced `-lineinfo` tables, zero-intrusion macro scanning and loop induction-variable inference, and dual-build sentinels with context fingerprint matching—all converging onto a single `sites.json` contract.

Next begins **Part 3 (SASS Static Analysis, Chapters [08](08-reading-sass-and-operands.md)–[12](12-usetmaxreg-roles-and-predicate-borrow.md))**—unpacking NVIDIA 128-bit SASS decoding, CFGs with `BSSY`/`BSYNC`/`BREAK` convergence stacks, fixed-point liveness analysis, OPEX control words and scoreboard / asynchronous WGMMA hazards, and Hopper `USETMAXREG` dynamic quotas with full predicate borrowing. Start with [08 Reading NVIDIA SASS: 128-bit Instruction Words, Operands, and Wide Register Decoding](08-reading-sass-and-operands.md).
