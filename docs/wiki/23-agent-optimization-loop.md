# 23 Code-as-Policy: Automated Kernel Optimization & Rule-Hardening Loops with Coding Agents

> Language: **English** | [中文](23-agent-optimization-loop.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand AIKET's core "Code-as-Policy" architectural philosophy—decoupling a Coding Agent's semantic reasoning and exploration from deterministic Python/C++ rule engines—master the three low-token data interfaces built for agents, walk through both practical loops ("optimizing production kernels" and "evolving AIKET's rule library"), and internalize five non-negotiable engineering guardrails against fabrication, hardcoding, and conflated verification tiers.
>
> **Source**: [AGENTS.md](../../AGENTS.md), [.agents/skills/optimize-kernel/SKILL.md](../../.agents/skills/optimize-kernel/SKILL.md), [aiket/analysis/decode.py](../../aiket/analysis/decode.py)

---

## 23.1 Why Does AIKET Choose "Code-as-Policy" Instead of Letting Agents Hand-Write SASS Per Kernel?

Feeding raw traditional profiler dumps (`nsys` / `ncu`) or bare SASS disassembly straight into a Coding Agent for automated kernel optimization typically hits three walls:

1. **Explosive output volume overflows context windows**: Full Chrome Trace JSON files easily reach `500 MB – 1 GB`, far beyond what an agent can read; truncating to the first 100 lines yields only cold-start noise.
2. **Metrics disconnected from source semantics**: Hardware counters such as `smsp__warp_issue_stalled_wait` cannot directly tell an agent whether line 246's softmax or line 486's FP8 dequantization is setting the pace.
3. **Having an agent emit bespoke SASS per kernel is extraordinarily fragile**: Change an input shape, bump the `nvcc` version, or shift register pressure by 1 GPR and the patch immediately breaks—with zero reusability or regression coverage.

AIKET's **Code-as-Policy** split assigns each half what it does best:
- **Agents handle semantics and exploration**: Read kernel source and phase boundaries, diagnose unknown `nvdisasm` instructions or edge-case control flow, interpret low-token summaries, and formulate optimization hypotheses.
- **Deterministic code handles proof and emission**: Every validated general rule (operand decoding, CFG/liveness/hazard fixed points, 128-bit encoding, relocation, and calibration) hardens into deterministic modules with **zero dispatch by kernel name, fixed PC, shape, or known register number**, backed by CPU unit tests and fail-closed error gates.

```text
  +-----------------------------------------------------------------------+
  |                 AIKET x Coding Agent Automated Loop                   |
  |                                                                       |
  |   1. Choose Sites        2. Static Audit +         3. Floor Check &   |
  |   Deterministic CLI         Capture                   Diagnosis       |
  |   (Agent refines     --->  aiket trace --dry-run  ---> Verify p50_cyc |
  |   sites.json only on       checks Static SASS &       >= hw floor;    |
  |   extreme kernels)         async-wait before GPU      read summary /  |
  |         ^                        ^                    load_trace CTA  |
  |         |                        +- If below floor: fix sites.json ---+
  |         |               5. Strict Regression        4. Implement Fix  |
  |         +-------------     Gate                  <--- Edit kernel /   |
  |                            Matched Stock U check      schedule, or    |
  |                            accuracy + latency         harden ISA rule |
  +-----------------------------------------------------------------------+
```

---

## 23.2 Three Low-Token Data Interfaces Designed for Agents

AIKET makes "machine-readable, tiny by default, drill down on demand" its native contract:

1. **`summary.json` (~3 KB / ~800–1,000 tokens for a completed single-GPU Standalone capture)**:
   Single-GPU top-level keys directly expose global health (`active_warps`, `unmatched_events`, `overflow_warps`, `effective_sm_clock_mhz`), per-phase quantiles (`phase_stats`), the representative CTA anchor (`cta_summary.median_cta`), and tail outliers (`top_slowest`). In multi-rank merged summaries, per-GPU details live under `ranks` and cross-rank aggregates under `combined_phase_stats`.
2. **`aiket.load_trace(out_dir, cta=..., sm=..., include_events=False)` (on-demand local drill-down)**:
   Uncompressed `trace.bin` is mapped via read-only `mmap` (`.bin.gz` is decompressed first). Pass 1 still scans whole-device warp headers for calibration (and active warp records if inline `sync` sites exist), while Pass 2 decodes only the requested `cta` / `sm` slice—letting an agent pull `median_cta` or an outlier SM rapidly to measure inter-round gaps.
3. **`aiket trace --cubin U.cubin <site-source> --dry-run` (offline zero-GPU source ↔ SASS pre-audit & static opcode check)**:
   Requires `--cubin U.cubin` (runtime `--kernel`-only mode does not run offline dry-runs) and uniformly supports `--range`, `--source`, `--marked`, and `--sites sites.json`. Plans with `source_resolution` (`--range`/`--source`) expand `At PC`, `Prev`, `enclosing_loops`, and inferred `Payload` notes; `--marked --dry-run` and PC-authored `--sites --dry-run` display site PCs, static splice register declarations, and the appended **`Static SASS ranges [start_pc, end_pc)` opcode counts and async-without-wait warnings** (see [Chapter 05](05-lineinfo-and-occ-regions.md)). Routine kernels generate `sites.json` in one deterministic CLI run; only when extreme template unrolling or multi-branch convergence triggers warnings or runtime `Unmatched > 0` does an Agent inspect `nvdisasm` to refine `sites.json` (note that `Unmatched` is a runtime pairing metric checked after an actual capture).

---

## 23.3 Two Practical Closed Loops: Optimizing Production Kernels vs. Evolving AIKET Itself

### Loop A: Automatically Optimizing Your CUDA / Triton Kernel

A battle-tested prompt constraint template when directing a Coding Agent to optimize a custom FlashMLA or Triton decode kernel:

```text
Goal: Reduce kernel latency without degrading numerical accuracy (max_abs_err <= 1e-3).
Constraints:
1. Run `aiket trace --cubin U.cubin <site-source> --dry-run` first to verify start/end PCs,
   static GPR declarations, and `Static SASS ranges [start_pc, end_pc)` opcode counts /
   async-without-wait warnings.
2. Run a baseline capture, confirm Unmatched = 0 and Overflow = 0, then cross-check each
   phase's measured `p50_cycles` against the hardware throughput floor implied by the
   dynamically executed instructions (e.g., on H100 SM90 with 4 SFUs per SMSP, each
   dynamically executed full-warp `MUFU.EX2` has a floor of >= 8 cycles). Whenever
   `measured_cycles < theoretical_floor`, first verify your floor model/cohort assumptions,
   then diagnose missed instructions / wrong `@OCC` / issue-vs-completion / 26-bit SM-counter
   wrap, repair `sites.json` (or add `--sync`), and re-verify before reading `summary.json`
   and calling `aiket.load_trace("out_dir", cta=median_cta)` to propose an evidence-backed edit plan.
3. After each change, run matched comparisons on the same GPU:
   - Numerical verification (against unmodified Stock U)
   - Pure GPU kernel latency (uninjected Stock U, median of warmed-up CUDA Events / CUPTI Activity)
   - If net speedup does not clear measurement noise, revert the change and log the negative result honestly.
```

### Loop B: Code-as-Policy — Evolving AIKET's General Rules (Including Official IKET Acceptance)

Whenever AIKET hits a fail-closed error on a new kernel or compiler release—such as `ValueError: Unsupported predicate destination at 0x9fe0: VOTEU.ANY UR8, UPT, PT` encountered on H100 FA3 `D=128`, or the lowercase `HGMMA.64x64x16` regex bug in `aiket/isa/lineinfo.py` and the sequential-edge blocking `±window_shift` bug in `aiket/instrumentation/standalone.py` uncovered during Codex review while writing this handbook—[AGENTS.md](../../AGENTS.md) and [.agents/skills/optimize-kernel/SKILL.md](../../.agents/skills/optimize-kernel/SKILL.md) enforce a strict four-step evolution and acceptance discipline:

1. **Isolate a minimal reproduction**: Starting from existing human-named observation sites and the original kernel, use `nvdisasm -c` to pinpoint the exact instruction or control-flow pattern triggering the refusal, verifying register read/write and hardware hazard semantics.
2. **Generalize into a reusable rule—never specialize**: Implement by instruction family or structural invariant inside `aiket/isa/`, `aiket/isa/operands.py`, `aiket/isa/hazards.py`, `aiket/instrumentation/standalone.py`, or `aiket/restore.py`. **Never dispatch by kernel name, fixed PC, input shape, or known register number.**
3. **Lock in CPU regression unit tests**: Add tests under `tests/` covering positive variants and negative edge cases so the fix cannot regress.
4. **Full on-GPU & matched acceptance (official IKET `U + M → A` vs. `F(M)` / `F(A)`)**:
   - On the official IKET backend path, generate candidate `A` from `U + M → A`, confirm **what the application actually loaded**, and compare the collector-patched executables **`F(M)` vs. `F(A)`**: check event meaning, participating warps/lanes, payloads, logical access counts, buffer guarantees, full official records, and numerical output.
   - Timing benchmarks must retain **all three groups—`U`, ordinary IKET (`F(M)`), and candidate (`F(A)`)**—on an unchanged workload using paired order-swapped runs plus an A/A noise baseline, explicitly stating whether measurements cover the target kernel alone or the full call.
   - Standalone paths likewise require numerical equivalence, complete records (`Unmatched = 0`, `Overflow = 0`), and matched latency measurements; exploratory code with no net benefit or single-kernel hacks never stay in the repository.

---

## 23.4 Five Ironclad Engineering Guardrails for Agent Loops

Distilled from [AGENTS.md](../../AGENTS.md) and [SKILL.md](../../.agents/skills/optimize-kernel/SKILL.md):

1. **Strictly separate pure kernel latency from injector host overhead**: `aiket profile` executes `cuMemsetD8Async` to zero the trace buffer before each launch; therefore, judge kernel speedups on **uninjected clean Stock `U`** using warmed-up CUDA Events or CUPTI Activity.
2. **Never wave through ambiguous matches, unmatched events, or physically impossible cycle counts**: When `trace --marked` flags `needs_review`, `--dry-run` shows missing core opcodes or async-without-wait warnings, a capture reports `Unmatched > 0` or `Overflow warps > 0`, or measured `p50_cycles < theoretical_floor` (see [Section 22.6](22-reading-production-traces.md#226-verifying-site-accuracy-static-opcode-audit--hardware-cycle-floor-cross-check)), repair `sites.json` or buffer capacity and re-verify first—never attribute performance to a skewed span or drop events silently to tidy up a report.
3. **Keep observation semantics strictly matched**: Before/after phase comparisons must measure identical hardware boundaries (e.g., both ending after `WARPGROUP.DEPBAR.LE`, never comparing issue time in one build against completion wait in another).
4. **Land only empirically beneficial general rules**: Keep failed experiments, zero-benefit patches, raw traces, and experiment journals outside the product repository.
5. **Distinguish verification tiers honestly**: Clearly separate conclusions backed by **source inspection / CPU unit tests / native GPU collection / binary fidelity checks / matched perturbation measurements**—never present a CPU smoke test as a silicon performance guarantee.

---

## 23.5 Hands-On Lab (CPU Only)

> Prerequisite: Run from the repository root with Python `>= 3.10`.

In 15 lines of Python, observe AIKET's **Fail-Closed + General Rule** boundary directly (here `word=0` demonstrates static text read/write projection for supported forms): feed `decode_register_instruction()` two modeled general-rule instructions (`VOTEU.ANY UR8, UPT, PT` and `HGMMA.64x64x16.F32.BF16`) alongside an unknown fictional instruction (`FICTIONAL_OP R1, R2`), and watch it return exact read/write sets for modeled instructions while immediately raising `UnsupportedStaticDecodeError` on the unknown opcode:

```python
from aiket.isa import UnsupportedStaticDecodeError
from aiket.operands import decode_register_instruction

samples = [
    (0x00, "VOTEU.ANY UR8, UPT, PT"),
    (0x10, "HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0"),
    (0x20, "FICTIONAL_OP R1, R2"),
]

for pc, asm in samples:
    try:
        row = decode_register_instruction(pc, 0, asm)
        print(f"OK   {pc:#04x} {asm:56s} -> reads={len(row.reads):2d}, writes={len(row.writes):2d}")
    except UnsupportedStaticDecodeError as exc:
        print(f"FAIL {pc:#04x} {asm:56s} -> {type(exc).__name__}: {exc}")
```

Expected output:

```text
OK   0x00 VOTEU.ANY UR8, UPT, PT                                   -> reads= 0, writes= 1
OK   0x10 HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0  -> reads= 4, writes=32
FAIL 0x20 FICTIONAL_OP R1, R2                                      -> UnsupportedStaticDecodeError: Unsupported predicate/control semantics at 0x20: FICTIONAL_OP
```

Look at the final line: on encountering unknown opcode `FICTIONAL_OP`, AIKET immediately raises `UnsupportedStaticDecodeError` (in Standalone `optimize_standalone()`, only when automatic fallback is allowed and `UnsupportedStaticDecodeError` is caught does it retry via `nvdisasm --print-life-ranges`; if still unsafe, it aborts honestly) rather than pretending the instruction reads/writes nothing and corrupting a production kernel. That is the core safety invariant of Code-as-Policy.

---

## Handbook Wrap-Up & Appendix

Congratulations on completing the full **23-chapter AIKET Technical Handbook**—from GPU execution hierarchy and your first zero-edit trace, through ELF `.cubin` parameter appending, SASS dataflow/OPEX/WGMMA/quota analysis, 128-bit instruction encoding and four-category relocation, zero-trampoline CUPTI injection, multi-SM clock calibration, and zero-dependency `.pftrace` streaming, all the way to empirical SM90/SM120 differences, production LLM trace reading, and automated Coding Agent loops.

Whenever you want a quick lookup for any low-level abbreviation or domain term, turn to the appendix: [99 GPU Low-Level & AIKET Glossary](99-glossary.md).
