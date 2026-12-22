# 16 Official IKET Compatible Backend: How `restore_original_compute()` Re-Houses `U`'s Compute Stream Inside `M`'s Shell

> Compatibility examples in this chapter refer to `archive/official-iket-compat`. See [Getting Started](../../GETTING_STARTED.md) for current commands.

> Language: **English** | [中文](16-official-iket-backend.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand the division of roles between the Official IKET compatible backend and the Standalone backend; master how `restore_original_compute()` transplants the native compute stream of uninstrumented production kernel `U` into the ELF shell of ordinary IKET build `M`; study placeholder address reuse (`UR` caching vs. `R`-bank address carrying), the observed 13-cycle `ELECT` guard-age spacing, `store_retirement_frontier()` deferred store retirement, and `iket.Context` metadata-conservation validation.
>
> **Source**: [aiket/restore.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py), [aiket/native.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/native.py), [aiket/flow.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/flow.py), [aiket/pipeline.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/pipeline.py)

---

## 16.1 Two Backends, Two Roles: Self-Contained vs. Shell-Borrowing Restoration

After Chapters 13–15, you might wonder: if Standalone mode can emit its own probes, manage its own ring buffer, and run without any external profiler library, why does AIKET still ship `aiket/restore.py` + `aiket/native.py` + `aiket/pipeline.py:optimize()`?

The answer is **upstream ecosystem compatibility**: when a production stack is already wired into the official IKET (`iket-cuda`) collector, custom binary event tables, and downstream trace parsers, you want to **preserve the official IKET event interface, collector, record format, and decoded output untouched**, fixing only the compiler perturbation problem—where inserting IKET macros in source causes `ptxas` to degrade main-loop scheduling and inflate register usage!

Compare the two backends side by side:

| Dimension | Standalone Backend (`standalone.py`) | Official IKET Backend (`restore.py` + `pipeline.py:optimize`) |
| :--- | :--- | :--- |
| **Input** | 1 uninstrumented cubin **`U`** + site plan | **Paired** SM90 cubins: **uninstrumented `U`** + **official IKET-marked `M`** + `sites.json` |
| **Probe Origin** | Encodes self-contained `STG.E` + `UR` cursor from scratch via `emit.py` | Extracts official `SR_CLOCKLO`/`SR_GLOBALTIMER` + `LOP3.LUT` + `STS` + `PMTRIG` templates from `M`, remapping registers, guards, and OPEX control words |
| **Who Performs Final Writes** | AIKET's own `INIT`/`STG.E` probes write directly at runtime | Official IKET collector patches placeholder `STS` instructions at `PMTRIG` anchors into official cursor global stores when loading `A.cubin` |
| **ELF Shell Source** | Appends a parameter to `U` and replaces its `.text` directly | **Borrows `M`'s ELF shell** (preserving official IKET metadata sections) and replaces `.text` with "`U`'s native compute + remapped official placeholder probes" |
| **Source-Operand Retirement** | Self-contained (`wait_mask` immediately on probe's `UIADD3.64`) | **Deferred retirement frontier** (`store_retirement_frontier`): pushes `STS`'s `read_barrier` wait downstream to the first frontier that could overwrite sources or reuse the slot (with in-place waits for predicate restoration and colocated probes), overlapping source-capture latency wherever possible |

---

## 16.2 Strict ABI Verification and the Four-Step Shell-Borrowing Pipeline

Open [aiket/restore.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py#L78-L168). Rather than splicing immediately, `restore_original_compute()` first enforces strict ABI identity between `U` and `M`:
- Both must have **`arch == 90`** (the official IKET backend is currently scoped and validated exclusively for observed SM90 forms);
- Kernel symbol name, `parameter_base`, `parameter_size`, `shared_size`, and the entire `.nv.constant0.<kernel>` constant bank must match **byte for byte**;
- Any `U` containing indirect branch targets (`indirect_targets`), `BRX`, or `c[0x4]` accesses is rejected outright;
- `U` must not touch **`UR0` or `UR1`**, which are reserved for the official IKET auxiliary cursor (`{'UR0', 'UR1'} & used` is rejected immediately).

It then assembles `U`'s compute stream and `M`'s probe templates into `M`'s ELF shell in four steps (see [restore.py:721-793](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py#L721-L793) and [L929-L995](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py#L929-L995)):
1. **Remap Each Site's Native Template**: Remaps the registers, guard predicate, and OPEX control words of `[template_start..template_end]` (`CS2R` / `LOP3.LUT` / `STS` / `PMTRIG`) in `M` onto globally untouched GPRs (`unused_gprs`), predicates, and scoreboard slots chosen by physical availability analysis on `U`; when caching a `UR` placeholder address and dropping the template's `ULEA`, the removed `ULEA`'s stall cycles are accumulated onto the preceding instruction to conservatively preserve issue spacing;
2. **Restore `U`'s Resource Attributes**: Preserves `M`'s `0x0A` parameter-section index prefix in `M`'s `.nv.info.<kernel>` while restoring the remaining attributes from `U`; in the global `.nv.info`, restores all resource entries for this kernel from `U` (setting `EIATTR_REGCOUNT 0x2F` to `U.register_count + extra_registers`);
3. **Relocate `U`'s Branches and Replace `M`'s `.text`**: Writes the final `.text` via `container.replace_text(..., pc_map, entry_map=entry_map)`;
4. **`metadata_snapshot()` Static Metadata Comparison & Disassembly Gate** ([pipeline.py:94-160](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/pipeline.py#L94-L160)): Parses both original `M` and transformed `A` with official `iket.Context`, asserting exact equality of `ranges`, `events`, and per-kernel `(event_id, payload_type)` multisets, then runs `nvdisasm --print-line-info-inline` before writing `A.cubin` + `A.json` (note: this is file-level static verification; actual loading, numerical correctness, dynamic record completeness, and matched timing still require live GPU validation in the application).

---

## 16.3 Two Placeholder-Address Reuse Forms: `UR` Caching vs. `R`-Bank Address Carrying

When official IKET templates store timestamps to the shared-memory placeholder address `STS [addr], Rts`, the compiler emits one of two register banks (`address_bank`):

1. **`UR` Placeholder Address (Common Case)**:
   Locates `ULEA URx, URr, off, 0x18` and its preceding `S2UR URr, SR_CgaCtaId` in `M`'s first template. AIKET selects one globally unused `address_register` from `UR2..UR61`, emits just **2 initialization instructions** at kernel entry (`initialization`) to precompute and cache the placeholder address, and elides `ULEA` from every subsequent site (transferring its stall cycles to the previous instruction);
   - Note the empirical hardware detail at [restore.py:918-921](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py#L918-L921): an **8-cycle stall** (`Control(stall=8, yield_flag=False, write_barrier=0)`) plus `wait_mask=1` must remain between `S2UR` and `ULEA`—relying on the scoreboard wait alone failed native cluster verification.
2. **`R`-Bank (GPR) Paired Address Carrying (e.g., `PUSH`/`POP` Pairs, Requires `native_effects=True`)**:
   When `M` uses `LEA Raddr, Rrank, 0x20, 0x18` + `STS [Raddr]`, AIKET requires the caller to specify in `sites.json` the `address_source_pc` (paired `PUSH` site), `address_rank_register`, and original definition/consumer witnesses for `SR_CgaCtaId` (`address_rank_definition_pc` / `address_rank_consumer_pc`), verifies that paired sites belong to the same source-proven role and that all `STS` instructions in `M` share a unique reaching `LEA` definition (predicated sites must also declare `full_warp_election=True`), and invokes **`carried_address_lifetime()`** in [aiket/native.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/native.py#L50-L93) to prove strictly:
   - No path bypasses `PUSH` to reach `POP`;
   - No path from `PUSH` to `POP` **crosses a `USETMAXREG` quota change**, hits another site, or reads/writes `Raddr` in any original instruction, and every PC along the way satisfies `Raddr < guaranteed_cap - 2`!

---

## 16.4 Three Core Safety Mechanisms: 13-Cycle Election Spacing, Deferred Retirement Frontier, and Clock Policy

### 1. Observed `ELECT` Form & 13-Cycle First-Guard Spacing ([aiket/native.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/native.py#L96-L141))

- `native_election_form()` filters all `ELECT P[0-6], URZ, PT` instructions in `M` by text match and asserts that after masking out the control word and destination predicate bits, their encoding set equals `{0x380000000000000003f782f}` exactly—rejecting any other form;
- `preserve_guard_readiness()` scans forward from `ELECT` to the first instruction whose low 3 guard bits `(word >> 12) & 7 == predicate`, sums the intervening `stall` cycles `elapsed`, and if it falls short of **`minimum_age = 13`** (a conservative rule tailored to this observed SM90 form), adds the deficit into `ELECT`'s own `stall` field (enabling `yield_flag=True` whenever `stall > 11`, and failing closed if the adjusted stall would exceed 15).

### 2. Deferred Retirement Frontier: `store_retirement_frontier()` ([aiket/isa/flow.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/flow.py#L151-L184) & [restore.py:576-603](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py#L576-L603))

Whereas Standalone retires `STG` source capture immediately at the end of each probe, the official IKET backend goes further: **it lets `STS`'s `read_barrier = slot` fly free downstream along the original kernel's CFG, inserting the wait only at the frontier where `read_barrier` (waiting for store source-operand capture) must finally be reclaimed!**

Starting from `site_pc`, `store_retirement_frontier()` traverses all outgoing control-flow paths and stops—recording that PC in `frontier`—as soon as any of the following holds:
1. An original instruction **overwrites** any register currently read by the store (`held & row.writes`, preventing WAR hazards);
2. An original instruction **reuses** the same scoreboard slot (`read_barrier == slot` or `write_barrier == slot`), or already carries an unguarded `wait_mask & (1 << slot)`;
3. It encounters `USETMAXREG.DEALLOC.CTAPOOL` (source capture must finish before relinquishing registers);
4. It reaches **`EXIT`** or any node with no successors;
5. It reaches the **next instrumentation site** or loops back to `site_pc` itself (recorded in `probe_frontier`, merged into `retire_before_probe` on the probe's first instruction).

Among all candidate `(scratch, predicate, slot)` tuples, `restore.py:588` prefers the one maximizing **`gap` (the minimum static PC delta from `site_pc` to the frontier, or `0` if any frontier PC is a `< site_pc` back-edge)**; meanwhile, whenever **predicate restoration (`preserved_predicate`)** or a **colocated following probe (`following_colocated`)** is present, AIKET takes the in-place wait path (waiting for `1 << slot` directly on the `ISETP` restore instruction or the next probe's first instruction instead of deferring downstream). Materializing frontier waits strictly respects predication:
- Unpredicated original instruction: ORs `1 << slot` directly into that instruction's existing `Control.wait_mask` (**zero extra instructions**);
- Predicated original instruction (e.g., `@P1 FADD`): **never injects `wait_mask` onto a predicated instruction**; instead, `prefix_waits` inserts an unconditional `NOP (wait_mask = 1 << slot)` right before it!

### 3. Clock Policy and the Three Clock Domains ([aiket/restore.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py#L22-L29) & [L317-L368](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py#L317-L368))

`restore_original_compute()` classifies each template's clock domain automatically:
- **`sm`**: `SR_CLOCKLO` only (low-overhead cycle counter);
- **`sync`**: `SR_CLOCKLO` + 64-bit `SR_GLOBALTIMER` (combined `CS2R` or split `LO`/`HI`, written via `STS.64 [...+0x8]`);
- **`global`**: reads `SR_GLOBALTIMERLO` directly.

Static admission is governed by `clock_policy` ([restore.py:890-904](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/restore.py#L890-L904)):
- **`sm_first` (default)**: Permits `sm` sites, but whenever any `sm` site is present it requires at least one static `sync` site in the plan (note: this is a static site check and does not automatically guarantee that every SM hits enough runtime anchors or achieves a specific nanosecond accuracy);
- **`sm_uncalibrated`**: Allows pure `sm` cycle tracing without requiring a `sync` site;
- **`global_only`**: Accepts only `global` templates and rejects all `sm` / `sync` templates.

---

## 16.5 Hands-On Lab (CPU Only)

> Prerequisites: Run from the repository root with Python `>= 3.10`.

Test the official IKET backend's two signature safety algorithms on real SM90 machine words:
1. **`preserve_guard_readiness()`**: Feed an `ELECT P2` with `stall=2` followed 4 cycles later by `@P2 STG`, and watch it bump `ELECT`'s `stall` from `2` to `9` to satisfy `minimum_guard_age_cycles = 13` (staying at `yield=False` since `9 <= 11`);
2. **`store_retirement_frontier()`**: Run on a branching micro-kernel to observe how `SB1` source-capture retirement is deferred cleanly to `0x30` (where branch A overwrites `R10`) and `0x40` (`EXIT` on branch B) instead of stalling in place!

```python
from aiket.flow import control_flow, store_retirement_frontier
from aiket.isa import Control
from aiket.isa.emit import encode_bra, encode_cs2r_clock32, encode_stg_ur
from aiket.native import preserve_guard_readiness
from aiket.operands import decode_register_instruction

# 1. Test preserve_guard_readiness (observed SM90 PT-input ELECT form + CS2R + @P2 STG)
observed_elect_pt = 0x380000000000000003f782f
p_dst = 2
words = [
    Control(stall=2, yield_flag=False).apply(observed_elect_pt | (p_dst << 81)),
    encode_cs2r_clock32(10, Control(stall=4, yield_flag=False)),
    encode_stg_ur(10, 4, 0, p_dst, 32, Control(stall=1, yield_flag=False, read_barrier=1)),
]
info = preserve_guard_readiness(words, election_index=0)
new_ctrl = Control.from_word(words[0])
print(
    f"guard_readiness: old_age={info['old_guard_age_cycles']} -> final_age={info['final_guard_age_cycles']} "
    f"| elect stall {info['election_stall_before']}->{info['election_stall_after']} (yield={new_ctrl.yield_flag})"
)

# 2. Test store_retirement_frontier (probe at 0x00 holding R10 + P2 + SB1)
bra = encode_bra(0, False, 0x10, 0x40, Control(stall=1, yield_flag=False))
rows = [
    decode_register_instruction(0x00, Control(stall=1, yield_flag=False).apply(0), "FADD R2, R2, R3"),
    decode_register_instruction(0x10, bra, "@P0 BRA 0x40"),
    decode_register_instruction(0x20, Control(stall=1, yield_flag=False).apply(0), "FMUL R4, R4, R5"),
    decode_register_instruction(0x30, Control(stall=1, yield_flag=False).apply(0), "IADD3 R10, R2, R4, RZ"),  # overwrites R10!
    decode_register_instruction(0x40, Control(stall=1, yield_flag=False).apply(0), "EXIT"),                   # branch B exits!
]
by_pc = {r.pc: r for r in rows}
succ = control_flow(rows)
frontier, probe_frontier = store_retirement_frontier(by_pc, succ, 0x00, held={"R10", "P2"}, slot=1, site_pcs={0x00})
print(f"retirement_frontier={[hex(p) for p in sorted(frontier)]} | probe_frontier={[hex(p) for p in sorted(probe_frontier)]}")
```

Expected output:

```text
guard_readiness: old_age=6 -> final_age=13 | elect stall 2->9 (yield=False)
retirement_frontier=['0x30', '0x40'] | probe_frontier=[]
```

Notice how clean the result is:
- `ELECT` originally had only `2 + 4 = 6` cycles before `@P2`; `preserve_guard_readiness()` automatically raises `ELECT`'s `stall` from `2` to `9` (`9 + 4 = 13`, keeping `yield=False` since `9 <= 11` so no warp switch is forced!);
- `store_retirement_frontier()` glides past `0x00`, `0x10`, and `0x20`—none of which touch `R10`, `P2`, or `SB1`—and defers the `SB1` wait precisely to `0x30` (where branch A overwrites `R10`) and `0x40` (where branch B exits)!

---

## Summary & Preview of Part 5

That wraps up **Part 4 (Binary Splicing & Relocation, Chapters `13`–`16`)**! We now know how to encode 128-bit SM90/SM120 probe instructions, assemble zero-atomic hot paths and branchless ring buffers, relocate `BRA`/`BSSY`/`CALL.REL`/`BRX` cleanly, and restore `U`'s compute stream inside `M`'s shell with deferred retirement frontiers for official IKET compatibility.

Now our patched `.cubin` is ready on disk—**so when running real PyTorch, Triton, CUTLASS, or CUDA Graph workloads in Standalone mode, how does AIKET intercept and swap the `.cubin` into the GPU without editing a single line of user code, transparently append the extra parameter to the launch argument list, calibrate clocks across SMs, and emit Perfetto `.pftrace` files (and how do `graph.hpp` / `cute.py` replace graph nodes and embedded images on the official IKET path)?**

Next up, **Part 5 (Runtime Interception, Calibration & Visualization, Chapters [17](17-cupti-injection-and-cache.md)–[20](20-compact-binary-pftrace-and-merge.md))** dives into the C++ CUPTI injector, JIT / CUDA Graph / CuTe integration, linear SM clock calibration, and the compact binary `.pftrace` renderer!
