# 12 Hopper `USETMAXREG` Warp-Role Budgets, Reserved Tail GPRs, and Full-Predicate Borrowing

> Language: **English** | [中文](12-usetmaxreg-roles-and-predicate-borrow.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand how Hopper (SM90) dynamic register reallocation (`USETMAXREG`) gives different warpgroups inside the same kernel vastly different usable GPR limits; walk through the path-sensitive finite-state machine in `register_budgets()`; learn the empirically grounded SM90/SM120 tail-reservation rule (`guaranteed_cap - 2`); and master AIKET's three escape hatches that preserve `+0 GPR` even at saturated PCs—scoreboard reclamation, `SEL`/`ISETP` borrowing when all 7 predicates are live, and observation-safe `±3`-instruction local window shifting.
>
> **Source**: [aiket/roles.py](../../aiket/roles.py), [aiket/standalone.py](../../aiket/standalone.py)

---

## 12.1 When One Kernel Has "24 Registers in One Warp and 232 in Another"

In static pre-Hopper kernels, an entire kernel shares a single register budget—the `EIATTR_REGCOUNT (0x2F)` value read from global `.nv.info` in Chapter 04.

Starting with Hopper (SM90), warp-specialized production kernels such as FlashAttention-3 and FlashMLA routinely use PTX `setmaxnreg` (compiled to SASS `USETMAXREG`) to repartition the SM's 64K register file dynamically at runtime:
- At launch, `EIATTR_REGCOUNT` might be `168` (all 12 warps start with 168 GPRs each).
- Immediately after entry, the **producer warpgroup (`WG0`)** executes `USETMAXREG.DEALLOC.CTAPOOL 24`, returning 144 registers to the CTA pool and keeping only **`R0..R23`**.
- The **consumer warpgroups (`WG1` / `WG2`)** execute `USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 232` (inside a retry loop), claiming those freed registers to expand their ceiling to **`232`**.

Consider what happens if static analysis ignores dynamic budgets:
- If a probe in `WG0` after `DEALLOC 24` sees that `R30` is absent from both `live` and `holds` and borrows `R30`, the kernel **crashes out-of-bounds** (`WG0` no longer owns `R30`).
- Conversely, if analysis does not recognize that `WG1` succeeded at `TRY_ALLOC 232` and assumes the launch-time ceiling of `168` still applies, it misses the entire `R168..R229` register headroom inside `WG1`.

---

## 12.2 Path-Sensitive Budget State Machine: Tracking the `TRY_ALLOC` Retry Loop in `register_budgets()`

Look at the real SASS sequence emitted for Hopper's `setmaxnreg.inc` (see the comments in [aiket/roles.py](../../aiket/roles.py#L121-L236)):

```text
  ┌──► 0x10: USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 232    # try growing to 232; UP0=True on success, False on failure
  │    0x20: PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0   # copy uniform predicate UP0 to thread predicate P0 (0x80 = AND(PT,PT,UP0))
  └─── 0x30: @!P0 BRA 0x10                            # on failure, loop back to 0x10 and retry!
       0x40: ... consumer main compute ...            # reachable ONLY when P0==True (i.e., UP0==True)!
```

A naive path-insensitive dataflow merge arriving at `0x30` would conclude that the failure state (`cap = 168`) can also fall through to `0x40`, computing `guaranteed_caps[0x40] = min(168, 232) = 168` and losing the expansion completely.

`register_budgets()` ([aiket/roles.py](../../aiket/roles.py#L172-L236)) solves this cleanly by carrying **both the active quota and live boolean predicate facts in each finite state `(cap, original_cap, facts)`**:

1. **Split into two correlated states at `USETMAXREG.TRY_ALLOC.CTAPOOL UPk, requested`**:
   - Failure state: `(cap, original_cap, retained | {UPk: False})` (keeps `cap`, records `UPk == False`).
   - Success state: `(requested, original_requested, retained | {UPk: True})` (raises cap to `requested`, records `UPk == True`).
   - Enforces sanity checks at the same time: `requested` must lie in `24..256`, be a multiple of `8`, and be `>= cap` (while `DEALLOC` must be `<= cap`).
2. **Track `PLOP3.LUT` predicate copies**: Recognizes `PLOP3.LUT Pd, PT, PT, PT, [!]UPk, 0x80, 0` (`0x80` is the 3-input truth table `A & B & C`; with `A = B = PT`, this reduces to `Pd = [!]UPk`) and propagates `UPk`'s boolean value to `P0`.
3. **Prune branches precisely at `BRA` / `BRA.U` using known facts**:
   - When state `(168, ..., {P0: False})` reaches `0x30: @!P0 BRA 0x10`, `guard_value = not False = True`, so it **can only take the branch back to `0x10`** and never leaks into `0x40`.
   - When state `(232, ..., {P0: True})` reaches `0x30: @!P0 BRA 0x10`, `guard_value = not True = False`, so it **can only fall through to `0x40`**.
4. **Invalidate overwritten predicate facts**: Any instruction writing a predicate clears its stale fact (`retained = {p: v for p, v in facts if p not in instruction.writes}`), so unknown definitions only lose precision and never fabricate a successful allocation. Finally, each reachable PC takes `guaranteed_caps[pc] = min(possible_caps[pc])`. Note the explicit modeling assumption: **the original kernel's launch configuration and warpgroup `setmaxnreg` protocol are assumed valid** (the analyzer checks quota bounds and monotonicity, not CTA-wide deadlock freedom); under that assumption, `guaranteed_caps[pc]` is a sound lower bound across all reaching paths.

---

## 12.3 The Two Reserved Tail Registers (`guaranteed_cap - 2`)

Once `guaranteed_caps[cand_pc]` is known, can the splicer freely borrow every GPR in `0 .. guaranteed_cap - 1`?

**No.** Across observed SM90 and SM120 production kernel images (including H20 static `240`, H100 dynamic `160`, and SM120 RTX 6000D `238` and `255` kernels), AIKET enforces an empirically grounded conservative backend rule: **reserve the top 2 register indices below the nominal quota ceiling and never borrow them** (for example, `guaranteed_cap = 240` yields usable prefix `R0..R237`, and `255` yields `R0..R252`), avoiding faults from touching backend- or hardware-reserved tail slots.

Both [aiket/standalone.py](../../aiket/standalone.py#L76) (`_usable_gpr_cap()`) and [aiket/roles.py](../../aiket/roles.py#L115-L118) enforce this cap strictly:

```python
SM90_RESERVED_TAIL_GPRS = 2
cap = max(0, min(guaranteed_cap - SM90_RESERVED_TAIL_GPRS, 255))
# Allocatable scratch GPRs lie strictly in range(0, cap) (e.g., guaranteed_cap=168 -> R0..R165)
```

> Note two additional helpers in `roles.py` (primarily serving Chapter 16's official IKET backend and native liveness-table mode):
> - `warp_lifetime_accesses(rows, role_facts)`: takes caller-supplied, source-proven `RoleFacts` (`block_threads` plus each warp's known branch outcome at role-dispatch branches)—never guessing roles automatically—and computes the set of warps that can reach each PC along with their lifetime access sets.
> - `apply_quota_edits(rows, edits)`: when explicitly requested by the caller, deterministically rewrites the 8-bit `USETMAXREG` immediate field (opcode `0x9c8`, bits `32..39`, range `24..248` in steps of 8) without performing any speculative quota search.

---

## 12.4 Three Zero-GPR Escape Hatches for Saturated Sites

In 240- or 255-register production kernels, even with exact dynamic budgets and the six-way hazard union, a hot PC can still hit three forms of resource exhaustion: **all 6 scoreboard slots occupied**, **all 7 predicates live**, or **zero free GPRs at that exact PC**.

`splice_standalone_sm_clock()` ([aiket/standalone.py](../../aiket/standalone.py#L951-L1080)) applies three staged zero-GPR escape hatches to land probes without increasing the kernel's GPR count by even 1. If all three escape hatches are exhausted and no legal register/predicate assignment exists, the splicer **refuses to guess and raises `ValueError` (fail-closed)**:

### Escape Hatch 1: Scoreboard Slot Reclamation (`_pick_free_scoreboard`)

The standalone probe's `STG.E` needs 1 scoreboard slot (`read_barrier = sb_slot`) to guard its source register until the immediately following `UIADD3.64` drains it via `wait_mask`. What if all 6 slots `SB0..SB5` are already occupied by the original kernel at that PC?

Rather than aborting, AIKET selects one slot `sb_slot`, marks `reclaimed = True`, and stamps `wait_mask = 1 << sb_slot` on the probe's **first instruction**: this safely drains the original kernel's in-flight operation on that slot before borrowing it for the probe's `STG.E` (and the probe drains the slot again before exiting, leaving zero residual holds).

### Escape Hatch 2: Borrowing a Live Predicate When All 7 Are Busy (`SEL` Save + `ISETP.NE.AND` Restore)

Every probe needs 1 predicate `p_guard` (`P0..P6`) to receive `ELECT p_guard` (electing the single writer lane per warp). What if `P0..P6` are all in `unavailable` (very common inside fused softmax/mask loops)?

Look at [aiket/standalone.py](../../aiket/standalone.py#L996-L1018) and `_build_record_words()` ([L384-L428](../../aiket/standalone.py#L384-L428)):
1. Filter `P0..P6` for candidates that have **no in-flight scoreboard read or write hold** (absent from both `holds.reads` and `holds.writes`). If the caller explicitly requested `preserve_predicate` and that predicate is under an active hold, that candidate PC is rejected even if another predicate is free; if all 7 predicates have active async holds, AIKET raises cleanly.
2. Borrow 1 extra free GPR `r_save_pred` (raising an ordinary event probe's scratch requirement from 1 free GPR to 2).
3. At probe entry, emit **`SEL r_save_pred, RZ, 0x1, !p_guard`**, losslessly saving the 1-bit boolean `p_guard` as integer `0` or `1` in `r_save_pred`.
4. Run the normal `ELECT p_guard` + `CS2R` + `LEA` + `@p_guard STG.E` + `UIADD3.64` sequence.
5. At probe exit, emit **`ISETP.NE.AND p_guard, PT, r_save_pred, RZ, PT`**, restoring `0`/`1` back into `p_guard` untouched.

### Escape Hatch 3: Observation-Safe `±3`-Instruction Local Window Shift (`_observation_safe_window_pcs`)

If `requested_pc` lands right on a local register-pressure spike (not even 1 or 2 free GPRs exist there), AIKET tries nearby offsets `0, +1, -1, +2, -2, +3, -3` (default `window_shift = 3`, expanding outward symmetrically) before failing ([aiket/standalone.py](../../aiket/standalone.py#L738-L788)).

Shifting is **never arbitrary**—exploration in either direction halts immediately upon hitting any of four hard red lines:
1. **Never cross a branch target or non-`fallthrough` control-flow instruction** (preserving exact execution count into and out of the site).
2. **Never cross any boundary in `OBSERVATION_CUT_FAMILIES`** (`BAR`, `BSYNC`, `BSSY`, `WARPSYNC`, `WARPGROUP`, `SYNCS`, `MEMBAR`, `FENCE`, `USETMAXREG`, `UTMALDG`/`UTMASTG`, `HGMMA`/`QGMMA`, `CALL`, `RET`, `BRA`, `BRX`, `EXIT`, etc.—guaranteeing a shift never moves a TMA, WGMMA, or barrier into or out of a timed region).
3. **Never collide with another observation site** (`other_site_pcs`).
4. **Never cross an instruction that writes this site's `payload` register** (preventing a stale or future payload value from being recorded).

Whenever a shift occurs, `site_reports` records `requested_pc`, `original_pc`, and `window_shift_insns` transparently—never silently.

---

## 12.5 Hands-On Lab (CPU Only)

> Prerequisites: run from the repository root with Python `>= 3.10`.

Encode a realistic Hopper kernel containing both a **Producer `DEALLOC 24` arm** and a **Consumer `TRY_ALLOC 232 + PLOP3 + @!P0 BRA` retry loop**, run `register_budgets()`, and inspect `possible_caps`, `guaranteed_caps`, and the usable GPR prefix after subtracting the 2 reserved tail registers:

```python
from aiket.isa.emit import Control, encode_bra
from aiket.operands import decode_register_instruction
from aiket.roles import register_budgets

# 0x00: @P2 BRA 0x50       (Producer jumps to 0x50; Consumer falls through to 0x10)
# 0x10: USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 232
# 0x20: PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0
# 0x30: @!P0 BRA 0x10      (retry at 0x10 on failure; fall through to 0x40 on success)
# 0x40: EXIT               (Consumer runs after acquiring 232-GPR quota)
# 0x50: USETMAXREG.DEALLOC.CTAPOOL 24
# 0x60: EXIT               (Producer left with 24-GPR quota)
bra_prod = encode_bra(2, False, 0x00, 0x50, Control())
bra_retry = encode_bra(0, True, 0x30, 0x10, Control())

rows = [
    decode_register_instruction(0x00, bra_prod, "@P2 BRA 0x50"),
    decode_register_instruction(0x10, 0, "USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 232"),
    decode_register_instruction(0x20, 0, "PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0"),
    decode_register_instruction(0x30, bra_retry, "@!P0 BRA 0x10"),
    decode_register_instruction(0x40, 0, "EXIT"),
    decode_register_instruction(0x50, 0, "USETMAXREG.DEALLOC.CTAPOOL 24"),
    decode_register_instruction(0x60, 0, "EXIT"),
]

budgets = register_budgets(rows, entry_cap=168)
for r in rows:
    pc = r.pc
    gcap = budgets.guaranteed_caps[pc]
    usable = max(0, min(gcap - 2, 255))
    print(f"{pc:#04x} ({r.text:38s}) | possible={sorted(budgets.possible_caps[pc])} | guaranteed={gcap:3d} | usable=R0..R{usable - 1}")
```

Expected output:

```text
0x00 (@P2 BRA 0x50                          ) | possible=[168] | guaranteed=168 | usable=R0..R165
0x10 (USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 232 ) | possible=[168] | guaranteed=168 | usable=R0..R165
0x20 (PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0) | possible=[168, 232] | guaranteed=168 | usable=R0..R165
0x30 (@!P0 BRA 0x10                         ) | possible=[168, 232] | guaranteed=168 | usable=R0..R165
0x40 (EXIT                                  ) | possible=[232] | guaranteed=232 | usable=R0..R229
0x50 (USETMAXREG.DEALLOC.CTAPOOL 24         ) | possible=[168] | guaranteed=168 | usable=R0..R165
0x60 (EXIT                                  ) | possible=[24] | guaranteed= 24 | usable=R0..R21
```

Examine rows `0x20`, `0x40`, and `0x60`:
- At `0x20` and `0x30` (after `TRY_ALLOC` but before exiting the retry branch), `possible = [168, 232]`, so the conservative lower bound stays `guaranteed = 168` (`R0..R165`).
- Once past `0x30: @!P0 BRA 0x10` at `0x40`, the `P0 == False` failure state is pruned back to `0x10`, `possible` collapses to `[232]`, and the usable prefix safely expands to **`R0..R229`**.
- On the Producer arm after `0x50: DEALLOC 24`, `0x60` automatically tightens to **`R0..R21`**, never stepping out of bounds.

---

## Summary & Part 4 Preview

This wraps up **Part 3 (SASS Static Analysis, Chapters `08`–`12`)**! Together, these five chapters establish a complete physical-safety proof pipeline: wide-operand decoding, CFG and `BSSY`/`BSYNC` reaching-bindings convergence, predicated backward liveness, OPEX/scoreboard/WGMMA/unbarriered async hazards, Hopper dynamic register budgets, `guaranteed_cap - 2`, and the three zero-GPR escape hatches.

For every site `pc` that passes analysis, we now hold a proven-legal `r_clk`, `p_guard`, `sb_slot`, `ur_base_pair`, and `ur_cursor_pair` (while any site that cannot satisfy all physical and quota constraints has already failed closed rather than silently risking corruption). Next, it is time to forge real machine instructions and weld them safely into the `.cubin`.

**Part 4 (Binary Splicing & Relocation, [Chapter 13](13-encoding-128bit-sass.md)–[16](16-official-iket-backend.md))** breaks down 128-bit SASS encoding bit by bit, the complete Standalone `INIT`/`RECORD`/`SYNC`/`EXIT`/`ring` probe sequences, worked `BRA`/`CALL.REL`/`BRX` relocation math, and the official IKET optimization backend. Let us jump straight into [13 Hand-Crafting 128-Bit SM90 / SM120 SASS Machine Code: Inside `aiket/isa/emit.py`](13-encoding-128bit-sass.md)!
