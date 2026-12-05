# 11 Why "Logically Dead ≠ Physically Available": OPEX Control Words, Scoreboard Slots, and Async WGMMA Hazards

> Language: **English** | [中文](11-opex-scoreboard-and-wgmma-hazards.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand why a "logically dead" register can still be a live minefield on an asynchronously issued GPU; decode the 21-bit SM90 / SM120 OPEX scheduling control word bit by bit; master AIKET's four hardware hazard models—6-slot Scoreboard barriers (`SB0..SB5`), asynchronous WGMMA `open`/`committed` in-flight windows, the subtle `tensor_fence_uses()` fence guard, and unbarriered async loads plus pre-`EXIT` unbarriered memory reads; and see how all six terms combine into `standalone.py`'s physical `unavailable` union.
>
> **Source**: [aiket/isa/sm90.py](../../aiket/isa/sm90.py), [aiket/flow.py](../../aiket/flow.py), [aiket/hazards.py](../../aiket/hazards.py), [aiket/standalone.py](../../aiket/standalone.py)

---

## 11.1 A Chilling Counterexample: Logically Dead, Physically Explosive

Suppose Chapter 10's liveness analysis tells you that before `0x20`, neither `R8` nor `R4` appears in `live[0x20]`—both are "logically dead." Your probe happily borrows `R8` or `R4` to store a timestamp. On real silicon, you get intermittent numeric corruption or garbled trace records.

**Why? Because GPU memory and tensor pipelines are deeply asynchronous—*issuing* an instruction is nowhere near the same as *completing* its register reads or writes.**

Consider the two classic asynchronous collision scenarios:

1. **In-flight write (Write-After-Write hazard)**:
   `0x00` issues `LDG.E R8, [R4.64]` (an HBM load that takes ~300 cycles to return). Even if later code happens not to read `R8`, a probe at `0x10` borrowing `R8` for a timestamp will have its value asynchronously clobbered 50 cycles later when the HBM response lands in `R8`.
2. **Uncaptured source read (Write-After-Read hazard)**:
   `0x00` issues `STG.E [R4.64], R2`, and the kernel never reads `R2` again—so logical liveness declares `R2` dead at `0x10`. Yet the LSU (Load/Store Unit) may still be queued and **may not have copied `R2` from the register file into its store buffer yet**. If a probe at `0x10` overwrites `R2` with a timestamp, `STG.E` will ship your timestamp to HBM instead of the user's computed output!

Think of a restaurant counter: you have finished your meal (logically dead), yet you are still holding buzzer #3 waiting for a takeout box (`write_barrier`), or a courier has not yet scanned and picked up the parcel you left on the counter (`read_barrier`). Until the buzzer is cleared (`wait_mask`), that counter spot remains **physically locked**.

---

## 11.2 Bit-by-Bit Anatomy of the 21-Bit OPEX Control Word (Bits `105..125`)

Unlike CPUs that rely on large out-of-order reorder buffers (ROBs) to track register dependencies dynamically in silicon, NVIDIA GPUs encode scheduling and dependency-barrier metadata statically into the **upper control word (OPEX) of every 128-bit SASS instruction**.

Open [aiket/isa/sm90.py](../../aiket/isa/sm90.py#L33-L55): `Control.from_word()` and `Control.apply()` expose the exact 21-bit layout inside SM90 / SM120 instruction words:

```text
Upper bits of a 128-bit SASS instruction word (bits 105..125, 21 bits total):

bit:   125..122   121..116     115..113       112..110        109       108..105
      +----------+-----------+--------------+---------------+---------+----------+
      |  reuse   | wait_mask | read_barrier | write_barrier | !yield  |  stall   |
      |  4 bits  |  6 bits   |    3 bits    |    3 bits     |  1 bit  |  4 bits  |
      +----------+-----------+--------------+---------------+---------+----------+
```

| Field | Width | Legal Values & Exact Meaning |
| :--- | :---: | :--- |
| **`stall`** | 4 bits | Number of cycles the warp scheduler must wait after issuing this instruction before issuing the next one (`0..15`) |
| **`yield_flag`** | 1 bit | Bit 109 stores **`not yield_flag`** (`0` = allow switching to another warp, `1` = suppress yield). Note the SM90 constraint: when `yield_flag == False`, `stall` must be in **`1..11`** (see [sm90.py:49](../../aiket/isa/sm90.py#L49)) |
| **`write_barrier`** | 3 bits | Scoreboard slot attached to this instruction's **variable-latency write**: `0..5` acquires `SB0..SB5`; **`7` means no barrier** |
| **`read_barrier`** | 3 bits | Scoreboard slot attached to this instruction's **source-register reads**: `0..5` holds `SB0..SB5` until hardware has captured the source operands; **`7` means no barrier** |
| **`wait_mask`** | 6 bits | 6-bit mask (bit `k` maps to `SBk`): before issuing this instruction, hardware must **stall until every set scoreboard slot has drained** |
| **`reuse`** | 4 bits | Source-operand register-file cache reuse hints (saves register-file read-port power) |

---

## 11.3 Hazard Model 1: Six-Slot Scoreboard Barriers (`pending_register_holds`)

Once `read_barrier`, `write_barrier`, and `wait_mask` in OPEX are clear, `scoreboard_holds()` ([aiket/flow.py](../../aiket/flow.py#L187-L234)) and `pending_register_holds()` ([aiket/hazards.py](../../aiket/hazards.py#L115-L176)) follow immediately. It is a **forward reaching-holds dataflow analysis** tracking `ScoreboardHolds(reads, writes)` at every PC, where each entry is a pair `(sb_slot, register_name)`:

```python
control = Control.from_word(instruction.word)
# 1. Only an UNPREDICATED instruction's wait_mask may release scoreboard slots!
released = control.wait_mask if instruction.predicate is None else 0
reads  = {hold for hold in pending[pc].reads  if not released & (1 << hold[0])}
writes = {hold for hold in pending[pc].writes if not released & (1 << hold[0])}
# 2. If this instruction acquires read_barrier / write_barrier (0..5), lock all its read/written registers there
if control.read_barrier < 6:
    reads.update((control.read_barrier, reg) for reg in instruction.reads)
if control.write_barrier < 6:
    writes.update((control.write_barrier, reg) for reg in instruction.writes)
```

Remember four iron rules:
1. **Predicated `wait_mask` conservatively releases nothing**: If a predicated instruction such as `@P0 FADD` sets `wait_mask = 0x1`, static analysis cannot prove the slot drained along the `P0 == False` path, so it sets `released = 0` and retains every hold on `SB0`.
2. **Logical overwrites never clear hardware holds**: Even if an intervening instruction writes a new value to `R8`, an earlier `LDG` write hold on `SB0` for `R8` stays active until an unpredicated `wait_mask` waits on `SB0`.
3. **Joins and back-edges take unions**: If *any* incoming path may still have an outstanding hold, the merged state keeps it locked.
4. **Strict admission check**: `pending_register_holds()` first verifies that every instruction belongs to the recognized `ordinary`, `{'HGMMA', 'QGMMA'}`, or `asynchronous` whitelists (otherwise raising `UnsupportedStaticDecodeError`), and explicitly rejects any `HGMMA`/`QGMMA` claiming a regular `SB0..SB5` slot (tensor ops use their own `gsb0` pipeline).

---

## 11.4 Hazard Model 2: Async WGMMA Lifecycle & the Subtle `tensor_fence_uses` Guard

Hopper (SM90) warpgroup asynchronous tensor instructions (`HGMMA` / `QGMMA`) **do not use ordinary `SB0..SB5`**; they run on the dedicated warpgroup queue `gsb0`, requiring two complementary dataflow models ([aiket/hazards.py](../../aiket/hazards.py#L22-L113)):

### Guard A: Post-Issue In-Flight Holds (`pending_tensor_holds` — Forward Model)

On Hopper, multiple `HGMMA` instructions accumulate in an uncommitted **`open` group**. When an `HGMMA` carries `, gsb0` (commit), the entire `open` group plus that instruction is committed together into the hardware queue as **`committed`**. Finally, `WARPGROUP.DEPBAR.LE gsb0, N` waits until at most `N` committed groups remain in flight:

```text
  HGMMA (without gsb0)                 ──► open |= (reads | writes)
  HGMMA (with , gsb0)                  ──► committed |= open | (reads | writes)
                                           open = ∅ (retained if predicated!)
  WARPGROUP.DEPBAR.LE gsb0, 0 (unpred) ──► committed = ∅ (released only on full drain to 0!)
  WARPGROUP.DEPBAR.LE gsb0, k (k > 0)  ──► committed unchanged (conservative: partial waits do not guess order)
```

> Key point: Neither `WARPGROUP.ARRIVE` nor ordinary `SB0..SB5` `wait_mask` **releases** `open` or `committed`. Only an unpredicated `WARPGROUP.DEPBAR.LE gsb0, 0` proves that all committed WGMMAs have finished writing their accumulators.

### Guard B: Pre-Issue Fence Protection (`tensor_fence_uses` — Backward Fence Model)

This is one of the subtlest Hopper hardware rules encountered in live GPU tuning (see [aiket/hazards.py](../../aiket/hazards.py#L87-L113)):

```text
  0x00: ... scalar instructions preparing registers ...
  0x10: WARPGROUP.ARRIVE                  ◄── HW rule: scalar writes & subsequent HGMMA need this fence!
  0x20: [If a probe sits here and borrows R24!] ◄── DANGER! R24 is an accumulator of the initializing HGMMA below!
  0x30: HGMMA.64x64x16.F32.BF16 R24, ...  ◄── Even for an initializing MMA (reading RZ, not old R24), writing R24
                                              at 0x20 breaks the WARPGROUP.ARRIVE fence established at 0x10!
```

Why is this hazardous? Even when `0x30` is an initializing `HGMMA` (source accumulator is `RZ`, so logical liveness considers `R24..R55` **dead** at `0x20`), the Hopper architecture requires that **all prior scalar writes to any GPRs accessed by an asynchronous `HGMMA`/`QGMMA` (both accumulator GPRs and register-A fragment GPRs) occur *before* the `WARPGROUP.ARRIVE` fence**. A probe inserted *between* `WARPGROUP.ARRIVE` and `HGMMA` that borrows `R24` (or any register-A GPR) secretly mutates a register the tensor pipeline is about to touch without an intervening fence!

AIKET's solution is crisp—`tensor_fence_uses()` runs a **backward fixed point**:
- At every `HGMMA` / `QGMMA`, add all `R*` registers it reads or writes (accumulator and register-A fragment GPRs) to `future[pc]`.
- Propagate backward, **clearing `incoming = frozenset()` only at an unpredicated `WARPGROUP.ARRIVE`** (note: `WARPGROUP.DEPBAR.LE` does *not* clear it).
- Every PC between `WARPGROUP.ARRIVE` and `HGMMA` therefore automatically locks out all GPRs touched by that `HGMMA`, preserving the original kernel's fence semantics without inserting any extra fences.

---

## 11.5 Hazard Model 3: "Invisible" Asynchronous Instructions With No Scoreboard

Beyond instructions explicitly tagged with `SB0..SB5` or `gsb0`, real `nvcc`-compiled SM90 and SM120 binaries contain two classes of **asynchronous instructions carrying no barrier at all (`barrier == 7`)**. [aiket/standalone.py](../../aiket/standalone.py#L486-L570) adds two dedicated guards for them:

1. **Unbarriered asynchronous loads (`_unbarriered_async_writes`)**:
   The compiler occasionally emits a dead load in the prologue—for example `LDC R1, c[0x0][0x37c]`—and because nothing reads `R1`, `ptxas` omits `write_barrier` (`7`). Logical liveness says `R1` is dead and the scoreboard shows no lock, yet on silicon a constant-cache miss can still write into `R1` hundreds of cycles later!
   `_unbarriered_async_writes()` therefore tracks forward all destinations written by `UNBARRIERED_ASYNC_LOAD_FAMILIES` (`LDC`/`LDCU`/`ULDC`/`LD`/`LDG`/`LDS`/`LDL`/`LDSM`/`ATOM*`) with `write_barrier >= 6`, **keeping each destination blocked until an unpredicated original instruction reads it** (proving its value has landed).
2. **Pre-`EXIT` memory instructions without a read barrier (`_unbarriered_pre_exit_reads`)**:
   When final `STG`/`STS`/`ATOM` stores sit right before `EXIT`, `nvcc` frequently leaves `read_barrier = 7`, relying on `EXIT` itself to drain in-flight memory operations. Because AIKET inserts an Exit Anchor probe *before* `EXIT`, borrowing the address or data register of that `STG` could overwrite it before the LSU captures the operands. `_unbarriered_pre_exit_reads()` performs a conservative **linear backward scan of up to 16 instructions**, stopping at barrier families (`BAR`/`BSYNC`/`MEMBAR`/`FENCE`/`WARPGROUP`/`SYNCS`, etc.) or control-flow boundaries (`branch`/`exit`/`call`/`ret`/`call_rel`/`ret_rel`), and adds the source registers of every unbarriered (`read_barrier >= 6`) memory op in that window to the `EXIT` site's unavailable set. Note that this is a conservative local scan tailored to `EXIT` anchors rather than a global basic-block partition or general hardware retirement model.

---

## 11.6 Putting It Together: The Six-Way Physical `unavailable` Union

Open [aiket/standalone.py](../../aiket/standalone.py#L973-L980)—these eight lines unify all four static-analysis chapters of Part 3:

```python
unavailable = (
    set(live[cand_pc])                                                  # 1. Ch. 10: logical liveness (incl. payload)
    | tensors[cand_pc].open                                             # 2. Ch. 11: uncommitted WGMMA operands
    | tensors[cand_pc].committed                                        # 3. Ch. 11: committed in-flight WGMMA operands
    | future[cand_pc]                                                   # 4. Ch. 11: post-WARPGROUP.ARRIVE MMA fence guard
    | unbarriered_writes[cand_pc]                                       # 5. Ch. 11: unbarriered async load destinations
    | {reg for _, reg in holds[cand_pc].reads | holds[cand_pc].writes}  # 6. Ch. 11: SB0..SB5 read/write holds
)
```

Only a GPR that is **absent from all six sets** *and* lies within the warp's active dynamic register budget (Chapter 12) qualifies as truly **physically available**.

---

## 11.7 Hands-On Lab (CPU Only)

> Prerequisites: run from the repository root with Python `>= 3.10`.

Build a 6-instruction Hopper micro-kernel combining three hardware hazards, deliberately using **`RZ` as the `HGMMA` accumulator source** (an initializing MMA—so `R24` is **logically dead** at `0x20`, absent from `live[0x20]`):
- `0x00`: `LDG.E R8, [R4.64]` acquires **`write_barrier = SB0`**.
- `0x10`: `WARPGROUP.ARRIVE` (stops backward propagation of `tensor_fence_uses` from `0x30`).
- `0x20`: `NOP` (no wait—`R24` is **logically dead**, yet still locked by `tensor_fence_uses` for `0x30`'s `HGMMA`, and `R8` is still locked by `SB0`).
- `0x30`: `HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0` (does not read old `R24`; commits `R24..R55` and `UR4..UR7` to `committed`).
- `0x40`: `WARPGROUP.DEPBAR.LE gsb0, 0x0` with **`wait_mask = 1 << 0` (waits on `SB0`)**.
- `0x50`: `EXIT` (all holds cleanly released).

Run it and compare logical liveness (`R24 in live`) against the physical hazard sets at every PC:

```python
from aiket.flow import register_liveness
from aiket.hazards import pending_register_holds, pending_tensor_holds, tensor_fence_uses
from aiket.isa import Control
from aiket.operands import decode_register_instruction

def make_word(ctrl: Control) -> int:
    return ctrl.apply(0)

rows = [
    decode_register_instruction(0x00, make_word(Control(stall=1, yield_flag=False, write_barrier=0)), "LDG.E R8, [R4.64]"),
    decode_register_instruction(0x10, make_word(Control(stall=1, yield_flag=False)), "WARPGROUP.ARRIVE"),
    decode_register_instruction(0x20, make_word(Control(stall=1, yield_flag=False)), "NOP"),
    decode_register_instruction(0x30, make_word(Control(stall=1, yield_flag=False)), "HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0"),
    decode_register_instruction(0x40, make_word(Control(stall=1, yield_flag=False, wait_mask=1 << 0)), "WARPGROUP.DEPBAR.LE gsb0, 0x0"),
    decode_register_instruction(0x50, make_word(Control(stall=1, yield_flag=False)), "EXIT"),
]

live = register_liveness(rows)
sb = pending_register_holds(rows)
th = pending_tensor_holds(rows)
tf = tensor_fence_uses(rows)

for r in rows:
    pc = r.pc
    sb_w = sorted(sb[pc].writes)
    print(f"{pc:#04x} ({r.opcode:24s}) | R24_live={str('R24' in live[pc]):5s} | sb_writes={sb_w} | tensor_comm={len(th[pc].committed):2d} | fence_gprs={len(tf[pc]):2d}")
```

Expected output:

```text
0x00 (LDG.E                   ) | R24_live=False | sb_writes=[] | tensor_comm= 0 | fence_gprs= 0
0x10 (WARPGROUP.ARRIVE        ) | R24_live=False | sb_writes=[(0, 'R8')] | tensor_comm= 0 | fence_gprs= 0
0x20 (NOP                     ) | R24_live=False | sb_writes=[(0, 'R8')] | tensor_comm= 0 | fence_gprs=32
0x30 (HGMMA.64x64x16.F32.BF16 ) | R24_live=False | sb_writes=[(0, 'R8')] | tensor_comm= 0 | fence_gprs=32
0x40 (WARPGROUP.DEPBAR.LE     ) | R24_live=False | sb_writes=[(0, 'R8')] | tensor_comm=36 | fence_gprs= 0
0x50 (EXIT                    ) | R24_live=False | sb_writes=[] | tensor_comm= 0 | fence_gprs= 0
```

Read rows `0x10 → 0x20 → 0x40 → 0x50` to see the entire asynchronous hardware picture in one glance:
- At `0x20`, **`R24_live = False`** (logically dead), yet because `0x20` lies after `WARPGROUP.ARRIVE` and before `HGMMA`, `fence_gprs = 32` keeps `R24..R55` strictly locked; meanwhile `0x10` (`WARPGROUP.ARRIVE` itself) cuts off backward propagation (`fence_gprs = 0`).
- Before `0x40`: `R8` is held on `SB0`, and `36` tensor operands (32 GPRs + `UR4..UR7`) are held in `committed`.
- After passing unpredicated `0x40` (`WARPGROUP.DEPBAR.LE gsb0, 0x0` + `wait_mask=0x1`), every physical hold drops cleanly to zero at `0x50`.

---

## Summary & Next Chapter

This chapter dismantled the most dangerous illusion in low-level GPU instrumentation: "logically dead ≠ physically available." We decoded the 21-bit OPEX control word and walked through all four hardware hazard models: 6-slot scoreboards, async WGMMA `open`/`committed` queues, the backward `tensor_fence_uses` fence guard, and unbarriered async load / pre-`EXIT` read protections.

One final piece remains: **even if a register is logically dead and free of hardware holds, it must still lie inside the hardware register quota that the current warp actually owns!** On Hopper, producer warps shrink their quota down to 24 GPRs while consumer warps dynamically grow to 232; and when all 7 predicates, all 6 scoreboards, or even every GPR at a PC are saturated, how does AIKET still stay at `+0 GPR`? [12 Hopper `USETMAXREG` Warp-Role Budgets, Reserved Tail GPRs, and Full-Predicate Borrowing](12-usetmaxreg-roles-and-predicate-borrow.md) reveals those final three mechanisms.
