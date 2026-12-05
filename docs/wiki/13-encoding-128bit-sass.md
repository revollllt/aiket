# 13 Hand-Crafting 128-Bit SM90 / SM120 SASS Machine Code: Inside `aiket/isa/emit.py`

> Language: **English** | [中文](13-encoding-128bit-sass.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Understand why AIKET assembles 128-bit SASS words directly instead of recompiling through `ptxas`; master the three-region bit layout of NVIDIA SM90 / SM120 instruction words; survey all 19 minimal-complete encoders in `aiket/isa/emit.py`; and learn the six hardware encoding and microarchitectural timing differences between SM90 (Hopper) and SM120 (Blackwell) captured by `ArchSpec`.
>
> **Source**: [aiket/isa/emit.py](../../aiket/isa/emit.py), [aiket/isa/arch.py](../../aiket/isa/arch.py), [aiket/isa/sm90.py](../../aiket/isa/sm90.py)

---

## 13.1 Why Assemble 128-Bit SASS Directly Instead of Editing PTX and Recompiling?

As noted in Chapter 01, adding even one line of inline assembly to CUDA source—or editing PTX and running `ptxas` again—causes the compiler to reshuffle instruction scheduling, change register allocation, and potentially blow a 240-register kernel past 255 into local-memory spills.

To **preserve the original SASS schedule without recompilation and keep static register growth at `+0 GPR` whenever no explicit register expansion is requested**, the only clean path is to leave the original `.cubin` instructions untouched and **splice small, hand-crafted sequences of 128-bit SASS words directly at the selected PCs**.

Fortunately, AIKET Standalone probes perform an intentionally tiny set of operations—read a clock, compute an address, store a word, advance a cursor. That means AIKET does not need a full general-purpose GPU assembler: just **19 compact encoders in [aiket/isa/emit.py](../../aiket/isa/emit.py), round-trip verified against `nvcc`/`nvdisasm`**, cover every scenario from `INIT`, `RECORD`, `SYNC`, and `EXIT` to ring buffering and full-predicate borrowing.

---

## 13.2 Three-Region Bit Anatomy of a 128-Bit SM90 / SM120 SASS Word

On SM90 (Hopper) and SM120 (Blackwell), every SASS instruction is fixed-width **16 bytes (128 bits, little-endian)**. In Python, AIKET represents an instruction as a single 128-bit integer `(hi << 64) | lo`, organized into three regions:

```text
128-bit SASS instruction word = (hi << 64) | lo

Low 64 bits lo (bits 0..63):
  bits  0..11   (12 bits) : Primary opcode (e.g., 0x947=BRA, 0x986=STG, 0x897=UIADD3.64)
  bits 12..15   ( 4 bits) : Guard predicate guard_field (0..6=P0..P6, 7=PT; bit 15=1 negates @!P)
  bits 16..23   ( 8 bits) : Typical destination register Rd / URd (R0..R254, 255=RZ)
  bits 24..31   ( 8 bits) : Typical source operand 1 Ra / URa
  bits 32..63   (32 bits) : 32-bit immediate imm32 / source operand 2 Rb / 24-bit offset (format-dependent)

High 64 bits hi (bits 64..127, offsets 0..63 within hi):
  bits  64..104 (41 bits) : Source operand 3 Rc / modifiers / special register ID / dest predicate Pd (hi<<17, bits 81..83)
  bits 105..125 (21 bits) : OPEX scheduling control word (stall 105..108 / !yield 109 / write_barrier 110..112 /
                            read_barrier 113..115 / wait_mask 116..121 / reuse 122..125)
  bits 126..127 ( 2 bits) : Upper reserved bits (preserved verbatim by Control.apply())
```

Two cross-instruction encoding invariants are immediately visible across [aiket/isa/emit.py](../../aiket/isa/emit.py):
1. **Guard predicates always occupy bits `12..15`**: Unpredicated instructions (always-true `PT` / `UPT`) use `guard_field = 7`; positive `@Pk` uses `k`; negated `@!Pk` uses `k | 8` (`PT` is never negated). That is why 16-bit hex constants like `0x7919`, `0x7805`, and `0x7811` in the source are simply shorthand for `(7 << 12) | opcode12`.
2. **OPEX control bits are always stamped uniformly via `control.apply(word)` into bits `105..125`**: Every one of the 19 encoders finishes with `control.apply((hi << 64) | lo)`. Because SM90 and SM120 share the exact same 21-bit OPEX layout, control fields are never hand-packed ad hoc.

---

## 13.3 Minimal-Complete Encoder Reference (All 19 `encode_*` Functions)

Grouping all 19 encoders in [aiket/isa/emit.py](../../aiket/isa/emit.py) (plus `encode_nop` in [aiket/isa/sm90.py](../../aiket/isa/sm90.py#L402)) into five functional families—each guarded by strict register-bounds and even-pair alignment checks (`check_gpr`, `check_ur`, `check_pred`):

| Category | Encoder Function | Emitted SASS Mnemonic | Low 12-Bit Opcode | Role in AIKET |
| :--- | :--- | :--- | :---: | :--- |
| **Constant & Special-Reg Reads** | `encode_uldc_u32` | `ULDC` (SM90) / `LDCU` (SM120) `URd, c[0x0][off]` | `0xAB9` / `0x7AC` | `INIT` loads `gridDim` / `blockDim` |
| | `encode_uldc_u64` | `ULDC.64` / `LDCU.64 URd, c[0x0][off]` | `0xAB9` / `0x7AC` | `INIT` loads the appended 64-bit `trace_buf` pointer |
| | `encode_s2r` | `S2R Rd, SR_*` (`TID`/`CTAID`/`VIRTUALSMID`) | `0x919` | `INIT` computes `global_tid` and physical `smid` |
| | `encode_cs2r_clock32` | `CS2R.32 Rd, SR_CLOCKLO` | `0x805` | Hot-path 32-bit SM clock read (`hi=0x5000`) |
| | `encode_cs2r_globaltimer64` | `CS2R Rd, SR_GLOBALTIMERLO` (even pair `Rd:Rd+1`) | `0x805` | `INIT`/`SYNC`/`EXIT` 64-bit global timer read (`hi=0x15200`) |
| **Scalar & Shift Arithmetic** | `encode_imad_ru` | `IMAD Rd, Ra, URb, Rc` | `0xC24` | `INIT` computes `global_tid` via Horner multiply-add |
| | `encode_shf_r_u32_hi` | `SHF.R.U32.HI Rd, RZ, shift, Rsrc` | `0x819` | `INIT` right-shifts by 5 for `global_warp_id = global_tid >> 5` |
| | `encode_lea_imm` | `LEA Rd, Rsrc, imm32, shift` | `0x811` | Hot-path single-instruction pack `(clk << 6) \| site_id` |
| **Uniform Datapath (`UR`/`UP`)** | `encode_r2ur` | `R2UR URd, Rsrc` | `0x2CA` | `INIT` moves `global_warp_id` into the uniform register file |
| | `encode_mov_r_ur` | `MOV Rd, URs` | `0xC02` | Captures a `UR` payload or moves `ring_head` back to GPR for store |
| | `encode_uimad_wide_u32_imm` | `UIMAD.WIDE.U32 URd, URa, imm32, URc` | `0x8A5` | `INIT` computes 64-bit `ur_base = trace_buf + warp_id * slab_bytes` |
| | `encode_uiadd3_64_imm` | `[@[!]UP] UIADD3.64 URd, URs, imm32, URZ` | `0x897` | Advances `ur_cursor += 8/16`, or resets cursor under `@UP` in ring mode |
| | `encode_uiadd3_sub_ur` | `UIADD3 URd, URa, -URb, URZ` | `0x290` | Computes `offset = ur_cursor - ur_base` (ring wrap & exit header write) |
| | `encode_uisetp_ge_u32_imm` | `UISETP.GE.U32.AND UPd, UPT, URs, imm32, UPT` | `0x88C` | Tests `offset >= ring_limit_bytes` |
| **Election & Memory Store** | `encode_elect` | `ELECT Pd, URZ, ~URZ` (SM90) / `PT` (SM120) | `0x82F` | Elects a single active writer lane per warp |
| | `encode_stg_ur` | `@P STG.E[.64] [RZ.U32+URbase+off], Rval` | `0x986` | Zero-GPR-base 32/64-bit global store (signed 24-bit offset) |
| **Predicate Borrow & Control Flow** | `encode_sel_save_pred` | `SEL Rd, RZ, 0x1, !Psrc` | `0x807` | Saves `Psrc` as `0`/`1` into `r_save_pred` when all 7 predicates are live |
| | `encode_isetp_restore_pred` | `ISETP.NE.AND Pd, PT, Rsrc, RZ, PT` | `0x20C` | Restores `0`/`1` back into `Pd` at probe exit |
| | `encode_bra` | `[@[!]P] BRA target_pc` | `0x947` | Rewrites conditional `EXIT` into a jump to a cold stub (via `relocate_branch`) |
| | `encode_exit` | `[@[!]P] EXIT` | `0x94D` | Terminal `EXIT` instruction at the end of a cold exit stub |

> Two standout gems worth appreciating—`encode_lea_imm` and `encode_stg_ur`:
> - **`LEA Rd, Rclk, site_id, 6`** performs both "shift left by 6" and "add 1-based `site_id`" in a single instruction, eliminating a separate `SHL` + `OR`.
> - **`@P STG.E [RZ.U32 + URcursor + offset], Rval`** uses `RZ.U32` as the per-thread address and an even 64-bit `URcursor` pair as the uniform base (`ur_base_pair` in the low 8 bits of `hi`; signed 24-bit byte offset in `lo` bits `40..63`), costing **zero GPRs across all 32 lanes** to hold the trace buffer pointer!

---

## 13.4 SM90 vs. SM120 Encoding and Microarchitectural Timing Differences (`ArchSpec`)

Comparing [aiket/isa/arch.py](../../aiket/isa/arch.py#L5-L32) side by side highlights the six empirically verified differences between SM90 (Hopper) and SM120 (Blackwell):

| `ArchSpec` Field | SM90 (Hopper) | SM120 (Blackwell) | Engineering Impact |
| :--- | :---: | :---: | :--- |
| **`c0_dim_offsets`** | `(0x00, 0x04, 0x08, 0x0C, 0x10)` | `(0x360, 0x364, 0x368, 0x370, 0x374)` | Completely different `c[0x0]` offsets when `INIT` loads `blockDim.xyz` and `gridDim.xy` |
| **`use_ldcu`** | `False` (`ULDC 0x7AB9`, `(offset >> 2) << 40`) | `True` (`LDCU 0x77AC`, `(offset >> 2) << 39` + `0xFF<<24`) | Uniform constant load uses a new opcode and bit shift |
| **`max_encodable_ur` / `urz_encoding`** | `62` / `63` | `254` / `255` | SM120 expands the UR encoding space to 8 bits; `URZ` in `UIADD3` changes from `63` to `255` |
| **`max_scratch_ur`** | `62` | `62` (capped by `nvdisasm_ugpr_life_cap=62`) | `nvdisasm --print-life-ranges` on SM120 only reports `UR0..UR62`, so probes stay conservatively within `<= 62` |
| **`elect_uses_sm120_encoding`** | `False` (`lo=...3F3F782F`, `hi=0x08000100\|...`) | `True` (`lo=...00FF782F`, `hi=0x03800000\|...`) | Different source mask and high-word constant for SM120 `ELECT` |
| **`dim_load_stall` / `pointer_load_stall` / `stg_wait_stall`** | `1` / `1` / `4` | `2` / `6` / `4` | SM120 `LDCU` empirically requires `>= 6` stall cycles to be observed by `wait_mask`; `STG` `read_barrier` uses conservative `stg_wait_stall=4` (isolated SM120 tests passed with zero errors at both `2` and `4`) |

> Hard-won silicon lesson in the final row: `stg_wait_stall = 4` and SM120's `pointer_load_stall = 6` are not guesses—they come directly from hardware experiments. Setting `stall=1` on `STG` immediately before a uniform-datapath `UIADD3.64` carrying `wait_mask` can let `UIADD3.64` slip past before the hardware pipeline registers `STG`'s `read_barrier` in the scoreboard, causing a race between cursor advancement and source-operand capture! Those 3 extra stall cycles hide completely inside LSU operand-capture latency and add **zero extra instructions**.

---

## 13.5 Hands-On Lab (CPU Only)

> Prerequisites: run from the repository root with Python `>= 3.10`.

Encode representative SM90 and SM120 instructions with `aiket/isa/emit.py`, unpack their low 12-bit opcode, guard-predicate bits `12..15`, `URZ` encoding, and upper 21-bit OPEX control word, and verify exact `Control.from_word()` round-tripping:

```python
from aiket.isa import Control
from aiket.isa.emit import (
    encode_cs2r_clock32,
    encode_elect,
    encode_lea_imm,
    encode_stg_ur,
    encode_uiadd3_64_imm,
    encode_uldc_u64,
)

def inspect(label: str, word: int) -> None:
    op12 = word & 0xFFF
    guard = (word >> 12) & 0xF
    ctrl = Control.from_word(word)
    print(f"{label:22s} | op=0x{op12:03x} | guard={guard:2d} | stall={ctrl.stall:2d} wb={ctrl.write_barrier} rb={ctrl.read_barrier} wm=0x{ctrl.wait_mask:02x} | word=0x{word:032x}")

inspect("SM90  ULDC.64 UR4", encode_uldc_u64(4, 0x160, Control(stall=1, yield_flag=False, write_barrier=0), arch=90))
inspect("SM120 LDCU.64 UR4", encode_uldc_u64(4, 0x380, Control(stall=6, yield_flag=False, write_barrier=0), arch=120))
inspect("SM90  ELECT P2",    encode_elect(2, Control(stall=2, yield_flag=False), arch=90))
inspect("SM120 ELECT P2",    encode_elect(2, Control(stall=2, yield_flag=False), arch=120))
inspect("CS2R.32 R5",        encode_cs2r_clock32(5, Control(stall=6, yield_flag=False)))
inspect("LEA R5,R5,7,6",     encode_lea_imm(5, 5, 7, 6, Control(stall=6, yield_flag=False)))
inspect("@P2 STG.E [UR4+0]", encode_stg_ur(5, 4, 0, 2, 32, Control(stall=4, yield_flag=False, read_barrier=3), arch=90))
inspect("SM90  UIADD3.64",   encode_uiadd3_64_imm(4, 4, 8, Control(stall=2, yield_flag=False, wait_mask=1 << 3), arch=90))
inspect("SM120 UIADD3.64",   encode_uiadd3_64_imm(4, 4, 8, Control(stall=2, yield_flag=False, wait_mask=1 << 3), arch=120))
```

Expected output:

```text
SM90  ULDC.64 UR4      | op=0xab9 | guard= 7 | stall= 1 wb=0 rb=7 wm=0x00 | word=0x000e220000000a000000580000047ab9
SM120 LDCU.64 UR4      | op=0x7ac | guard= 7 | stall= 6 wb=0 rb=7 wm=0x00 | word=0x000e2c0008000a0000007000ff0477ac
SM90  ELECT P2         | op=0x82f | guard= 7 | stall= 2 wb=7 rb=7 wm=0x00 | word=0x000fe40008040100000000003f3f782f
SM120 ELECT P2         | op=0x82f | guard= 7 | stall= 2 wb=7 rb=7 wm=0x00 | word=0x000fe400038400000000000000ff782f
CS2R.32 R5             | op=0x805 | guard= 7 | stall= 6 wb=7 rb=7 wm=0x00 | word=0x000fec00000050000000000000057805
LEA R5,R5,7,6          | op=0x811 | guard= 7 | stall= 6 wb=7 rb=7 wm=0x00 | word=0x000fec00078e30ff0000000705057811
@P2 STG.E [UR4+0]      | op=0x986 | guard= 2 | stall= 4 wb=7 rb=3 wm=0x00 | word=0x0007e8000810090400000005ff002986
SM90  UIADD3.64        | op=0x897 | guard= 7 | stall= 2 wb=7 rb=7 wm=0x08 | word=0x008fe4000fffe03f0000000804047897
SM120 UIADD3.64        | op=0x897 | guard= 7 | stall= 2 wb=7 rb=7 wm=0x08 | word=0x008fe4000fffe0ff0000000804047897
```

Inspect the lowest byte of the upper 64-bit word on the last two lines (`SM90 UIADD3.64` vs. `SM120 UIADD3.64`): SM90 encodes `0x3f` (`URZ = 63`), SM120 encodes `0xff` (`URZ = 255`), while both produce the exact same `wm=0x08` (`1 << 3`, waiting on `SB3`) and upper control prefix `0x008fe4`.

---

## Summary & Next Chapter

This chapter laid out the low-level building blocks of AIKET's 128-bit SASS emitter: the three-region bit layout, all 19 minimal-complete encoders, and the byte- and cycle-accurate `ArchSpec` differences between SM90 and SM120.

With these bricks in hand, the next chapter shows how AIKET builds the entire lock-free, zero-persistent-GPR Standalone probe suite supporting `stop`/`ring` overflow modes and cold `EXIT` deduplication: [14 Standalone Lock-Free, Runtime-Free Probes: `INIT`, `RECORD`, `SYNC`, Cold `EXIT`, and Ring Buffering](14-standalone-probes-and-ring.md).
