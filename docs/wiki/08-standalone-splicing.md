# 08 Splicing Standalone Clock Probes into a Cubin

> Language: **English** | [中文](08-standalone-splicing.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Trace a single warp record end to end—covering address calculation, writer election, capacity budgeting, exit probes, and branch relocation.
>
> **Source Code**: [standalone.py](../../aiket/standalone.py), [emit.py](../../aiket/isa/emit.py), [trace_format.py](../../aiket/trace_format.py)

Give every running team its own roll of paper tape; whenever the team passes a checkpoint, one runner writes down the checkpoint ID and the time. Different teams never contend for the same pen. The standalone backend assigns every logical warp a contiguous region of device memory called a **slab**. At kernel entry, each warp locates its own slab, and each site appends records along its own cursor.

## Walking Through One Warp

```text
U.cubin + sites.json (in U coordinates)
             |
             v
  Allocate address registers and local scratch registers
             |
             v
New code: INIT -> original compute -> RECORD -> original compute -> EXIT anchor
            |                           |                             |
            +-- entry header            +-- 8 B / 16 B                +-- exit header
```

`splice_standalone_sm_clock` returns the candidate cubin bytes along with a report. A plan may contain 1 to 63 sites. Output site IDs start at 1 in plan order, reserving 0 for empty slots.

Standalone appends one 8-byte-aligned pointer parameter pointing to the trace buffer for the entire launch. The entry probe loads this parameter from constant bank 0 and keeps the slab base address and write cursor in `UR` registers.

## Turning CTA and Thread Coordinates into an Address

CTAs are flattened first with the x-dimension varying fastest, followed by threads within each block. The equations below show the mathematical form of the multiply-add sequence emitted in `INIT`.

```text
cta     = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x
thread  = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x
threads = blockDim.x * blockDim.y * blockDim.z
warp_id = (cta * threads + thread) >> 5
base    = trace_buffer + warp_id * warp_slab_bytes
cursor  = base + 32
```

For example, take a 1D block of 128 threads with `blockIdx.x = 2` and `threadIdx.x = 64`. The global thread index is 320, so the logical warp index is 10. This 10 locates the warp's data block in the trace file and is stored separately from the SM ID on which the warp is scheduled at runtime.

If the ELF provides an exact `EIATTR_REQNTID` with both y and z equal to 1, `INIT` can omit the y and z multiply-adds within the block. Without that metadata, it emits the general coordinate calculation. Inspect `init_1d_cta` in a real report to see which path was chosen.

## What the 32-Byte Header Records

Every slab has its own header. The offsets below are measured from that warp's `base`. A multi-warp `trace.bin` consists of many such slabs laid out back to back.

```text
Offset     Size    Contents
0x00       8 B     entry globaltimer
0x08       4 B     entry SM clock
0x0c       4 B     SM identifier (from SR_VIRTUALSMID)
0x10       8 B     exit globaltimer
0x18       4 B     exit SM clock
0x1c       4 B     next write offset in ring mode
0x20       ...     record area
```

`globaltimer` provides the time reference for later calibration. Ordinary sites read only the local SM's low clock. Entry and exit save both readings, and Chapter 11 uses them to place records from different SMs onto a single shared timeline.

```text
slab[0]                 slab[1]                 slab[2]
+--------+------------+ +--------+------------+ +--------+----
| header | records    | | header | records    | | header |
+--------+------------+ +--------+------------+ +--------+----
^                        ^
trace_buffer             trace_buffer + warp_slab_bytes
```

## How an 8-Byte Record Packs Time and Site

An ordinary record consists of two little-endian 32-bit words. The first word shifts the clock left by 6 bits and adds the site ID; truncating back to 32 bits retains the low 26 bits of the clock. The second word holds the raw payload.

```text
             31                         6 5           0
cursor + 0   +---------------------------+-------------+
             | sm_clock[25:0]            | site_id     |
             +---------------------------+-------------+
cursor + 4   | raw payload (32 bits)                   |
             +-----------------------------------------+
```

```python
from struct import pack, unpack
from aiket.trace_format import SITE_ID_BITS, SITE_ID_MASK

clock = 100
site_id = 3
record = pack("<II", ((clock << SITE_ID_BITS) | site_id) & 0xffffffff, 7)
tag, payload = unpack("<II", record)
print(record.hex(" "))
print(tag >> SITE_ID_BITS, tag & SITE_ID_MASK, payload)
```

```text
03 19 00 00 07 00 00 00
100 3 7
```

`payload_addend` is stored in the site metadata and applied by the decoder. To observe `UR4 - 1`, the probe can write the raw current value of `UR4`. Always interpret `trace.bin` with the `patched.json` produced alongside that exact binary.

## Inspecting the Instruction Pattern Emitted by the Encoder

Suppose that on SM90, site 3 has chosen `R8`, `P0`, and cursor register pair `UR2:UR3`, and the payload happens to reside in `R9`. Omitting scheduling control bits, concrete registers illustrate the paired-store path.

```text
ELECT P0, URZ, ~URZ
CS2R.32 R8, SR_CLOCKLO
LEA R8, R8, 0x3, 0x6
@P0 STG.E.64 [RZ.U32+UR2], R8
UIADD3.64 UR2, UR2, 0x8, URZ
```

`ELECT` picks a single writer among the participating lanes. After reading the clock and assembling the tag, a 64-bit store consumes an even-aligned pair of GPRs at once. The cursor advance carries a wait so the store finishes reading its address and data before those registers are reused.

| Payload location | How the probe can emit the write |
| --- | --- |
| Odd GPR with the preceding even GPR available to borrow | Build the tag in the even half and write the pair with one 64-bit store |
| UR with a free even GPR pair available | Copy the UR into the high half and write 64 bits |
| UR with only a single scratch GPR available | Store the tag first, wait until the source is consumed, then reuse that GPR to store the payload |
| Provably zero record payload word everywhere | Omit the payload-word store |

The last optimization requires `stop` mode, no sync sites, and no GPR or UR payload at any site. Because the buffer starts zero-filled, a static addend can still be applied by the decoder. Observing that one local site happens to record 0 is not sufficient to conclude the whole plan can elide payload stores.

Functions such as `encode_cs2r_clock32` return a single 128-bit machine word. You can verify control fields and instruction length directly without launching CUDA.

```python
from aiket.isa import Control
from aiket.isa.emit import encode_cs2r_clock32

control = Control(stall=6, yield_flag=False)
word = encode_cs2r_clock32(8, control)
print(len(word.to_bytes(16, "little")))
print(hex(word & 0xffff), (word >> 16) & 0xff)
print(Control.from_word(word) == control)
```

```text
16
0x7805 8
True
```

## Sync Points Occupy Two Slots

An inline sync point reads both the full 32-bit SM clock and the 64-bit globaltimer. It writes four 32-bit words at the cursor and advances the cursor by 16 bytes.

```text
Offset within sync record
+0x00   (sm_clock << 6) | site_id
+0x04   globaltimer low 32 bits
+0x08   sm_clock, full 32 bits
+0x0c   globaltimer high 32 bits
```

The decoder checks `phase == "sync"` via the site ID first so it recognizes that the trailing 8 bytes belong to the same anchor. Scanning the stream two words at a time as ordinary records would misinterpret the second half as a separate event.

## Count Dynamic Executions When Choosing Capacity

`stop` writes linearly with no per-record capacity clamp on the device. You must budget slots for the busiest single warp; otherwise a linear cursor can overrun into an adjacent slab.

```text
Three ranges per iteration (start and end each), 20 iterations
  Ordinary records      3 × 2 × 20 = 120 slots
  Post-loop point marker               1 slot
  Two inline sync points         2 × 2 slots
  Total                              125 slots
```

With capacity 128, `stop` requires `32 + 128 × 8 = 1056` bytes per warp. Entry and exit timestamps live in the header and do not consume record slots.

`ring` works like a circular paper tape: after writing a record, it compares the cursor's byte offset relative to the slab base and wraps back to the beginning of the record area once it reaches `32 + capacity × 8`. This path uses one additional UR and one additional UP.

```text
capacity = 4
header [ 0 ][ 1 ][ 2 ][ 3 ]
         ^                 |
         +-----------------+
Next write position is saved at exit as an offset relative to base
```

A `ring` with inline sync points reserves an extra 8 bytes at the tail of each slab to accommodate a two-slot write starting at the last ordinary slot. Because `ring` keeps only bounded history, a range whose start was overwritten may leave only its end event.

## Exits and Relocation

Before an unconditional `EXIT`, the splicer inserts an exit anchor and folds the corresponding wait into the exit instruction. For a conditional early exit, the splicer rewrites the original exit into a branch with the same predicate so only paths that are actually exiting execute the anchor.

```text
Original layout           New layout
@P0 EXIT                  @P0 BRA cold
continue compute          continue compute
                          ...
                          cold: write exit anchor
                                EXIT
```

The conditional branch inherits the original exit's control word. Multiple cold exits can share a stub only when their resource requirements are compatible. `cold_exit_stub_count` in the report shows how many stubs were actually generated.

Before emitting any bytes, the splicer computes two addresses for each original instruction. `entry_map` points to the inserted sequence that must execute first, while `pc_map` points to the preserved or replaced original instruction. Internal branches targeting old PC 0 must skip `INIT`, otherwise a loop back to the entry would repeatedly reset the cursor.

| Control transfer | What must be updated after layout |
| --- | --- |
| Direct branches | Displacement from the new source PC to the new target entry |
| Supported `BRX` | Instruction-base relationship, signed 32-bit entries in the constant2 jump table, and `0x34` targets |
| `CALL.REL.NOINC` and `RET.REL.NODEC` | Call target, return base, and immediates constructing the return PC |

For instance, if an indirect target is declared without a matching local `LDC` constant-table load, the splicer cannot determine which table entries to rewrite. The implementation also rejects target constant2 tables that carry ELF relocations. Finally, the code section is padded with `NOP`s to meet the original section alignment.

## Reading the Report Back to Source Sites

```bash
aiket splice U.cubin sites.json --capacity 128 -o patched.cubin
```

On success, this writes `patched.cubin` and a sibling report `patched.json`. The report describes the generated artifact so you can inspect the following fields before running on a GPU.

| Field | Question it answers |
| --- | --- |
| `appended_param_ordinal`, `appended_param_c0_offset` | Host parameter position and device load offset |
| `warp_slab_bytes`, `capacity_per_warp` | How many bytes and record slots to allocate |
| `sites[].requested_pc`, `sites[].original_pc` | Requested boundary versus actual original-program boundary selected |
| `sites[].coalesced_record` | Whether a paired write was used |
| `sites[].probe_instruction_count` | How many recording instructions were emitted at that site |

Generating and disassembling the candidate verifies binary structure. How many warps were collected, whether capacity held, and how runtime was affected must be checked during execution.

## Summary and Next Chapter

Each record now has a well-defined writer, address, layout, and clock source. The next chapter turns to the case where official IKET has already defined the events and collector, and shows how AIKET restores the original computation into the official observation path.

[Previous · 07](07-hazards-roles-and-zero-gpr.md) · [Next · 09](09-official-iket-backend.md)
