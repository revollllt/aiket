# Generating SASS fields and register effects from denvdis

**Implemented for the HTML inspector.** AIKET ships generated SM90 and
SM120 field layouts. Register effects are evaluated in a separate
development tool. The existing static decoder and native life reader still
determine dependencies, scratch allocation and probe placement.

## Use the inspector

Open a warp interval, select a **Control** comment and expand **Opcode,
guard and operands**. A unique match shows the SM and denvdis class.
For `CS2R.32 R7, SR_CLOCKLO`, bits 23–16 encode R7, bits 79–72 hold
`0x50` and bit 80 selects a single register. Unassigned slices keep
their original bits. Multiple matches, such as an `ELECT` form with an
optional source, keep the saved layout. Captures without original words
still show the available SASS text and register links.

[Report export](../aiket/views/report.py) builds a separate, deduplicated set
of layouts from [the capture](../aiket/analysis/decode.py). The report combines
those slices with the saved opcode, guard and seven control fields.
Re-exporting an existing `sass.encoding` v1 capture needs neither a new
GPU run nor a copy of denvdis. The capture files remain unchanged.

## Regenerate or compare

Use the [upstream data12 directory](https://github.com/redplait/denvdis/tree/35f110322fb0f91b0e7c1d4790881df0eacb7eb8/data12)
or the same snapshot from [Agentic-SASS](https://github.com/fan1997/Agentic-SASS/blob/4f6a9934dc930aa2982ce94b25011f02e6ccd54d/THIRD_PARTY_NOTICES.md).
Set `MD` to the directory containing `sm90_1.txt` and `sm120_1.txt`.
Run these commands from the AIKET root.

```sh
# Regenerate the packaged subset. Write a full index separately for inspection.
python3 tools/generate_isa.py "$MD"
python3 tools/generate_isa.py "$MD" --all-families --output /tmp/denvdis_all.py

# Compare against a saved life listing for the same original cubin.
python3 -m tools.verify_isa "$MD" kernel.cubin --life kernel.life
# Or let nvdisasm produce the listing for one symbol.
python3 -m tools.verify_isa "$MD" kernel.cubin --kernel my_kernel
```

The [generator](../tools/generate_isa.py) reads 1,589 SM90 and 1,414 SM120
forms in the full snapshot, including alternates. It keeps all candidates within
each selected family, including alternate spellings. The packaged
[table](../aiket/isa/generated.py) covers 27 families, 122 SM90 forms
and 112 SM120 forms. They share 190 physical layouts. The generator
extracts facts from the machine descriptions. See [NOTICE](../NOTICE) for
provenance and the [upstream license](../LICENSES/denvdis-LGPL-2.1.txt).

The [matcher](../aiket/isa/denvdis.py) looks up the target, split
[opcode](../aiket/isa/opcodes.py) and disassembled family. It checks
fixed bits and finite selector domains, including enum and table values.
It does not implement the full assembler constraint language. A match
qualifies a **field display**. It cannot establish register availability
or asynchronous completion.

The [comparison tool](../tools/verify_isa.py) binds register banks from
`FORMAT` and evaluates `IDEST_SIZE` and `ILABEL_*_SIZE` for reviewed
forms. It compares inferred sets with [nvdisasm life ranges](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#nvdisasm)
and the existing [static decoder](../aiket/isa/operands.py). Its JSON reports
instruction occurrences, distinct words, missing and extra reads and
writes, and the PCs of static rejections. Unknown forms retain their
original effects in a private copy. Only this copy is used to check for
changes to [register definitions and liveness](../aiket/isa/flow.py).

## Offline evaluation

The two `dot_tiles` sets and the pointwise kernel were cross-compiled
with CUDA 13.1. Each comparison used the life listing of the corresponding
binary. Counts are static instruction occurrences across 36 kernel symbols.

| Sample | Instructions | Compared with native life | Also compared with static decoder |
| --- | ---: | ---: | ---: |
| SM90 FA3 | 3,216 | 1,777 | 1,777 |
| SM90 `dot_tiles`, six variants | 1,504 | 784 | 768 |
| SM120 `dot_tiles`, six variants | 1,280 | 708 | 660 |
| SM90 warpgroup probes, 21 variants | 5,584 | 2,498 | 2,498 |
| SM90 and SM120 pointwise probes | 80 | 25 | 25 |
| **Total** | **11,664** | **5,792** | **5,728** |

The generated layouts matched 2,385 of 4,633 distinct (SM, word) pairs.
Of 4,694 rows with generic operand labels, 1,709 gained specific fields.
All compared read/write sets agreed. The static reader rejected 64
`LDGSTS` instructions with a negative offset printed as `+-0x800`.
Those rows matched native life only. The remaining 5,872 instructions
kept their saved layouts. They contribute no read/write validation.

No register-definition links or live sets changed in the comparison.
The same four pointwise sites produced byte-identical cubins through
the static and native paths on each target, at 14 registers before and
after instrumentation. These are CPU checks. They do not measure
execution time or probe perturbation.

## What the descriptions provide

The [SM90](https://github.com/fan1997/Agentic-SASS/blob/4f6a9934dc930aa2982ce94b25011f02e6ccd54d/third_party/denvdis/data12/sm90_1.txt)
and [SM120](https://github.com/fan1997/Agentic-SASS/blob/4f6a9934dc930aa2982ce94b25011f02e6ccd54d/third_party/denvdis/data12/sm120_1.txt)
descriptions contain one `CLASS` or `ALTERNATE CLASS` per form. Treat the
architecture and form as the unit of generation. A mnemonic can have many
forms, and identical assembly can use different fields across targets.

| Input | Generate | Example or limit |
| --- | --- | --- |
| `OPCODES`, `ENCODING` | Opcode index, fixed bits, ordered bit slices and operand bindings | The 13-bit opcode joins bit 91 and bits 11–0. The `FFMA` register form joins bits 80 and 76 for `fmz`. |
| `FORMAT`, enums, `TABLES_*` | Register banks, modifiers and finite selector domains | `S2UR` binds `URd` to bits 21–16 on SM90 and 23–16 on SM120. The SM120 physical field is named `Rd`. Follow its binding to `URd`. |
| `PREDICATES` | Evaluate `IDEST_SIZE` and `ILABEL_*_SIZE` in bits | `CS2R.32 R7, SR_CLOCKLO` writes R7. A 64-bit `CS2R` writes a pair. The size expressions do not enumerate every predicate effect. |
| Reviewed semantics | Map operands to reads and writes, expand implicit operands, handle guards and zero registers | `IADD3.X` can consume and produce carry predicates. `P2R` reads the predicate mask's selected registers and `R2P` writes them. |

The [Agentic-SASS reader](https://github.com/fan1997/Agentic-SASS/blob/4f6a9934dc930aa2982ce94b25011f02e6ccd54d/foundation/isa/denvdis_reader.py#L332-L450)
parses fields and expressions. Its [encoding database](https://github.com/fan1997/Agentic-SASS/blob/4f6a9934dc930aa2982ce94b25011f02e6ccd54d/foundation/isa/sass_encoding_db.py#L532-L590)
indexes candidate forms and ranks matches. Its [dependency analyzer](https://github.com/fan1997/Agentic-SASS/blob/4f6a9934dc930aa2982ce94b25011f02e6ccd54d/optimizer/safety/sass_dependency_analyzer.py#L703-L744)
and [denvdis register tracker](https://github.com/redplait/denvdis/blob/35f110322fb0f91b0e7c1d4790881df0eacb7eb8/test/nv_track.cc#L293-L414)
also apply explicit operand rules. A preference between assembly spellings
cannot prove which physical registers are safe to overwrite.

For example, `UTMALDG.4D [UR24], [UR16], desc[UR18]` reads UR24–29,
UR16–17 and UR18–19. The first operand binds to `URb` and spans 192 bits.
The other two each span 64 bits. This describes source consumption only.

A counterexample to inferring effects from sizes alone appears in FA3.
`IADD3 R57, P2, R95, R18, RZ` writes P2. A later
`IADD3.X R60, R33, R19, R32, P2, !PT` reads P2. The two forms share
opcode `0x210`. A decoder that follows only the integer tuple sizes
would lose that dependency.

## Remaining work

Expand coverage by adding whole families to `TRACE_FAMILIES`. Check fixed
bits, alias collisions and physical widths with independent words before
using a new layout. Keep unsupported effects unknown. Test PR masks and
the SM120 truncated uniform-register life columns separately. Encoding 63
denotes `URZ` on SM90 and `UR63` on SM120.

Any future change to placement must explain missing **and extra** register
effects, since an extra write can kill a live value. Compare scratch choices,
scoreboard and [WGMMA holds](../aiket/isa/hazards.py), sample and store PCs,
binary output and register count on held-out kernels. A correct tuple width
does not tell us when Tensor Core results are ready.
