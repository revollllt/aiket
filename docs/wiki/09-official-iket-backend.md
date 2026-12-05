# 09 How the Official IKET Backend Builds A from U and M

> Language: **English** | [中文](09-official-iket-backend.zh.md) | [Handbook Home](README.md)
>
> **Chapter Goal**: Pin down two source boundaries using the affine example, decode official recording templates, and distinguish candidate binaries, live collection, and performance comparisons.
>
> **Source Code**: [restore.py](../../aiket/restore.py), [native.py](../../aiket/native.py), [pipeline.py](../../aiket/pipeline.py), [affine example](../../examples/affine/README.md)

Think of marking performance cues on a musical score: you want the musicians to play the exact original notes and rhythm while the recording engineer still recognizes every official cue. AIKET has two compiled artifacts to draw from. The first preserves the original compute; the second supplies cues that the official toolchain recognizes. When combining them, *which* notes a cue sits between matters just as much as the cue itself.

## Four Artifacts, Four Questions

```text
Original CUDA source
    |                                |
    | markers disabled               | official IKET markers enabled
    v                                v
U: original compute              M: compiled official observation points
    |                                |
    +---------- sites.json ----------+
                     |
                     v
                  A.cubin
                     |
                     v
       official IKET patch / collect / decode
                     |
                     v
          actual records and timeline
```

| Artifact | Role in this workflow |
| --- | --- |
| U | Supplies original instruction order, register allocation, control transfers, and resource metadata |
| M | Supplies recognizable event declarations, real recording templates, and the ELF container holding them |
| Plan | Specifies which boundary in U receives which template from M, and where any payload comes from |
| A | Candidate cubin ready to hand back to the official toolchain |

Write `F(A)` for the function body of `A` after the official toolchain patches it. On disk, `A` still contains the placeholder stores and `PMTRIG` instructions that the official tool recognizes. To know which store instructions actually execute, inspect `F(A)`.

## First Determine What affine Actually Measures

Each thread in the example kernel processes one element and executes 256 fused multiply-adds. The range is named `affine_iterations` with type `U32`. It pushes the constant `0u` before entering the loop and pops after leaving it. See [example source](../../examples/affine/kernel.cu).

```cpp
float value = input[index];
#ifdef IKET_ENABLE
IKET_RANGE_PUSH(example_compute, 0u);
#endif
#pragma unroll 1
for (unsigned iteration = 0; iteration < 256; ++iteration) {
    value = __fmaf_rn(value, 0.999f, 0.001f);
}
#ifdef IKET_ENABLE
IKET_RANGE_POP();
#endif
output[index] = value;
```

The GPU can issue the input load early and wait for data readiness only at the first dependent FMA. Even though the start anchor comes after the load is issued, the measured range may still include the stall waiting for that first use. Seeing 256 FMAs in source code does not mean the measured duration is pure arithmetic latency.

```text
input load issued
    |
  PUSH
    |
multiplier and counter setup
    |
first FMA may wait for input readiness
    |
remaining iterations and back-edge
    |
  POP
    |
output address setup and store
```

If you moved the entry anchor onto the target of the loop back-edge, every iteration could emit another PUSH. Such an `A` would still compute all 4096 values accurately while changing the range count.

## Building Comparable U and M Inputs

The recorded build environment for this example is CUDA 13.1.115, SM90a, and IKET SDK 4.6.2. The commands below run from the repository's example directory, with `IKET_CUDA_ROOT` pointing to the `iket-cuda` source directory used by your installation.

```bash
cd examples/affine
mkdir -p artifacts
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90a --cubin \
  kernel.cu -o artifacts/U.cubin
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90a --cubin \
  -DIKET_ENABLE -I "$IKET_CUDA_ROOT/include" \
  kernel.cu -o artifacts/M.cubin
python run.py --image artifacts/U.cubin
```

The launcher loads the given path via CuPy's `RawModule` and retrieves `affine_iterations`. It pre-fills the output buffer with NaN, synchronizes after the launch, and compares every element against a float32 host reference. See [launcher](../../examples/affine/run.py).

```text
Input elements                     4096
Threads per block                  128
CTAs                               4096 / 128 = 32
Warps per CTA                      128 / 32 = 4
One PUSH/POP pair per warp         32 × 4 = 128 ranges
```

Numerical correctness and event fidelity are therefore two separate checks. The numerical check uses `rtol=2e-5` and `atol=2e-5`. Confirming 128 ranges and zero payloads requires live collection.

## Mapping the Three PCs in the Plan Back to the Right Files

In the build inspected by the example, the plan has two sites. `template_end` is inclusive of the final instruction. See [site plan](../../examples/affine/sites.json).

| Observation point | Insertion PC in U | Template start..end PC in M | `payload_register` |
| --- | ---: | ---: | --- |
| PUSH | `0xc0` | `0xf0 .. 0x140` | 255 |
| POP | `0x120` | `0x1a0 .. 0x1d0` | `null` |

The `255` on PUSH refers to the zero register, indicating that the template carries a payload whose value is zero. The `null` on POP means no payload. Although both look inconspicuous on screen, they correspond to different payload counts in the official event schema.

You can read the repository's plan directly on CPU and recompute how many instructions each template spans.

```python
from pathlib import Path
from aiket.pipeline import read_plan

kernel, sites, growth = read_plan(Path("sites.json"))
print(kernel, growth)
for site in sites:
    count = (site.template_end - site.template_start) // 16 + 1
    print(hex(site.original_pc), count, site.payload_register)
```

Expected output when run from `examples/affine`:

```text
affine_iterations 0
0xc0 6 255
0x120 4 None
```

6 and 4 are the slot counts of the selected windows in M. Relocating them to new addresses may also insert election or wait instructions, so check the report for the actual growth in A. Whenever the compiler, macros, or build flags change, re-examine the boundaries in U and M.

## How the Backend Recognizes an Official Template

`optimize` resolves the same-named kernel and disassembles both U and M. `restore_original_compute` requires both binaries to target SM90 and to match on parameter-region start, size, constant0 contents, and static shared memory size. That guarantees U's compute and parameter layout fit cleanly inside M's container.

A template begins with a supported clock read and ends with `PMTRIG`. In between, the backend must recognize a read-modify-write `LOP3.LUT` tagging the timestamp, an `STS` storing the timestamp, and any payload store required by that event.

```text
Window in M (schematic; concrete registers come from the disassembly)
  read clock
  tag timestamp in place
  store timestamp to placeholder address
  if payload present, store to corresponding offset
  PMTRIG
```

Timestamp tagging expects one or two instructions. Ordinary payload templates look for an `STS` at `+0x4`. Sync anchors follow their own rules, such as `STS.64 [...+0x8]` storing the full globaltimer. If ordinary compute instructions are mixed into the window, it cannot simply be copied to a new site.

The clock domain is determined from the template's actual instructions. Ordinary globaltimer, SM-local clock, and dual-read sync templates are reported as `global`, `sm`, and `sync` respectively. Any conflict with the domain declared in the plan is rejected.

The default `sm_first` policy requires at least one sync anchor whenever any SM-local clock site is present. Plans that use globaltimer everywhere do not need an added sync point. This rule applies to official templates; Chapter 08's standalone header uses a different sampling scheme.

## Dependencies Rebuilt During Migration

The first dependency is **who writes**. For templates requiring election, `native_election_form` extracts the recognized SM90 `ELECT Pd, URZ, PT` form from M and substitutes only necessary fields such as the destination predicate.

`preserve_guard_readiness` checks the issue spacing between the election instruction and the first guarded instruction that consumes it. For this specific form, the minimum spacing is 13 encoded cycles. If existing spacing is 9, leaving a deficit of 4, the backend tries to add that deficit to the election instruction's stall.

```text
ELECT  -- original encoded spacing 9 -->  first guarded recorder instruction
       -- add remaining 4 ------------->
       -- adjusted spacing at least 13 ->
```

This rule is established specifically for that SM90 template. Do not treat 13 as a universal latency for emitting `ELECT` on other architectures.

The second dependency is **what is written**. When a payload comes from a value computed in U, the plan and analysis must prove that the value reaches the site from its definition and is ready at that point. For predicated writes, `reaching_register_definitions` retains the prior definition along the unexecuted path.

The third dependency is **when scratch values may be overwritten**. The backend walks successor paths to locate retirement boundaries for recorder stores and inserts waits where needed. If a successor still uses an original predicate, any register used to save it must stay within the active quota and hardware occupancy budget.

## Placeholder Addresses and Real Cursors

For UR-addressed templates, the backend can extract cluster-rank loading and address construction from M, compute the placeholder address once early, and reuse it across sites. When duplicate `ULEA` instructions inside sites are removed, the original issue spacing is adjusted as well.

```text
In A:           election, timestamping, STS / PMTRIG per the original protocol
                  |
                  v
Official patch: recognizes native record sequences, installs official stores and cursor logic
                  |
                  v
F(A):           collected by the official collector
```

Official helpers use `UR0` and `UR1`. If U's computation uses either register, the current restore path refuses to splice. GPR-addressed templates require four register groups of native effects and must prove that the address remains live from PUSH to its paired POP; `carried_address_lifetime` checks whether any path bypasses PUSH to reach POP directly.

The official path also rejects unsupported indirect branch relocations or constant4 accesses in U. Chapter 08's standalone path handles one verified class of constant2 jump tables; always read the support boundaries of the two paths separately.

## What to Check After Generating the Candidate

```bash
python -m aiket artifacts/U.cubin artifacts/M.cubin sites.json \
  -o artifacts/A.cubin
```

This produces `artifacts/A.cubin` and `artifacts/A.json`. Construction starts from M's container, maps U's kernel resource attributes and parameter descriptors onto that container's symbol index, and installs the new code. Insertion points and the new locations of original instructions are recorded separately in the report.

`metadata_snapshot` uses the official `iket.Context` to read range declarations, event declarations, and per-kernel static site event and payload-type counts. The snapshots of M and A must match, and the candidate must disassemble cleanly before the final output files are written.

| Report field | How to read it |
| --- | --- |
| `official_metadata_preserved` | The two static snapshots parsed by the official tool match |
| `original_pc_map` | Where to find each original compute instruction from U inside A |
| `branch_entry_map` | Where to find the code that runs first when branching to that location in A |
| `original_control_wait_bits_added` | Which original instructions received additional wait-mask bits |
| `clock_summary` | Clock domains actually used by the templates |
| `candidate_register_count` | Static register count declared for A |

## Collecting M and A with the Same Launcher

```bash
run-iket --log-level debug --output-dir artifacts/capture-M profile --keep \
  --max-ts-cnt-per-warp 16 --postprocess perfetto -- \
  python run.py --image artifacts/M.cubin

run-iket --log-level debug --output-dir artifacts/capture-A profile --keep \
  --max-ts-cnt-per-warp 16 --postprocess perfetto -- \
  python run.py --image artifacts/A.cubin
```

A passing launcher prints a line of the form `A.cubin: all 4096 outputs match; max_abs=...`, where the trailing number is the measured maximum absolute error. The timeline and records are generated by the official tool.

When interpreting the experiment, separate four questions: Is the loaded function body actually the intended `F(A)`? Did all numerical outputs pass element by element? Did all 32 CTAs each have 4 warps contribute one range with the declared payload? And if evaluating perturbation, do you have a matched timing comparison under the same environment, inputs, and observation definition?

The first three establish whether the observation is valid. The fourth requires independent measurement—neither site count nor static register count converts into a speedup ratio.

## Summary and Next Chapter

The official observation path takes compute from U and protocol from M, then hands A back to the official toolchain. The next chapter returns to standalone mode to trace how an unmodified launcher hands off a live kernel launch to a patched function with an appended parameter.

[Previous · 08](08-standalone-splicing.md) · [Next · 10](10-cupti-injection-and-cache.md)
