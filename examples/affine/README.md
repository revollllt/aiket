# One ordinary IKET observation, then AIKET

This small CUDA C++ example uses a normal CuPy cubin loader. The examined
build uses CUDA 13.1.115, SM90a and IKET SDK 4.6.2.

Install AIKET in the SDK environment, install CuPy, and set `IKET_CUDA_ROOT` to
[iket-cuda](https://github.com/revollllt/iket-cuda). From this directory:

```bash
mkdir -p artifacts
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90a --cubin kernel.cu -o artifacts/U.cubin
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90a --cubin \
    -DIKET_ENABLE -I "$IKET_CUDA_ROOT/include" kernel.cu -o artifacts/M.cubin
python run.py --image artifacts/U.cubin
run-iket --log-level debug --output-dir artifacts/capture-M profile --keep \
    --max-ts-cnt-per-warp 16 --postprocess perfetto -- python run.py --image artifacts/M.cubin
```

The human marker observes the affine loop's envelope after input-load issue and
before output-store preparation. The original load becomes ready at its original
first dependent FMA; this is not a pure arithmetic-latency measurement. Each CTA
has four warps and each warp contributes one range. The constant payload is zero;
CTA/warp headers identify the work without retaining a new source task variable.
All 4,096 fresh outputs are checked against the same-input float32 reference.

Ask the agent to use the [optimization skill](../../.agents/skills/optimize-kernel/SKILL.md):

> Inspect this source, U, M and the official patched body. Preserve the ordinary
> observation. Resolve the two source boundaries and native point templates,
> review the supplied site plan against this build, generate A with AIKET, and
> collect A with official IKET. Check actual F(A), numerical outputs, all 128
> ranges and zero payloads. Do not infer a performance win from this fixture.

`sites.json` records the examined build's two points. Its PCs are per-binary
input, not reusable optimization rules. For a different compiler/build, the agent
must inspect the actual instruction boundaries and update the plan. The first
point precedes original loop setup; the second follows the original loop exit.
The backedge must not re-enter the first point. Both come from the existing
native clock-through-PMTRIG templates; no replacement event format is introduced.

```bash
python -m aiket artifacts/U.cubin artifacts/M.cubin sites.json -o artifacts/A.cubin
run-iket --log-level debug --output-dir artifacts/capture-A profile --keep \
    --max-ts-cnt-per-warp 16 --postprocess perfetto -- python run.py --image artifacts/A.cubin
```

Open the resulting `.pftrace` with Perfetto. The launcher changes only its normal
`--image` argument; IKET still patches, collects and decodes the records. For
larger kernels, derive buffer bounds from the actual task and warp schedules,
as in the [FlashMLA example](../flashmla/README.md). Comparing overhead
requires a separate matched U/I/A experiment.
