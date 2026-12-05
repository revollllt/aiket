# Standalone MLA-Style Decode Example

Minimal self-contained paged-KV decode kernel demonstrating single-build
zero-compiler-intrusion macros ([aiket_markers.cuh](../../aiket/include/aiket_markers.cuh))
and zero-edit line-range tracing without external Python GPU frameworks.

## Build & Trace

```bash
# Use -arch=sm_90a on Hopper or -arch=sm_120a on Blackwell
nvcc -arch=sm_120a -O3 --use_fast_math -lineinfo \
  -I aiket/include \
  -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin

# Option 2: scan stripped AIKET_START / AIKET_END / AIKET_POINT macros from source
python3 -m aiket trace \
  --cubin mla_decode.cubin \
  --source examples/mla_decode/mla_decode.cu \
  --capacity 128 \
  --out-dir trace_out \
  -- python3 examples/mla_decode/run.py mla_decode.cubin
```

The capture keeps the device buffer in `trace.bin` and the statistics in
`summary.json`. Read the summary with `aiket show trace_out`. Run
`aiket export trace_out -o trace.pftrace` and open the file in
[Perfetto UI](https://ui.perfetto.dev) to inspect per-SM and per-warp timelines.
