# MLA decode with declared events

This small paged-KV CUDA kernel uses the Python standard library and the
CUDA Driver API. Run from the repository root on Linux with the CUDA toolkit.
Use `sm_90a` for Hopper or `sm_120a` for Blackwell.

```bash
build="nvcc -std=c++17 -arch=sm_90a -O3 --use_fast_math -lineinfo -I aiket/include -cubin examples/mla_decode/mla_decode.cu -o mla_decode.cubin"
$build
python3 examples/mla_decode/run.py mla_decode.cubin
python3 examples/mla_decode/run.py mla_decode.cubin --use-profiler
```

Both runs warm up once, run again and compare the result with the same CPU
reference. The default path loads the original image and allocates no trace
buffer. Profiling prepares a temporary instrumented image and records only
the latest call. Choose a fresh `--out-dir` for each capture.

On a cluster, record to node-local scratch and archive the finished capture
before releasing the node. If a shared filesystem reports `FileExistsError`,
choose a fresh destination. The wrapper refuses to overwrite a capture.

```bash
scratch=$(mktemp -d /tmp/aiket-mla.XXXXXXXX) &&
python3 examples/mla_decode/run.py mla_decode.cubin --use-profiler \
  --out-dir "$scratch/capture" &&
  tar -czf "$(basename "$scratch").tar.gz" -C "$scratch" capture
```

Open `mla_trace_out/trace.pftrace` in [Perfetto UI](https://ui.perfetto.dev).
Expand an SM and a warp, then select a `qk_scores` slice. The `payload`
argument is the KV iteration, including zero. Each of 64 warps visits
the first three stages eight times, then normalizes its output once.
The launcher checks all 1,600 ranges in execution order. It rejects ambiguous
clocks, inconsistent SM placement within a CTA and incomplete traces. It
checks the final event against the warp's exit in SM cycles. When several
warps share a [global timer tick](../../docs/manual/04-timing-telemetry-and-overhead-model.md),
the calibrated event can appear a few nanoseconds beyond the displayed exit.

| Event | Work inside the source boundaries |
| --- | --- |
| `qk_scores` | Look up the KV page, accumulate and scale the scores, then publish them to shared memory. |
| `softmax_weights` | Read neighboring scores, update the running maximum and compute exponential weights for PV. |
| `pv_reduce` | Reduce the weighted V values and update the output accumulator. |
| `normalize_output` | Divide by the running denominator and write the result. The range ends after the store instruction. |

These are per-warp elapsed intervals in a small scalar example. The three
loop ranges include their CTA barriers. A deferred barrier can move some
waiting across a probe. In the reviewed SM90 and SM120 builds the compiler
also hoists V loads into `qk_scores` and schedules the final accumulator
update after the `pv_reduce` boundary. The output interval cannot establish
global visibility of the store.

## Compare writeback schedules

The same `use_profiler` flag controls recording. With SASS recording enabled,
select the optional `sink` schedule to test delayed writeback on SM90 or SM120.
Use separate directories and the same original cubin for both runs.

```bash
python3 examples/mla_decode/run.py mla_decode.cubin --use-profiler --out-dir immediate
python3 examples/mla_decode/run.py mla_decode.cubin --use-profiler --probe-schedule sink --out-dir sink
```

Python callers can set `probe_schedule="sink"` on `run_mla`, `wrapper.plan` or
`Profiler`. The default remains `immediate`. The source recorder only accepts
the default. A 32-bit uniform KV payload can move with the store when the
register value stays unchanged through writeback. The event clock stays
at its original observation point. A 32-bit lane register can supply
the same KV index. If the compiler reuses that register before writeback,
the scheduler needs a free pair to save the sampled bits. Check
`probe_schedule.sunk` for stores actually moved and `shared_boundaries` for
shared clocks, including when a requested writeback falls back.

## How it fits together

1. [mla_decode.cu](mla_decode.cu) declares `enum class Event` and brackets
   each phase with `AIKET_BEGIN` and `AIKET_END`. The four ranges use eight
   static sites and record `6 * num_kv + 2` logical endpoints per warp.
   When the compiler places the end of `qk_scores` and the start of
   `softmax_weights` at the same instruction, the default SASS recorder can
   [share their clock](../../docs/manual/08-binary-patching-and-runtime-injection.md).
   With that one shared boundary per iteration, eight iterations use 42
   slots for 50 endpoints. The KV index, including zero, stays on the
   START event. The wrapper reserves space for all endpoints so the same
   call works when compilation places them apart. The original
   build strips the calls. [The marker rules](../../docs/manual/06-probe-sites-and-plan-contract.md)
   describe which declarations and payloads can be resolved.
2. [MLADecodeWrapper](wrapper.py) owns the context, kernel arguments and
   device arrays. [aiket.Profiler](../../aiket/profiler.py) prepares the image,
   clears the per-warp buffer before each profiled launch and exports the
   recorded events after synchronization.
3. [run.py](run.py) supplies the test inputs and checks the results. To use
   the same test from Python, change only `use_profiler`.

```python
from pathlib import Path
from examples.mla_decode.run import run_mla

run_mla(Path("mla_decode.cubin"), use_profiler=True, out_dir=Path("capture"))
```

For custom inputs, pass flat lists as in [run.py](run.py). One query has
128 elements. The key and value arrays each contain 128 elements per page.

```python
from pathlib import Path
from examples.mla_decode.wrapper import MLADecodeWrapper

use_profiler = True
with MLADecodeWrapper(Path("mla_decode.cubin")) as wrapper:
    wrapper.plan(blocks=1, num_kv=2, use_profiler=use_profiler)
    q, k, v, pages = [0.5] * 128, [0.25] * 256, [0.125] * 256, [0, 1]
    output = wrapper.run(q, k, v, pages)
    if use_profiler:
        wrapper.export_trace("single.pftrace")
```

`wrapper.reset_profiler()` discards the last capture. A new run is required
before export. Add `capture_dir=Path("new_capture")` to keep the standard
offline record. Use `--benchmark` only in normal mode.

## Inspect or change the recorder

```bash
python3 -m aiket show mla_trace_out --agent
python3 -m aiket export mla_trace_out --cta 0,0,0 -o cta0.pftrace
python3 examples/mla_decode/run.py mla_decode.cubin --use-profiler \
  --nvcc-command "$build" --out-dir mla_source
```

The last command opts into compiling a temporary CUDA source recorder.
The default SASS recorder resolves the original line information and saves
`sites.json`. Both paths save `trace.bin`, `launch.json`, `patched.json` and
`summary.json`. For a launcher owned by another library, see
[FlashAttention-3](../flashattention3/README.md) and
[Llama 1B](../llama1b/README.md).
