# Event profiling and the kernel wrapper

The first acceptance case is [MLA decode](../examples/mla_decode/README.md).
The same Python call prepares data, warms up, runs and checks the kernel in
both modes. Changing only `use_profiler` requests a capture of the last run.
Use [FlashInfer's MLA example](https://github.com/flashinfer-ai/flashinfer/blob/main/profiler/mla.py)
as the reference for the wrapper lifecycle and [Perfetto UI](https://ui.perfetto.dev)
for timeline inspection.

## User contract

1. Use paired ranges for every event in the MLA, FlashAttention-3 and Llama
   examples. In the MLA CUDA source, declare a scoped enum and bracket work
   with `AIKET_BEGIN(Event::qk_scores, kv)` and `AIKET_END(Event::qk_scores)`.
   The member names supply timeline labels. Each range consumes two static
   sites per compiled copy. Repeated visits in a loop reuse those sites.
   [FA3](../examples/flashattention3/events.cuh) and
   [Llama](../examples/llama1b/events.cuh) declare paired events in upstream
   excerpts. Resolve reviewed copies with checked source ranges. Keep
   `--auto-ranges` as an explicit choice for generic SASS observations. Retain the 63-site encoding,
   lower-level instant events and existing string and numbered markers.
2. Call `wrapper.plan(..., use_profiler=False)` by default. Load the original
   image without probes, trace allocations or device-side switches. Set
   `use_profiler=True` to prepare the instrumented variant once. Keep the same
   input tensors, stream, launch geometry and numerical reference.
3. Call `wrapper.run(...)` for warmup and measurement. Return the normal kernel
   output. Clear recording state before each captured launch and export only
   the last completed run. Expose explicit reset. Reject stale exports.
4. Use `wrapper.export_trace(...)` to write a standard capture and a Perfetto
   trace. Device synchronization, host copy and export stay outside benchmark
   timing. Use only uninstrumented runs for performance comparisons.

## Implementation order and boundaries

| Step | Owner and change | Exit check |
| --- | --- | --- |
| 1. Declarations | Shared marker scanner and CUDA header. Resolve qualified members before lowering to existing name and phase fields. | Reject unknown or ambiguous names, unsupported declarations, mixed kinds and unmatched ranges with locations. Keep legacy markers working. |
| 2. Placement | SASS line resolution feeds the existing sites.json contract. Source recording compiles its temporary CUDA copy. | Inspect requested and resolved boundaries. Reject unsafe mappings. Preserve names and payload semantics across backends. |
| 3. Launch | A reusable Python profiler manages the instrumented image, buffer and capture. The example wrapper owns kernel arguments and launch settings. Keep external injection available for applications that own their launch. | The off path loads the original cubin. A warmup followed by a run yields one capture. A failed run cannot expose a previous buffer. |
| 4. Decode and export | Reuse the warp scanner, calibrator, capture metadata and streaming Perfetto writer. | Validate SM, CTA, warp, names, cycles, zero-valued payloads, crossing ranges and missing endpoints. Check that all three examples emit only ranges. Keep separate compatibility tests for instants. Never synthesize completion of asynchronous operations. |
| 5. MLA | Exercise both modes against the same CPU reference, then inspect the trace. | Check counts below and open the result with Perfetto. |
| 6. Extensions | Exercise FlashAttention-3 forward and a Llama 1B megakernel with the same mode switch. | Record source and build identity, launch settings, reference checks, observed events and capture quality separately for each workload. |
| 7. Release | Update the quick start, manual and agent instructions. | Run the CPU suite, check links and distinguish offline validation from native collection. |

## Validation matrix

- Test valid and invalid declarations, nested and adjacent boundaries, repeated
  visits, the site budget, payload binding, old captures and both backends.
  Check the wire representation independently of the writer. Preserve the
  distinction between an absent payload and iteration zero.
- For the default MLA launcher, 16 blocks of four warps visit three ranges
  per KV iteration for eight iterations. Each warp then records one
  `normalize_output` covering normalization and output store issue. Expect eight
  static sites, 3,200 recorded endpoints, 1,600 intervals and zero instants,
  excluding warp lifetimes. Check every warp and iteration, overflow,
  unmatched boundaries and output error. For other shapes, expect
  `3 * num_kv + 1` ranges per warp.
- On authorized hardware, compare original and recorded results on SM90 and
  SM120 where supported. Check the original code, register use, spills,
  occupancy and perturbation separately. Report uninstrumented latency in
  microseconds, TFLOPS and MFU where the work count and device peak are known.
- For FA3, verify each GEMM reaches the wait for its own group, including
  the crossing QK and PV intervals. For Llama, distinguish a full store
  wait from the read wait that releases a shared source buffer. Issue or
  commit alone cannot establish completion. Use the actual
  upstream launcher and a matching binary or source mapping. Keep external
  sources, large binaries, raw captures and experiment journals outside this
  repository. Do not infer phase names from kernel symbols or fixed PCs.

## Scope

The core stays dependency-free. Use the existing native Perfetto writer for
streaming output, with FlashInfer's tg4perfetto workflow as the usability
reference. Keep the present trace.bin layout and additive metadata contract.
The initial enum grammar covers direct declarations and calls in one file.
Complex macro expansion, general C++ parsing and new replay mechanisms are
outside this update.
