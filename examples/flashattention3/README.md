# FlashAttention-3 causal forward

Run [workload.py](workload.py) from the AIKET root on a Hopper GPU (SM90).
Use CUDA-enabled PyTorch and build the
[FlashAttention-3 Hopper package](https://github.com/Dao-AILab/flash-attention/tree/main/hopper)
with `-lineinfo` in the same environment. Its `flash_attn_interface.flash_attn_func` must
support `num_splits=1` and return output and log-sum-exp (LSE) when called
with `return_attn_probs=True`.

```bash
python3 examples/flashattention3/workload.py
python3 examples/flashattention3/workload.py --use-profiler
```

From Python, use the same entry point for both modes.

```python
from examples.flashattention3.workload import run_fa3

run_fa3(use_profiler=False)
run_fa3(use_profiler=True)
```

Both commands run BF16 causal grouped-query attention with one sequence of
8,192 tokens, 24 query heads, four KV heads, head size 256 and scale 1/16.
With seed 2026, the workload warms up three times (override with `--warmup`)
and checks the final call. It verifies that Q, K and V are unchanged and
compares every query and head against a chunked FP32 reference. The JSON
reports maximum absolute errors. The limits are 0.03125 for output and
0.0001 for LSE.

## Capture

`--use-profiler` starts the [injector](../extension.py) before importing the
GPU libraries, skips the warmup launches and targets `FlashAttnFwdSm90`.
Use `--kernel` to supply a unique CUDA symbol substring for another build.
Open `fa3_trace_out/trace.pftrace` in [Perfetto UI](https://ui.perfetto.dev).
Choose a fresh `--out-dir` for another run.

### Declared event intervals

The default [marker excerpts](events.cuh) follow the SM90 BF16 D256
forward mainloop with `HasQv=false`. The [occurrence table](occurrences.json) selects 17
static ranges for 11 event names. Inspect these groups on consumer warps.

| Stage | Intervals | Interpretation |
| --- | --- | --- |
| First tile | `first_qk_gemm`, `first_qk_wait`, `first_softmax_pack` | QK through its drain, the drain itself, then masking through probability conversion. |
| Current tile | `qk_gemm`, `qk_wait` | QK through `warpgroup_wait<1>()`. This waits for QK while allowing the newer PV group to remain pending. |
| Previous tile | `rescale`, `pv_gemm`, `pv_wait` | Rescale the output accumulator, then run PV through `warpgroup_wait<0>()`. |
| Online update | `softmax_pack` | Row maximum through probability conversion, including the PV wait and pipeline releases. |
| Last tile | `final_pv_gemm`, `final_pv_wait` | Last PV through its drain. Softmax finalization overlaps this interval. |

In Perfetto, expand one consumer warp and look for two overlapping GEMM
intervals. The kernel visits tiles in descending order. It starts QK for
tile `n`, starts PV for `n + 1`, waits for QK, then starts softmax for
`n` before waiting for PV. AIKET matches each end by name and places
crossing intervals on separate tracks.

Each GEMM measures elapsed time from its setup through the first wait that
guarantees the result is available. It includes work the warp performs in
between. For example, the QK interval includes the check for V readiness
and the start of PV. The waits measure time at the synchronization instruction.
Adding overlapping or nested intervals would double-count time. In the
reviewed build the compiler also interleaves QK instructions with
`rescale`. For the last PV, the second of three compiled regions on the
GEMM line starts after the preceding accumulator rescale and still covers
all five PV matrix instructions.

The [optional marker patch](events.patch) targets
[FlashAttention hopper at a135446](https://github.com/Dao-AILab/flash-attention/tree/a135446e42dc6af8c8e9047d55ec7632dc09dfe9/hopper)
with CUTLASS revision `7127592069c2fe01b041e174ba4345ef9b279671`.
The excerpts retain the [upstream license](LICENSE). The reviewed target
used the D256 launcher below and CUDA 13.0. Other package builds can
produce different line mappings. See the [example guide](../README.md)
for offline verification and alternate selectors. To build the annotated
header, apply the patch relative to `hopper/` in a separate checkout
and add AIKET's `aiket/include` to the compiler include path.

The optional `--auto-ranges` mode budgets 12 static ranges for generic
commit issue and wait measurements. It has no QK or PV labels.

## Optional D256 shared library

To use an existing build of the D256 causal GQA launcher, append
`--library /path/to/fa3-256-stock.so` to either command. This replaces the
Hopper Python package and still requires PyTorch. The shared object must
export this custom host ABI.

```cpp
extern "C" void fa3_launch(
    void* q, void* k, void* v, void* out, float* lse, int* semaphore,
    int sequence_length, int query_heads, int kv_heads, int sm_count,
    cudaStream_t stream);
```

Q, K, V and output are contiguous BF16 tensors in sequence, head, dimension
order. LSE is contiguous FP32 in head, sequence order using natural logs.
The launcher receives one int32 scheduler semaphore, reset before each call.
