# Llama 3.2 1B single-token decode

[workload.py](workload.py) compares the low-latency CUDA interpreter from
[Megakernels](https://github.com/HazyResearch/Megakernels) with its PyVM
reference. Select a 132-SM H100 as CUDA device 0. Use Python 3.12 or newer,
CUDA-enabled PyTorch, the CUDA toolkit and a local BF16 Llama-3.2-1B or Llama-3.2-1B-Instruct
checkpoint with `config.json` and safetensors weights.

From the AIKET root, point to a Megakernels checkout and your model snapshot.
Build the extension with the same Python interpreter and development headers
you use to run the example.

```bash
export MEGAKERNELS_ROOT=/path/to/Megakernels
export THUNDERKITTENS_ROOT="$MEGAKERNELS_ROOT/ThunderKittens"
export PYTHON_VERSION=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
MK_DIR="$MEGAKERNELS_ROOT/demos/low-latency-llama"
MODEL_DIR=/path/to/Llama-3.2-1B

git -C "$MEGAKERNELS_ROOT" submodule update --init --recursive
python3 -m pip install -e "$MEGAKERNELS_ROOT"
make -C "$MK_DIR" GPU=H100

python3 examples/llama1b/workload.py --model-dir "$MODEL_DIR" --mk-dir "$MK_DIR"
python3 examples/llama1b/workload.py --model-dir "$MODEL_DIR" --mk-dir "$MK_DIR" --use-profiler
```

The Python entry point also accepts `use_profiler`.

```python
from pathlib import Path
from examples.llama1b.workload import run_decode

weights = Path("/path/to/Llama-3.2-1B")
extension = Path("/path/to/Megakernels/demos/low-latency-llama")
run_decode(weights, extension, use_profiler=False)
run_decode(weights, extension, use_profiler=True)
```

Both commands load the 16-layer model and test one decode position using
seeded hidden states and KV cache data. Defaults are `--position 19 --seed 0
--warmup 1`. PyVM and the compiled `mk_llama` extension share the weights and
schedule. The final call checks hidden states, logits and the K/V entries
appended at that position. Each tensor must have cosine similarity at least
0.999, mean absolute error at most 0.035 and maximum absolute error at most
0.20. The PyVM top token must appear among the five highest CUDA logits.
Every call also checks that all other KV positions are unchanged. The
launcher checks the actual parameter dtypes and the loaded extension path.

## Capture

`--use-profiler` runs the [injector](../extension.py), skips the warmup
launches and targets the CUDA symbol substring `megakernel2mk`. Override
`--kernel` if your build uses another symbol. Open
`llama1b_trace_out/trace.pftrace` in [Perfetto UI](https://ui.perfetto.dev).
Use a fresh `--out-dir` on subsequent runs.

### Declared event intervals

The default [marker excerpts](events.cuh) and [occurrence table](occurrences.json)
select 16 static ranges for six event names in the low-latency decoder.

| Event | Measured source scope |
| --- | --- |
| `RmsInputPrep` | Consumer checks input dependencies, stages activations in shared memory and waits for the RMS scale. Ends before normalization. |
| `MatvecTile` | Consumer selects a weight page, waits for weights and an output slot, computes a partial matvec and signals output arrival. |
| `StoreTile` | Storer waits for partial results, processes the tile and advances the output stage. |
| `QkvStore` | Storer selects the Q, K or V destination, performs the TMA store, waits for completion, publishes the barrier update and rejoins the warp. |
| `QkvStoreWait` | Time in the full TMA store wait before the QKV barrier update. |
| `LogitsSourceRelease` | From the logits store through the TMA read wait and warp synchronization. Shared memory can now be reused. Global visibility can come later. |

Read the storer track from the outside in. A QKV `StoreTile` contains
`QkvStore`, which includes `QkvStoreWait`. An LM head `StoreTile` contains
`LogitsSourceRelease`. Adding the nested durations would count the same
time twice. RoPE tables are requested by the loader and consumed by a
different warp, so this per-warp view omits the transfer interval.

`MatvecTile` and `StoreTile` each have five compiled copies.
`RmsInputPrep` has three. The other three events each have one.
A repeated phase name identifies work at that source scope. It cannot
identify a model layer or opcode on its own.

The [optional marker patch](events.patch) applies at the root of
[Megakernels at 7309cec](https://github.com/HazyResearch/Megakernels/tree/7309cec801537b61fea3b50d7dfe454a6cde578e).
The excerpts retain the [upstream license](LICENSE). The reviewed build
used CUDA 13.1 and `-lineinfo`. To compile the annotated sources in a
separate checkout, add AIKET's `aiket/include` to the compiler include path.
See the [example guide](../README.md) for offline verification and
alternate selectors. The optional `--auto-ranges` mode budgets eight
generic ranges.

## Optional task-level plan

Use `--sites` with a separately reviewed plan to measure whole tasks.

When several task bodies share an exit, the site plan can use a stack of
ranges. First verify the branch targets and the common return path in the
exact build. Then use these boundaries on each consumer warp.

1. Push `ConsumerDispatch` at the instruction that reads the opcode.
2. At each real task entry, pop the dispatch interval and push the task
   name at the same PC, in that order.
3. Pop at the common return after reconvergence. Padding bypasses the task
   entry, so this pop closes only the dispatch for that slot.

Compare task intervals in order with the non-padding instructions in the upstream queue.
Use the hardware SM ID for a build whose worker ID comes from `%smid`.
CTA indices need not match the schedule.

For the storer, bracket the opcode read through the common return.
For the loader, start `LoaderAdvance` with the current instruction index as
payload before the increment in `next_instruction()`. End it after issuing
the instruction-finished signal. For each worker, compare successive
changes of index against all queue slots in order, including zero and
padding. Retain every observation in the trace and report the number of
visits per index separately. A probe counts dynamic visits. Even at
a synchronized source boundary, its hit count alone cannot identify how
many different slots the loader processed. Inspect the resolved site and
payload for your build. The advance interval covers queue bookkeeping.
It does not measure completion of asynchronous transfers.
