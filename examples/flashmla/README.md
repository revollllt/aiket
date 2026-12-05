# FlashMLA softmax/PV observation

This advanced fixture supplies the source marks, U/M build and complete 22-point
plan for FlashMLA's BF16 Hopper dense split-KV kernel. The loading excerpt adapts
an existing application. Use the [affine example](../affine/README.md) for a
complete standalone first run.

Use [FlashMLA ba89a346](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7),
its CUTLASS submodule `147f5673d0c1c3dcf66f78d677fd647e4a020219`,
[iket-cuda 75d44af](https://github.com/revollllt/iket-cuda/tree/75d44af866b3b7147381ee0e6454bc9efa4aa94e),
CUDA 13.1.115, GCC 14 and official IKET SDK 4.6.2. The public provider header
matches the retained native build exactly.

## Mark and build

Apply only `named.patch` to a clean FlashMLA checkout. The three START/END
ranges carry U32 `block_idx` at both endpoints:

| Event | Source interval |
|---|---|
| `wg0_softmax_bundle` | `wg0_bunch_0` |
| `wg1_softmax_bundle` | `wg1_bunch_0` |
| `wg0_pv_flight` | Local-PV call through its existing `warpgroup_wait<0>()` |

Loop/tail specializations produce 22 static endpoints. Named pairing represents
crossing softmax/PV intervals; both endpoints contain payloads.

Set `FLASHMLA_SOURCE`, `IKET_CUDA_ROOT`, `CUDA_HOME`, `AIKET_ROOT` and
`FLASHMLA_HOST_COMPILER` to the checkouts/toolchain. From this example directory,
run these Bash commands in a Slurm allocation on shared servers:

```bash
git -C "$FLASHMLA_SOURCE" apply "$PWD/named.patch"
mkdir -p artifacts
nvcc_flags=(
  -arch=sm_90a -O3 -std=c++20 -DNDEBUG
  --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math
  -lineinfo --source-in-ptx --threads 1
  --ptxas-options=-v,--register-usage-level=10,--warn-on-spills,--warn-on-local-memory-usage
  -ccbin "$FLASHMLA_HOST_COMPILER"
  -I"$FLASHMLA_SOURCE/csrc"
  -I"$FLASHMLA_SOURCE/csrc/kerutils/include"
  -I"$FLASHMLA_SOURCE/csrc/cutlass/include"
  -I"$FLASHMLA_SOURCE/csrc/cutlass/tools/util/include"
  -I"$FLASHMLA_SOURCE/csrc/kernels/sm90/decode/dense"
  -I"$CUDA_HOME/include/cccl"
  -I"$IKET_CUDA_ROOT/include"
)
"$CUDA_HOME/bin/nvcc" -cubin entry.cu -o artifacts/U.cubin "${nvcc_flags[@]}"
"$CUDA_HOME/bin/nvcc" -cubin entry.cu -o artifacts/M.cubin "${nvcc_flags[@]}" -DIKET_ENABLE
```

Both builds use the same patched source; U disables the marks. Retained U had
7,496 selected slots/240 declared GPRs, and M 7,640/226. The disabled-source
control reproduced original U text exactly. A full-package setup.py build
supplies the host API but does not establish that its body matches these
standalone PCs.

## Generate A

The agent reviews `sites.json` against the actual source and U/M listings. Its
22 mappings include original counter definitions and native affine payload
materializers. PCs/GPRs are inputs for this binary, never optimizer dispatch
rules. Re-resolve them after compiler, provider or source changes.

The plan requests `extra_registers: 2`: A declares 242 GPRs. The retained
register/shared-memory budget permits one CTA/SM before and after the change;
other workloads need their own resource check. Use a release implementing this
field and inspect the emitted report:

```bash
python -m aiket artifacts/U.cubin artifacts/M.cubin sites.json -o artifacts/A.cubin
```

## Load through the existing application

The matched case is causal BF16, B6/Q2/Hq128/Hkv1/QK576/V512, KV4096,
64-token pages and upstream seed 0. The retained grid is 4×1×19 with 256 threads/CTA.
The separate numerical fixture used seed 2026. Reproducing these timing inputs
requires the upstream seed 0 as well as the same shape and launch geometry.

Capture the normal full FlashMLA call from its unmarked package with
`torch.cuda.CUDAGraph(keep_graph=True)`. Replace the unique selected split-kernel
node with M or A, preserving the original arguments, workspace, PDL and combine
nodes. `graph.cpp` only forwards to the public
[graph helper](../../include/aiket/graph.hpp):

```bash
"$FLASHMLA_HOST_COMPILER" -x c++ -std=c++17 -shared -fPIC graph.cpp \
  -I"$AIKET_ROOT/include" -I"$CUDA_HOME/include" \
  -L"$CUDA_HOME/lib64/stubs" -lcuda -lstdc++ -o artifacts/graph.so
```

For the application's actual captured `graph`, bind before instantiation:

```python
import ctypes
import json
from pathlib import Path

plan = json.loads(Path("sites.json").read_text())
bridge = ctypes.CDLL(str(Path("artifacts/graph.so").resolve()))
bridge.aiket_graph_replace.argtypes = [
    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_char_p),
]
bridge.aiket_graph_replace.restype = ctypes.c_int
module = ctypes.c_void_p()
operation = ctypes.c_char_p()
status = bridge.aiket_graph_replace(
    graph.raw_cuda_graph(), plan["kernel"].encode(),
    str(Path("artifacts/A.cubin").resolve()).encode(),
    ctypes.byref(module), ctypes.byref(operation),
)
if status:
    raise RuntimeError(f"CUDA status {status}: {operation.value!r}")
graph.instantiate()
graph.replay()
```

Use M at the same load point for the ordinary IKET control. Retain the graph,
module and captured buffer owners through GPU completion. Follow the
[loading guide](../../GETTING_STARTED.md) for cleanup, fresh captured-output and
split-workspace validation. This excerpt supplies image binding, not a new
FlashMLA input generator, profiler or benchmark runner.

## Collect and interpret

Run that existing launcher through official `run-iket`, with `--log-level debug`,
`--keep`, `--max-ts-cnt-per-warp 64` and `--postprocess perfetto`. The retained
schedule has 9,216 ranges/18,432 endpoints per target. 64 slots reserve 528 bytes
per warp, or 321,024 bytes across 608 launched warps per target; size the context
for the application's actual launch population. Both named endpoints have U32
payloads. Reconstruct tasks from scheduler rows, CTA/warp roles and occurrence;
`block_idx` alone is not globally unique.

The original compiler can interleave converted-P, output scaling and running-L
updates beyond a literal source END. The normal WG0 U envelope crosses PV issue:
`softmax-start < PV-start < softmax-end < PV-end`. These are source-work envelopes,
not calibrated tensor-core busy time. Check actual F(A), fresh output/LSE/workspace
values and complete records before interpreting the trace. This source/build
fixture alone makes no performance claim.
