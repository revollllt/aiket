# Profile declared CUDA events

Each example runs a numerical test by default. Add `--use-profiler` to
export the checked launch. In Python set `use_profiler=True` on the same
call. Pass a fresh `--out-dir` for another capture. Open `trace.pftrace`
in [Perfetto UI](https://ui.perfetto.dev) and expand one SM and warp.

| Workload | Event declarations | Launcher and prerequisites |
| --- | --- | --- |
| [MLA decode](mla_decode/README.md) | [Kernel source](mla_decode/mla_decode.cu) | [run_mla](mla_decode/run.py) takes the compiled cubin. |
| [FlashAttention-3](flashattention3/README.md) | [Hopper forward](flashattention3/events.cuh) | [run_fa3](flashattention3/workload.py) uses the Hopper package or a D256 library. |
| [Llama 3.2 1B](llama1b/README.md) | [Low-latency decode](llama1b/events.cuh) | [run_decode](llama1b/workload.py) takes weights and a Megakernels extension. |

## Declare a range

Use a scoped enum and two boundaries in the CUDA source. One static pair can
record many visits. The optional payload on the start identifies the iteration.

```cpp
enum class Event { qk_scores, softmax_weights, pv_reduce, normalize_output };
AIKET_BEGIN(Event::qk_scores, kv);
// Read the page, compute the scores and publish them to shared memory.
AIKET_END(Event::qk_scores);
```

Choose boundaries that answer a question about the algorithm. A single
issue or commit only tells you when work was submitted. For asynchronous
work, end at the first wait that guarantees the matching result is ready.
A separate wait range can show how long the warp spent at that boundary.
The elapsed operation includes intervening work and the wait. Never add
their durations together.

- [MLA](mla_decode/README.md) follows one KV iteration through scores,
  exponential weights and the weighted V reduction.
- [FA3](flashattention3/README.md) starts PV while QK is outstanding.
  Expand the additional `ranges` track under the same warp to see both.
- [Llama](llama1b/README.md) distinguishes completion of a QKV store from
  release of the shared buffer used for logits. The RoPE request and its
  consumer execute on different warps, so they cannot form one warp range.

The clean build strips these macros. The [MLA wrapper](mla_decode/wrapper.py)
owns the CUDA launch and profiler buffer. For an external library the
[adapter](extension.py) starts the CUPTI injector before importing the
library and skips warmups. Both paths decode recorded start and end clocks
per warp. A successful example capture contains two records per range,
positive durations and no instant events. Benchmark with profiling off.

## Work with inlined library code

Use a matching `-lineinfo` build. FA3 and Llama ship small marked excerpts
in `events.cuh`. These are inputs to the [example reader](events.py).
They are not standalone translation units. Each `#line` locates the next
statement in the upstream file. The corresponding `events.patch` shows
the same markers in the full upstream sources and preserves line numbers.
No patch or source-tree edit is needed to run the examples on a matching
binary.

The compiler may expand one marked statement in several template instances,
or move parts of it across a wait. The companion `occurrences.json` records
which compiled regions to use for each pair. For example, FA3's
`qk_gemm` selects `1/6-1/2` and `4/6-2/2`. The two loop bodies start at
the first and fourth regions of the GEMM line. Each ends immediately
after its corresponding `warpgroup_wait<1>()` on a later line. AIKET
resolves the PCs from the loaded image.

To check placement offline on a single-kernel cubin, run this from the
repository root with the CUDA toolkit on PATH. For Llama, import
`examples.llama1b.workload` instead and use its cubin.

```python
import subprocess
import sys
from examples.flashattention3.workload import DEFAULT_PROFILE as profile

subprocess.run([
    sys.executable, "-m", "aiket", "trace", "--cubin", "fa3.cubin",
    "--dry-run", "--capacity", str(profile.capacity), "-o", "inspect_fa3",
    *profile.site_arguments(),
], check=True)
```

Inspect `sites.json` and `patched.json` for source locations, resolved
instructions, actual static ranges and register use. Verify the build
identity and region semantics when changing compilers or headers. If the
line, candidate count or control flow no longer matches, review the
markers and occurrence choices for that build. There is no automatic
fallback. See [checked ranges](../docs/manual/06-probe-sites-and-plan-contract.md).

For other builds choose one of these options on the external launchers.

- Pass `--source FILE` for your own full marked source. Repeat it for
  multiple files. This uses standard source resolution, without the
  bundled occurrence selections.
- Pass `--sites FILE` for a reviewed range plan for that binary.
- Pass `--auto-ranges` to discover generic assembly intervals. In Python
  pass `profile=dataclasses.replace(DEFAULT_PROFILE, events=None)`.
