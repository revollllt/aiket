# Changelog

All notable changes to AIKET are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.0.1]

Initial open-source release of AIKET under the Apache-2.0 license.

### Added

- **Standalone SM-clock binary splicer (SM90 / SM120)**: zero-extra-GPR (`+0` GPR)
  probe splicing on clean `U.cubin` with static CFG/liveness/scoreboard/WGMMA
  hazard analysis, Hopper `USETMAXREG` role tracking, predicate borrowing,
  `--overflow-mode ring`, mid-kernel `SYNC` anchors, internal `CALL.REL.NOINC`
  sub-function relocation, and `BRX` `.nv.constant2` jump-table relocation.
- **Three tracing frontends**: zero-edit `-lineinfo` line ranges (`--range` /
  `--mark` / `--sync`), zero-compiler-intrusion CUDA macros
  ([aiket_markers.cuh](aiket/include/aiket_markers.cuh)), and a drop-in
  `iket-cuda` macro compatibility shim
  ([aiket_iket_compat.cuh](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/include/aiket_iket_compat.cuh)) with dual-build
  sentinel matching and a `needs_review` safety gate (`--allow-review`).
- **Centralized ISA layer (`aiket.isa`)**: `ArchSpec` facts, decoders, and probe
  encoders for NVIDIA SM90 (Hopper) and SM120 (Blackwell, including `UR63–UR254`
  explicit payloads while keeping scratch registers in `UR0–UR62`).
- **Zero-trampoline CUPTI injector & cache**: transparent `cuLaunchKernel`
  interception ([aiket_inject.cpp](aiket/runtime/aiket_inject.cpp)), SHA-256
  input-digest cache invalidation, CUDA Graph helper
  ([graph.hpp](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/include/aiket/graph.hpp)), and CuTe DSL host JIT binding
  ([aiket/cute.py](https://github.com/revollllt/aiket/blob/archive/official-iket-compat/aiket/cute.py)).
- **Compact binary capture & streaming `.pftrace`**: lossless `trace.bin` +
  compact `summary.json`, instant `aiket show`, selective `aiket.load_trace()`,
  zero-dependency binary Perfetto protobuf export (`aiket export -o trace.pftrace[.gz]`),
  and direct binary multi-rank alignment (`aiket merge`).
- **Official IKET optimization backend (`U + M -> A`)**: transplants official
  IKET recording points onto clean `U.cubin` while preserving official metadata,
  record formats, and collector compatibility.
- **Bilingual Technical Handbook & packaging**: 14-chapter English + Chinese
  handbook ([docs/wiki/README.md](docs/wiki/README.md),
  [docs/wiki/README.zh.md](docs/wiki/README.zh.md)), SM90/SM120 ISA notes,
  runnable examples, `aiket` CLI entry point, and wheel packaging.
