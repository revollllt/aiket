**AIKET Technical Handbook / AIKET 技术手册**

**[English Home](README.md)** · **[中文首页](README.zh.md)**

**Part 1: Getting Started & Mental Model**
* 01. [Why In-Kernel Tracing Matters](01-intro.md) ([中文](01-intro.zh.md))
* 02. [Setup & Your First Trace](02-setup-and-first-trace.md) ([中文](02-setup-and-first-trace.zh.md))
* 03. [Choosing Among Tracing Modes](03-tracing-modes.md) ([中文](03-tracing-modes.zh.md))

**Part 2: Frontend — Source to SASS PC**
* 04. [Cubin ELF & Parameter Appending](04-cubin-elf-and-params.md) ([中文](04-cubin-elf-and-params.zh.md))
* 05. [`-lineinfo` & `@OCC` Regions](05-lineinfo-and-occ-regions.md) ([中文](05-lineinfo-and-occ-regions.zh.md))
* 06. [Macros & Loop Payload Inference](06-macro-scan-and-loop-payloads.md) ([中文](06-macro-scan-and-loop-payloads.zh.md))
* 07. [Sentinels & Opcode Fingerprints](07-sentinel-and-fingerprint-match.md) ([中文](07-sentinel-and-fingerprint-match.zh.md))

**Part 3: SASS Static Analysis & Safety**
* 08. [Reading SASS & Wide Operands](08-reading-sass-and-operands.md) ([中文](08-reading-sass-and-operands.zh.md))
* 09. [SASS CFG & `BSSY`/`BSYNC`](09-sass-cfg-and-convergence.md) ([中文](09-sass-cfg-and-convergence.zh.md))
* 10. [Liveness & Fixed-Point Iteration](10-liveness-and-fixed-point.md) ([中文](10-liveness-and-fixed-point.zh.md))
* 11. [OPEX, Scoreboards & WGMMA](11-opex-scoreboard-and-wgmma-hazards.md) ([中文](11-opex-scoreboard-and-wgmma-hazards.zh.md))
* 12. [`USETMAXREG` & Predicate Borrow](12-usetmaxreg-roles-and-predicate-borrow.md) ([中文](12-usetmaxreg-roles-and-predicate-borrow.zh.md))

**Part 4: Binary Splicing & Relocation**
* 13. [Encoding 128-Bit SASS (`emit.py`)](13-encoding-128bit-sass.md) ([中文](13-encoding-128bit-sass.zh.md))
* 14. [Standalone Probes & Ring Buffers](14-standalone-probes-and-ring.md) ([中文](14-standalone-probes-and-ring.zh.md))
* 15. [Relocation: `BRA`, `CALL`, `BRX`](15-binary-relocation-bra-call-brx.md) ([中文](15-binary-relocation-bra-call-brx.zh.md))
* 16. [Official IKET Backend (`U+M->A`)](16-official-iket-backend.md) ([中文](16-official-iket-backend.zh.md))

**Part 5: Injection, Calibration & Visualization**
* 17. [CUPTI Injection & Caching](17-cupti-injection-and-cache.md) ([中文](17-cupti-injection-and-cache.zh.md))
* 18. [JIT, CUDA Graphs & CuTe DSL](18-jit-cuda-graph-and-cute.md) ([中文](18-jit-cuda-graph-and-cute.zh.md))
* 19. [SM Clock Calibration & Wrap](19-sm-clock-calibration-and-wrap.md) ([中文](19-sm-clock-calibration-and-wrap.zh.md))
* 20. [Compact Binary, `.pftrace` & Merge](20-compact-binary-pftrace-and-merge.md) ([中文](20-compact-binary-pftrace-and-merge.zh.md))

**Part 6: Architectures, Traces & Agent Loops**
* 21. [SM90 vs. SM120 & Extending](21-sm90-vs-sm120-and-extending.md) ([中文](21-sm90-vs-sm120-and-extending.zh.md))
* 22. [Reading Production Traces](22-reading-production-traces.md) ([中文](22-reading-production-traces.zh.md))
* 23. [Coding Agent Optimization Loop](23-agent-optimization-loop.md) ([中文](23-agent-optimization-loop.zh.md))

**Appendix**
* 99. [GPU & AIKET Glossary](99-glossary.md) ([中文](99-glossary.zh.md))
