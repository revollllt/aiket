**AIKET Technical Handbook / AIKET 技术手册**

**[English Home](README.md)** · **[中文首页](README.zh.md)**

**Part 1: Getting Started & Mental Model**
* 01. [Why In-Kernel Tracing Matters](01-intro.md) ([中文](01-intro.zh.md))
* 02. [Setup & Your First Trace](02-setup-and-first-trace.md) ([中文](02-setup-and-first-trace.zh.md))
* 03. [Choosing Among Tracing Modes](03-tracing-modes.md) ([中文](03-tracing-modes.zh.md))

**Part 2: Frontend — Source to SASS PC**
* 04. [Cubin ELF & `-lineinfo` Parsing](04-cubin-and-lineinfo.md) ([中文](04-cubin-and-lineinfo.zh.md))
* 05. [Line Mapping, Loops & Sentinels](05-line-mapping-and-payloads.md) ([中文](05-line-mapping-and-payloads.zh.md))

**Part 3: Static Analysis & Zero-GPR Splicing**
* 06. [SASS Semantics, CFG & Liveness](06-sass-cfg-and-liveness.md) ([中文](06-sass-cfg-and-liveness.zh.md))
* 07. [Hazards, Warp Roles & Zero GPR](07-hazards-roles-and-zero-gpr.md) ([中文](07-hazards-roles-and-zero-gpr.zh.md))
* 08. [Standalone SM-Clock Splicing](08-standalone-splicing.md) ([中文](08-standalone-splicing.zh.md))
* 09. [Official IKET Backend (`U + M -> A`)](09-official-iket-backend.md) ([中文](09-official-iket-backend.zh.md))

**Part 4: Injection, Calibration & Visualization**
* 10. [CUPTI Injection & Caching](10-cupti-injection-and-cache.md) ([中文](10-cupti-injection-and-cache.zh.md))
* 11. [Clock Calibration & `.pftrace`](11-clock-calibration-and-pftrace.md) ([中文](11-clock-calibration-and-pftrace.zh.md))

**Part 5: Architectures, Traces & Agent Loops**
* 12. [SM90 vs. SM120 & Extending](12-sm90-vs-sm120-and-extending.md) ([中文](12-sm90-vs-sm120-and-extending.zh.md))
* 13. [Reading Production Traces](13-reading-production-traces.md) ([中文](13-reading-production-traces.zh.md))
* 14. [Coding Agent Optimization Loop](14-agent-optimization-loop.md) ([中文](14-agent-optimization-loop.zh.md))

**Appendix**
* 99. [GPU & AIKET Glossary](99-glossary.md) ([中文](99-glossary.zh.md))
