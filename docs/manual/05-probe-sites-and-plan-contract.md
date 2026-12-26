# 5. Probe Sites and Plan Contract

## 5.1. Automatic and PC-Sampling-Guided Selection

When no explicit site flags are supplied, `aiket trace` first checks for discoverable AIKET markers in the kernel or source files. If none are found, it falls back to automatic SASS discovery (`--auto skeleton`).

- `--auto cta`: Inserts zero interior probes and records only INIT and EXIT warp headers (entry/exit SM cycle and global timer). Use this for minimal-perturbation Launch Balance and Tail Latency checks.
- `--auto skeleton`: Uses the SASS CFG to identify up to `--max-auto-ranges` (default 8) non-overlapping loops and straight-line blocks by exclusive work while prioritizing SM90 async boundaries (WGMMA commit/wait and verified TMA `mbarrier` retry loops). Loop prefixes use `loop1_`, `loop2_`, and so on to avoid confusion with GPU L1/L2 caches.
- `--auto async`: Reserves the full site budget for asynchronous TMA and WGMMA boundaries.
- `--auto pcsamp` (or `--pcsamp`): Runs a single uninstrumented CUPTI PC Sampling pre-pass first, then weights automatic site selection by real hardware stall counts—ensuring hot out-of-line retry loops and barriers are not missed.

Implicit skeleton placement is allowed to drop individual conflicting probes before launch if register or safety constraints block them, while preserving the remaining valid sites and recording every omission in `patched.json`.

## 5.2. Explicit Selectors and Multi-Pass Refinement

For Selective / Targeted Instrumentation, `aiket inspect` maps source lines (or contiguous SASS semantic blocks automatically when a binary lacks `-lineinfo`) to 11 hardware instruction buckets: `wgmma`, `mma`, `tma`, `sfu`, `fp_math`, `reduce`, `sys_mem`, `memory`, `sync`, `control`, and `int_addr`. Each block reports instruction count, unrolled/inlined copy count (`hot_copies`), PC stall share, current site coverage, and a ready-to-paste flag:

- `--range NAME=[FILE:]START[@OCC]-END[@OCC]` — Measure elapsed time across a source line span.
- `--range NAME=0xSTART-0xEND` — Half-open hex PC range (`[start_pc, end_pc)`).
- `--mark NAME=[FILE:]LINE[@OCC][@addr|@reg=EXPR]` — Point marker at a line (optional payload).
- `--mark NAME=0xPC[@addr|@reg=EXPR]` — Point marker at an exact PC (optional payload).
- `--sync NAME=[FILE:]LINE[@OCC]` or `NAME=0xPC` — Mid-kernel synchronization anchor.
- `--payload NAME=R<n>[±A]` (or `R<e>:R<o>`, `UR<n>`, `UR<e>:UR<o>`, `mem_addr`) — Explicit 32-bit or 64-bit register/address payload override.

Every `aiket trace` capture emits a reusable `OUT/sites.json`. To perform **Multi-Pass Refinement** without recompiling the kernel, pass `--sites ROUND1` (accepts either the capture directory or the `sites.json` path) together with additional `--range`, `--mark`, or `--sync` flags. AIKET deduplicates matching boundaries, retains existing site IDs so `async_bindings` remain intact, rejects conflicting payload bindings explicitly, inherits `auto_*` capacity (>= 1019) unless `--capacity` is explicitly passed, and re-runs full safety proofs over the merged plan.

## 5.3. Source Markers and Marked-Image Matching

For kernels you own and compile yourself, AIKET provides header macros:

- `AIKET_START("phase", iter)` / `AIKET_END("phase")` — Named interval markers.
- `AIKET_POINT("label")` — Single point marker.

Two backends consume these markers:

- **Default `--backend sass`**: Preserves the unmodified production CUBIN, discovers marker locations via `-lineinfo` or a companion sentinel image (`--marked M.cubin` compiled with `-DAIKET_ENABLE=1 -lineinfo`), and skips compiler-hoisted setup along straight-line paths inside one loop. With `--marked`, review any flagged `needs_review` sites in `sites.json` or pass `--allow-review`.
- **Opt-in `--backend source`**: Builds a temporary copy of a single CUDA source file (`--nvcc-command` or `--compile-commands`) to evaluate arbitrary 32-bit C++ payload expressions. Because recompilation changes instruction scheduling and register allocation, source-backend captures carry `backend: source_sm_clock` and must be treated as a separate experimental schedule.

## 5.4. The `sites.json` Contract

`sites.json` is the single contract between every frontend (`--auto`, `--source`, `--marked`, `--range`/`--mark`/`--sync`, or hand-authored plans) and the splicer.

| Top-level Field | Type | Description |
| :--- | :--- | :--- |
| `kernel` | string | Full target kernel symbol name. |
| `resolution_mode` | string | Provenance such as `auto_skeleton`, `auto_pcsamp`, `auto_skeleton_incremental`, `line_ranges`, or `marked_match`. |
| `sites` | array | Ordered list of site objects containing `site_id`, `name`, `phase` (`start`, `end`, `push`, `pop`, `mark`, `sync`), `original_pc`, optional `payload_register` / `payload_mode`, and optional resolution metadata. |
| `warnings` | array | Static audit warnings (for example, snapped lines, omitted candidate sites, or out-of-range barrier lines). |
| `matching_summary` | object | Present when produced by `aiket match` / `--marked`; counts matched, ambiguous, and `needs_review` sites. |

Duplicate boundaries with distinct logical meanings (such as `phase_a end` and `phase_b start` sharing a PC) are preserved independently during plan merging. Conflicting payloads on the same site fail closed with an explicit error.
