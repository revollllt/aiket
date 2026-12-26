# 9. CLI Reference

Invoke AIKET via `aiket <subcommand>` or `python3 -m aiket <subcommand>`. Use `aiket -V` to print the installed version.

## 9.1. `trace` — Unified Capture Workflow

Resolves sites, splices probes, runs the target command under the CUPTI injector, and writes the capture directory.

```bash
aiket trace --overview --agent -o OUT -- ./workload
aiket trace --kernel auto --pcsamp --pm --agent -o OUT -- ./workload
aiket trace --kernel NAME --pcsamp --pm -o OUT -- ./workload
aiket trace --cubin U.cubin --dry-run -o OUT
aiket trace --sites ROUND1 --range exp=softmax.h:118-119 --probe-schedule packed -o ROUND2 -- ./workload
```

Key flags:

- `--overview`: Zero-patching CUPTI Activity API multi-kernel overview (`overview.json` and `overview_summary.json`).
- `--kernel NAME|auto`: Target kernel symbol (exact/substring in runtime mode), or `auto` to run an overview pass and pick the highest-duration kernel.
- `--cubin U.cubin`: Offline splice mode against an existing CUBIN (omit for runtime interception).
- `--auto [cta|skeleton|async|pcsamp]`: Automatic site discovery mode (default `skeleton` when no markers exist).
- `--max-auto-ranges N`: Range budget for `--auto skeleton` / `pcsamp` (default 8).
- `--pcsamp`, `--pcsamp-period LOG2` (5..31, default 7), `--pcsamp-continuous`: Single-pass PC Sampling pre-pass.
- `--pm`, `--pm-preset {default,minimal,full}`, `--pm-interval-ns NS` (default 1000), `--pm-metrics M1,M2,...`: In-process Periodic PM Sampling.
- `--range`, `--mark`, `--sync`, `--payload`: Explicit site selectors (repeatable).
- `--sites PATH`: Existing `sites.json` or capture directory for Multi-Pass Refinement.
- `--source FILE`, `--marked M.cubin`, `--allow-review`: Marker discovery options.
- `--backend {sass,source}`, `--nvcc-command STR`, `--compile-commands FILE`: Backend selection.
- `--capacity N`, `--overflow-mode {stop,ring}`, `--record-mode {timeline,reg-sum,reg-last}`.
- `--extra-registers auto|N`, `--probe-schedule {immediate,sink,packed}`, `--compact-slab`, `--hw-warpid`, `--native-effects`.
- `--skip-launches N`: Skip capturing/sampling the first `N` target launches.
- `--out-dir` / `-o DIR`, `--cache-dir DIR`, `--dry-run`, `--pftrace`, `--agent`, `--quiet`.

## 9.2. `show` — Summary and Post-Mortem Queries

```bash
aiket show OUT --agent [--rank N] [--top K]
aiket show OUT --stalls [--top 15] [--rank N] [--json]
aiket show OUT --phases [--top N] [--rank N] [--json]
aiket show OUT --tail [--top 10] [--rank N] [--json]
aiket show OUT --pm-window START_US:END_US|tail [--rank N] [--json]
aiket show OUT [--brief] [--work-sites IDS] [--top K]
aiket show OUT --pipeline [--cta X,Y,Z|tail] [--warps 0,4,8] [--window S:E] [--width W] [--rank N]
aiket show OUT --async [--cta X,Y,Z] [--visit K] [--brief] [--rank N]
aiket show OUT --select TOKEN [--peers WARP]
```

## 9.3. `inspect` — Source, SASS, and PC Window Inspector

```bash
aiket inspect OUT_OR_CUBIN [--uncovered] [--kind sfu,fp_math,tma,wgmma,sync,memory,sys_mem,reduce,control,mma,int_addr] [--file SUBSTR] [--gap-lines N] [--top N] [--by-sass] [--json]
aiket inspect OUT_OR_CUBIN --pc 0xSTART-0xEND [--kernel SYM] [--json]
aiket inspect OUT_OR_CUBIN --around 0xPC [--window 20] [--kernel SYM] [--json]
```

## 9.4. `compare` — Differential Analysis

```bash
aiket compare BASELINE CANDIDATE [--label-a A] [--label-b B] [--rank N] [--json]
```

Compares named phases, launch tails, `hw_sol_delta`, and top PC stalls between two capture directories or summary JSON files.

## 9.5. `report`, `export`, and `ui`

- `aiket report OUT -o FILE`: Generates standalone HTML (`report.html`) or pre-decoded viewer bundle (`.aiket.jsonl.gz`). Supports `--title`, `--pass DIR`, `--compare CANDIDATE_DIR`, `--cta X,Y,Z`, `--async` / `--async-plan`, `--task`, `--task-key`, `--task-end`, `--task-names`, `--timings PAIRS.csv`, and `--cubin U.cubin`.
- `aiket export OUT [-o trace.pftrace] [--json FILE] [--ui-json FILE] [--cta X,Y,Z] [--sm N] [--include-events] [--async|--async-plan]`: Exports Perfetto timelines, decoded JSON, or hierarchical UI JSON.
- `aiket ui [TRACE ...] [--port P] [--no-open] [--combine]`: Starts the local loopback timeline viewer with optional multi-pass task reconstruction flags.

## 9.6. Low-Level and Multi-GPU Subcommands

- `aiket splice U.cubin sites.json -o patched.cubin`: Directly splice a plan into a CUBIN (supports `--capacity`, `--overflow-mode`, `--extra-registers`, `--record-mode`, `--probe-schedule`, `--compact-slab`, `--hw-warpid`, `--native-effects`).
- `aiket match U.cubin M.cubin -o sites.json [--kernel SYM]`: Match sentinel markers from `M.cubin` onto unmodified `U.cubin`.
- `aiket profile --cubin patched.cubin --meta patched.json -o OUT [--pm ...] [--skip-launches N] [--agent] -- ./workload`: Run a pre-spliced CUBIN under the CUPTI injector.
- `aiket decode TRACE [META] [--meta FILE] [--launch FILE] [--grid X Y Z] [--cluster X Y Z] [--block X Y Z] [--sm-clock-mhz M] [--pftrace FILE] [--json FILE] [--summary [FILE]] [--cta X,Y,Z] [--sm N] [--include-events]`: Decode raw buffers offline.
- `aiket merge TRACE_DIR ... [-o trace.pftrace] [--summary FILE] [--align auto|none|global_timer]`: Align multiple binary captures onto a single multi-rank timeline.
