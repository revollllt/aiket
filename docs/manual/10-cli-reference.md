# 10. CLI Reference

Run `aiket -h` or `aiket COMMAND --help` for the installed parser. `-V` and `--version` print the package version. From a checkout, `python3 -m aiket` invokes the same [CLI](../../aiket/__main__.py). Uppercase terms below stand for values you supply. Square brackets in a synopsis indicate optional arguments.

## 10.1. `trace`

```text
aiket trace --overview -o OUT -- COMMAND ...
aiket trace --kernel NAME [OPTIONS] -o OUT -- COMMAND ...
aiket trace --cubin U.cubin [--kernel SYMBOL] [OPTIONS] -o OUT -- COMMAND ...
aiket trace --cubin U.cubin [OPTIONS] --dry-run -o PREVIEW
```

Place all profiler flags before `--`. The remaining arguments belong to the workload. Runtime tracing needs a kernel name or `auto`. The offline path needs the original image. Use an exact symbol for a multi-kernel offline image.

![The overview or a named trace with PM runs the program once. Adding a PC prepass makes two runs. Automatic target selection plus PC sampling and tracing makes three.](figures/fig10-program-runs.svg)

*Figure 10. Successful runtime paths with the default PM preset. Each block is one invocation of the command after the separator. Multiple kernel launches may occur within any invocation.*

| Option | Behavior |
| --- | --- |
| `--overview` | Collect uninstrumented Activity and stop. Runtime only. |
| `--kernel NAME` | Match a symbol or substring at runtime. The value `auto` first selects the top cumulative kernel with an overview. |
| `--cubin FILE` | Read the clean image before the target runs. Omit for load-time interception. |
| `--cache-dir DIR` | Choose a local injector build and runtime splice cache location. |
| `--dry-run` | Require an offline image. Resolve and preview without executing the workload. Binary placement normally splices a candidate. Marked matching can return earlier. |
| `--backend sass` or `source` | SASS is the default. Source requires `--cubin` and one `--source FILE`. Use `--nvcc-command CMD` or `--compile-commands FILE` to supply compilation details. |
| `--auto [MODE]` | Force `skeleton` by default. Use `ranges` for paired intervals without point events. Other modes are `cta`, `async` and `pcsamp`. |
| `--max-auto-ranges N` | Range budget for `skeleton`, `ranges` or `pcsamp`, 1–31, default 8. |
| `--pcsamp` | Run the PC prepass before runtime tracing. Implied by `--auto pcsamp`. Incompatible with an offline image. |
| `--pcsamp-period LOG2`, `--pcsamp-continuous` | Request a power-of-two cycle period with exponent 5–31, default 7. Continuous collection is opt-in. |

### Site options

Choose one source of sites. The exception is extending a previous plan with line or PC selectors. See [probe syntax and examples](06-probe-sites-and-plan-contract.md).

| Option | Input |
| --- | --- |
| `--source FILE` | Source markers. Repeat for multiple files on the binary path. |
| `--range SPEC` | Repeatable named range, e.g. `mix=kernel.cu:24-31` or `mix=0x80-0xc0`. A [checked endpoint](06-probe-sites-and-plan-contract.md) such as `24@2/3` selects the second of exactly three regions. |
| `--mark SPEC`, `--sync SPEC` | Repeatable named point or clock anchor, e.g. `step=kernel.cu:40@2` or `step=0x80`. |
| `--payload NAME=EXPR` | Repeatable binding to a GPR, UR, adjacent pair or `mem_addr`. Use a compatible marker or selector. |
| `--marked M.cubin`, `--allow-review` | Match a numbered companion against the offline original. The override accepts matches flagged for review. |
| `--sites PATH` | Load a plan, report or capture directory. Can be extended by `--range`, `--mark` and `--sync`. |

### Recorder options shared with `splice`

| Option | Behavior |
| --- | --- |
| `--capacity N` | Positive timeline slot count per warp. An explicit count disables automatic fitting. [Chapter 7](07-buffering-aggregation-and-registers.md) gives nominal and effective sizes. |
| `--overflow-mode MODE` | `stop` keeps the prefix, `ring` keeps the tail. Default `stop`. |
| `--record-mode MODE` | `timeline` by default. `reg-sum` and `reg-last` require eligible range pairs. |
| `--extra-registers COUNT` | Nonnegative integer or `auto`. Automatic headroom is the CLI default for immediate, sink and register modes. Other timeline schedules default to zero growth. |
| `--native-effects` | Force native life-range decoding. Otherwise unsupported static forms can trigger it. |
| `--hw-warpid` | Also record the SM90 hardware warp ID at entry. |
| `--probe-schedule MODE` | `immediate`, `deferred`, `interleaved`, `sink` or `packed`. Inspect the [emitted schedule](08-binary-patching-and-runtime-injection.md). |
| `--compact-slab` | Force compact cursor addressing for a controlled comparison. |

The source recorder uses stop mode and CUDA payload expressions. Omit SASS-specific allocation, payload, scheduling, register recording and hardware warp options.

### Runtime options shared with `profile`

| Option | Behavior |
| --- | --- |
| `-o DIR`, `--out DIR`, `--out-dir DIR` | Defaults are `aiket_trace_out` for trace and `aiket_profile_out` for profile. |
| `--agent`, `--quiet` | Request the compact response or suppress normal trace tables. For a clean offline JSON response use `show OUT --agent`. |
| `--pftrace` | Also write `trace.pftrace` in the capture directory. Here this is a switch, with no filename argument. |
| `--skip-launches N` | Skip N matching launches before capture or PC sampling, default 0. The workload must issue another match. |
| `--pm` | Enable periodic PM sampling. |
| `--pm-preset NAME` | `minimal`, `default` or `full`. Full can use successive launches. |
| `--pm-interval-ns NS` | Requested period in ns, default 1,000. |
| `--pm-metrics M1,M2,...` | Override the preset with explicit single-pass metrics. |

## 10.2. `show`

```text
aiket show OUT [--brief] [--work-sites IDS] [--top K]
aiket show OUT --agent [--rank N] [--top K]
aiket show OUT --stalls [--rank N] [--top K] [--json]
aiket show OUT --phases [--rank N] [--top K] [--json]
aiket show OUT --tail [--rank N] [--top K] [--json]
aiket show OUT --pm-window START_US:END_US [--rank N] [--json]
aiket show OUT --pipeline [--cta X,Y,Z] [--warps 0,4,8] [--window S:E] [--width W] [--rank N]
aiket show OUT --async [--cta X,Y,Z] [--visit K] [--rank N]
aiket show OUT --select TOKEN [--peers WARP]
```

- Plain `show` accepts a directory, decoded JSON or a raw `.bin` / `.bin.gz` with `--meta FILE` and launch dimensions. Supply `--grid X Y Z`, `--block X Y Z` and, when needed, `--cluster X Y Z`. Use a directory for queries that require the binary or telemetry.
- `--brief` gives compact launch or async CTA information. `--work-sites` takes comma-separated ordinary site IDs for work grouping. Keep these separate from selections, pipelines and individual visits.
- `--agent` is a standalone query. Choose exactly one of `--stalls`, `--phases`, `--tail` and `--pm-window` for a post-mortem query. `--json` applies to those four. `--pm-window tail` selects a terminal window. Numeric PM offsets are in µs relative to the query’s window origin. Check how it was inferred if the summary lacks `window_ns`. See the [window example](11-cli-examples-and-transcripts.md).
- `--top` must be nonnegative. Plain display defaults to five. The dispatcher treats five as the default sentinel for post-mortem tables, mapping it to 15 stalled PCs, all phases or 10 tail CTAs. Use another value for a specific limit.
- Pipeline windows use SM cycles relative to the first CTA range. `--width` defaults to 72 columns. `--cta tail` is supported for the pipeline only. `--warps` sets display order. The terminal samples column midpoints.
- Replace `--async` with `--async-plan FILE` for explicit bindings. `--visit` is zero-based. Use `--brief` for a compact async view without a visit selection. `--select` accepts a selection copied from a report. `--peers` needs the endpoints of a selected interval.

## 10.3. `inspect` and `compare`

```text
aiket inspect TARGET [--kernel SYMBOL] [--file SUBSTR] [--kind LIST] [--uncovered]
                     [--gap-lines N] [--top K] [--by-sass] [--json]
aiket inspect TARGET --pc START-END [--kernel SYMBOL] [--json]
aiket inspect TARGET --around PC [--window N] [--kernel SYMBOL] [--json]
aiket compare A B [--label-a NAME] [--label-b NAME] [--rank N] [--same-kernel] [--json]
```

`TARGET` is a capture directory or CUBIN. Filter by source path, comma-separated [instruction classes](06-probe-sites-and-plan-contract.md) or uncovered regions. The default line gap is 3 and the default maximum is 20 blocks. `--top 0` shows all. `--by-sass` groups instruction regions. `--pc` displays both endpoints of an inspection window. `--around` includes up to 20 instructions on either side by default.

Compare two capture directories or summaries. `--same-kernel` is a user assertion that permits deltas across different symbols. It cannot establish equivalent inputs, code or placement. Review launch differences and phase matches. `--json` prints the comparison to stdout.

## 10.4. `report`, `ui` and `export`

```text
aiket report OUT -o FILE [--title TITLE] [--pass DIR] [--compare DIR]
             [--timings CSV] [--cubin U.cubin] [--cta X,Y,Z] [VIEW OPTIONS]
aiket ui [TRACE ...] [--port PORT] [--no-open] [--combine] [--no-cache] [VIEW OPTIONS]
aiket export OUT [-o FILE] [--json FILE] [--ui-json FILE] [--include-events]
             [--cta X,Y,Z] [--sm N] [--async | --async-plan FILE]
```

- `report` writes standalone HTML or a compressed `.aiket.jsonl.gz` viewer bundle. `--title` sets a display name. Repeat `--pass` for observations of the same kernel and input. Use `--compare` for a separate candidate. `--timings` takes [paired device times](04-timing-telemetry-and-overhead-model.md). `--cubin` can restore the listing for a compatible older capture with recorded identity.
- `ui` accepts capture directories and bundles. It serves the viewer on loopback. Port 0 selects a free port. `--no-open` prints the URL without opening a browser. `--no-cache` forces fresh decoding. `--combine` takes at least two startup directories representing multiple passes.
- Shared view options include `--async` or `--async-plan FILE`, repeatable `--task NAME=0xPC-0xPC` labels for adjacent boundaries and `--task-key MARK` for a payload work ID. `--task-end PC` and `--task-names FILE` require a key. The names file maps decimal work IDs to display names.
- `export` needs a destination. `-o` writes Perfetto (`.pftrace` or `.pftrace.gz`), `--json FILE` writes decoded data and `--ui-json FILE` writes the hierarchy. Add `--include-events` for event rows in ordinary debug JSON. For async tracks use Perfetto or async JSON. Both `report` and `export` accept `--output` for `-o`.

## 10.5. `match`, `splice` and `profile`

```bash
aiket match U.cubin M.cubin -o sites.json
aiket splice U.cubin sites.json -o patched.cubin
aiket profile --cubin patched.cubin --meta patched.json -o capture -- ./workload
```

`match` accepts `--kernel SYMBOL` for disambiguation. Review the plan before splicing. `splice` uses the shared recorder options with a default capacity of 64 and writes the sibling JSON report. Both commands require `-o` or `--output`. `profile` requires the patched CUBIN and its matching report and accepts the shared runtime options.

## 10.6. `decode` and `merge`

```text
aiket decode TRACE [META] [--meta FILE] [--launch FILE] [--grid X Y Z] [--block X Y Z]
             [--cluster X Y Z] [--sm-clock-mhz M] [--pftrace FILE] [--summary [FILE]]
             [--json FILE] [--include-events] [--cta X,Y,Z] [--sm N]
aiket merge DIR ... [-o FILE] [--summary FILE] [--align auto|none|global_timer]
```

For a raw buffer, give the report positionally or via `--meta` and supply launch metadata or grid and block dimensions. `--sm-clock-mhz` sets a single capture's fallback clock. Use `--summary FILE` to save statistics, `--json FILE` for detail and `--pftrace FILE` for Perfetto. CTA and SM filters restrict exported events.

`merge` aligns binary capture directories. Its Perfetto destination accepts `-o`, `--output` or `--pftrace`. `auto` uses host synchronization when available, `none` retains timestamps and `global_timer` subtracts a common GPU origin. A common origin alone cannot synchronize devices. Save merged statistics with `--summary FILE`.

---

[Manual](index.md)  ·  [Previous](09-agent-interface-and-schemas.md)  ·  [Next](11-cli-examples-and-transcripts.md)
