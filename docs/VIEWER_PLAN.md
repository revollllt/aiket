# One tree, findings first

The viewer opens on a single tree of the launch. Its first rows say where to
look. A details panel below explains the selected interval. This replaces the
Timeline, SM tree, SM distribution and Phase timing pages.

## Decisions

| Topic | Decision |
| --- | --- |
| User | The engineer who profiles, edits and profiles again all day. Figures for talks and papers are exported, never a second mode of the page. |
| First screen | What to look at first, then what each warp is doing. |
| Layout | One tree on one time axis, with a fixed details panel below. Selecting an interval never scrolls, zooms or resizes the tree. |
| Findings | The top rows of the tree, drawn on the same axis. Ranked by observed time. A finding never promises a saving. |
| On load | Every SM listed and collapsed. A collapsed row stacks the share of warp time of every kind of work. |
| Any kernel | The first screen says what a kernel does without WGMMA, async bindings or names. A check that its code can never answer is not listed. |
| Color | Six kinds of work, the same in every view. Phase names are text. |
| Trust | Every interval is measured, bounded or unknown. Texture shows the grade. |
| Test | Someone who has not seen a capture finds a known problem and its evidence within 60 seconds, without help. |

## Page

```text
┌ trace tabs ─────────────────────────── + Folder  + File  Compare  Passes  ? ┐
│ AIKET  capture name   pass  rank   Trust: caution      Theme  Export figure │
├──────────────────┬──────────────────────────────────────────────────────────┤
│ ▾ Findings       │ 0            100            200 µs                       │
│   1 Late CTA     │                              ▐███                        │
│   2 WGMMA gap    │        ▐█▌                                               │
│ ▾ GPU 0          │ all SMs, one thin line each                              │
│   ▸ SM 0         │ ████████████████████████████████                         │
│   ▾ SM 124       │ ████████████████████████████████                         │
│     ▾ CTA 0,0,0  │                                                          │
│         W4       │ ████▒▒███████░░░▒                                        │
├──────────────────┴──────────────────────────────────────────────────────────┤
│ Clocks  SASS  Dependencies          │  CTA timeline  GPU map  CTAs  Phases  │
│ details of the selected interval                                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

The page fills the window and does not scroll. The tree and the details panel
scroll inside themselves, with a draggable divider between them. All ranks and
Compare remain separate views. The trust chip opens the capture notes.

## Data contract

The exporter adds these fields to each launch in `capture-data`. They are
additive. A reader that does not find one says so and never guesses a value.

`findings` answers "where should I look first?".

```json
{"version": 1,
 "items": [{"kind": "late_cta", "title": "Late CTA",
            "detail": "What was measured.", "check": "What to look at next.",
            "observed_ns": 7456, "observed_cycles": null, "typical_ns": 0,
            "excess_ns": 7456, "exit_lag_ns": null,
            "range": [216000, 223456], "sm": 128, "cta": [0, 0, 0], "warps": [4],
            "event": [4, 120, 121], "grade": "measured", "reason": null}],
 "largest": [{"kind": "largest", "title": "EX2 A", "detail": "…", "check": "…",
              "share": 0.407, "count": 50640, "mean_ns": 164, "mean_cycles": 326,
              "observed_ns": 168, "observed_cycles": 331, "range": [307, 475],
              "sm": 109, "cta": [131, 0, 0], "warps": [5], "event": [5, 0, 1],
              "grade": "measured", "reason": null}],
 "incomplete": null,
 "skipped": [{"kind": "compute_gap", "title": "WGMMA gap", "checked": false,
              "reason": "…"}]}
```

`kind` is `late_cta`, `compute_gap`, `long_wait` or `uneven_sm`. `observed_ns`
is the recorded duration. `observed_cycles` is the same duration in SM cycles for
an interval between two probes, and null for a duration read from the global
timer. The cycles are the measurement. Their ns use the average clock rate
between the nearest timer readings and can be off by the change of that rate.
In one H100 launch it was 15%. `typical_ns` is the median of comparable
observations in this launch, and `excess_ns` is their difference. Items are
sorted by `excess_ns`, so a wait that every CTA performs by design does not
outrank an unusual one. `range` is in launch-relative ns. `event` is
`[warp, start order, end order]` in the event array of the CTA, or null.
`exit_lag_ns` says how much later than the median CTA the CTA of a wait or gap
exits. A value near zero means that the CTA still finished with the others.
`skipped` lists every kind without an item. `checked` is true when the launch
was compared and nothing stood out, and false when the capture cannot answer.
`reason` counts the waits and probe pairs that could not be compared. A kind is
missing from both lists when the recorded code proves that no capture can show
it: `compute_gap` without an asynchronous MMA, and `long_wait` without a blocking
wait or a load that a loop could poll.

A comparison with the median finds nothing when every CTA is equally slow.
`largest` therefore gives the three pairs of adjacent probes with the most warp
time. `share` is their part of the lifetimes of all completely recorded warps, and
`observed_ns` to `event` describe the longest interval. No other probe lies
between the two, so nested ranges do not count twice. The viewer ranks these rows
when `items` is empty, and names them in one line otherwise. `incomplete` says how
many warps filled their buffer, or is null.

`blocks[].mix` is `[first slice, text]`, and `mix_ns` is the length of a slice in ns.
The text holds six characters per slice, one for each kind of work in the order of
`WORK_KINDS`. A character from `A` to `Z`, `a` to `z`, `0` to `9`, `+` and `-`
stands for 0 to 63, and 63 means that all warps did this work for the whole slice.
Time without a recorded interval belongs to no kind. `mix` is null for a CTA
without an exit. A launch has up to 1,024 slices, and fewer when many CTAs run at
once. The summary has no evidence grades. Expand a CTA to see them. A confirmed
WGMMA window is drawn as compute over the mix, because the MMA runs even while its
warps wait. See `views/work_mix.py`.

`long_wait` compares the intervals whose `work_kind` is `wait`, and the moves
that hold both a wait and a TMA. Colors and findings share this rule, which is
`Work.only_waits` in `analysis/work_kind.py`. The grade of an item is the weaker
of its own and that of the interval that it names.

`site_trust` maps a site ID to `[[grade, reason], [grade, reason]]`. The first
pair applies when the site opens an interval and the second when it closes
one. An interval takes the weaker of its two grades. A probe that may share a
scoreboard with the original code is bounded, and so is a later interval that
may have lost that wait. See `analysis/trust.py`.

`tasks[pair].work_kind` and `phase_kinds[name]` hold one of `compute`, `move`,
`wait`, `control`, `other` or `unknown`. They come from the SASS between the
two probes and the resolved async actions. Names and labels never decide them.
One test of a barrier phase is not a wait. A deferred CTA barrier belongs to the
interval in which the code can no longer pass it.

## Shared browser functions

Every view uses the same functions from `views/style.html`.

| Function | Returns |
| --- | --- |
| `workKind(taskOrPhaseName, launch)` | One of the six kinds |
| `intervalGrade(row, startOrder, endOrder, launch)` | `{grade, reason}`. `grade` is null for a file without `site_trust` |
| `shareText(share)` | A share as a percentage |
| `barStyle(kind, grade)` | The style passed to `drawSemanticBar`. Color depends on the kind alone and texture on the grade alone |
| `drawSemanticBar(ctx, x, y, w, h, style, label)` | Draws one interval |

The tree and the details panel call each other through a small surface.

| Function | Owner | Effect |
| --- | --- | --- |
| `openOccurrence(block, warp, start, end, region)` | `tasks.html` | Select a recorded interval and fill the details panel. The tree keeps its scroll position and time window |
| `showDetails(tab)` | `report.html` | Show a details tab: `clocks`, `sass`, `deps`, `cta`, `map`, `ctas` or `phases` |
| `showFinding(item)` | `report.html` | Explain a finding in the details panel and select its event when it has one |
| `treeView.reveal(block, {warp, range})` | `hierarchy.html` | Expand and scroll to a track. `range` also zooms to it. Used for explicit navigation only |
| `exportFigure()` | `figure.html` | Open the figure dialog for the current selection |
