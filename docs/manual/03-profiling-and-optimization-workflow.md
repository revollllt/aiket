# 3. Profiling and Optimization Workflow

Start with a question that changes the next experiment. If the last few CTAs dominate the launch, you need their exit times before you need every instruction in the inner loop. If one consumer repeatedly waits for a buffer, entry and exit records alone will not explain the wait.

![A target program produces a capture directory. The offline queries reuse it. Adding new observations leads back to execution. A side panel identifies a visit within a launch.](figures/fig3-profiling-workflow.svg)

*Figure 3. Solid arrows follow one capture into offline analysis. Dashed arrows mark optional triage and a new launch with additional probes.*

## 3.1. Establish the comparison

Record the input shape, dtype, layout, kernel build, launch geometry, hardware, rank topology and warmup procedure. Check the output against a reference with an error measure appropriate for the computation. Measure the original workload without instrumentation. Repeat runs to learn the variation at the scale of the change you hope to detect.

For a workload with several kernels, rank them before choosing one. The first command below collects only kernel activities. The second runs the workload again with probes in the selected target. Replace `NAME` with a sufficiently specific symbol or substring.

```bash
aiket trace --overview --agent -o inventory -- ./workload
aiket trace --kernel NAME -o initial -- ./workload
aiket show initial --agent
```

If cumulative duration is a useful selection criterion, `--kernel auto` does the overview and follow-up run for you. A short kernel called many times can outrank a long kernel called once. An application with persistent state or side effects must tolerate the additional run. [Figure 10](10-cli-reference.md) counts the invocations for common combinations.

## 3.2. Choose the smallest useful observation

| Question | Request on `aiket trace` | What it adds or costs |
| --- | --- | --- |
| Which CTAs finish late? | `--auto cta` | Entry and exit only, 32 bytes per warp |
| What does this kernel do? | Omit site flags | Looks for readable markers first, then a SASS skeleton |
| Can I force automatic discovery? | `--auto skeleton` | Loop and straight-line spans plus eligible async sites |
| How can I record intervals only? | `--auto ranges` | Paired boundaries for work, issue and wait instructions. An issue interval cannot establish when an async operation completes. |
| Which PCs warrant probes? | `--auto pcsamp` | An extra uninstrumented PC Sampling pass weights automatic placement |
| Do producers get ahead of consumers? | `--auto async` | Spends the automatic site budget on supported async boundaries |
| Which device metrics change near the tail? | Add `--pm` | Periodic device samples during the trace, subject to alignment and counter availability |
| What lies in a gap between probes? | `--sites initial` plus `--range` or `--mark` | A new capture with a combined plan for the same original kernel |
| How often did a hot range run? | Explicit range plus `--record-mode reg-sum` | A cycle sum and count in place of per-visit timestamps |
| Which logical task was assigned? | A verified register payload or `--backend source` | A source expression requires a separate compilation |

For synchronized ranks, a warmup can move initialization and splicing outside the observed launch. Use `--skip-launches 1` only if **each participating process actually launches the target again**. The option cannot guarantee synchronized arrivals. Check the per-rank spans and alignment.

## 3.3. Follow the evidence offline

```bash
aiket show initial --brief
aiket show initial --tail --top 3
aiket show initial --phases --top 5
aiket show initial --pipeline --cta 0,0,0 --warps 0,1
aiket inspect initial --uncovered --top 5
```

The example pipeline selection assumes at least two warps per CTA. Replace it with a CTA and local warps present in the capture. If the timeline shows a long wait, work through the following levels before proposing a cause.

| Level | What to keep fixed or identify |
| --- | --- |
| Workload and launch | Symbol, launch ordinal, grid, block, input and selected warmup |
| Rank and device | Process, rank, device and clock domain. Pin the same rank in an A/B comparison. |
| SM | Placement and clock calibration. Multiple CTAs can share the same SM. |
| CTA | Grid coordinates and work counts. A persistent CTA may run many tasks. |
| Warp | CTA-local index and observed phases. The same index can perform different work on another visit. |
| Event | Site, visit ordinal and original PC. One site can occur repeatedly, even at the same clock value. |

Read `fidelity_status` and `issues` first. A blank part of a pipeline can contain unmarked instructions or intervals too short to hit a display sample. Inspect the actual events or change the window. Use `show --stalls` when PC data exists and `show --pm-window tail` when PM data exists. [Chapter 11](11-cli-examples-and-transcripts.md) shows the outputs.

## 3.4. Refine or test an edit

**If the observation is missing**, use `inspect --uncovered` to choose a boundary, check the SASS and extend the [site plan](06-probe-sites-and-plan-contract.md) in a fresh directory. A PC belongs to one compiled image. After recompilation, resolve the intended region again before comparing it. Extra probes can change timing even when the code under test is identical.

**If the observation is sufficient**, state a prediction. For example, moving the next load earlier should shorten the consumer's exposed wait for comparable work. Change one scheduling decision. Verify the output and time the uninstrumented versions with the same inputs. Alternate order, for example A–B–B–A, to reduce drift. Report latency in µs, throughput in TFLOPS and MFU with the operation count and peak used. Check a second shape when the change might specialize to one case.

Then use `aiket compare initial candidate` on corresponding captures to see whether the predicted interval changed. A shorter wait can coexist with a slower kernel if another stage becomes longer. Keep both observations.

The engineer or agent chooses the hypothesis, the observations and the edit. AIKET resolves the sites, checks the transformation, records what ran and computes the diagnostics. A refusal or missing dependency is evidence about the limits of that observation.

---

[Manual](index.md)  ·  [Previous](02-background.md)  ·  [Next](04-timing-telemetry-and-overhead-model.md)
