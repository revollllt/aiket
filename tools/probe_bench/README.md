# Marginal cost of one probe

Run on an allocated RTX 5090 from the repository root with CUDA 13.1 and AIKET on the Python path. Keep the build and measurements outside the checkout.

```bash
out=$(mktemp -d /tmp/aiket-probes.XXXXXXXX)
nvcc -std=c++17 -O3 -arch=sm_120a -lineinfo -cubin tools/probe_bench/chain.cu -o "$out/chain.cubin"
PYTHONPATH=. python3 tools/probe_bench/run.py "$out/chain.cubin" "$out/long" --iterations 4096 --rounds 60
PYTHONPATH=. python3 tools/probe_bench/run.py "$out/chain.cubin" "$out/short" --iterations 1024 --rounds 40
```

One warp executes a dependent chain of 32 scalar FMAs per iteration. The benchmark locates the chain and counter in the original disassembly and refuses unsupported code generation. It verifies the final output of every lane, probe visit counts and raw and decoded payloads. The eight instrumented variants request four extra registers each to give this small fixture scratch space.

| Variant | What runs inside the loop |
| --- | --- |
| original | Unmodified kernel, timed with CUDA events |
| anchors | No probes inside the loop. Entry and exit headers provide the paired reference. |
| clocks | Two register-only reads per iteration using reg-last, flushed once at exit |
| immediate | One tag-only probe at the ninth FFMA |
| sink | The same observation with a later store. A fallback fails the experiment. |
| uniform | One immediate probe with the uniform loop counter |
| uniform_sink | The same counter, with a proven stable UR and a delayed 64-bit store. A fallback fails the experiment. |
| register | One immediate probe with the FP32 accumulator bits |
| register_sink | The same accumulator immediately before its next FFMA update. Save the original bits at the sample and delay the store. A fallback fails the experiment. |

For each sink variant, inspect `probe_schedule.sunk` for actual writeback placements. For standard stop-mode records, inspect `elect_pc` and `elect_stall`. An optional `prepare_before_pc` and `offset_stall` show where tag and offset preparation moved ahead of the store. These records can schedule the store-read wait and cursor advance separately. Compare their optional `wait_before_pc` and `advance_before_pc` to `writeback_pc` before interpreting measurements. The reported stall fields give minimum spacing.

Each round shuffles the variants and the next round reverses the order. The first eight rounds are warmups. Within each round, subtract the anchors-only warp duration from each instrumented warp duration, then divide by dynamic probes. The clocks variant uses twice the iteration count. The fixed entry/exit difference is amortized. SM cycle deltas and global timer deltas are computed independently. Dynamic frequency changes and timestamp quantization can affect short differences.

The result estimates incremental elapsed time in this specific loop. It includes instruction overlap, writeback and dependency effects. A register-only read with an independent consumer can hide latency. Compare [matched kernel timings](../../GETTING_STARTED.md#measurement-perturbation) before predicting any application impact.

Each output directory must be new. It contains the spliced images, their metadata, raw per-round measurements in `samples.json` and distributions in `summary.json`.

The last measured round also saves `uniform.bin`, `uniform_sink.bin`, `register.bin` and `register_sink.bin` with their respective JSON metadata. Decode them with `StandaloneScan` using grid (1, 1, 1) and block (32, 1, 1). Subtract adjacent clocks to see complete loop visits. The marginal overhead in `summary.json` subtracts the anchors-only control.
