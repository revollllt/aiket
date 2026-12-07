# SM90 Silicon Calibration & `%warpid` Verification Suite

This standalone calibration tool validates H100 per-SMSP
compute rates, WGMMA throughput vs. completion latency (with generic-to-async
proxy fence and non-uniform numerical verification), SMEM/L2/HBM bandwidth, and
`%warpid` slot distributions, emitting a `MachineSpec` JSON profile for
`aiket show --hw --machine ...` and `aiket export --hw-view --machine ...`.

## 1. Run Calibration on an SM90 Host

```bash
python3 tools/calibrate_sm90/run_calibrate.py \
  --arch sm_90a \
  --raw-out h100_raw.json \
  -o h100_calibrated.json
```

Use the calibrated spec directly with AIKET:

```bash
aiket show trace_out --hw --machine h100_calibrated.json
aiket export trace_out -o trace_hw.pftrace --cta 0,0,0 --hw-view --machine h100_calibrated.json
```

## Known Pitfalls & Calibration Guardrails

The v1 benchmark launched a single warp for throughput. On H100 it reported
1.420 cycles/FFMA and 2.264 cycles/ALU instruction. Taking reciprocals produced
0.7042 and 0.4417 warp-inst/cycle/SMSP and inflated AIKET's service floors by
42.0% and 13.2%. Its latency measurements (4.28 and 4.55 cycles) included a
loop and endpoint overhead. Its 65.83-cycle WGMMA stream average included a
terminal drain. The closing clock's inline PTX never referenced its dependency
operand. Those measurements cannot establish how much bias each effect caused.

On CUDA 13.1, ptxas lowered two-input `add.u32` to `IMAD.IADD` on the FMA
pipe and collapsed 64 steps of the period-three two-register XOR latency chain
to one `LOP3.LUT`. The ALU probes use a three-input sum and a nonlinear
three-input LUT. `verify_sass()` checks their exact `IADD3` and `LOP3.LUT`
counts between the trap-guarded clock reads and catches both failure modes.

The wrapper compiles a single SM90a binary, inspects its ptxas spill report
and cuobjdump SASS, then runs that binary. Schema 2,
`differential_saturated_v2`, warms all three lengths twice at each warp count,
synchronizes the device, then records nine paired samples. Each
`cycles` row contains common SM elapsed cycles for N, 2N and 3N operations;
launch order rotates. The interval spans the earliest warp start to the last
finish. Each warp writes a separate record. Slot modulo four counts are checked
on every measured launch. The JSON includes the final histogram and per-series verification. `differential_summary` reports the paired median at the
highest tested concurrency, normalized to cycles per instruction or SMEM bytes per SM cycle.

- **Compute latency:** one warp and one dependent chain. IADD3 and LOP3 have
  separate probes; the alternating pair supplies the aggregate ALU proxy.
  EX2 negates its input to keep the chain finite.
- **Compute throughput:** eight independent chains, 4/8/16 warps per CTA.
  Divide the paired elapsed-cycle slope by warps/4. Expected H100 bands in
  cycles/warp-inst/SMSP: FFMA 0.95–1.05, ALU 1.90–2.10, EX2 7.60–8.40.
- **Shared memory:** chase shared byte addresses directly; check the terminal
  address. For bandwidth use 8/16 warps and 512 bytes per full-warp LDS.128.
  The custom spec uses sustained bandwidth (accept 108–134.4 B/cycle/SM);
  the built-in preset uses the 128 B/cycle bank ceiling.
- **Tensor Core:** one 128-thread warpgroup, 64/128/192 dense BF16 operations
  with a fixed group cadence and terminal drain. Accept 60.8–67.2 cycles per
  logical MMA. Separate 16/32/48 serialized MMA/commit/wait sequences measure
  observable completion. All three lengths must pass the nonuniform BF16 check.
- **Acceptance:** every configuration must have positive integer clock intervals,
  positive median slopes for both adjacent length pairs, verified outputs and
  valid SMSP participation. At the two highest warp counts (or the sole count),
  every repeat must also have positive slopes, and the two median slopes must
  agree within 5% (or 0.5 cycles for latency if larger). The normalized rates
  at the two highest counts must agree within 3%. Lower counts remain in the
  raw series to show under-saturation. Wrong opcode counts, spills or unexpected
  branches inside the timed body invalidate calibration. Check the timed SASS when a compiler release changes lowering.
  A disassembly of another build cannot validate the measured binary.
- **Output:** compute rates are validated H100 physical ceilings. Latencies are
  measured differential proxies rounded to two decimals. UDP, LSU and TMA
  issue parameters and L2/HBM latencies are inherited. Device-wide L2 and HBM
  bandwidths remain sustained .cg measurements. Verify L2 residency with
  `lts__t_sectors_srcunit_tex_op_read.sum` and `dram__bytes_read.sum` on
  `bench_global_bw_cg`.
- **Offline conversion:** `--from-raw` requires the wrapper's versioned samples
  and SASS evidence. Legacy raw files cannot certify a new spec. Existing
  MachineSpec JSON remains readable. Use distinct paths for raw diagnostics
  and the spec; only a successful conversion replaces the latter.

## H100 SXM5 differential audit

CUDA 13.1, ACD1-63, Slurm job `1031006`. All 42 timed kernels passed SASS
verification with zero spills. Both adjacent length pairs gave identical
latencies on every repeat. Throughput figures below are rounded plateau values.

| Measurement | Unit | v1 | v2 |
| --- | --- | ---: | ---: |
| FFMA dependent latency | cycles | 4.278 | 4.000 |
| Vector ALU dependent latency (v2 IADD3, LOP3.LUT and alternating pair) | cycles/instruction | 4.553 | 4.000 |
| MUFU.EX2 dependent latency | cycles | 17.091 | 17.000 |
| Conflict-free LDS pointer chase | cycles/load | 30.059 | 23.000 |
| Serialized BF16 m64n128k16 MMA/commit/wait 0 | cycles/completion | 143.219 | 108.000 |
| FFMA throughput | cycles/warp-inst/SMSP | 1.420 | 1.000 |
| Vector ALU throughput | cycles/warp-inst/SMSP | 2.264 | ≈2.000 |
| MUFU.EX2 throughput | cycles/warp-inst/SMSP | 8.192 | ≈8.000 |
| Conflict-free SMEM bandwidth | B/cycle/SM | ≈125.6 | ≈128.000 |
| Pipelined BF16 m64n128k16 | cycles/operation | 65.828 | ≈64.00 |

At four warps (one per SMSP), the IADD3 slopes were 2.719 and 2.344
cycles/warp-inst/SMSP. At eight warps they were 1.984 and 1.984, and at
sixteen they were 2.004 and 1.965. A single concurrency point would miss
this distinction between an under-saturated stream and the ALU service rate.
The run measured 7,096.961 GB/s from L2 and 3,178.331 GB/s from HBM with `.cg`
reads. The built-in preset retains its earlier sustained 7,219 and 3,183 GB/s
references. Slurm job `1031132` passed end-to-end calibration with the two-pass warmup,
with zero negative paired differences across all 25 configurations and nine repeats each.

## Independently Verify `%warpid` ↔ Physical SMSP Mapping

An aggregate `.sum` across all SMSPs cannot distinguish which physical SMSP ran
the hotspot warp. Collect **per-instance** SMSP metrics and correlate the active
SMSP instance(s) with the recorded `entry_warpid` and `observed_max_concurrent_ctas`
reported by `./sm90_calibrate --warpid-only`:

```bash
# 1. Inspect the exact SASS special register emitted for PTX %warpid / %smid
#    (on SM90 CUDA 13.1, %warpid compiles to `(SR_VIRTID >> 8) & 0x7F`):
cuobjdump -sass sm90_calibrate | grep -B2 -A12 "probe_warpid_smsp"

# 2. Collect per-SMSP min/max/avg rollup of XU (SFU) instructions across all 528 SMSPs:
ncu --kernel-name probe_warpid_smsp \
    --metrics smsp__inst_executed_pipe_xu.min,smsp__inst_executed_pipe_xu.max,smsp__inst_executed_pipe_xu.avg,smsp__inst_executed_pipe_xu.sum \
    --csv \
    ./sm90_calibrate --warpid-only
```

On H100 (132 SMs = 528 SMSPs), `single_cta_12w` (`W11` hotspot) yields
`min=0, max=4096, avg=1024`, whereas `multi_cta_4w` (4 CTAs/SM, `W0` hotspot)
yields `min=4096, max=4096, avg=4096` — proving hardware rotates concurrent
CTAs' `W0` across all 4 physical SMSPs in agreement with `entry_warpid % 4`.
