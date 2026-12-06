# SM90 Silicon Calibration & `%warpid` Verification Suite

This standalone calibration tool measures real SM90 (Hopper H100/H20) per-SMSP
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

## 2. Verify Emitted SASS and L2 Traffic

Before trusting any calibrated throughput number, inspect the compiled SASS of
`sm90_calibrate` to confirm that `ptxas` did not fold ALU ops or narrow `LDS.128`
loads, and verify that the L2 benchmark is served by L2 sectors (using `.cg`
L1-bypassing loads):

```bash
nvcc -O3 -arch=sm_90a tools/calibrate_sm90/sm90_calibrate.cu -o sm90_calibrate
cuobjdump -sass sm90_calibrate | grep -E "FUNCTION:|FFMA|IADD3|MUFU\.EX2|HGMMA|LDS\.128|LDG\.E\.128"

# Confirm L2 vs HBM read sectors on bench_global_bw_cg:
ncu --kernel-name bench_global_bw_cg \
    --metrics lts__t_sectors_srcunit_tex_op_read.sum,dram__bytes_read.sum \
    ./sm90_calibrate
```

## 3. Independently Verify `%warpid` ↔ Physical SMSP Mapping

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
