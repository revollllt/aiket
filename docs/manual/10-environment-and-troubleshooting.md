# 10. Environment and Troubleshooting

## 10.1. Environment Variables

Most workflows use CLI flags, which populate these injector environment variables automatically. They may also be set directly for advanced scripting or buffer tuning:

| Variable | Mode | Description |
| :--- | :--- | :--- |
| `CUDA_INJECTION64_PATH` | All runtime | Path to compiled `libaiket_inject.so`. |
| `AIKET_OVERVIEW_ONLY` | Overview | Set to `1` for zero-patching CUPTI Activity multi-kernel overview. |
| `AIKET_OVERVIEW_OUT` | Overview | Output path for `overview.json` (rank 0 / single process). |
| `AIKET_PCSAMP_ONLY` | PC Sampling | Set to `1` for uninstrumented PC Sampling pre-pass. |
| `AIKET_PCSAMP_OUT` | PC Sampling | Output path for `pcsamp.json`. |
| `AIKET_PCSAMP_PERIOD` | PC Sampling | Exponent `LOG2` in `5..31` (period = `2^LOG2` cycles, default 7 = 128 cycles). |
| `AIKET_PCSAMP_MAX_LAUNCHES` | PC Sampling | Maximum target launches sampled (default 4). |
| `AIKET_PCSAMP_CONTINUOUS` | PC Sampling | Set to `1` for `CONTINUOUS` mode instead of `KERNEL_SERIALIZED`. |
| `AIKET_PCSAMP_SCRATCH_MB` | PC Sampling | Scratch buffer size in MB (default 32 MB, range 1..1024). |
| `AIKET_PCSAMP_HW_MB` | PC Sampling | Hardware buffer size in MB (default 64 MB, range 1..1024). |
| `AIKET_PM_ENABLE` | PM Sampling | Set to `1` to enable Periodic PM Sampling. |
| `AIKET_PM_INTERVAL_NS` | PM Sampling | Sampling interval in nanoseconds (default 1000). |
| `AIKET_PM_PRESET` | PM Sampling | `default`, `minimal`, `full`, or `custom`. |
| `AIKET_PM_HW_MB` | PM Sampling | Hardware buffer size override in MB for long kernels. |
| `AIKET_SKIP_LAUNCHES` | Runtime | Number of initial target launches to skip before capture/sampling. |
| `AIKET_CACHE_DIR` | Runtime | Override cache directory for `libaiket_inject.so` and auto-spliced CUBINs. |
| `AIKET_INJECT_DEBUG` | Runtime | Set to `1` to log CUPTI callback IDs and initialization details to stderr. |

## 10.2. Safety Refusal Diagnostics

AIKET refuses unsafe transformations explicitly rather than corrupting execution. Common refusals and how to resolve them:

- **Unsupported `LEPC` or indirect jump table**: Some dynamic dispatch kernels prevent sound CFG relocation. The PC Sampling pre-pass (`pcsamp.json`) is preserved when `--pcsamp` was enabled so you can still inspect stalls via `show --stalls` and narrow manually or use NCU.
- **No free uniform register pair / UP saturation**: Automatic compact slab mode (2 UR + 0 UP) handles UP-saturated kernels such as MegaMoE. If even 2 UR are live everywhere, reduce interior site count or switch to `--auto cta` / `--record-mode reg-sum`.
- **Site needs review (`--marked`)**: Ambiguous sentinel match; inspect `sites.json`, adjust the target PC or line, and rerun with `--sites sites.json` (or `--allow-review` after manual inspection).
- **Missing `-lineinfo` in CUBIN**: Source mapping falls back automatically to contiguous SASS semantic blocks (`aiket inspect --by-sass` and hex `--range NAME=0xSTART-0xEND`). Recompile with `-lineinfo` when source-level correlation is desired.
- **Multi-rank launch skew**: Use `--skip-launches 1` so one-time initialization finishes on warmup launches rather than delaying one rank relative to peers.

## 10.3. Buffer Tuning and Overflow Mitigation

- **Trace slab overflow (`overflow_warps > 0`)**: Rather than repeatedly doubling `--capacity`, switch to `--overflow-mode ring` to capture the tail/epilogue inside 8 KB/warp, or switch to `--record-mode reg-sum` for zero-overflow constant-space cycle totals over narrowed loops.
- **PC Sampling `CUPTI_ERROR_OUT_OF_MEMORY` or dropped samples**: Increase `--pcsamp-period` (for example, from 7 to 9 or 10) for multi-millisecond kernels, or raise `AIKET_PCSAMP_SCRATCH_MB` and `AIKET_PCSAMP_HW_MB`.
- **PM Sampling buffer overflow on multi-millisecond kernels**: Raise `--pm-interval-ns` (for example, 2000 or 5000 ns) or set `AIKET_PM_HW_MB`.
- **PyTorch bundled CUPTI version mismatch**: AIKET prepends the toolkit `libcupti.so` to `LD_PRELOAD` automatically. Ensure `CUDA_HOME` or `nvcc` on `PATH` points to the CUDA toolkit installed for your GPU driver.
