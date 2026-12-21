# Contributing to AIKET

Read the [engineering rules](AGENTS.md) before making changes. For changes to
SASS encodings, register use or the launch ABI, consult the [ISA notes](docs/isa_notes/).
Include the affected architecture and the evidence for the change in your pull request.

Use the [AIKET glossary](docs/wiki/99-glossary.md) ([中文](docs/wiki/99-glossary.zh.md))
when naming metrics or describing results. Prefer established CUDA, PTX and
profiling terminology. For a new measurement, describe what it counts and
keep the English and Chinese entries consistent.

Run a single rule from the repository root while iterating. For example, this
checks that offline and runtime instrumentation emit the same instructions.

```sh
python3 -m unittest tests.placement.test_site_plan.SitePlanTests.test_probe_schedule_matches_offline_and_runtime_splice
```

Tests follow the [execution path](docs/ARCHITECTURE.md#following-one-observation).
Use [fixtures](tests/fixtures/) for binary packing, small ELF images and SASS
listings. Keep the input, call and expected PCs, registers or cycles together.
Add a separate case when a different failure would otherwise go undetected.
For example, verify both raw and adjusted end payloads. A range retains the
start payload even if the end is wrong.

### Updating scripts that import internals

Keep using `aiket.load_trace`, `aiket.optimize_standalone` and
`aiket.standalone.splice_standalone_sm_clock` for complete operations.
Older experiments that import individual helpers can use these locations.

| Previous import | Current location |
| --- | --- |
| `aiket.standalone._build_record_words` and the other probe builders | [`aiket.instrumentation.probes`](aiket/instrumentation/probes.py), e.g. `build_record_words` |
| `aiket.standalone._unbarriered_async_reads` and `_unbarriered_async_writes` | [`aiket.hazards`](aiket/hazards.py), `unbarriered_async_reads` and `unbarriered_async_writes` |
| `aiket.standalone._non_fallthrough_targets`, `_pick_free_scoreboard`, `_usable_gpr_cap` | [`aiket.instrumentation.scratch`](aiket/instrumentation/scratch.py), with the leading underscore removed |
| `aiket.diagnostics.build_pipeline_view` | [`aiket.views.pipeline.build_pipeline_view`](aiket/views/pipeline.py) |

### Verification

Run the CPU suite after moving test modules or changing shared behavior.

```sh
python3 -m unittest discover -s tests -v
```

To verify a release wheel, start from a clean checkout and run:

```sh
python -m pip install build twine
python -m build
python -m twine check dist/*
wheel_env=$(mktemp -d)
python -m venv "$wheel_env"
"$wheel_env/bin/python" -m pip install --no-deps dist/*.whl
(cd "$wheel_env" && bin/aiket --help && bin/aiket --version)
```

Also verify that the installed wheel includes the package resources
(`runtime/aiket_inject.cpp`, `include/aiket_markers.cuh`,
`include/aiket_source.cuh`, `report.html`, `runtime/kernel_identity.h`,
`runtime/sha256.h` and `py.typed`).
Report any GPU collection or timing measurements separately from the CPU and
packaging checks.
