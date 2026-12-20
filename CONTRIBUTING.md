# Contributing to AIKET

Read the [engineering rules](AGENTS.md) before making changes. For changes to
SASS encodings, register use or the launch ABI, consult the [ISA notes](docs/isa_notes/).
Include the affected architecture and the evidence for the change in your pull request.

Use the [AIKET glossary](docs/wiki/99-glossary.md) ([中文](docs/wiki/99-glossary.zh.md))
when naming metrics or describing results. Prefer established CUDA, PTX and
profiling terminology. For a new measurement, describe what it counts and
keep the English and Chinese entries consistent.

Run the CPU suite from the repository root:

```sh
python -m unittest discover -s tests -v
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
