"""Run one existing cubin through CuPy's normal loader; collection stays in IKET."""
from __future__ import annotations

import argparse
from pathlib import Path

import cupy as cp
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    options = parser.parse_args()
    size = 4096
    host_input = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    expected = host_input.copy()
    for iteration in range(256):
        expected = np.float32(expected * np.float32(0.999) + np.float32(0.001))
    gpu_input = cp.asarray(host_input)
    output = cp.full(size, cp.nan, dtype=cp.float32)
    module = cp.RawModule(path=str(options.image.resolve()))
    kernel = module.get_function('affine_iterations')
    kernel((size // 128,), (128,), (gpu_input, output, np.uint32(size)))
    cp.cuda.runtime.deviceSynchronize()
    actual = cp.asnumpy(output)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    print(f'{options.image.name}: all {size} outputs match; max_abs={np.max(np.abs(actual - expected)):.9g}')


if __name__ == '__main__':
    main()
