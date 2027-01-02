"""Measure the marginal warp time of an in-loop probe on one dependent FFMA chain."""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import random
import struct
import subprocess
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from typing import cast

from aiket.instrumentation.standalone import splice_standalone_sm_clock
from aiket.isa.elf import Cubin
from aiket.isa.operands import parse_listing
from aiket.placement.sites import StandaloneSite
from aiket.profiler import Profiler, check_cuda
from aiket.timeline.scan import StandaloneScan

GRID = (1, 1, 1)
BLOCK = (32, 1, 1)
Report = dict[str, object]


def prepare(cubin: Path, listing: str, directory: Path, iterations: int) -> dict[str, Report]:
    """Require the fixture's unrolled chain and a visible uniform loop counter."""
    image = Cubin.parse(cubin.read_bytes(), 'probe_chain')
    rows = parse_listing(image, listing)
    chain = [r for r in rows if r.family == 'FFMA']
    if len(chain) != 32 or any(r.operands != chain[0].operands for r in chain):
        raise ValueError('Expected 32 identical dependent FFMA instructions')
    accumulator = chain[0].operands[0]
    if accumulator != chain[0].operands[1] or not accumulator[1:].isdigit():
        raise ValueError('Expected a register accumulator')
    counters = [r.operands[0] for r in rows if chain[0].pc < r.pc < chain[8].pc
                and r.family == 'UIADD3' and r.operands[3:] == [r.operands[0], '0x1', 'URZ']]
    if len(counters) != 1 or not counters[0].startswith('UR') or not counters[0][2:].isdigit():
        raise ValueError('Expected one uniform loop counter increment')
    pc = chain[8].pc
    mark = StandaloneSite(pc, 'sample')
    counter = StandaloneSite(pc, 'counter', payload_ur=int(counters[0][2:]))
    value = StandaloneSite(pc, 'value', payload_register=int(accumulator[1:]))
    cases: dict[str, list[StandaloneSite]] = {
        'anchors': [],
        'clocks': [StandaloneSite(pc, 'span start', 'span', 'start'),
                   StandaloneSite(chain[24].pc, 'span end', 'span', 'end')],
        'immediate': [mark],
        'sink': [mark],
        'uniform': [counter],
        'uniform_sink': [counter],
        'register': [value],
        'register_sink': [value],
    }
    reports: dict[str, Report] = {}
    for label, sites in cases.items():
        sink = label in ('sink', 'uniform_sink', 'register_sink')
        binary, report = splice_standalone_sm_clock(
            image, listing, sites, site_policy='explicit', window_shift=0, capacity=iterations,
            extra_registers=4, record_mode='reg-last' if label == 'clocks' else 'timeline',
            probe_schedule='sink' if sink else 'immediate',
        )
        if sink and not cast(Report, report['probe_schedule'])['sunk']:
            raise ValueError(f"Expected one actual sunk store, got {report['probe_schedule']}")
        reports[label] = report
        (directory / f'{label}.cubin').write_bytes(binary)
        (directory / f'{label}.json').write_text(json.dumps(report))
    return reports


def check_trace(label: str, report: Report, raw: bytes, iterations: int) -> tuple[int, int]:
    scan = StandaloneScan(raw, report, GRID, BLOCK)
    warp, = scan.warps(include_events=True)
    entry, start, _, exit_ns, end, _ = scan.headers[0]
    if warp.overflow or warp.unmatched or scan.ambiguous_clock_warps or exit_ns <= entry:
        raise ValueError(f'Invalid capture for {label}')
    if label == 'clocks':
        if len(warp.ranges) != 1 or warp.ranges[0].cycles <= 0:
            raise ValueError('Invalid register-only read pair')
    elif label != 'anchors':
        if len(warp.events) != iterations:
            raise ValueError(f'Missing probe visits for {label}')
        for i, event in enumerate(warp.events):
            expected = 0
            if label in ('uniform', 'uniform_sink'):
                expected = (i + 1 - iterations) & 0xffffffff
            elif label in ('register', 'register_sink'):
                expected, = struct.unpack('<I', struct.pack('<f', 1 + 0.25 * (32 * i + 8)))
            if event.site_id != 1 or event.raw_payload != expected or event.payload != expected:
                raise ValueError(f'Unexpected payload for {label} at iteration {i}: {event}')
    return (end - start) & 0xffffffff, exit_ns - entry


def measure(cubin: Path, directory: Path, reports: dict[str, Report], iterations: int,
            rounds: int) -> list[dict[str, tuple[int, int, float]]]:
    cuda = ct.CDLL('libcuda.so.1')
    check_cuda(cuda.cuInit(0), 'init')
    ctx = ct.c_void_p()
    check_cuda(cuda.cuCtxCreate_v2(ct.byref(ctx), 0, 0), 'context')
    samples: list[dict[str, tuple[int, int, float]]] = []
    last_payload: dict[str, bytes] = {}
    with ExitStack() as stack:
        stack.callback(lambda: check_cuda(cuda.cuCtxDestroy_v2(ctx), 'destroy'))
        size = max(cast(int, r['warp_slab_bytes']) for r in reports.values())
        ptr = ct.c_uint64()
        check_cuda(cuda.cuMemAlloc_v2(ct.byref(ptr), ct.c_size_t(size + 256)), 'allocate')
        stack.callback(lambda: check_cuda(cuda.cuMemFree_v2(ptr), 'free'))
        trace = ct.c_uint64(ptr.value + 256)
        raw = ct.create_string_buffer(size)
        output = (ct.c_float * 32)()
        events = [ct.c_void_p(), ct.c_void_p()]
        for event in events:
            check_cuda(cuda.cuEventCreate(ct.byref(event), 0), 'create event')
            stack.callback(cuda.cuEventDestroy_v2, event)
        paths = {'original': cubin, **{key: directory / f'{key}.cubin' for key in reports}}
        kernels = {key: stack.enter_context(Profiler(path, kernel='probe_chain', grid=GRID, block=BLOCK))
                   for key, path in paths.items()}
        args = (ptr, ct.c_int32(iterations), ct.c_float(1), ct.c_float(0.25))
        rng = random.Random(19)
        order = list(paths)
        for index in range(rounds + 8):
            if index % 2:
                order.reverse()
            else:
                rng.shuffle(order)
            row: dict[str, tuple[int, int, float]] = {}
            for label in order:
                check_cuda(cuda.cuMemsetD8_v2(ptr, 0, ct.c_size_t(size + 256)), 'clear')
                check_cuda(cuda.cuEventRecord(events[0], None), 'start')
                if label == 'original':
                    kernels[label].launch(*args)
                else:
                    kernels[label].launch(*args, trace)
                check_cuda(cuda.cuEventRecord(events[1], None), 'end')
                check_cuda(cuda.cuMemcpyDtoH_v2(output, ptr, ct.c_size_t(ct.sizeof(output))), 'output')
                if any(x != 1 + 8 * iterations for x in output):
                    raise ValueError(f'Incorrect output for {label}')
                ms = ct.c_float()
                check_cuda(cuda.cuEventElapsedTime(ct.byref(ms), *events), 'elapsed')
                cycles = ns = 0
                if label != 'original':
                    report = reports[label]
                    length = cast(int, report['warp_slab_bytes'])
                    check_cuda(cuda.cuMemcpyDtoH_v2(raw, trace, ct.c_size_t(length)), 'read')
                    data = raw.raw[:length]
                    cycles, ns = check_trace(label, report, data, iterations)
                    if index == rounds + 7 and label in ('uniform', 'uniform_sink', 'register', 'register_sink'):
                        last_payload[label] = data
                row[label] = cycles, ns, ms.value * 1000
            if index >= 8:
                samples.append(row)
    for label, data in last_payload.items():
        (directory / f'{label}.bin').write_bytes(data)
    return samples


def summarize(samples: list[dict[str, tuple[int, int, float]]], iterations: int) -> Report:
    result: Report = {'iterations': iterations, 'rounds': len(samples),
                      'cuda_event_us': {key: median(row[key][2] for row in samples) for key in samples[0]}}
    for key in samples[0]:
        if key in ('original', 'anchors'):
            continue
        count = iterations * (2 if key == 'clocks' else 1)
        metrics = {}
        for column, unit in enumerate(('cycles', 'ns')):
            values = sorted((row[key][column] - row['anchors'][column]) / count for row in samples)
            metrics[unit] = {'p10': values[len(values) // 10], 'median': median(values),
                             'p90': values[9 * len(values) // 10]}
        result[key] = metrics
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cubin', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--iterations', type=int, default=4096)
    parser.add_argument('--rounds', type=int, default=40)
    args = parser.parse_args()
    if not 1 <= args.iterations <= 32768 or args.rounds < 1:
        parser.error('Use 1..32768 iterations and positive rounds')
    args.directory.mkdir(parents=True)
    listing = subprocess.check_output(['nvdisasm', '-g', str(args.cubin)], text=True)
    reports = prepare(args.cubin, listing, args.directory, args.iterations)
    samples = measure(args.cubin, args.directory, reports, args.iterations, args.rounds)
    (args.directory / 'samples.json').write_text(json.dumps(samples))
    summary = json.dumps(summarize(samples, args.iterations), indent=2)
    (args.directory / 'summary.json').write_text(summary)
    print(summary)


if __name__ == '__main__':
    main()
