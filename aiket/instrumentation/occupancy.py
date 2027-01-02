"""CUDA Driver API preflight for a direct, non-clustered kernel launch."""
from __future__ import annotations

import ctypes as ct
from collections.abc import Callable
from dataclasses import dataclass

from ..isa.elf import Cubin, decode_attributes


@dataclass(frozen=True)
class LaunchResources:
    """Resource attributes and theoretical CTA capacity on a loaded function."""

    blocks_per_sm: int
    registers: int
    shared_bytes: int
    local_bytes: int


class OccupancyUnavailable(RuntimeError):
    """The driver could not establish the launch's resource limits."""


OccupancyQuery = Callable[[Cubin], LaunchResources | None]


GPR_ALLOC_QUANTUM = 8


def occupancy_neutral_gpr_headroom(image: Cubin, dynamic: bool) -> tuple[int, str]:
    """Return static GPRs addable without reducing theoretical SM90/SM120 warp occupancy.

    SM90/SM100/SM103 (64 warps/SM = 16/sub-partition) and SM120 (48 warps/SM = 12/sub-partition) allocate
    registers in 256-reg/warp (8-GPR/thread) quanta from 16,384 regs/sub-partition (64 quanta).
    Any growth staying within the same `min(max_warps_subp, 64 // ceil(R / 8))` plateau yields
    identical theoretical blocks/SM for every blockDim and dynamic SMEM size.
    """
    if dynamic:
        return 0, 'dynamic register allocation via USETMAXREG'
    attrs = decode_attributes(image.sections[image.info_index].data)
    declared_limit = next((attr.value for attr in attrs if attr.kind == 0x1B), None)
    limit = min(declared_limit, 255) if isinstance(declared_limit, int) else 255
    if limit <= image.register_count:
        return 0, 'no static register headroom'
    max_warps_subp = 16 if image.arch in (90, 100, 103) else 12
    quanta = max(1, (image.register_count + GPR_ALLOC_QUANTUM - 1) // GPR_ALLOC_QUANTUM)
    warps_subp = min(max_warps_subp, 64 // quanta)
    if warps_subp <= 0:
        return 0, 'register count exceeds SM sub-partition budget'
    max_quanta = 64 // warps_subp
    plateau_top = min(max_quanta * GPR_ALLOC_QUANTUM, limit, 255)
    headroom = max(0, plateau_top - image.register_count)
    return headroom, '' if headroom else 'at SM register occupancy cliff'


def register_headroom(image: Cubin, dynamic: bool) -> tuple[int, str]:
    """Return how many static GPRs the kernel metadata permits the splicer to add."""
    if dynamic:
        return 0, 'dynamic register allocation via USETMAXREG'
    attrs = decode_attributes(image.sections[image.info_index].data)
    limit = next((attr.value for attr in attrs if attr.kind == 0x1B), None)
    if not isinstance(limit, int) or min(limit, 255) <= image.register_count:
        return 0, 'no static register headroom'
    return min(limit, 255) - image.register_count, ''


def check_residency(original: Cubin, candidate: Cubin, occupancy: OccupancyQuery) -> tuple[bool, dict[str, object]]:
    """Compare loaded functions under the same launch settings. Include failed checks in the report."""
    evidence: dict[str, object] = {'tested_extra_registers': candidate.register_count - original.register_count}
    try:
        native = occupancy(original)
        if native is None or native.registers != original.register_count or native.blocks_per_sm <= 0:
            return False, dict(evidence, reason='original occupancy unknown')
        evidence['original_blocks_per_sm'] = native.blocks_per_sm
        measured = occupancy(candidate)
    except OccupancyUnavailable as error:
        return False, dict(evidence, reason='launch occupancy unknown', error=str(error))
    if measured is None or measured.registers != candidate.register_count:
        return False, dict(evidence, reason='candidate occupancy unknown')
    evidence['candidate_blocks_per_sm'] = measured.blocks_per_sm
    if measured.blocks_per_sm != native.blocks_per_sm:
        return False, dict(evidence, reason='CTA capacity changed')
    if measured.shared_bytes != native.shared_bytes or measured.local_bytes != native.local_bytes:
        return False, dict(evidence, reason='shared or local memory changed')
    return True, dict(evidence, reason='additional deferred pairs at equal CTA capacity')


def cuda_occupancy(
    threads_per_block: int, dynamic_shared_bytes: int, *,
    optin_shared_bytes: int | None = None, carveout: int | None = None,
) -> Callable[[Cubin], LaunchResources]:
    """Bind one ordinary launch in the current context. Call outside CUPTI callbacks.

    The caller supplies the launch's actual dynamic allocation and any function
    overrides. Each query loads the exact input image without launching it.
    """
    if threads_per_block <= 0 or dynamic_shared_bytes < 0:
        raise ValueError('Expected a positive thread count and nonnegative dynamic shared memory')

    def check(result: int, operation: str) -> None:
        if result != 0:
            raise OccupancyUnavailable(f'{operation} failed with CUDA error {result}')

    # Bind the context now, but report a missing driver through the same
    # preflight as a failed occupancy call. An offline splice can still use +0.
    context = ct.c_void_p()
    setup_error: str | None = None
    try:
        driver = ct.CDLL('libcuda.so.1')
        check(driver.cuCtxGetCurrent(ct.byref(context)), 'cuCtxGetCurrent')
    except (OSError, OccupancyUnavailable) as error:
        setup_error = str(error)

    def query(image: Cubin) -> LaunchResources:
        if setup_error is not None:
            raise OccupancyUnavailable(setup_error)
        current = ct.c_void_p()
        check(driver.cuCtxGetCurrent(ct.byref(current)), 'cuCtxGetCurrent')
        if not current.value or current.value != context.value:
            raise OccupancyUnavailable('The launch CUDA context is not current')
        module, function = ct.c_void_p(), ct.c_void_p()
        check(driver.cuModuleLoadData(ct.byref(module), image.original), 'cuModuleLoadData')
        try:
            check(driver.cuModuleGetFunction(ct.byref(function), module, image.kernel.encode()), 'cuModuleGetFunction')
            # CUfunction_attribute from cuda.h. Apply the same overrides to every image.
            for attr, value in ((8, optin_shared_bytes), (9, carveout)):
                if value is None:
                    continue
                check(driver.cuFuncSetAttribute(function, attr, value), 'cuFuncSetAttribute')
            registers, shared, local = ct.c_int(), ct.c_int(), ct.c_int()
            for attr, result in ((4, registers), (1, shared), (3, local)):
                check(driver.cuFuncGetAttribute(ct.byref(result), attr, function), 'cuFuncGetAttribute')
            blocks = ct.c_int()
            check(driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ct.byref(blocks), function, threads_per_block, ct.c_size_t(dynamic_shared_bytes),
            ), 'cuOccupancyMaxActiveBlocksPerMultiprocessor')
            return LaunchResources(blocks.value, registers.value, shared.value, local.value)
        finally:
            check(driver.cuModuleUnload(module), 'cuModuleUnload')

    return query
