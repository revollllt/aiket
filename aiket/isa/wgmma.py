"""Recognize WGMMA work and wait instructions in the recorded SM90 SASS."""
from collections.abc import Mapping

from .common import split_instruction_guard
from .opcodes import ASYNC_TENSOR_FAMILIES, FALLTHROUGH_FAMILIES
from .sm90 import HGMMA_F32, WGMMA_COMMIT, commit_only, wgmma_keep


def wgmma_wait(instructions: Mapping[int, str], begin: int, end: int) -> int | None:
    """A confirming pair must bracket a single unconditional wait."""
    guard, text = split_instruction_guard(instructions.get(begin, ''))
    return wgmma_keep(text) if not guard and end == begin + 16 else None


def wgmma_work(instructions: Mapping[int, str], start: int, commit: int) -> dict[int, int]:
    """Dense BF16 FLOPs by original PC between the first MMA and post-commit markers."""
    work = {}
    for pc in range(start, commit, 16):
        guard, text = split_instruction_guard(instructions.get(pc, ''))
        opcode, _, args = text.partition(' ')
        family = opcode.partition('.')[0]
        if family not in FALLTHROUGH_FAMILIES or family in ('WARPSYNC', 'WARPGROUP'):
            return {}
        if family not in ASYNC_TENSOR_FAMILIES:
            if pc == start or pc + 16 == commit:
                return {}
            continue
        if guard or bool(WGMMA_COMMIT.search(text)) != (pc + 16 == commit):
            return {}
        if commit_only(opcode, [operand.strip() for operand in args.split(',')]):
            continue
        shape = HGMMA_F32.fullmatch(opcode)
        if not shape or not opcode.endswith('.BF16') or 'gdesc[URZ]' in args:
            return {}
        work[pc] = 2 * 64 * int(shape[1]) * 16
    return work
