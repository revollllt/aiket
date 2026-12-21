"""Instruction representation, control flow and supported architecture facts."""
from .arch import ArchSpec, SUPPORTED_ARCHS, arch_spec
from .opcodes import opcode13
from .common import (
    Control, Instruction, PredicateInstruction, UnsupportedStaticDecodeError,
    branch_target, brx_base, call_rel_target, decode_predicate_instruction, encode_nop,
    operand_registers, relocate_branch, relocate_brx, relocate_call_rel,
    relocate_mov_imm32, relocate_ret_rel, ret_rel_base,
)

__all__ = [
    'ArchSpec', 'SUPPORTED_ARCHS', 'arch_spec', 'opcode13', 'Control', 'Instruction',
    'PredicateInstruction', 'UnsupportedStaticDecodeError', 'branch_target', 'brx_base',
    'call_rel_target', 'decode_predicate_instruction', 'encode_nop', 'operand_registers',
    'relocate_branch', 'relocate_brx', 'relocate_call_rel', 'relocate_mov_imm32',
    'relocate_ret_rel', 'ret_rel_base',
]
