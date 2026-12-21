"""Shared SM90 and SM120 instruction model, control fields, relocation and predicate effects.

MIT License notice for the referenced encoding material:
Copyright (c) 2024 Kuter Dinel

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from dataclasses import dataclass
from functools import cached_property
import re

from . import sm90, sm120
from .opcodes import (
    ASYNC_MEM_TRANSFER_FAMILIES,
    ASYNC_TENSOR_FAMILIES,
    BRA_UNIFORM_PRED_OPCODE,
    BRX_OPCODE,
    BSSY_OPCODE,
    CALL_REL_OPCODE,
    COPY_OPCODES,
    DIRECT_BRANCH_OPCODES,
    EXECUTION_PIPELINES,
    GLOBAL_ADD_ATOMICS,
    GLOBAL_ADD_REDUCTIONS,
    MOV_IMM32_OPCODE,
    RET_REL_OPCODE,
    SCALAR_FAMILIES,
    STATIC_LOAD_FAMILIES,
    opcode13,
)


class UnsupportedStaticDecodeError(ValueError):
    """Static decoding lacks a qualified model for this instruction form."""


@dataclass(frozen=True)
class Control:
    """Physical control fields. Instruction resolves the overloaded high bits."""

    stall: int = 13           # [108:105] Minimum same-warp issue spacing in cycles.
    yield_flag: bool = True   # [109]     Active low. True allows the scheduler to yield.
    write_barrier: int = 7    # [112:110] Scoreboard slot for a pending result write (7 = none).
    read_barrier: int = 7     # [115:113] Scoreboard slot for a pending source read (7 = none).
    wait_mask: int = 0        # [121:116] Wait for selected scoreboard slots 0..5 before issue.
    reuse: int = 0            # [124:122] Raw reuse/mark bits. Keep the original encoder keyword.

    @classmethod
    def from_word(cls, word: int) -> "Control":
        return cls(stall=(word >> 105) & 15, yield_flag=not bool((word >> 109) & 1),
                   write_barrier=(word >> 110) & 7, read_barrier=(word >> 113) & 7,
                   wait_mask=(word >> 116) & 63, reuse=(word >> 122) & 7)

    @property
    def wait_slots(self) -> tuple[int, ...]:
        """Ordinary scoreboard slots selected by [121:116], independent of gsb0."""
        return tuple(slot for slot in range(6) if self.wait_mask & (1 << slot))

    def apply(self, word: int) -> int:
        if not 0 <= self.stall <= 15:
            raise ValueError(f'OPEX stall out of 4-bit range: {self.stall}')
        if not 0 <= self.write_barrier <= 7 or not 0 <= self.read_barrier <= 7:
            raise ValueError(f'OPEX barrier out of 3-bit range: wb={self.write_barrier}, rb={self.read_barrier}')
        if not 0 <= self.wait_mask <= 63:
            raise ValueError(f'OPEX wait_mask out of 6-bit range: {self.wait_mask}')
        if not 0 <= self.reuse <= 7:
            raise ValueError(f'OPEX reuse/mark out of 3-bit range: {self.reuse}')
        if not self.yield_flag and not 1 <= self.stall <= 11:
            raise ValueError("No-yield OPEX only accepts stalls 1 through 11")
        return ((word & ~(0xfffff << 105))       # Preserve the instruction body and [127:125].
                | (self.stall << 105)            # [108:105] Stall count.
                | (int(not self.yield_flag) << 109)  # [109] Active-low yield.
                | (self.write_barrier << 110)    # [112:110] Pending result.
                | (self.read_barrier << 113)     # [115:113] Pending source read.
                | (self.wait_mask << 116)        # [121:116] Required scoreboard slots.
                | (self.reuse << 122))           # [124:122] Reuse or scheduling mark.


@dataclass(frozen=True)
class PredicateInstruction:
    """Predicate and flow projection. Only Instruction has full register effects."""

    pc: int                              # Byte offset within the original kernel.
    word: int                            # [127:0] Complete little-endian SASS word.
    text: str                            # Disassembly, including guards and operand modifiers.
    reads: frozenset[str]                # Source registers in this projection.
    writes: frozenset[str]               # Destination registers in this projection.
    predicate: str | None                # [15:12] Guard, with P/UP bank resolved by the instruction form.
    target: int | None                   # Direct PC-relative target, when present.
    flow: str                            # Transfer kind used by the control-flow graph.
    opcode: str                          # Mnemonic including type, shape and operation modifiers.
    barrier: int | None = None           # BSSY/BSYNC reconvergence index, independent of scoreboards.
    indirect_targets: tuple[int, ...] = ()  # BRX targets from cubin metadata.

    @cached_property
    def control(self) -> Control:
        return Control.from_word(self.word)

    @property
    def family(self) -> str:
        return self.opcode.partition('.')[0]

    @property
    def operands(self) -> list[str]:
        return [op.strip() for op in self.text.partition(self.opcode)[2].strip(' ;').split(',') if op.strip()]


@dataclass(frozen=True)
class Instruction(PredicateInstruction):
    """Full static instruction with GPR, UR and predicate tuples from either decoder."""

    @property
    def fields(self) -> tuple[tuple[int, str], ...]:
        """Inclusive upper bits, low to high. A format-specific operand can span several bytes."""
        head = (
            (11, 'Primary opcode'),          # [11:0]  Operation and operand form.
            (14, 'Guard index'),             # [14:12] P or UP index, 7 is the true predicate.
            (15, 'Negate guard'),            # [15]    Invert the guard, independent of operand predicates.
        )
        primary = self.word & 0xfff
        mode = primary >> 8
        # The same source slot can hold an immediate or a register plus flags.
        source_b = ((63, 'Immediate'),) if mode == 8 else (
            (39, 'Uniform source B' if mode == 12 else 'Register B'),   # [39:32] Register number.
            (63, 'Source modifiers'),                                   # [63:40] Includes negate on UIADD3.
        )
        body: tuple[tuple[int, str], ...]
        match self.family:
            case 'BRA' | 'BRX' | 'CALL' | 'RET' | 'WARPSYNC' if self.flow != 'fallthrough':
                body = (
                    (23, 'Displacement low'),     # [23:16] Relative displacement bits 7:0 in four-byte units.
                    (31, 'Base / operand'),       # [31:24] BRX register pair or form-specific operand.
                    (33, 'Form flags'),           # [33:32] Separate from the displacement.
                    (81, 'Displacement high'),    # [81:34] Relative displacement bits 55:8.
                    (90, 'Modifiers'), (91, 'Opcode extension'), (104, 'Modifiers'),
                )
            case 'BSSY':
                body = ((31, 'Barrier / modifiers'), (63, 'Signed byte displacement'),
                        (90, 'Modifiers'), (91, 'Opcode extension'), (104, 'Modifiers'))
            case 'HGMMA' if primary in sm90.HGMMA_FIELDS:
                body = sm90.HGMMA_FIELDS[primary]
            case 'WARPGROUP' if self.opcode == sm90.WARPGROUP_WAIT:
                body = sm90.WARPGROUP_WAIT_FIELDS
            case 'BAR' if self.opcode in {'BAR.SYNC', 'BAR.SYNC.DEFER_BLOCKING'}:
                body = ((79, 'Barrier operands'), (80, 'Deferred blocking'), (104, 'Modifiers'))  # [80] Defer.
            case 'S2R' | 'CS2R' | 'S2UR':
                body = ((23, 'Destination UR' if self.family == 'S2UR' else 'Destination GPR'),
                        (71, 'Form bits'), (79, 'Special register'), (104, 'Width / modifiers'))  # [79:72] SR.
            case 'ULDC' if primary == sm90.ULDC_OPCODE:
                body = sm90.ULDC_FIELDS
            case 'LDCU' if primary == sm120.LDCU_OPCODE:
                body = sm120.LDCU_FIELDS
            case 'STG' if primary == 0x986:
                body = ((23, 'Form bits'), (31, 'Address GPR'), (39, 'Data GPR'),       # [39:32] Store source.
                        (63, 'Signed offset'), (71, 'Address UR'), (104, 'Modifiers'))  # [63:40] Byte offset.
            case 'LDG' if primary == 0x981 and 'desc[' in self.text:
                body = ((23, 'Destination GPR'), (31, 'Address GPR'), (39, 'Descriptor UR'),
                        (63, 'Offset'), (104, 'Modifiers'))
            case 'ELECT':
                body = ((80, 'Election operands'), (83, 'Destination P'), (104, 'Modifiers'))  # [83:81] Pd.
            case 'NOP' | 'EXIT' if not self.operands:
                body = ((104, 'No operands'),)
            case 'MOV' if primary in (0x202, 0x802, 0xc02):
                body = ((23, 'Destination GPR'), (31, 'Form bits'), *source_b, (104, 'Modifiers'))
            case 'R2UR':
                body = ((23, 'Destination UR'), (31, 'Source GPR'), (104, 'Modifiers'))
            case 'ISETP' | 'UISETP' if mode in (2, 8, 12):
                body = ((23, 'Form bits'), (31, 'Source A'), *source_b,
                        (80, 'Compare flags'), (83, 'Destination predicate'), (104, 'Modifiers'))
            case 'SEL' if primary in (0x207, 0x807):
                body = ((23, 'Destination GPR'), (31, 'Source GPR'), *source_b,
                        (86, 'Form bits'), (90, 'Selector predicate'), (104, 'Modifiers'))
            case 'LEA' if primary in (0x211, 0x811, 0xc11):
                body = ((23, 'Destination GPR'), (31, 'Source GPR'), *source_b, (71, 'Source C'),
                        (74, 'Form bits'), (79, 'Shift'), (104, 'Modifiers'))    # [79:75] Left shift.
            case 'LOP3' if primary in (0x212, 0x812, 0xc12):
                body = ((23, 'Destination GPR'), (31, 'Source A'), *source_b, (71, 'Source C'),
                        (79, 'Truth table'), (104, 'Modifiers'))                # [79:72] Boolean LUT.
            case 'IMAD' | 'FFMA' | 'IADD3' | 'UIADD3' | 'UIMAD' | 'SHF' if mode in (2, 8, 12):
                body = ((23, 'Destination'), (31, 'Source A'), *source_b, (71, 'Source C'), (104, 'Modifiers'))
            case _:
                body = (
                    (23, 'Operand / modifier'),    # [23:16] Often Rd or URd. Not universal.
                    (31, 'Operand / address'),     # [31:24] Often Ra or URa, possibly an address base.
                    (63, 'Source / immediate'),    # [63:32] Register, immediate, offset or descriptor.
                    (90, 'Operands / modifiers'),  # [90:64] May include Rc, SR or a predicate.
                    (91, 'Form-dependent bit'),    # [91]    Opcode extension only on qualified forms.
                    (104, 'Form-specific flags'),  # [104:92] More operand and instruction modifiers.
                )
        return head + body + CONTROL_FIELDS

    @property
    def pipeline(self) -> str:
        return EXECUTION_PIPELINES.get(self.family, 'unknown')

    @property
    def asynchronous(self) -> bool:
        return self.family in ASYNC_TENSOR_FAMILIES or self.family in ASYNC_MEM_TRANSFER_FAMILIES

    @property
    def wgmma_keep(self) -> int | None:
        """Maximum committed groups remaining after an executed warpgroup wait."""
        return sm90.wgmma_keep(self.text) if self.opcode == sm90.WARPGROUP_WAIT else None

    @property
    def reuse_mask(self) -> int | None:
        """Source reuse needs a qualified arithmetic form and logical no-yield."""
        if self.control.yield_flag:
            return None
        # A decoded source modifier also qualifies forms outside the pipeline
        # catalog, e.g. R2UR. A nonzero field on its own cannot do that.
        if self.pipeline in {'ALU', 'FMA', 'FP64', 'Tensor MMA'} or '.reuse' in self.text:
            return self.control.reuse
        return None

    @property
    def scheduling_mark(self) -> str | None:
        bits = self.control.reuse
        if not bits or self.reuse_mask is not None:
            return None
        # CUDA 13.1 nvdisasm rejects marked no-yield NOPs on SM90.
        if not self.control.yield_flag and (self.pipeline == 'unknown' or self.family == 'NOP'):
            return 'unknown'
        return SCHEDULING_MARKS.get(bits, 'unknown')

    def deferred_barrier(self, arch: int) -> str:
        """Effect of a still-pending BAR.SYNC.DEFER_BLOCKING, independent of readiness."""
        pipe = self.pipeline
        if pipe in {'ALU', 'FMA', 'Uniform', 'Tensor MMA'} or (pipe == 'FP64' and arch == 90):
            return 'pass'
        if self.family in {'ACQBULK', 'ERRBAR', 'WARPGROUP'}:
            return 'pass'
        # H100 paired arrival tests. Qualify only the measured probe forms,
        # without assigning an execution pipeline or clearing the barrier.
        if (arch == 90 and self.predicate is None and self.opcode == 'ELECT'
                and self.operands[1:] == ['URZ', '~URZ'] and self.control == Control(stall=2, yield_flag=False)):
            return 'pass'
        if (arch == 90 and self.predicate is None and self.opcode == 'CS2R.32'
                and self.operands[1:] == ['SR_CLOCKLO']
                and self.control in (Control(stall=4), Control(stall=6, yield_flag=False))):
            return 'pass'
        if pipe == 'unknown' or (self.family == 'BRA' and self.predicate is not None):
            return 'unknown'
        if pipe == 'Fence':
            return 'block'
        if self.scheduling_mark == 'unknown':
            return 'unknown'
        if pipe == 'Other' and not self.control.yield_flag:
            return 'block'
        return 'exempt' if self.scheduling_mark == 'EXEMPT' else 'block'


SCHEDULING_MARKS = {
    0b001: 'START',   # Raise warp issue priority.
    0b010: 'TILE',    # Restore normal priority and arm the following END.
    0b100: 'END',     # Restore normal after START or lower priority after TILE.
    0b101: 'EXEMPT',  # Bypass an eligible pending deferred barrier for this instruction only.
}

CONTROL_FIELDS = (
    (108, 'Stall count'), (109, 'Yield (active low)'), (112, 'Write scoreboard'), (115, 'Read scoreboard'),
    (121, 'Wait mask'), (124, 'Reuse / mark'), (127, 'Reserved'),  # [127:125] Never emitted as reuse.
)


def branch_target(word: int, pc: int) -> int:
    opcode = opcode13(word)
    if opcode == BSSY_OPCODE:
        if (word >> 32) & 3:
            raise ValueError('BSSY displacement must be 4-byte aligned')
        displacement = (word >> 32) & 0xFFFFFFFF
        displacement -= (1 << 32) if displacement & (1 << 31) else 0
        return pc + 16 + displacement
    if opcode not in DIRECT_BRANCH_OPCODES:
        raise ValueError(f"Unsupported direct-control encoding 0x{opcode:x}")
    displacement = ((word >> 16) & 255) | (((word >> 34) & ((1 << 48) - 1)) << 8)
    displacement -= (1 << 56) if displacement & (1 << 55) else 0
    return pc + 16 + 4 * displacement


def relocate_branch(word: int, old_pc: int, new_pc: int, new_target: int) -> int:
    if (old_pc | new_pc | new_target) & 15:
        raise ValueError("Instruction addresses must be 16-byte aligned")
    displacement = new_target - new_pc - 16
    opcode = opcode13(word)
    if opcode == BSSY_OPCODE:
        if not -(1 << 31) <= displacement < (1 << 31):
            raise ValueError("BSSY displacement exceeds its signed 32-bit field")
        return (word & ~(0xFFFFFFFF << 32)) | ((displacement & 0xFFFFFFFF) << 32)
    if opcode not in DIRECT_BRANCH_OPCODES:
        raise ValueError(f"Unsupported direct-control encoding 0x{opcode:x}")
    encoded = displacement // 4
    if not -(1 << 55) <= encoded < (1 << 55):
        raise ValueError("Direct branch displacement exceeds its signed field")
    encoded &= (1 << 56) - 1
    mask = (255 << 16) | (((1 << 48) - 1) << 34)
    return (word & ~mask) | ((encoded & 255) << 16) | ((encoded >> 8) << 34)


def brx_base(word: int, pc: int) -> int:
    """Base added to the Rpair in the observed aligned, plain BRX form.

    CUDA13.1 FM2 emits opcode949 with no INC/DEC or explicit predicate operand.
    Bit33 has an additional immediate meaning in the reverse-engineered BRX
    map; qualify only the observed zero-bit, 16-byte-aligned form here.
    """
    if (opcode13(word) != BRX_OPCODE or (word >> 32) & 3 or (word >> 85) & 3
            or (word >> 87) & 15 != 7 or (word >> 24) & 255 >= 254
            or (word >> 24) & 1):
        raise ValueError('Unsupported plain BRX encoding')
    displacement = ((word >> 16) & 255) | (((word >> 34) & ((1 << 48) - 1)) << 8)
    displacement -= (1 << 56) if displacement & (1 << 55) else 0
    if pc % 16 or displacement % 4:
        raise ValueError('BRX requires the qualified 16-byte-aligned displacement')
    return pc + 16 + 4 * displacement


def relocate_brx(word: int, old_pc: int, new_pc: int, new_base: int) -> int:
    """Relocate a qualified plain BRX so its runtime base equals new_base."""
    brx_base(word, old_pc)
    if (old_pc | new_pc | new_base) & 15:
        raise ValueError('BRX addresses and base must be 16-byte aligned')
    displacement = new_base - new_pc - 16
    encoded = displacement // 4
    if not -(1 << 55) <= encoded < (1 << 55):
        raise ValueError('BRX base displacement exceeds its signed 56-bit field')
    encoded &= (1 << 56) - 1
    mask = (255 << 16) | (((1 << 48) - 1) << 34)
    updated = (word & ~mask) | ((encoded & 255) << 16) | ((encoded >> 8) << 34)
    if brx_base(updated, new_pc) != new_base:
        raise ValueError('BRX relocation round-trip verification failed')
    return updated


def call_rel_target(word: int, pc: int) -> int:
    """Decode PC-relative target of CALL.REL.NOINC (13-bit opcode 0x944)."""
    opcode = opcode13(word)
    if opcode != CALL_REL_OPCODE or pc % 16:
        raise ValueError(f'Unsupported CALL.REL encoding 0x{opcode:x} at {pc:#x}')
    displacement = ((word >> 16) & 255) | (((word >> 34) & ((1 << 48) - 1)) << 8)
    displacement -= (1 << 56) if displacement & (1 << 55) else 0
    if displacement % 4:
        raise ValueError(f'CALL.REL target is not 16-byte aligned at {pc:#x}')
    return pc + 16 + 4 * displacement


def relocate_call_rel(word: int, old_pc: int, new_pc: int, new_target: int) -> int:
    """Relocate a qualified CALL.REL.NOINC to new_target."""
    call_rel_target(word, old_pc)
    if (old_pc | new_pc | new_target) & 15:
        raise ValueError('CALL.REL addresses must be 16-byte aligned')
    displacement = new_target - new_pc - 16
    encoded = displacement // 4
    if not -(1 << 55) <= encoded < (1 << 55):
        raise ValueError('CALL.REL displacement exceeds its signed 56-bit field')
    encoded &= (1 << 56) - 1
    mask = (255 << 16) | (((1 << 48) - 1) << 34)
    updated = (word & ~mask) | ((encoded & 255) << 16) | ((encoded >> 8) << 34)
    if call_rel_target(updated, new_pc) != new_target:
        raise ValueError('CALL.REL relocation round-trip verification failed')
    return updated


def ret_rel_base(word: int, pc: int) -> int:
    """Decode PC-relative base of RET.REL.NODEC (13-bit opcode 0x950)."""
    opcode = opcode13(word)
    if opcode != RET_REL_OPCODE or pc % 16:
        raise ValueError(f'Unsupported RET.REL encoding 0x{opcode:x} at {pc:#x}')
    displacement = ((word >> 16) & 255) | (((word >> 34) & ((1 << 48) - 1)) << 8)
    displacement -= (1 << 56) if displacement & (1 << 55) else 0
    if displacement % 4:
        raise ValueError(f'RET.REL base is not 16-byte aligned at {pc:#x}')
    return pc + 16 + 4 * displacement


def relocate_ret_rel(word: int, old_pc: int, new_pc: int, new_base: int) -> int:
    """Relocate a qualified RET.REL.NODEC so its runtime base equals new_base."""
    ret_rel_base(word, old_pc)
    if (old_pc | new_pc | new_base) & 15:
        raise ValueError('RET.REL addresses and base must be 16-byte aligned')
    displacement = new_base - new_pc - 16
    encoded = displacement // 4
    if not -(1 << 55) <= encoded < (1 << 55):
        raise ValueError('RET.REL displacement exceeds its signed 56-bit field')
    encoded &= (1 << 56) - 1
    mask = (255 << 16) | (((1 << 48) - 1) << 34)
    updated = (word & ~mask) | ((encoded & 255) << 16) | ((encoded >> 8) << 34)
    if ret_rel_base(updated, new_pc) != new_base:
        raise ValueError('RET.REL relocation round-trip verification failed')
    return updated


def relocate_mov_imm32(word: int, old_imm: int, new_imm: int) -> int:
    """Relocate the 32-bit immediate operand of MOV Rd, imm32 (13-bit opcode 0x802)."""
    opcode = opcode13(word)
    if opcode != MOV_IMM32_OPCODE:
        raise ValueError(f'Expected MOV imm32 opcode 0x802; got 0x{opcode:x}')
    actual = (word >> 32) & 0xFFFFFFFF
    if actual != old_imm:
        raise ValueError(f'MOV imm32 mismatch: expected {old_imm:#x}, found {actual:#x}')
    if not 0 <= new_imm < (1 << 32):
        raise ValueError(f'Relocated MOV immediate out of u32 range: {new_imm:#x}')
    return (word & ~(0xFFFFFFFF << 32)) | (new_imm << 32)


def operand_registers(operand: str, width: int = 1) -> set[str]:
    registers: set[str] = set()
    for match in re.finditer(r"(?<![A-Za-z0-9_])(UR|UP|R|P)(\d+)(?:\.(64|128))?", operand):
        family, index_text, address_width = match.groups()
        register_width = int(address_width) // 32 if address_width else width
        if operand.startswith("desc[") and family == "UR":
            register_width = 2
        else:
            register_width = register_width if family in ("R", "UR") else 1
        registers.update(f"{family}{int(index_text) + offset}" for offset in range(register_width))
    return registers


LEADING_GUARD = re.compile(r'@(!?(?:UP|P)(?:[0-6]|T))\s+')
DISABLED_GUARDS = frozenset({'!PT', '!UPT'})

# Only these verified layouts have qualified register effects.
GPR = r'R(?:\d+|Z)'
VALUE_GPR = GPR + r'(?:\.reuse)?'
SMEM_ADDRESS = r'\[R(?:\d+|Z)(?:[+-]0x[0-9a-fA-F]+)?\]'
GLOBAL_ADDRESS = r'desc\[UR\d+\]\[R\d+\.64(?:[+-]0x[0-9a-fA-F]+)?\]'
PRED = r'P(?:[0-6]|T)'
PREDICATE_INPUT_FAMILIES = SCALAR_FAMILIES | STATIC_LOAD_FAMILIES | ASYNC_TENSOR_FAMILIES | {
    'ST', 'STG', 'STL', 'STS', 'STSM', 'NOP', 'YIELD', 'ENDCOLLECTIVE', 'PMTRIG',
    'UTMACCTL', 'UTMACMDFLUSH', 'UTMALDG', 'UTMAPF', 'UTMASTG', 'UBLKCP', 'ACQBULK',
}


def split_instruction_guard(assembly: str) -> tuple[str | None, str]:
    match = LEADING_GUARD.match(assembly)
    if match is None:
        return None, assembly
    guard = match[1]
    return None if guard in ('PT', 'UPT') else guard, assembly[match.end():]


def copy_wait_groups(operands: str) -> int | None:
    match = re.fullmatch(r'SB0,\s*(0x[0-9a-fA-F]+|[0-9]+)', operands.strip(' ;'))
    return int(match[1], 0) if match else None


def breaks_copy_sequence(opcode: str) -> bool:
    """An outstanding copy crossing control flow has no straight-line drain proof."""
    return opcode == 'WARPSYNC.COLLECTIVE' or opcode.partition('.')[0] in {
        'BRA', 'BRX', 'BRXU', 'JMP', 'JMX', 'JMXU', 'CAL', 'CALL', 'RET', 'EXIT', 'BREAK', 'BSSY', 'BSYNC',
    }


def decode_predicate_instruction(pc: int, word: int, text: str) -> PredicateInstruction:
    """Decode supported predicate effects without claiming GPR/async liveness.

    Ordinary operand predicates are inputs. Only the explicitly handled native
    destination forms define predicates; PR masks are expanded separately.
    Unknown instructions/control forms fail instead of acquiring empty effects.
    """
    assembly = re.sub(r'/\*.*?\*/|\(\*.*?\*\)', '', text).strip().rstrip(';').strip()
    predicate, body = split_instruction_guard(assembly)
    mnemonic, _, operand_text = body.partition(' ')
    opcode = mnemonic.split('.')[0]
    operands = [operand.strip() for operand in operand_text.split(',') if operand.strip()]
    reads = {predicate.lstrip('!')} if predicate and predicate not in DISABLED_GUARDS else set()
    writes: set[str] = set()
    target: int | None = None
    barrier: int | None = None
    flow = 'fallthrough'
    predicate_pattern = r'(?<![\w])(?:UP|P)[0-6](?![\w])'
    source_start = 0
    if opcode in {'P2R', 'R2P'}:
        expected_count, mask_index = (4, 3) if opcode == 'P2R' else (3, 2)
        bank_index = 1 if opcode == 'P2R' else 0
        if mnemonic != opcode or len(operands) != expected_count or operands[bank_index] != 'PR':
            raise ValueError(f'Unsupported predicate-bank form at {pc:#x}: {assembly}')
        mask = int(operands[mask_index], 0)
        if not 0 <= mask <= 0x7F:
            raise ValueError(f'Unsupported predicate-bank mask at {pc:#x}: {mask:#x}')
        selected = {f'P{index}' for index in range(7) if mask & (1 << index)}
        if opcode == 'P2R':
            reads.update(selected)
        else:
            writes.update(selected)
        source_start = len(operands)
    elif opcode in {'ISETP', 'UISETP', 'FSETP', 'UFSETP', 'PLOP3'}:
        if len(operands) < 3 or any(not re.fullmatch(r'(?:UP|P)(?:[0-6]|T)', operand) for operand in operands[:2]):
            raise ValueError(f'Unsupported predicate destinations at {pc:#x}: {assembly}')
        writes.update(re.findall(predicate_pattern, ','.join(operands[:2])))
        source_start = 2
    elif opcode == 'VOTEU':
        if len(operands) >= 2 and re.fullmatch(r'UR(?:\d+|Z)', operands[0]):
            if not re.fullmatch(r'(?:UP|P)(?:[0-6]|T)', operands[1]):
                raise ValueError(f'Unsupported predicate destination at {pc:#x}: {assembly}')
            writes.update(re.findall(predicate_pattern, operands[1]))
            source_start = 2
        elif operands and re.fullmatch(r'(?:UP|P)(?:[0-6]|T)', operands[0]):
            writes.update(re.findall(predicate_pattern, operands[0]))
            source_start = 1
        else:
            raise ValueError(f'Unsupported predicate destination at {pc:#x}: {assembly}')
    elif (opcode in {'ELECT', 'SHFL'}
          or (mnemonic in {'R2UR', 'R2UR.OR'} and re.fullmatch(r'(?:UP|P)(?:[0-6]|T)', operands[0]))
          or mnemonic == 'USETMAXREG.TRY_ALLOC.CTAPOOL'
          or mnemonic in {'SYNCS.PHASECHK.TRANS64', 'SYNCS.PHASECHK.TRANS64.TRYWAIT'}):
        if not operands or not re.fullmatch(r'(?:UP|P)(?:[0-6]|T)', operands[0]):
            raise ValueError(f'Unsupported predicate destination at {pc:#x}: {assembly}')
        writes.update(re.findall(predicate_pattern, operands[0]))
        source_start = 1
    elif opcode in {'IADD3', 'UIADD3', 'IMAD', 'UIMAD', 'LEA', 'ULEA', 'LOP3', 'ULOP3'}:
        # Native arithmetic may have carry/predicate destinations before or
        # immediately after its GPR/UR destination, before the first value input.
        if re.fullmatch(r'(?:UP|P)(?:[0-6]|T)', operands[0]):
            writes.update(re.findall(predicate_pattern, operands[0]))
            source_start = 2
        else:
            source_start = 1
        while source_start < len(operands) and re.fullmatch(r'(?:UP|P)(?:[0-6]|T)', operands[source_start]):
            writes.update(re.findall(predicate_pattern, operands[source_start]))
            source_start += 1
    elif opcode == 'BREAK':
        barrier_match = re.fullmatch(r'B(\d+)', operands[0]) if len(operands) == 1 else None
        if mnemonic != 'BREAK' or barrier_match is None:
            raise ValueError(f'Unsupported BREAK form at {pc:#x}: {assembly}')
        barrier = int(barrier_match.group(1))
        flow = 'fallthrough'
    elif opcode == 'BRX':
        source = re.fullmatch(r'R(\d+)(?:\s+(-?0x[0-9a-fA-F]+))?', operand_text.strip())
        if (mnemonic != 'BRX' or source is None or int(source.group(1)) != (word >> 24) & 255
                or int(source.group(2) or '0', 0) != brx_base(word, pc) - pc - 16):
            raise ValueError(f'Unsupported or inconsistent BRX at {pc:#x}: {assembly}')
        flow = 'branch'
    elif mnemonic == 'CALL.REL.NOINC':
        target = call_rel_target(word, pc)
        flow = 'call_rel'
    elif mnemonic == 'RET.REL.NODEC':
        if ret_rel_base(word, pc) != 0:
            raise ValueError(f'Unsupported non-zero RET.REL.NODEC base at {pc:#x}: {assembly}')
        flow = 'ret_rel'
    elif opcode in {'BRA', 'BSSY', 'BSYNC', 'EXIT'} or mnemonic in {'WARPSYNC.ALL', 'WARPSYNC.COLLECTIVE'}:
        if opcode in {'BRA', 'BSSY'} or mnemonic == 'WARPSYNC.COLLECTIVE':
            target = branch_target(word, pc)
        else:
            pass
        if opcode in {'BSSY', 'BSYNC'}:
            barrier_match = re.fullmatch(r'B(\d+)', operands[0]) if operands else None
            if barrier_match is None:
                raise ValueError(f'Unsupported {opcode} barrier at {pc:#x}: {assembly}')
            barrier = int(barrier_match[1])
            flow = 'reconverge'
        elif opcode == 'BRA':
            flow = 'branch'
            if opcode13(word) == BRA_UNIFORM_PRED_OPCODE:
                if ((predicate is not None and predicate not in DISABLED_GUARDS)
                        or mnemonic != 'BRA.U' or len(operands) != 2
                        or not re.fullmatch(r'!?UP[0-6]', operands[0])):
                    raise UnsupportedStaticDecodeError(f'Unsupported explicit-UP branch at {pc:#x}: {assembly}')
                predicate = predicate or operands[0]
            else:
                pass
        elif opcode == 'EXIT':
            flow = 'exit'
        elif mnemonic == 'WARPSYNC.COLLECTIVE':
            flow = 'warpsync'
        else:
            pass
    elif mnemonic in {'UCGABAR_ARV', 'UCGABAR_WAIT', 'CCTL.IVALL'}:
        # These exact no-operand forms retain their original ordering. They
        # neither name register results nor imply a scoreboard/tensor release.
        if operands or (predicate is not None and predicate not in DISABLED_GUARDS):
            raise UnsupportedStaticDecodeError(f'Unqualified cluster/cache form at {pc:#x}: {assembly}')
    elif mnemonic in GLOBAL_ADD_ATOMICS or mnemonic == 'QSPC.E.S':
        address = GLOBAL_ADDRESS if mnemonic in GLOBAL_ADD_ATOMICS else r'\[R\d+(?:[+-]0x[0-9a-fA-F]+)?\]'
        layout: tuple[str, ...] = ((PRED, GPR, address, VALUE_GPR) if mnemonic in GLOBAL_ADD_ATOMICS
                                   else (PRED, GPR, address))
        if len(operands) != len(layout) or not all(re.fullmatch(pattern, op) for pattern, op in zip(layout, operands)):
            raise UnsupportedStaticDecodeError(f'Unqualified predicate/data result at {pc:#x}: {assembly}')
        writes.update(re.findall(predicate_pattern, operands[0]))
        source_start = 2
    elif mnemonic in COPY_OPCODES:
        if (len(operands) not in (2, 3) or not re.fullmatch(SMEM_ADDRESS, operands[0])
                or not re.fullmatch(GLOBAL_ADDRESS, operands[1])
                or (len(operands) == 3 and not re.fullmatch('!?' + PRED, operands[2]))):
            raise UnsupportedStaticDecodeError(f'Unqualified async copy at {pc:#x}: {assembly}')
    elif mnemonic in {'MATCH.ANY', 'REDUX.OR'}:
        destination = GPR if mnemonic == 'MATCH.ANY' else 'U' + GPR
        if len(operands) != 2 or not re.fullmatch(destination, operands[0]) or not re.fullmatch(VALUE_GPR, operands[1]):
            raise UnsupportedStaticDecodeError(f'Unqualified warp operation at {pc:#x}: {assembly}')
    elif mnemonic in GLOBAL_ADD_REDUCTIONS or mnemonic in {'LD.E', 'ATOMS.CAST.SPIN'}:
        if mnemonic == 'LD.E':
            layout = (GPR, GLOBAL_ADDRESS)
        elif mnemonic == 'ATOMS.CAST.SPIN':
            layout = (GPR, SMEM_ADDRESS, VALUE_GPR, VALUE_GPR)
        else:
            layout = (GLOBAL_ADDRESS, VALUE_GPR)
        if len(operands) != len(layout) or not all(re.fullmatch(pattern, op) for pattern, op in zip(layout, operands)):
            raise UnsupportedStaticDecodeError(f'Unqualified memory operands at {pc:#x}: {assembly}')
    elif mnemonic in {'LDGDEPBAR', 'MEMBAR.ALL.GPU', 'ERRBAR', 'CGAERRBAR'}:
        if operands:
            raise UnsupportedStaticDecodeError(f'Unexpected barrier operands at {pc:#x}: {assembly}')
        else:
            pass
    elif mnemonic == 'STAS.128':
        if (len(operands) != 2 or not re.fullmatch(r'\[R\d+\.64\]', operands[0])
                or not re.fullmatch(r'R\d+', operands[1])):
            raise UnsupportedStaticDecodeError(f'Unqualified cluster-store form at {pc:#x}: {assembly}')
    elif mnemonic == 'SYNCS.ARRIVE.TRANS64.RED.A1T0':
        if (len(operands) != 3 or operands[0] != 'RZ' or operands[2] != 'RZ'
                or not re.fullmatch(r'\[(?:R\d+\+UR(?:\d+|Z)|UR\d+)\]', operands[1])):
            raise UnsupportedStaticDecodeError(f'Unqualified cluster-arrive form at {pc:#x}: {assembly}')
    elif opcode in {'HADD2', 'HMUL2'}:
        # Native packed register forms use one 32-bit GPR per operand. Half
        # selectors replicate a lane within that GPR, not a neighboring GPR.
        register_source = r'-?R(?:\d+|Z)(?:\.reuse)?(?:\.H0_H0|\.H1_H1)?'
        packed_literals = (len(operands) == 4 and re.fullmatch(register_source, operands[1])
                           and all(re.fullmatch(r'-?(?:0x[0-9a-fA-F]+|[0-9]+(?:\.[0-9]+)?)', part)
                                   for part in operands[2:]))
        registers = len(operands) == 3 and all(re.fullmatch(register_source, op) for op in operands[1:])
        if (mnemonic not in {'HADD2.F32', 'HMUL2.BF16_V2', 'HADD2.BF16_V2'} or not (registers or packed_literals)
                or not re.fullmatch(GPR, operands[0])):
            raise UnsupportedStaticDecodeError(f'Unqualified packed arithmetic form at {pc:#x}: {assembly}')
    elif opcode in PREDICATE_INPUT_FAMILIES or mnemonic in sm90.WARPGROUP_OPCODES or mnemonic in {
        'HMMA.16816.F32', 'HMMA.16816.F32.BF16', 'HMMA.16816.F32.F16',
        'SGXT', 'USGXT', 'SGXT.U32', 'USGXT.U32',
        'R2UR', 'BAR.ARV', 'BAR.SYNC', 'BAR.SYNC.DEFER_BLOCKING', 'MEMBAR.ALL.CTA', 'FENCE.VIEW.ASYNC.S',
        'DEPBAR.LE', 'NANOSLEEP.SYNCS', 'LD.E.STRONG.SM',
        'SYNCS.ARRIVE.TRANS64', 'SYNCS.ARRIVE.TRANS64.A1T0', 'SYNCS.ARRIVE.TRANS64.ART0', 'SYNCS.EXCH.64',
        'USETMAXREG.DEALLOC.CTAPOOL', 'PREEXIT',
    }:
        # PREEXIT is the dependent-task launch hint, not EXIT; keep fallthrough.
        # These forms have no implicit predicate destination. Reject a predicate
        # in an output position rather than treating a new form as a read.
        if operands and re.fullmatch(r'(?:UP|P)[0-6]', operands[0]):
            raise UnsupportedStaticDecodeError(f'Unmodeled predicate output at {pc:#x}: {assembly}')
    else:
        raise UnsupportedStaticDecodeError(f'Unsupported predicate/control semantics at {pc:#x}: {mnemonic}')
    reads.update(re.findall(predicate_pattern, ','.join(operands[source_start:])))
    if predicate in DISABLED_GUARDS:
        reads.clear()
        writes.clear()
    else:
        pass
    return PredicateInstruction(pc, word, assembly, frozenset(reads), frozenset(writes),
                                predicate, target, flow, mnemonic, barrier)


def encode_nop(control: Control) -> int:
    """Encode the NOP used only for required dependency retirement/padding."""
    return control.apply((7 << 12) | 0x918)
