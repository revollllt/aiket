"""Observed SM90 control words, branch fields and explicit predicate effects.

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
import re


class UnsupportedStaticDecodeError(ValueError):
    """Static decoding lacks a qualified model for this instruction form."""


@dataclass(frozen=True)
class Control:
    stall: int = 13
    yield_flag: bool = True
    write_barrier: int = 7
    read_barrier: int = 7
    wait_mask: int = 0
    reuse: int = 0

    @classmethod
    def from_word(cls, word: int) -> "Control":
        control = (word >> 105) & 0x1FFFFF
        return cls(control & 15, not bool(control & 16), (control >> 5) & 7,
                   (control >> 8) & 7, (control >> 11) & 63, (control >> 17) & 15)

    def apply(self, word: int) -> int:
        if not 0 <= self.stall <= 15:
            raise ValueError(f'OPEX stall out of 4-bit range: {self.stall}')
        if not 0 <= self.write_barrier <= 7 or not 0 <= self.read_barrier <= 7:
            raise ValueError(f'OPEX barrier out of 3-bit range: wb={self.write_barrier}, rb={self.read_barrier}')
        if not 0 <= self.wait_mask <= 63:
            raise ValueError(f'OPEX wait_mask out of 6-bit range: {self.wait_mask}')
        if not 0 <= self.reuse <= 15:
            raise ValueError(f'OPEX reuse out of 4-bit range: {self.reuse}')
        if not self.yield_flag and not 1 <= self.stall <= 11:
            raise ValueError("SM90 no-yield OPEX only accepts stalls 1 through 11")
        else:
            pass
        control = (self.stall | (int(not self.yield_flag) << 4)
                   | (self.write_barrier << 5) | (self.read_barrier << 8)
                   | (self.wait_mask << 11) | (self.reuse << 17))
        return (word & ~(((1 << 21) - 1) << 105)) | (control << 105)


@dataclass(frozen=True)
class Instruction:
    pc: int
    word: int
    text: str
    reads: frozenset[str]
    writes: frozenset[str]
    predicate: str | None
    target: int | None
    flow: str
    opcode: str
    barrier: int | None = None
    indirect_targets: tuple[int, ...] = ()


@dataclass(frozen=True)
class PredicateInstruction:
    """Predicate/control projection; never a source of GPR allocation facts."""

    pc: int
    word: int
    text: str
    reads: frozenset[str]
    writes: frozenset[str]
    predicate: str | None
    target: int | None
    flow: str
    opcode: str
    barrier: int | None = None
    indirect_targets: tuple[int, ...] = ()




def branch_target(word: int, pc: int) -> int:
    opcode = word & 0xFFF
    if opcode == 0x945:
        displacement = (word >> 32) & 0xFFFFFFFF
        displacement -= (1 << 32) if displacement & (1 << 31) else 0
        return pc + 16 + displacement
    if opcode not in (0x947, 0x547, 0x348):
        raise ValueError(f"Unsupported direct-control encoding 0x{opcode:x}")
    displacement = ((word >> 16) & 255) | (((word >> 34) & ((1 << 48) - 1)) << 8)
    displacement -= (1 << 56) if displacement & (1 << 55) else 0
    return pc + 16 + 4 * displacement


def relocate_branch(word: int, old_pc: int, new_pc: int, new_target: int) -> int:
    if (old_pc | new_pc | new_target) & 15:
        raise ValueError("SM90 instruction addresses must be 16-byte aligned")
    displacement = new_target - new_pc - 16
    opcode = word & 0xFFF
    if opcode == 0x945:
        if not -(1 << 31) <= displacement < (1 << 31):
            raise ValueError("BSSY displacement exceeds its signed 32-bit field")
        return (word & ~(0xFFFFFFFF << 32)) | ((displacement & 0xFFFFFFFF) << 32)
    if opcode not in (0x947, 0x547, 0x348):
        raise ValueError(f"Unsupported direct-control encoding 0x{opcode:x}")
    encoded = displacement // 4
    if not -(1 << 55) <= encoded < (1 << 55):
        raise ValueError("Direct branch displacement exceeds its signed field")
    encoded &= (1 << 56) - 1
    mask = (255 << 16) | (((1 << 48) - 1) << 34)
    return (word & ~mask) | ((encoded & 255) << 16) | ((encoded >> 8) << 34)


def brx_base(word: int, pc: int) -> int:
    """Base added to the Rpair in the observed aligned, plain SM90 BRX form.

    CUDA13.1 FM2 emits opcode949 with no INC/DEC or explicit predicate operand.
    Bit33 has an additional immediate meaning in the reverse-engineered BRX
    map; qualify only the observed zero-bit, 16-byte-aligned form here.
    """
    if (word & 0xFFF != 0x949 or (word >> 32) & 3 or (word >> 85) & 3
            or (word >> 87) & 15 != 7 or (word >> 24) & 255 >= 254
            or (word >> 24) & 1):
        raise ValueError('Unsupported plain BRX encoding')
    displacement = ((word >> 16) & 255) | (((word >> 34) & ((1 << 48) - 1)) << 8)
    displacement -= (1 << 56) if displacement & (1 << 55) else 0
    if pc % 16 or displacement % 4:
        raise ValueError('BRX requires the qualified 16-byte-aligned displacement')
    return pc + 16 + 4 * displacement


def relocate_brx(word: int, old_pc: int, new_pc: int, new_base: int) -> int:
    """Relocate a qualified plain SM90 BRX so its runtime base equals new_base."""
    brx_base(word, old_pc)
    if (old_pc | new_pc | new_base) & 15:
        raise ValueError('SM90 BRX addresses and base must be 16-byte aligned')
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
    """Decode PC-relative target of SM90 CALL.REL.NOINC (opcode 0x944)."""
    if (word & 0xFFF) != 0x944 or pc % 16:
        raise ValueError(f'Unsupported CALL.REL encoding 0x{word & 0xFFF:x} at {pc:#x}')
    displacement = ((word >> 16) & 255) | (((word >> 34) & ((1 << 48) - 1)) << 8)
    displacement -= (1 << 56) if displacement & (1 << 55) else 0
    if displacement % 4:
        raise ValueError(f'CALL.REL target is not 16-byte aligned at {pc:#x}')
    return pc + 16 + 4 * displacement


def relocate_call_rel(word: int, old_pc: int, new_pc: int, new_target: int) -> int:
    """Relocate a qualified SM90 CALL.REL.NOINC to new_target."""
    call_rel_target(word, old_pc)
    if (old_pc | new_pc | new_target) & 15:
        raise ValueError('SM90 CALL.REL addresses must be 16-byte aligned')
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
    """Decode PC-relative base of SM90 RET.REL.NODEC (opcode 0x950)."""
    if (word & 0xFFF) != 0x950 or pc % 16:
        raise ValueError(f'Unsupported RET.REL encoding 0x{word & 0xFFF:x} at {pc:#x}')
    displacement = ((word >> 16) & 255) | (((word >> 34) & ((1 << 48) - 1)) << 8)
    displacement -= (1 << 56) if displacement & (1 << 55) else 0
    if displacement % 4:
        raise ValueError(f'RET.REL base is not 16-byte aligned at {pc:#x}')
    return pc + 16 + 4 * displacement


def relocate_ret_rel(word: int, old_pc: int, new_pc: int, new_base: int) -> int:
    """Relocate a qualified SM90 RET.REL.NODEC so its runtime base equals new_base."""
    ret_rel_base(word, old_pc)
    if (old_pc | new_pc | new_base) & 15:
        raise ValueError('SM90 RET.REL addresses and base must be 16-byte aligned')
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
    """Relocate the 32-bit immediate operand of SM90 MOV Rd, imm32 (opcode 0x802)."""
    if (word & 0xFFF) != 0x802:
        raise ValueError(f'Expected SM90 MOV imm32 opcode 0x802; got 0x{word & 0xFFF:x}')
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

# Shared by CFG discovery and the native life-table reader. WARPSYNC.COLLECTIVE
# has a direct target and must be decoded separately.
FALLTHROUGH_FAMILIES = frozenset({
    'ACQBULK', 'AL2P', 'ARRIVES', 'ATOM', 'ATOMG', 'ATOMS', 'BAR', 'BFE', 'BFI', 'BMOV', 'BPT', 'BREV',
    'CCTL', 'CCTLL', 'CGAERRBAR', 'CS2R', 'CS2UR', 'DADD', 'DEPBAR', 'DFMA',
    'DMMA', 'DMUL', 'DSETP', 'ELECT', 'ENDCOLLECTIVE', 'ERRBAR', 'F2F',
    'F2FP', 'F2I', 'F2IP', 'FADD', 'FADD2', 'FCHK', 'FENCE', 'FFMA', 'FLO',
    'FMNMX', 'FMUL', 'FSEL', 'FSETP', 'HADD2', 'HFMA2', 'HGMMA', 'HMMA',
    'HMUL2', 'HSETP2', 'I2F', 'I2FP', 'IABS', 'IADD', 'IADD3', 'IDP', 'IMAD', 'IMMA',
    'ISETP', 'LD', 'LDC', 'LDCU', 'LDG', 'LDGDEPBAR', 'LDGSTS', 'LDL', 'LDS',
    'LDSM', 'LEA', 'LOP3', 'MATCH', 'MEMBAR', 'MOV', 'MOVM', 'MUFU',
    'NANOSLEEP', 'NOP', 'P2R', 'PLOP3', 'PMTRIG', 'POPC', 'PREEXIT', 'PRMT', 'QGMMA', 'QMMA',
    'QSPC', 'R2P', 'R2UR', 'RED', 'REDG', 'REDUX', 'REDUXU', 'RPCMOV', 'S2R', 'S2UR', 'SEL', 'SGXT',
    'SHF', 'SHFL', 'ST', 'STAS', 'STG', 'STL', 'STS', 'STSM', 'SYNCS', 'UBLKCP',
    'UBLKPF', 'UBLKRED', 'UBREV', 'UCGABAR_ARV', 'UCGABAR_WAIT', 'UF2I', 'UFLO', 'UFMUL',
    'UFSEL', 'UFSETP', 'UGETNEXTWORKID', 'UI2F', 'UI2FP',
    'UIADD3', 'UIMAD', 'UISETP', 'ULDC', 'ULEA', 'ULOP3', 'UMOV', 'UP2UR',
    'UPLOP3', 'UPOPC', 'UPRMT', 'UR2P', 'USEL', 'USETMAXREG', 'USGXT', 'USHF',
    'UTMACCTL', 'UTMACMDFLUSH', 'UTMALDG', 'UTMAPF', 'UTMAREDG', 'UTMASTG', 'UVIMNMX',
    'VIADD', 'VIADDMNMX', 'VIMNMX', 'VOTE', 'VOTEU', 'WARPGROUP',
    'WARPSYNC', 'YIELD',
})

# Only these verified SM90 layouts have qualified register effects.
GPR = r'R(?:\d+|Z)'
VALUE_GPR = GPR + r'(?:\.reuse)?'
SMEM_ADDRESS = r'\[R(?:\d+|Z)(?:[+-]0x[0-9a-fA-F]+)?\]'
GLOBAL_ADDRESS = r'desc\[UR\d+\]\[R\d+\.64(?:[+-]0x[0-9a-fA-F]+)?\]'
PRED = r'P(?:[0-6]|T)'
GLOBAL_ADD_ATOMICS = frozenset({'ATOM.E.ADD.BF16x2.RN.STRONG.GPU', 'ATOMG.E.ADD.STRONG.GPU'})
GLOBAL_ADD_REDUCTIONS = frozenset({'REDG.E.ADD.S32.STRONG.GPU', 'REDG.E.ADD.STRONG.GPU'})
COPY_OPCODES = frozenset(f'LDGSTS.E{bypass}{cache}.128{zfill}'
                         for bypass in ('', '.BYPASS') for cache in ('', '.LTC64B', '.LTC128B', '.LTC256B')
                         for zfill in ('', '.ZFILL'))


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
    """Decode supported SM90 predicate effects without claiming GPR/async liveness.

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
            barrier = int(re.fullmatch(r'B(\d+)', operands[0]).group(1))
            flow = 'reconverge'
        elif opcode == 'BRA':
            flow = 'branch'
            if word & 0xFFF == 0x547:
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
        layout = (PRED, GPR, address, VALUE_GPR) if mnemonic in GLOBAL_ADD_ATOMICS else (PRED, GPR, address)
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
    elif opcode in {
        'S2R', 'S2UR', 'CS2R', 'CS2UR', 'MOV', 'UMOV', 'SEL', 'USEL', 'FSEL', 'UFSEL', 'PRMT', 'UPRMT',
        'SHF', 'USHF', 'IADD', 'VIADD', 'VIADDMNMX', 'VIMNMX', 'UVIMNMX', 'FFMA', 'HFMA2', 'FMUL', 'UFMUL', 'FADD',
        'FMNMX', 'F2FP', 'F2I', 'UF2I', 'I2F', 'UI2F', 'I2FP', 'UI2FP', 'IABS', 'MUFU', 'LDC', 'LDCU', 'ULDC', 'LDS', 'LDSM',
        'LDG', 'LDL', 'ST', 'STG', 'STL', 'STS', 'STSM', 'HGMMA', 'QGMMA', 'NOP', 'YIELD', 'ENDCOLLECTIVE', 'PMTRIG',
        'UTMACCTL', 'UTMACMDFLUSH', 'UTMALDG', 'UTMAPF', 'UTMASTG', 'UBLKCP', 'ACQBULK',
    } or mnemonic in {
        'HMMA.16816.F32', 'HMMA.16816.F32.BF16', 'HMMA.16816.F32.F16',
        'SGXT', 'USGXT', 'SGXT.U32', 'USGXT.U32',
        'R2UR', 'BAR.ARV', 'BAR.SYNC.DEFER_BLOCKING', 'MEMBAR.ALL.CTA', 'FENCE.VIEW.ASYNC.S',
        'DEPBAR.LE', 'WARPGROUP.ARRIVE', 'WARPGROUP.DEPBAR.LE', 'NANOSLEEP.SYNCS', 'LD.E.STRONG.SM',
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
    """Encode the SM90 NOP used only for required dependency retirement/padding."""
    return control.apply((7 << 12) | 0x918)
