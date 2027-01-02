"""Observed SM90 and SM120 register effects for conservative dependency analysis."""

from __future__ import annotations

import re
from dataclasses import replace

from .elf import Cubin
from . import (
    Instruction, PredicateInstruction, UnsupportedStaticDecodeError, arch_spec,
    decode_predicate_instruction, operand_registers,
)
from .common import (
    DISABLED_GUARDS, GPR, PREDICATE, VALUE_GPR, arithmetic_operands, matches_operands, split_instruction_guard,
)
from .opcodes import (
    ASYNC_TENSOR_FAMILIES,
    CARRY_FAMILIES,
    CCTL_EXTENDED_OPCODES,
    CCTL_PLAIN_OPCODES,
    COPY_OPCODES,
    FALLTHROUGH_FAMILIES,
    GLOBAL_ADD_ATOMICS,
    GLOBAL_ADD_REDUCTIONS,
    ORDINARY_CONTROL_FAMILIES,
    ORDINARY_STORE_FAMILIES,
    PHASE_CHECK_OPCODES,
    PREDICATE_BANK_FAMILIES,
    PREDICATE_PAIR_FAMILIES,
    QUALIFIED_CALL_RET_OPCODES,
    SCALAR_FAMILIES,
    STATIC_LOAD_FAMILIES,
)
from . import sm100
from .sm90 import wgmma_operand_widths

SCALAR_RESULTS = SCALAR_FAMILIES | {'HADD2', 'HMUL2', 'P2R'}
WIDE_SCALARS = frozenset({'UIADD3.64', 'MOV.64', 'UMOV.64', 'IADD.64'})
MATRIX_WIDTHS = {
    '16.M88': 1, '16.MT88': 1,
    '16.M88.2': 2, '16.MT88.2': 2,
    '16.M88.4': 4, '16.MT88.4': 4,
}

# Counts of 32-bit uniform registers per input. Source consumption does not
# establish completion. The 5D store packs a shared address with five coordinates.
TMA_WIDTHS = {
    'UTMALDG.2D': {0: 4, 1: 2}, 'UTMASTG.2D': {0: 3, 1: 2},
    'UTMALDG.4D': {0: 6, 1: 2}, 'UTMASTG.4D': {0: 5, 1: 2},
    'UTMAPF.L2.4D': {0: 4, 1: 2}, 'UTMASTG.5D': {0: 6, 1: 2},
    'UBLKCP.G.S': {0: 2}, 'UTMACCTL.PF': {0: 2},
    'UBLKPF.L2': {0: 2}, 'UBLKPF.L2.CACHE_HINT': {0: 2, 2: 2},
}

# Predicate effects are already known. All remaining explicit registers are inputs.
INPUT_ONLY_OPCODES = COPY_OPCODES | GLOBAL_ADD_REDUCTIONS | CCTL_PLAIN_OPCODES | {
    'ACQBULK', 'USETMAXREG.TRY_ALLOC.CTAPOOL', 'USETMAXREG.DEALLOC.CTAPOOL',
    'UCGABAR_ARV', 'UCGABAR_WAIT', 'CCTL.IVALL',
}
INPUT_ONLY_FAMILIES = ORDINARY_CONTROL_FAMILIES | PREDICATE_PAIR_FAMILIES | sm100.TMEM_ASYNC_FAMILIES | sm100.SYNC_MISC_FAMILIES | {
    'LDGDEPBAR', 'ERRBAR', 'CGAERRBAR', 'WARPSYNC', 'PREEXIT', 'NOP', 'YIELD',
    'ENDCOLLECTIVE', 'BAR', 'MEMBAR', 'FENCE', 'WARPGROUP', 'DEPBAR',
    'NANOSLEEP', 'UTMACMDFLUSH', 'R2P', 'PMTRIG', 'UTCBAR', 'UTCSTSWS',
}


def register_layout(row: PredicateInstruction, operands: list[str]) -> tuple[int | None, dict[int, int]]:
    """Return the GPR/UR destination index and the width of each multi-register operand."""
    mnemonic, family = row.opcode, row.family
    if re.fullmatch(r'(?:I2F\.[US]64(?:\.RP)?|F2I\.[US]64(?:\.TRUNC)?)', mnemonic):
        if not matches_operands(operands, GPR, VALUE_GPR):
            raise UnsupportedStaticDecodeError(f'Unqualified wide conversion: {row.text}')
        return 0, {1: 2} if family == 'I2F' else {0: 2}

    if family in SCALAR_RESULTS or family in CARRY_FAMILIES or family in {'R2UR', 'ELECT', 'SHFL', 'SGXT', 'USGXT'}:
        if (family in SCALAR_RESULTS and family not in {'SHF', 'USHF'} and mnemonic not in WIDE_SCALARS
                and set(mnemonic.split('.')) & {'64', '128', 'F64', 'S64', 'U64'}):
            raise UnsupportedStaticDecodeError(f'Unqualified wide scalar form: {mnemonic}')
        if family == 'UIADD3' and '.64' in mnemonic and mnemonic != 'UIADD3.64':
            raise ValueError(f'Unqualified uniform wide-add form: {mnemonic}')
        if family in CARRY_FAMILIES or family == 'R2UR':
            destination, source = arithmetic_operands(operands)
        else:
            destination = 1 if operands and PREDICATE.fullmatch(operands[0]) else 0
            source = destination + 1
        if '.WIDE' in mnemonic:
            return destination, {destination: 2, source + 2: 2}
        if mnemonic in WIDE_SCALARS:
            return destination, dict.fromkeys(range(destination, len(operands)), 2)
        return destination, {}

    if family in sm100.PAIRED_FP32_FAMILIES:
        widths = {0: 2}
        for idx in range(1, len(operands)):
            if '.F32x2' in operands[idx]:
                widths[idx] = 2
        return 0, widths

    if family in sm100.UMMA_FAMILIES:
        widths = {idx: 2 for idx, op in enumerate(operands) if 'gdesc[UR' in op}
        if len(operands) == 7 and family in {'UTCQMMA', 'UTCMXQMMA', 'UTCOMMA'}:
            widths[3] = 2
            widths[5] = 2
        return None, widths

    if family in {'UTCLDSWS', 'UTCATOMSWS'}:
        width = 2 if '.2CTA' in mnemonic else 1
        if family == 'UTCLDSWS':
            return 0, {0: width}
        dest = 1 if operands and PREDICATE.fullmatch(operands[0]) else 0
        widths = {idx: width for idx in range(dest, len(operands))}
        return dest, widths

    if family == 'LDTM':
        if len(operands) != 2:
            raise UnsupportedStaticDecodeError(f'Unqualified LDTM form: {row.text}')
        return 0, {0: sm100.tmem_vector_words(mnemonic)}

    if family == 'STTM':
        if len(operands) != 2:
            raise UnsupportedStaticDecodeError(f'Unqualified STTM form: {row.text}')
        return None, {1: sm100.tmem_vector_words(mnemonic)}

    if family in {'USTGR', 'UREDGR'}:
        data_words = 2 if ('.64' in mnemonic or '.U64' in mnemonic) else 1
        return None, {0: 2, 1: data_words}

    if family == 'UMEMSETS':
        return None, {}

    if family == 'HMMA':
        if not matches_operands(operands, GPR, VALUE_GPR, VALUE_GPR, VALUE_GPR):
            raise UnsupportedStaticDecodeError(f'Unqualified HMMA fragment layout: {row.text}')
        return 0, {0: 4, 1: 4, 2: 2, 3: 4}
    if family in ASYNC_TENSOR_FAMILIES:
        return 0, wgmma_operand_widths(row.pc, mnemonic, operands)

    if mnemonic in GLOBAL_ADD_ATOMICS or mnemonic == 'QSPC.E.S':
        return 1, {2: 2} if mnemonic == 'QSPC.E.S' else {}
    if mnemonic in {'ATOMS.CAST.SPIN', 'MATCH.ANY', 'REDUX.OR'}:
        return 0, {}
    if family == 'VOTEU':
        return (0 if operands[0].startswith('UR') else None), {}
    if family == 'BRX':
        return None, {0: 2}

    load = family in STATIC_LOAD_FAMILIES or mnemonic in {'LD.E', 'LD.E.STRONG.SM'}
    if load or family in ORDINARY_STORE_FAMILIES or mnemonic == 'STAS.128':
        suffix = mnemonic.partition('.')[2]
        if family in {'LDL', 'STL'} and mnemonic != 'LDL.LU' and suffix not in ('', '64', 'S8', 'U8', 'S16', 'U16'):
            raise UnsupportedStaticDecodeError(f'Unqualified local-memory form: {mnemonic}')
        if family in {'LDSM', 'STSM'}:
            if suffix not in MATRIX_WIDTHS:
                operation = 'load' if load else 'store'
                raise ValueError(f'Unqualified matrix-{operation} form: {mnemonic}')
            width = MATRIX_WIDTHS[suffix]
        elif family in {'CS2R', 'CS2UR'}:
            width = 1 if '.32' in mnemonic else 2
        else:
            width = 4 if '.128' in mnemonic else 2 if '.64' in mnemonic else 1
        if load:
            return 0, {0: width}
        if mnemonic.startswith('STG.E') and re.fullmatch(r'\[RZ\.U32\+UR[0-9]+(?:\+0x[0-9a-f]+)?\]', operands[0]):
            return None, {0: 2, 1: width}
        return None, {1: width}

    if family == 'SYNCS':
        if mnemonic in PHASE_CHECK_OPCODES:
            return None, {}
        if mnemonic not in {
            'SYNCS.EXCH.64', 'SYNCS.ARRIVE.TRANS64', 'SYNCS.ARRIVE.TRANS64.A1T0',
            'SYNCS.ARRIVE.TRANS64.ART0', 'SYNCS.ARRIVE.TRANS64.RED.A1T0', 'SYNCS.ARRIVE.TRANS64.RED.A0TR',
        }:
            raise ValueError(f'Unqualified barrier form: {mnemonic}')
        if operands[0] not in {'RZ', 'URZ'}:
            raise ValueError(f'Unqualified barrier return operand at {row.pc:#x}')
        return None, {2: 2} if mnemonic == 'SYNCS.EXCH.64' else {}
    if mnemonic in TMA_WIDTHS:
        if mnemonic in {'UTMAPF.L2.4D', 'UTMASTG.5D'} and not matches_operands(operands, r'\[UR\d+\]', r'\[UR\d+\]'):
            operation = 'prefetch' if family == 'UTMAPF' else 'store'
            raise ValueError(f'Unqualified tensor-{operation} operands at {row.pc:#x}: {row.text}')
        return None, TMA_WIDTHS[mnemonic]
    if mnemonic in CCTL_EXTENDED_OPCODES:
        return None, {0: 2}
    if family in INPUT_ONLY_FAMILIES or mnemonic in INPUT_ONLY_OPCODES:
        return None, {}
    raise UnsupportedStaticDecodeError(f'Unqualified register-effects instruction at {row.pc:#x}: {mnemonic}')


def decode_register_instruction(pc: int, word: int, text: str) -> Instruction:
    """Add GPR and uniform register tuples to the shared predicate and control effects."""
    row = decode_predicate_instruction(pc, word, text)
    # A symbol in a relocated target can look like a register. Only RET reads an address pair.
    writes: set[str] = set()
    if row.opcode == 'CALL.REL.NOINC':
        reads: set[str] = set()
    elif row.opcode == 'RET.REL.NODEC':
        address = re.fullmatch(r'(R\d+)\s+`\([^()]+\)', row.text.partition(row.opcode)[2].strip())
        if address is None:
            raise UnsupportedStaticDecodeError(f'Unqualified return address: {row.text}')
        reads = operand_registers(address[1], 2)
    else:
        reads = set()
        operands = row.operands
        destination, widths = register_layout(row, operands)
        if destination is not None and destination >= len(operands):
            raise ValueError(f'Missing register destination at {pc:#x}: {row.text}')
        for index, operand in enumerate(operands):
            registers = operand_registers(operand, widths.get(index, 1))
            access = writes if index == destination else reads
            access.update(reg for reg in registers if reg.startswith(('R', 'UR')))
    if row.predicate in DISABLED_GUARDS:
        reads.clear()
        writes.clear()
    else:
        reads.update(row.reads)
        writes.update(row.writes)
    return Instruction(pc, word, row.text, frozenset(reads), frozenset(writes),
                       row.predicate, row.target, row.flow, row.opcode, row.barrier)


def parse_listing(image: Cubin, listing: str) -> list[Instruction]:
    """Join nvdisasm observations to the original machine words, in PC order."""
    _, marker, body = listing.partition(f'.text.{image.kernel}:')
    if not marker:
        raise ValueError('Disassembly does not contain the selected function')
    section = body.partition('//---------------------')[0]
    declared = image.indirect_targets()
    rows: list[Instruction] = []
    for match in re.finditer(r'/\*([0-9a-fA-F]+)\*/\s+([^;]+);', section):
        pc = int(match[1], 16)
        word = int.from_bytes(image.text[pc:pc + 16], 'little')
        row = decode_register_instruction(pc, word, ' '.join(match[2].split()))
        rows.append(replace(row, indirect_targets=declared[pc]) if pc in declared else row)
    if {row.pc for row in rows if row.opcode == 'BRX'} != declared.keys():
        raise ValueError('BRX instructions require matching declared indirect targets')
    if [row.pc for row in rows] != list(range(0, len(image.text), 16)):
        raise ValueError('Disassembly does not describe every selected instruction exactly once')
    return rows


def life_columns(lines: list[str]) -> tuple[list[dict[int, str]], int]:
    """Map character positions in each nvdisasm bank to registers and locate the last visible UR."""
    prefixes = {'GPR': 'R', 'PRED': 'P', 'UGPR': 'UR', 'UPRED': 'UP'}
    names = next((line.partition('//')[2].split('|')[1:-1] for line in lines
                  if 'GPR' in line and '|' in line.partition('//')[2]), [])
    banks = [name.strip() for name in names]
    if not banks or any(name not in prefixes for name in banks):
        raise ValueError(f'Unsupported native life table banks: {banks}')
    header = next((line.partition('//')[2].split('|')[1:-1] for line in lines
                   if re.search(r'//\s*\|\s*#\s+0\b', line)), [])
    if len(header) != len(banks):
        raise ValueError('Native life table has missing bank columns')
    columns: list[dict[int, str]] = []
    for bank, labels in zip(banks, header, strict=True):
        registers: dict[int, str] = {}
        for number, match in enumerate(re.finditer(r'\d+', labels)):
            if int(match[0]) != number:
                raise ValueError('Native life table has non-contiguous bank columns')
            # State characters align with the last digit, including R10 and above.
            registers[match.end() - 1] = f'{prefixes[bank]}{number}'
        columns.append(registers)
    last_ur = len(columns[banks.index('UGPR')]) - 1 if 'UGPR' in banks else -1
    return columns, last_ur


def parse_life_listing(image: Cubin, listing: str) -> list[Instruction]:
    """Combine NVIDIA life ranges with PR masks and control transfers from the original words."""
    section = re.search(r'^[ \t]*\.section\s+\.text\.' + re.escape(image.kernel) + r',', listing, re.MULTILINE)
    if section is None:
        raise ValueError('Native life listing does not contain the selected function')
    lines = listing[section.end():].partition('//---------------------')[0].splitlines()
    columns, last_ur = life_columns(lines)
    life_cap = arch_spec(image.arch).nvdisasm_ugpr_life_cap
    capped_urs = life_cap is not None and 0 <= last_ur <= life_cap
    declared = image.indirect_targets()
    rows: list[Instruction] = []
    for line in lines:
        match = re.match(r'\s*/\*([0-9a-f]+)\*/\s+([^;]+);\s+//(.*)$', line)
        if match is None:
            continue
        pc = int(match[1], 16)
        assembly = ' '.join(match[2].split())
        banks = match[3].split('|')[1:-1]
        if len(banks) != len(columns) or pc != len(rows) * 16 or pc + 16 > len(image.text):
            raise ValueError('Every native instruction must match the bank header at its exact body PC')

        explicit = set(re.findall(r'\b(?:UR|UP|R|P)[0-9]+\b', assembly))
        if capped_urs:
            # CUDA 13.2 can stop at UR62 on SM120. Protect every explicit UR beyond that column.
            reads = {reg for reg in explicit if reg.startswith('UR') and int(reg[2:]) > last_ur}
            writes = reads.copy()
        else:
            reads, writes = set(), set()
        for bank, registers in zip(banks, columns, strict=True):
            if registers and len(bank) <= next(reversed(registers)):
                raise ValueError(f'Truncated native life table bank at {pc:#x}')
            for position, register in registers.items():
                match bank[position]:
                    case ' ' | ':':
                        continue
                    case 'v':
                        reads.add(register)
                    case '^':
                        writes.add(register)
                    case 'x':
                        reads.add(register)
                        writes.add(register)
                    case state:
                        raise ValueError(f'Unqualified native life state {state!r} at {pc:#x}')

        predicate, body = split_instruction_guard(assembly)
        mnemonic = body.partition(' ')[0]
        family = mnemonic.partition('.')[0]
        word = int.from_bytes(image.text[pc:pc + 16], 'little')
        if predicate in DISABLED_GUARDS:
            reads.clear()
            writes.clear()
        elif family in PREDICATE_BANK_FAMILIES:
            # PRED may be blank for implicit PR masks. Unknown UPR transfers must still fail.
            effects = decode_predicate_instruction(pc, word, assembly)
            reads.update(effects.reads)
            writes.update(effects.writes)
        if predicate not in DISABLED_GUARDS and not explicit <= reads | writes:
            raise ValueError(f'Native life table omits an explicit operand at {pc:#x}')

        if (family in ORDINARY_CONTROL_FAMILIES or mnemonic in QUALIFIED_CALL_RET_OPCODES
                or mnemonic == 'WARPSYNC.COLLECTIVE'):
            control = decode_predicate_instruction(pc, word, assembly)
            indirect = declared.get(pc, ())
            if family == 'BRX' and not indirect:
                raise ValueError(f'Indirect branch at {pc:#x} is missing EIATTR 0x34 targets')
            rows.append(Instruction(pc, word, assembly, frozenset(reads), frozenset(writes),
                                    control.predicate, control.target, control.flow, control.opcode,
                                    control.barrier, indirect))
        elif family in FALLTHROUGH_FAMILIES:
            rows.append(Instruction(pc, word, assembly, frozenset(reads), frozenset(writes),
                                    predicate, None, 'fallthrough', mnemonic))
        else:
            raise ValueError(f'Unqualified control/effect family in native life input at {pc:#x}: {mnemonic}')
    if not rows:
        raise ValueError('Native life input is empty')
    if not declared.keys() <= {row.pc for row in rows if row.family == 'BRX'}:
        raise ValueError('EIATTR 0x34 references a non-BRX PC in native life input')

    # nvdisasm omits terminal alignment NOPs. Verify each omitted word before assigning empty effects.
    for pc in range(len(rows) * 16, len(image.text), 16):
        word = int.from_bytes(image.text[pc:pc + 16], 'little')
        if word & ((1 << 105) - 1) != 0x7918:
            raise ValueError(f'Unannotated non-NOP body word at {pc:#x}')
        rows.append(Instruction(pc, word, 'NOP', frozenset(), frozenset(), None, None, 'fallthrough', 'NOP'))
    return rows
