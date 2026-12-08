"""Observed SM90 register effects for conservative dependency analysis."""

from __future__ import annotations

from dataclasses import replace

import re

from .elf import Cubin
from .isa import Instruction, UnsupportedStaticDecodeError, arch_spec, decode_predicate_instruction, operand_registers
from .isa.sm90 import (COPY_OPCODES, DISABLED_GUARDS, GLOBAL_ADD_ATOMICS, GLOBAL_ADD_REDUCTIONS,
                       GPR, VALUE_GPR, split_instruction_guard)


def decode_register_instruction(pc: int, word: int, text: str) -> Instruction:
    projection = decode_predicate_instruction(pc, word, text)
    body = re.sub(r'^@\S+\s+', '', projection.text)
    mnemonic, _, operand_text = body.partition(' ')
    opcode = mnemonic.split('.')[0]
    operands = [operand.strip() for operand in operand_text.split(',') if operand.strip()]
    reads, writes = set(projection.reads), set(projection.writes)
    source_start = 0
    widths: dict[int, int] = {}
    scalar = {'S2R', 'S2UR', 'MOV', 'UMOV', 'SEL', 'USEL', 'FSEL', 'UFSEL', 'PRMT', 'UPRMT',
              'SHF', 'USHF', 'IADD', 'VIADD', 'VIADDMNMX', 'VIMNMX', 'UVIMNMX', 'FFMA', 'HFMA2', 'HADD2', 'HMUL2',
              'FMUL', 'UFMUL', 'FADD', 'FMNMX', 'F2FP', 'F2I', 'UF2I', 'I2F', 'UI2F', 'I2FP', 'UI2FP', 'IABS', 'MUFU', 'P2R'}
    arithmetic = {'IADD3', 'UIADD3', 'IMAD', 'UIMAD', 'LEA', 'ULEA', 'LOP3', 'ULOP3', 'R2UR'}
    wide_conversion = re.fullmatch(r'(?:I2F\.[US]64(?:\.RP)?|F2I\.[US]64(?:\.TRUNC)?)', mnemonic)
    if wide_conversion or mnemonic in {'MOV.64', 'UMOV.64', 'IADD.64'}:
        pass
    elif opcode in scalar and opcode not in {'SHF', 'USHF'} and set(mnemonic.split('.')) & {'64', '128', 'F64', 'S64', 'U64'}:
        raise UnsupportedStaticDecodeError(f'Unqualified wide scalar form: {mnemonic}')
    else:
        pass
    if opcode == 'UIADD3' and '.64' in mnemonic and mnemonic != 'UIADD3.64':
        raise ValueError(f'Unqualified uniform wide-add form: {mnemonic}')
    else:
        pass
    if (opcode in {'LDL', 'STL'} and mnemonic != 'LDL.LU'
            and mnemonic.partition('.')[2] not in ('', '64', 'S8', 'U8', 'S16', 'U16')):
        raise UnsupportedStaticDecodeError(f'Unqualified local-memory form: {mnemonic}')
    else:
        pass
    if wide_conversion:
        if len(operands) != 2 or not re.fullmatch(GPR, operands[0]) or not re.fullmatch(VALUE_GPR, operands[1]):
            raise UnsupportedStaticDecodeError(f'Unqualified wide conversion: {projection.text}')
        writes.update(operand_registers(operands[0], 2 if opcode == 'F2I' else 1))
        source_start = 1
        widths[1] = 2 if opcode == 'I2F' else 1
    elif mnemonic in GLOBAL_ADD_ATOMICS or mnemonic == 'QSPC.E.S':
        writes.update(operand_registers(operands[1]))
        source_start = 2
        widths[2] = 2 if mnemonic == 'QSPC.E.S' else 1
    elif mnemonic in COPY_OPCODES or mnemonic in GLOBAL_ADD_REDUCTIONS:
        pass  # All explicit registers are inputs, including both address components.
    elif mnemonic == 'ATOMS.CAST.SPIN':
        writes.update(operand_registers(operands[0]))
        source_start = 1
    elif opcode == 'HMMA':
        if (len(operands) != 4 or not re.fullmatch(GPR, operands[0])
                or not all(re.fullmatch(VALUE_GPR, op) for op in operands[1:])):
            raise UnsupportedStaticDecodeError(f'Unqualified HMMA fragment layout: {projection.text}')
        writes.update(operand_registers(operands[0], 4))
        source_start = 1
        widths = {1: 4, 2: 2, 3: 4}
    elif mnemonic == 'RET.REL.NODEC':
        if not re.fullmatch(r'R\d+\s+`\([^()]+\)', operand_text):
            raise UnsupportedStaticDecodeError(f'Unqualified return address: {projection.text}')
        reads.update(operand_registers(operand_text.split()[0], 2))
        source_start = len(operands)
    elif mnemonic == 'CALL.REL.NOINC':
        source_start = len(operands)  # The direct target is a relocation, not a register.
    elif opcode in scalar | arithmetic | {'ELECT', 'SHFL', 'SGXT', 'USGXT'}:
        destination = 1 if re.fullmatch(r'(?:UP|P)(?:[0-6]|T)', operands[0]) else 0
        width = 2 if '.WIDE' in mnemonic or mnemonic in {'UIADD3.64', 'MOV.64', 'UMOV.64', 'IADD.64'} else 1
        writes.update(operand_registers(operands[destination], width))
        source_start = destination + 1
        while source_start < len(operands) and re.fullmatch(r'(?:UP|P)(?:[0-6]|T)', operands[source_start]) and opcode in arithmetic:
            source_start += 1
        if '.WIDE' in mnemonic:
            widths[source_start + 2] = 2
        elif mnemonic in {'UIADD3.64', 'MOV.64', 'UMOV.64', 'IADD.64'}:
            widths.update({index: 2 for index in range(source_start, len(operands))})
        else:
            pass
    elif opcode in {'LDC', 'LDCU', 'ULDC', 'LDG', 'LDL', 'LDS', 'LDSM', 'CS2R', 'CS2UR'} or mnemonic in {'LD.E', 'LD.E.STRONG.SM'}:
        if opcode == 'LDSM':
            ldsm_widths = {
                'LDSM.16.M88': 1, 'LDSM.16.MT88': 1,
                'LDSM.16.M88.2': 2, 'LDSM.16.MT88.2': 2,
                'LDSM.16.M88.4': 4, 'LDSM.16.MT88.4': 4,
            }
            if mnemonic not in ldsm_widths:
                raise ValueError(f'Unqualified matrix-load form: {mnemonic}')
            else:
                width = ldsm_widths[mnemonic]
        elif opcode in {'CS2R', 'CS2UR'}:
            width = 1 if '.32' in mnemonic else 2
        else:
            width = 4 if '.128' in mnemonic else 2 if '.64' in mnemonic else 1
        writes.update(operand_registers(operands[0], width))
        source_start = 1
    elif opcode in {'ST', 'STG', 'STL', 'STS', 'STSM'} or mnemonic == 'STAS.128':
        if opcode == 'STSM':
            stsm_widths = {
                'STSM.16.M88': 1, 'STSM.16.MT88': 1,
                'STSM.16.M88.2': 2, 'STSM.16.MT88.2': 2,
                'STSM.16.M88.4': 4, 'STSM.16.MT88.4': 4,
            }
            if mnemonic not in stsm_widths:
                raise ValueError(f'Unqualified matrix-store form: {mnemonic}')
            else:
                widths[1] = stsm_widths[mnemonic]
        else:
            widths[1] = 4 if '.128' in mnemonic else 2 if '.64' in mnemonic else 1
        if mnemonic.startswith('STG.E') and re.fullmatch(r'\[RZ\.U32\+UR[0-9]+(?:\+0x[0-9a-f]+)?\]', operands[0]):
            widths[0] = 2
        else:
            pass
    elif opcode in {'HGMMA', 'QGMMA'}:
        # SM90 nvdisasm omits the input-type suffix for the native FP16 form.
        # Both 16-bit inputs use the same register/descriptor tuple widths.
        shape = re.fullmatch(r'HGMMA\.64x(64|128|192|256)x16\.F32(?:\.BF16)?', mnemonic)
        # PTX m64nNk32 F32 fragments have N/2 registers, N = 8..256 by 8.
        # The shared/shared SASS form combines both 64-bit descriptors.
        fp8_shape = re.fullmatch(r'QGMMA\.64x([0-9]+)x32\.F32\.E4M3\.E4M3', mnemonic)
        if mnemonic == 'HGMMA.64x8x16.F16' and operands == ['RZ', 'gdesc[URZ]', 'RZ', '!UPT', 'gsb0']:
            # Observed CUDA13.1 lowering of explicit commit_group() when a
            # marker separates the last real MMA from the commit. Math is
            # disabled and every explicit operand is zero; gsb0 still commits
            # the preceding group in the independent tensor-hold projection.
            accumulator_width = 2
        elif fp8_shape is not None and int(fp8_shape.group(1)) in range(8, 257, 8):
            if not operands[1].startswith('gdesc['):
                raise ValueError(f'Unqualified FP8 register-A operand at {pc:#x}')
            accumulator_width = int(fp8_shape.group(1)) // 2
        elif shape is not None:
            accumulator_width = int(shape.group(1)) // 2
        else:
            raise ValueError(f'Unqualified tensor operand shape: {mnemonic}')
        writes.update(operand_registers(operands[0], accumulator_width))
        source_start = 1
        descriptor_index = 1 if operands[1].startswith('gdesc[') else 2
        widths[descriptor_index] = 4
        widths[descriptor_index + 1] = accumulator_width
        if descriptor_index == 2:
            widths[1] = 4
        else:
            pass
    elif opcode == 'SYNCS':
        if '.PHASECHK.' in mnemonic:
            source_start = 1
        elif mnemonic in {'SYNCS.EXCH.64', 'SYNCS.ARRIVE.TRANS64', 'SYNCS.ARRIVE.TRANS64.A1T0', 'SYNCS.ARRIVE.TRANS64.ART0',
                          'SYNCS.ARRIVE.TRANS64.RED.A1T0', 'SYNCS.ARRIVE.TRANS64.RED.A0TR'}:
            if operands[0] not in {'RZ', 'URZ'}:
                raise ValueError(f'Unqualified barrier return operand at {pc:#x}')
            source_start = 1
            widths[2] = 2 if mnemonic == 'SYNCS.EXCH.64' else 1
        else:
            raise ValueError(f'Unqualified barrier form: {mnemonic}')
    elif mnemonic == 'UTMAPF.L2.4D':
        if len(operands) != 2 or any(not re.fullmatch(r'\[UR\d+\]', operand) for operand in operands):
            raise ValueError(f'Unqualified tensor-prefetch operands at {pc:#x}: {projection.text}')
        # CUDA13.1 parameter-isolated witness: four s32 coordinates followed by
        # one u64 tensor-map address. Ordinary read slots cover source
        # consumption only; this does not establish prefetch completion.
        widths = {0: 4, 1: 2}
    elif mnemonic == 'UTMASTG.5D':
        if len(operands) != 2 or any(not re.fullmatch(r'\[UR\d+\]', operand) for operand in operands):
            raise ValueError(f'Unqualified tensor-store operands at {pc:#x}: {projection.text}')
        # One shared address + five u32 coordinates, and a u64 descriptor.
        # Ordinary read barriers track source consumption, not store completion.
        widths = {0: 6, 1: 2}
    elif mnemonic in {'UTMALDG.2D', 'UTMASTG.2D', 'UTMALDG.4D', 'UTMASTG.4D', 'UBLKCP.G.S', 'UTMACCTL.PF'}:
        widths = {'UTMALDG.2D': {0: 4, 1: 2}, 'UTMASTG.2D': {0: 3, 1: 2},
                  'UTMALDG.4D': {0: 6, 1: 2}, 'UTMASTG.4D': {0: 5, 1: 2},
                  'UBLKCP.G.S': {0: 2}, 'UTMACCTL.PF': {0: 2}}[mnemonic]
    elif mnemonic in {'ACQBULK', 'USETMAXREG.TRY_ALLOC.CTAPOOL', 'USETMAXREG.DEALLOC.CTAPOOL',
                      'UCGABAR_ARV', 'UCGABAR_WAIT', 'CCTL.IVALL'}:
        # Cluster/cache ordering and ACQBULK have no explicit register operands.
        # USETMAXREG changes availability; role analysis supplies its cap effects.
        pass
    elif opcode in {'ISETP', 'UISETP', 'FSETP', 'UFSETP', 'PLOP3'}:
        source_start = 2
    elif opcode == 'BRX':
        widths[0] = 2
    elif opcode == 'VOTEU':
        if len(operands) >= 2 and re.fullmatch(r'UR(?:\d+|Z)', operands[0]):
            writes.update(operand_registers(operands[0], 1))
            source_start = 2
        else:
            source_start = 1
    elif opcode in {'BREAK', 'LDGDEPBAR', 'ERRBAR', 'CGAERRBAR', 'BRA', 'BSSY', 'BSYNC', 'EXIT', 'WARPSYNC', 'PREEXIT', 'NOP', 'YIELD',
                    'ENDCOLLECTIVE', 'BAR', 'MEMBAR', 'FENCE', 'WARPGROUP', 'DEPBAR',
                    'NANOSLEEP', 'UTMACMDFLUSH', 'R2P', 'PMTRIG'}:
        pass
    else:
        raise UnsupportedStaticDecodeError(f'Unqualified register-effects instruction at {pc:#x}: {mnemonic}')
    # Predicate effects come exclusively from the shared predicate decoder.
    # Operand widths apply to GPR/UR data, never predicate names.
    for index in range(source_start, len(operands)):
        reads.update(register for register in operand_registers(operands[index], widths.get(index, 1))
                     if register.startswith(('R', 'UR')))
    if projection.predicate in DISABLED_GUARDS:
        reads.clear()
        writes.clear()
    else:
        pass
    return Instruction(pc, word, projection.text, frozenset(reads), frozenset(writes),
                       projection.predicate, projection.target, projection.flow, mnemonic, projection.barrier)

def parse_listing(image: Cubin, listing: str) -> list[Instruction]:
    """Join nvdisasm observations to the original machine words, in PC order."""
    section = listing.split(f'.text.{image.kernel}:', 1)[1].split('//---------------------', 1)[0]
    matches = re.findall(r'/\*([0-9a-fA-F]+)\*/\s+([^;]+);', section)
    instructions = [decode_register_instruction(int(pc, 16),
                    int.from_bytes(image.text[int(pc, 16):int(pc, 16) + 16], 'little'), ' '.join(text.split()))
                    for pc, text in matches]
    declared = image.indirect_targets()
    instructions = [replace(instruction, indirect_targets=declared.get(instruction.pc, ()))
                    for instruction in instructions]
    if {instruction.pc for instruction in instructions if instruction.opcode == 'BRX'} != declared.keys():
        raise ValueError('BRX instructions require matching declared indirect targets')
    if [instruction.pc for instruction in instructions] != list(range(0, len(image.text), 16)):
        raise ValueError('Disassembly does not describe every selected instruction exactly once')
    return instructions


def parse_life_listing(image: Cubin, listing: str) -> list[Instruction]:
    """Read complete NVIDIA four-bank accesses for the opt-in native path.

    Logical accesses combine nvdisasm annotations with masked predicate-bank
    operands. Raw words retain controls and control transfers.
    """
    section_marker = re.search(r'\n\s*\.section\s+\.text\.' + re.escape(image.kernel) + r',', listing)
    if section_marker is None:
        raise ValueError('Native life listing does not contain the selected function')
    else:
        section = listing[section_marker.end():].split('//---------------------', 1)[0]
    lines = section.splitlines()
    bank_prefix = {'GPR': 'R', 'PRED': 'P', 'UGPR': 'UR', 'UPRED': 'UP'}
    bank_line = next(
        line.split('//', 1)[1] for line in lines
        if '//' in line and 'GPR' in line and '|' in line.split('//', 1)[1]
    )
    bank_names = [bank.strip() for bank in bank_line.split('|')[1:-1]]
    if not bank_names or any(name not in bank_prefix for name in bank_names):
        raise ValueError(f'Unsupported native life table banks: {bank_names}')
    else:
        header = next(line.split('//', 1)[1].split('|')[1:-1] for line in lines
                      if re.search(r'//\s*\|\s*#\s+0\b', line))
    columns = [{int(match[0]): match.end() - 1 for match in re.finditer(r'\d+', bank)} for bank in header]
    if len(columns) != len(bank_names) or any(
        bank and sorted(bank) != list(range(max(bank) + 1)) for bank in columns
    ):
        raise ValueError('Native life table has missing or non-contiguous bank columns')
    else:
        pass
    prefixes = tuple(bank_prefix[name] for name in bank_names)
    ordinary_families = {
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
    }
    life_cap = arch_spec(image.arch).nvdisasm_ugpr_life_cap
    ugpr_max_col = max(
        (max(col) for name, col in zip(prefixes, columns, strict=True) if name == 'UR' and col),
        default=-1,
    )
    declared = image.indirect_targets()
    rows = []
    for line in lines:
        match = re.match(r'\s*/\*([0-9a-f]+)\*/\s+([^;]+);\s+//(.*)$', line)
        if match is None:
            continue
        else:
            pc = int(match[1], 16)
            assembly = ' '.join(match[2].split())
            banks = match[3].split('|')[1:-1]
        if len(banks) != len(prefixes) or pc != len(rows) * 16 or pc + 16 > len(image.text):
            raise ValueError('Every native instruction must match the bank header at its exact body PC')
        else:
            reads: set[str] = set()
            writes: set[str] = set()
        for name, bank, indices in zip(prefixes, banks, columns, strict=True):
            for number, position in indices.items():
                state = bank[position]
                if state not in ' ^vx:':
                    raise ValueError(f'Unqualified native life state {state!r} at {pc:#x}')
                elif state in 'vx':
                    reads.add(f'{name}{number}')
                else:
                    pass
                if state in '^x':
                    writes.add(f'{name}{number}')
                else:
                    pass
        explicit = set(re.findall(r'(?<![\w])(?:UR|UP|R|P)[0-9]+(?![\w])', assembly))
        if life_cap is not None and 0 <= ugpr_max_col <= life_cap:
            # CUDA 13.2 nvdisasm caps the UGPR life-range table at UR62 even when SM120
            # ptxas allocates UR63+; conservatively mark untracked high URs as read+write.
            untracked_high_urs = {
                reg for reg in explicit
                if reg.startswith('UR') and int(reg[2:]) > ugpr_max_col
            }
            reads.update(untracked_high_urs)
            writes.update(untracked_high_urs)
        else:
            pass
        predicate, body = split_instruction_guard(assembly)
        opcode = body.split()[0]
        word = int.from_bytes(image.text[pc:pc + 16], 'little')
        family = opcode.split('.')[0]
        # nvdisasm may leave PRED blank for PR masks. Uniform transfers also
        # require a qualified mask decoder; unknown UPR forms fail closed.
        if predicate in DISABLED_GUARDS:
            reads.clear()
            writes.clear()
        elif family in {'P2R', 'R2P', 'UP2UR', 'UR2P'}:
            effects = decode_predicate_instruction(pc, word, assembly)
            reads.update(effects.reads)
            writes.update(effects.writes)
        else:
            pass
        if predicate not in DISABLED_GUARDS and not explicit <= reads | writes:
            raise ValueError(f'Native life table omits an explicit operand at {pc:#x}')
        if (family in {'BRA', 'BREAK', 'BRX', 'BSSY', 'BSYNC', 'EXIT'}
                or opcode in {'WARPSYNC.COLLECTIVE', 'CALL.REL.NOINC', 'RET.REL.NODEC'}):
            control = decode_predicate_instruction(pc, word, assembly)
            indirect = declared.get(pc, ())
            if family == 'BRX' and not indirect:
                raise ValueError(f'Indirect branch at {pc:#x} is missing EIATTR 0x34 targets')
            else:
                pass
            rows.append(Instruction(pc, word, assembly, frozenset(reads), frozenset(writes),
                                    control.predicate, control.target, control.flow, control.opcode,
                                    control.barrier, indirect))
        elif family in ordinary_families or opcode == 'WARPSYNC.ALL':
            rows.append(Instruction(pc, word, assembly, frozenset(reads), frozenset(writes),
                                    predicate, None, 'fallthrough', opcode))
        else:
            raise ValueError(f'Unqualified control/effect family in native life input at {pc:#x}: {opcode}')
    if not rows:
        raise ValueError('Native life input is empty')
    else:
        pass
    brx_pcs = {row.pc for row in rows if row.opcode.split('.')[0] == 'BRX'}
    if not set(declared).issubset(brx_pcs):
        raise ValueError('EIATTR 0x34 references a non-BRX PC in native life input')
    else:
        pass
    # nvdisasm omits terminal alignment NOPs from life output. Inspect their
    # actual words rather than assigning empty effects to missing instructions.
    for pc in range(len(rows) * 16, len(image.text), 16):
        word = int.from_bytes(image.text[pc:pc + 16], 'little')
        if word & ((1 << 105) - 1) != 0x7918:
            raise ValueError(f'Unannotated non-NOP body word at {pc:#x}')
        else:
            rows.append(Instruction(pc, word, 'NOP', frozenset(), frozenset(),
                                    None, None, 'fallthrough', 'NOP'))
    return rows
