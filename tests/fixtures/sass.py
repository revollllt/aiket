"""Assemble PC-indexed control-flow examples without a CUDA toolkit."""
from pathlib import Path

from aiket.isa import Control, encode_nop, relocate_branch, relocate_call_rel, relocate_ret_rel
from aiket.isa.emit import encode_bra


def assemble(body: list[str]) -> tuple[str, bytes]:
    """Assemble control transfers with targets given as instruction indices."""
    listing = ['.text.test:']
    text = bytearray()
    for index, instruction in enumerate(body):
        pc = index * 16
        listing.append(f'/*{pc:04x}*/ {instruction} ;')
        if 'BRA ' in instruction:
            word = encode_bra(0 if instruction.startswith('@') else 7, False, pc,
                              int(instruction.split()[-1]) * 16, Control())
        elif instruction.startswith('BSSY'):
            word = relocate_branch(0x945, pc, pc, int(instruction.split()[-1]) * 16)
        elif 'CALL.REL.NOINC' in instruction:
            word = relocate_call_rel(0x7944, pc, pc, int(instruction.split()[-1]) * 16)
        elif 'RET.REL.NODEC' in instruction:
            word = relocate_ret_rel(0x7950, pc, pc, 0)
        else:
            word = encode_nop(Control())
        text.extend(word.to_bytes(16, 'little'))
    return '\n'.join(listing), bytes(text)


def source_listing(path: Path | str, rows: list[tuple[int, str]], kernel: str = 'k') -> str:
    """Pair each SASS instruction with its CUDA line. The first instruction is at PC zero."""
    return f'.text.{kernel}:\n' + '\n'.join(
        f'//## File "{path}", line {line}\n/*{index * 16:04x}*/ {instruction} ;'
        for index, (line, instruction) in enumerate(rows)
    )


def loop_text(slots: int, *backedges: tuple[int, int, int]) -> bytes:
    """Encode (predicate, branch PC, target PC) for each @!P branch. Other slots are NOPs."""
    control = Control(stall=1, yield_flag=False)
    words = [encode_nop(control)] * slots
    for predicate, pc, target in backedges:
        words[pc // 16] = encode_bra(predicate, True, pc, target, control)
    return b''.join(word.to_bytes(16, 'little') for word in words)
