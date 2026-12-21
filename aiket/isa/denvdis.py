"""Match original words to denvdis forms. A match describes bits, not probe safety."""
from __future__ import annotations

from functools import cache

from .generated import FORMS, LAYOUTS
from .opcodes import ASYNC_TENSOR_FAMILIES, opcode13


def matching_forms(arch: int, word: int, family: str) -> tuple[tuple[str, int], ...]:
    """Retain all matching (class, layout) pairs, including alternate spellings."""
    rules = FORMS.get((arch, opcode13(word), family), ())
    return tuple((name, layout) for name, mask, value, layout, selectors in rules
                 if word & mask == value
                 and all(((word >> low) & bits) in allowed for low, bits, allowed in selectors))


LABELS = {
    'Rd': 'Destination GPR', 'URd': 'Destination UR', 'SRa': 'Special register',
    'Ra': 'GPR A', 'Rb': 'GPR B', 'Rc': 'GPR C', 'Re': 'GPR E',
    'URa': 'Uniform A', 'URb': 'Uniform B', 'URc': 'Uniform C', 'URe': 'Uniform E',
    'Sb': 'Immediate B', 'Sc': 'Immediate C', 'sz': 'Width', 'dim': 'Dimensions',
    'gsb': 'Group scoreboard', 'gsbcnt': 'Groups to keep', 'size': 'Shape',
    'dstfmt': 'Destination type', 'srcfmt': 'Source type',
    'ftz': 'Flush to zero', 'sat': 'Saturate', 'rnd': 'Rounding mode',
    'TABLES_Pnz_0(UPp@not,UPp)': 'Encoded predicate UPp',
    'Ra_URc': 'Descriptor UR', 'mufuop': 'Function', 'Pnz': 'Predicate',
    'Sa_bank': 'Constant bank', 'Sa_addr': 'Byte offset', 'Sa_offset': 'Byte offset',
    'Ra_offset': 'Address offset A', 'Rb_offset': 'Address offset B',
    'tnspA': 'Transpose A', 'tnspB': 'Transpose B', 'negA': 'Negate A', 'negB': 'Negate B',
    'TABLES_mem_3(sem,sco,private)': 'Memory semantics', 'TABLES_mem_4(sem,sco,private)': 'Memory semantics',
    'sp': 'Sparse', 'fixed': 'Fixed', 'pm_pred': 'PM predicate',
}


@cache
def operand_fields(family: str, layout: int) -> tuple[tuple[int, str], ...]:
    """Project physical slices into consecutive inspector fields for bits 16..104."""
    if family in ASYNC_TENSOR_FAMILIES:
        labels = dict(LABELS, Rd='D base GPR', Ra='A base GPR', Rc='C base GPR',
                      URa='Descriptor UR', URb='B descriptor UR')
    else:
        labels = LABELS
    slices = sorted((*LAYOUTS[layout], (91, 91, 'Opcode extension')))
    fields: list[tuple[int, str]] = []
    start = 16
    for low, high, symbol in slices:
        field = high, labels.get(symbol, symbol)
        if start < low:
            fields.extend(((low - 1, 'Unassigned'), field))
        else:
            fields.append(field)
        start = high + 1
    if start <= 104:
        return (*fields, (104, 'Unassigned'))
    return tuple(fields)
