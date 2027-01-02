"""Build the trace inspector's physical field tables from denvdis data12."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re


# Select whole families. Dropping an unhandled alternate within a family
# could turn an ambiguous encoding into a spurious unique match.
TRACE_FAMILIES = {
    'CS2R', 'S2R', 'S2UR', 'FFMA', 'FMUL', 'FADD', 'UMOV', 'FSEL', 'FMNMX', 'FMNMX3', 'MUFU',
    'FADD2', 'FMUL2', 'FFMA2', 'QADD4', 'QMUL4', 'QFMA4',
    'IADD', 'IADD3', 'UIADD3', 'ELECT', 'ULDC', 'LDCU', 'LDGSTS',
    'HGMMA', 'QGMMA', 'WARPGROUP', 'UTMALDG', 'UTMASTG', 'UTMAPF',
    'HMMA', 'QMMA', 'OMMA', 'MXQMMA',
    'LDTM', 'STTM', 'UTCHMMA', 'UTCQMMA', 'UTCMXQMMA', 'UTCOMMA', 'UTCIMMA', 'UTCBAR', 'UTCCP', 'UTCSHIFT',
}
OUTPUT = Path(__file__).resolve().parents[1] / 'aiket/isa/generated.py'
Layout = tuple[tuple[int, int, str], ...]  # Low bit, high bit, logical binding.
Selectors = tuple[tuple[int, int, tuple[int, ...]], ...]  # Shift, mask, permitted values.


def descriptions(source: str) -> tuple[dict[str, dict[str, int]], dict[str, str]]:
    """Read the numeric enums and retain every CLASS and ALTERNATE CLASS."""
    header, *parts = re.split(r'^(?:ALTERNATE\s+)?CLASS\s+"([^"]+)"', source, flags=re.M)
    enums = {}
    for name, values in re.findall(r'^(\w+)\s+("[^;\n]+);', header, re.M):
        enums[name] = {symbol: int(value) for symbol, value in re.findall(r'"([^"]+)"\s*=\s*(\d+)', values)
                       if not symbol.startswith('INVALID')}
    for name, rows in re.findall(r'^(TABLES_\w+)\n([^;]+);', header, re.M):
        enums[name] = {args: int(value) for args, value in re.findall(r'^([\d -]+) -> (\d+)$', rows, re.M)}
    classes = dict(zip(parts[::2], parts[1::2], strict=True))
    if not classes or 2 * len(classes) != len(parts):
        raise ValueError('Expected distinct denvdis instruction classes')
    return enums, classes


def encoding(name: str, body: str, enums: dict[str, dict[str, int]]) -> tuple[int, int, Layout, Selectors]:
    """Use encoded constants and finite selector domains, retaining unresolved competitors."""
    syntax, encoded = body.split('\nENCODING\n')
    bindings = {symbol: enums[enum] for enum, symbol in re.findall(
        r'\b(\w+)(?:\([^)]*\))?:(\w+)', syntax.partition('\nCONDITIONS')[0]) if enum in enums}
    mask = value = 0
    fields = []
    selectors = []
    for line in encoded.splitlines():
        if not line.startswith('BITS_'):
            continue
        left, right = line.rstrip(';').split('=', 1)
        parts = left.strip().split(',')
        binding = right.strip().lstrip('*').strip()
        # A constant-bank address encodes its bank and offset in separate slices.
        labels = binding.split('(', 1)[1].rstrip(')').split(',') if len(parts) > 1 else [binding]
        for part, label in zip(parts, labels, strict=True):
            if part.startswith('BITS_0_'):
                continue
            match = re.fullmatch(r'BITS_(\d+)_((?:\d+_\d+_)+)[\w.]+', part.strip())
            if not match:
                raise ValueError(f'{name}: unsupported field {part}')
            width = int(match[1])
            positions = [int(n) for n in match[2].rstrip('_').split('_')]
            # Following the RHS matters, e.g. SM120 S2UR binds the Rd slot to URd.
            label = label.strip()
            values = enums[label.partition('(')[0]] if label.startswith('TABLES_') else bindings.get(label, {})
            domain = {int(label)} if label.isdecimal() else set(values.values())
            symbol = 'fixed' if label.isdecimal() else label
            remaining = width
            for high, low in zip(positions[::2], positions[1::2], strict=True):
                remaining -= high - low + 1
                if low < 16 or high >= 105 or label == 'Opcode':
                    continue  # AIKET already owns the guard, split opcode and control regions.
                suffix = f'[{remaining}]' if high == low else f'[{remaining + high - low}:{remaining}]'
                fields.append((low, high, symbol + suffix if len(positions) > 2 else symbol))
                if len(domain) == 1:
                    bits = ((1 << (high - low + 1)) - 1) << low
                    mask |= bits
                    value |= ((next(iter(domain)) >> remaining) << low) & bits
                    continue
                if len(positions) != 2 or not domain or len(domain) == 1 << width:
                    continue
                selectors.append((low, (1 << width) - 1, tuple(sorted(domain))))
            if remaining != 0:
                raise ValueError(f'{name}: inconsistent bit width in {part}')
    return mask, value, tuple(sorted(fields)), tuple(selectors)


def generate(directory: Path, *, all_families: bool = False) -> str:
    """Intern identical physical layouts across targets, keeping selection architecture-specific."""
    layouts: dict[Layout, int] = {}
    rules: dict[tuple[int, int, str], list[tuple[str, int, int, int, Selectors]]] = defaultdict(list)
    for arch in (90, 100, 103, 120):
        source_path = directory / f'sm{arch}_1.txt'
        if not source_path.exists():
            continue
        enums, classes = descriptions(source_path.read_text())
        for name, body in classes.items():
            opcodes, encoded = body.split('\nOPCODES\n')[1].split('\nENCODING\n')
            # Ignore pipeline aliases and internal __HIR stubs. UIADD3.64 is a distinct opcode in the same family.
            matches = re.findall(r'^\s*([A-Z][A-Z0-9_.]*)\s*=\s*0b([01]+);', opcodes, re.M)
            if not matches:
                continue
            (mnemonic, binary), = matches
            family = mnemonic.partition('.')[0]
            if not all_families and family not in TRACE_FAMILIES:
                continue
            if not re.search(r'^BITS_13_91_91_11_0_opcode\s*=\s*Opcode;', encoded, re.M):
                raise ValueError(f'{name}: unsupported opcode layout')
            mask, value, layout, selectors = encoding(name, body, enums)
            index = layouts.setdefault(layout, len(layouts))
            rules[arch, int(binary, 2), family].append((name, mask, value, index, selectors))
    lines = [
        '"""Generated by tools/generate_isa.py from denvdis data12. See NOTICE."""',
        '',
        '# Inclusive (low, high, binding) for instruction-specific fields.',
        'LAYOUTS = (',
        *(f'    {layout!r},  # {index}' for layout, index in layouts.items()),
        ')',
        '',
        '# (SM, opcode13, family) -> (form, mask, value, layout index, selector constraints).',
        'FORMS = {',
    ]
    for (arch, opcode, family), candidates in sorted(rules.items()):
        lines.append(f'    ({arch}, {opcode:#05x}, {family!r}): (')
        lines.extend(f'        ({name!r}, {mask:#x}, {value:#x}, {index}, {selectors!r}),'
                     for name, mask, value, index, selectors in candidates)
        lines.append('    ),')
    return '\n'.join([*lines, '}', ''])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data12', type=Path, help='Directory containing sm90_1.txt and sm120_1.txt')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--all-families', action='store_true', help='Include families outside the trace selection')
    args = parser.parse_args()
    args.output.write_text(generate(args.data12, all_families=args.all_families))
