"""Compare denvdis operand effects with AIKET and nvdisasm, without placing probes."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import re

from aiket.isa.elf import Cubin, elf_function_names
from aiket.isa.flow import control_flow, register_definitions, register_liveness
from aiket.isa import Instruction, UnsupportedStaticDecodeError, arch_spec, operand_registers
from aiket.isa.denvdis import matching_forms
from aiket.isa.generated import LAYOUTS
from aiket.isa.operands import decode_register_instruction, parse_life_listing
from aiket.instrumentation.standalone import life_listing
from tools.generate_isa import descriptions


def size_bits(node: ast.expr, values: dict[str, int]) -> int:
    """Interpret only the arithmetic used by the selected size expressions."""
    match node:
        case ast.Constant(value=int(number)):
            return number
        case ast.Name(id=name):
            return values[name]
        case ast.Compare(left=left, ops=[ast.Eq()], comparators=[right]):
            return int(size_bits(left, values) == size_bits(right, values))
        case ast.Compare(left=left, ops=[ast.LtE()], comparators=[right]):
            return int(size_bits(left, values) <= size_bits(right, values))
        case ast.IfExp(test=condition, body=yes, orelse=no):
            return size_bits(yes if size_bits(condition, values) else no, values)
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            return size_bits(left, values) + size_bits(right, values)
        case ast.BinOp(left=left, op=ast.Mult(), right=right):
            return size_bits(left, values) * size_bits(right, values)
        case ast.BoolOp(op=ast.And(), values=terms):
            return int(all(size_bits(term, values) for term in terms))
        case ast.BoolOp(op=ast.Or(), values=terms):
            return int(any(size_bits(term, values) for term in terms))
        case _:
            raise ValueError(f'Unsupported size expression: {ast.dump(node)}')


class OperandModel:
    """Offline only. Load size rules for forms whose operand directions we can check."""

    def __init__(self, arch: int, source: str) -> None:
        self.spec = arch_spec(arch)
        enums, classes = descriptions(source)
        self.sizes: dict[str, dict[str, ast.expr]] = {}
        self.registers: dict[str, dict[str, str]] = {}
        banks = {'Register': 'R', 'UniformRegister': 'UR', 'Predicate': 'P', 'UniformPredicate': 'UP'}
        # TABLES_Pnz_0 combines inversion and the uniform input predicate in a single field.
        self.predicate = {raw: int(args.split()[1]) for args, raw in enums.get('TABLES_Pnz_0', {}).items()}

        def _enum(match: re.Match[str]) -> str:
            return str(enums[match[1]][match[2].strip('"')])

        for name, body in classes.items():
            if not name.startswith(('s2r_', 's2ur_', 'cs2r_', 'umov__', 'ffma__', 'fmul__', 'fadd__', 'fsel__',
                                    'iadd_', 'iadd3_', 'uiadd3_', 'elect_', 'uldc_const__RCR', 'ldcu_const_RCR_',
                                    'fmnmx__', 'mufu__', 'ldgsts__desc_RRU', 'warpgroup_',
                                    'utmaldg__', 'utmastg__', 'utmapf__', 'hgmma_URa_Rc_', 'hgmma_Ra_URb_Rc_',
                                    'qgmma_URa_Rc_')):
                continue
            # Use the type in FORMAT. E.g. LDGSTS Ra_URc is a uniform descriptor pair.
            syntax = body.partition('\nCONDITIONS')[0]
            self.registers[name] = {symbol: banks[kind] for kind, symbol in re.findall(
                r'\b(\w+)(?:\([^()]*\))?:(\w+)', syntax) if kind in banks}
            rules = {}
            for key, expression in re.findall(r'^\s*(IDEST|ILABEL_\w+)_SIZE\s*=\s*([^;]+);', body, re.M):
                expression = re.sub(r'\x60(\w+)@("[^"]+"|\w+)', _enum, expression)
                expression = expression.replace('||', ' or ').replace('&&', ' and ')
                # Nested size selectors use (condition) ? constant : next selector.
                expression = re.sub(r'\(([^()]+)\)\s*\?\s*(\d+)\s*:', r'\2 if \1 else ', expression)
                rules[key.removeprefix('ILABEL_')] = ast.parse(expression.strip(), mode='eval').body
            self.sizes[name] = rules

    def effects(self, word: int, name: str, layout: int) -> tuple[frozenset[str], frozenset[str]] | None:
        """Bind each register field to its tuple width, including carry inputs and destinations."""
        if name not in self.sizes:
            return None
        guard = (word >> 12) & 15
        if guard == 15:
            return frozenset(), frozenset()
        reads: set[str] = set()
        writes: set[str] = set()
        values = {label: (word >> low) & ((1 << (high - low + 1)) - 1)
                  for low, high, label in LAYOUTS[layout]}
        values['Pg'] = values['UPg'] = guard & 7
        for label, bank in self.registers[name].items():
            if label == 'UPp' and 'TABLES_Pnz_0(UPp@not,UPp)' in values:
                number = self.predicate[values['TABLES_Pnz_0(UPp@not,UPp)']]
            elif label in values:
                number = values[label]
            else:
                return None
            if bank in ('P', 'UP'):
                if number == 7:
                    continue
                target = writes if label in {'Pu', 'Pv', 'UPu', 'UPv'} else reads
                target.add(f'{bank}{number}')
                continue
            if number == (self.spec.urz_encoding if bank == 'UR' else 255):
                continue
            destination = label in {'Rd', 'URd'}
            size = self.sizes[name].get('IDEST' if destination else label)
            if size is None:
                return None
            bits = size_bits(size, values)
            if bits <= 0 or bits % 32:
                return None
            target = writes if destination else reads
            target.update(operand_registers(f'{bank}{number}', bits // 32))
        return frozenset(reads), frozenset(writes)


def compare_effects(model: OperandModel, rows: list[Instruction]) -> dict[str, object]:
    """Substitute only inferred sets in a private copy for the two CFG comparisons."""
    counts: Counter[str] = Counter()
    words: dict[str, set[int]] = defaultdict(set)
    unknown: Counter[str] = Counter()
    differences = []
    unsupported = {}
    shadow = rows.copy()
    for index, row in enumerate(rows):
        candidates = matching_forms(model.spec.arch, row.word, row.family)
        status = 'matched' if len(candidates) == 1 else 'ambiguous' if candidates else 'unmatched'
        counts[status] += 1
        words[status].add(row.word)
        if len(candidates) != 1:
            continue
        name, layout = candidates[0]
        effects = model.effects(row.word, name, layout)
        if effects is None:
            unknown[name] += 1
            continue
        reads, writes = effects
        shadow[index] = replace(row, reads=reads, writes=writes)
        references = {'native': row}
        try:
            references['static'] = decode_register_instruction(row.pc, row.word, row.text)
        except UnsupportedStaticDecodeError as error:
            unsupported[hex(row.pc)] = str(error)
        for source, reference in references.items():
            counts[source] += 1
            words[source].add(row.word)
            if (reads, writes) == (reference.reads, reference.writes):
                continue
            differences.append(dict(pc=hex(row.pc), instruction=row.text, form=name, reference=source,
                                    missing_reads=sorted(reference.reads - reads), extra_reads=sorted(reads - reference.reads),
                                    missing_writes=sorted(reference.writes - writes), extra_writes=sorted(writes - reference.writes)))
    cfg = control_flow(rows)
    changed = {}
    for analyze in (register_definitions, register_liveness):
        before = analyze(rows, successors=cfg)
        after = analyze(shadow, successors=cfg)
        changed[analyze.__name__] = [hex(pc) for pc in sorted(before.keys() | after.keys())
                                    if before.get(pc) != after.get(pc)]
    return dict(arch=model.spec.arch, rows=len(rows), counts=counts,
                distinct_words={key: len(group) for key, group in words.items()},
                unknown=unknown, static_unsupported=unsupported, differences=differences, changed=changed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data12', type=Path)
    parser.add_argument('cubin', type=Path)
    parser.add_argument('--kernel', help='Check one symbol instead of all kernels')
    parser.add_argument('--life', type=Path, help='Reuse a saved nvdisasm --print-life-ranges listing')
    args = parser.parse_args()
    cubin = args.cubin.read_bytes()
    symbols = [args.kernel] if args.kernel else elf_function_names(cubin)
    listing = args.life.read_text() if args.life else None
    results = {}
    model: OperandModel | None = None
    for symbol in symbols:
        image = Cubin.parse(cubin, symbol)
        model = model or OperandModel(image.arch, (args.data12 / f'sm{image.arch}_1.txt').read_text())
        rows = parse_life_listing(image, listing if listing is not None else life_listing(args.cubin, image))
        results[symbol] = compare_effects(model, rows)
    print(json.dumps(results, indent=2))
