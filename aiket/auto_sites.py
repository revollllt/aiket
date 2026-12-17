"""Discover balanced SASS ranges without source edits or debug information."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from .elf import Cubin, discover_single_kernel
from .flow import control_flow as build_cfg
from .isa import PredicateInstruction, arch_spec, decode_predicate_instruction
from .isa.sm90 import DISABLED_GUARDS, FALLTHROUGH_FAMILIES, split_instruction_guard
from .lineinfo import SourceRow, line_info_listing, parse_source_rows
from .lines import audit_site_ranges, detect_natural_loops, sync_family
from .sites import MAX_STANDALONE_SITES

WORK_FAMILIES = {
    'HGMMA': 'mma', 'QGMMA': 'mma', 'QMMA': 'mma', 'HMMA': 'mma', 'IMMA': 'mma', 'DMMA': 'mma',
    'UTMALDG': 'tma', 'UTMASTG': 'tma', 'UTMAREDG': 'tma', 'UBLKCP': 'tma', 'UBLKRED': 'tma',
    'LDGSTS': 'copy', 'LDSM': 'ldsm', 'MUFU': 'sfu', 'LDG': 'mem', 'STG': 'mem', 'LDS': 'mem', 'STS': 'mem',
}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    family: str
    count: int


def natural_loop_bodies(
    rows: list[SourceRow], text_bytes: bytes, cfg: dict[int, set[int]],
) -> tuple[dict[int, set[int]], dict[int, set[int]], dict[int, int]]:
    """Return reachable predecessors, natural loop members and last latches by header."""
    entry = rows[0].pc
    predecessors: dict[int, set[int]] = {entry: set()}
    pending = [entry]
    while pending:
        pc = pending.pop()
        for target in cfg[pc]:
            if target not in predecessors:
                predecessors[target] = set()
                pending.append(target)
            predecessors[target].add(pc)

    # A backwards BRA can also be an acyclic jump to an earlier block. A
    # natural loop's header dominates its latch: walking predecessors from
    # the latch must stop at the header without reaching kernel entry.
    bodies: defaultdict[int, set[int]] = defaultdict(set)
    tails: dict[int, int] = {}
    forward = {pc: set(incoming) for pc, incoming in predecessors.items()}
    for head, tail in detect_natural_loops(rows, text_bytes):
        if tail not in predecessors or head not in cfg[tail]:
            continue
        body = {head}
        pending = [tail]
        while pending:
            pc = pending.pop()
            if pc in body:
                continue
            body.add(pc)
            pending.extend(predecessors[pc] - body)
        if head != entry and entry in body:
            continue
        bodies[head].update(body)
        tails[head] = max(tail, tails.get(head, tail))
        forward[head].remove(tail)
    TopologicalSorter(forward).prepare()
    return predecessors, dict(bodies), tails


def discover_auto_sites_from_listing(
    listing: str, kernel: str, text_bytes: bytes, *, mode: str = 'skeleton', max_ranges: int = 8, arch: int = 90,
) -> dict[str, object]:
    """Select work and wait spans, using only single-basic-block proofs."""
    arch_spec(arch)
    if mode not in ('skeleton', 'cta'):
        raise ValueError(f'Unknown --auto mode {mode!r}')
    if not 1 <= max_ranges <= MAX_STANDALONE_SITES // 2:
        raise ValueError(f'--max-auto-ranges must be in 1..{MAX_STANDALONE_SITES // 2}')
    sites: list[dict[str, object]] = []
    warnings: list[str] = []
    plan: dict[str, object] = dict(kernel=kernel, extra_registers=0, resolution_mode=f'auto_{mode}',
                                   sites=sites, warnings=warnings)
    if mode == 'cta':
        audit_site_ranges(plan, ())
        return plan

    rows = parse_source_rows(listing, kernel)
    if [row.pc for row in rows] != list(range(0, len(rows) * 16, 16)):
        raise ValueError('Automatic discovery requires a contiguous listing from kernel entry')
    instructions: list[PredicateInstruction] = []
    convergence: set[int] = set()
    for row in rows:
        word = int.from_bytes(text_bytes[row.pc:row.pc + 16], 'little')
        family = row.opcode.partition('.')[0]
        if family in FALLTHROUGH_FAMILIES and row.opcode != 'WARPSYNC.COLLECTIVE':
            guard, _ = split_instruction_guard(row.text)
            instructions.append(PredicateInstruction(row.pc, word, row.text, frozenset(), frozenset(),
                                                     guard, None, 'fallthrough', row.opcode))
        elif family in {'BRX', 'BRXU', 'JMX', 'JMXU'}:
            warnings.append(f'Indirect control at {row.pc:#x} cannot be resolved from text alone. CTA lifetimes only.')
            audit_site_ranges(plan, rows)
            return plan
        else:
            instruction = decode_predicate_instruction(row.pc, word, row.text)
            instructions.append(instruction)
            if family == 'BSSY' and instruction.target is not None:
                convergence.add(instruction.target)
            elif family == 'BSYNC':
                convergence.add(row.pc)

    cfg = build_cfg(instructions)
    try:
        predecessors, bodies, tails = natural_loop_bodies(rows, text_bytes, cfg)
    except CycleError:
        warnings.append('No proven loop structure (irreducible or unresolved CFG). CTA lifetimes only.')
        audit_site_ranges(plan, rows)
        return plan

    # Admit an edge only when execution of either endpoint implies the
    # other, including at the end probe. A predicated EXIT may fall through
    # but can also leave the kernel, so testing successor count alone fails.
    spans: list[Span] = []
    block_start = rows[0].pc
    for instruction in instructions:
        pc = instruction.pc
        end = pc + 16
        if (pc not in predecessors or pc in convergence or end in convergence
                or instruction.flow != 'fallthrough' or cfg[pc] != {end} or predecessors[end] != {pc}
                or instruction.predicate in DISABLED_GUARDS):
            block_start = end
            continue
        family = sync_family(instruction.opcode) or WORK_FAMILIES.get(instruction.opcode.partition('.')[0])
        if family is None:
            continue
        # Include interleaved address arithmetic within one work family.
        if (spans and spans[-1].start >= block_start and spans[-1].family == family
                and family not in ('bar', 'wait')):
            previous = spans.pop()
            spans.append(Span(previous.start, end, family, previous.count + 1))
        else:
            spans.append(Span(pc, end, family, 1))

    # Give each span to its innermost loop. An outer wrapper cannot
    # claim both roles just because it contains their backedges.
    owners = sorted(bodies, key=lambda head: (len(bodies[head]), head))
    loops: defaultdict[int, list[Span]] = defaultdict(list)
    for span in spans:
        for head in owners:
            if span.start in bodies[head] and span.end in bodies[head]:
                loops[head].append(span)
                break
    sync = {'bar', 'wait'}
    work = {head: sum(s.count for s in group if s.family not in sync) for head, group in loops.items()}
    dominant = sorted(loops, key=lambda h: (-work[h], -len(loops[h]), h))[:3]
    selected: dict[int | None, list[Span]] = {head: loops[head] for head in dominant} if dominant else {None: spans}

    # Number every family in PC order before ranking. Budget changes must
    # never make compare match two different ranges under the same name.
    ranked: list[tuple[int, int, int, int, Span]] = []
    groups: dict[int, tuple[str, list[int]]] = {}
    for index, (head, candidates) in enumerate(selected.items()):
        prefix, bounds = ('body', []) if head is None else (f'L{index}', [head, tails[head]])
        counts: Counter[str] = Counter()
        for span in candidates:
            name = f'{prefix}_{span.family}_{counts[span.family]}'
            counts[span.family] += 1
            groups[span.start] = name, bounds

        # Reserve a work span per role before polling loops. Then favor
        # diverse families, synchronization cuts and long issue runs.
        seen: Counter[str] = Counter()
        for order, span in enumerate(sorted(candidates, key=lambda s: (s.family in sync, -s.count, s.start))):
            reserve = order == 0 and span.family not in sync
            priority = 0 if reserve else 1 + seen[span.family]
            ranked.append((priority, int(span.family not in sync), -span.count, span.start, span))
            seen[span.family] += 1
    located = [row for row in rows if row.frames]
    for span in sorted((item[-1] for item in sorted(ranked)[:max_ranges]), key=lambda s: s.start):
        name, bounds = groups[span.start]
        opcodes = Counter(row.opcode for row in rows[span.start // 16:span.end // 16])
        for phase, pc in (('start', span.start), ('end', span.end)):
            target = rows[pc // 16]
            if located:
                nearest = target if target.frames else min(located, key=lambda row: abs(row.pc - pc))
                path, line = nearest.frames[-1]
                hint = f'{path}:{line}'
            else:
                hint = None
            sites.append(dict(site_id=len(sites) + 1, original_pc=pc, name=name, phase=phase,
                              meaning=f'{name} {phase}', has_payload=False, payload_register=None,
                              auto_resolution=dict(loop_bounds=bounds, family=span.family, opcode_counts=dict(opcodes),
                                                   source_hint=hint, target_sass=target.text)))
    if not sites:
        warnings.append('No safe substantive SASS ranges found. CTA lifetimes only.')
    audit_site_ranges(plan, rows)
    return plan


def discover_auto_sites(
    cubin_path: Path, *, mode: str = 'skeleton', max_ranges: int = 8, kernel: str | None = None,
) -> dict[str, object]:
    image = cubin_path.read_bytes()
    selected = kernel if kernel is not None else discover_single_kernel(image)
    cubin = Cubin.parse(image, selected)
    listing = '' if mode == 'cta' else line_info_listing(cubin_path)
    return discover_auto_sites_from_listing(listing, selected, cubin.text, mode=mode, max_ranges=max_ranges,
                                            arch=cubin.arch)
