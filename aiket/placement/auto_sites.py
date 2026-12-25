"""Discover balanced SASS ranges without source edits or debug information."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import cast

from .async_sites import discover_async_sites, successful_wait_with_retry_pcs
from ..isa.flow import control_flow as build_cfg
from ..isa import PredicateInstruction, arch_spec, decode_predicate_instruction
from ..isa.common import DISABLED_GUARDS, split_instruction_guard
from ..isa.opcodes import ARITHMETIC, FALLTHROUGH_FAMILIES, MMA_FAMILIES, PHASE_CHECK_OPCODES, TMA_TRANSFER_FAMILIES
from ..isa.lineinfo import KernelImage, SourceRow, parse_source_rows, pick_caller_frame
from .lines import detect_natural_loops
from .ranges import audit_site_ranges, sync_family
from .sites import MAX_STANDALONE_SITES

WORK_FAMILIES = {
    **dict.fromkeys(MMA_FAMILIES, 'mma'),
    **dict.fromkeys(TMA_TRANSFER_FAMILIES, 'tma'),
    'LDGSTS': 'copy', 'LDSM': 'ldsm', 'MUFU': 'sfu', 'LDG': 'mem', 'STG': 'mem', 'LDS': 'mem', 'STS': 'mem',
}
NONBLOCKING_SYNC_PREFIXES = ('BAR.ARV', 'SYNCS.ARRIVE', 'SYNCS.EXCH', 'SYNCS.CCTL')
LIFETIME_HINT = 'CTA lifetimes only. Try explicit markers for phase timing or NCU for throughput.'


def omit_auto_sites(plan: Mapping[str, object], failed: set[str], reason: str) -> dict[str, object]:
    """Remove complete ranges and dependent async boundaries, keeping the original site IDs."""
    sites = cast(Sequence[Mapping[str, object]], plan['sites'])
    bindings = dict(cast(Mapping[str, object], plan['async_bindings']))
    unknown = list(cast(Sequence[str], bindings['unknown']))
    # Ordinary ranges share a name across both boundaries. Async families
    # share a history across many ranges and marks. First MMA samples are
    # optional as a set, independent of commit/wait accounting.
    groups: dict[str, set[str]] = defaultdict(set)
    wgmma = cast(Mapping[str, object], bindings.get('wgmma', {}))
    starts = cast(Sequence[int], wgmma.get('starts', ()))
    for entry in sites:
        resolution = cast(Mapping[str, object], entry['auto_resolution'])
        if 'loop_bounds' in resolution:
            continue
        family = 'starts' if entry['site_id'] in starts else str(resolution['family'])
        groups[family].add(str(entry['name']))
    removed = failed.copy()
    for family in ('wgmma', 'tma', 'starts'):
        names = groups[family]
        if not names & failed:
            continue
        removed.update(names)
        if family == 'starts':
            if 'wgmma' in bindings:
                bindings['wgmma'] = {key: value for key, value in wgmma.items() if key != 'starts'}
            else:
                continue
            unknown.append(f'WGMMA: first MMA boundaries omitted ({reason})')
        else:
            del bindings[family]
            removed.update(groups.get('starts', ()) if family == 'wgmma' else ())
            unknown.append(f'{family.upper()}: dependent boundaries omitted ({reason})')
    kept = [entry for entry in sites if entry['name'] not in removed]
    omitted = [dict(site_id=entry['site_id'], name=entry['name'], phase=entry['phase'],
                    original_pc=entry['original_pc'], reason=reason) for entry in sites if entry['name'] in removed]
    audits = cast(Sequence[Mapping[str, object]], plan['range_audits'])
    warning = f'Skipped {", ".join(sorted(removed))} ({reason}).'
    return dict(plan, sites=kept, async_bindings=dict(bindings, unknown=unknown),
                range_audits=[audit for audit in audits if audit['name'] not in removed],
                omitted=[*cast(Sequence[object], plan.get('omitted', ())), *omitted],
                warnings=[*cast(Sequence[str], plan['warnings']), warning if kept else warning + ' CTA lifetimes only.'])


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    family: str
    count: int
    extra_pcs: frozenset[int] = frozenset()


def loop_control_flow(instructions: list[PredicateInstruction], full_cfg: dict[int, set[int]]) -> dict[int, set[int]]:
    """Summarize shared non-recursive helpers only for loop discovery."""
    calls = {ins.pc: ins.target for ins in instructions
             if ins.flow == 'call_rel' and ins.predicate not in DISABLED_GUARDS and ins.target is not None}
    if not calls:
        return full_cfg

    # Check the reachable call graph separately, stopping at procedure returns.
    by_pc = {ins.pc: ins for ins in instructions}
    returns = {ins.pc: full_cfg[ins.pc] for ins in instructions if ins.flow == 'ret_rel'}
    return_pcs = {dst for targets in returns.values() for dst in targets}
    continuations = {pc: {pc + 16} if by_pc[pc].predicate is not None or pc + 16 in return_pcs else set()
                     for pc in calls}
    callees: dict[int, set[int]] = {}
    reachable_calls: set[int] = set()
    entries = {instructions[0].pc}
    while entries:
        entry = entries.pop()
        visited: set[int] = set()
        pending = [entry]
        while pending:
            pc = pending.pop()
            if pc in visited:
                continue
            visited.add(pc)
            instruction = by_pc[pc]
            if pc in calls:
                reachable_calls.add(pc)
                pending.extend(continuations[pc])
            elif instruction.flow == 'ret_rel':
                if instruction.predicate is None or pc + 16 not in by_pc:
                    continue
                pending.append(pc + 16)
            else:
                pending.extend(full_cfg[pc])
        callees[entry] = {calls[pc] for pc in calls.keys() & visited}
        entries.update(callees[entry] - callees.keys())
    TopologicalSorter(callees).prepare()
    # A return to a dead call's continuation can itself enter another dead call.
    dead_returns = {pc + 16 for pc in calls.keys() - reachable_calls}
    overrides = {pc: targets - dead_returns for pc, targets in returns.items() if targets & dead_returns}
    callers = Counter(calls[pc] for pc in reachable_calls)
    overrides.update({pc: continuations[pc] for pc in reachable_calls if callers[calls[pc]] > 1})
    return full_cfg | overrides if overrides else full_cfg


def reachable_predecessors(cfg: dict[int, set[int]], entry: int) -> dict[int, set[int]]:
    predecessors: dict[int, set[int]] = {entry: set()}
    pending = [entry]
    while pending:
        pc = pending.pop()
        for target in cfg[pc]:
            if target not in predecessors:
                predecessors[target] = set()
                pending.append(target)
            predecessors[target].add(pc)
    return predecessors


def natural_loop_bodies(
    rows: list[SourceRow], text_bytes: bytes, cfg: dict[int, set[int]],
) -> tuple[dict[int, set[int]], dict[int, set[int]], dict[int, int]]:
    """Return reachable predecessors, natural loop members and last latches by header."""
    entry = rows[0].pc
    predecessors = reachable_predecessors(cfg, entry)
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
    pc_stall_weights: Mapping[int, int] | None = None,
) -> dict[str, object]:
    """Select straight-line spans and CFG-verified asynchronous boundaries."""
    arch_spec(arch)
    if mode not in ('skeleton', 'cta', 'async', 'pcsamp'):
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
            warnings.append(f'Indirect control at {row.pc:#x} cannot be resolved from text alone. {LIFETIME_HINT}')
            audit_site_ranges(plan, rows)
            return plan
        else:
            instruction = decode_predicate_instruction(row.pc, word, row.text)
            instructions.append(instruction)
            if family == 'BSSY' and instruction.target is not None:
                convergence.add(instruction.target)
            elif family == 'BSYNC':
                convergence.add(row.pc)

    full_cfg = build_cfg(instructions)
    try:
        loop_cfg = loop_control_flow(instructions, full_cfg)
        predecessors, bodies, tails = natural_loop_bodies(rows, text_bytes, loop_cfg)
    except CycleError:
        warnings.append(f'No proven loop structure (irreducible or unresolved CFG). {LIFETIME_HINT}')
        audit_site_ranges(plan, rows)
        return plan

    full_predecessors = predecessors if loop_cfg is full_cfg else reachable_predecessors(full_cfg, rows[0].pc)
    budget = MAX_STANDALONE_SITES if mode == 'async' else 2 * max_ranges
    if arch == 90:
        bindings = discover_async_sites(rows, instructions, full_predecessors, convergence, sites, budget)
        plan['async_bindings'] = bindings
    else:
        plan['async_bindings'] = dict(version=1, unknown=[f'Automatic async analysis unsupported on SM{arch}'])
    if mode == 'async':
        if not sites:
            warnings.append('Async dependencies unknown. CTA lifetimes only.')
        audit_site_ranges(plan, rows)
        return plan

    # Preserve matrix and copy pipelines. Interleaved address updates would
    # split their issue runs and compete with waits for the range budget.
    pipeline = any(
        WORK_FAMILIES.get(ins.opcode.partition('.')[0]) in ('mma', 'tma', 'copy', 'ldsm')
        for ins in instructions if ins.pc in predecessors and ins.predicate not in DISABLED_GUARDS
    )

    # When async TMA discovery did not emit full TMA wait bindings (e.g. probe
    # budget exceeded on a large warp-specialized kernel), admit closed
    # CFG-verified mbarrier spin-wait loops (SYNCS.PHASECHK + retry) as full-wait
    # spans so skeleton mode measures true stall cycles instead of one trywait poll.
    mbar_spans: list[Span] = []
    covered_polls: set[int] = set()
    covered_retry_pcs: set[int] = set()
    mbar_starts: set[int] = set()
    if arch == 90 and 'tma' not in cast(Mapping[str, object], plan['async_bindings']):
        for instruction in instructions:
            pc = instruction.pc
            if (pc not in predecessors or pc not in full_predecessors
                    or instruction.predicate in DISABLED_GUARDS
                    or instruction.opcode not in PHASE_CHECK_OPCODES):
                continue
            proven = successful_wait_with_retry_pcs(rows[pc // 16], rows, instructions, full_predecessors, convergence)
            if proven is None:
                continue
            wait_start, wait_end, _, _, retry_pcs = proven
            if wait_end <= wait_start or wait_start in mbar_starts:
                continue
            mbar_spans.append(Span(wait_start, wait_end, 'mbar', 1, retry_pcs))
            mbar_starts.add(wait_start)
            covered_polls.add(pc)
            covered_polls.update(retry_pcs)
            covered_retry_pcs.update(retry_pcs)

    # Admit an edge only when execution of either endpoint implies the
    # other, including at the end probe. A predicated EXIT may fall through
    # but can also leave the kernel, so testing successor count alone fails.
    spans: list[Span] = []
    block_start = rows[0].pc
    for instruction in instructions:
        pc = instruction.pc
        end = pc + 16
        if (pc not in predecessors or pc not in full_predecessors or pc in convergence or end in convergence
                or instruction.flow != 'fallthrough' or full_cfg[pc] != {end} or full_predecessors[end] != {pc}
                or instruction.predicate in DISABLED_GUARDS):
            block_start = end
            continue
        if pc in covered_polls or pc in mbar_starts or instruction.opcode.startswith(NONBLOCKING_SYNC_PREFIXES):
            continue
        opcode = instruction.opcode.partition('.')[0]
        work_family: str | None
        if not pipeline and opcode in ARITHMETIC and not instruction.opcode.startswith('IMAD.MOV'):
            work_family = 'arith'
        else:
            work_family = sync_family(instruction.opcode) or WORK_FAMILIES.get(opcode)
        if work_family is None:
            continue
        # Include interleaved address arithmetic within one work family.
        if (spans and spans[-1].start >= block_start and spans[-1].family == work_family
                and work_family not in ('bar', 'mbar', 'wait') and (work_family != 'arith' or spans[-1].end == pc)):
            previous = spans.pop()
            spans.append(Span(previous.start, end, work_family, previous.count + 1))
        else:
            spans.append(Span(pc, end, work_family, 1))
    if mbar_spans:
        spans = sorted((*spans, *mbar_spans), key=lambda span: (span.start, span.end))

    # Give each span to its innermost application loop (excluding internal
    # mbarrier retry-only spin loops). An outer wrapper cannot claim both roles
    # just because it contains their backedges.
    owners = sorted(
        (head for head in bodies if head not in covered_retry_pcs),
        key=lambda head: (len(bodies[head]), head),
    )
    loops: defaultdict[int, list[Span]] = defaultdict(list)
    for span in spans:
        for head in owners:
            if span.start in bodies[head] and span.end in bodies[head]:
                loops[head].append(span)
                break
    sync = {'bar', 'mbar', 'wait'}
    blocking_sync = {'mbar', 'wait'}

    def _span_pcs(span: Span) -> set[int]:
        pcs = set(range(span.start, span.end, 16))
        if span.extra_pcs:
            pcs.update(span.extra_pcs)
        return pcs

    def _span_stalls(span: Span) -> int:
        if not pc_stall_weights:
            return 0
        return sum(pc_stall_weights.get(pc, 0) for pc in _span_pcs(span))

    stall_by_start = {span.start: _span_stalls(span) for span in spans}
    # Compute matched stall total over the union of span PCs so no PC is double-counted.
    matched_pcs: set[int] = set()
    if pc_stall_weights:
        for span in spans:
            matched_pcs.update(_span_pcs(span))
    total_matched_stalls = sum(pc_stall_weights.get(pc, 0) for pc in matched_pcs) if pc_stall_weights else 0
    use_pcsamp = bool(pc_stall_weights) and total_matched_stalls >= 50
    if pc_stall_weights and not use_pcsamp:
        warnings.append(
            f'PC sampling matched only {total_matched_stalls} stall samples on candidate spans (< 50); '
            'fell back to static skeleton ranking.'
        )

    work = {head: sum(s.count for s in group if s.family not in sync) for head, group in loops.items()}
    # Assign deterministic loop IDs purely from static CFG order so `loop0`/`loop1`
    # phase names never swap across captures when PC sampling weights fluctuate.
    static_order = sorted(loops, key=lambda h: (-work[h], -len(loops[h]), h))
    static_loop_id = {head: idx for idx, head in enumerate(static_order)}
    if use_pcsamp:
        loop_stalls = {head: sum(stall_by_start[s.start] for s in group) for head, group in loops.items()}
        dominant = sorted(loops, key=lambda h: (-loop_stalls[h], static_loop_id[h]))[:3]
    else:
        dominant = static_order[:3]
    selected: dict[int | None, list[Span]] = {head: loops[head] for head in dominant} if dominant else {None: spans}

    # Number every family in PC order before ranking. Budget changes must
    # never make compare match two different ranges under the same name.
    ranked: list[tuple[int, int, int, int, int, Span]] = []
    groups: dict[int, tuple[str, list[int]]] = {}
    for loop_head, candidates in selected.items():
        prefix, bounds = ('body', []) if loop_head is None else (f'loop{static_loop_id[loop_head]}', [loop_head, tails[loop_head]])
        counts: Counter[str] = Counter()
        for span in candidates:
            name = f'{prefix}_{span.family}_{counts[span.family]}'
            counts[span.family] += 1
            groups[span.start] = name, bounds

        # When PC sampling data is available, rank stalled spans globally by
        # measured hardware stall count while preserving static fallback tiers.
        seen: Counter[str] = Counter()
        for order, span in enumerate(sorted(candidates, key=lambda s: (s.family in sync, -s.count, s.start))):
            stalls = stall_by_start[span.start]
            sync_tier = 0 if span.family in blocking_sync else 1 if span.family in sync else 2
            if use_pcsamp and stalls > 0:
                ranked.append((0, -stalls, sync_tier, -span.count, span.start, span))
            else:
                reserve = (not use_pcsamp) and order == 0 and span.family not in sync
                priority = 0 if reserve else 1 + seen[span.family]
                ranked.append((priority, 0, sync_tier, -span.count, span.start, span))
            seen[span.family] += 1
    located = [row for row in rows if row.frames]
    reserved = {site['original_pc'] for site in sites}
    remaining = (budget - len(sites)) // 2
    candidates = [item[-1] for item in sorted(ranked)
                  if item[-1].start not in reserved and item[-1].end not in reserved]
    for span in sorted(candidates[:remaining], key=lambda s: s.start):
        name, bounds = groups[span.start]
        opcodes = Counter(row.opcode for row in rows[span.start // 16:span.end // 16])
        for phase, pc in (('start', span.start), ('end', span.end)):
            target = rows[pc // 16]
            if located:
                nearest = target if target.frames else min(located, key=lambda row: abs(row.pc - pc))
                chosen = pick_caller_frame(nearest.frames) or nearest.frames[0]
                path, line = chosen
                hint = f'{path}:{line}'
            else:
                hint = None
            auto_meta: dict[str, object] = dict(
                loop_bounds=bounds, family=span.family, opcode_counts=dict(opcodes),
                source_hint=hint, target_sass=target.text,
            )
            if use_pcsamp:
                auto_meta['pc_stall_samples'] = stall_by_start[span.start]
            sites.append(dict(site_id=len(sites) + 1, original_pc=pc, name=name, phase=phase,
                              meaning=f'{name} {phase}', has_payload=False, payload_register=None,
                              auto_resolution=auto_meta))
    if not sites:
        warnings.append(f'No safe substantive SASS ranges found. {LIFETIME_HINT}')
    audit_site_ranges(plan, rows)
    return plan


def discover_auto_sites(
    cubin_path: Path, *, mode: str = 'skeleton', max_ranges: int = 8, kernel: str | None = None,
) -> dict[str, object]:
    image = KernelImage(cubin_path, kernel)
    return discover_auto_sites_from_listing(
        '' if mode == 'cta' else image.listing, image.symbol, image.cubin.text,
        mode=mode, max_ranges=max_ranges, arch=image.cubin.arch,
    )
