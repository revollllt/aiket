"""Profile named SM90 spans and direct inter-site transitions in declaration order."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence, Set
from dataclasses import replace
from typing import cast

from ..isa import Instruction
from ..sites import infer_phase_and_name, normalize_range_name as normalize_range_name
from .machine import MachineSpec
from .profiles import SpanWorkProfile, TransitionProfile, select_profiled_read_basis as select_profiled_read_basis
from .static.cfg import (GraphNode as GraphNode, can_revisit as can_revisit, direct_transition_regions as direct_transition_regions,
                         exactly_once_span_pcs as exactly_once_span_pcs, reaches_node as reaches_node,
                         span_tma_path_facts as span_tma_path_facts, transition_region_facts)
from .static.pc import CompiledKernel, InstructionEffect as InstructionEffect
from .static.sm90 import (classify_sm90_instruction as classify_sm90_instruction,
                          is_disabled_wgmma_commit as is_disabled_wgmma_commit,
                          matrix_ldst_bytes_per_warp as matrix_ldst_bytes_per_warp, profile_kernel,
                          width_bytes_per_thread as width_bytes_per_thread)
from .static.sm90_spans import profile_compiled_span, profile_sm90_span as profile_sm90_span
from .static.sm90_tma import (TmaFacts as TmaFacts, TmaKernelAnalysis,
                              propagate_tma_facts as propagate_tma_facts)


def profile_site_pairs(
    instructions: Sequence[Instruction],
    sites: Sequence[Mapping[str, object]],
    *,
    spec: MachineSpec | None = None,
    tma_analysis: TmaKernelAnalysis | None = None,
    tma_bytes_by_pc: Mapping[int, int] | None = None,
    compiled: CompiledKernel | None = None,
) -> dict[str, SpanWorkProfile]:
    """Pair start/end and push/pop sites by site_id so duplicate names stay unambiguous.

    Keys are formatted as `'<start_site_id>:<end_site_id>'`. Declaration-order
    FIFO (start/end) and LIFO (push/pop) pairing runs first; any leftover
    unpaired end/start with the same normalized name (e.g., early-exit or
    multi-entry branches) is paired against the nearest compatible partner.
    """
    kernel = profile_kernel(instructions, spec, compiled, tma_analysis, tma_bytes_by_pc)
    named_starts: defaultdict[str, deque[tuple[int, int]]] = defaultdict(deque)
    all_starts: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
    all_ends: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
    unpaired_ends: list[tuple[str, int, int]] = []
    push_stack: list[tuple[str, int, int]] = []
    profiles: dict[str, SpanWorkProfile] = {}

    for index, site in enumerate(sites):
        raw_sid = site.get('site_id')
        site_id = int(cast(int | str, raw_sid)) if raw_sid is not None else index + 1
        raw_name, phase = infer_phase_and_name(site)
        name = normalize_range_name(raw_name)
        pc = int(cast(int | str, site['original_pc']))
        if phase == 'start':
            named_starts[name].append((site_id, pc))
            all_starts[name].append((site_id, pc))
            continue
        elif phase == 'push':
            push_stack.append((name, site_id, pc))
            continue
        elif phase == 'end':
            all_ends[name].append((site_id, pc))
            if named_starts[name]:
                start_sid, start_pc = named_starts[name].popleft()
                profiles[f'{start_sid}:{site_id}'] = profile_compiled_span(name, kernel, start_pc, pc)
            else:
                unpaired_ends.append((name, site_id, pc))
            continue
        elif phase == 'pop' and push_stack:
            pop_name, start_sid, start_pc = push_stack.pop()
            profiles[f'{start_sid}:{site_id}'] = profile_compiled_span(pop_name, kernel, start_pc, pc)
            continue
        else:
            continue

    for name, end_sid, end_pc in unpaired_ends:
        preceding = [(sid, pc) for sid, pc in all_starts[name] if pc < end_pc]
        if preceding:
            start_sid, start_pc = max(preceding, key=lambda item: item[1])
            key = f'{start_sid}:{end_sid}'
            if key not in profiles:
                profiles[key] = profile_compiled_span(name, kernel, start_pc, end_pc)
            else:
                continue
        else:
            continue

    for name, leftover in named_starts.items():
        while leftover:
            start_sid, start_pc = leftover.popleft()
            following = [(sid, pc) for sid, pc in all_ends[name] if pc > start_pc]
            if following:
                end_sid, end_pc = min(following, key=lambda item: item[1])
                key = f'{start_sid}:{end_sid}'
                if key not in profiles:
                    profiles[key] = profile_compiled_span(name, kernel, start_pc, end_pc)
                else:
                    continue
            else:
                continue

    return select_profiled_read_basis(profiles)


def profile_site_ranges(
    instructions: Sequence[Instruction],
    sites: Sequence[Mapping[str, object]],
    *,
    spec: MachineSpec | None = None,
    tma_analysis: TmaKernelAnalysis | None = None,
    tma_bytes_by_pc: Mapping[int, int] | None = None,
    compiled: CompiledKernel | None = None,
) -> dict[str, SpanWorkProfile]:
    """Pair start/end and push/pop sites in declaration order and profile each span."""
    kernel = profile_kernel(instructions, spec, compiled, tma_analysis, tma_bytes_by_pc)
    named_starts: defaultdict[str, deque[int]] = defaultdict(deque)
    push_stack: list[tuple[str, int]] = []
    profiles: dict[str, SpanWorkProfile] = {}

    for site in sites:
        raw_name, phase = infer_phase_and_name(site)
        name = normalize_range_name(raw_name)
        pc = int(cast(int | str, site['original_pc']))
        if phase == 'start':
            named_starts[name].append(pc)
            continue
        elif phase == 'push':
            push_stack.append((name, pc))
            continue
        elif phase == 'end' and named_starts[name]:
            start_pc = named_starts[name].popleft()
        elif phase == 'pop' and push_stack:
            name, start_pc = push_stack.pop()
        else:
            continue
        prof = profile_compiled_span(name, kernel, start_pc, pc)
        if name in profiles and (profiles[name].start_pc, profiles[name].end_pc) != (prof.start_pc, prof.end_pc):
            prev = profiles[name]
            profiles[name] = SpanWorkProfile(
                name=name,
                start_pc=min(prev.start_pc, prof.start_pc),
                end_pc=max(prev.end_pc, prof.end_pc),
                confidence='ambiguous_duplicate_name',
                instruction_count=0,
                unit_work={},
                collective_work={},
                collective_size=1,
                memory_bytes={},
                critical_path_cycles=0.0,
                opex_stall_sum=0,
                sync_opcodes={},
                opcode_summary={},
                notes=(
                    f'multiple distinct PC ranges share normalized name {name!r}: '
                    f'[{prev.start_pc:#x}, {prev.end_pc:#x}) and [{prof.start_pc:#x}, {prof.end_pc:#x})',
                ),
                latency_basis=kernel.spec.latency_signature(),
            )
        else:
            profiles[name] = prof
    return select_profiled_read_basis(profiles)


def profile_site_transitions(
    instructions: Sequence[Instruction], sites: Sequence[Mapping[str, object]], *,
    successors: Mapping[int, Set[int]] | None = None, tma_analysis: TmaKernelAnalysis | None = None,
    spec: MachineSpec | None = None, compiled: CompiledKernel | None = None,
) -> dict[str, TransitionProfile]:
    """Count mandatory original instructions once per direct transition, including cyclic regions."""
    kernel = profile_kernel(instructions, spec, compiled, tma_analysis, successors=successors, transitions=True)
    tma_pcs = {pc for pc, op in kernel.by_pc.items() if op.tma is not None}
    profiles: dict[str, TransitionProfile] = {}
    regions = transition_region_facts(kernel.instructions, sites, kernel.successors, tma_pcs, kernel.budget_pcs)
    for key, mandatory, optional, cyclic, repeated, untracked, uncertain_pcs in regions:
        unit_work: dict[str, float] = defaultdict(float)
        predicated: dict[str, float] = defaultdict(float)
        memory_bytes: Counter[str] = Counter()
        collectives: list[int] = []
        for pc in mandatory:
            op = kernel.by_pc[pc]
            row, effect = op.instruction, op.effect
            if op.disabled_issue_unit is not None:
                unit_work[op.disabled_issue_unit] += 1.0
            elif effect.collective_size > 1:
                collectives.append(pc)
            elif effect.unit is not None and effect.work > 0:
                billed = unit_work if row.predicate is None else predicated
                billed[effect.unit] += effect.work
            else:
                pass
            if row.predicate is None:
                for tier, count in effect.memory_transfers:
                    memory_bytes[tier] += count
            else:
                continue
        profiles[key] = TransitionProfile(
            key, len(mandatory), optional, cyclic, dict(unit_work), dict(predicated), dict(memory_bytes),
            tuple(replace(transfer, path_required=transfer.path_required and pc not in repeated) for pc in mandatory
                  if (transfer := kernel.by_pc[pc].tma) is not None), tuple(collectives), untracked,
            tuple(sorted({unit for pc in uncertain_pcs
                          if (unit := kernel.by_pc[pc].disabled_issue_unit or kernel.by_pc[pc].effect.unit) is not None})),
        )
    return profiles
