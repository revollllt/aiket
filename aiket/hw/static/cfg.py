"""Control-flow proofs for span multiplicity and direct site transitions."""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Collection, Iterator, Mapping, Sequence, Set
from typing import TypeVar, cast

from ...isa import Instruction
from ...isa.sm90 import DISABLED_GUARDS


GraphNode = TypeVar('GraphNode', bound=int | str)


def reaches_node(
    sources: Collection[GraphNode], target: GraphNode, graph: Mapping[GraphNode, Collection[GraphNode]],
    allowed: Collection[GraphNode],
) -> bool:
    pending = list(sources)
    seen: set[GraphNode] = set()
    while pending:
        node = pending.pop()
        if node not in allowed or node in seen:
            continue
        elif node == target:
            return True
        else:
            seen.add(node)
            pending.extend(graph[node])
    return False


def can_revisit(
    pc: GraphNode, graph: Mapping[GraphNode, Collection[GraphNode]], allowed: Collection[GraphNode],
) -> bool:
    return reaches_node(graph[pc], pc, graph, allowed)


def span_tma_path_facts(
    instructions: Sequence[Instruction], successors: Mapping[int, Set[int]],
    start_pc: int, end_pc: int, candidates: Collection[int], other_budgets: set[int],
) -> tuple[set[int], bool]:
    """Prove visit counts on completed paths, stopping before the first end instruction."""
    if not (candidates or other_budgets) or start_pc not in successors or start_pc == end_pc:
        return set(), bool(other_budgets)
    else:
        last = instructions[-1]
    falls_through = (last.flow in ('fallthrough', 'reconverge', 'warpsync') or last.predicate is not None
                     or (last.flow == 'branch' and '.DIV' in last.opcode))
    virtual_end = end_pc not in successors and end_pc == last.pc + 16 and falls_through
    graph: dict[int, Collection[int]] = {}
    parents: dict[int, list[int]] = defaultdict(list)
    pending = [start_pc]
    while pending:
        pc = pending.pop()
        if pc in graph:
            continue
        elif pc == end_pc:
            graph[pc] = ()
        elif pc == last.pc and virtual_end:
            graph[pc] = (*successors[pc], end_pc)
        else:
            graph[pc] = successors[pc]
        for child in graph[pc]:
            parents[child].append(pc)
            pending.append(child)
    if end_pc not in graph:
        return set(), bool(other_budgets)
    else:
        corridor = {end_pc}
        pending = [end_pc]
    while pending:
        for parent in parents[pending.pop()]:
            if parent in corridor:
                continue
            else:
                corridor.add(parent)
                pending.append(parent)
    untracked = not other_budgets.isdisjoint(corridor - {end_pc})
    if can_revisit(start_pc, graph, corridor):
        return set(), untracked
    else:
        return {pc for pc in candidates if pc in corridor and not can_revisit(pc, graph, corridor)
                and not reaches_node((start_pc,), end_pc, graph, corridor - {pc})}, untracked


def exactly_once_span_pcs(
    instructions: Sequence[Instruction], successors: Mapping[int, Set[int]],
    start_pc: int, end_pc: int, candidates: Collection[int],
) -> set[int]:
    mandatory, _ = span_tma_path_facts(instructions, successors, start_pc, end_pc, candidates, set())
    return mandatory


def direct_transition_regions(
    instructions: Sequence[Instruction], sites: Sequence[Mapping[str, object]], successors: Mapping[int, Set[int]],
) -> Iterator[tuple[str, tuple[int, ...], int, bool]]:
    """Yield direct boundary pairs, their dominating original PCs, optional PC count and cycle flag."""
    for key, mandatory, optional, cyclic, _, _ in transition_region_facts(instructions, sites, successors, ()):
        yield key, mandatory, optional, cyclic


def transition_region_facts(
    instructions: Sequence[Instruction], sites: Sequence[Mapping[str, object]], successors: Mapping[int, Set[int]],
    revisit_candidates: Collection[int], budget_pcs: Collection[int] = (),
) -> Iterator[tuple[str, tuple[int, ...], int, bool, set[int], bool]]:
    """Include revisitable candidate PCs in the same boundary-cut graph as the dominance proof."""
    if not instructions:
        return
    else:
        by_pc_sites: dict[int, list[str]] = defaultdict(list)
    for site in sites:
        by_pc_sites[int(cast(int, site['original_pc']))].append(str(site['site_id']))

    # PC nodes execute U instructions. Boundary and conditional-exit selector nodes execute no U work.
    graph: dict[int | str, tuple[int | str, ...]] = {}
    targets: dict[int, int | str] = {}
    boundaries = {'exit'}
    for row in instructions:
        first: int | str = row.pc
        if row.flow == 'exit' and row.predicate not in DISABLED_GUARDS:
            first = f'exit@{row.pc}'
            graph[first] = ('exit', row.pc) if row.predicate is not None else ('exit',)
        else:
            pass
        for site_id in reversed(by_pc_sites[row.pc]):
            graph[site_id] = (first,)
            boundaries.add(site_id)
            first = site_id
        targets[row.pc] = first
    for row in instructions:
        graph[row.pc] = tuple(targets[pc] for pc in sorted(successors[row.pc]))
    graph['entry'] = (targets[instructions[0].pc],)
    sources = deque(['entry'])
    discovered = {'entry'}
    while sources:
        source = sources.popleft()
        # Separate the source occurrence from a later visit to the same site.
        local: dict[int | str, tuple[int | str, ...]] = {'after': graph[source]}
        parents: dict[int | str, list[int | str]] = defaultdict(list)
        stack: list[tuple[int | str, Iterator[int | str]]] = [('after', iter(graph[source]))]
        postorder: list[int | str] = []
        sinks: list[str] = []
        while stack:
            node, children = stack[-1]
            child = next(children, None)
            if child is None:
                stack.pop()
                postorder.append(node)
                continue
            else:
                parents[child].append(node)
            if child in local:
                continue
            elif isinstance(child, str) and child in boundaries:
                sinks.append(child)
                local[child] = ()
            else:
                local[child] = graph[child]
            stack.append((child, iter(local[child])))

        # Immediate dominators in reverse postorder, shared by every destination.
        order = list(reversed(postorder))
        rank = {node: i for i, node in enumerate(order)}
        idom: dict[int | str, int | str] = {'after': 'after'}
        changed = True
        while changed:
            changed = False
            for node in order[1:]:
                known = (pred for pred in parents[node] if pred in idom)
                common = next(known)
                for pred in known:
                    while pred != common:
                        if rank[pred] > rank[common]:
                            pred = idom[pred]
                        else:
                            common = idom[common]
                if idom.get(node) == common:
                    continue
                else:
                    idom[node] = common
                    changed = True

        # Nodes left by topological peeling are on, or downstream of, a reachable cycle.
        indegree = {node: len(parents[node]) for node in local}
        ready: deque[int | str] = deque(['after'])
        while ready:
            for child in local[ready.popleft()]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
                else:
                    continue
        for sink in sinks:
            ancestors: set[int | str] = {sink}
            work: list[int | str] = [sink]
            while work:
                for pred in parents[work.pop()]:
                    if pred in ancestors:
                        continue
                    else:
                        ancestors.add(pred)
                        work.append(pred)
            mandatory: list[int] = []
            node = idom[sink]
            while node != 'after':
                if isinstance(node, int):
                    mandatory.append(node)
                else:
                    pass
                node = idom[node]
            optional = sum(isinstance(pc, int) for pc in ancestors) - len(mandatory)
            cyclic = indegree[sink] > 0
            repeated = {pc for pc in mandatory if cyclic and pc in revisit_candidates
                        and can_revisit(pc, local, ancestors)}
            untracked = bool(ancestors.intersection(budget_pcs).difference(mandatory))
            yield f'{source}:{sink}', tuple(sorted(mandatory)), optional, cyclic, repeated, untracked
            if sink != 'exit' and sink not in discovered:
                sources.append(sink)
                discovered.add(sink)
            else:
                continue
