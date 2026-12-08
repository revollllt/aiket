"""Control-flow proofs for span multiplicity and direct site transitions."""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Collection, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass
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


def immediate_dominators(postorder: Sequence[GraphNode],
                         parents: Mapping[GraphNode, Collection[GraphNode]]) -> dict[GraphNode, GraphNode]:
    """Intersect predecessor chains in reverse postorder from the unique entry."""
    order = list(reversed(postorder))
    rank = {node: i for i, node in enumerate(order)}
    idom = {order[0]: order[0]}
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

    return idom


@dataclass(frozen=True)
class SpanCfgFacts:
    resolved: bool = False
    corridor_pcs: frozenset[int] = frozenset()
    mandatory_pcs: frozenset[int] = frozenset()
    branch_count: int = 0
    cyclic: bool = False
    has_out_of_line_path: bool = False
    has_escaping_path: bool = False
    revisitable_start: bool = False
    execution_order: tuple[int, ...] = ()


def analyze_span_cfg(instructions: Sequence[Instruction], successors: Mapping[int, Set[int]],
                     start_pc: int, end_pc: int) -> SpanCfgFacts:
    """Analyze completed visits, cutting the whole-kernel graph before the first end PC."""
    if not instructions or start_pc not in successors or end_pc <= start_pc:
        return SpanCfgFacts()
    last = instructions[-1]
    falls_through = (last.flow in ('fallthrough', 'reconverge', 'warpsync') or last.predicate is not None
                     or (last.flow == 'branch' and '.DIV' in last.opcode))
    virtual_end = end_pc not in successors and end_pc == last.pc + 16 and falls_through
    graph: dict[int, Collection[int]] = {}
    parents: dict[int, list[int]] = defaultdict(list)
    # Finish nodes in DFS order for the dominator pass. The end node is a sink.
    pending = [(start_pc, False)]
    postorder: list[int] = []
    while pending:
        pc, finishing = pending.pop()
        if finishing:
            postorder.append(pc)
            continue
        elif pc in graph:
            continue
        elif pc == end_pc:
            graph[pc] = ()
        elif pc not in successors:
            return SpanCfgFacts()
        elif pc == last.pc and virtual_end:
            graph[pc] = (*successors[pc], end_pc)
        else:
            graph[pc] = successors[pc]
        pending.append((pc, True))
        for child in graph[pc]:
            parents[child].append(pc)
            pending.append((child, False))
    if end_pc not in graph:
        return SpanCfgFacts()
    else:
        corridor = {end_pc}
        ancestors = [end_pc]
    while ancestors:
        for parent in parents[ancestors.pop()]:
            if parent in corridor:
                continue
            else:
                corridor.add(parent)
                ancestors.append(parent)
    corridor_postorder = [pc for pc in postorder if pc in corridor]
    idom = immediate_dominators(corridor_postorder, parents)
    mandatory: set[int] = set()
    pc = end_pc
    while pc != start_pc:
        pc = idom[pc]
        mandatory.add(pc)
    executed = frozenset(corridor - {end_pc})
    # After peeling the synthetic entry edge, a backedge into start still counts.
    indegree = {pc: len(parents[pc]) for pc in corridor}
    ready = deque(pc for pc in corridor if indegree[pc] == 0)
    peeled = 0
    while ready:
        pc = ready.popleft()
        peeled += 1
        for child in graph[pc]:
            if child not in corridor:
                continue
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
            else:
                continue
    # A conditional EXIT also escapes implicitly: control_flow records only its fallthrough.
    conditional_exit = any(row.pc in executed and row.flow == 'exit' and row.predicate is not None
                           and row.predicate not in DISABLED_GUARDS for row in instructions)
    branches = sum(len(corridor.intersection(graph[pc])) > 1 for pc in executed)
    cyclic = peeled < len(corridor)
    out_of_line = any(not start_pc <= pc < end_pc for pc in executed)
    escaping = conditional_exit or any(child not in corridor for pc in executed for child in graph[pc])
    # Reverse DFS postorder is execution order on a single acyclic path.
    order = (tuple(pc for pc in reversed(corridor_postorder) if pc != end_pc)
             if not (branches or cyclic or out_of_line or escaping) else ())
    return SpanCfgFacts(True, executed, frozenset(mandatory), branches, cyclic, out_of_line, escaping,
                        any(parent in executed for parent in parents.get(start_pc, ())), order)


def span_tma_path_facts(
    instructions: Sequence[Instruction], successors: Mapping[int, Set[int]],
    start_pc: int, end_pc: int, candidates: Collection[int], other_budgets: set[int],
    facts: SpanCfgFacts | None = None,
) -> tuple[set[int], bool]:
    """Keep the stricter exactly-once criterion for TMA multiplicity."""
    if facts is None:
        facts = analyze_span_cfg(instructions, successors, start_pc, end_pc)
    else:
        pass
    if not facts.resolved:
        return set(), bool(other_budgets)
    untracked = not facts.corridor_pcs.isdisjoint(other_budgets)
    if facts.revisitable_start:
        return set(), untracked
    return {pc for pc in facts.mandatory_pcs.intersection(candidates)
            if not facts.cyclic or not can_revisit(pc, successors, facts.corridor_pcs)}, untracked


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
    for key, mandatory, optional, cyclic, _, _, _ in transition_region_facts(instructions, sites, successors, ()):
        yield key, mandatory, optional, cyclic


def transition_region_facts(
    instructions: Sequence[Instruction], sites: Sequence[Mapping[str, object]], successors: Mapping[int, Set[int]],
    revisit_candidates: Collection[int], budget_pcs: Collection[int] = (),
) -> Iterator[tuple[str, tuple[int, ...], int, bool, set[int], bool, set[int]]]:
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

        idom = immediate_dominators(postorder, parents)
        # Reverse DFS in finishing order isolates the strongly connected components.
        # Compute repeatability once per source, including mandatory instructions in loops.
        seen: set[int | str] = set()
        cyclic_nodes: set[int | str] = set()
        for root in reversed(postorder):
            if root in seen:
                continue
            seen.add(root)
            component = {root}
            pending = [root]
            while pending:
                for parent in parents[pending.pop()]:
                    if parent in seen:
                        continue
                    seen.add(parent)
                    component.add(parent)
                    pending.append(parent)
            if len(component) > 1 or root in local[root]:
                cyclic_nodes.update(component)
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
            optional_pcs = {pc for pc in ancestors if isinstance(pc, int)}.difference(mandatory)
            cyclic = not cyclic_nodes.isdisjoint(ancestors)
            repeated = {pc for pc in mandatory if pc in cyclic_nodes and pc in revisit_candidates}
            untracked = bool(ancestors.intersection(budget_pcs).difference(mandatory))
            yield f'{source}:{sink}', tuple(sorted(mandatory)), len(optional_pcs), cyclic, repeated, untracked, optional_pcs.union(pc for pc in mandatory if pc in cyclic_nodes)
            if sink != 'exit' and sink not in discovered:
                sources.append(sink)
                discovered.add(sink)
            else:
                continue
