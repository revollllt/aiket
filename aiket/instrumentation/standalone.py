"""Standalone SM90/SM120 SM-clock binary splicer without an external profiler runtime.

Splices a zero-atomic per-warp UR-addressed SM-clock recorder directly into an
unmarked SM90 or SM120 cubin:
  * Appends one 8-byte aligned uint64 trace-buffer pointer kernel parameter.
  * Computes per-warp slab base/cursor in completely untouched uniform register
    pairs (0 persistent GPRs) and captures entry (globaltimer, SM clock, smid).
  * Uses physical-availability analysis (logical liveness + WGMMA/QGMMA open/
    committed/fence holds + ordinary scoreboard holds + role register quotas)
    to reuse local dead GPRs and predicates (+0 GPRs on typical sites).
  * Automatically preserves a live predicate via SEL/ISETP when all 7 predicates
    are live at an exact site PC (e.g., dense WGMMA/softmax boundaries).
  * Redirects conditional early EXITs to cold exit-anchor stubs so active
    fall-through warps execute zero exit-anchor instructions.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, cast

from ..placement.auto_sites import omit_auto_sites
from ..isa.elf import Cubin
from ..isa.flow import ScoreboardHolds, control_flow, issue_constraints, register_definitions, scoreboard_holds
from .occupancy import OccupancyQuery, check_residency, occupancy_neutral_gpr_headroom, register_headroom
from .probes import build_init_words, build_reg_end_words, build_reg_init_words, build_reg_start_words
from .probes import init_slab_bytes as init_slab_bytes
from .relocation import place_exits, plan_brx_jump_tables, plan_call_rel_returns, relocate
from .schedule import (
    PENDING_WAIT, PROBE_SCHEDULES, ProbeSchedule, RecordUnavailable, encode_records, place_records,
    schedule_packed, schedule_single_sinks, writeback_candidates,
)
from .scratch import (
    RecordBoundsUnavailable, Scratch, ScratchUnavailable, allocate_warp_slab, even_gpr_pairs, pick_free_gprs,
    usable_gpr_cap,
)
from ..isa import Instruction, UnsupportedStaticDecodeError, arch_spec
from ..isa.common import DISABLED_GUARDS
from ..isa.opcodes import QUALIFIED_CALL_RET_OPCODES, UNSUPPORTED_CONTROL_OPCODES
from ..isa.lineinfo import KernelImage, line_info_listing, parse_source_rows, pick_caller_frame
from ..isa.operands import parse_life_listing, parse_listing
from ..placement.payload import resolve_explicit_payload_expr
from ..placement.plan import implicit_sites
from ..placement.ranges import audit_site_ranges
from ..isa.roles import register_budgets
from ..placement.sites import (
    MAX_STANDALONE_SITES, RECORD_MODES, SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES, SpliceConfig,
    StandaloneSite, check_plan_output, default_trace_capacity, infer_phase_and_name,
)

DEFAULT_WINDOW_SHIFT = 3


def life_listing(original: Path, image: Cubin) -> str:
    """Some nvdisasm releases require the complete image for register life ranges."""
    executable = shutil.which('nvdisasm')
    if executable is None:
        raise FileNotFoundError('nvdisasm must be available on PATH')
    command = [executable, '--print-life-ranges']
    path = str(original.resolve())
    proc = subprocess.run([*command, '--cuda-function-index', str(image.symbol_index), path],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode == 0:
        return proc.stdout
    if 'Invalid register count' in proc.stderr:
        return subprocess.run([*command, path], stdout=subprocess.PIPE, text=True, check=True).stdout
    raise subprocess.CalledProcessError(proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr)


def recover_instruction_table(original: Path, report: Mapping[str, object]) -> dict[str, object]:
    """Enrich an older report only from its exact original cubin."""
    raw = original.read_bytes()
    if hashlib.sha256(raw).hexdigest() != report.get('original_cubin_sha256'):
        raise ValueError('Cannot verify --cubin against original_cubin_sha256 in patched.json')
    image = Cubin.parse(raw, str(report['kernel']))
    if report.get('analysis_mode') == 'native_effects':
        listing = life_listing(original, image)
        rows = parse_life_listing(image, listing)
    else:
        listing = line_info_listing(original)
        try:
            rows = parse_listing(image, listing)
        except UnsupportedStaticDecodeError as error:
            return dict(version=1, instructions={r.pc: r.text for r in parse_source_rows(listing, image.kernel)},
                        unknown=str(error))
    return instruction_table(rows, control_flow(rows), listing, image.kernel, image.arch)


def instruction_table(rows: Sequence[Instruction], successors: Mapping[int, set[int]],
                      listing: str, kernel: str, arch: int, *,
                      holds: Mapping[int, ScoreboardHolds] | None = None,
                      constraints: tuple[dict[int, list[int]], dict[int, str]] | None = None) -> dict[str, object]:
    """Keep one lossless original word per PC and share repeated field layouts."""
    lines = {}
    files: list[str] = []
    file_index: dict[str, int] = {}
    file_lines: dict[int, list[int]] = {}
    caller_lines: dict[int, list[int]] = {}
    if '//##' in listing:
        for row in parse_source_rows(listing, kernel):
            if not row.frames:
                continue
            path, line = row.frames[0]
            lines[row.pc] = f'{Path(path).name}:{line}'
            idx = file_index.get(path)
            if idx is None:
                idx = len(files)
                file_index[path] = idx
                files.append(path)
            file_lines[row.pc] = [idx, line]
            caller = pick_caller_frame(row.frames)
            if caller is not None:
                c_path, c_line = caller
                c_idx = file_index.get(c_path)
                if c_idx is None:
                    c_idx = len(files)
                    file_index[c_path] = c_idx
                    files.append(c_path)
                caller_lines[row.pc] = [c_idx, c_line]
    pending, priorities = constraints or issue_constraints(rows, successors, arch)
    holds = scoreboard_holds(rows, successors=successors) if holds is None else holds
    waits = {}
    forms: dict[tuple[tuple[tuple[int, str], ...], str, bool, str, int | None, str | None], int] = {}
    words = {}
    for instruction in rows:
        form = (instruction.fields, instruction.pipeline, instruction.asynchronous, instruction.deferred_barrier(arch),
                instruction.reuse_mask, instruction.scheduling_mark)
        # JSON numbers cannot preserve a 128-bit instruction in the browser.
        words[instruction.pc] = (f'{instruction.word:032x}', forms.setdefault(form, len(forms)))
        if not instruction.control.wait_mask:
            continue
        incoming = holds[instruction.pc]
        waits[instruction.pc] = {
            slot: dict(reads=sorted(reg for sb, reg in incoming.reads if sb == slot),
                       writes=sorted(reg for sb, reg in incoming.writes if sb == slot))
            for slot in instruction.control.wait_slots
        }
    encoding = dict(version=1, words=words, pending=pending, waits=waits,
                    group_waits={row.pc: keep for row in rows if (keep := row.wgmma_keep) is not None},
                    priority={pc: level for pc, level in priorities.items() if level != 'normal'},
                    forms=[dict(fields=fields, pipeline=pipe, asynchronous=asynchronous,
                                deferred_barrier=effect, reuse_mask=mask, scheduling_mark=mark)
                           for fields, pipe, asynchronous, effect, mask, mark in forms])
    table: dict[str, object] = dict(version=1, instructions={row.pc: row.text for row in rows}, encoding=encoding,
                                    definitions=register_definitions(rows, successors), lines=lines)
    if files:
        table['files'] = files
        table['file_lines'] = file_lines
    if caller_lines:
        table['caller_lines'] = caller_lines
    return table


def _can_reach(
    starts: Sequence[int],
    target: int,
    successors: Mapping[int, set[int]],
    *,
    blocked: int,
) -> bool:
    """Return True if any CFG path from ``starts`` reaches ``target`` without entering ``blocked``."""
    worklist = [pc for pc in starts if pc != blocked]
    seen = set(worklist)
    while worklist:
        cur = worklist.pop()
        if cur == target:
            return True
        for nxt in successors.get(cur, ()):
            if nxt != blocked and nxt not in seen:
                seen.add(nxt)
                worklist.append(nxt)
    return False


def _can_reach_avoiding(
    starts: Sequence[int],
    target: int,
    successors: Mapping[int, set[int]],
    blocked: set[int],
) -> bool:
    """Return True if any CFG path from ``starts`` reaches ``target`` without entering any PC in ``blocked``."""
    worklist = [pc for pc in starts if pc not in blocked]
    seen = set(worklist)
    while worklist:
        cur = worklist.pop()
        if cur == target:
            return True
        for nxt in successors.get(cur, ()):
            if nxt not in blocked and nxt not in seen:
                seen.add(nxt)
                worklist.append(nxt)
    return False


_WARPGROUP_COLLECTIVE_OPCODES = frozenset({'WARPGROUP.ARRIVE', 'WARPGROUP.DEPBAR.LE'})


def _verify_reg_range_pairing(
    name: str,
    start_pc: int,
    end_pc: int,
    entry_pc: int,
    exit_pcs: Sequence[int],
    successors: Mapping[int, set[int]],
    record_mode: str,
    rows_by_pc: Mapping[int, Instruction] | None = None,
) -> None:
    """Prove dynamic start/end pairing and non-divergent participation before splicing register-only counters."""
    # 1. Every path from entry to end_pc must first pass through start_pc (start strictly dominates end).
    if _can_reach([entry_pc], end_pc, successors, blocked=start_pc):
        raise ValueError(
            f'{record_mode} mode refuses range {name!r}: end PC {end_pc:#x} is reachable from entry '
            f'without passing start PC {start_pc:#x}'
        )
    # 2. Every path from end_pc back to end_pc must pass through start_pc (no consecutive ends).
    if _can_reach(list(successors.get(end_pc, ())), end_pc, successors, blocked=start_pc):
        raise ValueError(
            f'{record_mode} mode refuses range {name!r}: end PC {end_pc:#x} can execute twice '
            f'without an intervening start PC {start_pc:#x}'
        )
    # 3. Every path from start_pc back to start_pc must pass through end_pc (no consecutive starts).
    if _can_reach(list(successors.get(start_pc, ())), start_pc, successors, blocked=end_pc):
        raise ValueError(
            f'{record_mode} mode refuses range {name!r}: start PC {start_pc:#x} can execute twice '
            f'without an intervening end PC {end_pc:#x}'
        )
    # 4. In reg-last, a half-open final iteration (start -> EXIT without end) would pair new start with old end.
    if record_mode == 'reg-last':
        for epc in exit_pcs:
            if _can_reach(list(successors.get(start_pc, ())), epc, successors, blocked=end_pc):
                raise ValueError(
                    f'reg-last mode refuses range {name!r}: start PC {start_pc:#x} can reach EXIT {epc:#x} '
                    f'without passing end PC {end_pc:#x}'
                )
    # 5. Refuse reconvergent lane-predicated bypasses around the measured range into a shared EXIT:
    # if some lanes skip [start, end] and reconverge at EXIT, ELECT can pick a skipping lane (count==0)
    # and silently lose the warp's measurement.
    # Exception (sound warpgroup-aligned uniformity): if every CFG path from branch `pc` to both
    # `start_pc` and `end_pc` must pass through an unpredicated full-warpgroup `.sync.aligned`
    # collective (USETMAXREG.*, WARPGROUP.ARRIVE, WARPGROUP.DEPBAR.LE), then by PTX ISA semantics
    # all 32 lanes of any participating warp must take the collective-reaching side uniformly at `pc`.
    if rows_by_pc is not None:
        collectives = {
            pc for pc, r in rows_by_pc.items()
            if r.predicate is None and (r.opcode in _WARPGROUP_COLLECTIVE_OPCODES or r.family == 'USETMAXREG')
        }
        for epc in exit_pcs:
            if not _can_reach([end_pc], epc, successors, blocked=-1):
                continue
            if not _can_reach([entry_pc], epc, successors, blocked=end_pc):
                continue
            for pc, succs in successors.items():
                if len(succs) < 2:
                    continue
                row = rows_by_pc.get(pc)
                if row is None:
                    continue
                pred = row.predicate
                is_uniform_branch = (
                    (pred is not None and pred.lstrip('!').startswith('UP'))
                    or row.opcode == 'BRA.U'
                )
                if is_uniform_branch:
                    continue
                if (any(_can_reach([s], end_pc, successors, blocked=-1) for s in succs)
                        and any(_can_reach([s], epc, successors, blocked=end_pc) for s in succs)):
                    if (collectives
                            and not _can_reach_avoiding(list(succs), start_pc, successors, collectives)
                            and not _can_reach_avoiding(list(succs), end_pc, successors, collectives)):
                        continue
                    raise ValueError(
                        f'{record_mode} mode refuses range {name!r}: non-uniform branch at {pc:#x} '
                        f'can bypass range and reconverge at EXIT {epc:#x} (ELECT may drop warp counts)'
                    )


def _validate_original_payload_registers(
    sites: Sequence[StandaloneSite],
    orig_caps: Mapping[int, int],
) -> None:
    """Verify application payload registers exist in the original register allocation."""
    for site in sites:
        if site.payload_register is None or site.payload_register == 255 or site.original_pc not in orig_caps:
            continue
        cap = usable_gpr_cap(orig_caps[site.original_pc])
        needed_top = site.payload_register + (1 if site.payload_width == 64 else 0)
        if needed_top >= cap:
            raise ValueError(
                f'Payload register R{site.payload_register} for {site.name or site.meaning} at '
                f'{site.original_pc:#x} exceeds guaranteed GPR allocation (usable cap R{cap})'
            )


def _compute_immediate_dominators(
    entry_pc: int,
    successors: Mapping[int, set[int]],
    allowed_pcs: set[int] | None = None,
) -> tuple[dict[int, int], list[int]]:
    """Compute exact immediate dominators (Cooper-Harvey-Kennedy) and RPO order iteratively."""
    postorder: list[int] = []
    visited: set[int] = {entry_pc}
    stack: list[tuple[int, list[int]]] = [(entry_pc, sorted(
        nxt for nxt in successors.get(entry_pc, ()) if allowed_pcs is None or nxt in allowed_pcs
    ))]
    while stack:
        node, children = stack[-1]
        if children:
            nxt = children.pop()
            if nxt not in visited:
                visited.add(nxt)
                stack.append((nxt, sorted(
                    c for c in successors.get(nxt, ()) if allowed_pcs is None or c in allowed_pcs
                )))
        else:
            stack.pop()
            postorder.append(node)
    rpo = list(reversed(postorder))
    rpo_num = {pc: idx for idx, pc in enumerate(rpo)}
    preds: dict[int, list[int]] = {pc: [] for pc in rpo}
    for pc in rpo:
        for nxt in successors.get(pc, ()):
            if nxt in rpo_num:
                preds[nxt].append(pc)

    idom: dict[int, int] = {entry_pc: entry_pc}

    def intersect(b1: int, b2: int) -> int:
        while b1 != b2:
            while rpo_num[b1] > rpo_num[b2]:
                b1 = idom[b1]
            while rpo_num[b2] > rpo_num[b1]:
                b2 = idom[b2]
        return b1

    changed = True
    while changed:
        changed = False
        for pc in rpo[1:]:
            processed = [p for p in preds[pc] if p in idom]
            if not processed:
                continue
            new_idom = processed[0]
            for p in processed[1:]:
                new_idom = intersect(p, new_idom)
            if idom.get(pc) != new_idom:
                idom[pc] = new_idom
                changed = True
    return idom, rpo


def _forward_reachable(
    start_pc: int,
    successors: Mapping[int, set[int]],
    allowed_pcs: set[int] | None = None,
) -> set[int]:
    """Return all CFG PCs reachable from ``start_pc`` (restricted to ``allowed_pcs`` if given)."""
    seen: set[int] = {start_pc}
    worklist = [start_pc]
    while worklist:
        cur = worklist.pop()
        for nxt in successors.get(cur, ()):
            if (allowed_pcs is None or nxt in allowed_pcs) and nxt not in seen:
                seen.add(nxt)
                worklist.append(nxt)
    return seen


def _find_reg_scopes(
    entry_pc: int,
    endpoints: Sequence[int],
    active_exit_pcs: set[int],
    rows_by_pc: Mapping[int, Instruction],
    successors: Mapping[int, set[int]],
    guaranteed_caps: Mapping[int, int],
    scratch: Scratch,
) -> list[tuple[int, int, set[int], list[int]]]:
    """Discover provably safe (init_pc, min_cap, flush_exits, unused_gprs) scopes for register-only probes.

    Always considers global scope (``entry_pc``) first, then role-scoped dominator regions
    (e.g. post-``USETMAXREG.TRY_ALLOC`` warpgroup regions) where:
      1. ``init_pc`` strictly dominates every range endpoint and every EXIT reachable from ``init_pc``;
      2. ``init_pc`` is never re-entered on any cycle (executes at most once per warp);
      3. Every returned GPR is below ``usable_gpr_cap(min_cap(region))``, never read/written anywhere
         in the region, and not held by an in-flight async instruction entering ``init_pc``.
    """
    valid_pcs = set(guaranteed_caps.keys())
    idom, rpo = _compute_immediate_dominators(entry_pc, successors, valid_pcs)
    rpo_num = {pc: idx for idx, pc in enumerate(rpo)}

    def dom_set(pc: int) -> set[int]:
        out: set[int] = set()
        cur = pc
        while cur in idom:
            out.add(cur)
            nxt = idom[cur]
            if nxt == cur:
                break
            cur = nxt
        return out

    common = dom_set(endpoints[0])
    for ep in endpoints[1:]:
        common &= dom_set(ep)
    ordered_doms = sorted(common, key=lambda pc: rpo_num[pc])

    # Keep strategic dominator boundaries: entry_pc, cap-increase boundaries (USETMAXREG TRY_ALLOC),
    # branch-dispatch targets, and the deepest non-loop common dominator.
    candidates: list[int] = [entry_pc]
    deepest_acyclic: int | None = None
    for pc in ordered_doms[1:]:
        if _can_reach(list(successors.get(pc, ())), pc, successors, blocked=entry_pc):
            continue
        deepest_acyclic = pc
        parent = idom[pc]
        cap_increased = guaranteed_caps[pc] > guaranteed_caps[parent]
        is_branch_split = len(successors.get(parent, ())) > 1
        if cap_increased or is_branch_split:
            candidates.append(pc)
    if deepest_acyclic is not None and deepest_acyclic not in candidates:
        candidates.append(deepest_acyclic)

    scopes: list[tuple[int, int, set[int], list[int]]] = []
    seen_keys: set[tuple[int, frozenset[int], tuple[int, ...]]] = set()
    for dom_pc in candidates:
        region = _forward_reachable(dom_pc, successors, valid_pcs)
        flush_exits = {pc for pc in region if pc in active_exit_pcs}
        if not flush_exits:
            continue
        # Every flush EXIT must be dominated by dom_pc so no uninitialized path can flush garbage.
        if dom_pc != entry_pc and any(dom_pc not in dom_set(epc) for epc in flush_exits):
            continue
        min_cap = min(guaranteed_caps[pc] for pc in region)
        usable = usable_gpr_cap(min_cap)
        used_in_region = {
            reg for pc in region
            for reg in rows_by_pc[pc].reads | rows_by_pc[pc].writes
            if reg.startswith('R')
        }
        held_at_dom = (scratch.held(dom_pc) | scratch.tensors[dom_pc].open | scratch.tensors[dom_pc].committed
                       if dom_pc != entry_pc else frozenset())
        unused = [g for g in range(usable) if f'R{g}' not in used_in_region and f'R{g}' not in held_at_dom]
        dedup_key = (min_cap, frozenset(flush_exits), tuple(unused))
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            scopes.append((dom_pc, min_cap, flush_exits, unused))
    return scopes


def _splice_register_only(
    original: Cubin,
    original_listing: str,
    rows: Sequence[Instruction],
    successors: Mapping[int, set[int]],
    sites: Sequence[StandaloneSite],
    *,
    record_mode: str,
    site_plan: Mapping[str, object] | None,
    site_policy: Literal['implicit', 'auto', 'explicit'],
    extra_registers: int | Literal['auto'],
    occupancy: OccupancyQuery | None,
    pack_entry_warpid: bool,
) -> tuple[bytes, dict[str, object]]:
    """Splice register-only precision recorder (reg-sum or reg-last): 0 in-loop STGs, EXIT flush."""
    if site_policy in ('implicit', 'auto'):
        # Auto skeleton/async plans attach point marks (e.g. wgmma_commit_0); keep paired start/end ranges only.
        sites = [s for s in sites if s.phase in ('start', 'end')]
    if not sites:
        raise ValueError(f'{record_mode} mode requires at least one start/end range pair')
    starts: dict[str, StandaloneSite] = {}
    ends: dict[str, StandaloneSite] = {}
    order: list[str] = []
    for site in sites:
        if site.phase not in ('start', 'end'):
            raise ValueError(f'{record_mode} mode supports only paired start/end ranges; got {site.phase!r} ({site.name})')
        if (site.payload_register is not None or site.payload_ur is not None
                or site.payload_addend is not None or site.payload_width != 32):
            raise ValueError(f'{record_mode} mode does not support payloads (site {site.name})')
        name = site.name or site.meaning
        if name not in order:
            order.append(name)
        bucket = starts if site.phase == 'start' else ends
        if name in bucket:
            raise ValueError(f'{record_mode} mode requires unique start/end per range name; duplicate {site.phase} for {name!r}')
        bucket[name] = site
    paired: list[tuple[str, StandaloneSite, StandaloneSite]] = []
    for name in order:
        if name not in starts or name not in ends:
            raise ValueError(f'{record_mode} mode requires matched start/end sites for {name!r}')
        if starts[name].original_pc == ends[name].original_pc:
            raise ValueError(f'{record_mode} mode requires distinct start and end PCs for {name!r}')
        paired.append((name, starts[name], ends[name]))

    spec = arch_spec(original.arch)
    arch = spec.arch
    entry_pc = rows[0].pc
    entry_is_branch_target = any(0 in targets for targets in successors.values())
    exit_rows = [row for row in rows if row.flow == 'exit' and row.predicate not in DISABLED_GUARDS]
    exit_pcs = [row.pc for row in exit_rows]
    exit_pred_by_pc = {row.pc: row.predicate for row in exit_rows}
    rows_by_pc = {row.pc: row for row in rows}
    for name, s_site, e_site in paired:
        _verify_reg_range_pairing(
            name, s_site.original_pc, e_site.original_pc, entry_pc, exit_pcs, successors, record_mode,
            rows_by_pc=rows_by_pc,
        )
    brx_plans = plan_brx_jump_tables(original, rows, successors)
    call_return_movs = plan_call_rel_returns(rows, successors)
    is_dynamic_regs = any(row.family == 'USETMAXREG' for row in rows)
    endpoints = [pc for _, s_site, e_site in paired for pc in (s_site.original_pc, e_site.original_pc)]

    # Needs only 1 untouched even UR pair (2 UR + 0 UP) + 1 init_ur.
    used_urs = {reg for row in rows for reg in row.reads | row.writes if reg.startswith('U')}
    for row in rows:
        for match in re.finditer(r'g?desc\[UR(\d+)\]', row.text):
            base = int(match[1])
            used_urs.update((f'UR{base}', f'UR{base + 1}'))
    ur_pairs = [r for r in range(0, spec.max_scratch_ur, 2)
                if f'UR{r}' not in used_urs and f'UR{r + 1}' not in used_urs]
    if not ur_pairs:
        raise ValueError(f'{record_mode} mode requires one untouched even UR pair; none free')
    ur_base_pair = ur_pairs[0]
    slab_bytes = WARP_HEADER_BYTES + WARP_RECORD_BYTES * len(paired)

    neutral_headroom, neutral_reason = occupancy_neutral_gpr_headroom(original, is_dynamic_regs)
    static_headroom, static_reason = register_headroom(original, is_dynamic_regs)
    if extra_registers == 'auto':
        max_extra = neutral_headroom
        if occupancy is not None and not is_dynamic_regs and not (original.required_cluster_dims() or original.has_explicit_cluster()):
            max_extra = max(max_extra, static_headroom)
    else:
        if extra_registers > max(static_headroom, neutral_headroom):
            raise ValueError(static_reason or neutral_reason or f'Requested extra_registers={extra_registers} exceeds headroom')
        max_extra = extra_registers

    per_range = 3 if record_mode == 'reg-sum' else 2
    needed_persistent = per_range * len(paired)
    chosen: tuple[int, Scratch, list[int], int, list[int], list[dict[str, object]],
                  list[tuple[int, int, int]], list[int], int, int, int, set[int], list[int]] | None = None
    last_error = f'need {needed_persistent} persistent GPRs'

    growth_candidates = [0, *range(1, max_extra + 1)] if extra_registers == 'auto' else [extra_registers]
    for growth in growth_candidates:
        cand_regs = original.register_count + growth
        cand_budgets = register_budgets(rows, cand_regs, successors=successors)
        if any(ep not in cand_budgets.guaranteed_caps for ep in endpoints):
            last_error = 'site unreachable under register-budget analysis'
            continue
        cand_scratch = Scratch(rows, successors, cand_budgets.guaranteed_caps, sites)
        entry_live = frozenset() if entry_is_branch_target else cand_scratch.live[entry_pc]
        init_urs = [r for r in range(spec.max_scratch_ur, -1, -1) if r not in {ur_base_pair, ur_base_pair + 1}]
        init_ur = next((r for r in init_urs if f'UR{r}' not in used_urs),
                       next((r for r in init_urs if f'UR{r}' not in entry_live), None))
        if init_ur is None:
            raise ValueError(f'{record_mode} mode requires one temporary UR dead at kernel entry for INIT')

        active_exits = {pc for pc in exit_pcs if pc in cand_budgets.guaranteed_caps}
        scopes = _find_reg_scopes(
            entry_pc, endpoints, active_exits, rows_by_pc, successors, cand_budgets.guaranteed_caps, cand_scratch,
        )
        # Prefer global scope when it has enough unused GPRs; otherwise try role-scoped regions with largest pool.
        scopes.sort(key=lambda sc: (0 if (sc[0] == entry_pc and len(sc[3]) >= needed_persistent) else 1, -len(sc[3]), sc[0]))

        for reg_init_pc, scope_min_cap, flush_exits, free_pool in scopes:
            if record_mode == 'reg-last' and any(exit_pred_by_pc.get(epc) is not None for epc in flush_exits):
                last_error = (
                    'reg-last mode refuses kernels with conditional/divergent EXITs in the measured scope '
                    '(t_end == 0 is a valid wrapped clock); use --record-mode reg-sum instead'
                )
                continue
            if len(free_pool) < needed_persistent:
                last_error = (f'need {needed_persistent} persistent GPRs below R{usable_gpr_cap(scope_min_cap)} '
                              f'(scope init {reg_init_pc:#x}), found {len(free_pool)} (growth=+{growth})')
                continue

            # Prefer even pairs for (r_sum, r_cnt) or (r_start, r_end) so EXIT uses STG.64.
            avail = list(free_pool)
            alloc_ranges: list[dict[str, object]] = []
            flush_slots: list[tuple[int, int, int]] = []
            persistent_list: list[int] = []
            for idx, (name, s_site, e_site) in enumerate(paired):
                pairs_avail = even_gpr_pairs(avail)
                if pairs_avail:
                    r_lo = pairs_avail[0]
                    r_hi = r_lo + 1
                    avail.remove(r_lo)
                    avail.remove(r_hi)
                else:
                    r_lo, r_hi = avail.pop(0), avail.pop(0)
                offset = WARP_HEADER_BYTES + WARP_RECORD_BYTES * idx
                flush_slots.append((offset, r_lo, r_hi))
                if record_mode == 'reg-sum':
                    r_start = avail.pop(0)
                    persistent_list.extend([r_start, r_lo, r_hi])
                    alloc_ranges.append(dict(
                        range_index=idx, name=name, start_pc=s_site.original_pc, end_pc=e_site.original_pc,
                        offset_bytes=offset, r_start=r_start, r_sum=r_lo, r_cnt=r_hi,
                    ))
                else:
                    persistent_list.extend([r_lo, r_hi])
                    alloc_ranges.append(dict(
                        range_index=idx, name=name, start_pc=s_site.original_pc, end_pc=e_site.original_pc,
                        offset_bytes=offset, r_start=r_lo, r_end=r_hi,
                    ))

            reserved_gprs = {f'R{g}' for g in persistent_list}
            # Only reserve persistent GPRs at PC 0 INIT if zeroing occurs at entry_pc; role-scoped GPRs
            # are initialized later at reg_init_pc (after USETMAXREG.TRY_ALLOC).
            entry_reserved = reserved_gprs if reg_init_pc == entry_pc else frozenset()
            entry_cap = usable_gpr_cap(cand_scratch.caps[entry_pc])
            if entry_is_branch_target:
                entry_unavail = set(entry_reserved)
            else:
                e_holds = cand_scratch.holds[entry_pc]
                entry_unavail = set(entry_live) | {r for _, r in e_holds.reads | e_holds.writes} | entry_reserved
            try:
                entry_gprs = pick_free_gprs(entry_unavail, entry_cap, 4, prefer_second_pair=True)
            except ScratchUnavailable as err:
                last_error = f'INIT scratch unavailable (growth=+{growth}): {err}'
                continue
            entry_preds = [p for p in range(7) if f'P{p}' not in entry_unavail]
            if not entry_preds:
                raise ValueError('No free predicate at kernel entry PC 0x0 for INIT probe')

            end_tmps: list[int] = []
            tmp_ok = True
            if record_mode == 'reg-sum':
                for item in alloc_ranges:
                    epc = cast(int, item['end_pc'])
                    unavail_end, _ = cand_scratch.unavailable_at(epc)
                    cap_end = usable_gpr_cap(cand_scratch.caps[epc])
                    free_tmp = [g for g in range(cap_end) if f'R{g}' not in (unavail_end | reserved_gprs)]
                    if not free_tmp:
                        last_error = f'no local scratch GPR at end PC {epc:#x} (growth=+{growth})'
                        tmp_ok = False
                        break
                    end_tmps.append(free_tmp[0])
                    item['r_tmp'] = free_tmp[0]
            if not tmp_ok:
                continue

            # Test EXIT allocation (flushing only at flush_exits) before committing.
            test_ins: dict[int, list[int]] = {}
            try:
                place_exits(
                    cand_scratch, test_ins, arch=arch, ur_base_pair=ur_base_pair, ring_head=None,
                    reserved_gprs=reserved_gprs, reg_flush_slots=flush_slots, reg_flush_exits=flush_exits,
                )
            except (ScratchUnavailable, ValueError) as err:
                last_error = f'EXIT scratch unavailable (growth=+{growth}): {err}'
                continue

            chosen = (growth, cand_scratch, entry_gprs, entry_preds[0], persistent_list,
                      alloc_ranges, flush_slots, end_tmps, init_ur, reg_init_pc, scope_min_cap,
                      flush_exits, free_pool)
            break
        if chosen is not None:
            break

    if chosen is None:
        raise ValueError(
            f'{record_mode} mode could not allocate {needed_persistent} persistent GPRs ({last_error}). '
            f'Try fewer ranges or --extra-registers auto.'
        )

    (growth, scratch, entry_gprs, entry_pred, persistent_list, alloc_ranges, flush_slots,
     end_tmps, init_ur, reg_init_pc, scope_min_cap, flush_exits, scope_free_pool) = chosen
    target_register_count = original.register_count + growth
    reserved_gprs = {f'R{g}' for g in persistent_list}
    required_dims = original.required_cta_dims()
    init_1d_cta = required_dims is not None and required_dims[0] > 0 and required_dims[1:] == (1, 1)

    container = Cubin.parse(original.original, original.kernel)
    param_ordinal, c0_param_offset = container.append_u64_parameter()
    init_words = build_init_words(
        c0_param_offset, slab_bytes, ur_base_pair, ur_base_pair, init_ur,
        entry_gprs[0], entry_gprs[2], entry_gprs[3], entry_pred,
        init_1d_cta=init_1d_cta, arch=arch, pack_entry_warpid=pack_entry_warpid,
        advance_cursor=False,
    )
    reg_zero_words = build_reg_init_words(persistent_list)
    if reg_init_pc == entry_pc:
        init_words.extend(reg_zero_words)
        insertion: dict[int, list[int]] = {entry_pc: init_words.copy()}
    else:
        insertion = {entry_pc: init_words.copy(), reg_init_pc: reg_zero_words}
    site_reports: list[dict[str, object]] = []
    site_id = 1
    for idx, (name, s_site, e_site) in enumerate(paired):
        rinfo = alloc_ranges[idx]
        r_start = cast(int, rinfo['r_start'])
        start_words = build_reg_start_words(r_start)
        insertion.setdefault(s_site.original_pc, []).extend(start_words)
        if record_mode == 'reg-sum':
            end_words = build_reg_end_words(
                record_mode, r_start, cast(int, rinfo['r_sum']), cast(int, rinfo['r_cnt']), end_tmps[idx],
            )
        else:
            end_words = build_reg_end_words(record_mode, r_start, cast(int, rinfo['r_end']), None, None)
        insertion.setdefault(e_site.original_pc, []).extend(end_words)
        site_reports.append({
            'site_id': site_id, 'requested_pc': s_site.original_pc, 'original_pc': s_site.original_pc,
            'window_shift_insns': 0, 'name': name, 'phase': 'start', 'meaning': s_site.meaning,
            'has_payload': False, 'scratch_gpr': r_start, 'probe_instruction_count': len(start_words),
        })
        site_id += 1
        site_reports.append({
            'site_id': site_id, 'requested_pc': e_site.original_pc, 'original_pc': e_site.original_pc,
            'window_shift_insns': 0, 'name': name, 'phase': 'end', 'meaning': e_site.meaning,
            'has_payload': False,
            'scratch_gpr': end_tmps[idx] if record_mode == 'reg-sum' else cast(int, rinfo['r_end']),
            'probe_instruction_count': len(end_words),
        })
        site_id += 1

    exits = place_exits(
        scratch, insertion, arch=arch, ur_base_pair=ur_base_pair, ring_head=None,
        reserved_gprs=reserved_gprs, reg_flush_slots=flush_slots, reg_flush_exits=flush_exits,
    )
    _, relocated_branches, relocated_calls = relocate(
        container, rows, insertion, exits, init_bytes=16 * len(init_words),
        target_register_count=target_register_count, brx_plans=brx_plans, call_return_movs=call_return_movs,
    )
    output_bytes = container.to_bytes()
    emitted_cubin = Cubin.parse(output_bytes, original.kernel)
    if emitted_cubin.register_count != target_register_count:
        raise ValueError('Emitted kernel has a different register count from the selected allocation')

    selection: dict[str, object] = {}
    if growth > 0 and extra_registers == 'auto':
        if occupancy is not None:
            accepted, evidence = check_residency(original, emitted_cubin, occupancy)
            if not accepted:
                raise ValueError(f'{record_mode} mode register growth +{growth} changed CTA occupancy: {evidence}')
            selection = dict(version=1, occupancy_neutral=True, **evidence)
        elif growth <= neutral_headroom:
            selection = dict(
                version=1, occupancy_neutral=True, tested_extra_registers=growth,
                reason='occupancy-neutral SM register plateau',
            )

    bank_operand = re.compile(r'\bc(x?)\s*\[\s*([^\]]+?)\s*\]\s*\[', re.IGNORECASE)
    allowed_bank = r'(?:0x)?0*(?:0|2)' if original.constant2_index() is not None else r'(?:0x)?0+'
    covered = all(
        not indirect and re.fullmatch(allowed_bank, bank, re.IGNORECASE)
        for row in rows if row.predicate not in DISABLED_GUARDS
        for indirect, bank in bank_operand.findall(row.text)
    )
    identity = original.kernel_identity_stream() if covered else None
    report: dict[str, object] = {
        'backend': 'standalone_sm_clock',
        'record_mode': record_mode,
        'reg_ranges': alloc_ranges,
        'reg_scope': {
            'init_pc': reg_init_pc,
            'min_guaranteed_cap': scope_min_cap,
            'flush_exits': sorted(flush_exits),
            'allocated_unused_gprs': scope_free_pool,
        },
        'original_kernel_sha256': hashlib.sha256(identity).hexdigest() if identity is not None else None,
        'original_cubin_sha256': hashlib.sha256(original.original).hexdigest(),
        'arch': original.arch,
        'kernel': original.kernel,
        'original_slots': len(rows),
        'new_slots': len(emitted_cubin.text) // 16,
        'net_slot_growth': len(emitted_cubin.text) // 16 - len(rows),
        'original_register_count': original.register_count,
        'candidate_register_count': emitted_cubin.register_count,
        'extra_registers': growth,
        **({'register_selection': selection} if selection else {}),
        'appended_param_ordinal': param_ordinal,
        'appended_param_offset': container.parameter_size - 8,
        'appended_param_c0_offset': c0_param_offset,
        'ur_base_pair': [ur_base_pair, ur_base_pair + 1],
        'ur_cursor_pair': [ur_base_pair, ur_base_pair + 1],
        'slab_mode': 'register_only',
        'warp_header_bytes': WARP_HEADER_BYTES,
        'warp_record_bytes': WARP_RECORD_BYTES,
        'header_smid_encoding': 'smid16_warpid16' if pack_entry_warpid else 'smid32',
        'capacity_per_warp': len(paired),
        'overflow_mode': 'stop',
        'warp_slab_bytes': slab_bytes,
        'site_id_bits': SITE_ID_BITS,
        'relocated_branches': relocated_branches,
        'relocated_brx': len(brx_plans),
        'relocated_calls': relocated_calls,
        'entry_is_branch_target': entry_is_branch_target,
        'window_shifted_sites': 0,
        'init_instruction_count': len(init_words),
        'init_1d_cta': init_1d_cta,
        'init_coalesced_header_store': entry_gprs[2] % 2 == 0 and entry_gprs[3] == entry_gprs[2] + 1,
        'coalesced_record_sites': 0,
        'elided_zero_payload_sites': 0,
        'cold_exit_stub_count': len(exits.stubs),
        'deduplicated_cold_exit_stubs': len(exits.redirects) - len(exits.stubs),
        'sites': site_reports,
        'sass': instruction_table(rows, successors, original_listing, original.kernel, arch, holds=scratch.holds),
        'exits': exits.reports,
    }
    if site_plan is not None:
        report.update({key: site_plan[key] for key in ('resolution_mode', 'warnings', 'range_audits', 'async_bindings')
                       if key in site_plan})
    static_cluster = original.required_cluster_dims()
    if static_cluster is not None:
        report['static_cluster'] = list(static_cluster)
    if original.has_explicit_cluster():
        report['explicit_cluster'] = True
    return output_bytes, report


def splice_standalone_sm_clock(
    original: Cubin,
    original_listing: str,
    sites: Sequence[StandaloneSite],
    *,
    site_plan: Mapping[str, object] | None = None,
    site_policy: Literal['implicit', 'auto', 'explicit'] = 'auto',
    capacity: int = 64,
    extra_registers: int | Literal['auto'] = 0,
    occupancy: OccupancyQuery | None = None,
    native_effects: bool = False,
    window_shift: int = DEFAULT_WINDOW_SHIFT,
    overflow_mode: str = 'stop',
    pack_entry_warpid: bool = False,
    probe_schedule: str = 'immediate',
    auto_capacity: bool = False,
    force_compact: bool = False,
    record_mode: str = 'timeline',
    line_listing: str | None = None,
) -> tuple[bytes, dict[str, object]]:
    """Splice the SM-clock recorder. Automatic growth requires an ordinary launch preflight.

    The occupancy query must describe this exact launch in its owning CUDA context.
    Without that evidence the automatic path retains the original register count.
    """
    spec = arch_spec(original.arch)
    arch = spec.arch
    if pack_entry_warpid and arch != 90:
        raise ValueError(f'pack_entry_warpid is only verified on SM90; got sm_{arch}')
    if len(sites) > MAX_STANDALONE_SITES:
        raise ValueError(f'Expected 0..{MAX_STANDALONE_SITES} standalone sites; got {len(sites)}')
    if type(capacity) is not int or capacity < 1:
        raise ValueError('capacity must be a positive integer')
    if extra_registers != 'auto' and (type(extra_registers) is not int or extra_registers < 0):
        raise ValueError('extra_registers must be a nonnegative integer or auto')
    if overflow_mode not in {'stop', 'ring'}:
        raise ValueError(f'overflow_mode must be "stop" or "ring"; got {overflow_mode!r}')
    has_wide = any(site.payload_width == 64 for site in sites)
    if has_wide and overflow_mode == 'ring':
        has_narrow = any(site.payload_width != 64 and site.phase != 'sync' for site in sites)
        if has_narrow or capacity % 2 != 0:
            raise ValueError(
                '64-bit wide payloads in ring mode require uniform 2-slot records and even capacity '
                '(or use --overflow stop)'
            )
    if probe_schedule not in PROBE_SCHEDULES:
        raise ValueError(f'Unknown probe schedule {probe_schedule!r}')
    if record_mode not in RECORD_MODES:
        raise ValueError(f'Unknown record_mode {record_mode!r}; expected one of {RECORD_MODES}')
    reader = parse_life_listing if native_effects else parse_listing
    rows = reader(original, original_listing)
    if record_mode != 'timeline':
        site_pcs = {site.original_pc for site in sites}
        missing = sorted(site_pcs.difference(row.pc for row in rows))
        if missing:
            raise ValueError(f'Requested site PCs do not exist in U: {[hex(pc) for pc in missing]}')
        unsupported_cf = [
            (row.pc, row.opcode) for row in rows
            if row.family in UNSUPPORTED_CONTROL_OPCODES
            or (row.family in {'CALL', 'RET'} and row.opcode not in QUALIFIED_CALL_RET_OPCODES)
        ]
        if unsupported_cf:
            sample = ', '.join(f'{op}@{pc:#x}' for pc, op in unsupported_cf[:4])
            raise ValueError(f'Standalone splicer refuses unmodeled indirect/call control flow ({sample})')
        return _splice_register_only(
            original, line_listing or original_listing, rows, control_flow(rows), sites,
            record_mode=record_mode, site_plan=site_plan, site_policy=site_policy,
            extra_registers=extra_registers, occupancy=occupancy,
            pack_entry_warpid=pack_entry_warpid,
        )

    # Explicit increases apply to the full splice. Auto first tries +0 and only
    # borrows occupancy-neutral GPRs when needed (or for SM90 paired writeback).
    is_dynamic_regs = any(row.family == 'USETMAXREG' for row in rows)
    initial_growth = 0 if extra_registers == 'auto' else extra_registers
    target_register_count = original.register_count + initial_growth
    max_growth = 0
    neutral_headroom = 0
    selection: dict[str, object] = {}
    if extra_registers:
        headroom, reason = register_headroom(original, is_dynamic_regs)
        if extra_registers == 'auto':
            if probe_schedule in ('immediate', 'sink'):
                neutral_headroom, _ = occupancy_neutral_gpr_headroom(original, is_dynamic_regs)
            elif probe_schedule == 'packed':
                pass
            elif arch != 90:
                reason = 'requires SM90 paired writeback'
                selection = dict(version=1, reason=reason)
            elif original.required_cluster_dims() or original.has_explicit_cluster():
                reason = 'cluster launch'
                selection = dict(version=1, reason=reason)
            elif headroom and occupancy is None:
                reason = 'launch occupancy unknown'
                selection = dict(version=1, reason=reason)
            else:
                max_growth = min(headroom, 4)
                selection = dict(version=1, reason=reason or 'no additional eligible pairs')
        elif extra_registers > headroom:
            neutral_limit, _ = occupancy_neutral_gpr_headroom(original, is_dynamic_regs)
            if extra_registers > max(headroom, neutral_limit):
                raise ValueError(reason or f'Requested register count {target_register_count} exceeds static MAXREG_COUNT')

    site_pcs = {site.original_pc for site in sites}
    missing = sorted(site_pcs.difference(row.pc for row in rows))
    if missing:
        raise ValueError(f'Requested site PCs do not exist in U: {[hex(pc) for pc in missing]}')

    unsupported_cf = [
        (row.pc, row.opcode) for row in rows
        if row.family in UNSUPPORTED_CONTROL_OPCODES
        or (row.family in {'CALL', 'RET'} and row.opcode not in QUALIFIED_CALL_RET_OPCODES)
    ]
    if unsupported_cf:
        sample = ', '.join(f'{op}@{pc:#x}' for pc, op in unsupported_cf[:4])
        raise ValueError(
            f'Standalone splicer refuses unmodeled indirect/call control flow ({sample})'
        )

    successors = control_flow(rows)
    entry_is_branch_target = any(0 in targets for targets in successors.values())
    call_return_movs = plan_call_rel_returns(rows, successors)

    budgets = register_budgets(rows, target_register_count, successors=successors)
    orig_budgets = budgets if target_register_count == original.register_count else register_budgets(
        rows, original.register_count, successors=successors,
    )
    _validate_original_payload_registers(sites, orig_budgets.guaranteed_caps)
    # The listing CFG includes paths ruled out by correlated TRY_ALLOC
    # results. Only here do we have the actual entry quota and full effects.
    unavailable_pcs = site_pcs - budgets.guaranteed_caps.keys()
    entry_pc = rows[0].pc
    requested_count = len(sites)
    retained_ids: list[int] = []
    # Every reduction drops at least one complete unit. Recompute payload
    # liveness and storage before encoding anything or launching the target.
    while True:
        if unavailable_pcs:
            if (site_policy == 'explicit' or site_plan is None
                    or site_plan.get('resolution_mode') not in ('auto_skeleton', 'auto_async', 'auto_pcsamp')):
                raise ValueError(f'Site at {min(unavailable_pcs):#x} is unreachable under register-budget analysis')
            failed = {site.name for site in sites if site.original_pc in unavailable_pcs}
            reason = 'unreachable under register-budget analysis at ' + ', '.join(map(hex, sorted(unavailable_pcs)))
            unavailable_pcs.clear()
        else:
            scratch = Scratch(rows, successors, budgets.guaranteed_caps, sites)
            entry_live = frozenset() if entry_is_branch_target else scratch.live[entry_pc]
            try:
                slab = allocate_warp_slab(rows, sites, entry_live, capacity=capacity, overflow_mode=overflow_mode,
                                          max_scratch_ur=spec.max_scratch_ur,
                                          auto_capacity=auto_capacity, force_compact=force_compact)
                placed = place_records(sites, scratch, window_shift)
            except (RecordBoundsUnavailable, RecordUnavailable) as error:
                if (isinstance(error, RecordUnavailable) and neutral_headroom > 0
                        and target_register_count < original.register_count + neutral_headroom):
                    # Try minimum occupancy-neutral register growth before omitting or failing.
                    # Payload registers were already validated against original register budgets.
                    promoted = False
                    for extra in range(1, neutral_headroom + 1):
                        cand_regs = original.register_count + extra
                        cand_budgets = register_budgets(rows, cand_regs, successors=successors)
                        cand_scratch = Scratch(rows, successors, cand_budgets.guaranteed_caps, sites)
                        try:
                            placed = place_records(sites, cand_scratch, window_shift)
                        except RecordUnavailable:
                            continue
                        budgets = cand_budgets
                        scratch = cand_scratch
                        target_register_count = cand_regs
                        initial_growth = extra
                        selection = dict(
                            version=1, occupancy_neutral=True, tested_extra_registers=extra,
                            reason='occupancy-neutral SM register plateau',
                        )
                        promoted = True
                        break
                    if promoted:
                        if retained_ids:
                            for record, site_id in zip(placed, retained_ids, strict=True):
                                record.site_id = site_id
                        break
                if site_policy != 'implicit' or site_plan is None:
                    raise
                failed = {error.site.name} if isinstance(error, RecordUnavailable) else {site.name for site in sites}
                reason = str(error)
            else:
                if not retained_ids:
                    break
                for record, site_id in zip(placed, retained_ids, strict=True):
                    record.site_id = site_id
                break
        site_plan = omit_auto_sites(site_plan, failed, reason)
        retained = cast(Sequence[Mapping[str, object]], site_plan['sites'])
        kept = {entry['name'] for entry in retained}
        sites = [site for site in sites if site.name in kept]
        # Existing --auto plans without bindings number reachable records densely.
        bindings = cast(Mapping[str, object], site_plan['async_bindings'])
        if site_policy == 'implicit' or 'wgmma' in bindings or 'tma' in bindings:
            retained_ids = [cast(int, entry['site_id']) for entry in retained]
        else:
            retained_ids = []
    brx_plans = plan_brx_jump_tables(original, rows, successors)

    # INIT and EXIT may also need occupancy-neutral GPR headroom on very tight kernels.
    def _allocate_entry_and_check_exits(cand_scratch: Scratch) -> tuple[list[int], list[int]]:
        e_cap = usable_gpr_cap(cand_scratch.caps[entry_pc])
        if entry_is_branch_target:
            e_unavail: set[str] = set()
        else:
            e_holds = cand_scratch.holds[entry_pc]
            e_unavail = set(entry_live) | {reg for _, reg in e_holds.reads | e_holds.writes}
        e_gprs = pick_free_gprs(e_unavail, e_cap, 4, prefer_second_pair=True)
        e_preds = [p for p in range(7) if f'P{p}' not in e_unavail]
        if not e_preds:
            raise ValueError('No free predicate at kernel entry PC 0x0 for INIT probe')
        r_head = ((slab.cursor_pair, slab.ring_wrap.offset_ur)
                  if slab.ring_wrap is not None and slab.ring_wrap.offset_ur is not None else None)
        place_exits(
            cand_scratch, {}, arch=arch, ur_base_pair=slab.base_pair, ring_head=r_head,
            compact_slab_bytes=slab.size_bytes if slab.compact else None,
            compact_ring=slab.compact and slab.ring_wrap is not None,
        )
        return e_gprs, e_preds

    try:
        entry_gprs, entry_preds = _allocate_entry_and_check_exits(scratch)
    except ScratchUnavailable:
        if neutral_headroom <= initial_growth:
            raise
        entry_gprs, entry_preds = [], []
        for extra in range(initial_growth + 1, neutral_headroom + 1):
            cand_regs = original.register_count + extra
            cand_budgets = register_budgets(rows, cand_regs, successors=successors)
            cand_scratch = Scratch(rows, successors, cand_budgets.guaranteed_caps, sites)
            try:
                entry_gprs, entry_preds = _allocate_entry_and_check_exits(cand_scratch)
                cand_placed = place_records(sites, cand_scratch, window_shift)
            except ScratchUnavailable:
                continue
            if retained_ids:
                for record, site_id in zip(cand_placed, retained_ids, strict=True):
                    record.site_id = site_id
            budgets = cand_budgets
            scratch = cand_scratch
            placed = cand_placed
            target_register_count = cand_regs
            initial_growth = extra
            selection = dict(
                version=1, occupancy_neutral=True, tested_extra_registers=extra,
                reason='occupancy-neutral SM register plateau',
            )
            break
        if not entry_gprs:
            raise
    required_dims = original.required_cta_dims()
    init_1d_cta = required_dims is not None and required_dims[0] > 0 and required_dims[1:] == (1, 1)
    constraints = issue_constraints(rows, successors, arch) if placed else None
    barrier_origins = constraints[0] if constraints else {}
    if probe_schedule == 'immediate':
        plans = [ProbeSchedule(placed, [], {})]
    elif probe_schedule == 'sink':
        sunk_items, sink_fallback = schedule_single_sinks(placed, scratch, arch=arch, overflow_mode=overflow_mode)
        plans = [ProbeSchedule(placed, [], sink_fallback, sunk=sunk_items)]
    elif probe_schedule == 'packed':
        plans = [schedule_packed(placed, scratch, arch=arch, overflow_mode=overflow_mode,
                                 barrier_origins=barrier_origins, compact=slab.compact)]
    else:
        plans = writeback_candidates(
            placed, scratch, arch=arch, max_growth=max_growth, elide_zero_payload=slab.elide_zero_payload,
            barrier_origins=barrier_origins, text_size=len(original.text), automatic=extra_registers == 'auto',
            compact=slab.compact,
        )
        if max_growth and len(plans) == 1 and PENDING_WAIT in plans[0].fallback.values():
            selection['reason'] = PENDING_WAIT

    # Each trial owns its cubin, probe offsets and relocation maps. The
    # original +0 plan is always the final fallback during automatic selection.
    for plan in plans:
        records, pairs, sunk, fallback = plan.records, plan.pairs, plan.sunk, plan.fallback
        packed_pairs = plan.packed_pairs
        shared_boundaries = plan.shared_boundaries
        uniform64_singles = plan.uniform64_singles
        container = Cubin.parse(original.original, original.kernel)
        param_ordinal, c0_param_offset = container.append_u64_parameter()
        init_words = build_init_words(
            c0_param_offset, slab.size_bytes, slab.base_pair, slab.cursor_pair, slab.init_ur,
            entry_gprs[0], entry_gprs[2], entry_gprs[3], entry_preds[0],
            init_1d_cta=init_1d_cta, arch=arch, pack_entry_warpid=pack_entry_warpid,
        )

        insertion = {entry_pc: init_words.copy()}
        encode_records(records, pairs, insertion, arch=arch, slab=slab,
                       interleaved=probe_schedule == 'interleaved', sunk=sunk,
                       packed_pairs=packed_pairs, shared_boundaries=shared_boundaries,
                       uniform64_singles=uniform64_singles)
        ring_head = ((slab.cursor_pair, slab.ring_wrap.offset_ur)
                     if slab.ring_wrap is not None and slab.ring_wrap.offset_ur is not None else None)
        exits = place_exits(
            scratch, insertion, arch=arch, ur_base_pair=slab.base_pair, ring_head=ring_head,
            compact_slab_bytes=slab.size_bytes if slab.compact else None,
            compact_ring=slab.compact and slab.ring_wrap is not None,
        )
        entry_map, relocated_branches, relocated_calls = relocate(
            container, rows, insertion, exits, init_bytes=16 * len(init_words),
            target_register_count=target_register_count + plan.growth, brx_plans=brx_plans,
            call_return_movs=call_return_movs,
        )
        output_bytes = container.to_bytes()
        emitted_cubin = Cubin.parse(output_bytes, original.kernel)
        if emitted_cubin.register_count != target_register_count + plan.growth:
            raise ValueError('Emitted kernel has a different register count from the selected allocation')
        if not plan.growth:
            if initial_growth > 0 and extra_registers == 'auto' and occupancy is not None:
                accepted, evidence = check_residency(original, emitted_cubin, occupancy)
                selection = dict(version=1, occupancy_neutral=accepted, **evidence)
                if not accepted:
                    raise ValueError(f'Occupancy check rejected +{initial_growth} GPR growth: {evidence}')
            break
        assert occupancy is not None
        accepted, evidence = check_residency(original, emitted_cubin, occupancy)
        selection = dict(version=1, **evidence)
        if accepted:
            break

    site_reports = [record.to_report() for record in records]
    # Use scheduled and relocated offsets. Packed followers reuse the leader's
    # sample, and a sunk writeback need not be in the sample's instruction span.
    probe_spans = {record.site_id: (entry_map[record.pc] + record.offset, len(record.words))
                   for record in records if record.words}
    for shared in shared_boundaries:
        for member in shared.members[1:]:
            probe_spans[member.site_id] = probe_spans[shared.leader.site_id]
    window_shifted_sites = sum(record.pc != record.site.original_pc for record in records)

    # Only banks whose contents are in the canonical ELF stream can match across modules.
    bank_operand = re.compile(r'\bc(x?)\s*\[\s*([^\]]+?)\s*\]\s*\[', re.IGNORECASE)
    allowed_bank = r'(?:0x)?0*(?:0|2)' if original.constant2_index() is not None else r'(?:0x)?0+'
    covered = all(
        not indirect and re.fullmatch(allowed_bank, bank, re.IGNORECASE)
        for row in rows if row.predicate not in DISABLED_GUARDS
        for indirect, bank in bank_operand.findall(row.text)
    )
    identity = original.kernel_identity_stream() if covered else None
    # Only the first sample and first store at a shared boundary can see
    # the incoming barrier. Paired stores start with A, even if B has a
    # lower site ID. A clock alone cannot prove that a barrier has drained.
    if barrier_origins:
        skipped_followers = {member.site_id for sb in shared_boundaries for member in sb.members[1:]}
        packed_first_ids = {pair.first.site_id for pair in packed_pairs}
        first_samples: dict[int, int] = {}
        for record in records:
            if record.site_id in skipped_followers:
                continue
            first_samples.setdefault(record.pc, record.site_id)
        first_stores = {
            pc: sid for pc, sid in first_samples.items()
            if (probe_schedule == 'immediate' or sid in fallback) and sid not in packed_first_ids
        }
        first_stores.update({pair.pc: pair.first.site_id for pair in pairs})
        first_stores.update({pair.pc: pair.first.site_id for pair in packed_pairs})
        first_stores.update({item.pc: item.record.site_id for item in sunk})
        origins, _ = issue_constraints(rows, successors, arch, blocking_before=first_stores.keys())
        boundaries = {
            pc: dict(pending=origins.get(pc, []), sample=first_samples.get(pc), store=first_stores.get(pc))
            for pc in sorted(first_samples.keys() | first_stores.keys())
        }
    else:
        boundaries = {}
    report: dict[str, object] = {
        'backend': 'standalone_sm_clock',
        'original_kernel_sha256': hashlib.sha256(identity).hexdigest() if identity is not None else None,
        'original_cubin_sha256': hashlib.sha256(original.original).hexdigest(),
        'arch': original.arch,
        'kernel': original.kernel,
        'original_slots': len(rows),
        'new_slots': len(emitted_cubin.text) // 16,
        'net_slot_growth': len(emitted_cubin.text) // 16 - len(rows),
        'original_register_count': original.register_count,
        'candidate_register_count': emitted_cubin.register_count,
        'extra_registers': initial_growth + plan.growth,
        **({'register_selection': selection} if selection else {}),
        'appended_param_ordinal': param_ordinal,
        'appended_param_offset': container.parameter_size - 8,
        'appended_param_c0_offset': c0_param_offset,
        'ur_base_pair': [slab.base_pair, slab.base_pair + 1],
        'ur_cursor_pair': [slab.cursor_pair, slab.cursor_pair + 1],
        'slab_mode': 'compact' if slab.compact else 'standard',
        **({'slab_alignment_bytes': slab.size_bytes} if slab.compact else {}),
        'warp_header_bytes': WARP_HEADER_BYTES,
        'warp_record_bytes': WARP_RECORD_BYTES,
        'header_smid_encoding': 'smid16_warpid16' if pack_entry_warpid else 'smid32',
        'capacity_per_warp': slab.effective_capacity if sites else 0,
        'overflow_mode': overflow_mode,
        'warp_slab_bytes': slab.size_bytes,
        'site_id_bits': SITE_ID_BITS,
        'relocated_branches': relocated_branches,
        'relocated_brx': len(brx_plans),
        'relocated_calls': relocated_calls,
        'entry_is_branch_target': entry_is_branch_target,
        'window_shifted_sites': window_shifted_sites,
        'init_instruction_count': len(init_words),
        'init_1d_cta': init_1d_cta,
        'init_coalesced_header_store': entry_gprs[2] % 2 == 0 and entry_gprs[3] == entry_gprs[2] + 1,
        'coalesced_record_sites': sum(record.resources.coalesced for record in records),
        'elided_zero_payload_sites': (
            0 if packed_pairs
            else (len(sites) - sum(len(sb.members) - 1 for sb in shared_boundaries)) if slab.elide_zero_payload else 0
        ),
        'cold_exit_stub_count': len(exits.stubs),
        'deduplicated_cold_exit_stubs': len(exits.redirects) - len(exits.stubs),
        'sites': site_reports,
        **({'probe_layout': dict(version=1, spans=probe_spans,
                                 insertions={pc: (entry_map[pc], len(words)) for pc, words in insertion.items()})}
           if records else {}),
        **({'auto_selection': dict(version=1, requested_sites=requested_count, emitted_sites=len(sites),
                                   effective_mode=site_plan['resolution_mode'] if sites else 'auto_cta',
                                   omitted=site_plan.get('omitted', []))}
           if site_policy == 'implicit' and site_plan is not None else {}),
        'sass': instruction_table(rows, successors, line_listing or original_listing, original.kernel, arch, holds=scratch.holds,
                                  constraints=constraints) if sites else None,
        **({'probe_barriers': dict(version=1, boundaries=boundaries)} if boundaries else {}),
        'exits': exits.reports,
    }
    if site_plan is not None:
        report.update({key: site_plan[key] for key in ('resolution_mode', 'warnings', 'range_audits', 'async_bindings')
                       if key in site_plan})
        planned = cast(Sequence[Mapping[str, object]], site_plan['sites'])
        for entry, emitted_site in zip(planned, site_reports, strict=True):
            emitted_site.update({key: entry[key] for key in ('auto_resolution', 'source_resolution') if key in entry})
    if window_shifted_sites:
        audit_site_ranges(report, parse_source_rows(line_listing or original_listing, original.kernel))
    static_cluster = original.required_cluster_dims()
    if static_cluster is not None:
        report['static_cluster'] = list(static_cluster)
    if original.has_explicit_cluster():
        report['explicit_cluster'] = True
    if probe_schedule == 'immediate':
        return output_bytes, report
    if probe_schedule == 'sink':
        sunk_rows = [
            dict(
                site_id=item.record.site_id,
                sample_pc=item.record.pc,
                elect_pc=item.pc if item.elect_pc < 0 else item.elect_pc,
                writeback_pc=item.pc,
                sink_insns=(item.pc - item.record.pc) // 16,
                clock_pc=entry_map[item.record.pc] + item.record.offset,
                store_pc=entry_map[item.pc] + item.record.store_offset,
            )
            for item in sunk
        ]
        report['probe_schedule'] = dict(version=1, requested=probe_schedule, pairs=[], sunk=sunk_rows, fallback=fallback)
        return output_bytes, report
    if probe_schedule == 'packed':
        packed_rows = [
            dict(
                site_ids=[pair.first.site_id, pair.second.site_id],
                clock_pcs=[entry_map[pair.first.pc] + pair.first.clock_offset,
                           entry_map[pair.second.pc] + pair.second.clock_offset],
                store_pcs=[entry_map[pair.pc] + pair.first.store_offset,
                           entry_map[pair.pc] + pair.second.store_offset],
            )
            for pair in packed_pairs
        ]
        shared_rows = [
            dict(
                physical_site_id=sb.leader.site_id,
                logical_site_ids=[m.site_id for m in sb.members],
                original_pc=sb.leader.pc,
            )
            for sb in shared_boundaries
        ]
        if packed_pairs or shared_boundaries:
            report['record_encoding'] = dict(
                version=1,
                kind='tag32_pairs',
                pairs=[[pair.first.site_id, pair.second.site_id] for pair in packed_pairs],
                shared_boundaries=[
                    dict(physical_site_id=sb.leader.site_id, logical_site_ids=[m.site_id for m in sb.members])
                    for sb in shared_boundaries
                ],
            )
        report['probe_schedule'] = dict(
            version=1, requested=probe_schedule, pairs=packed_rows,
            shared_boundaries=shared_rows, uniform_64bit_stores=bool(packed_pairs), fallback=fallback,
        )
        return output_bytes, report
    scheduled = []
    for pair in pairs:
        members = (pair.first, pair.second)
        scheduled.append(dict(
            site_ids=[record.site_id for record in members],
            clock_pcs=[entry_map[record.pc] + record.offset + 16 for record in members],
            store_pcs=[entry_map[pair.pc] + record.store_offset for record in members],
        ))
    report['probe_schedule'] = dict(version=1, requested=probe_schedule, pairs=scheduled, fallback=fallback)
    return output_bytes, report


def optimize_standalone(
    original: Path,
    sites: Path,
    output: Path,
    *,
    capacity: int = 64,
    extra_registers: int | Literal['auto'] = 0,
    occupancy: OccupancyQuery | None = None,
    native_effects: bool | None = None,
    overflow_mode: str = 'stop',
    pack_entry_warpid: bool = False,
    probe_schedule: str = 'immediate',
) -> dict[str, object]:
    """Splice standalone SM-clock + guarded globaltimer-anchor recorder directly into U."""
    plan = json.loads(sites.read_text())
    config: SpliceConfig = dict(sites=str(sites), capacity=capacity, extra_registers=extra_registers,
                                native_effects=native_effects,
                                overflow_mode=overflow_mode, pack_entry_warpid=pack_entry_warpid,
                                probe_schedule=probe_schedule)
    return splice_plan(KernelImage(original, plan['kernel']), plan, config, output, output.with_suffix('.json'),
                       occupancy=occupancy)


def splice_plan(
    image: KernelImage, plan: dict[str, object], config: SpliceConfig, output: Path, metadata: Path,
    *, occupancy: OccupancyQuery | None = None,
) -> dict[str, object]:
    """Validate the candidate before writing the cubin and its one caller-selected report."""
    check_plan_output(config.get('sites'), output, metadata)
    native_effects = config.get('native_effects')
    plan_native = plan.get('native_effects', False)
    if type(plan_native) is not bool:
        raise ValueError('native_effects must be a boolean')
    auto_fallback = native_effects is None and not plan_native
    use_native_effects = plan_native if native_effects is None else native_effects
    implicit = implicit_sites(config) and plan.get('resolution_mode') == 'auto_skeleton'
    policy: Literal['implicit', 'auto', 'explicit'] = (
        'implicit' if implicit else 'auto' if config.get('auto_mode') else 'explicit')
    capacity = config.get('capacity', default_trace_capacity('skeleton' if implicit else config.get('auto_mode')))
    standalone_sites: list[StandaloneSite] = []
    source_rows_by_pc: dict[int, str] | None = None
    for entry in cast(Sequence[dict[str, object]], plan['sites']):
        name, phase = infer_phase_and_name(entry)
        original_pc = int(cast(int | str, entry['original_pc']))
        payload_reg = cast(int | None, entry.get('payload_register'))
        payload_ur = cast(int | None, entry.get('payload_ur'))
        payload_width = int(cast(int | str, entry.get('payload_width', 32)))
        raw_addend = entry.get('payload_addend')
        addend = int(cast(int | str, raw_addend)) if raw_addend is not None else 0
        raw_expr = entry.get('payload_expr')
        has_literal = entry.get('has_payload', addend != 0) is True
        if isinstance(raw_expr, str) and raw_expr.strip() and payload_reg is None and payload_ur is None:
            if source_rows_by_pc is None:
                source_rows_by_pc = {r.pc: r.text for r in parse_source_rows(image.listing, image.symbol)}
            if original_pc not in source_rows_by_pc:
                raise ValueError(f'Cannot resolve payload_expr {raw_expr!r}: PC {original_pc:#x} not in listing')
            payload_reg, payload_ur, expr_addend, payload_width, _ = resolve_explicit_payload_expr(
                raw_expr, source_rows_by_pc[original_pc], arch=image.cubin.arch,
            )
            addend = expr_addend
            has_literal = True
        standalone_sites.append(StandaloneSite(
            original_pc=original_pc,
            meaning=str(entry.get('meaning') or f'{name} {phase}'),
            name=name,
            phase=phase,
            payload_register=payload_reg,
            payload_ur=payload_ur,
            payload_addend=addend if has_literal else None,
            preserve_predicate=cast(int | None, entry.get('preserve_predicate')),
            payload_width=payload_width,
        ))
    disassembler = shutil.which('nvdisasm')
    if disassembler is None:
        raise FileNotFoundError('nvdisasm must be available on PATH')

    def _run_splice(native_mode: bool) -> tuple[bytes, dict[str, object]]:
        listing = life_listing(image.path, image.cubin) if native_mode else image.listing
        return splice_standalone_sm_clock(
            image.cubin, listing, standalone_sites,
            site_plan=plan, site_policy=policy,
            capacity=capacity,
            extra_registers=config.get('extra_registers', 0), occupancy=occupancy,
            native_effects=native_mode,
            # The CFG proof applies to the selected endpoints only (including auto_*_incremental).
            window_shift=0 if str(plan.get('resolution_mode', '')).startswith(('auto_skeleton', 'auto_async', 'auto_pcsamp')) else DEFAULT_WINDOW_SHIFT,
            overflow_mode=config.get('overflow_mode', 'stop'),
            pack_entry_warpid=config.get('pack_entry_warpid', False),
            probe_schedule=config.get('probe_schedule', 'immediate'),
            auto_capacity=bool(config.get('auto_capacity', False)),
            force_compact=bool(config.get('force_compact', False)),
            record_mode=config.get('record_mode', 'timeline'),
            line_listing=image.listing if (native_mode and standalone_sites) else None,
        )

    used_native = use_native_effects
    try:
        candidate, report = _run_splice(use_native_effects)
    except UnsupportedStaticDecodeError:
        if not auto_fallback:
            raise
        used_native = True
        candidate, report = _run_splice(True)
    report['analysis_mode'] = 'native_effects' if used_native else 'standard'
    with tempfile.TemporaryDirectory(prefix='aiket-standalone-') as directory:
        candidate_path = Path(directory) / 'candidate.cubin'
        candidate_path.write_bytes(candidate)
        # Reuse the validation disassembly for offline inspection on non-CUDA hosts.
        layout = cast(dict[str, object] | None, report.get('probe_layout'))
        command = [disassembler, '--no-dataflow', str(candidate_path)]
        if layout:
            listing = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout
            layout['instructions'] = {row.pc: row.text for row in parse_source_rows(listing, image.symbol)}
        else:
            subprocess.run(command, stdout=subprocess.DEVNULL, check=True)
    output.write_bytes(candidate)
    metadata.write_text(json.dumps(report, indent=2) + '\n')
    return report
