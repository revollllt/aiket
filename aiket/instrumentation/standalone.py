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
from .occupancy import OccupancyQuery, check_residency, register_headroom
from .probes import build_init_words
from .probes import init_slab_bytes as init_slab_bytes
from .relocation import place_exits, plan_brx_jump_tables, plan_call_rel_returns, relocate
from .schedule import (
    PENDING_WAIT, PROBE_SCHEDULES, ProbeSchedule, RecordUnavailable, encode_records, place_records,
    schedule_single_sinks, writeback_candidates,
)
from .scratch import RecordBoundsUnavailable, Scratch, allocate_warp_slab, pick_free_gprs, usable_gpr_cap
from ..isa import Instruction, UnsupportedStaticDecodeError, arch_spec
from ..isa.common import DISABLED_GUARDS
from ..isa.opcodes import QUALIFIED_CALL_RET_OPCODES, UNSUPPORTED_CONTROL_OPCODES
from ..isa.lineinfo import KernelImage, line_info_listing, parse_source_rows
from ..isa.operands import parse_life_listing, parse_listing
from ..placement.payload import resolve_explicit_payload_expr
from ..placement.plan import implicit_sites
from ..placement.ranges import audit_site_ranges
from ..isa.roles import register_budgets
from ..placement.sites import (
    MAX_STANDALONE_SITES, SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES, SpliceConfig, StandaloneSite,
    check_plan_output, default_trace_capacity, infer_phase_and_name,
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
    return table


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
    reader = parse_life_listing if native_effects else parse_listing
    rows = reader(original, original_listing)

    # Explicit increases apply to the full splice. Auto first places every
    # probe at +0 and only borrows additional GPRs for a new deferred pair.
    initial_growth = 0 if extra_registers == 'auto' else extra_registers
    target_register_count = original.register_count + initial_growth
    max_growth = 0
    selection: dict[str, object] = {}
    if extra_registers:
        headroom, reason = register_headroom(original, any(row.family == 'USETMAXREG' for row in rows))
        if extra_registers == 'auto':
            if arch != 90 or probe_schedule == 'immediate':
                reason = 'requires SM90 paired writeback'
            elif original.required_cluster_dims() or original.has_explicit_cluster():
                reason = 'cluster launch'
            elif headroom and occupancy is None:
                reason = 'launch occupancy unknown'
            else:
                max_growth = min(headroom, 4)
            selection = dict(version=1, reason=reason or 'no additional eligible pairs')
        elif extra_registers > headroom:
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
                    or site_plan.get('resolution_mode') not in ('auto_skeleton', 'auto_async')):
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

    # INIT runs once at kernel entry, before any backedge targeting PC 0.
    entry_cap = usable_gpr_cap(scratch.caps[entry_pc])
    if entry_is_branch_target:
        entry_unavailable: set[str] = set()
    else:
        entry_holds = scratch.holds[entry_pc]
        entry_unavailable = set(entry_live) | {reg for _, reg in entry_holds.reads | entry_holds.writes}
    entry_gprs = pick_free_gprs(entry_unavailable, entry_cap, 4, prefer_second_pair=True)
    entry_preds = [p for p in range(7) if f'P{p}' not in entry_unavailable]
    if not entry_preds:
        raise ValueError('No free predicate at kernel entry PC 0x0 for INIT probe')
    required_dims = original.required_cta_dims()
    init_1d_cta = required_dims is not None and required_dims[0] > 0 and required_dims[1:] == (1, 1)
    constraints = issue_constraints(rows, successors, arch) if placed else None
    barrier_origins = constraints[0] if constraints else {}
    if probe_schedule == 'immediate':
        plans = [ProbeSchedule(placed, [], {})]
    elif probe_schedule == 'sink':
        sunk_items, sink_fallback = schedule_single_sinks(placed, scratch, arch=arch, overflow_mode=overflow_mode)
        plans = [ProbeSchedule(placed, [], sink_fallback, sunk=sunk_items)]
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
        container = Cubin.parse(original.original, original.kernel)
        param_ordinal, c0_param_offset = container.append_u64_parameter()
        init_words = build_init_words(
            c0_param_offset, slab.size_bytes, slab.base_pair, slab.cursor_pair, slab.init_ur,
            entry_gprs[0], entry_gprs[2], entry_gprs[3], entry_preds[0],
            init_1d_cta=init_1d_cta, arch=arch, pack_entry_warpid=pack_entry_warpid,
        )

        insertion = {entry_pc: init_words.copy()}
        encode_records(records, pairs, insertion, arch=arch, slab=slab,
                       interleaved=probe_schedule == 'interleaved', sunk=sunk)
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
            break
        assert occupancy is not None
        accepted, evidence = check_residency(original, emitted_cubin, occupancy)
        selection = dict(version=1, **evidence)
        if accepted:
            break

    site_reports = [record.to_report() for record in records]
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
        first_samples: dict[int, int] = {}
        for record in records:
            first_samples.setdefault(record.pc, record.site_id)
        first_stores = {pc: sid for pc, sid in first_samples.items() if probe_schedule == 'immediate' or sid in fallback}
        first_stores.update({pair.pc: pair.first.site_id for pair in pairs})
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
        'elided_zero_payload_sites': len(sites) if slab.elide_zero_payload else 0,
        'cold_exit_stub_count': len(exits.stubs),
        'deduplicated_cold_exit_stubs': len(exits.redirects) - len(exits.stubs),
        'sites': site_reports,
        **({'auto_selection': dict(version=1, requested_sites=requested_count, emitted_sites=len(sites),
                                   effective_mode=site_plan['resolution_mode'] if sites else 'auto_cta',
                                   omitted=site_plan.get('omitted', []))}
           if site_policy == 'implicit' and site_plan is not None else {}),
        'sass': instruction_table(rows, successors, original_listing, original.kernel, arch, holds=scratch.holds,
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
        audit_site_ranges(report, parse_source_rows(original_listing, original.kernel))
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
                writeback_pc=item.pc,
                sink_insns=(item.pc - item.record.pc) // 16,
                clock_pc=entry_map[item.record.pc] + item.record.offset,
                store_pc=entry_map[item.pc] + item.record.store_offset,
            )
            for item in sunk
        ]
        report['probe_schedule'] = dict(version=1, requested=probe_schedule, pairs=[], sunk=sunk_rows, fallback=fallback)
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
            meaning=str(entry['meaning']),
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
            # The CFG proof applies to the selected endpoints only.
            window_shift=0 if plan.get('resolution_mode') in ('auto_skeleton', 'auto_async') else DEFAULT_WINDOW_SHIFT,
            overflow_mode=config.get('overflow_mode', 'stop'),
            pack_entry_warpid=config.get('pack_entry_warpid', False),
            probe_schedule=config.get('probe_schedule', 'immediate'),
            auto_capacity=bool(config.get('auto_capacity', False)),
            force_compact=bool(config.get('force_compact', False)),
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
        subprocess.run([disassembler, '--no-dataflow', str(candidate_path)],
                       stdout=subprocess.DEVNULL, check=True)
    output.write_bytes(candidate)
    metadata.write_text(json.dumps(report, indent=2) + '\n')
    return report
