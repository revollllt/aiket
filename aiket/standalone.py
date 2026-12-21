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
from typing import cast

from .elf import Cubin, decode_attributes
from .flow import ScoreboardHolds, control_flow, issue_constraints, register_definitions, scoreboard_holds
from .instrumentation.probes import build_init_words
from .instrumentation.probes import init_slab_bytes as init_slab_bytes
from .instrumentation.relocation import place_exits, plan_brx_jump_tables, plan_call_rel_returns, relocate
from .instrumentation.schedule import PROBE_SCHEDULES, Writeback, place_records, schedule_writebacks
from .instrumentation.scratch import (
    Scratch, pick_free_gprs, select_bounds_temps, select_unused_ur_pairs, usable_gpr_cap,
)
from .isa import Instruction, UnsupportedStaticDecodeError, arch_spec
from .isa.common import DISABLED_GUARDS
from .isa.opcodes import QUALIFIED_CALL_RET_OPCODES, UNSUPPORTED_CONTROL_OPCODES
from .lineinfo import KernelImage, line_info_listing, parse_source_rows
from .operands import parse_life_listing, parse_listing
from .placement.ranges import audit_site_ranges
from .roles import register_budgets
from .sites import (
    MAX_STANDALONE_SITES, SITE_ID_BITS, WARP_HEADER_BYTES, WARP_RECORD_BYTES, SpliceConfig, StandaloneSite,
    check_plan_output, default_trace_capacity, infer_phase_and_name,
)

DEFAULT_WINDOW_SHIFT = 3
UR_DESC_RE = re.compile(r'g?desc\[UR(\d+)\]')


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
    if '//##' in listing:
        for row in parse_source_rows(listing, kernel):
            if not row.frames:
                continue
            path, line = row.frames[0]
            lines[row.pc] = f'{Path(path).name}:{line}'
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
    return dict(version=1, instructions={row.pc: row.text for row in rows}, encoding=encoding,
                definitions=register_definitions(rows, successors), lines=lines)


def splice_standalone_sm_clock(
    original: Cubin,
    original_listing: str,
    sites: Sequence[StandaloneSite],
    *,
    site_plan: Mapping[str, object] | None = None,
    capacity: int = 64,
    extra_registers: int = 0,
    native_effects: bool = False,
    window_shift: int = DEFAULT_WINDOW_SHIFT,
    overflow_mode: str = 'stop',
    pack_entry_warpid: bool = False,
    probe_schedule: str = 'immediate',
) -> tuple[bytes, dict[str, object]]:
    """Splice standalone SM-clock + guarded globaltimer-anchor tracer into unmarked U."""
    spec = arch_spec(original.arch)
    arch = spec.arch
    if pack_entry_warpid and arch != 90:
        raise ValueError(f'pack_entry_warpid is only verified on SM90; got sm_{arch}')
    if len(sites) > MAX_STANDALONE_SITES:
        raise ValueError(f'Expected 0..{MAX_STANDALONE_SITES} standalone sites; got {len(sites)}')
    if type(capacity) is not int or capacity < 1:
        raise ValueError('capacity must be a positive integer')
    if type(extra_registers) is not int or extra_registers < 0:
        raise ValueError('extra_registers must be a nonnegative integer')
    if overflow_mode not in {'stop', 'ring'}:
        raise ValueError(f'overflow_mode must be "stop" or "ring"; got {overflow_mode!r}')
    if probe_schedule not in PROBE_SCHEDULES:
        raise ValueError(f'Unknown probe schedule {probe_schedule!r}')
    reader = parse_life_listing if native_effects else parse_listing
    rows = reader(original, original_listing)

    target_register_count = original.register_count + extra_registers
    if extra_registers:
        if any(row.family == 'USETMAXREG' for row in rows):
            raise ValueError('extra_registers requires static allocation; U contains USETMAXREG')
        else:
            limit = next((attr.value for attr in decode_attributes(original.sections[original.info_index].data)
                          if attr.kind == 0x1B), None)
        if not isinstance(limit, int) or target_register_count > min(limit, 255):
            raise ValueError(f'Requested register count {target_register_count} exceeds static MAXREG_COUNT/{limit!r}')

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

    used_registers = {reg for row in rows for reg in row.reads | row.writes}
    for row in rows:
        for match in UR_DESC_RE.finditer(row.text):
            base_ur = int(match.group(1))
            used_registers.add(f'UR{base_ur}')
            used_registers.add(f'UR{base_ur + 1}')

    budgets = register_budgets(rows, target_register_count, successors=successors)
    # The listing CFG includes paths ruled out by correlated TRY_ALLOC
    # results. Only here do we have the actual entry quota and full effects.
    unavailable_pcs = site_pcs - budgets.guaranteed_caps.keys()
    skipped: set[str] = set()
    if unavailable_pcs:
        if site_plan is None or site_plan.get('resolution_mode') not in ('auto_skeleton', 'auto_async'):
            raise ValueError(f'Site at {min(unavailable_pcs):#x} is unreachable under register-budget analysis')
        skipped = {site.name for site in sites if site.original_pc in unavailable_pcs}
        sites = [site for site in sites if site.name not in skipped]

    limit_bytes = WARP_HEADER_BYTES + capacity * WARP_RECORD_BYTES
    has_sync = any(site.phase == 'sync' for site in sites)
    if not sites:
        slab_bytes = WARP_HEADER_BYTES
    elif overflow_mode == 'ring':
        # Leave room for a retained sync's continuation past the logical capacity.
        slab_bytes = limit_bytes + (WARP_RECORD_BYTES if has_sync else 0)
    else:
        # A retained sync can straddle the boundary, followed by a two-slot dropped sync.
        slab_bytes = limit_bytes + (3 * WARP_RECORD_BYTES if has_sync else WARP_RECORD_BYTES)
    if slab_bytes >= (1 << 31):
        raise ValueError(f'{overflow_mode} mode warp slab size must be less than 2^31 bytes; got {slab_bytes}')

    used_registers.update(f'UR{site.payload_ur}' for site in sites if site.payload_ur is not None)
    scratch = Scratch(rows, successors, budgets.guaranteed_caps, sites)
    entry_pc = rows[0].pc
    entry_live_for_ur = frozenset() if entry_is_branch_target else scratch.live[entry_pc]
    ur_base_pair, ur_cursor_pair, ur_init_tmp = select_unused_ur_pairs(
        used_registers, entry_live_for_ur, max_scratch_ur=spec.max_scratch_ur,
    )

    container = Cubin.parse(original.original, original.kernel)
    brx_plans = plan_brx_jump_tables(container, rows, successors)
    param_ordinal, c0_param_offset = container.append_u64_parameter()
    # The entire slab starts zeroed. Only these plans leave every record's
    # payload word zero across all visits and replays.
    elide_zero_payload = overflow_mode == 'stop' and not has_sync and all(
        site.payload_register is None and site.payload_ur is None for site in sites
    )
    if sites:
        ur_tmp, up_tmp = select_bounds_temps(
            used_registers,
            {ur_base_pair, ur_base_pair + 1, ur_cursor_pair, ur_cursor_pair + 1},
            overflow_mode,
            max_scratch_ur=spec.max_scratch_ur,
        )
        bounds = (ur_base_pair, ur_tmp, up_tmp, limit_bytes)
        ring_wrap = bounds if overflow_mode == 'ring' else None
        ring_head = (ur_cursor_pair, ur_tmp) if ring_wrap else None
        stop_clamp = bounds if overflow_mode == 'stop' else None
    else:
        ring_wrap = ring_head = stop_clamp = None

    # 1. Build INIT probe at entry PC 0. At hardware kernel entry (prior to any
    #    backedge targeting PC 0), no GPR or predicate carries live state yet.
    entry_cap = usable_gpr_cap(scratch.caps[entry_pc])
    if entry_is_branch_target:
        entry_unavailable: set[str] = set()
    else:
        entry_holds = scratch.holds[entry_pc]
        entry_unavailable = set(entry_live_for_ur) | {reg for _, reg in entry_holds.reads | entry_holds.writes}
    entry_gprs = pick_free_gprs(entry_unavailable, entry_cap, 4, prefer_second_pair=True)
    entry_preds = [p for p in range(7) if f'P{p}' not in entry_unavailable]
    if not entry_preds:
        raise ValueError('No free predicate at kernel entry PC 0x0 for INIT probe')
    required_dims = original.required_cta_dims()
    init_1d_cta = required_dims is not None and required_dims[0] > 0 and required_dims[1:] == (1, 1)
    init_words = build_init_words(
        c0_param_offset, slab_bytes, ur_base_pair, ur_cursor_pair, ur_init_tmp,
        entry_gprs[0], entry_gprs[2], entry_gprs[3], entry_preds[0],
        init_1d_cta=init_1d_cta, arch=arch, pack_entry_warpid=pack_entry_warpid,
    )

    # Choose physical boundaries before attempting to extend the lifetime of any sample.
    insertion = {entry_pc: init_words.copy()}
    records = place_records(
        sites, scratch, arch=arch, window_shift=window_shift, ur_cursor_pair=ur_cursor_pair,
        ring_wrap=ring_wrap, stop_clamp=stop_clamp, elide_zero_payload=elide_zero_payload,
    )
    constraints = issue_constraints(rows, successors, arch) if sites else None
    barrier_origins = constraints[0] if constraints else {}
    if probe_schedule == 'immediate':
        pairs: list[Writeback] = []
        fallback: dict[int, str] = {}
    else:
        pairs, fallback = schedule_writebacks(
            records, insertion, scratch, arch=arch, extra_registers=extra_registers,
            probe_schedule=probe_schedule, elide_zero_payload=elide_zero_payload,
            ur_cursor_pair=ur_cursor_pair, stop_clamp=stop_clamp, barrier_origins=barrier_origins,
            text_size=len(original.text),
        )
    for record in records:
        prefix = insertion.setdefault(record.pc, [])
        record.offset = 16 * len(prefix)
        record.report['probe_instruction_count'] = len(record.words)
        prefix.extend(record.words)

    exits = place_exits(scratch, insertion, arch=arch, ur_base_pair=ur_base_pair, ring_head=ring_head)
    entry_map, relocated_branches, relocated_calls = relocate(
        container, rows, insertion, exits, init_bytes=16 * len(init_words), target_register_count=target_register_count,
        brx_plans=brx_plans, call_return_movs=call_return_movs,
    )
    site_reports = [record.report for record in records]
    window_shifted_sites = sum(record.pc != site.original_pc for record, site in zip(records, sites, strict=True))
    output_bytes = container.to_bytes()
    emitted_cubin = Cubin.parse(output_bytes, original.kernel)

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
        for site_id, record in enumerate(records, 1):
            first_samples.setdefault(record.pc, site_id)
        first_stores = {pc: sid for pc, sid in first_samples.items() if probe_schedule == 'immediate' or sid in fallback}
        first_stores.update({pair.pc: pair.first + 1 for pair in pairs})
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
        'extra_registers': extra_registers,
        'appended_param_ordinal': param_ordinal,
        'appended_param_offset': container.parameter_size - 8,
        'appended_param_c0_offset': c0_param_offset,
        'ur_base_pair': [ur_base_pair, ur_base_pair + 1],
        'ur_cursor_pair': [ur_cursor_pair, ur_cursor_pair + 1],
        'warp_header_bytes': WARP_HEADER_BYTES,
        'warp_record_bytes': WARP_RECORD_BYTES,
        'header_smid_encoding': 'smid16_warpid16' if pack_entry_warpid else 'smid32',
        'capacity_per_warp': capacity if sites else 0,
        'overflow_mode': overflow_mode,
        'warp_slab_bytes': slab_bytes,
        'site_id_bits': SITE_ID_BITS,
        'relocated_branches': relocated_branches,
        'relocated_brx': len(brx_plans),
        'relocated_calls': relocated_calls,
        'entry_is_branch_target': entry_is_branch_target,
        'window_shifted_sites': window_shifted_sites,
        'init_instruction_count': len(init_words),
        'init_1d_cta': init_1d_cta,
        'init_coalesced_header_store': entry_gprs[2] % 2 == 0 and entry_gprs[3] == entry_gprs[2] + 1,
        'coalesced_record_sites': sum(1 for site_report in site_reports if site_report['coalesced_record']),
        'elided_zero_payload_sites': len(sites) if elide_zero_payload else 0,
        'cold_exit_stub_count': len(exits.stubs),
        'deduplicated_cold_exit_stubs': len(exits.redirects) - len(exits.stubs),
        'sites': site_reports,
        'sass': instruction_table(rows, successors, original_listing, original.kernel, arch, holds=scratch.holds,
                                  constraints=constraints) if sites else None,
        **({'probe_barriers': dict(version=1, boundaries=boundaries)} if boundaries else {}),
        'exits': exits.reports,
    }
    if site_plan is not None:
        report.update({key: site_plan[key] for key in ('resolution_mode', 'warnings', 'range_audits')
                       if key in site_plan})
        if 'async_bindings' in site_plan:
            report['async_bindings'] = (dict(version=1, unknown=['Unreachable sites removed during splicing'])
                                        if skipped else site_plan['async_bindings'])
        planned = cast(Sequence[Mapping[str, object]], site_plan['sites'])
        kept = (entry for entry in planned if entry.get('name') not in skipped)
        for entry, emitted_site in zip(kept, site_reports, strict=True):
            emitted_site.update({key: entry[key] for key in ('auto_resolution', 'source_resolution') if key in entry})
        if skipped:
            audits = cast(Sequence[Mapping[str, object]], site_plan['range_audits'])
            report['range_audits'] = [audit for audit in audits if audit['name'] not in skipped]
            pcs = ', '.join(hex(pc) for pc in sorted(unavailable_pcs))
            warning = f'Skipped unreachable ranges {", ".join(sorted(skipped))} (no register budget at {pcs}).'
            report['warnings'] = [*cast(Sequence[str], site_plan.get('warnings', ())),
                                  warning if sites else warning + ' CTA lifetimes only.']
    if window_shifted_sites:
        audit_site_ranges(report, parse_source_rows(original_listing, original.kernel))
    static_cluster = original.required_cluster_dims()
    if static_cluster is not None:
        report['static_cluster'] = list(static_cluster)
    if original.has_explicit_cluster():
        report['explicit_cluster'] = True
    if probe_schedule == 'immediate':
        return output_bytes, report
    scheduled = []
    for pair in pairs:
        first, second = records[pair.first], records[pair.second]
        clocks = [entry_map[record.pc] + record.offset + 16 for record in (first, second)]
        stores = [entry_map[pair.pc] + offset for offset in pair.store_offsets]
        scheduled.append(dict(site_ids=[pair.first + 1, pair.second + 1], clock_pcs=clocks, store_pcs=stores))
    report['probe_schedule'] = dict(version=1, requested=probe_schedule, pairs=scheduled, fallback=fallback)
    return output_bytes, report


def optimize_standalone(
    original: Path,
    sites: Path,
    output: Path,
    *,
    capacity: int = 64,
    extra_registers: int = 0,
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
    return splice_plan(KernelImage(original, plan['kernel']), plan, config, output, output.with_suffix('.json'))


def splice_plan(
    image: KernelImage, plan: dict[str, object], config: SpliceConfig, output: Path, metadata: Path,
) -> dict[str, object]:
    """Validate the candidate before writing the cubin and its one caller-selected report."""
    check_plan_output(config.get('sites'), output, metadata)
    native_effects = config.get('native_effects')
    plan_native = plan.get('native_effects', False)
    if type(plan_native) is not bool:
        raise ValueError('native_effects must be a boolean')
    auto_fallback = native_effects is None and not plan_native
    use_native_effects = plan_native if native_effects is None else native_effects
    standalone_sites: list[StandaloneSite] = []
    for entry in cast(Sequence[dict[str, object]], plan['sites']):
        name, phase = infer_phase_and_name(entry)
        raw_addend = entry.get('payload_addend')
        addend = int(cast(int | str, raw_addend)) if raw_addend is not None else 0
        # Old plans wrote zero for unbound sites as well as register bindings.
        has_literal = entry.get('has_payload', addend != 0) is True
        standalone_sites.append(StandaloneSite(
            original_pc=int(cast(int | str, entry['original_pc'])),
            meaning=str(entry['meaning']),
            name=name,
            phase=phase,
            payload_register=cast(int | None, entry.get('payload_register')),
            payload_ur=cast(int | None, entry.get('payload_ur')),
            payload_addend=addend if has_literal else None,
            preserve_predicate=cast(int | None, entry.get('preserve_predicate')),
        ))
    disassembler = shutil.which('nvdisasm')
    if disassembler is None:
        raise FileNotFoundError('nvdisasm must be available on PATH')

    def _run_splice(native_mode: bool) -> tuple[bytes, dict[str, object]]:
        listing = life_listing(image.path, image.cubin) if native_mode else image.listing
        return splice_standalone_sm_clock(
            image.cubin, listing, standalone_sites,
            site_plan=plan,
            capacity=config.get('capacity', default_trace_capacity(config.get('auto_mode'))),
            extra_registers=config.get('extra_registers', 0),
            native_effects=native_mode,
            # The CFG proof applies to the selected endpoints only.
            window_shift=0 if plan.get('resolution_mode') in ('auto_skeleton', 'auto_async') else DEFAULT_WINDOW_SHIFT,
            overflow_mode=config.get('overflow_mode', 'stop'),
            pack_entry_warpid=config.get('pack_entry_warpid', False),
            probe_schedule=config.get('probe_schedule', 'immediate'),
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
