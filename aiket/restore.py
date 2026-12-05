"""Restore original SM90 computation around ordinary native IKET points."""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
import heapq
import re
import struct

from .elf import Cubin, decode_attributes, encode_attributes
from .hazards import pending_register_holds, pending_tensor_holds, tensor_fence_uses
from .operands import parse_life_listing, parse_listing
from .roles import (QuotaEdit, RoleFacts, apply_quota_edits, register_budgets,
                    unused_gprs, warp_lifetime_accesses)
from .isa import Control, Instruction, arch_spec, encode_nop, relocate_branch
from .flow import (control_flow, register_liveness, reaching_scoreboard_producers,
                   store_retirement_frontier)
from .native import (carried_address_lifetime, native_election_form,
                     preserve_guard_readiness, reaching_register_definitions)


CLOCK_POLICIES = frozenset({'sm_first', 'sm_uncalibrated', 'global_only'})
CLOCK_DOMAINS = frozenset({'sm', 'sync', 'global'})
SM_CLOCK_PATTERN = re.compile(r'(?:CS2R\.32|S2R) R([0-9]+), SR_CLOCKLO')
GLOBALTIMER_LO_PATTERN = re.compile(r'CS2R\.32 R([0-9]+), SR_GLOBALTIMERLO')
GLOBALTIMER_HI_PATTERN = re.compile(r'CS2R\.32 R([0-9]+), SR_GLOBALTIMERHI')
# On SM90, `mov.u64 %gt, %globaltimer` disassembles as `CS2R Rd, SR_GLOBALTIMERLO`
# (without `.32`), writing the 64-bit value into the even GPR pair Rd:Rd+1.
GLOBALTIMER_64_PATTERN = re.compile(r'CS2R R([0-9]+), SR_GLOBALTIMER(?:LO)?')


@dataclass(frozen=True)
class Site:
    original_pc: int
    template_start: int
    template_end: int
    payload_register: int | None
    meaning: str
    payload_template_pc: int | None = None
    payload_addend: int | None = None
    payload_original_template_pc: int | None = None
    payload_definition_pc: int | None = None
    payload_definition_pcs: tuple[int, ...] = ()
    preserve_predicate: int | None = None
    payload_readiness_producer_pc: int | None = None
    payload_readiness_consumer_pc: int | None = None
    predicate_readiness_producer_pc: int | None = None
    predicate_readiness_consumer_pc: int | None = None

    address_source_pc: int | None = None
    address_rank_register: int | None = None
    address_rank_definition_pc: int | None = None
    address_rank_consumer_pc: int | None = None
    full_warp_election: bool = False
    clock_domain: str | None = None


def incoming_writer_age(by_pc: Mapping[int, Instruction], predecessors: Mapping[int, Set[int]],
                        pc: int, register: str) -> int | None:
    """Shortest encoded issue age from a may-reaching original writer."""
    pending = [(Control.from_word(by_pc[previous].word).stall, previous)
               for previous in predecessors[pc]]
    heapq.heapify(pending)
    visited: set[int] = set()
    while pending:
        age, previous = heapq.heappop(pending)
        if previous in visited:
            continue
        visited.add(previous)
        if register in by_pc[previous].writes:
            return age
        else:
            for ancestor in predecessors[previous]:
                heapq.heappush(pending, (age + Control.from_word(by_pc[ancestor].word).stall, ancestor))
    return None


def restore_original_compute(original: Cubin, original_listing: str, marked: Cubin,
                             marked_listing: str, sites: Sequence[Site], *,
                             extra_registers: int = 0, native_effects: bool = False,
                             role_facts: RoleFacts | None = None,
                             quota_edits: Sequence[QuotaEdit] = (),
                             clock_policy: str = 'sm_first') -> tuple[bytes, dict[str, object]]:
    """Clone actual native sequences around the unchanged original instruction stream."""
    if clock_policy not in CLOCK_POLICIES:
        raise ValueError(f'Unsupported clock_policy {clock_policy!r}; expected one of {sorted(CLOCK_POLICIES)}')
    if type(extra_registers) is not int or extra_registers < 0:
        raise ValueError('extra_registers must be a nonnegative integer')
    else:
        target_register_count = original.register_count + extra_registers
    if (original.arch != 90 or marked.arch != 90 or original.kernel != marked.kernel
            or original.parameter_base != marked.parameter_base
            or original.parameter_size != marked.parameter_size
            or original.shared_size != marked.shared_size
            or original.sections[original.constant_index].data != marked.sections[marked.constant_index].data):
        raise ValueError('Provide matched SM90 unmarked/marked kernel ABI and shared memory')
    if (role_facts is not None or quota_edits) and not native_effects:
        raise ValueError('Role/quota facts require actual four-bank native effects')
    else:
        reader = parse_life_listing if native_effects else parse_listing
        rows = reader(original, original_listing)
    true_original_rows = rows
    true_original_words = {row.pc: row.word for row in rows} if quota_edits else {}
    rows = apply_quota_edits(rows, quota_edits) if quota_edits else rows
    warp_lifetimes = warp_lifetime_accesses(rows, role_facts) if role_facts is not None else None
    if extra_registers:
        if any(row.opcode.split('.')[0] == 'USETMAXREG' for row in rows):
            raise ValueError('extra_registers requires static allocation; original U contains USETMAXREG')
        else:
            limit = next((attribute.value for attribute in
                          decode_attributes(original.sections[original.info_index].data)
                          if attribute.kind == 0x1B), None)
        if not isinstance(limit, int):
            raise ValueError('Static register growth requires original MAXREG_COUNT metadata')
        elif target_register_count > min(limit, 255):
            raise ValueError(f'Requested register count {target_register_count} exceeds original MAXREG_COUNT/{min(limit, 255)}')
        else:
            pass
    else:
        pass
    marked_rows = reader(marked, marked_listing)
    marked_by_pc = {row.pc: row for row in marked_rows}
    native_form = native_election_form(marked, marked_rows)
    address_banks = {match[1] for site in sites
                     for row in marked_rows[site.template_start // 16:site.template_end // 16 + 1]
                     if (match := re.fullmatch(r'(?:@\S+\s+)?STS(?:\.64)? \[(UR|R)[0-9]+(?:\+0x[48])?\], R[0-9]+', row.text)) is not None}
    if len(address_banks) != 1:
        raise ValueError('Use one observed native placeholder address bank per restoration')
    else:
        address_bank = address_banks.pop()
    if address_bank == 'R' and not native_effects:
        raise ValueError('GPR native templates require actual four-bank effects')
    else:
        pass
    if any(row.indirect_targets or row.opcode.split('.')[0] == 'BRX' or 'c[0x4]' in row.text for row in rows):
        raise ValueError('Original-code rebasing with indirect branches or constant4 accesses is not qualified')
    used = set().union(*(row.reads | row.writes for row in rows))
    highest_used_gpr = max(int(register[1:]) for register in used
                           if re.fullmatch(r'R[0-9]+', register))
    if {'UR0', 'UR1'} & used:
        raise ValueError('Original computation uses the installed IKET helper cursor registers')
    address_candidates = range(2, arch_spec(original.arch).max_scratch_ur)
    address_register = (next(index for index in address_candidates if f'UR{index}' not in used)
                        if address_bank == 'UR' else None)
    successors = control_flow(rows)
    by_pc = {row.pc: row for row in rows}
    predecessors: dict[int, set[int]] = {pc: set() for pc in successors}
    for pc, targets in successors.items():
        for target in targets:
            predecessors[target].add(pc)
    live = register_liveness(rows)
    holds = pending_register_holds(rows)
    tensors = pending_tensor_holds(rows)
    future = tensor_fence_uses(rows)
    budgets = register_budgets(rows, target_register_count,
                               reference_instructions=true_original_rows if quota_edits else None)
    if quota_edits and any(edited < original_cap and int(register[1:]) >= edited - 2
                           for row in rows if row.pc in budgets.cap_pairs
                           for original_cap, edited in budgets.cap_pairs[row.pc]
                           for register in row.reads | row.writes
                           if re.fullmatch(r'R[0-9]+', register)):
        raise ValueError('Explicit quota shrink exposes an original operand outside the examined SM90 prefix')
    else:
        pass
    producers = reaching_scoreboard_producers(rows, successors)
    site_pcs = {site.original_pc for site in sites}
    if not site_pcs <= by_pc.keys():
        raise ValueError('Provide source-qualified points at original instruction PCs')
    # GPR placeholder addresses remain literal native LEA+STS[R] templates.
    # One untouched address per proved role is kept across PUSH/POP; all such
    # registers are excluded from every timestamp/payload allocation below.
    gpr_native_address_instructions: dict[int, Instruction] = {}
    gpr_address_registers: dict[int, int] = {}
    gpr_address_reports: dict[int, dict[str, object]] = {}
    gpr_role_pools: dict[frozenset[int], set[int]] = {}
    gpr_site_roles: dict[int, frozenset[int]] = {}
    gpr_election_forms: dict[int, int] = {}
    if address_bank == 'R':
        if len(site_pcs) != len(sites):
            raise ValueError('GPR native address pairs require distinct source points')
        else:
            site_by_pc = {site.original_pc: site for site in sites}
        marked_definitions: dict[str, dict[int, frozenset[int | None]]] = {}
        predicate_definitions: dict[str, dict[int, frozenset[int | None]]] = {}
        for site in sites:
            source_pc = site.address_source_pc
            if source_pc is None or source_pc not in site_by_pc:
                raise ValueError('GPR native points require their source-qualified PUSH address definition')
            else:
                source_site = site_by_pc[source_pc]
                point = marked_rows[site.template_start // 16:site.template_end // 16 + 1]
                source_point = marked_rows[source_site.template_start // 16:source_site.template_end // 16 + 1]
                native_address_instruction = next(row for row in source_point if row.opcode == 'LEA')
                native_address_match = re.fullmatch(r'LEA R([0-9]+), R([0-9]+), 0x20, 0x18', native_address_instruction.text)
            if native_address_match is None or source_site.address_source_pc != source_pc:
                raise ValueError('Use an actual native cluster-rank GPR LEA from the paired PUSH')
            else:
                native_address_name = 'R' + native_address_match[1]
                source_stores = [row for row in point if row.opcode.split('.')[0] == 'STS']
            if any(not re.fullmatch(r'(?:@\S+\s+)?STS(?:\.64)? \[' + native_address_name
                                   + r'(?:\+0x[48])?\], R[0-9]+', row.text) for row in source_stores):
                raise ValueError('Native GPR stores do not share their paired PUSH address')
            elif any(row.predicate != source_stores[0].predicate for row in source_stores):
                raise ValueError('A GPR point must retain one native writer cohort for all stores')
            elif source_stores[0].predicate is not None and not site.full_warp_election:
                raise ValueError('A GPR native PUSH needs the source full-warp election certificate')
            else:
                if native_address_name not in marked_definitions:
                    marked_definitions[native_address_name] = reaching_register_definitions(marked_rows, native_address_name)
                else:
                    pass
                address_definitions = marked_definitions[native_address_name]
            if source_stores[0].predicate is not None:
                guard = source_stores[0].predicate
                if not re.fullmatch(r'P[0-6]', guard) or any(row.predicate != guard for row in source_stores):
                    raise ValueError('GPR point stores need one positive native elected-writer predicate')
                else:
                    if guard not in predicate_definitions:
                        predicate_definitions[guard] = reaching_register_definitions(marked_rows, guard)
                    else:
                        pass
                    elections = [marked_by_pc[definition] for definition in predicate_definitions[guard][source_stores[0].pc]
                                 if definition is not None and marked_by_pc[definition].opcode == 'ELECT']
                    gpr_election_forms[site.original_pc] = native_election_form(marked, elections)
            else:
                pass
            if any(address_definitions[row.pc] != {native_address_instruction.pc} for row in source_stores):
                raise ValueError('Native GPR address does not have one reaching paired-PUSH definition')
            else:
                gpr_native_address_instructions[source_pc] = native_address_instruction
            role = (warp_lifetimes.possible_warps_by_pc[site.original_pc]
                    if warp_lifetimes is not None else frozenset())
            lifetime_used = (warp_lifetimes.lifetime_accesses_by_pc[site.original_pc]
                             if warp_lifetimes is not None else used)
            available = set(unused_gprs(lifetime_used, set(), budgets.guaranteed_caps[site.original_pc]))
            gpr_role_pools[role] = gpr_role_pools.get(role, available) & available
            gpr_site_roles[site.original_pc] = role
        role_addresses: dict[frozenset[int], int] = {}
        for role, pool in gpr_role_pools.items():
            pool -= set(role_addresses.values())
            if not pool:
                raise ValueError('No whole-role untouched GPR can retain the native paired address')
            else:
                role_addresses[role] = min(pool)
        for site in sites:
            if gpr_site_roles[site.original_pc] != gpr_site_roles[site.address_source_pc]:
                raise ValueError('The native paired address must stay in the same source-proved role')
            elif site.address_source_pc == site.original_pc:
                continue
            else:
                address = role_addresses[gpr_site_roles[site.original_pc]]
                carried_address_lifetime(by_pc, successors, budgets.guaranteed_caps,
                                         site.address_source_pc, site.original_pc, address, site_pcs)
        for source_pc, native_address_instruction in gpr_native_address_instructions.items():
            source_site = site_by_pc[source_pc]
            rank = source_site.address_rank_register
            definition_pc = source_site.address_rank_definition_pc
            consumer_pc = source_site.address_rank_consumer_pc
            if rank is None or definition_pc is None or consumer_pc is None:
                raise ValueError('GPR address materialization requires an original rank/consumer witness')
            else:
                rank_name = f'R{rank}'
                rank_definition, rank_consumer = by_pc[definition_pc], by_pc[consumer_pc]
            if (rank_definition.text != f'S2R {rank_name}, SR_CgaCtaId'
                    or rank_consumer.opcode != 'LEA' or rank_name not in rank_consumer.reads
                    or not definition_pc < consumer_pc < source_pc
                    or rank_definition.predicate is not None or rank_consumer.predicate is not None
                    or any(successors[row.pc] != {row.pc + 16}
                           for row in rows[definition_pc // 16:consumer_pc // 16])
                    or reaching_register_definitions(rows, rank_name)[source_pc] != {definition_pc}
                    or any(register == rank_name for _, register in holds[source_pc].writes)):
                raise ValueError('Native GPR address rank lacks unchanged ready original lineage')
            else:
                reference_age = sum(Control.from_word(row.word).stall
                                    for row in rows[definition_pc // 16:consumer_pc // 16])
                incoming_age = incoming_writer_age(by_pc, predecessors, source_pc, rank_name)
            if incoming_age is None or incoming_age < reference_age:
                raise ValueError('New rank read precedes its existing original LEA readiness witness')
            else:
                gpr_address_registers[source_pc] = role_addresses[gpr_site_roles[source_pc]]
                gpr_address_reports[source_pc] = {
                    'register': gpr_address_registers[source_pc], 'native_LEA_pc': native_address_instruction.pc,
                    'rank_register': rank, 'rank_definition_pc': definition_pc,
                    'rank_original_consumer_pc': consumer_pc, 'reference_issue_age': reference_age,
                    'incoming_issue_age': incoming_age,
                    'possible_warps': sorted(gpr_site_roles[source_pc])}
    else:
        pass
    reserved_addresses = set(gpr_address_registers.values())
    # Observation inputs stay live from their original definitions through all
    # recorder reads, even when the original computation has no later use.
    payload_reads = {
        pc: frozenset(f'R{site.payload_register}' for site in sites
                      if site.original_pc == pc and site.payload_register is not None
                      and site.payload_register < 255)
        for pc in site_pcs
    }
    recorder_live = register_liveness([
        replace(row, reads=row.reads | payload_reads.get(row.pc, frozenset())) for row in rows
    ])
    insertion: dict[int, list[int]] = {}
    retire_before_probe: dict[int, int] = {}
    wait_updates: dict[int, int] = {}
    prefix_waits: dict[int, int] = {}
    reports: list[dict[str, object]] = []
    ordered_sites = sorted(sites, key=lambda site: site.original_pc)
    for site_index, site in enumerate(ordered_sites):
        following_colocated = (site_index + 1 < len(ordered_sites)
                                and ordered_sites[site_index + 1].original_pc == site.original_pc)
        previous_colocated_slot = (reports[-1]['slot'] if reports
                                    and reports[-1]['original_pc'] == site.original_pc
                                    and reports[-1]['preserved_predicate'] is None else None)
        point = marked_rows[site.template_start // 16:site.template_end // 16 + 1]
        source_clock = point[0]
        if point[-1].opcode != 'PMTRIG':
            raise ValueError('Site template must end with a native PMTRIG anchor')
        sm_clock_match = SM_CLOCK_PATTERN.fullmatch(source_clock.text)
        global_clock_match = GLOBALTIMER_LO_PATTERN.fullmatch(source_clock.text)
        sync_gt_rows: list[tuple[Instruction, int]] = []
        sync_gt_source_reg: int | None = None
        if sm_clock_match is not None:
            source_timestamp = int(sm_clock_match[1])
            gt64_matches = [(row, m) for row in point[1:-1] if (m := GLOBALTIMER_64_PATTERN.fullmatch(row.text)) is not None]
            gtlo_matches = [(row, m) for row in point[1:-1] if (m := GLOBALTIMER_LO_PATTERN.fullmatch(row.text)) is not None]
            gthi_matches = [(row, m) for row in point[1:-1] if (m := GLOBALTIMER_HI_PATTERN.fullmatch(row.text)) is not None]
            if gt64_matches:
                if len(gt64_matches) != 1 or gtlo_matches or gthi_matches:
                    raise ValueError('Clock-sync anchor template must contain one 64-bit SR_GLOBALTIMER read')
                gt_row, gt_match = gt64_matches[0]
                sync_gt_source_reg = int(gt_match[1])
                if sync_gt_source_reg % 2 != 0:
                    raise ValueError('64-bit SR_GLOBALTIMER read must target an even GPR pair')
                sync_gt_rows = [(gt_row, 0)]
                detected_domain = 'sync'
                clock_source_register = 'SR_CLOCKLO+SR_GLOBALTIMER'
            elif gtlo_matches or gthi_matches:
                if len(gtlo_matches) != 1 or len(gthi_matches) != 1:
                    raise ValueError('Split global-timer sync anchor requires both SR_GLOBALTIMERLO and SR_GLOBALTIMERHI')
                lo_row, lo_match = gtlo_matches[0]
                hi_row, hi_match = gthi_matches[0]
                lo_reg, hi_reg = int(lo_match[1]), int(hi_match[1])
                if lo_reg % 2 != 0 or hi_reg != lo_reg + 1:
                    raise ValueError('Split SR_GLOBALTIMERLO/HI sync anchor must target a contiguous even GPR pair')
                sync_gt_source_reg = lo_reg
                sync_gt_rows = [(lo_row, 0), (hi_row, 1)]
                detected_domain = 'sync'
                clock_source_register = 'SR_CLOCKLO+SR_GLOBALTIMERLO/HI'
            else:
                detected_domain = 'sm'
                clock_source_register = 'SR_CLOCKLO'
        elif global_clock_match is not None:
            source_timestamp = int(global_clock_match[1])
            detected_domain = 'global'
            clock_source_register = 'SR_GLOBALTIMERLO'
        else:
            raise ValueError('Site template must be an actual native SR_CLOCKLO or SR_GLOBALTIMERLO / PMTRIG point')
        if site.clock_domain is not None:
            if site.clock_domain not in CLOCK_DOMAINS:
                raise ValueError(f'Unsupported site clock_domain {site.clock_domain!r}')
            if site.clock_domain != detected_domain:
                raise ValueError(
                    f'Site at {site.original_pc:#x} declared clock_domain={site.clock_domain!r}, '
                    f'but template uses {detected_domain!r} ({clock_source_register})'
                )
        if clock_policy == 'global_only' and detected_domain != 'global':
            raise ValueError(
                f'clock_policy=global_only rejects {detected_domain!r} template ({clock_source_register}) at {site.original_pc:#x}'
            )
        tag_rows = [row for row in point if row.opcode == 'LOP3.LUT' and f'R{source_timestamp}' in row.reads & row.writes]
        if not 1 <= len(tag_rows) <= 2:
            raise ValueError('Site template must contain one or two native LOP3.LUT timestamp-tag instructions')
        tag_pcs = {row.pc for row in tag_rows}
        sync_gt_offsets = {row.pc: offset for row, offset in sync_gt_rows}
        source_store = next(row for row in point if row.opcode == 'STS' and re.fullmatch(
            r'(?:@\S+\s+)?STS \[' + address_bank + r'[0-9]+\], R' + str(source_timestamp), row.text))
        sync_store: Instruction | None = None
        if detected_domain == 'sync':
            if site.payload_register is not None:
                raise ValueError('Clock-sync anchor site carries its 64-bit globaltimer payload implicitly; payload_register must be None')
            sync_store = next(
                (row for row in point if row.opcode == 'STS.64' and re.fullmatch(
                    r'(?:@\S+\s+)?STS\.64 \[' + address_bank + r'[0-9]+\+0x8\], R' + str(sync_gt_source_reg), row.text)),
                None,
            )
            if sync_store is None:
                raise ValueError('Clock-sync anchor template must store its 64-bit globaltimer via STS.64 [...+0x8]')
            payload_store = None
            needs_election = source_store.predicate is not None or sync_store.predicate is not None
        else:
            payload_store = next((row for row in point if row.opcode == 'STS' and '+0x4]' in row.text), None)
            needs_election = source_store.predicate is not None or (
                payload_store is not None and payload_store.predicate is not None)
            if (payload_store is None) != (site.payload_register is None):
                raise ValueError('Site payload arity differs from its actual IKET template')
        payload_materializer = (by_pc[site.payload_original_template_pc]
                                if site.payload_original_template_pc is not None else
                                marked_by_pc[site.payload_template_pc]
                                if site.payload_template_pc is not None else None)
        materializer_kind = ''
        if payload_materializer is not None:
            constant = re.fullmatch(r'(?:@P[0-6]\s+)?IMAD\.MOV\.U32 R([0-9]+), RZ, RZ, (0x[0-9a-f]+)',
                                    payload_materializer.text)
            affine = re.fullmatch(r'VIADD R([0-9]+), R([0-9]+), (0x[0-9a-f]+)',
                                  payload_materializer.text)
            original_affine = re.fullmatch(r'IADD3 R([0-9]+), R([0-9]+), (-?0x[0-9a-f]+), RZ',
                                           payload_materializer.text)
            if constant is not None and site.payload_register == 255:
                materializer_kind = 'native immediate'
            elif (affine is not None and site.payload_original_template_pc is not None
                  and site.payload_addend is not None and site.payload_register is not None
                  and site.payload_register < 255):
                materializer_kind = 'original native VIADD affine add'
            elif affine is not None and site.payload_register is not None and site.payload_register < 255:
                materializer_kind = 'native affine add'
            elif (original_affine is not None and site.payload_original_template_pc is not None
                  and site.payload_register is not None and site.payload_register < 255
                  and site.payload_addend is not None):
                materializer_kind = 'original native IADD3 affine add'
            else:
                raise ValueError('Payload materialization must use an actual native immediate or simple VIADD template')
            materializer_destination = int(constant[1] if constant is not None else
                                           affine[1] if affine is not None else original_affine[1])
            if (payload_store is None or (site.payload_original_template_pc is None
                    and not re.search(r', R'+str(materializer_destination)+r'$', payload_store.text))):
                raise ValueError('Native materializer does not produce the selected payload store value')
        else:
            materializer_destination = -1
        pc = site.original_pc
        cap = min(budgets.guaranteed_caps[pc], 255)
        unavailable = set(recorder_live[pc]) | tensors[pc].open | tensors[pc].committed | future[pc]
        unavailable |= {register for _, register in holds[pc].reads | holds[pc].writes}
        # Apply the observed SM90 allocation-count margin before selecting
        # globally untouched GPRs; nominal tail slots are not scratch space.
        unavailable |= {f'R{register}' for register in reserved_addresses}
        lifetime_used = (warp_lifetimes.lifetime_accesses_by_pc[pc]
                         if warp_lifetimes is not None else used)
        registers = unused_gprs(lifetime_used, unavailable, cap)
        predicates = ([index for index in range(7) if f'P{index}' not in unavailable]
                      if needs_election else [7])
        untouched_predicates = [index for index in predicates if f'P{index}' not in used]
        if address_bank == 'R' and needs_election and untouched_predicates:
            predicates = untouched_predicates
        else:
            pass
        preserved_predicate = site.preserve_predicate if not predicates else None
        timestamp_registers = registers.copy()
        payload_registers = registers.copy() if payload_materializer is not None else []
        available_register_set = set(registers)
        sync_pair_bases = (
            [r for r in registers if r % 2 == 0 and (r + 1) in available_register_set]
            if detected_domain == 'sync' else []
        )
        save_register = -1
        if preserved_predicate is not None:
            if any(register == f'P{preserved_predicate}' for _, register in holds[pc].reads | holds[pc].writes):
                raise ValueError('A preserved predicate still has an incoming variable-latency hold')
            else:
                predicates = [preserved_predicate]
            save_options = registers.copy()
            save_options = [register for register in save_options if any(
                scratch != register
                and (payload_materializer is None or any(
                    payload not in {register, scratch} for payload in payload_registers))
                and (detected_domain != 'sync' or any(
                    register not in {base, base + 1} and scratch not in {base, base + 1}
                    for base in sync_pair_bases))
                for scratch in timestamp_registers)]
            if not save_options:
                raise ValueError(f'No distinct unused predicate-save, timestamp and payload GPRs at {pc:#x}; timestamp={timestamp_registers}, payload={payload_registers}')
            else:
                save_template = next(row for row in rows if re.fullmatch(r'SEL R[0-9]+, RZ, 0x1, !?P[0-6]', row.text))
                save_register = min(save_options)
                registers.remove(save_register)
                timestamp_registers = [register for register in timestamp_registers if register != save_register]
                payload_registers = [register for register in payload_registers if register != save_register]
                sync_pair_bases = [base for base in sync_pair_bases if save_register not in {base, base + 1}]
        else:
            pass
        busy_slots = {slot for slot, producer in producers[pc]}
        slots = [slot for slot in range(6) if slot not in busy_slots]
        entry_reclaimed_slot: int | None = None
        if not slots:
            entry_reclaimed_slot = min(range(6), key=lambda slot: sum(
                held_slot == slot for held_slot, producer in producers[pc]))
            slots = [entry_reclaimed_slot]
        else:
            pass
        if (not timestamp_registers or not predicates or not slots
                or (payload_materializer is not None and not payload_registers)
                or (detected_domain == 'sync' and not sync_pair_bases)):
            raise ValueError(f'No unused owned GPR scratch, predicate or scoreboard at {pc:#x}')
        if site.payload_register is not None and site.payload_register < 255:
            payload_name = f'R{site.payload_register}'
            definitions = set(site.payload_definition_pcs)
            if site.payload_definition_pc is not None:
                definitions.add(site.payload_definition_pc)
            else:
                pass
            if definitions:
                if any(payload_name not in by_pc[definition].writes for definition in definitions):
                    raise ValueError('Every agent payload definition must be an actual original write')
                pending_definitions: list[tuple[int, bool]] = [(rows[0].pc, False)]
                visited_definitions: set[tuple[int, bool]] = set()
                while pending_definitions:
                    current, defined = pending_definitions.pop()
                    if (current, defined) in visited_definitions:
                        continue
                    visited_definitions.add((current, defined))
                    if current == pc:
                        if not defined:
                            raise ValueError(f'Original path reaches payload {payload_name} at {pc:#x} without a stated definition: {site.meaning}')
                        else:
                            continue
                    else:
                        row = by_pc[current]
                    if payload_name in row.writes:
                        if row.pc in definitions:
                            if row.predicate is None:
                                defined = True
                            else:
                                pending_definitions.extend((target, True) for target in successors[current])
                        elif row.predicate is None:
                            defined = False
                        else:
                            pending_definitions.extend((target, False) for target in successors[current])
                    else:
                        pass
                    pending_definitions.extend((target, defined) for target in successors[current])
            else:
                if payload_name not in live[pc]:
                    raise ValueError('A dead original payload needs an agent-stated reaching definition')
                else:
                    pass
            if any(register == payload_name for _, register in holds[pc].writes):
                raise ValueError('Payload register is not a ready original value at the requested site')
        else:
            payload_name = ''
        if payload_materializer is not None and len(registers) < 2:
            raise ValueError(f'Native payload at {pc:#x} requires two distinct unused GPRs; eligible={registers}: {site.meaning}')
        else:
            pass
        choices: list[tuple[int, int, int, int, set[int], set[int], int, int]] = []
        for scratch in timestamp_registers:
            # Interior holes have no original fixed/variable-latency operands
            # and no future original clobber. Prefer them for a materialized
            # payload, then compare each timestamp choice's full frontier.
            # Other payload pairs remain unsearched by this bounded candidate.
            payload_options = [index for index in payload_registers if index != scratch]
            if payload_materializer is not None and not payload_options:
                continue
            else:
                pass
            payload_scratch = min(payload_options) if payload_materializer is not None else -1
            sync_options = [base for base in sync_pair_bases if scratch not in {base, base + 1}]
            if detected_domain == 'sync' and not sync_options:
                continue
            sync_scratch = min(sync_options) if detected_domain == 'sync' else -1
            for predicate in predicates:
                for slot in slots:
                    # A materialized store reads its new scratch, not the input
                    # of the preceding native VIADD. Keep entry readiness for
                    # that input, but do not invent a store hold on it.
                    held = ({f'R{scratch}', f'P{predicate}'}
                            | ({payload_name} if payload_name and payload_materializer is None else set()))
                    if address_bank == 'R':
                        held.add(f'R{gpr_address_registers[site.address_source_pc]}')
                    else:
                        pass
                    if payload_scratch >= 0:
                        held.add(f'R{payload_scratch}')
                    else:
                        pass
                    if sync_scratch >= 0:
                        held.add(f'R{sync_scratch}')
                        held.add(f'R{sync_scratch + 1}')
                    frontier, probe_frontier = store_retirement_frontier(
                        by_pc, successors, pc, held, slot, site_pcs)
                    # This is a safety traversal, not a proof that an original
                    # polling loop terminates. Every overwrite, slot reuse,
                    # exit and repeated probe is a retirement frontier. A
                    # hazard-free polling cycle can safely retain the slot.
                    if not frontier:
                        continue
                    gap = min((current - pc) // 16 for current in frontier) if all(current >= pc for current in frontier) else 0
                    choices.append((gap, scratch, predicate, slot, frontier, probe_frontier, payload_scratch, sync_scratch))
        if not choices:
            raise ValueError(f'No qualified scratch/retirement combination at {pc:#x}; timestamp={timestamp_registers}, payload={payload_registers}, save={save_register}: {site.meaning}')
        gap, scratch, predicate, slot, frontier, probe_frontier, payload_scratch, sync_scratch = max(
            choices, key=lambda item: (item[0], -item[1], -item[2], -item[3]))
        for current in (() if preserved_predicate is not None or following_colocated else frontier):
            if current in probe_frontier:
                retire_before_probe[current] = retire_before_probe.get(current, 0) | (1 << slot)
            elif by_pc[current].predicate is not None:
                # A wait in a guarded original word would not retire the store
                # on every path. Keep that word exact and add an unconditional
                # wait immediately before its possible clobber/slot reuse.
                prefix_waits[current] = prefix_waits.get(current, 0) | (1 << slot)
            else:
                control = Control.from_word(by_pc[current].word)
                if not control.wait_mask & (1 << slot):
                    wait_updates[current] = wait_updates.get(current, 0) | (1 << slot)
                else:
                    pass
        # Retain the actual template's recorder order and issue spacing. Removing
        # a cached-address ULEA transfers its stall cycles to the previous word;
        # this first restoration does not speculate about shorter device latency.
        election_form = gpr_election_forms[pc] if address_bank == 'R' and needs_election else native_form
        words = ([Control(stall=2, yield_flag=False).apply(election_form | (predicate << 81))]
                 if needs_election else [])
        if save_register >= 0:
            save_word = ((save_template.word & ~((255 << 16) | (15 << 87)))
                         | (save_register << 16) | ((predicate | 8) << 87))
            words.insert(0, Control(stall=13, yield_flag=True).apply(save_word))
        else:
            pass
        predicate_readiness: dict[str, int] | None = None
        if preserved_predicate is not None and site.predicate_readiness_producer_pc is not None:
            if site.predicate_readiness_consumer_pc is None:
                raise ValueError('Provide both original predicate-preservation readiness reference PCs')
            else:
                source_producer = by_pc[site.predicate_readiness_producer_pc]
                source_consumer = by_pc[site.predicate_readiness_consumer_pc]
            if (f'P{predicate}' not in source_producer.writes or f'P{predicate}' not in source_consumer.reads
                    or source_producer.predicate is not None or source_consumer.predicate is not None
                    or any(row.flow != 'fallthrough' for row in rows[
                        source_producer.pc // 16:source_consumer.pc // 16])):
                raise ValueError('Predicate preservation needs an actual original producer/consumer path')
            else:
                reference_age = sum(Control.from_word(row.word).stall for row in rows[
                    source_producer.pc // 16:source_consumer.pc // 16])
                incoming_age = incoming_writer_age(by_pc, predecessors, pc, f'P{predicate}')
            if incoming_age is None:
                raise ValueError('The preserved predicate has no original writer')
            else:
                padding = max(0, reference_age - incoming_age)
            if padding:
                words.insert(0, encode_nop(Control(stall=padding, yield_flag=padding > 11)))
            else:
                pass
            predicate_readiness = {'reference_producer_pc': source_producer.pc,
                                   'reference_consumer_pc': source_consumer.pc,
                                   'reference_age_cycles': reference_age,
                                   'incoming_age_cycles': incoming_age,
                                   'added_prefix_cycles': padding}
        else:
            pass
        if entry_reclaimed_slot is not None and words:
            entry_control = Control.from_word(words[0])
            words[0] = replace(entry_control, wait_mask=entry_control.wait_mask
                               | (1 << entry_reclaimed_slot)).apply(words[0])
        else:
            pass
        payload_readiness: dict[str, int] | None = None
        if site.payload_readiness_producer_pc is not None:
            if site.payload_readiness_consumer_pc is None:
                raise ValueError('Provide both original payload readiness reference PCs')
            else:
                pass
            source_producer = by_pc[site.payload_readiness_producer_pc]
            source_consumer = by_pc[site.payload_readiness_consumer_pc]
            if (source_producer.predicate is not None or source_consumer.predicate is not None
                    or not source_producer.writes & source_consumer.reads
                    or any(by_pc[definition].opcode != source_producer.opcode for definition in definitions)
                    or any(row.flow != 'fallthrough' for row in rows[
                        source_producer.pc // 16:source_consumer.pc // 16])):
                raise ValueError('Payload readiness needs an actual unguarded original producer/consumer pair')
            else:
                reference_age = sum(Control.from_word(row.word).stall for row in rows[
                    source_producer.pc // 16:source_consumer.pc // 16])
            incoming_age = incoming_writer_age(by_pc, predecessors, pc, payload_name)
            if incoming_age is None:
                raise ValueError('Payload readiness has no reaching original writer')
            else:
                prefix_age = sum(Control.from_word(word).stall for word in words)
                padding = max(0, reference_age - incoming_age - prefix_age)
            election_index = next(index for index, word in enumerate(words) if word & 0xfff == 0x82f)
            election_control = Control.from_word(words[election_index])
            required_stall = election_control.stall + padding
            if required_stall > 15:
                raise ValueError('Payload source readiness cannot fit the current election control')
            else:
                words[election_index] = replace(election_control, stall=required_stall,
                    yield_flag=election_control.yield_flag or required_stall > 11).apply(words[election_index])
            payload_readiness = {'reference_producer_pc': source_producer.pc,
                                 'reference_consumer_pc': source_consumer.pc,
                                 'reference_age_cycles': reference_age,
                                 'incoming_age_cycles': incoming_age,
                                 'probe_prefix_cycles_before_padding': prefix_age,
                                 'added_election_stall_cycles': padding}
        else:
            pass
        materializer_word: int | None = None
        materializer_control: Control | None = None
        if payload_materializer is not None:
            materializer_word = ((payload_materializer.word & ~(255 << 16))
                                 | (payload_scratch << 16))
            if materializer_kind == 'native affine add':
                materializer_word = ((materializer_word & ~(255 << 24))
                                     | (site.payload_register << 24))
            elif materializer_kind in {'original native IADD3 affine add', 'original native VIADD affine add'}:
                materializer_word = ((materializer_word & ~((255 << 24) | (0xffffffff << 32)))
                                     | (site.payload_register << 24)
                                     | ((site.payload_addend & 0xffffffff) << 32))
            elif payload_materializer.predicate is not None:
                materializer_word = (materializer_word & ~(15 << 12)) | (predicate << 12)
            else:
                pass
            materializer_control = replace(Control.from_word(payload_materializer.word),
                                           wait_mask=0, read_barrier=7, write_barrier=7, reuse=0)
            if materializer_kind == 'original native IADD3 affine add':
                materializer_control = replace(materializer_control, stall=13, yield_flag=True)
            else:
                pass
            if site.payload_original_template_pc is not None or not site.template_start <= payload_materializer.pc <= site.template_end:
                words.append(materializer_control.apply(materializer_word))
            else:
                pass
        else:
            pass
        template_order: list[str] = []
        for native in point:
            native_control = replace(Control.from_word(native.word), wait_mask=0,
                                     read_barrier=7, write_barrier=7)
            if native.opcode == 'ULEA':
                previous_control = Control.from_word(words[-1])
                combined_stall = previous_control.stall + native_control.stall
                if combined_stall > 15:
                    raise ValueError('Native address-removal spacing exceeds one control word')
                else:
                    words[-1] = replace(previous_control, stall=combined_stall,
                                        yield_flag=True).apply(words[-1])
                continue
            if native.opcode == 'LEA' and address_bank == 'R':
                word = ((native.word & ~((255 << 16) | (255 << 24)))
                        | (gpr_address_registers[site.address_source_pc] << 16)
                        | (site.address_rank_register << 24))
                words.append(native_control.apply(word))
                template_order.append(native.opcode)
                continue
            else:
                pass
            if native.pc == source_clock.pc:
                word = (native.word & ~(255 << 16)) | (scratch << 16)
            elif native.pc in sync_gt_offsets:
                word = (native.word & ~(255 << 16)) | ((sync_scratch + sync_gt_offsets[native.pc]) << 16)
            elif native.pc in tag_pcs:
                word = ((native.word & ~((255 << 16) | (255 << 24)))
                        | (scratch << 16) | (scratch << 24))
            elif native.pc == source_store.pc:
                if address_bank == 'UR':
                    word = ((native.word & ~((255 << 32) | (63 << 64) | (15 << 12)))
                            | (scratch << 32) | (address_register << 64) | (predicate << 12))
                else:
                    word = ((native.word & ~((255 << 32) | (255 << 24) | (15 << 12)))
                            | (scratch << 32) | (gpr_address_registers[site.address_source_pc] << 24)
                            | (predicate << 12))
                native_control = replace(native_control, read_barrier=slot)
            elif sync_store is not None and native.pc == sync_store.pc:
                if address_bank == 'UR':
                    word = ((native.word & ~((255 << 32) | (63 << 64) | (15 << 12)))
                            | (sync_scratch << 32) | (address_register << 64) | (predicate << 12))
                else:
                    word = ((native.word & ~((255 << 32) | (255 << 24) | (15 << 12)))
                            | (sync_scratch << 32) | (gpr_address_registers[site.address_source_pc] << 24)
                            | (predicate << 12))
                native_control = replace(native_control, read_barrier=slot)
            elif payload_store is not None and native.pc == payload_store.pc and site.payload_register is not None:
                payload_output = payload_scratch if payload_materializer is not None else site.payload_register
                if address_bank == 'UR':
                    word = ((native.word & ~((255 << 32) | (63 << 64) | (15 << 12)))
                            | (payload_output << 32) | (address_register << 64) | (predicate << 12))
                else:
                    word = ((native.word & ~((255 << 32) | (255 << 24) | (15 << 12)))
                            | (payload_output << 32) | (gpr_address_registers[site.address_source_pc] << 24)
                            | (predicate << 12))
                native_control = replace(native_control, read_barrier=slot)
            elif (payload_materializer is not None and site.payload_original_template_pc is None
                  and native.pc == payload_materializer.pc
                  and materializer_word is not None and materializer_control is not None):
                word = materializer_word
                native_control = materializer_control
            elif native.pc == point[-1].pc:
                word = native.word
            else:
                raise ValueError('Point template contains work outside its native recorder sequence')
            words.append(native_control.apply(word))
            template_order.append(native.opcode)
        if entry_reclaimed_slot is not None and not needs_election:
            entry_control = Control.from_word(words[0])
            words[0] = replace(entry_control, wait_mask=entry_control.wait_mask
                               | (1 << entry_reclaimed_slot)).apply(words[0])
        else:
            pass
        if preserved_predicate is not None:
            restore_control = Control(stall=13, yield_flag=True, wait_mask=1 << slot)
            restore_template = next(row for row in rows if re.fullmatch(
                r'ISETP.NE.AND P[0-6], PT, R[0-9]+, RZ, PT', row.text))
            restore_word = ((restore_template.word & ~((7 << 81) | (255 << 24)))
                            | (predicate << 81) | (save_register << 24))
            words.append(restore_control.apply(restore_word))
        else:
            pass
        materializer_spacing: dict[str, int] | None = None
        if materializer_kind == 'original native VIADD affine add':
            reference_age = Control.from_word(payload_materializer.word).stall
            reference_consumer_pc: int | None = None
            for row in rows[payload_materializer.pc // 16 + 1:]:
                if f'R{materializer_destination}' in row.reads:
                    reference_consumer_pc = row.pc
                    break
                elif f'R{materializer_destination}' in row.writes or row.flow != 'fallthrough':
                    raise ValueError('The native materializer has no local original data-consumer witness')
                else:
                    reference_age += Control.from_word(row.word).stall
            if reference_consumer_pc is None:
                raise ValueError('The native materializer has no original data-consumer witness')
            else:
                materializer_index = next(index for index, word in enumerate(words)
                    if word & 0xfff == payload_materializer.word & 0xfff
                    and (word >> 16) & 255 == payload_scratch)
                store_index = next(index for index, word in enumerate(words)
                    if word & 0xfff == payload_store.word & 0xfff
                    and (word >> 32) & 255 == payload_scratch)
                new_age = sum(Control.from_word(word).stall for word in words[materializer_index:store_index])
            if new_age < reference_age:
                raise ValueError('The scheduled payload store reads earlier than its original native data-consumer witness')
            else:
                materializer_spacing = {'original_producer_pc': payload_materializer.pc,
                                        'original_consumer_pc': reference_consumer_pc,
                                        'original_producer_to_consumer_cycles': reference_age,
                                        'inserted_materializer_to_payload_store_cycles': new_age,
                                        'materializer_stall_cycles': materializer_control.stall}
        if previous_colocated_slot is not None:
            first_control = Control.from_word(words[0])
            words[0] = replace(first_control, wait_mask=first_control.wait_mask
                               | (1 << previous_colocated_slot)).apply(words[0])
        else:
            pass
        guard_readiness = (preserve_guard_readiness(words, next(index for index, word in enumerate(words)
                              if word & 0xfff == 0x82f)) if needs_election else None)
        insertion_offset = len(insertion.get(pc, []))
        insertion.setdefault(pc, []).extend(words)
        reports.append({'original_pc': pc, 'meaning': site.meaning, 'template_start': site.template_start,
                        'template_end': site.template_end, 'scratch': scratch, 'predicate': predicate,
                        'clock_domain': detected_domain,
                        'clock_source_register': clock_source_register,
                        'sync_globaltimer_registers': ([sync_scratch, sync_scratch + 1]
                                                       if sync_scratch >= 0 else None),
                        'guaranteed_role_gpr_cap': cap,
                        'unused_gpr_scratch': [index for index in (
                            scratch, payload_scratch,
                            *([] if sync_scratch < 0 else [sync_scratch, sync_scratch + 1]))
                                                    if index >= 0 and f'R{index}' not in lifetime_used],
                        'payload_register': site.payload_register, 'slot': slot,
                        'payload_materializer_pc': site.payload_template_pc,
                        'payload_original_template_pc': site.payload_original_template_pc,
                        'payload_addend': site.payload_addend,
                        'payload_definition_pc': site.payload_definition_pc,
                        'payload_definition_pcs': sorted(definitions) if payload_name else [],
                        'preserved_predicate': preserved_predicate,
                        'predicate_save_register': save_register if save_register >= 0 else None,
                        'predicate_save_is_unused': save_register >= 0 and f'R{save_register}' not in lifetime_used,
                        'predicate_save_incoming_writer_age': (incoming_writer_age(by_pc, predecessors, pc, f'R{save_register}')
                                                               if save_register >= 0 else None),
                        'insertion_word_offset': insertion_offset,
                        'election_word_offset': (next(index for index, word in enumerate(words)
                                                     if word & 0xfff == 0x82f)
                                                 if needs_election else None),
                        'native_guard_readiness': guard_readiness,
                        'native_template_requires_elected_writer': needs_election,
                        'native_placeholder_address_bank': address_bank,
                        'native_GPR_address_source_pc': site.address_source_pc,
                        'source_full_warp_election': site.full_warp_election,
                        'record_retired_before_original_resume': preserved_predicate is not None or following_colocated,
                        'retired_by_following_colocated_point': following_colocated,
                        'previous_colocated_slot_wait': previous_colocated_slot,
                        'entry_reclaimed_scoreboard_slot': entry_reclaimed_slot,
                        'payload_input_readiness': payload_readiness,
                        'predicate_input_readiness': predicate_readiness,
                        'native_materializer_spacing': materializer_spacing,
                        'payload_materializer_kind': materializer_kind,
                        'payload_scratch': payload_scratch if payload_scratch >= 0 else None,
                        'payload_input_store_hold': bool(payload_name and payload_materializer is None),
                        'retirement_frontier': [pc] if following_colocated else sorted(frontier),
                        'retire_at_probe_entries': [pc] if following_colocated else sorted(probe_frontier),
                        'minimum_frontier_instruction_gap': 0 if following_colocated else gap, 'words': len(words),
                        'native_recorder_opcode_order': template_order,
                        'native_issue_spacing': ('preserved; cached-address stall added to preceding word'
                                                 if address_bank == 'UR' else 'preserved literal LEA-to-store controls')})
    sm_site_pcs = [item['original_pc'] for item in reports if item['clock_domain'] == 'sm']
    sync_site_pcs = [item['original_pc'] for item in reports if item['clock_domain'] == 'sync']
    global_site_pcs = [item['original_pc'] for item in reports if item['clock_domain'] == 'global']
    if clock_policy == 'sm_first' and sm_site_pcs and not sync_site_pcs:
        raise ValueError(
            'sm_first clock policy requires at least one global-timer sync anchor site '
            '(SR_CLOCKLO + SR_GLOBALTIMER) when SM-local clock sites are present'
        )
    clock_summary = {
        'policy': clock_policy,
        'sm_clock_sites': sm_site_pcs,
        'sync_anchor_sites': sync_site_pcs,
        'global_timer_sites': global_site_pcs,
        'requires_offline_sync': bool(sm_site_pcs),
    }
    # Cache only the native placeholder address. The actual SDK replaces those
    # stores with its own cursor-addressed global stores; no custom cursor exists.
    first_site = min(sites, key=lambda site: site.original_pc)
    first_point = marked_rows[first_site.template_start // 16:first_site.template_end // 16 + 1]
    if address_bank == 'UR':
        source_address = next(row for row in first_point if re.fullmatch(
            r'ULEA UR[0-9]+, UR[0-9]+, 0x[0-9a-f]+, 0x18', row.text))
        source_rank_register = re.fullmatch(
            r'ULEA UR[0-9]+, (UR[0-9]+), 0x[0-9a-f]+, 0x18', source_address.text)[1]
        source_rank = next(row for row in reversed(marked_rows[:source_address.pc // 16])
                           if row.text == 'S2UR '+source_rank_register+', SR_CgaCtaId')
        rank_word = (source_rank.word & ~(127 << 16)) | (address_register << 16)
        address_word = (source_address.word & ~((63 << 16) | (63 << 24))) | (address_register << 16) | (address_register << 24)
        # Match the SM90 compiler's observed eight-cycle S2UR-to-ULEA spacing.
        # The scoreboard wait alone failed clustered native validation.
        initialization = [Control(stall=8, yield_flag=False, write_barrier=0).apply(rank_word),
                          Control(stall=3, yield_flag=True, wait_mask=1).apply(address_word)]
        address_report: dict[str, object] = {'rank_pc': source_rank.pc, 'address_pc': source_address.pc,
                                            'instruction': source_address.text}
    else:
        initialization = []
        address_report = {'bank': 'R', 'paired_addresses': gpr_address_reports,
                          'reserved_registers': sorted(reserved_addresses),
                          'scope': 'Literal LEA+STS[R], source-proved role lifetime and original ready rank'}
    pc_map: dict[int, int] = {}
    entry_map: dict[int, int] = {}
    emitted: list[int] = initialization.copy()
    for row in rows:
        entry_map[row.pc] = len(emitted) * 16
        if row.pc in insertion:
            words = insertion[row.pc].copy()
            if row.pc in retire_before_probe:
                words[0] = replace(Control.from_word(words[0]), wait_mask=Control.from_word(words[0]).wait_mask | retire_before_probe[row.pc]).apply(words[0])
            else:
                pass
            emitted.extend(words)
        else:
            pass
        if row.pc in prefix_waits:
            emitted.append(encode_nop(Control(stall=1, yield_flag=True,
                                                         wait_mask=prefix_waits[row.pc])))
        else:
            pass
        pc_map[row.pc] = len(emitted) * 16
        word = row.word
        if row.pc in wait_updates:
            word = replace(Control.from_word(word), wait_mask=Control.from_word(word).wait_mask | wait_updates[row.pc]).apply(word)
        else:
            pass
        emitted.append(word)
    for site_report in reports:
        site_report['native_insertion_pc'] = (entry_map[site_report['original_pc']]
                                              + site_report['insertion_word_offset'] * 16)
        if site_report['election_word_offset'] is not None:
            site_report['election_pc'] = (site_report['native_insertion_pc']
                                          + site_report['election_word_offset'] * 16)
        else:
            site_report['election_pc'] = None
    for row in rows:
        if row.target is None:
            continue
        emitted[pc_map[row.pc] // 16] = relocate_branch(emitted[pc_map[row.pc] // 16], row.pc, pc_map[row.pc], entry_map[row.target])
    container = Cubin.parse(marked.original, marked.kernel)
    attributes = decode_attributes(original.sections[original.info_index].data)
    marked_parameter = next(attribute.value for attribute in decode_attributes(container.sections[container.info_index].data) if attribute.kind == 0x0A)
    if not isinstance(marked_parameter, bytes):
        raise ValueError('Marked parameter bank metadata is not the expected layout')
    for attribute in attributes:
        if attribute.kind == 0x0A:
            if not isinstance(attribute.value, bytes):
                raise ValueError('Original parameter bank metadata is not the expected layout')
            attribute.value = marked_parameter[:4] + attribute.value[4:]
        else:
            pass
    container.sections[container.info_index].data = encode_attributes(attributes)
    global_info_index = next(index for index, section in enumerate(container.sections) if section.name == '.nv.info')
    global_attributes = decode_attributes(container.sections[global_info_index].data)
    original_global = decode_attributes(next(section.data for section in original.sections if section.name == '.nv.info'))
    original_resources = {attribute.kind: struct.unpack('<II', attribute.value)[1] for attribute in original_global
                          if isinstance(attribute.value, bytes) and len(attribute.value) == 8 and struct.unpack_from('<I', attribute.value)[0] == original.symbol_index}
    original_resources[0x2F] = target_register_count
    for attribute in global_attributes:
        if (isinstance(attribute.value, bytes) and len(attribute.value) == 8
                and struct.unpack_from('<I', attribute.value)[0] == container.symbol_index):
            attribute.value = struct.pack('<II', container.symbol_index, original_resources[attribute.kind])
        else:
            pass
    container.sections[global_info_index].data = encode_attributes(global_attributes)
    container.register_count = target_register_count
    container.replace_text(b''.join(word.to_bytes(16, 'little') for word in emitted), pc_map, entry_map=entry_map)
    output = container.to_bytes()
    report = {'scope': 'Original-computation restoration; official collection, numerics and matched timing remain application checks',
              'kernel': original.kernel, 'interface': 'Existing IKET metadata and native SM-clock/globaltimer-sync/STS/PMTRIG templates; official collector patches all stores/cursors',
              'clock_summary': clock_summary,
              'original_slots': len(rows), 'new_slots': len(emitted), 'original_register_count': original.register_count,
              'extra_registers': extra_registers,
              'marked_register_count': marked.register_count, 'candidate_register_count': Cubin.parse(output, original.kernel).register_count,
              'helper_reserved_uniform_regs': [0, 1], 'placeholder_address_register': address_register,
              'scratch_excluded_gprs': [1, 255], 'highest_original_used_gpr': highest_used_gpr,
              'native_address_template': address_report,
              'payload_allocation_search': 'Untouched GPRs over the established whole lifetime, within path-proved ownership and the examined SM90 two-slot margin',
              'sites': reports, 'original_pc_map': {str(pc): target for pc, target in pc_map.items()},
              'branch_entry_map': {str(pc): target for pc, target in entry_map.items()},
              'original_control_wait_bits_added': {str(pc): mask for pc, mask in wait_updates.items()},
              'unconditional_wait_prefixes': {str(pc): mask for pc, mask in prefix_waits.items()},
              'source_boundaries_are_agent_resolved': True,
              'claim_limit': 'A retained computation stream is not automatically the same observation. Source work membership and launch-level event population must be checked for each view.'}
    if extra_registers:
        report['register_growth_scope'] = ('Static declaration only; original U instructions and GPR assignments remain the reference. '
                                          'Verify actual launch residency and matched timing separately.')
    else:
        pass
    if warp_lifetimes is not None:
        report['scratch_lifetime_scope'] = 'Complete source-proved role lifetimes; unspecified CFG edges retained'
        report['source_role_warps_by_site'] = {str(site.original_pc): sorted(
            warp_lifetimes.possible_warps_by_pc[site.original_pc]) for site in sites}
    else:
        pass
    if quota_edits:
        report['original_reference'] = 'True U; explicit quota-only Uq is composed before restoration, never relabeled clean U'
        report['quota_edits'] = [{'original_pc': edit['pc'], 'original_count': edit['original_count'],
                                  'register_count': edit['register_count'],
                                  'true_U_word': f"{true_original_words[edit['pc']]:032x}",
                                  'quota_Uq_word': f"{by_pc[edit['pc']].word:032x}",
                                  'candidate_pc': pc_map[edit['pc']],
                                  'candidate_word': f"{emitted[pc_map[edit['pc']] // 16]:032x}"}
                                 for edit in quota_edits]
        report['quota_composition'] = {
            'true_U_to_quota': 'Identity PCs; only the explicit quota_edits change words',
            'quota_to_candidate': 'original_pc_map and branch_entry_map',
        }
    else:
        pass
    return output, report
