"""Optimize an ordinary IKET image while retaining its official collection path."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import TypedDict

from .isa import UnsupportedStaticDecodeError
from .elf import Cubin
from .restore import CLOCK_POLICIES, Site, restore_original_compute
from .roles import QuotaEdit, RoleFacts


class OptionalSiteFields(TypedDict, total=False):
    payload_template_pc: int | None
    payload_addend: int | None
    payload_original_template_pc: int | None
    payload_definition_pc: int | None
    payload_definition_pcs: list[int]
    preserve_predicate: int | None
    payload_readiness_producer_pc: int | None
    payload_readiness_consumer_pc: int | None
    predicate_readiness_producer_pc: int | None
    predicate_readiness_consumer_pc: int | None
    address_source_pc: int | None
    address_rank_register: int | None
    address_rank_definition_pc: int | None
    address_rank_consumer_pc: int | None
    full_warp_election: bool
    clock_domain: str | None


class SiteFields(OptionalSiteFields):
    original_pc: int
    template_start: int
    template_end: int
    payload_register: int | None
    meaning: str


class OptionalPlanFields(TypedDict, total=False):
    extra_registers: int
    native_effects: bool
    role_facts: RoleFacts
    quota_edits: list[QuotaEdit]
    clock_policy: str


class SitePlan(OptionalPlanFields):
    kernel: str
    sites: list[SiteFields]


def read_plan(path: Path) -> tuple[str, list[Site], int]:
    """Read ordered source sites and optional static register growth."""
    plan: SitePlan = json.loads(path.read_text())
    return parse_plan(plan)


def parse_plan(plan: SitePlan) -> tuple[str, list[Site], int]:
    extra_registers = plan.get('extra_registers', 0)
    if type(extra_registers) is not int or extra_registers < 0:
        raise ValueError('extra_registers must be a nonnegative integer')
    else:
        pass
    sites = [Site(
        original_pc=entry['original_pc'], template_start=entry['template_start'],
        template_end=entry['template_end'], payload_register=entry['payload_register'],
        meaning=entry['meaning'], payload_template_pc=entry.get('payload_template_pc'),
        payload_addend=entry.get('payload_addend'),
        payload_original_template_pc=entry.get('payload_original_template_pc'),
        payload_definition_pc=entry.get('payload_definition_pc'),
        payload_definition_pcs=tuple(entry.get('payload_definition_pcs', ())),
        preserve_predicate=entry.get('preserve_predicate'),
        payload_readiness_producer_pc=entry.get('payload_readiness_producer_pc'),
        payload_readiness_consumer_pc=entry.get('payload_readiness_consumer_pc'),
        predicate_readiness_producer_pc=entry.get('predicate_readiness_producer_pc'),
        predicate_readiness_consumer_pc=entry.get('predicate_readiness_consumer_pc'),
        address_source_pc=entry.get('address_source_pc'),
        address_rank_register=entry.get('address_rank_register'),
        address_rank_definition_pc=entry.get('address_rank_definition_pc'),
        address_rank_consumer_pc=entry.get('address_rank_consumer_pc'),
        full_warp_election=entry.get('full_warp_election', False),
        clock_domain=entry.get('clock_domain'),
    ) for entry in plan['sites']]
    return plan['kernel'], sites, extra_registers


def metadata_snapshot(image: bytes) -> dict[str, object]:
    """Use official IKET declarations and decoded event/payload populations."""
    from iket import Context

    context = Context(image)
    return {
        'ranges': sorted((item.range_id, item.range_name, int(item.range_type), int(item.evt_pair_mode))
                         for item in context.get_all_ranges()),
        'events': sorted((item.event_id, item.event_name, int(item.payload_type),
                          int(item.event_pos), item.range_id) for item in context.get_all_events()),
        'kernels': {kernel.kernel_name: sorted(Counter(
            (point.event_attr.event_id, int(point.event_attr.payload_type))
            for point in kernel.instrument_points).items())
            for kernel in context.get_kernels_instrument_info()},
    }


def optimize(original: Path, marked: Path, sites: Path, output: Path) -> dict[str, object]:
    """Write A.cubin/A.json; compilation, loading and collection stay upstream."""
    plan: SitePlan = json.loads(sites.read_text())
    kernel, source_sites, extra_registers = parse_plan(plan)
    native_effects = plan.get('native_effects', False)
    if type(native_effects) is not bool:
        raise ValueError('native_effects must be a boolean')
    else:
        pass
    clock_policy = plan.get('clock_policy', 'sm_first')
    if clock_policy not in CLOCK_POLICIES:
        raise ValueError(f'Unsupported clock_policy {clock_policy!r}')
    original_bytes = original.read_bytes()
    marked_bytes = marked.read_bytes()
    original_image = Cubin.parse(original_bytes, kernel)
    marked_image = Cubin.parse(marked_bytes, kernel)
    disassembler = shutil.which('nvdisasm')
    if disassembler is None:
        raise FileNotFoundError('nvdisasm must be available on PATH')
    original_options = (['--print-life-ranges', '--cuda-function-index', str(original_image.symbol_index)]
                        if native_effects else ['--print-line-info-inline'])
    marked_options = (['--print-life-ranges', '--cuda-function-index', str(marked_image.symbol_index)]
                      if native_effects else ['--print-line-info-inline'])
    original_listing = subprocess.run(
        [disassembler, *original_options, str(original.resolve())],
        stdout=subprocess.PIPE, text=True, check=True,
    ).stdout
    marked_listing = subprocess.run(
        [disassembler, *marked_options, str(marked.resolve())],
        stdout=subprocess.PIPE, text=True, check=True,
    ).stdout
    before_metadata = metadata_snapshot(marked_bytes)
    candidate, report = restore_original_compute(
        original_image, original_listing, marked_image, marked_listing, source_sites,
        extra_registers=extra_registers, native_effects=native_effects,
        role_facts=plan.get('role_facts'), quota_edits=plan.get('quota_edits', ()),
        clock_policy=clock_policy,
    )
    after_metadata = metadata_snapshot(candidate)
    if before_metadata != after_metadata:
        raise ValueError('The candidate changes official IKET event/range declarations or event/payload populations')
    with tempfile.TemporaryDirectory(prefix='aiket-') as directory:
        candidate_path = Path(directory) / 'candidate.cubin'
        candidate_path.write_bytes(candidate)
        subprocess.run([disassembler, '--print-line-info-inline', str(candidate_path)],
                       stdout=subprocess.DEVNULL, check=True)
    report['official_metadata_preserved'] = True
    report['metadata'] = after_metadata
    report['native_election_rule'] = 'Observed SM90 PT-input form copied from M; minimum first-guard issue age13'
    report['qualification'] = 'File transformation and official metadata/decode only; verify loaded A, numerics, records and matched timing separately'
    output.write_bytes(candidate)
    output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def infer_phase_and_name(entry: Mapping[str, object]) -> tuple[str, str]:
    """Infer (name, phase) from explicit site fields or an existing AIKET meaning string."""
    explicit_phase = entry.get('phase')
    explicit_name = entry.get('name')
    if isinstance(explicit_phase, str) and isinstance(explicit_name, str):
        return explicit_name, explicit_phase
    head = str(entry.get('meaning', '')).split(';', 1)[0].strip()
    lower = head.lower()
    for suffix, phase in (
        (' named start', 'start'),
        (' named end', 'end'),
        (' start', 'start'),
        (' end', 'end'),
        (' push', 'push'),
        (' pop', 'pop'),
    ):
        if lower.endswith(suffix):
            return head[:-len(suffix)].strip(), phase
    return (str(explicit_name) if isinstance(explicit_name, str) else head), (
        str(explicit_phase) if isinstance(explicit_phase, str) else 'mark'
    )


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
) -> dict[str, object]:
    """Splice standalone SM-clock + guarded globaltimer-anchor recorder directly into U."""
    from .standalone import StandaloneSite, splice_standalone_sm_clock

    plan = json.loads(sites.read_text())
    kernel = str(plan['kernel'])
    plan_native = plan.get('native_effects', False)
    if type(plan_native) is not bool:
        raise ValueError('native_effects must be a boolean')
    auto_fallback = native_effects is None and not plan_native
    use_native_effects = plan_native if native_effects is None else native_effects
    tma_bytes_by_pc: dict[int, int] = {}
    byte_overrides = plan.get('tma_bytes_by_pc', {})
    if not isinstance(byte_overrides, dict):
        raise ValueError('tma_bytes_by_pc must be an object mapping original PCs to byte counts')
    else:
        for pc_text, byte_count in byte_overrides.items():
            pc = int(pc_text, 16 if pc_text.lower().startswith('0x') else 10)
            if pc in tma_bytes_by_pc or type(byte_count) is not int or byte_count < 0:
                raise ValueError(f'Invalid or duplicate TMA byte override at {pc_text}: {byte_count!r}')
            else:
                tma_bytes_by_pc[pc] = byte_count
    standalone_sites: list[StandaloneSite] = []
    for entry in plan['sites']:
        name, phase = infer_phase_and_name(entry)
        raw_addend = entry.get('payload_addend')
        standalone_sites.append(StandaloneSite(
            original_pc=int(entry['original_pc']),
            meaning=str(entry['meaning']),
            name=name,
            phase=phase,
            payload_register=entry.get('payload_register'),
            payload_ur=entry.get('payload_ur'),
            payload_addend=int(raw_addend) if raw_addend is not None else 0,
            preserve_predicate=entry.get('preserve_predicate'),
        ))
    original_bytes = original.read_bytes()
    original_image = Cubin.parse(original_bytes, kernel)
    disassembler = shutil.which('nvdisasm')
    if disassembler is None:
        raise FileNotFoundError('nvdisasm must be available on PATH')

    def _run_splice(native_mode: bool) -> tuple[bytes, dict[str, object]]:
        if native_mode:
            proc = subprocess.run(
                [
                    disassembler,
                    '--print-life-ranges',
                    '--cuda-function-index',
                    str(original_image.symbol_index),
                    str(original.resolve()),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode != 0 and 'Invalid register count' in proc.stderr:
                listing = subprocess.run(
                    [disassembler, '--print-life-ranges', str(original.resolve())],
                    stdout=subprocess.PIPE,
                    text=True,
                    check=True,
                ).stdout
            elif proc.returncode != 0:
                raise subprocess.CalledProcessError(
                    proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr
                )
            else:
                listing = proc.stdout
        else:
            listing = subprocess.run(
                [disassembler, '--print-line-info-inline', str(original.resolve())],
                stdout=subprocess.PIPE,
                text=True,
                check=True,
            ).stdout
        return splice_standalone_sm_clock(
            original_image,
            listing,
            standalone_sites,
            tma_bytes_by_pc=tma_bytes_by_pc,
            capacity=capacity,
            extra_registers=extra_registers,
            native_effects=native_mode,
            role_facts=plan.get('role_facts'),
            overflow_mode=overflow_mode,
            pack_entry_warpid=pack_entry_warpid,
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
    output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
