"""SM90 instruction binding rules and kernel compilation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
import re

from ...flow import control_flow
from ...isa import Control, Instruction
from ...isa.sm90 import copy_wait_groups
from ..machine import DEFAULT_SM90_SPEC, MachineSpec, SyncScope
from .pc import (ArchWorkModel, AsyncKind, CompiledKernel, DecodedEffect, InstructionEffect, InstructionRule,
                 PcOp, Rule, SyncAction, TransferDecoder)
from .sm90_tma import TMA_FAMILIES, TmaKernelAnalysis

HGMMA_BF16_RE = re.compile(r'^HGMMA\.64x([0-9]+)x16\b')
HGMMA_TF32_RE = re.compile(r'^HGMMA\.64x([0-9]+)x8\b')
QGMMA_SHAPE_RE = re.compile(r'^QGMMA\.64x([0-9]+)x32\b')
QMMA_SHAPE_RE = re.compile(r'^QMMA\.16832\b')
DEPBAR_WAIT_RE = re.compile(r'WARPGROUP\.DEPBAR\.LE\s+gsb0,\s*(0x[0-9a-fA-F]+|[0-9]+)')


def width_bytes_per_thread(opcode: str) -> int:
    tokens = set(opcode.split('.'))
    if '128' in tokens:
        return 16
    elif '64' in tokens:
        return 8
    elif tokens & {'16', 'U16', 'S16'}:
        return 2
    elif tokens & {'8', 'U8', 'S8'}:
        return 1
    else:
        return 4


def matrix_ldst_bytes_per_warp(opcode: str) -> int:
    # Each LDSM/STSM 8x8 16-bit matrix transfers 64 * 2 = 128 bytes per warp.
    tokens = opcode.split('.')
    if tokens[-1] == '4':
        return 512
    elif tokens[-1] == '2':
        return 256
    else:
        return 128


def is_disabled_wgmma_commit(instruction: Instruction) -> bool:
    return instruction.opcode == 'HGMMA.64x8x16.F16' and '!UPT' in instruction.text and 'gdesc[URZ]' in instruction.text


def mma_effect(instruction: Instruction, spec: MachineSpec) -> InstructionEffect:
    opcode = instruction.opcode
    family = opcode.partition('.')[0]
    if family == 'HGMMA':
        if is_disabled_wgmma_commit(instruction):
            return InstructionEffect(None, 0.0, 1.0, 1, (), False, None, 'HGMMA.COMMIT_ONLY')
        else:
            bf16_match = HGMMA_BF16_RE.match(opcode)
            tf32_match = HGMMA_TF32_RE.match(opcode)
            lat = spec.units['tensor_core'].latency_cycles
            if bf16_match is not None:
                n_dim = int(bf16_match.group(1))
                flops = float(2 * 64 * n_dim * 16)
                return InstructionEffect('tensor_core', flops, lat, 4, (), False, 'wgmma', f'HGMMA.64x{n_dim}x16',
                                         latency_source='unit:tensor_core')
            elif tf32_match is not None:
                # SM90 TF32 Tensor Core peak is 0.5x BF16 -> 2x BF16-equivalent FLOPs per TF32 FLOP.
                n_dim = int(tf32_match.group(1))
                bf16_equiv_flops = float(2 * 64 * n_dim * 8 * 2)
                return InstructionEffect(
                    'tensor_core', bf16_equiv_flops, lat, 4, (), False, 'wgmma', f'HGMMA.64x{n_dim}x8',
                    latency_source='unit:tensor_core',
                )
            else:
                return InstructionEffect(None, 0.0, 1.0, 1, (), False, 'wgmma', None, unmodeled_opcode=opcode,
                                         latency_source='unmodeled')
    elif family == 'QGMMA':
        match = QGMMA_SHAPE_RE.match(opcode)
        if match is None:
            return InstructionEffect(None, 0.0, 1.0, 1, (), False, 'wgmma', None, unmodeled_opcode=opcode,
                                     latency_source='unmodeled')
        else:
            n_dim = int(match.group(1))
            # SM90 FP8 tensor rate is 2x BF16; normalize to BF16-equivalent FLOPs.
            bf16_equiv_flops = float(64 * n_dim * 32)
            lat = spec.units['tensor_core'].latency_cycles
            return InstructionEffect('tensor_core', bf16_equiv_flops, lat, 4, (), False, 'wgmma', f'QGMMA.64x{n_dim}x32',
                                     latency_source='unit:tensor_core')
    else:  # QMMA
        if QMMA_SHAPE_RE.match(opcode) is None:
            return InstructionEffect(None, 0.0, 1.0, 1, (), False, None, None, unmodeled_opcode=opcode,
                                     latency_source='unmodeled')
        else:
            bf16_equiv_flops = float(16 * 8 * 32)
            return InstructionEffect('tensor_core', bf16_equiv_flops, 24.0, 1, (), False, None, 'QMMA.16832')


def decode_mma(row: Instruction, spec: MachineSpec) -> DecodedEffect:
    effect = mma_effect(row, spec)
    if effect.summary_key == 'HGMMA.COMMIT_ONLY' or (effect.async_kind == 'wgmma' and re.search(r',\s*gsb0(?:,|$)', row.text)):
        return effect, (SyncAction('commit', 'warpgroup'),)
    else:
        return effect, ()


def decode_packed_fma(row: Instruction, spec: MachineSpec) -> DecodedEffect:
    family, *modifiers = row.opcode.split('.')
    if 'MMA' in modifiers:
        # Other MMA modifiers have no measured service weight.
        return InstructionEffect(None, 0.0, spec.units['vec.fma'].latency_cycles, 1, (), False, None,
                                 row.opcode, unbilled_data=True, latency_source='unit:vec.fma'), ()
    else:
        # Preserve the previous single issue for unqualified spellings.
        work = 2.0 if all(token in {'BF16_V2', 'FTZ', 'RELU', 'SAT', 'F32'} for token in modifiers) else 1.0
        return InstructionEffect('vec.fma', work, spec.units['vec.fma'].latency_cycles, 1, (), False, None, family,
                                 latency_source='unit:vec.fma'), ()


def decode_imad(row: Instruction, spec: MachineSpec) -> DecodedEffect:
    work = 2.0 if 'WIDE' in row.opcode.split('.')[1:] else 1.0
    return InstructionEffect('vec.fma', work, spec.units['vec.alu'].latency_cycles, 1, (), False, None, 'IMAD',
                             latency_source='unit:vec.alu'), ()


def decode_mufu(row: Instruction, spec: MachineSpec) -> DecodedEffect:
    key = '.'.join(row.opcode.split('.')[:2])
    return InstructionEffect('sfu', 1.0, spec.units['sfu'].latency_cycles, 1, (), False, None, key,
                             latency_source='unit:sfu'), ()


def shared_memory_transfers(opcode: str) -> tuple[tuple[str, int], ...]:
    if opcode.partition('.')[0] in ('LDSM', 'STSM'):
        count = matrix_ldst_bytes_per_warp(opcode)
    else:
        count = 32 * width_bytes_per_thread(opcode)
    return (('smem', count),)


def global_memory_transfers(opcode: str) -> tuple[tuple[str, int], ...]:
    count = 32 * width_bytes_per_thread(opcode)
    if opcode.partition('.')[0] == 'LDGSTS':
        return (('l2', count), ('smem', count))
    else:
        return (('l2', count),)


def decode_warpgroup(row: Instruction, spec: MachineSpec) -> DecodedEffect:
    opcode = row.opcode
    subop = opcode.split('.')[1:2]
    wait = subop == ['DEPBAR']
    if opcode.startswith('WARPGROUP.DEPBAR.LE'):
        match = DEPBAR_WAIT_RE.search(row.text)
        actions = (SyncAction('wait_group', 'warpgroup', int(match[1], 0) if match else None),)
    elif subop == ['ARRIVE']:
        actions = (SyncAction('arrive', 'warpgroup'),)
    else:
        actions = ()
    return InstructionEffect(None, 0.0, 1.0, 1, (), wait, None, opcode if wait else None), actions


def decode_barrier(row: Instruction, spec: MachineSpec) -> DecodedEffect:
    opcode = row.opcode
    family, _, modifiers = opcode.partition('.')
    tokens = modifiers.split('.')
    scope: SyncScope | None
    if family == 'DEPBAR':
        keep = copy_wait_groups(row.text.partition(opcode)[2]) if opcode == 'DEPBAR.LE' else None
        actions = (SyncAction('wait_group', 'warp', keep),) if keep is not None else (SyncAction('wait', 'warp'),)
    elif family in ('MEMBAR', 'FENCE'):
        scopes: dict[str, SyncScope] = {'CTA': 'cta', 'SM': 'sm', 'CLUSTER': 'cluster', 'GPU': 'device'}
        scope = next((scopes[token] for token in tokens if token in scopes), None)
        actions = (SyncAction('fence', scope),)
    elif family == 'BAR' and tokens[0] in ('ARV', 'SYNC'):
        actions = (SyncAction('arrive' if tokens[0] == 'ARV' else 'wait', 'cta'),)
    elif family == 'SYNCS' and tokens[0] == 'ARRIVE':
        actions = (SyncAction('arrive', None),)
    elif family == 'SYNCS' and tokens[0] == 'PHASECHK':
        # A TRYWAIT checks the barrier; a blocking retry is established by the span CFG.
        actions = () if 'TRYWAIT' in tokens else (SyncAction('wait', None),)
    else:
        actions = ()
    if opcode in ('MEMBAR.ALL.CTA', 'MEMBAR.SC.CTA', 'FENCE.VIEW.ASYNC.S'):
        return InstructionEffect('lsu', 1.0, 1.0, 1, (), True, None, family), actions
    else:
        return InstructionEffect(None, 0.0, 1.0, 1, (), True, None, family), actions


def sm90_work_model() -> ArchWorkModel:
    families: dict[str, Rule] = {
        **dict.fromkeys(('HFMA2', 'HADD2', 'HMUL2'), decode_packed_fma),
        'IMAD': decode_imad, 'MUFU': decode_mufu, 'WARPGROUP': decode_warpgroup,
        **dict.fromkeys(('HGMMA', 'QGMMA', 'QMMA'), decode_mma),
        **dict.fromkeys(('BAR', 'SYNCS', 'MEMBAR', 'FENCE', 'DEPBAR'), decode_barrier),
    }

    def bind(names: str, unit: str | None, latency: str | float, *, summarize: bool = True,
             unbilled: bool = False, sync: bool = False, async_kind: AsyncKind | None = None,
             actions: tuple[SyncAction, ...] = (), transfers: TransferDecoder | None = None) -> None:
        for name in names.split():
            if name in families:
                raise ValueError(f'Duplicate SM90 family rule for {name}')
            else:
                families[name] = InstructionRule(unit, 1.0 if unit else 0.0, latency, name if summarize else None,
                                                 is_sync=sync, async_kind=async_kind, unbilled_data=unbilled,
                                                 sync_actions=actions, transfer_decoder=transfers)

    # vec.fma work counts combined heavy/lite warp-instruction equivalents.
    bind('FFMA FADD FMUL', 'vec.fma', 'vec.fma')
    bind('VIADD IDP', 'vec.fma', 'vec.alu')
    # H100 verified F2FP packing and I2FP conversion on ALU. Latencies remain proxies.
    bind('F2FP I2FP', 'vec.alu', 'vec.fma')
    bind('FMNMX FSEL FSETP HSETP2 IADD IADD3 LEA LOP3 SHF PRMT SEL ISETP PLOP3 MOV RPCMOV VOTE REDUX '
         'MATCH BREV FLO BFE BFI SGXT VIADDMNMX VIMNMX IABS P2R R2P CS2R', 'vec.alu', 'vec.alu')
    bind('F2I POPC', 'sfu', 'vec.alu')
    bind('SHFL S2R', 'lsu', 'vec.alu')
    bind('LDS STS LDSM STSM ATOMS STAS', 'lsu', 'smem', transfers=shared_memory_transfers)
    bind('LDG STG LD ST LDL STL ATOM ATOMG RED REDG', 'lsu', 'l2', transfers=global_memory_transfers)
    bind('LDGSTS', 'lsu', 'l2', transfers=global_memory_transfers, async_kind='mem')
    bind('UIADD3 UIMAD ULEA ULOP3 USHF UPRMT USEL UISETP UPLOP3 UFSEL UFSETP UFMUL UFLO UPOPC UBREV '
         'USGXT UVIMNMX', 'scalar.udp', 'scalar.udp', summarize=False)
    bind('UMOV', None, 'scalar.udp', unbilled=True)
    bind('QSPC LDC LDCU R2UR DADD DMUL DFMA DSETP F2F I2F UF2I F2IP UI2F UI2FP ULDC S2UR CS2UR ELECT VOTEU '
         'REDUXU UP2UR UR2P UGETNEXTWORKID', None, 'vec.alu', unbilled=True)
    bind('BRA BREAK BRX BSSY CALL RET EXIT PREEXIT NOP YIELD PMTRIG ENDCOLLECTIVE NANOSLEEP BPT USETMAXREG '
         'CCTL UTMACCTL UTMACMDFLUSH UTMAPF ARRIVES ERRBAR CGAERRBAR', None, 1.0)
    bind(' '.join(sorted(TMA_FAMILIES)), 'tma', 'tma', async_kind='mem')
    bind('UCGABAR_ARV', None, 1.0, sync=True, actions=(SyncAction('arrive', 'cluster'),))
    bind('UCGABAR_WAIT', None, 1.0, sync=True, actions=(SyncAction('wait', 'cluster'),))
    bind('LDGDEPBAR', 'lsu', 1.0, sync=True, actions=(SyncAction('commit', 'warp'),))
    bind('BSYNC WARPSYNC', None, 1.0, sync=True, actions=(SyncAction('wait', 'warp'),))
    bind('ACQBULK', None, 1.0, sync=True)
    exact = {'MEMBAR.ALL.CLUSTER': InstructionRule(None, 0.0, 1.0, 'MEMBAR.ALL.CLUSTER', is_sync=True,
                                                   sync_actions=(SyncAction('fence', 'cluster'),))}
    # Reference BF16-equivalent service work measured on H100, independent of SKU calibration.
    for shape, work in (('HMMA.16816', 6144.0), ('HMMA.1688', 4096.0)):
        for dtype in ('F32.BF16', 'F32', 'F16'):
            exact[f'{shape}.{dtype}'] = InstructionRule('tensor_core', work, 24.0, shape)
    exact['HMMA.1688.F32.TF32'] = InstructionRule('tensor_core', 6144.0, 24.0, 'HMMA.1688')
    exact['IMMA.16832.S8.S8'] = InstructionRule('tensor_core', 6144.0, 24.0, 'IMMA.16832')
    for opcode in ('HFMA2.MMA', 'HFMA2.MMA.BF16_V2'):
        exact[opcode] = InstructionRule('tensor_core', 2048.0, 'vec.fma', opcode)
    return ArchWorkModel(exact, families)


SM90_WORK_MODEL = sm90_work_model()


def classify_sm90_instruction(instruction: Instruction, spec: MachineSpec) -> InstructionEffect:
    effect, _ = SM90_WORK_MODEL.decode(instruction, spec)
    return effect


def compile_sm90(kernel: str, instructions: Sequence[Instruction], spec: MachineSpec = DEFAULT_SM90_SPEC, *,
                 successors: Mapping[int, Set[int]] | None = None, tma_bytes_by_pc: Mapping[int, int] | None = None,
                 tma_tile_bytes: int = 0, tma_analysis: TmaKernelAnalysis | None = None) -> CompiledKernel:
    """Resolve the calibration, control word, sync and TMA facts once per original PC."""
    if spec.arch != 90:
        raise ValueError(f'SM90 compilation requires an SM90 spec, got sm_{spec.arch}')
    elif tma_analysis is not None and (tma_bytes_by_pc or tma_tile_bytes):
        raise ValueError('Supply byte overrides when building the shared TMA analysis')
    else:
        cfg = successors
    if cfg is None and tma_analysis is not None and tma_analysis.successors:
        cfg = tma_analysis.successors
    elif cfg is None:
        cfg = control_flow(instructions) if instructions else {}
    else:
        pass
    if tma_analysis is None:
        tma_analysis = TmaKernelAnalysis.build(instructions, tma_bytes_by_pc, tma_tile_bytes=tma_tile_bytes, successors=cfg)
    else:
        pass
    by_pc: dict[int, PcOp] = {}
    for row in instructions:
        effect, actions = SM90_WORK_MODEL.decode(row, spec)
        # H100 probe4: this disabled instruction still issues once to LSU, with no architectural effect.
        disabled_lsu = (row.predicate == '!PT' and row.opcode == 'LDS'
                        and re.fullmatch(r'@!PT\s+LDS\s+RZ,\s*\[RZ\]', row.text.strip(' ;')) is not None)
        by_pc[row.pc] = PcOp(row, Control.from_word(row.word), effect, actions, tma_analysis.ops.get(row.pc),
                             disabled_issue_unit='lsu' if disabled_lsu else None)
    summary = tma_analysis.read_summary
    return CompiledKernel(
        kernel=kernel, spec=spec, by_pc=by_pc, successors={pc: frozenset(edges) for pc, edges in cfg.items()},
        budget_pcs=tuple(summary['budget_pcs']), multicast_masks=tuple(summary['multicast_masks']),
        unicast=summary['unicast'], unresolved_multicast=summary['unresolved_multicast'],
        cluster_opcodes=summary['cluster_opcodes'],
    )


def profile_kernel(instructions: Sequence[Instruction], spec: MachineSpec | None, compiled: CompiledKernel | None,
                   tma_analysis: TmaKernelAnalysis | None, tma_bytes_by_pc: Mapping[int, int] | None = None,
                   *, tma_tile_bytes: int = 0, successors: Mapping[int, Set[int]] | None = None,
                   transitions: bool = False) -> CompiledKernel:
    """Adapt standalone profiling calls, including lexical slices without a complete CFG."""
    if compiled is not None:
        if tma_analysis is not None or tma_bytes_by_pc or tma_tile_bytes or successors is not None:
            raise ValueError('Supply CFG and TMA facts at kernel compilation')
        elif spec is not None and spec != compiled.spec:
            raise ValueError('Compiled kernel belongs to a different machine specification')
        else:
            return compiled
    elif tma_analysis is not None and (tma_bytes_by_pc or tma_tile_bytes):
        raise ValueError('Supply byte overrides when building the shared TMA analysis')
    else:
        machine = DEFAULT_SM90_SPEC if spec is None else spec
    if transitions:
        # The legacy transition API selects its graph independently of supplied TMA facts.
        cfg = control_flow(instructions) if instructions and successors is None else successors
        return compile_sm90('', instructions, machine, successors=cfg, tma_analysis=tma_analysis)
    else:
        # Legacy span inputs can contain an unresolved branch outside the relevant TMA region.
        analysis = tma_analysis if tma_analysis is not None else TmaKernelAnalysis.build(
            instructions, tma_bytes_by_pc, tma_tile_bytes=tma_tile_bytes)
        cfg = analysis.successors
        if not cfg and instructions and tma_analysis is None:
            # Standalone callers may supply just a straight-line slice or omit branch targets.
            pcs = {row.pc for row in instructions}
            if all(row.flow in ('fallthrough', 'exit') or
                   (row.flow == 'branch' and (row.target in pcs or bool(row.indirect_targets))
                    and pcs.issuperset(row.indirect_targets)) for row in instructions):
                cfg = control_flow(instructions)
            else:
                pass
        else:
            pass
        return compile_sm90('', instructions, machine, successors=cfg, tma_analysis=analysis)
