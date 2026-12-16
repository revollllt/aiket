"""SM90 ordinary scoreboard and asynchronous tensor operand holds.

Inputs are complete Instruction effects from decode_register_instruction. This
projection covers the six ordinary read/write slots, including register tuples,
instruction predicates, addresses and descriptors. Separate tensor projections
retain pending operands and protect future accesses after the original fence.
TMA memory completion, memory aliasing and fixed-latency instruction ages remain
outside these projections. Callers must retain isolated trace memory, derived
register budgets and qualified fixed-latency boundary padding.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
import re

from .isa import Control, Instruction, UnsupportedStaticDecodeError
from .isa.sm90 import COPY_OPCODES, DISABLED_GUARDS
from .flow import ScoreboardHolds, control_flow, scoreboard_holds


@dataclass(frozen=True)
class TensorHolds:
    """May-held operands in the open group and all committed groups.

    Partial waits retain all committed operands. A zero wait releases only
    committed groups; neither ordinary scoreboards nor ARRIVE release them.
    """

    open: frozenset[str] = frozenset()
    committed: frozenset[str] = frozenset()


def pending_tensor_holds(
    instructions: Sequence[Instruction],
    *,
    successors: Mapping[int, Set[int]] | None = None,
) -> dict[int, TensorHolds]:
    """Propagate native SM90 WGMMA lifetimes over reachable control flow.

    The decoder supplies full operand tuples. A trailing gsb0 commits the
    current group, including that MMA. Joins retain may-pending operands;
    predicated commits/waits also retain their skipped-path state. This is a
    conservative full-completion model, not an age model for partial waits.
    """
    cfg = control_flow(instructions) if successors is None else successors
    by_pc = {instruction.pc: instruction for instruction in instructions}
    pending = {pc: TensorHolds() for pc in cfg}
    queue = deque([instructions[0].pc])
    queued = {instructions[0].pc}
    visited: set[int] = set()
    while queue:
        pc = queue.popleft()
        queued.remove(pc)
        instruction = by_pc[pc]
        state = pending[pc]
        open_operands, committed = state.open, state.committed
        if instruction.predicate in DISABLED_GUARDS:
            pass
        elif instruction.opcode.split('.')[0] in {'HGMMA', 'QGMMA'}:
            operands = instruction.reads | instruction.writes
            if re.search(r', gsb0(?:,|$)', instruction.text):
                committed |= open_operands | operands
                open_operands = open_operands if instruction.predicate is not None else frozenset()
            else:
                open_operands |= operands
        elif instruction.opcode == 'WARPGROUP.DEPBAR.LE':
            wait = re.fullmatch(r'(?:@\S+\s+)?WARPGROUP\.DEPBAR\.LE gsb0, (0x[0-9a-f]+|[0-9]+)', instruction.text)
            if wait is None or not 0 <= int(wait.group(1), 0) <= 7:
                raise ValueError(f'Unqualified tensor completion at {pc:#x}: {instruction.text}')
            if int(wait.group(1), 0) == 0 and instruction.predicate is None:
                committed = frozenset()
            else:
                pass
        else:
            pass
        visited.add(pc)
        for target in cfg[pc]:
            merged = TensorHolds(pending[target].open | open_operands,
                                 pending[target].committed | committed)
            if target not in visited or merged != pending[target]:
                pending[target] = merged
                if target not in queued:
                    queue.append(target)
                    queued.add(target)
                else:
                    pass
            else:
                pass
    return pending


def tensor_fence_uses(
    instructions: Sequence[Instruction],
    *,
    successors: Mapping[int, Set[int]] | None = None,
) -> dict[int, frozenset[str]]:
    """GPRs a future MMA accesses before an original unguarded register fence.

    An initializing MMA still writes its accumulator tuple. Ordinary liveness
    may consider those registers dead, but a probe access after WARPGROUP.ARRIVE
    would require another fence before the MMA. Preserve the original fences
    by excluding these tuples instead. Partial and complete tensor waits do
    not establish this ordering; guarded fences retain the skipped path.
    """
    cfg = control_flow(instructions) if successors is None else successors
    future = {instruction.pc: frozenset() for instruction in instructions}
    changed = True
    while changed:
        changed = False
        for instruction in reversed(instructions):
            incoming = frozenset().union(*(future[pc] for pc in cfg[instruction.pc]))
            if instruction.predicate in DISABLED_GUARDS:
                pass
            elif instruction.opcode == 'WARPGROUP.ARRIVE' and instruction.predicate is None:
                incoming = frozenset()
            elif instruction.opcode.split('.')[0] in {'HGMMA', 'QGMMA'}:
                incoming |= frozenset(register for register in instruction.reads | instruction.writes
                                      if register.startswith('R'))
            else:
                pass
            changed |= incoming != future[instruction.pc]
            future[instruction.pc] = incoming
    return future


def pending_register_holds(
    instructions: Sequence[Instruction],
    *,
    successors: Mapping[int, Set[int]] | None = None,
) -> dict[int, ScoreboardHolds]:
    """Return may-pending register reads/writes immediately before each PC.

    Joins union paths, including loop backedges. Only unguarded control-field
    waits release holds; DEPBAR/BAR effects are conservatively not inferred.
    A new producer using an occupied slot retains earlier holds;
    a logical register redefinition does not prove hardware completion either.
    Tensor operands outside these slots need the separate tensor projections.
    A future async form needs its own projection qualification.
    """
    ordinary = {
        'S2R', 'S2UR', 'CS2R', 'CS2UR', 'MOV', 'UMOV', 'RPCMOV', 'SEL', 'USEL', 'FSEL', 'UFSEL',
        'PRMT', 'UPRMT', 'SHF', 'USHF', 'VIADD', 'VIADDMNMX', 'VIMNMX', 'UVIMNMX',
        'FFMA', 'HFMA2', 'HADD2', 'HMUL2', 'FMUL', 'UFMUL', 'FADD', 'FMNMX',
        'F2F', 'F2FP', 'F2I', 'UF2I', 'F2IP', 'I2F', 'UI2F', 'I2FP', 'UI2FP', 'IABS', 'MUFU', 'P2R', 'R2P',
        'HMMA', 'QMMA', 'DADD', 'DMUL', 'DFMA', 'DSETP', 'HSETP2', 'FLO', 'UFLO', 'POPC', 'UPOPC',
        'BREV', 'UBREV', 'BFE', 'BFI', 'BPT', 'SGXT', 'USGXT', 'UP2UR', 'UR2P', 'VOTE',
        'IADD', 'IADD3', 'UIADD3', 'IDP', 'IMAD', 'UIMAD', 'LEA', 'ULEA', 'LOP3', 'ULOP3',
        'QSPC', 'R2UR', 'ELECT', 'SHFL', 'REDUX', 'REDUXU', 'MATCH', 'UGETNEXTWORKID',
        'LD', 'LDC', 'LDCU', 'ULDC', 'LDG', 'LDL', 'LDS', 'LDSM', 'ST', 'STG', 'STL',
        'STS', 'STSM', 'ATOM', 'ATOMG', 'ATOMS', 'RED', 'REDG',
        'ISETP', 'UISETP', 'FSETP', 'UFSETP', 'PLOP3', 'UPLOP3', 'VOTEU', 'BRA', 'BREAK', 'BRX',
        'BSSY', 'BSYNC', 'EXIT', 'WARPSYNC', 'PREEXIT', 'NOP', 'YIELD', 'PMTRIG',
        'ENDCOLLECTIVE', 'BAR', 'ERRBAR', 'CGAERRBAR', 'DEPBAR', 'NANOSLEEP',
    }
    asynchronous = {
        'LD.E.STRONG.SM', 'LD.E.STRONG.GPU', 'LD.E',
        'LDGDEPBAR',
        *COPY_OPCODES,
        'WARPGROUP.ARRIVE', 'WARPGROUP.DEPBAR.LE', 'FENCE.VIEW.ASYNC.S',
        'MEMBAR.ALL.CTA', 'MEMBAR.ALL.CLUSTER', 'MEMBAR.ALL.GPU', 'MEMBAR.ALL.SYS',
        'SYNCS.PHASECHK.TRANS64', 'SYNCS.PHASECHK.TRANS64.TRYWAIT', 'SYNCS.CCTL.IV',
        'SYNCS.EXCH.64', 'SYNCS.ARRIVE.TRANS64', 'SYNCS.ARRIVE.TRANS64.A1T0', 'SYNCS.ARRIVE.TRANS64.ART0',
        'SYNCS.ARRIVE.TRANS64.RED', 'SYNCS.ARRIVE.TRANS64.RED.A1T0', 'SYNCS.ARRIVE.TRANS64.RED.A0TR',
        'ARRIVES.LDGSTSBAR.64.ARVCNT',
        'STAS.128', 'UTMASTG.5D',
        'UCGABAR_ARV', 'UCGABAR_WAIT', 'CCTL.IVALL',
        'UTMALDG.2D', 'UTMALDG.2D.MULTICAST', 'UTMASTG.2D',
        'UTMALDG.3D', 'UTMALDG.3D.MULTICAST', 'UTMASTG.3D',
        'UTMALDG.4D', 'UTMALDG.4D.MULTICAST', 'UTMASTG.4D',
        'UTMALDG.5D', 'UTMALDG.5D.MULTICAST',
        'UTMAREDG.2D.ADD', 'UTMAREDG.4D.ADD', 'UTMAREDG.5D.ADD',
        'UBLKCP.G.S', 'UBLKCP.S.G', 'UBLKRED.G.S.ADD.F32.RN', 'UTMACCTL.PF', 'UTMACMDFLUSH',
        'UTMAPF.L2.2D', 'UTMAPF.L2.3D', 'UTMAPF.L2.4D', 'UTMAPF.L2.5D',
        'ACQBULK', 'USETMAXREG.TRY_ALLOC.CTAPOOL', 'USETMAXREG.DEALLOC.CTAPOOL',
        'CALL.REL.NOINC', 'RET.REL.NODEC',
    }
    for instruction in instructions:
        if instruction.predicate in DISABLED_GUARDS:
            continue
        opcode = instruction.opcode.split('.')[0]
        # Tensor shapes and operand tuples are validated by the register decoder.
        # Their asynchronous lifetimes belong to the separate tensor projection.
        if opcode not in ordinary and opcode not in {'HGMMA', 'QGMMA'} and instruction.opcode not in asynchronous:
            raise UnsupportedStaticDecodeError(f'Unqualified scoreboard projection at {instruction.pc:#x}: {instruction.opcode}')
        control = Control.from_word(instruction.word)
        if opcode in {'HGMMA', 'QGMMA'} and (control.read_barrier < 6 or control.write_barrier < 6):
            raise ValueError('Tensor operands in ordinary scoreboard slots need separate qualification')
        else:
            continue
    return scoreboard_holds(instructions, successors=successors)
