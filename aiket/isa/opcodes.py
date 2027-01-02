"""Shared SASS families and the combined SM90/SM120 views used by analysis.

The target modules own forms specific to one machine description. A family
in this catalog can have several encodings and different operands per target.
"""

from __future__ import annotations

from . import sm90, sm100, sm120

ARITHMETIC = {
    'FADD', 'FFMA', 'FMUL', 'FMNMX', 'FMNMX3', 'FADD2', 'FMUL2', 'FFMA2',
    'QADD4', 'QMUL4', 'QFMA4', 'HADD2', 'HFMA2', 'HMUL2', 'IADD', 'IADD3', 'IMAD',
}

# ---------------------------------------------------------------------------
# 13-bit control/relocation opcodes: bit 91 || bits 11..0
# ---------------------------------------------------------------------------

BSSY_OPCODE = 0x945
BRX_OPCODE = 0x949
CALL_REL_OPCODE = 0x944
RET_REL_OPCODE = 0x950
MOV_IMM32_OPCODE = 0x802
BRA_OPCODE = 0x947
BRA_UNIFORM_PRED_OPCODE = 0x1547

DIRECT_BRANCH_OPCODES = frozenset({
    BRA_OPCODE,
    0x1947,                   # BRA.U (uniform)
    BRA_UNIFORM_PRED_OPCODE,  # BRA.U UPq (uniform predicate)
    0x348,                    # WARPSYNC.COLLECTIVE (register mask)
    0x948,                    # WARPSYNC.COLLECTIVE (immediate/ALL mask)
})
DIRECT_CONTROL_OPCODES = DIRECT_BRANCH_OPCODES | frozenset({BSSY_OPCODE})


def opcode13(word: int) -> int:
    """Extract the 13-bit SM90/SM120 opcode from bit 91 and bits 11..0."""
    primary = word & 0xFFF             # [11:0] Primary opcode.
    extension = (word >> 91) & 1       # [91]   High opcode bit for qualified control/relocation forms.
    return (extension << 12) | primary


# ---------------------------------------------------------------------------
# Atomic instruction-family buckets (disjoint semantic groups)
# ---------------------------------------------------------------------------

# Plain destination-first scalar forms shared by predicate and register decoding.
SCALAR_FAMILIES = frozenset({
    'S2R', 'S2UR', 'MOV', 'UMOV', 'SEL', 'USEL', 'FSEL', 'PRMT', 'UPRMT', 'SHF', 'USHF',
    'IADD', 'VIADD', 'VIMNMX', 'FFMA', 'HFMA2', 'FMUL', 'FADD', 'FMNMX',
    'F2FP', 'F2I', 'I2F', 'I2FP', 'IABS', 'MUFU', 'FLO', 'UFLO', 'POPC', 'UPOPC', 'BREV', 'UBREV',
}) | sm90.SCALAR_FAMILIES | sm100.SCALAR_FAMILIES | sm120.SCALAR_FAMILIES

# A value result can be preceded or followed by carry/predicate outputs.
CARRY_FAMILIES = frozenset({'IADD3', 'UIADD3', 'IMAD', 'UIMAD', 'LEA', 'ULEA', 'LOP3', 'ULOP3'})
PREDICATE_PAIR_FAMILIES = frozenset({'ISETP', 'UISETP', 'FSETP', 'UFSETP', 'PLOP3'})

# The native life reader also covers forms without a static operand model.
ORDINARY_COMPUTE_FAMILIES = (
    SCALAR_FAMILIES | sm90.COMPUTE_FAMILIES | sm100.COMPUTE_FAMILIES | sm120.COMPUTE_FAMILIES | {
        'CS2R', 'RPCMOV', 'FLO', 'UFLO', 'POPC', 'UPOPC', 'BMSK', 'UBMSK', 'BREV', 'UBREV',
        'BFE', 'BFI', 'BPT', 'SGXT', 'USGXT', 'CLMAD', 'QSPC', 'R2UR',
        *CARRY_FAMILIES, 'IDP', 'IDP4A', 'IMNMX',
        'HADD2', 'HMUL2', 'HMNMX2', 'FRND', 'FSWZADD', 'DADD', 'DMUL', 'DFMA',
        'F2F', 'UF2FP', 'F2IP', 'I2I', 'I2IP',
        *PREDICATE_PAIR_FAMILIES, 'DSETP', 'HSETP2', 'FSET', 'HSET2',
        'PSETP', 'UPSETP', 'UPLOP3', 'VOTE', 'VOTEU', 'ELECT', 'SHFL',
        'REDUX', 'REDUXU', 'MATCH',
    }
)

# Implicit predicate-bank transfers (PR / UPR) that nvdisasm life tables may omit.
PREDICATE_BANK_FAMILIES = frozenset({'P2R', 'R2P', 'UP2UR', 'UR2P', 'UR2UP'})

# Synchronous warp-level Tensor Core MMA (coupled math, no gsb0 async hold).
SYNC_TENSOR_FAMILIES = sm120.SYNC_TENSOR_FAMILIES | {'HMMA'}

# Asynchronous SM90 warpgroup Tensor Core MMA (gsb0 tensor-hold projection).
ASYNC_TENSOR_FAMILIES = sm90.WGMMA_FAMILIES

# Asynchronous SM100 5th-gen Tensor Core UMMA (tcgen05.mma: DECOUPLED RD_SCBD, TMEM output).
SM100_UMMA_FAMILIES = sm100.UMMA_FAMILIES

# Ordinary scoreboarded memory operations.
ORDINARY_CBANK_LOAD_FAMILIES = frozenset({'LDC', 'ULDC', 'LDCU'})  # Shared, SM90, SM100/SM120.
ORDINARY_MEM_LOAD_FAMILIES = frozenset({'LD', 'LDG', 'LDGMC', 'LDL', 'LDS', 'LDSM'}) | sm100.TMEM_LOAD_FAMILIES
ORDINARY_LOAD_FAMILIES = ORDINARY_CBANK_LOAD_FAMILIES | ORDINARY_MEM_LOAD_FAMILIES
ORDINARY_STORE_FAMILIES = frozenset({'ST', 'STG', 'STL', 'STS', 'STSM'}) | sm100.TMEM_STORE_FAMILIES | sm100.UNIFORM_STORE_FAMILIES
ORDINARY_ATOMIC_FAMILIES = frozenset({'ATOM', 'ATOMG', 'ATOMS'})
ORDINARY_RED_FAMILIES = frozenset({'REDG', 'RED', 'REDS'}) | sm100.UNIFORM_RED_FAMILIES

# The static decoder qualifies LD by exact mnemonic and leaves LDGMC to native life tables.
STATIC_LOAD_FAMILIES = ORDINARY_CBANK_LOAD_FAMILIES | sm100.TMEM_LOAD_FAMILIES | {'LDG', 'LDL', 'LDS', 'LDSM', 'CS2R', 'CS2UR'}

# Asynchronous memory / TMA / bulk-copy families (exact mnemonics qualified below).
TMA_TRANSFER_FAMILIES = frozenset({'UTMALDG', 'UTMASTG', 'UTMAREDG', 'UBLKCP', 'UBLKRED'})
ASYNC_MEM_TRANSFER_FAMILIES = TMA_TRANSFER_FAMILIES | sm100.TMEM_ASYNC_FAMILIES | {'LDGSTS', 'STAS'}
ASYNC_MEM_HINT_FAMILIES = frozenset({'UTMAPF', 'UTMACCTL', 'UTMACMDFLUSH', 'UBLKPF'})
ASYNC_MEM_FAMILIES = ASYNC_MEM_TRANSFER_FAMILIES | ASYNC_MEM_HINT_FAMILIES

# Barriers, fences, cluster/warpgroup sync, and misc fallthrough instructions.
ORDINARY_SYNC_MISC_FAMILIES = frozenset({
    'BAR', 'DEPBAR', 'ERRBAR', 'CGAERRBAR', 'ENDCOLLECTIVE', 'NANOSLEEP',
    'NOP', 'PMTRIG', 'PREEXIT', 'WARPSYNC', 'YIELD',
})
ASYNC_SYNC_ROLE_FAMILIES = (
    frozenset({
        'ACQBULK', 'ARRIVES', 'CCTL', 'FENCE', 'LDGDEPBAR', 'MEMBAR', 'SYNCS',
        'UCGABAR_ARV', 'UCGABAR_WAIT', 'USETMAXREG', 'WARPGROUP',
    })
    | sm100.TMEM_CONTROL_FAMILIES
    | sm100.SYNC_MISC_FAMILIES
)

# Fallthrough families accepted in native life tables but still fail-closed in
# scoreboard projection until individually qualified in `hazards.py`.
UNQUALIFIED_HAZARD_FALLTHROUGH_FAMILIES = frozenset({
    'AL2P', 'BMOV', 'CCTLL', 'DMMA', 'FCHK', 'IMMA', 'MOVM',
})

# Control-flow families.
ORDINARY_CONTROL_FAMILIES = frozenset({'BRA', 'BREAK', 'BRX', 'BSSY', 'BSYNC', 'EXIT'})
CALL_RET_CONTROL_FAMILIES = frozenset({'CALL', 'RET'})
UNSUPPORTED_CONTROL_OPCODES = frozenset({'BRXU', 'JMX', 'JMXU', 'CAL'})
UNSUPPORTED_LINE_CONTROL_FAMILIES = UNSUPPORTED_CONTROL_OPCODES | frozenset({'BRX', 'JMP', 'UBRA'})

# ---------------------------------------------------------------------------
# Qualified exact mnemonics (async / atomic / copy / call-ret forms)
# ---------------------------------------------------------------------------

GLOBAL_ADD_ATOMICS = frozenset({'ATOM.E.ADD.BF16x2.RN.STRONG.GPU', 'ATOMG.E.ADD.STRONG.GPU'})
GLOBAL_ADD_REDUCTIONS = frozenset({'REDG.E.ADD.S32.STRONG.GPU', 'REDG.E.ADD.STRONG.GPU'})
COPY_OPCODES = frozenset(
    f'LDGSTS.E{bypass}{cache}.128{zfill}'
    for bypass in ('', '.BYPASS')
    for cache in ('', '.LTC64B', '.LTC128B', '.LTC256B')
    for zfill in ('', '.ZFILL')
)
PHASE_CHECK_OPCODES = frozenset({'SYNCS.PHASECHK.TRANS64', 'SYNCS.PHASECHK.TRANS64.TRYWAIT'})
QUALIFIED_CALL_RET_OPCODES = frozenset({'CALL.REL.NOINC', 'RET.REL.NODEC'})

CCTL_EXTENDED_OPCODES = frozenset({
    'CCTL.E.PF1', 'CCTL.E.PF2', 'CCTL.E.PF1_5', 'CCTL.E.IV', 'CCTL.E.WB',
})
CCTL_PLAIN_OPCODES = frozenset({
    'CCTL.PF1', 'CCTL.PF2', 'CCTL.PF1_5', 'CCTL.IV', 'CCTL.WB', 'CCTL.WBALL',
    'CCTL.E.IVALL', 'CCTL.E.WBALL',
})
UBLKPF_OPCODES = frozenset({'UBLKPF.L2', 'UBLKPF.L2.CACHE_HINT'})

QUALIFIED_ASYNC_OPCODES = frozenset({
    'LD.E.STRONG.SM', 'LD.E.STRONG.GPU', 'LD.E',
    'LDGDEPBAR',
    *COPY_OPCODES,
    *sm90.WARPGROUP_OPCODES, 'FENCE.VIEW.ASYNC.S', *sm100.FENCE_OPCODES,
    'MEMBAR.ALL.CTA', 'MEMBAR.ALL.CLUSTER', 'MEMBAR.ALL.GPU', 'MEMBAR.ALL.SYS',
    *PHASE_CHECK_OPCODES, 'SYNCS.CCTL.IV',
    'SYNCS.EXCH.64', 'SYNCS.ARRIVE.TRANS64', 'SYNCS.ARRIVE.TRANS64.A1T0', 'SYNCS.ARRIVE.TRANS64.ART0',
    'SYNCS.ARRIVE.TRANS64.RED', 'SYNCS.ARRIVE.TRANS64.RED.A1T0', 'SYNCS.ARRIVE.TRANS64.RED.A0TR',
    'ARRIVES.LDGSTSBAR.64.ARVCNT',
    'STAS.128', 'UTMASTG.5D',
    'UCGABAR_ARV', 'UCGABAR_WAIT', 'CCTL.IVALL',
    *CCTL_EXTENDED_OPCODES, *CCTL_PLAIN_OPCODES, *UBLKPF_OPCODES,
    'UTMALDG.2D', 'UTMALDG.2D.MULTICAST', 'UTMASTG.2D',
    'UTMALDG.3D', 'UTMALDG.3D.MULTICAST', 'UTMASTG.3D',
    'UTMALDG.4D', 'UTMALDG.4D.MULTICAST', 'UTMASTG.4D',
    'UTMALDG.5D', 'UTMALDG.5D.MULTICAST',
    'UTMAREDG.2D.ADD', 'UTMAREDG.4D.ADD', 'UTMAREDG.5D.ADD',
    'UBLKCP.G.S', 'UBLKCP.S.G', 'UBLKRED.G.S.ADD.F32.RN', 'UTMACCTL.PF', 'UTMACMDFLUSH',
    'UTMAPF.L2.2D', 'UTMAPF.L2.3D', 'UTMAPF.L2.4D', 'UTMAPF.L2.5D',
    'ACQBULK', 'USETMAXREG.TRY_ALLOC.CTAPOOL', 'USETMAXREG.DEALLOC.CTAPOOL',
    *QUALIFIED_CALL_RET_OPCODES,
})

# ---------------------------------------------------------------------------
# Derived consumer views (composed by set union; never hand-duplicated)
# ---------------------------------------------------------------------------

# Shared by CFG discovery and the native life-table reader. WARPSYNC.COLLECTIVE
# has a direct target and is decoded separately before falling back here.
FALLTHROUGH_FAMILIES = (
    ORDINARY_COMPUTE_FAMILIES
    | PREDICATE_BANK_FAMILIES
    | SYNC_TENSOR_FAMILIES
    | ASYNC_TENSOR_FAMILIES
    | SM100_UMMA_FAMILIES
    | ORDINARY_LOAD_FAMILIES
    | ORDINARY_STORE_FAMILIES
    | ORDINARY_ATOMIC_FAMILIES
    | ORDINARY_RED_FAMILIES
    | ASYNC_MEM_FAMILIES
    | ORDINARY_SYNC_MISC_FAMILIES
    | ASYNC_SYNC_ROLE_FAMILIES
    | UNQUALIFIED_HAZARD_FALLTHROUGH_FAMILIES
)

# Families whose register holds are fully captured by ordinary scoreboard slots.
ORDINARY_HAZARD_FAMILIES = (
    ORDINARY_COMPUTE_FAMILIES
    | PREDICATE_BANK_FAMILIES
    | SYNC_TENSOR_FAMILIES
    | SM100_UMMA_FAMILIES
    | ORDINARY_LOAD_FAMILIES
    | ORDINARY_STORE_FAMILIES
    | ORDINARY_ATOMIC_FAMILIES
    | ORDINARY_RED_FAMILIES
    | sm100.TMEM_ASYNC_FAMILIES
    | sm100.TMEM_CONTROL_FAMILIES
    | sm100.SYNC_MISC_FAMILIES
    | ORDINARY_SYNC_MISC_FAMILIES
    | ORDINARY_CONTROL_FAMILIES
)

# Standalone splicer unbarriered read/write hold protection.
UNBARRIERED_ASYNC_LOAD_FAMILIES = ORDINARY_LOAD_FAMILIES | ORDINARY_ATOMIC_FAMILIES | frozenset({'UTCLDSWS', 'UTCATOMSWS'})
UNBARRIERED_MEM_FAMILIES = (
    ORDINARY_MEM_LOAD_FAMILIES
    | ORDINARY_STORE_FAMILIES
    | ORDINARY_ATOMIC_FAMILIES
    | ORDINARY_RED_FAMILIES
    | ASYNC_MEM_FAMILIES
    | SM100_UMMA_FAMILIES
    | sm100.TMEM_CONTROL_FAMILIES
    | frozenset({'CCTL'})
)

# Families that stop probe window shifting across observation cuts.
OBSERVATION_CUT_FAMILIES = (
    ASYNC_TENSOR_FAMILIES
    | SM100_UMMA_FAMILIES
    | sm100.TMEM_LOAD_FAMILIES
    | sm100.TMEM_STORE_FAMILIES
    | sm100.TMEM_ASYNC_FAMILIES
    | TMA_TRANSFER_FAMILIES
    | (ASYNC_SYNC_ROLE_FAMILIES - frozenset({'CCTL'}))
    | frozenset({'BAR', 'DEPBAR', 'ERRBAR', 'CGAERRBAR', 'PMTRIG', 'WARPSYNC'})
    | ORDINARY_CONTROL_FAMILIES
    | CALL_RET_CONTROL_FAMILIES
)

# Async families reported in source-range static audits.
ASYNC_OBSERVATION_FAMILIES = ASYNC_TENSOR_FAMILIES | SM100_UMMA_FAMILIES | sm100.TMEM_ASYNC_FAMILIES | TMA_TRANSFER_FAMILIES | {'LDGSTS'}

# Observation includes IMMA and DMMA even though their register holds are unqualified.
MMA_FAMILIES = SYNC_TENSOR_FAMILIES | ASYNC_TENSOR_FAMILIES | SM100_UMMA_FAMILIES | {'IMMA', 'DMMA'}

# Execution classes for deferred-barrier analysis. Coverage is intentionally
# narrower than the register decoder's (Wang et al., arXiv:2611.24437, Table I).
# In particular, ORDINARY_COMPUTE_FAMILIES includes non-arithmetic instructions.
EXECUTION_PIPELINES = {
    family: pipeline
    for pipeline, families in {
        'ALU': {'IADD', 'IADD3', 'LOP3', 'LEA', 'SHF', 'ISETP', 'PLOP3', 'SEL', 'VIADD', 'MOV'},
        'FMA': {'FFMA', 'IMAD', 'FADD', 'FMUL', 'FADD2', 'FMUL2', 'FFMA2', 'QADD4', 'QMUL4', 'QFMA4'},
        'FP64': {'DADD', 'DMUL', 'DFMA'},
        'Uniform': {'UIADD3', 'ULOP3', 'ULEA', 'UIMAD', 'USHF', 'UMOV', 'UISETP', 'USEL'},
        'Tensor MMA': SYNC_TENSOR_FAMILIES | {'DMMA'},
        'Tensor WGMMA': ASYNC_TENSOR_FAMILIES,
        'Tensor UMMA': SM100_UMMA_FAMILIES,
        'SFU': {'MUFU', 'F2F'},
        'LSU': ORDINARY_MEM_LOAD_FAMILIES | ORDINARY_STORE_FAMILIES | ORDINARY_ATOMIC_FAMILIES | ORDINARY_RED_FAMILIES,
        'ADU': {'BAR', 'LDC', 'S2R'},
        'CBU': {'BSSY', 'EXIT'},
        'TMA': TMA_TRANSFER_FAMILIES | sm100.TMEM_ASYNC_FAMILIES,
        'Fence': {'MEMBAR'},
        'Other': {'ACQBULK', 'ERRBAR', 'WARPGROUP', 'NOP', 'DEPBAR', 'ULDC', 'BRA'} | sm100.TMEM_CONTROL_FAMILIES | sm100.SYNC_MISC_FAMILIES,
    }.items()
    for family in families
}

# High-signal anchor families for marked-cubin sentinel matching.
HIGH_SIGNAL_FAMILIES = (
    MMA_FAMILIES
    | sm100.TMEM_LOAD_FAMILIES
    | sm100.TMEM_STORE_FAMILIES
    | sm100.TMEM_ASYNC_FAMILIES
    | sm100.TMEM_CONTROL_FAMILIES
    | frozenset({
        'GMMA',
        'WARPGROUP', 'BAR', 'UTMALDG', 'UTMASTG', 'UTMAPF', 'UTMACCTL',
        'LDG', 'STG', 'LDS', 'STS', 'LDSM', 'STSM', 'ATOMG', 'ATOMS', 'RED',
        'F2FP', 'MUFU', 'SYNCS', 'MEMBAR', 'FENCE', 'ELECT', 'VOTE', 'SHFL',
    })
)
