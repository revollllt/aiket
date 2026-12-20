"""Single-source SM90/SM120 SASS opcode catalog and derived family views.

Atomic instruction-family buckets are defined once here and composed into
consumer views used across Layer 1-3 (`sm90`, `operands`, `hazards`,
`standalone`, `lines`, `match`) so adding a new instruction or architecture
updates every safety and classification boundary consistently.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 13-bit control/relocation opcodes: bit 91 || bits 11..0
# ---------------------------------------------------------------------------

BSSY_OPCODE = 0x945
BRX_OPCODE = 0x949
CALL_REL_OPCODE = 0x944
RET_REL_OPCODE = 0x950
MOV_IMM32_OPCODE = 0x802
BRA_UNIFORM_PRED_OPCODE = 0x1547

DIRECT_BRANCH_OPCODES = frozenset({
    0x947,                    # BRA
    0x1947,                   # BRA.U (uniform)
    BRA_UNIFORM_PRED_OPCODE,  # BRA.U UPq (uniform predicate)
    0x348,                    # WARPSYNC.COLLECTIVE (register mask)
    0x948,                    # WARPSYNC.COLLECTIVE (immediate/ALL mask)
})
DIRECT_CONTROL_OPCODES = DIRECT_BRANCH_OPCODES | frozenset({BSSY_OPCODE})


def opcode13(word: int) -> int:
    """Extract the 13-bit SM90/SM120 opcode from bit 91 and bits 11..0."""
    return (((word >> 91) & 1) << 12) | (word & 0xFFF)


# ---------------------------------------------------------------------------
# Atomic instruction-family buckets (disjoint semantic groups)
# ---------------------------------------------------------------------------

ORDINARY_COMPUTE_FAMILIES = frozenset({
    # Special/system register reads, moves, selects, permutes, shifts, bit ops
    'S2R', 'S2UR', 'CS2R', 'CS2UR', 'MOV', 'UMOV', 'RPCMOV',
    'SEL', 'USEL', 'FSEL', 'UFSEL', 'PRMT', 'UPRMT', 'SHF', 'USHF',
    'FLO', 'UFLO', 'POPC', 'UPOPC', 'BMSK', 'UBMSK', 'BREV', 'UBREV',
    'BFE', 'BFI', 'BPT', 'SGXT', 'USGXT', 'CLMAD', 'QSPC', 'R2UR', 'UGETNEXTWORKID',
    # Integer / vector / floating-point / uniform arithmetic and conversions
    'IADD', 'IADD3', 'UIADD3', 'IDP', 'IDP4A', 'IMAD', 'UIMAD', 'IMNMX', 'UIMNMX',
    'LEA', 'ULEA', 'LOP3', 'ULOP3', 'IABS', 'UIABS',
    'VIADD', 'UVIADD', 'VIADDMNMX', 'VIMNMX', 'VIMNMX3', 'UVIMNMX',
    'VABSDIFF', 'VABSDIFF4', 'VHMNMX',
    'FFMA', 'UFFMA', 'HFMA2', 'HADD2', 'HMUL2', 'HMNMX2', 'FHADD', 'FHFMA', 'UFHADD', 'UFHFMA',
    'FMUL', 'UFMUL', 'FADD', 'UFADD', 'FMNMX', 'UFMNMX', 'FRND', 'UFRND', 'FSWZADD', 'MUFU',
    'DADD', 'DMUL', 'DFMA',
    'F2F', 'UF2F', 'F2FP', 'UF2FP', 'F2I', 'UF2I', 'F2IP', 'UF2IP',
    'I2F', 'UI2F', 'I2FP', 'UI2FP', 'I2I', 'UI2I', 'I2IP', 'UI2IP',
    # Explicit-operand predicate / warp / collective scalar ops
    'ISETP', 'UISETP', 'FSETP', 'UFSETP', 'DSETP', 'HSETP2', 'FSET', 'UFSET', 'HSET2',
    'PSETP', 'UPSETP', 'PLOP3', 'UPLOP3', 'VOTE', 'VOTEU', 'ELECT', 'SHFL',
    'REDUX', 'REDUXU', 'MATCH',
})

# Implicit predicate-bank transfers (PR / UPR) that nvdisasm life tables may omit.
PREDICATE_BANK_FAMILIES = frozenset({'P2R', 'R2P', 'UP2UR', 'UR2P', 'UR2UP'})

# Synchronous warp-level Tensor Core MMA (coupled math, no gsb0 async hold).
SYNC_TENSOR_FAMILIES = frozenset({'HMMA', 'QMMA', 'OMMA', 'MXQMMA'})

# Asynchronous SM90 warpgroup Tensor Core MMA (gsb0 tensor-hold projection).
ASYNC_TENSOR_FAMILIES = frozenset({'HGMMA', 'QGMMA'})

# Ordinary scoreboarded memory operations.
ORDINARY_CBANK_LOAD_FAMILIES = frozenset({'LDC', 'LDCU', 'ULDC'})
ORDINARY_MEM_LOAD_FAMILIES = frozenset({'LD', 'LDG', 'LDGMC', 'LDL', 'LDS', 'LDSM'})
ORDINARY_LOAD_FAMILIES = ORDINARY_CBANK_LOAD_FAMILIES | ORDINARY_MEM_LOAD_FAMILIES
ORDINARY_STORE_FAMILIES = frozenset({'ST', 'STG', 'STL', 'STS', 'STSM'})
ORDINARY_ATOMIC_FAMILIES = frozenset({'ATOM', 'ATOMG', 'ATOMS'})
ORDINARY_RED_FAMILIES = frozenset({'RED', 'REDG', 'REDS'})

# Asynchronous memory / TMA / bulk-copy families (exact mnemonics qualified below).
ASYNC_MEM_TRANSFER_FAMILIES = frozenset({
    'LDGSTS', 'STAS', 'UTMALDG', 'UTMASTG', 'UTMAREDG', 'UBLKCP', 'UBLKRED',
})
ASYNC_MEM_HINT_FAMILIES = frozenset({'UTMAPF', 'UTMACCTL', 'UTMACMDFLUSH', 'UBLKPF'})
ASYNC_MEM_FAMILIES = ASYNC_MEM_TRANSFER_FAMILIES | ASYNC_MEM_HINT_FAMILIES

# Barriers, fences, cluster/warpgroup sync, and misc fallthrough instructions.
ORDINARY_SYNC_MISC_FAMILIES = frozenset({
    'BAR', 'DEPBAR', 'ERRBAR', 'CGAERRBAR', 'ENDCOLLECTIVE', 'NANOSLEEP',
    'NOP', 'PMTRIG', 'PREEXIT', 'WARPSYNC', 'YIELD',
})
ASYNC_SYNC_ROLE_FAMILIES = frozenset({
    'ACQBULK', 'ARRIVES', 'CCTL', 'FENCE', 'LDGDEPBAR', 'MEMBAR', 'SYNCS',
    'UCGABAR_ARV', 'UCGABAR_WAIT', 'USETMAXREG', 'WARPGROUP',
})

# Fallthrough families accepted in native life tables but still fail-closed in
# scoreboard projection until individually qualified in `hazards.py`.
UNQUALIFIED_HAZARD_FALLTHROUGH_FAMILIES = frozenset({
    'AL2P', 'BMOV', 'CCTLL', 'DMMA', 'FADD2', 'FCHK', 'IMMA', 'MOVM',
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
QUALIFIED_CALL_RET_OPCODES = frozenset({'CALL.REL.NOINC', 'RET.REL.NODEC'})

QUALIFIED_ASYNC_OPCODES = frozenset({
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
    | ORDINARY_LOAD_FAMILIES
    | ORDINARY_STORE_FAMILIES
    | ORDINARY_ATOMIC_FAMILIES
    | ORDINARY_RED_FAMILIES
    | ORDINARY_SYNC_MISC_FAMILIES
    | ORDINARY_CONTROL_FAMILIES
)

# Standalone splicer unbarriered read/write hold protection.
UNBARRIERED_ASYNC_LOAD_FAMILIES = ORDINARY_LOAD_FAMILIES | ORDINARY_ATOMIC_FAMILIES
UNBARRIERED_MEM_FAMILIES = (
    ORDINARY_MEM_LOAD_FAMILIES
    | ORDINARY_STORE_FAMILIES
    | ORDINARY_ATOMIC_FAMILIES
    | ORDINARY_RED_FAMILIES
    | ASYNC_MEM_TRANSFER_FAMILIES
)

# Families that stop probe window shifting across observation cuts.
OBSERVATION_CUT_FAMILIES = (
    ASYNC_TENSOR_FAMILIES
    | (ASYNC_MEM_TRANSFER_FAMILIES - frozenset({'LDGSTS', 'STAS'}))
    | (ASYNC_SYNC_ROLE_FAMILIES - frozenset({'CCTL'}))
    | frozenset({'BAR', 'DEPBAR', 'ERRBAR', 'CGAERRBAR', 'PMTRIG', 'WARPSYNC'})
    | ORDINARY_CONTROL_FAMILIES
    | CALL_RET_CONTROL_FAMILIES
)

# Async families reported in source-range static audits.
ASYNC_OBSERVATION_FAMILIES = ASYNC_TENSOR_FAMILIES | (ASYNC_MEM_TRANSFER_FAMILIES - frozenset({'STAS'}))

# High-signal anchor families for marked-cubin sentinel matching.
HIGH_SIGNAL_FAMILIES = (
    ASYNC_TENSOR_FAMILIES
    | SYNC_TENSOR_FAMILIES
    | frozenset({
        'IMMA', 'DMMA', 'GMMA',
        'WARPGROUP', 'BAR', 'UTMALDG', 'UTMASTG', 'UTMAPF', 'UTMACCTL',
        'LDG', 'STG', 'LDS', 'STS', 'LDSM', 'STSM', 'ATOMG', 'ATOMS', 'RED',
        'F2FP', 'MUFU', 'SYNCS', 'MEMBAR', 'FENCE', 'ELECT', 'VOTE', 'SHFL',
    })
)
