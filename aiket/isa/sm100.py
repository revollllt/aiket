"""SM100 (Blackwell datacenter) instruction families and operand width helpers.

Derived from denvdis sm100_1.txt and silicon-verified SM100/SM103 tcgen05/TMEM rules.
"""
from __future__ import annotations

import re

# Coupled 32-bit scalar/packed-FP8 arithmetic (IDEST_SIZE = 32, ISRC_*_SIZE = 32).
SCALAR_FAMILIES = frozenset({'FMNMX3', 'CREDUX', 'QADD4', 'QMUL4', 'QFMA4'})

# Coupled paired FP32x2 arithmetic (IDEST_SIZE = 64; source is 64-bit iff .F32x2*).
PAIRED_FP32_FAMILIES = frozenset({'FADD2', 'FMUL2', 'FFMA2'})

COMPUTE_FAMILIES = SCALAR_FAMILIES | PAIRED_FP32_FAMILIES

# TMEM (Tensor Memory) load/store families (DECOUPLED WR_SCBD / RD_SCBD).
TMEM_LOAD_FAMILIES = frozenset({'LDTM', 'LDT'})
TMEM_STORE_FAMILIES = frozenset({'STTM', 'STT'})

# Uniform global/shared stores and reductions (DECOUPLED RD_SCBD).
UNIFORM_STORE_FAMILIES = frozenset({'USTGR', 'UMEMSETS'})
UNIFORM_RED_FAMILIES = frozenset({'UREDGR'})

# 5th-generation Tensor Core UMMA (tcgen05.mma, DECOUPLED RD_SCBD).
# Writes to TMEM (not GPRs); reads uniform descriptors (gdesc/tmem/idesc) and predicates.
UMMA_FAMILIES = frozenset({'UTCHMMA', 'UTCQMMA', 'UTCMXQMMA', 'UTCOMMA', 'UTCIMMA'})

# Asynchronous TMEM bulk copy / shift (tcgen05.cp / tcgen05.shift, DECOUPLED RD_SCBD).
TMEM_ASYNC_FAMILIES = frozenset({'UTCCP', 'UTCSHIFT'})

# TMEM commit barrier & allocation/deallocation window ops (tcgen05.commit/alloc/dealloc).
TMEM_CONTROL_FAMILIES = frozenset({'UTCBAR', 'UTCLDSWS', 'UTCSTSWS', 'UTCATOMSWS'})

# SM100/Blackwell cluster & SM pool sync/control instructions.
SYNC_MISC_FAMILIES = frozenset({'ACQSHMINIT', 'USETSHMSZ', 'UVIRTCOUNT'})

# Qualified async memory view fences for TMEM / global views.
FENCE_OPCODES = frozenset({'FENCE.VIEW.ASYNC.T', 'FENCE.VIEW.ASYNC.G'})

_TMEM_NUM_RE = re.compile(r'\.x(\d+)\b')


def tmem_vector_words(mnemonic: str) -> int:
    """Return 32-bit GPR count for LDTM/STTM from its layout and .xN vector modifiers."""
    match = _TMEM_NUM_RE.search(mnemonic)
    count = int(match[1]) if match else 1
    if '.16dp256bit' in mnemonic:
        multiplier = 4
    elif '.16dp128bit' in mnemonic:
        multiplier = 2
    else:
        multiplier = 1
    return count * multiplier
