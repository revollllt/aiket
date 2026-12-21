"""SM120 instruction forms that differ from SM90, including warp-level MMA."""

SCALAR_FAMILIES = frozenset({'UFSEL', 'UVIMNMX', 'UFMUL', 'UF2I', 'UI2F', 'UI2FP'})
COMPUTE_FAMILIES = SCALAR_FAMILIES | {
    'CS2UR', 'UGETNEXTWORKID', 'UIMNMX', 'UIABS', 'UVIADD',
    'UFFMA', 'FHADD', 'FHFMA', 'UFHADD', 'UFHFMA', 'UFADD', 'UFMNMX', 'UFRND',
    'UF2F', 'UF2IP', 'UI2I', 'UI2IP', 'UFSETP', 'UFSET',
}
SYNC_TENSOR_FAMILIES = frozenset({'QMMA', 'OMMA', 'MXQMMA'})

# The SM120 probe selects the predicate-source form of ELECT.
ELECT_BASE = (0x03800000 << 64) | 0xFF782F  # [89:87] PT, [23:16] URZ.
LDCU_OPCODE = 0x7AC                         # [11:0] LDCU URd, c[0][offset].
LDCU_FIELDS = (
    (23, 'Destination UR'), (31, 'Address GPR'), (38, 'Form bits'),  # [31:24] RZ for a direct load.
    (52, 'Word offset'), (63, 'Bank / flags'), (104, 'Width / modifiers'),  # [52:39] Aligned C0 word offset.
)


def ldcu(ur_dst: int, c0_offset: int) -> int:
    """LDCU from c[0] before applying size and scheduling overrides."""
    return ((0x08000800 << 64) | ((c0_offset >> 2) << 39)  # [91] Extended opcode, [52:39] word offset.
            | (0xFF << 24) | (ur_dst << 16)                # [31:24] RZ, [23:16] URd.
            | (7 << 12) | LDCU_OPCODE)                     # [15:12] UPT.
