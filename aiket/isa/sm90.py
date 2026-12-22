"""SM90 instruction forms that differ from SM120, including warpgroup MMA."""
import re

SCALAR_FAMILIES = frozenset({'VIADDMNMX'})
COMPUTE_FAMILIES = SCALAR_FAMILIES | {'VABSDIFF', 'VABSDIFF4', 'VHMNMX', 'VIMNMX3'}
WGMMA_FAMILIES = frozenset({'HGMMA', 'QGMMA'})
WARPGROUP_ARRIVE = 'WARPGROUP.ARRIVE'
WARPGROUP_WAIT = 'WARPGROUP.DEPBAR.LE'
WARPGROUP_OPCODES = frozenset({WARPGROUP_ARRIVE, WARPGROUP_WAIT})

# Probe forms. ELECT has two source forms on both targets. AIKET uses ~URZ here.
ELECT_BASE = (0x08000100 << 64) | 0x3F3F782F  # [91] UR source, [72] invert, [29:24] and [21:16] URZ.
ULDC_OPCODE = 0xAB9                           # [11:0] ULDC URd, c[0][offset].
ULDC_FIELDS = (
    (23, 'Destination UR'), (39, 'Form bits'), (53, 'Word offset'),  # [53:40] Aligned C0 word offset.
    (63, 'Constant bank'), (104, 'Width / modifiers'),
)

HGMMA_FIELDS = {
    primary: (
        (23, 'D base GPR'),                                      # [23:16] Destination tuple.
        (31, 'A base GPR' if register_a else 'Descriptor UR'),    # [31:24] RS register A or [29:24] SS descriptor.
        (39, 'B descriptor UR' if register_a else 'Form bits'),   # [37:32] RS shared operand.
        (52, 'Input modifiers'),                                 # [52:40] Form-specific.
        (57, 'Tile N / 8 − 1'),                                  # [57:53] Encoded output width.
        (63, 'Layout flags'),                                    # [63:58] Includes matrix layout.
        (71, 'C base GPR'),                                      # [71:64] Accumulator source or RZ.
        (83, 'Type / modifiers'),                                # [83:72] Form-specific.
        (86, 'Group scoreboard'),                                # [86:84] 0 = gsb0 commit, 7 = none.
        (104, 'Matrix modifiers'),                               # [104:87] Remaining operation flags.
    )
    for primary, register_a in ((0x9F0, False), (0xDF0, True))
}
WARPGROUP_WAIT_FIELDS = (
    (71, 'Wait operands'), (74, 'Groups to keep'), (104, 'Wait modifiers'),  # [74:72] Pending groups.
)

HGMMA_F32 = re.compile(r'HGMMA\.64x([0-9]+)x16\.F32(?:\.BF16)?')
WGMMA_COMMIT = re.compile(r',\s*gsb0(?:,|$)')


def hgmma_f32_n(mnemonic: str) -> int | None:
    """Return the N dimension for a qualified SM90 FP32-accumulating HGMMA form."""
    match = HGMMA_F32.fullmatch(mnemonic)
    if match is None:
        return None
    n = int(match[1])
    return n if n in range(8, 257, 8) else None


def uldc(ur_dst: int, c0_offset: int) -> int:
    """ULDC from c[0] before applying size and scheduling overrides."""
    return ((0x800 << 64) | ((c0_offset >> 2) << 40)      # [75:73] 32-bit, [53:40] word offset.
            | (ur_dst << 16) | (7 << 12) | ULDC_OPCODE)  # [21:16] URd, [15:12] UPT.


def commit_only(mnemonic: str, operands: list[str]) -> bool:
    """CUDA 13.1 can use a disabled, all-zero MMA to commit preceding work."""
    return mnemonic == 'HGMMA.64x8x16.F16' and operands == ['RZ', 'gdesc[URZ]', 'RZ', '!UPT', 'gsb0']


def wgmma_keep(text: str) -> int | None:
    """Maximum groups still pending after a qualified warpgroup wait."""
    wait = re.fullmatch(r'(?:@\S+\s+)?WARPGROUP\.DEPBAR\.LE gsb0, (0x[0-9a-f]+|[0-9]+)', text)
    if wait is None or not 0 <= int(wait[1], 0) <= 7:
        return None
    return int(wait[1], 0)


def wgmma_operand_widths(pc: int, mnemonic: str, operands: list[str]) -> dict[int, int]:
    """Register counts by operand index for qualified SM90 SS and RS forms."""
    # nvdisasm omits the input-type suffix on the native FP16 form.
    n = hgmma_f32_n(mnemonic)
    fp8_shape = re.fullmatch(r'QGMMA\.64x([0-9]+)x32\.F32\.E4M3\.E4M3', mnemonic)
    if commit_only(mnemonic, operands):
        return {0: 2, 1: 4, 2: 2}  # All zero operands, gsb0 commits the preceding group.
    if fp8_shape is not None and int(fp8_shape[1]) in range(8, 257, 8):
        if not operands[1].startswith('gdesc['):
            raise ValueError(f'Unqualified FP8 register-A operand at {pc:#x}')
        accumulator_width = int(fp8_shape[1]) // 2
    elif n is not None:
        accumulator_width = n // 2
    else:
        raise ValueError(f'Unqualified tensor operand shape: {mnemonic}')
    if operands[1].startswith('gdesc['):
        return {0: accumulator_width, 1: 4, 2: accumulator_width}        # SS combines two descriptors.
    return {0: accumulator_width, 1: 4, 2: 4, 3: accumulator_width}      # RS has a separate A tuple.
