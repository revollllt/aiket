"""Architecture facts used by the SM90, SM100, SM103, and SM120 decoders and probe encoders."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ArchSpec:
    arch: int
    c0_dim_offsets: tuple[int, int, int, int, int]  # blockDim.xyz, gridDim.xy
    max_encodable_ur: int
    urz_encoding: int
    use_ldcu: bool
    elect_uses_sm120_encoding: bool
    dim_load_stall: int
    pointer_load_stall: int
    stg_wait_stall: int
    nvdisasm_ugpr_life_cap: int | None
    max_scratch_ur: int


SM90 = ArchSpec(
    arch=90, c0_dim_offsets=(0x00, 0x04, 0x08, 0x0C, 0x10),
    max_encodable_ur=62, urz_encoding=63, use_ldcu=False, elect_uses_sm120_encoding=False,
    dim_load_stall=2, pointer_load_stall=2, stg_wait_stall=4,
    nvdisasm_ugpr_life_cap=None, max_scratch_ur=62,
)
SM100 = ArchSpec(
    arch=100, c0_dim_offsets=(0x360, 0x364, 0x368, 0x370, 0x374),
    # SM100 Blackwell datacenter shares SM120's LDCU/URZ=255/ELECT encoding and c[0x0] dim offsets.
    max_encodable_ur=79, urz_encoding=255, use_ldcu=True, elect_uses_sm120_encoding=True,
    dim_load_stall=2, pointer_load_stall=6, stg_wait_stall=4,
    nvdisasm_ugpr_life_cap=62, max_scratch_ur=62,
)
SM103 = ArchSpec(
    arch=103, c0_dim_offsets=(0x360, 0x364, 0x368, 0x370, 0x374),
    # SM103 Blackwell Ultra shares SM100's LDCU/URZ=255/ELECT encoding and c[0x0] dim offsets.
    max_encodable_ur=79, urz_encoding=255, use_ldcu=True, elect_uses_sm120_encoding=True,
    dim_load_stall=2, pointer_load_stall=6, stg_wait_stall=4,
    nvdisasm_ugpr_life_cap=62, max_scratch_ur=62,
)
SM120 = ArchSpec(
    arch=120, c0_dim_offsets=(0x360, 0x364, 0x368, 0x370, 0x374),
    # SM120 has 80 architectural URs (UR0..UR79); the 8-bit operand field encodes URZ as 255.
    max_encodable_ur=79, urz_encoding=255, use_ldcu=True, elect_uses_sm120_encoding=True,
    dim_load_stall=2, pointer_load_stall=6, stg_wait_stall=4,
    nvdisasm_ugpr_life_cap=62, max_scratch_ur=62,
)
SUPPORTED_ARCHS = frozenset({SM90.arch, SM100.arch, SM103.arch, SM120.arch})


def arch_spec(arch: int) -> ArchSpec:
    if arch == SM90.arch:
        return SM90
    if arch == SM100.arch:
        return SM100
    if arch == SM103.arch:
        return SM103
    if arch == SM120.arch:
        return SM120
    raise ValueError(f'Unsupported architecture: sm_{arch}')
