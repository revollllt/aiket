"""Architecture facts and their use in source-line payload resolution."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from aiket.elf import Cubin
from aiket.operands import parse_life_listing
from aiket.isa.arch import SUPPORTED_ARCHS, arch_spec
from aiket.lines import parse_payload_override, parse_point_spec, resolve_line_sites


class ArchitectureTests(unittest.TestCase):
    def test_supported_architecture_facts(self) -> None:
        self.assertEqual(SUPPORTED_ARCHS, {90, 120})
        sm90, sm120 = arch_spec(90), arch_spec(120)
        self.assertEqual(sm90.c0_dim_offsets, (0, 4, 8, 12, 16))
        self.assertEqual(sm120.c0_dim_offsets, (0x360, 0x364, 0x368, 0x370, 0x374))
        for spec, limit, urz, life_cap, ldcu, elect in (
            (sm90, 62, 63, None, False, False), (sm120, 254, 255, 62, True, True),
        ):
            with self.subTest(arch=spec.arch):
                self.assertEqual((spec.max_encodable_ur, spec.urz_encoding), (limit, urz))
                self.assertEqual(spec.nvdisasm_ugpr_life_cap, life_cap)
                self.assertEqual(spec.use_ldcu, ldcu)
                self.assertEqual(spec.elect_uses_sm120_encoding, elect)
                self.assertEqual(spec.max_scratch_ur, 62)
                self.assertEqual(spec.stg_wait_stall, 4)
        with self.assertRaisesRegex(ValueError, 'sm_100'):
            arch_spec(100)

    def test_payload_register_limits(self) -> None:
        self.assertEqual(parse_payload_override('x=UR62', arch=90).reg_num, 62)
        for number in range(63, 255):
            payload = f'x=UR{number}-1'
            with self.subTest(number=number):
                self.assertEqual(parse_payload_override(payload, arch=120).reg_num, number)
                with self.assertRaisesRegex(ValueError, 'out of range'):
                    parse_payload_override(payload, arch=90)
        for arch in SUPPORTED_ARCHS:
            for register in ('UR255', 'R255'):
                with self.assertRaisesRegex(ValueError, 'out of range'):
                    parse_payload_override(f'x={register}', arch=arch)

    def test_sm120_high_ur_effects_follow_the_visible_life_columns(self) -> None:
        ugpr_header = ' # ' + ' '.join(str(index) for index in range(63))
        listing = ('\n.section .text.kernel,\n// | GPR | UGPR |\n'
                   f'// | # 0|{ugpr_header}|\n'
                   f'/*0000*/ MOV R0, UR254; // |   ^|{" " * len(ugpr_header)}|\n')
        image = Mock(spec=Cubin, arch=120, text=bytes(16), kernel='kernel')
        image.indirect_targets.return_value = {}
        instruction, = parse_life_listing(image, listing)
        self.assertEqual(instruction.reads, {'UR254'})
        self.assertEqual(instruction.writes, {'R0', 'UR254'})
        # A missing effect for a displayed UR still fails validation.
        with self.assertRaisesRegex(ValueError, 'omits an explicit operand'):
            parse_life_listing(image, listing.replace('UR254;', 'UR62;'))
        image.arch = 90
        with self.assertRaisesRegex(ValueError, 'omits an explicit operand'):
            parse_life_listing(image, listing)

    def test_line_resolver_uses_selected_image_arch(self) -> None:
        listing = (
            '.section .text.kernel_extra,"ax"\n/*0000*/ NOP ;\n'
            '.section .text.kernel,"ax"\n.sectioninfo @"SHI_REGISTERS=8"\n.text.kernel:\n'
            '//## File "/work/kernel.cu", line 12\n/*0000*/ NOP ;\n'
        )
        with TemporaryDirectory() as directory:
            cubin = Path(directory) / 'U.cubin'
            cubin.touch()
            point = parse_point_spec('tile=kernel.cu:12', 'mark')
            with (patch('aiket.lines.Cubin.parse') as parse,
                  patch('aiket.lines.line_info_listing', return_value=listing)):
                parse.return_value.text = bytes(16)
                parse.return_value.arch = 120
                plan = resolve_line_sites(cubin, kernel='kernel', points=[point], payload_overrides=['tile=UR254-1'])
                sites = plan['sites']
                assert isinstance(sites, list)
                self.assertEqual((sites[0]['payload_ur'], sites[0]['payload_addend']), (254, -1))
                parse.return_value.arch = 90
                with self.assertRaisesRegex(ValueError, 'SM90'):
                    resolve_line_sites(cubin, kernel='kernel', points=[point], payload_overrides=['tile=UR254-1'])
