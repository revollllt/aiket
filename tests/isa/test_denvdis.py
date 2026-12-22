"""Machine descriptions, trace fields and offline register comparisons."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from aiket.analysis.decode import Capture
from aiket.isa.flow import control_flow
from aiket.isa import Control, Instruction
from aiket.isa.denvdis import matching_forms
from aiket.isa.emit import encode_elect, encode_uldc_u64
from aiket.isa.lineinfo import instruction_form
from aiket.isa.operands import decode_register_instruction
from aiket.instrumentation.standalone import instruction_table
from tools.generate_isa import descriptions, encoding, generate
from tools.verify_isa import OperandModel, compare_effects


class MachineDescriptionTests(unittest.TestCase):
    def test_generator_preserves_bindings_split_fields_and_competing_forms(self) -> None:
        # Small synthetic MD. The physical Rd slot binds a uniform destination.
        source = """Modes "FIRST"=1 , "SECOND"=2;
CLASS "uniform"
FORMAT Opcode /Modes:mode UniformRegister:URd
CONDITIONS
OPCODES
    S2UR = 0b100111000011;
ENCODING
BITS_13_91_91_11_0_opcode=Opcode;
BITS_8_23_16_Rd=URd;
BITS_2_80_80_76_76_scale=fmt;
BITS_2_73_72_select=mode;
BITS_1_81_81_flag=1;
"""
        enums, forms = descriptions(source)
        mask, value, layout, selectors = encoding('uniform', forms['uniform'], enums)
        self.assertEqual((mask, value), (1 << 81, 1 << 81))
        self.assertEqual(selectors, ((72, 3, (1, 2)),))
        self.assertEqual(layout, ((16, 23, 'URd'), (72, 73, 'mode'), (76, 76, 'fmt[0]'),
                                  (80, 80, 'fmt[1]'), (81, 81, 'fixed')))
        alternate = source[source.index('CLASS "'):].replace('"uniform"', '"alternate"')
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'sm90_1.txt').write_text(source + 'ALTERNATE ' + alternate)
            (root / 'sm120_1.txt').write_text(source)
            result = generate(root)
        self.assertEqual(result.count(repr(layout)), 1)
        self.assertEqual(result.count("'uniform'"), 2)
        self.assertEqual(result.count("'alternate'"), 1)

    def test_opcode_extension_and_sparsity_select_the_hgmma_operands(self) -> None:
        dense = 0x000fe8000c7018ff01e00000301879f0
        sparse = dense | (1 << 73)
        self.assertEqual(matching_forms(120, dense, 'HGMMA'), ())
        self.assertEqual(matching_forms(90, dense ^ (1 << 91), 'HGMMA'), ())
        name, fields = instruction_form(90, dense, 'HGMMA.64x128x16.F32.BF16')
        self.assertEqual(name, 'hgmma_URa_Rc_')
        self.assertIn((29, 'Descriptor UR'), fields)
        self.assertNotIn((47, 'GPR E'), fields)
        name, fields = instruction_form(90, sparse, 'HGMMA.SP')
        self.assertEqual(name, 'hgmma_sparse_URa_Rc_')
        self.assertIn((47, 'GPR E'), fields)

    def test_mufu_enum_and_elect_alias_do_not_depend_on_order(self) -> None:
        rcp = 0x002e6200000010000000000000007308
        self.assertEqual(instruction_form(90, rcp, 'MUFU.RCP R0, R0')[0], 'mufu__RRR_RR')
        self.assertEqual(instruction_form(90, rcp | (1 << 72), 'MUFU.RCP.F16 R0, R0')[0], 'mufu_fp16__RR')
        self.assertEqual(instruction_form(90, rcp | (3 << 72), 'MUFU.RCP R0, R0'), ('unmatched', ()))
        elect = encode_elect(1, Control(), arch=90)
        self.assertEqual(instruction_form(90, elect, 'ELECT P1, URZ, ~URZ'), ('ambiguous', ()))

    def test_byte_offset_and_uniform_destination_follow_the_target(self) -> None:
        for arch, mnemonic, ur_high, offset_low in ((90, 'ULDC', 21, 38), (120, 'LDCU', 23, 37)):
            word = encode_uldc_u64(4, 0x358, Control(), arch=arch)
            name, fields = instruction_form(arch, word, f'{mnemonic}.64 UR4, c[0x0][0x358]')
            self.assertIn((ur_high, 'Destination UR'), fields)
            pos = fields.index((53, 'Byte offset'))
            self.assertEqual(fields[pos - 1][0] + 1, offset_low)
            self.assertEqual((word & ((1 << 54) - 1)) >> offset_low, 0x358)

    def test_inspector_splits_saved_layouts_only_in_the_export(self) -> None:
        add = decode_register_instruction(0, 0x000fe40007f5e0ff000000125f397210, 'IADD3 R57, P2, R95, R18, RZ')
        # Match the first instruction's control fields so the old layout is shared.
        carry = decode_register_instruction(16, add.control.apply(0x000fc400017fe42000000013213c7210),
                                            'IADD3.X R60, R33, R19, R32, P2, !PT')
        rows = [add, carry]
        table = instruction_table(rows, control_flow(rows), '', 'kernel', 90)
        capture = Capture(Path('trace.bin'), {'arch': 90, 'sass': table}, {})
        saved = cast(dict[str, object], table['encoding'])
        self.assertEqual(len(cast(list[object], saved['forms'])), 1)
        machine = capture.machine_fields(table)
        assert machine is not None
        forms = cast(list[tuple[str, tuple[tuple[int, str], ...]]], machine['forms'])
        self.assertEqual(machine['indices'], {0: 0, 16: 1})
        self.assertEqual([name for name, fields in forms], ['iadd3_noimm__RRR_RRR', 'iadd3_x_noimm__RRR_RRR'])
        self.assertEqual(table['definitions'], {16: {'P2': 0}})
        self.assertIn((89, 'Pp'), forms[1][1])
        self.assertEqual(len(cast(list[object], saved['forms'])), 1)
        legacy = {'version': 1, 'instructions': {0: 'NOP'}}
        self.assertIsNone(capture.machine_fields(legacy))


class OperandComparisonTests(unittest.TestCase):
    def test_tma_coordinates_and_descriptors_are_all_inputs(self) -> None:
        source = """Dim "2D"=1 , "4D"=3;
CLASS "utmaldg__UUU_desc"
FORMAT UniformPredicate(UPT):UPg Opcode /Dim:dim
[ UniformRegister:URb ], [ UniformRegister:URa ], desc[ UniformRegister:URe ]
PREDICATES
 ILABEL_URb_SIZE = 128 + ((dim == `Dim@"4D") * 64);
 ILABEL_URa_SIZE = 64;
 ILABEL_URe_SIZE = 64;
"""
        model = OperandModel(90, source)
        word = 0x0003e2000801900000001218100075b4  # UTMALDG.4D [UR24], [UR16], desc[UR18]
        (name, layout), = matching_forms(90, word, 'UTMALDG')
        expected = {'UR24', 'UR25', 'UR26', 'UR27', 'UR28', 'UR29', 'UR16', 'UR17', 'UR18', 'UR19'}
        self.assertEqual(model.effects(word, name, layout), (expected, set()))

    def test_copy_descriptor_uses_the_format_bank_even_when_static_text_is_unsupported(self) -> None:
        source = """CLASS "ldgsts__desc_RRU"
FORMAT Predicate(PT):Pg Opcode
[Register:Rb], desc[UniformRegister:Ra_URc][Register:Ra], Predicate(PT):Pnz
PREDICATES
 ILABEL_Rb_SIZE = 32;
 ILABEL_Ra_URc_SIZE = 64;
 ILABEL_Ra_SIZE = 64;
"""
        word = 0x000fe2000b981806008008000a1d7fae
        text = 'LDGSTS.E.BYPASS.128 [R29+0x800], desc[UR6][R10.64+-0x800]'
        native = Instruction(0, word, text, frozenset({'R29', 'UR6', 'UR7', 'R10', 'R11'}), frozenset(),
                             None, None, 'fallthrough', 'LDGSTS.E.BYPASS.128')
        result = compare_effects(OperandModel(120, source), [native])
        self.assertEqual(result['counts'], {'matched': 1, 'native': 1})
        self.assertEqual(result['differences'], [])
        self.assertIn('0x0', cast(dict[str, str], result['static_unsupported']))

    def test_uniform_encoding_63_has_different_effects_per_target(self) -> None:
        source = """CLASS "s2ur_"
FORMAT UniformPredicate(UPT):UPg Opcode UniformRegister:URd
PREDICATES
 IDEST_SIZE = 32;
"""
        word = 0x000f22000000880000000000003f79c3
        for arch, expected in [(90, set()), (120, {'UR63'})]:
            model = OperandModel(arch, source)
            (name, layout), = matching_forms(arch, word, 'S2UR')
            self.assertEqual(model.effects(word, name, layout), (set(), expected))
            self.assertIsNone(model.effects(word, 'unreviewed', layout))

    def test_wrong_width_is_reported_without_changing_the_reference(self) -> None:
        source = """Width "short"=0 , "long"=1;
CLASS "cs2r_"
FORMAT Predicate(PT):Pg Opcode /Width:sz Register:Rd
PREDICATES
 IDEST_SIZE = 32 + ((sz==`Width@short))*32;
"""
        clock = decode_register_instruction(0, 0x000fc800000050000000000000077805, 'CS2R.32 R7, SR_CLOCKLO')
        user = decode_register_instruction(16, 0, 'MOV R1, R8')
        result = compare_effects(OperandModel(90, source), [clock, user])
        differences = cast(list[dict[str, object]], result['differences'])
        self.assertEqual([(d['reference'], d['extra_writes']) for d in differences],
                         [('native', ['R8']), ('static', ['R8'])])
        self.assertEqual(result['changed'], {'register_definitions': ['0x10'], 'register_liveness': ['0x0']})
        self.assertEqual(clock.writes, {'R7'})
