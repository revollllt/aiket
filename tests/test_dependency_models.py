"""Critical analysis regressions; synthetic listings do not certify native SASS."""
from __future__ import annotations

import unittest
import struct
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from dataclasses import replace

from aiket import optimize, read_plan
from aiket.flow import control_flow, register_liveness, store_retirement_frontier
from aiket.elf import Cubin, NvAttribute, Section, encode_attributes
from aiket.restore import Site, restore_original_compute
from aiket.hazards import pending_register_holds, pending_tensor_holds, tensor_fence_uses
from aiket.operands import decode_register_instruction, parse_life_listing
from aiket.roles import apply_quota_edits, register_budgets, unused_gprs, warp_lifetime_accesses
from aiket.native import carried_address_lifetime
from aiket.isa.sm90 import Control, Instruction, branch_target, relocate_branch


def instruction(pc: int, text: str, *, control: Control = Control(stall=1),
                target: int | None = None) -> Instruction:
    """Join test listing effects with real control fields, not a CUDA assembler."""
    word = (7 << 12) | 0x918
    if target is not None:
        body = text.split(maxsplit=1)[1] if text.startswith('@') else text
        opcode = 0x945 if body.startswith('BSSY ') else 0x947
        word = relocate_branch((7 << 12) | opcode, pc, pc, target)
    else:
        pass
    return decode_register_instruction(pc, control.apply(word), text)




class DependencyModelTests(unittest.TestCase):
    def test_role_lifetimes_keep_shared_accesses_and_unspecified_loops(self) -> None:
        rows = [instruction(0x00, '@P0 BRA role', target=0x40),
                instruction(0x10, 'MOV R8, 0x1'),
                instruction(0x20, '@P1 BRA loop', target=0x10),
                instruction(0x30, 'BRA shared', target=0x60),
                instruction(0x40, 'MOV R9, 0x1'),
                instruction(0x50, 'BRA shared', target=0x60),
                instruction(0x60, 'MOV R11, 0x1'), instruction(0x70, 'EXIT')]
        lifetimes = warp_lifetime_accesses(rows, {'block_threads': 64,
            'branch_choices_by_warp': {'0': {'0': [0x10]}, '1': {'0': [0x40]}}})
        self.assertEqual(lifetimes.possible_warps_by_pc[0x60], {0, 1})
        self.assertTrue({'R8', 'R11', 'P1'} <= lifetimes.lifetime_accesses_by_pc[0x10])
        self.assertNotIn('R9', lifetimes.lifetime_accesses_by_pc[0x10])
        self.assertNotIn(8, unused_gprs(lifetimes.lifetime_accesses_by_pc[0x10], set(), 24))
        self.assertNotIn(11, unused_gprs(lifetimes.lifetime_accesses_by_pc[0x40], set(), 24))

    def test_quota_edits_update_raw_and_text_without_mutating_true_U(self) -> None:
        original = replace(instruction(0, 'USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xf0'),
                           word=0x000e640008000600000000f0000079c8)
        rows = [original, instruction(0x10, 'PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0'),
                instruction(0x20, '@!P0 BRA retry', target=0),
                instruction(0x30, 'MOV R200, 0x1'), instruction(0x40, 'EXIT')]
        edited = apply_quota_edits(rows, [{'pc': 0, 'original_count': 240, 'register_count': 232}])
        self.assertEqual(edited[0].text, 'USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xe8')
        self.assertEqual((edited[0].word >> 32) & 255, 232)
        self.assertEqual(Control.from_word(edited[0].word), Control.from_word(original.word))
        self.assertEqual(register_budgets(edited, 168).guaranteed_caps[0x30], 232)
        self.assertEqual(rows[0].text, 'USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xf0')
        self.assertEqual((rows[0].word >> 32) & 255, 240)

    def test_quota_shrink_rejects_new_tail_without_tightening_unchanged_entry(self) -> None:
        quota = replace(instruction(0x10, 'USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xf0'),
                        word=0x000e640008000600000000f0000079c8)
        rows = [instruction(0, 'MOV R126, 0x1'), quota,
                instruction(0x20, 'PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0'),
                instruction(0x30, '@!P0 BRA retry', target=0x10),
                instruction(0x40, 'MOV R158, 0x1'), instruction(0x50, 'EXIT')]
        edited = apply_quota_edits(rows, [{'pc': 0x10, 'original_count': 240, 'register_count': 160}])
        budgets = register_budgets(edited, 128, reference_instructions=rows)
        self.assertEqual(budgets.cap_pairs[0], {(128, 128)})
        self.assertEqual(budgets.cap_pairs[0x40], {(240, 160)})
        bodies = [('.text.kernel', bytes(96)), ('.nv.info.kernel', b''),
                  ('.nv.constant0.kernel', b''), ('.symtab', bytes(24))]
        sections = [Section(0, 1, 0, 0, 0, len(body), 0, 0, 1, 0, body, name)
                    for name, body in bodies]
        image = Cubin(original=b'synthetic', kernel='kernel', sections=sections,
                      text_index=0, info_index=1, constant_index=2, symbol_table_index=3,
                      symbol_index=0, arch=90, register_count=128,
                      parameter_base=0, parameter_size=0, shared_size=0)
        marked = [instruction(0, '@P0 STS [UR3], R4')]
        # Stop after this validation boundary. The deliberately absent source
        # site distinguishes an accepted prefix from the rejected tail below.
        site = Site(0x1000, 0, 0, None, 'Unresolved source site')
        for requested, message in [(160, 'outside the examined SM90 prefix'),
                                   (168, 'Provide source-qualified points')]:
            with (patch('aiket.restore.parse_life_listing', side_effect=[rows, marked]),
                  patch('aiket.restore.native_election_form', return_value=0x380000000000000003f782f)):
                with self.assertRaisesRegex(ValueError, message):
                    restore_original_compute(image, '', image, '', [site], native_effects=True,
                        quota_edits=[{'pc': 0x10, 'original_count': 240, 'register_count': requested}])

    def test_carried_address_rejects_release_reacquire_despite_owned_endpoints(self) -> None:
        rows = [instruction(0, 'NOP'), instruction(0x10, '@P0 BRA poll', target=0x10),
                instruction(0x20, 'NOP'), instruction(0x30, 'EXIT')]
        successors = control_flow(rows)
        self.assertEqual(carried_address_lifetime({row.pc: row for row in rows}, successors,
                         {row.pc: 64 for row in rows}, 0, 0x20, 40, {0, 0x20}), {0, 0x10, 0x20})
        released = [instruction(0, 'NOP'),
                    instruction(0x10, 'USETMAXREG.DEALLOC.CTAPOOL 0x18'),
                    instruction(0x20, 'USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x40'),
                    instruction(0x30, 'NOP'), instruction(0x40, 'EXIT')]
        with self.assertRaisesRegex(ValueError, 'quota transition'):
            carried_address_lifetime({row.pc: row for row in released}, control_flow(released),
                {0: 64, 0x10: 64, 0x20: 24, 0x30: 64, 0x40: 64}, 0, 0x30, 40, {0, 0x30})

    def test_native_bank_effects_protect_implicit_five_D_TMA_operands(self) -> None:
        # Actual observed 5D load: UR8..14 plus descriptor UR16/17. The text
        # names only UR8/16; all nine source operands need the existing hold.
        header = [' # 0 1 2', ' # 0', ' # ' + ' '.join(map(str, range(18))), ' # 0']
        banks = [list(' ' * len(bank)) for bank in header]
        import re
        columns = {int(match[0]): match.end() - 1 for match in re.finditer(r'\d+', header[2])}
        for register in [*range(8, 15), 16, 17]:
            banks[2][columns[register]] = 'v'
        listing = ('\n.section .text.kernel,\n// | GPR | PRED | UGPR | UPRED |\n// |'
                   + '|'.join(header) + '|\n/*0000*/ UTMALDG.5D [UR8], [UR16]; // |'
                   + '|'.join(''.join(bank) for bank in banks) + '|\n')
        word = 20201282443534993952241305056736692
        bodies = [('.text.kernel', word.to_bytes(16, 'little')), ('.nv.info.kernel', b''),
                  ('.nv.constant0.kernel', b''), ('.symtab', bytes(24))]
        sections = [Section(0, 1, 0, 0, 0, len(body), 0, 0, 1, 0, body, name)
                    for name, body in bodies]
        image = Cubin(original=b'synthetic', kernel='kernel', sections=sections,
                      text_index=0, info_index=1, constant_index=2, symbol_table_index=3,
                      symbol_index=0, arch=90, register_count=32,
                      parameter_base=0, parameter_size=0, shared_size=0)
        rows = parse_life_listing(image, listing) + [instruction(0x10, 'EXIT')]
        self.assertIn((1, 'UR14'), pending_register_holds(rows)[0x10].reads)
        self.assertIn((1, 'UR17'), pending_register_holds(rows)[0x10].reads)

    def test_optimize_reads_source_sites_and_options_once(self) -> None:
        with patch.object(Path, 'read_text', autospec=True, return_value=(
            '{"kernel":"k","sites":[],"clock_policy":"unknown"}'
        )) as read:
            with self.assertRaisesRegex(ValueError, 'Unsupported clock_policy'):
                optimize(Path('U.cubin'), Path('M.cubin'), Path('sites.json'), Path('A.cubin'))
            read.assert_called_once_with(Path('sites.json'))

    def test_plan_register_growth_is_an_optional_nonnegative_integer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sites.json'
            path.write_text(json.dumps({'kernel': 'kernel', 'sites': []}))
            self.assertEqual(read_plan(path)[2], 0)
            path.write_text(json.dumps({'kernel': 'kernel', 'sites': [], 'extra_registers': 2}))
            self.assertEqual(read_plan(path)[2], 2)
            for value in (-1, 1.5, True, '2'):
                with self.subTest(value=value):
                    path.write_text(json.dumps({'kernel': 'kernel', 'sites': [], 'extra_registers': value}))
                    with self.assertRaisesRegex(ValueError, 'nonnegative integer'):
                        read_plan(path)

    def test_register_growth_respects_static_protocol_and_compiler_limit(self) -> None:
        bodies = [('.text.kernel', bytes(16)),
                  ('.nv.info.kernel', encode_attributes([NvAttribute(3, 0x1B, 16)])),
                  ('.nv.constant0.kernel', b''), ('.symtab', bytes(24))]
        sections = [Section(0, 1, 0, 0, 0, len(body), 0, 0, 1, 0, body, name)
                    for name, body in bodies]
        image = Cubin(original=b'synthetic', kernel='kernel', sections=sections,
                      text_index=0, info_index=1, constant_index=2,
                      symbol_table_index=3, symbol_index=0, arch=90,
                      register_count=16, parameter_base=0, parameter_size=0, shared_size=0)
        with patch('aiket.restore.parse_listing', return_value=[instruction(0, 'NOP')]):
            with self.assertRaisesRegex(ValueError, 'exceeds original MAXREG_COUNT'):
                restore_original_compute(image, '', image, '', [], extra_registers=1)
        with patch('aiket.restore.parse_listing', return_value=[
                instruction(0, 'USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xa0')]):
            with self.assertRaisesRegex(ValueError, 'requires static allocation'):
                restore_original_compute(image, '', image, '', [], extra_registers=1)

    def test_dead_payloads_with_reaching_definitions_survive_all_recorders(self) -> None:
        # R2/R3 are dead for original computation. The first recorder must
        # preserve its own R2 input and the later recorder's R3 input.
        original_rows = [instruction(0x00, 'MOV R2, 0x7'),
                         instruction(0x10, 'MOV R3, 0x9'),
                         instruction(0x20, 'MOV R10, 0x1'),
                         instruction(0x30, 'MOV R10, 0x2'),
                         instruction(0x40, 'EXIT')]
        marked_rows = [instruction(0x00, 'S2UR UR4, SR_CgaCtaId'),
                       replace(instruction(0x10, 'ELECT P0, URZ, PT'),
                               word=Control(stall=1).apply(0x380000000000000003f782f)),
                       instruction(0x20, 'CS2R.32 R8, SR_GLOBALTIMERLO'),
                       instruction(0x30, 'LOP3.LUT R8, R8, 0x1, RZ, 0xfc, !PT'),
                       instruction(0x40, 'ULEA UR3, UR4, 0x0, 0x18'),
                       instruction(0x50, '@P0 STS [UR3], R8'),
                       instruction(0x60, '@P0 STS [UR3+0x4], R2'),
                       instruction(0x70, 'PMTRIG 0x0')]
        marked_rows.extend(replace(row, pc=row.pc + 0x60) for row in marked_rows[2:])
        parameter_info = encode_attributes([NvAttribute(4, 0x0A, bytes(8)),
                                            NvAttribute(3, 0x19, 0)])
        resources = encode_attributes([NvAttribute(4, 0x2F, struct.pack('<II', 0, 16))])
        images: list[Cubin] = []
        for rows in (original_rows, marked_rows):
            bodies = [('.text.kernel', b''.join(row.word.to_bytes(16, 'little') for row in rows)),
                      ('.nv.info.kernel', parameter_info), ('.nv.constant0.kernel', b''),
                      ('.symtab', bytes(24)), ('.nv.info', resources)]
            sections = [Section(0, 1, 0, 0, 0, len(body), 0, 0, 1, 0, body, name)
                        for name, body in bodies]
            images.append(Cubin(original=b'synthetic', kernel='kernel', sections=sections,
                                text_index=0, info_index=1, constant_index=2,
                                symbol_table_index=3, symbol_index=0, arch=90,
                                register_count=16, parameter_base=0, parameter_size=0,
                                shared_size=0))
        sites = [Site(original_pc=0x20, template_start=0x20, template_end=0x70,
                      payload_register=2, payload_definition_pc=0x00,
                      meaning='Record the original value of R2 after its last compute use'),
                 Site(original_pc=0x30, template_start=0x80, template_end=0xD0,
                      payload_register=3, payload_definition_pc=0x10,
                      meaning='Record the original value of R3 after its last compute use')]
        # Isolate ELF serialization; the real allocation, definition proof,
        # native-template rewrite and emitted instruction stream still run.
        with (patch('aiket.restore.parse_listing', side_effect=[original_rows, marked_rows]),
              patch.object(Cubin, 'parse', return_value=images[1]),
              patch.object(Cubin, 'to_bytes', return_value=b'synthetic candidate')):
            _, report = restore_original_compute(images[0], '', images[1], '', sites)
        self.assertTrue({'R2', 'R3'}.isdisjoint(register_liveness(original_rows)[0x20]))
        self.assertNotIn(report['sites'][0]['scratch'], {2, 3})
        self.assertNotEqual(report['sites'][1]['scratch'], 3)
        self.assertEqual(report['sites'][0]['payload_definition_pc'], 0x00)
        self.assertEqual(report['sites'][1]['payload_definition_pc'], 0x10)

    def test_locally_dead_writers_and_readers_are_not_unused_scratch(self) -> None:
        rows = [instruction(0, 'MOV R4, 0x1'), instruction(0x10, 'FFMA R8, R4, R6, R7'),
                instruction(0x20, 'NOP'), instruction(0x30, 'EXIT')]
        self.assertFalse({'R4', 'R8'} & register_liveness(rows)[0x20])
        used = set().union(*(row.reads | row.writes for row in rows))
        registers = unused_gprs(used, {'R15'}, 16)
        self.assertFalse({1, 4, 8, 15} & set(registers))
        self.assertIn(13, registers)
        self.assertNotIn(14, registers)
        self.assertNotIn(16, registers)

    def test_nominal_allocation_tail_is_not_unused_scratch(self) -> None:
        # Real clean H20 count240 and H100 quota160 witnesses reject these
        # indices even when no original instruction otherwise uses them.
        self.assertIn(236, unused_gprs(set(), set(), 240))
        self.assertFalse({238, 239} & set(unused_gprs(set(), set(), 240)))
        self.assertIn(157, unused_gprs(set(), set(), 160))
        self.assertFalse({158, 159} & set(unused_gprs(set(), set(), 160)))

    def test_pending_tail_store_retires_before_register_release(self) -> None:
        for release in ('USETMAXREG.DEALLOC.CTAPOOL 0x20', '@P0 USETMAXREG.DEALLOC.CTAPOOL 0x20'):
            with self.subTest(release=release):
                rows = [instruction(0, 'NOP'),
                        instruction(0x10, 'USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xa0'),
                        instruction(0x20, release), instruction(0x30, 'EXIT')]
                frontier, probes = store_retirement_frontier(
                    {row.pc: row for row in rows}, control_flow(rows), 0, {'R158'}, 2, {0})
                self.assertEqual(frontier, {0x20})
                self.assertEqual(probes, set())

    def test_allocation_success_not_a_request_grants_the_tail_prefix(self) -> None:
        rows = [instruction(0x00, 'USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xa0'),
                instruction(0x10, 'PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0'),
                instruction(0x20, '@!P0 BRA 0x0', target=0), instruction(0x30, 'NOP'),
                instruction(0x40, 'USETMAXREG.DEALLOC.CTAPOOL 0x20'),
                instruction(0x50, 'NOP'), instruction(0x60, 'EXIT')]
        caps = register_budgets(rows, 128)
        self.assertEqual(caps.possible_caps[0x30], frozenset({160}))
        self.assertEqual(caps.guaranteed_caps[0x50], 32)
        unchecked = rows[:2] + [instruction(0x20, 'NOP')] + rows[3:]
        self.assertEqual(register_budgets(unchecked, 128).guaranteed_caps[0x30], 128)




    def test_reused_bssy_binding_does_not_create_a_false_backedge(self) -> None:
        rows = [instruction(0x00, 'BSSY B0, 0x30', target=0x30),
                instruction(0x10, 'NOP'), instruction(0x20, 'BSYNC B0'),
                instruction(0x30, 'BSSY B0, 0x70', target=0x70),
                instruction(0x40, 'NOP'), instruction(0x50, 'BSYNC B0'),
                instruction(0x60, 'NOP'), instruction(0x70, 'EXIT')]
        successors = control_flow(rows)
        self.assertEqual(successors[0x20], {0x30})
        self.assertEqual(successors[0x50], {0x60, 0x70})
        # A conditional bind leaves an actual path with no reconvergence
        # binding; accepting it as the unconditional case is unsafe.
        unbound = [instruction(0x00, '@P0 BSSY B0, 0x30', target=0x30),
                   instruction(0x10, 'NOP'), instruction(0x20, 'BSYNC B0'),
                   instruction(0x30, 'EXIT')]
        with self.assertRaisesRegex(ValueError, 'Unresolved BSYNC'):
            control_flow(unbound)

    def test_predicated_definition_keeps_the_old_value_live(self) -> None:
        consumer = instruction(0x10, 'FFMA R8, R4, R7, R6')
        exit_instruction = instruction(0x20, 'EXIT')
        conditional = [instruction(0x00, '@P0 MOV R4, 0x1'), consumer, exit_instruction]
        unconditional = [instruction(0x00, 'MOV R4, 0x1'), consumer, exit_instruction]
        self.assertTrue({'P0', 'R4', 'R6', 'R7'} <= register_liveness(conditional)[0])
        self.assertNotIn('R4', register_liveness(unconditional)[0])

    def test_register_overwrite_and_predicated_wait_do_not_retire_holds(self) -> None:
        wait_mask = (1 << 2) | (1 << 3)
        rows = [instruction(0x00, '@P2 STG.E [RZ.U32+UR0], R4',
                            control=Control(stall=1, read_barrier=2)),
                instruction(0x10, 'LDG.E.64 R8, [R12.64]',
                            control=Control(stall=1, write_barrier=3)),
                instruction(0x20, '@P0 NOP', control=Control(stall=1, wait_mask=wait_mask)),
                instruction(0x30, 'MOV R4, 0x1'),
                instruction(0x40, 'NOP', control=Control(stall=1, wait_mask=wait_mask)),
                instruction(0x50, 'EXIT')]
        holds = pending_register_holds(rows)
        expected_reads = frozenset((2, register) for register in ('P2', 'R4', 'UR0', 'UR1'))
        expected_writes = frozenset({(3, 'R8'), (3, 'R9')})
        self.assertEqual(holds[0x20].reads, expected_reads)
        self.assertEqual(holds[0x20].writes, expected_writes)
        self.assertEqual(holds[0x40].reads, expected_reads)
        self.assertEqual(holds[0x40].writes, expected_writes)
        self.assertEqual(holds[0x50].reads | holds[0x50].writes, frozenset())

    def test_tensor_initializer_outputs_survive_partial_wait_and_need_fence_protection(self) -> None:
        rows = [instruction(0x00, 'WARPGROUP.ARRIVE'),
                instruction(0x10, 'HGMMA.64x64x16.F32.BF16 R24, gdesc[UR4], RZ, !UPT, gsb0'),
                instruction(0x20, 'WARPGROUP.DEPBAR.LE gsb0, 0x1'),
                instruction(0x30, 'NOP'),
                instruction(0x40, 'WARPGROUP.DEPBAR.LE gsb0, 0x0'),
                instruction(0x50, 'EXIT')]
        holds = pending_tensor_holds(rows)
        accumulators = {f'R{register}' for register in range(24, 56)}
        self.assertTrue(accumulators | {'UR4', 'UR5', 'UR6', 'UR7'} <= holds[0x30].committed)
        self.assertEqual(holds[0x50].open | holds[0x50].committed, frozenset())
        # Initializing MMA does not read old accumulators, but its outputs
        # still cannot become scratch after the original register fence.
        self.assertNotIn('R24', register_liveness(rows)[0x10])
        protected = tensor_fence_uses(rows)
        self.assertTrue(accumulators <= protected[0x10])
        self.assertEqual(protected[0x00], frozenset())
        used = set().union(*(row.reads | row.writes for row in rows))
        self.assertNotIn(55, unused_gprs(used, set(), 64))

    def test_unmodeled_tensor_reduction_is_rejected(self) -> None:
        # A real remaining input family, not a misspelled imaginary opcode.
        with self.assertRaisesRegex(ValueError, 'Unsupported predicate/control semantics'):
            instruction(0, 'UTMAREDG.4D [UR4], [UR8]')

    def test_backward_branch_relocation_preserves_non_address_fields(self) -> None:
        # One observed BRA word; no external native image or SDK is required.
        original_word = 0x000FEA000383FFFFFFFFFFD8002C0947
        self.assertEqual(branch_target(original_word, 0x6570), 0x3E30)
        moved = relocate_branch(original_word, 0x6570, 0x6600, 0x3F40)
        self.assertEqual(branch_target(moved, 0x6600), 0x3F40)
        displacement_mask = (255 << 16) | (((1 << 48) - 1) << 34)
        self.assertEqual(original_word & ~displacement_mask, moved & ~displacement_mask)
        with self.assertRaisesRegex(ValueError, '16-byte aligned'):
            relocate_branch(original_word, 0x6570, 0x6600, 0x3F41)

    def _synthetic_cubin(self, rows: list[object], register_count: int = 16) -> Cubin:
        parameter_info = encode_attributes([NvAttribute(4, 0x0A, bytes(8)),
                                            NvAttribute(3, 0x19, 0)])
        resources = encode_attributes([NvAttribute(4, 0x2F, struct.pack('<II', 0, register_count))])
        bodies = [('.text.kernel', b''.join(row.word.to_bytes(16, 'little') for row in rows)),
                  ('.nv.info.kernel', parameter_info), ('.nv.constant0.kernel', b''),
                  ('.symtab', bytes(24)), ('.nv.info', resources)]
        sections = [Section(0, 1, 0, 0, 0, len(body), 0, 0, 1, 0, body, name)
                    for name, body in bodies]
        return Cubin(original=b'synthetic', kernel='kernel', sections=sections,
                     text_index=0, info_index=1, constant_index=2,
                     symbol_table_index=3, symbol_index=0, arch=90,
                     register_count=register_count, parameter_base=0, parameter_size=0,
                     shared_size=0)

    def test_sm_clock_with_global_sync_anchor_restores_and_allocates_even_pair(self) -> None:
        original_rows = [instruction(0x00, 'MOV R2, 0x7'),
                         instruction(0x10, 'MOV R3, 0x9'),
                         instruction(0x20, 'MOV R10, 0x1'),
                         instruction(0x30, 'EXIT')]
        # Template 0 (0x20..0x90): clock-sync anchor (SR_CLOCKLO + 64-bit SR_GLOBALTIMER + two LOP3 mask/tag + STS.64)
        # Template 1 (0xA0..0xF0): SM-local clock point (SR_CLOCKLO + two LOP3 mask/tag + STS)
        marked_rows = [
            instruction(0x00, 'S2UR UR4, SR_CgaCtaId'),
            replace(instruction(0x10, 'ELECT P0, URZ, PT'),
                    word=Control(stall=1).apply(0x380000000000000003f782f)),
            instruction(0x20, 'CS2R.32 R8, SR_CLOCKLO'),
            instruction(0x30, 'CS2R R6, SR_GLOBALTIMERLO'),
            instruction(0x40, 'LOP3.LUT R8, R8, 0xffffffe0, RZ, 0xc0, !PT'),
            instruction(0x50, 'LOP3.LUT R8, R8, 0x1, RZ, 0xfc, !PT'),
            instruction(0x60, 'ULEA UR3, UR4, 0x0, 0x18'),
            instruction(0x70, '@P0 STS [UR3], R8'),
            instruction(0x80, '@P0 STS.64 [UR3+0x8], R6'),
            instruction(0x90, 'PMTRIG 0x0'),
            instruction(0xA0, 'CS2R.32 R8, SR_CLOCKLO'),
            instruction(0xB0, 'LOP3.LUT R8, R8, 0xffffffe0, RZ, 0xc0, !PT'),
            instruction(0xC0, 'LOP3.LUT R8, R8, 0x2, RZ, 0xfc, !PT'),
            instruction(0xD0, 'ULEA UR3, UR4, 0x0, 0x18'),
            instruction(0xE0, 'STS [UR3], R8'),
            instruction(0xF0, 'PMTRIG 0x0'),
        ]
        orig_img = self._synthetic_cubin(original_rows)
        mark_img = self._synthetic_cubin(marked_rows)
        sites = [
            Site(original_pc=0x10, template_start=0x20, template_end=0x90,
                 payload_register=None, meaning='Entry SM+global clock sync anchor',
                 clock_domain='sync'),
            Site(original_pc=0x20, template_start=0xA0, template_end=0xF0,
                 payload_register=None, meaning='Inner SM-local event',
                 clock_domain='sm'),
        ]
        with (patch('aiket.restore.parse_listing', side_effect=[original_rows, marked_rows]),
              patch.object(Cubin, 'parse', return_value=mark_img),
              patch.object(Cubin, 'to_bytes', return_value=b'synthetic candidate')):
            _, report = restore_original_compute(orig_img, '', mark_img, '', sites)
        sync_report, sm_report = report['sites']
        self.assertEqual(sync_report['clock_domain'], 'sync')
        self.assertEqual(sync_report['clock_source_register'], 'SR_CLOCKLO+SR_GLOBALTIMER')
        gt_pair = sync_report['sync_globaltimer_registers']
        self.assertIsNotNone(gt_pair)
        self.assertEqual(gt_pair[0] % 2, 0)
        self.assertEqual(gt_pair[1], gt_pair[0] + 1)
        self.assertNotIn(sync_report['scratch'], set(gt_pair))
        self.assertEqual(sm_report['clock_domain'], 'sm')
        self.assertEqual(sm_report['clock_source_register'], 'SR_CLOCKLO')
        self.assertIsNone(sm_report['sync_globaltimer_registers'])
        self.assertEqual(report['clock_summary']['policy'], 'sm_first')
        self.assertEqual(report['clock_summary']['sync_anchor_sites'], [0x10])
        self.assertEqual(report['clock_summary']['sm_clock_sites'], [0x20])
        self.assertTrue(report['clock_summary']['requires_offline_sync'])

    def test_sm_clock_without_sync_anchor_rejected_by_sm_first_policy(self) -> None:
        original_rows = [instruction(0x00, 'MOV R2, 0x7'), instruction(0x10, 'EXIT')]
        marked_rows = [
            instruction(0x00, 'S2UR UR4, SR_CgaCtaId'),
            replace(instruction(0x10, 'ELECT P0, URZ, PT'),
                    word=Control(stall=1).apply(0x380000000000000003f782f)),
            instruction(0x20, 'CS2R.32 R8, SR_CLOCKLO'),
            instruction(0x30, 'LOP3.LUT R8, R8, 0x2, RZ, 0xfc, !PT'),
            instruction(0x40, 'ULEA UR3, UR4, 0x0, 0x18'),
            instruction(0x50, 'STS [UR3], R8'),
            instruction(0x60, 'PMTRIG 0x0'),
        ]
        orig_img = self._synthetic_cubin(original_rows)
        mark_img = self._synthetic_cubin(marked_rows)
        sites = [Site(original_pc=0x00, template_start=0x20, template_end=0x60,
                      payload_register=None, meaning='Uncalibrated SM clock site')]
        with (patch('aiket.restore.parse_listing', side_effect=[original_rows, marked_rows]),
              patch.object(Cubin, 'parse', return_value=mark_img)):
            with self.assertRaisesRegex(ValueError, 'requires at least one global-timer sync anchor'):
                restore_original_compute(orig_img, '', mark_img, '', sites, clock_policy='sm_first')
        with (patch('aiket.restore.parse_listing', side_effect=[original_rows, marked_rows]),
              patch.object(Cubin, 'parse', return_value=mark_img)):
            with self.assertRaisesRegex(ValueError, 'clock_policy=global_only rejects'):
                restore_original_compute(orig_img, '', mark_img, '', sites, clock_policy='global_only')
        with (patch('aiket.restore.parse_listing', side_effect=[original_rows, marked_rows]),
              patch.object(Cubin, 'parse', return_value=mark_img),
              patch.object(Cubin, 'to_bytes', return_value=b'synthetic candidate')):
            _, report = restore_original_compute(orig_img, '', mark_img, '', sites,
                                                 clock_policy='sm_uncalibrated')
        self.assertEqual(report['clock_summary']['sm_clock_sites'], [0x00])

    def test_split_globaltimer_sync_anchor_and_s2r_sm_clock(self) -> None:
        original_rows = [instruction(0x00, 'MOV R2, 0x1'), instruction(0x10, 'EXIT')]
        marked_rows = [
            instruction(0x00, 'S2UR UR4, SR_CgaCtaId'),
            replace(instruction(0x10, 'ELECT P0, URZ, PT'),
                    word=Control(stall=1).apply(0x380000000000000003f782f)),
            instruction(0x20, 'S2R R8, SR_CLOCKLO'),
            instruction(0x30, 'CS2R.32 R6, SR_GLOBALTIMERLO'),
            instruction(0x40, 'CS2R.32 R7, SR_GLOBALTIMERHI'),
            instruction(0x50, 'LOP3.LUT R8, R8, 0x1, RZ, 0xfc, !PT'),
            instruction(0x60, 'ULEA UR3, UR4, 0x0, 0x18'),
            instruction(0x70, '@P0 STS [UR3], R8'),
            instruction(0x80, '@P0 STS.64 [UR3+0x8], R6'),
            instruction(0x90, 'PMTRIG 0x0'),
        ]
        orig_img = self._synthetic_cubin(original_rows)
        mark_img = self._synthetic_cubin(marked_rows)
        sites = [Site(original_pc=0x00, template_start=0x20, template_end=0x90,
                      payload_register=None, meaning='Split LO/HI sync anchor')]
        with (patch('aiket.restore.parse_listing', side_effect=[original_rows, marked_rows]),
              patch.object(Cubin, 'parse', return_value=mark_img),
              patch.object(Cubin, 'to_bytes', return_value=b'synthetic candidate')):
            _, report = restore_original_compute(orig_img, '', mark_img, '', sites)
        site_report = report['sites'][0]
        self.assertEqual(site_report['clock_domain'], 'sync')
        self.assertEqual(site_report['clock_source_register'], 'SR_CLOCKLO+SR_GLOBALTIMERLO/HI')
        gt_pair = site_report['sync_globaltimer_registers']
        self.assertEqual(gt_pair[0] % 2, 0)
        self.assertEqual(gt_pair[1], gt_pair[0] + 1)

    def test_aiket_clock_sync_calibrates_dvfs_and_wrap(self) -> None:
        from aiket.clock_sync import AnchorCalibrator, ClockAnchor, calibrate_decoded_results

        cal = AnchorCalibrator([
            ClockAnchor(sm_clock=0xFFFF_F000, global_ns=1_000_000),
            ClockAnchor(sm_clock=0x0000_1000, global_ns=1_004_096),  # 0.5 ns/cycle
            ClockAnchor(sm_clock=0x0000_3000, global_ns=1_012_288),  # 1.0 ns/cycle after DVFS
        ])
        self.assertEqual(cal.to_global_ns(0x0000_0000), 1_002_048)
        self.assertEqual(cal.to_global_ns(0x0000_2000), 1_008_192)
        results = {
            'stringTable': ['__iket_clock_sync', 'mma'],
            'locationTable': [{'warpId': 0, 'smId': 0}],
            'launches': [{
                'kernelName': 'k',
                'warpLifetimes': [{'locIdx': 0, 'startTs': 0xFFFF_F000, 'endTs': 0x0000_3000}],
                'ranges': [{'startTs': 0x0000_0000, 'endTs': 0x0000_2000, 'rangeNameIdx': 1,
                            'rangeScope': 0, 'warpLocIdxs': [0]}],
                'markers': [
                    {'eventNameIdx': 0, 'locIdx': 0, 'ts': 0xFFFF_F000, 'payload': 1_000_000},
                    {'eventNameIdx': 0, 'locIdx': 0, 'ts': 0x0000_1000, 'payload': 1_004_096},
                    {'eventNameIdx': 0, 'locIdx': 0, 'ts': 0x0000_3000, 'payload': 1_012_288},
                ],
            }],
        }
        calibrated, report = calibrate_decoded_results(results)
        self.assertEqual(report['calibrated_launches'], 1)
        rng = calibrated['launches'][0]['ranges'][0]
        self.assertEqual((rng['startTs'], rng['endTs']), (1_002_048, 1_008_192))

    def test_sm120_wide_and_matrix_static_register_decoding(self) -> None:
        from aiket.isa import UnsupportedStaticDecodeError
        from aiket.operands import decode_register_instruction
        from aiket.isa.sm90 import Control, encode_nop

        nop_word = encode_nop(Control(stall=1, yield_flag=False))

        mov64 = decode_register_instruction(0x0, nop_word, 'MOV.64 R178, UR6')
        self.assertEqual(mov64.writes, frozenset({'R178', 'R179'}))
        self.assertEqual(mov64.reads, frozenset({'UR6', 'UR7'}))

        umov64 = decode_register_instruction(0x10, nop_word, 'UMOV.64 UR8, UR10')
        self.assertEqual(umov64.writes, frozenset({'UR8', 'UR9'}))
        self.assertEqual(umov64.reads, frozenset({'UR10', 'UR11'}))

        iadd64 = decode_register_instruction(0x20, nop_word, 'IADD.64 R6, R6, UR32')
        self.assertEqual(iadd64.writes, frozenset({'R6', 'R7'}))
        self.assertEqual(iadd64.reads, frozenset({'R6', 'R7', 'UR32', 'UR33'}))

        iadd32 = decode_register_instruction(0x30, nop_word, 'IADD R3, R2, -R47')
        self.assertEqual(iadd32.writes, frozenset({'R3'}))
        self.assertEqual(iadd32.reads, frozenset({'R2', 'R47'}))

        i2fp = decode_register_instruction(0x40, nop_word, 'I2FP.F32.S32 R3, R47')
        self.assertEqual(i2fp.writes, frozenset({'R3'}))
        self.assertEqual(i2fp.reads, frozenset({'R47'}))

        ui2fp = decode_register_instruction(0x50, nop_word, 'UI2FP.F32.U32 UR5, UR4')
        self.assertEqual(ui2fp.writes, frozenset({'UR5'}))
        self.assertEqual(ui2fp.reads, frozenset({'UR4'}))

        ldsm1 = decode_register_instruction(0x60, nop_word, 'LDSM.16.M88 R94, [R9+UR13]')
        self.assertEqual(ldsm1.writes, frozenset({'R94'}))
        self.assertEqual(ldsm1.reads, frozenset({'R9', 'UR13'}))

        stsm1 = decode_register_instruction(0x70, nop_word, 'STSM.16.M88 [R2], R51')
        self.assertEqual(stsm1.writes, frozenset())
        self.assertEqual(stsm1.reads, frozenset({'R2', 'R51'}))

        with self.assertRaisesRegex(UnsupportedStaticDecodeError, 'Unqualified wide scalar form'):
            decode_register_instruction(0, nop_word, 'FADD.F64 R0, R2, R4')

    def test_voteu_ballot_and_predicate_forms(self) -> None:
        nop_word = 0x000FC000000000000000000000007918
        voteu_ballot = decode_register_instruction(0x80, nop_word, 'VOTEU.ANY UR8, UPT, PT')
        self.assertEqual(voteu_ballot.writes, frozenset({'UR8'}))
        self.assertEqual(voteu_ballot.reads, frozenset())

        voteu_both = decode_register_instruction(0x90, nop_word, 'VOTEU.ALL UR12, UP2, P3')
        self.assertEqual(voteu_both.writes, frozenset({'UR12', 'UP2'}))
        self.assertEqual(voteu_both.reads, frozenset({'P3'}))

        voteu_pred = decode_register_instruction(0xa0, nop_word, 'VOTEU.ANY UP1, !P4')
        self.assertEqual(voteu_pred.writes, frozenset({'UP1'}))
        self.assertEqual(voteu_pred.reads, frozenset({'P4'}))


if __name__ == '__main__':
    unittest.main()
