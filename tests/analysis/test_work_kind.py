"""Kinds of work decided from opcodes, control flow and resolved async actions."""
from __future__ import annotations

import unittest

from aiket.analysis.work_kind import WorkKind, WorkKinds
from tests.fixtures.sass import assemble


def recorded(body: list[str], *, pending: dict[int, list[int]] | None = None, words: bool = True) -> dict[str, object]:
    """Build the SASS table of patched.json. Branch targets are instruction indices."""
    listing, text = assemble(body)
    instructions = {}
    for line in listing.splitlines()[1:]:
        pc, assembly = line.split('*/ ')
        instructions[int(pc[2:], 16)] = assembly.removesuffix(' ;')
    table: dict[str, object] = dict(version=1, instructions=instructions)
    if words:
        table['encoding'] = dict(
            version=1, forms=[dict(deferred_barrier='pass')], pending=pending or {},
            words={pc: (text[pc:pc + 16][::-1].hex(), 0) for pc in instructions})
    return table


def kind(body: list[str], *, sites: tuple[int, ...] | None = None, pair: tuple[int, int] = (1, 2),
         actions: dict[int, str] | None = None, pending: dict[int, list[int]] | None = None,
         words: bool = True) -> WorkKind:
    """Classify one site pair. By default the sites enclose the body and only its EXIT follows."""
    body = [*body, 'EXIT']
    indices = sites or (0, len(body) - 1)
    report = dict(sites=[dict(site_id=i, name='FC1 compute', phase='mark', original_pc=16 * index)
                         for i, index in enumerate(indices, 1)])
    return WorkKinds(report, recorded(body, pending=pending, words=words), actions or {}).adjacent(*pair)


class WorkKindTests(unittest.TestCase):
    def test_simple_regions(self) -> None:
        for expected, body in [
            ('compute', ['FMUL R1, R2, R3', 'MOV R4, R1']),
            ('compute', ['MUFU.RCP R1, R2']),
            ('compute', ['HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], RZ, !UPT, gsb0']),
            ('move', ['LDG.E R0, desc[UR4][R2.64]', 'STS [R3], R0']),
            ('move', ['UTMALDG [UR8], [UR4], desc[UR6]']),
            ('wait', ['WARPGROUP.DEPBAR.LE gsb0, 0x0']),
            ('wait', ['SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR4+0x10], R2']),
            ('control', ['ISETP.GE.AND P0, PT, R0, R1, PT', '@P0 BRA 3', 'MOV R1, R2']),
            ('other', ['IADD3 R1, R2, R3, RZ', 'MOV R4, R1']),
            ('other', ['BAR.ARV 0x1, 0x100']),
        ]:
            with self.subTest(body=body):
                self.assertEqual(kind(body), expected)

    def test_a_final_wait_outranks_straight_line_math_but_not_a_math_loop_or_an_mma(self) -> None:
        wait = 'WARPGROUP.DEPBAR.LE gsb0, 0x0'
        self.assertEqual(kind(['FMUL R1, R2, R3', wait]), 'wait')
        self.assertEqual(kind([wait, 'FMUL R1, R2, R3']), 'compute')
        self.assertEqual(kind(['FMUL R1, R2, R3', '@P0 BRA 0', wait], sites=(0, 3)), 'wait')
        self.assertEqual(kind(['MOV R1, R2', 'FMUL R1, R2, R3', '@P0 BRA 1', wait]), 'compute')
        self.assertEqual(kind(['HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4], RZ, !UPT, gsb0', wait]), 'compute')

    def test_a_resolved_wait_decides_the_kind_of_what_it_opens(self) -> None:
        body = ['FMUL R1, R2, R3']
        for action, expected in [('mma_wait', 'wait'), ('tma_wait', 'wait'), ('mma', 'compute'), ('tma', 'compute')]:
            self.assertEqual(kind(body, actions={1: action}), expected)

    def test_transfers_keep_their_slot_wait_and_ordinary_loads_do_not(self) -> None:
        check = 'SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR4+0x10], R2'
        self.assertEqual(kind([check, 'UTMALDG [UR8], [UR4], desc[UR6]', 'MOV R1, R2']), 'move')
        self.assertEqual(kind([check, 'LDG.E R0, desc[UR4][R2.64]', 'MOV R1, R2']), 'wait')

    def test_a_polling_loop_is_a_wait_and_a_scan_is_not(self) -> None:
        test, again = 'ISETP.GE.AND P0, PT, R2, R1, PT', '@P0 BRA 1'
        self.assertEqual(kind(['MOV R3, R4', 'LDS R2, [R3+0x40]', test, again, 'IADD3 R5, R2, R2, RZ']), 'wait')
        # The address changes in each iteration, so this loop reads new data.
        self.assertEqual(kind(['MOV R3, R4', 'LDS R2, [R3+0x40]', 'IADD3 R3, R3, 0x4, RZ', test, again]), 'move')

    def test_a_deferred_barrier_waits_where_the_code_can_no_longer_pass_it(self) -> None:
        body = ['MOV R1, R2', 'BAR.SYNC.DEFER_BLOCKING 0x1, 0x100']
        self.assertEqual(kind(['FMUL R1, R2, R3', body[1]]), 'wait')
        # It is still pending at the closing site, so the wait can follow that clock.
        self.assertEqual(kind(['FMUL R1, R2, R3', body[1]], pending={32: [16]}), 'compute')
        # A barrier from before the opening clock completes inside this interval.
        self.assertEqual(kind(['MOV R1, R2', 'MOV R3, R4'], pending={0: [512]}), 'wait')
        self.assertEqual(kind(['MOV R1, R2', 'MOV R3, R4'], pending={0: [512], 32: [512]}), 'other')

    def test_fences_wait_only_beyond_the_cta(self) -> None:
        self.assertEqual(kind(['MEMBAR.ALL.CTA']), 'other')
        self.assertEqual(kind(['MEMBAR.ALL.GPU']), 'wait')

    def test_an_integer_division_is_not_floating_point_work(self) -> None:
        division = ['I2F.U32.RP R6, R5', 'MUFU.RCP R6, R6', 'F2I.FTZ.U32.TRUNC.NTZ R3, R6']
        self.assertEqual(kind(division), 'other')
        self.assertEqual(kind(['LDG.E R0, desc[UR4][R2.64]', *division]), 'move')

    def test_a_disabled_instruction_does_not_count(self) -> None:
        self.assertEqual(kind(['@!PT LDS RZ, [RZ]', 'MOV R1, R2']), 'other')

    def test_a_region_follows_control_flow_and_not_pc_order(self) -> None:
        # The loop runs from site 2 back to site 1 through the branch. The multiplication is never on that path.
        body = ['MOV R0, R1', 'FMUL R2, R3, R4', 'IADD3 R0, R0, 0x1, RZ', '@P0 BRA 0']
        self.assertEqual(kind(body, sites=(0, 2)), 'compute')
        self.assertEqual(kind(body, sites=(0, 2), pair=(2, 1)), 'control')
        # A skipped block counts, because some warps can take it. A block that cannot reach the end does not.
        self.assertEqual(kind(['@P0 BRA 2', 'FMUL R2, R3, R4', 'MOV R1, R2']), 'compute')
        self.assertEqual(kind(['@P0 BRA 3', 'FMUL R2, R3, R4', 'EXIT', 'MOV R1, R2']), 'control')

    def test_a_path_through_another_recorded_site_is_excluded(self) -> None:
        body = ['@P0 BRA 3', 'NOP', 'FMUL R1, R2, R3', 'MOV R1, R2']
        self.assertEqual(kind(body, sites=(0, 4)), 'compute')
        # Site 3 cuts the path with the multiplication, so a direct event pair skipped it.
        self.assertEqual(kind(body, sites=(0, 4, 1)), 'control')

    def test_sites_at_one_pc_enclose_no_instruction(self) -> None:
        self.assertEqual(kind(['FMUL R1, R2, R3'], sites=(0, 0)), 'other')

    def test_missing_control_flow_is_unknown(self) -> None:
        body = ['FMUL R1, R2, R3', 'BRA 2', 'MOV R1, R2']
        self.assertEqual(kind(body), 'compute')
        self.assertEqual(kind(body, words=False), 'unknown')
        # Without encodings, straight-line code still has one known successor.
        self.assertEqual(kind(['FMUL R1, R2, R3', 'MOV R1, R2'], words=False), 'compute')
        report = dict(sites=[dict(site_id=1, original_pc=0), dict(site_id=2, original_pc=16), dict(site_id=3)])
        self.assertEqual(WorkKinds(report, None, {}).adjacent(1, 2), 'unknown')
        self.assertEqual(WorkKinds(report, recorded(['NOP', 'EXIT']), {}).adjacent(1, 3), 'unknown')

    def test_a_named_range_covers_the_sites_inside_it(self) -> None:
        body = ['MOV R1, R2', 'FMUL R1, R2, R3', 'MOV R4, R1', 'EXIT']
        report = dict(sites=[dict(site_id=i, original_pc=pc) for i, pc in [(1, 0), (2, 16), (3, 32), (4, 48)]])
        kinds = WorkKinds(report, recorded(body), {})
        self.assertEqual(kinds.adjacent(1, 4), 'unknown')
        self.assertEqual(kinds.named([(1, 4)]), 'compute')
        self.assertEqual(kinds.named([(3, 4)]), 'other')
        # A name with several site pairs takes its heaviest kind.
        self.assertEqual(kinds.named([(3, 4), (2, 3)]), 'compute')
