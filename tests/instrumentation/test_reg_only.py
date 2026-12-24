"""Tests for zero-occupancy-loss GPR headroom and register-only precision modes (reg-sum, reg-last)."""
from __future__ import annotations

import struct
from typing import cast

from aiket.analysis.decode import collect_trace
from aiket.analysis.fidelity import summarize_fidelity
from aiket.instrumentation.occupancy import LaunchResources, occupancy_neutral_gpr_headroom
from aiket.instrumentation.probes import init_slab_bytes
from aiket.isa import Control
from aiket.isa.elf import Cubin, NvAttribute
from aiket.isa.emit import encode_bra, encode_exit, encode_iadd3_sub_acc, encode_isetp_pred_from_gpr, encode_stg_ur
from aiket.placement.sites import StandaloneSite
from aiket.timeline.scan import HEADER, RECORD, StandaloneScan
from aiket.views.show import format_trace_summary
from tests.fixtures.cubin import SpliceTestCase


class RegisterOnlyAndOccupancyTests(SpliceTestCase):
    def _dummy_cubin(self, arch: int, reg_count: int, attrs: tuple[NvAttribute, ...] = ()) -> Cubin:
        ctrl = Control(stall=1)
        body = [('EXIT', encode_exit(7, False, ctrl))]
        _, _ = self.splice_kernel(arch, body, [], register_count=max(reg_count, 8), attributes=attrs)
        # Build un-spliced cubin directly via SpliceTestCase layout for headroom check.
        names = b'\0.strtab\0.symtab\0.text.k\0.nv.info.k\0.nv.constant0.k\0.nv.info\0k\0'
        from aiket.isa.elf import Section, encode_attributes
        text = encode_exit(7, False, ctrl).to_bytes(16, 'little')
        param_base = 0x380 if arch == 120 else 0x210
        info = encode_attributes([
            NvAttribute(4, 0x17, struct.pack('<IHHI', 0, 0, 0, 0x21F000)),
            NvAttribute(4, 0x0A, struct.pack('<IHH', 2, param_base, 8)),
            NvAttribute(3, 0x19, 8), *attrs,
        ])
        symbols = (bytes(24) + struct.pack('<IBBHQQ', names.rindex(b'k\0'), 0x12, 0, 3, 0, len(text))
                   + struct.pack('<IBBHQQ', 0, 3, 0, 5, 0, param_base + 8))
        sections = [
            Section(names.index(name.encode() + b'\0'), kind, 0, 0, 0, len(content), link, 0,
                    alignment, entry_size, content, name)
            for name, kind, content, link, alignment, entry_size in [
                ('', 0, b'', 0, 1, 0), ('.strtab', 3, names, 0, 1, 0), ('.symtab', 2, symbols, 1, 8, 24),
                ('.text.k', 1, text, 2, 16, 0), ('.nv.info.k', 0x70000000, info, 0, 4, 0),
                ('.nv.constant0.k', 1, bytes(param_base + 8), 0, 8, 0),
                ('.nv.info', 0x70000000, encode_attributes([
                    NvAttribute(4, 0x2F, struct.pack('<II', 1, reg_count)),
                ]), 0, 4, 0),
            ]
        ]
        header = struct.pack('<16sHHIQQQIHHHHHH', b'\x7fELF\x02\x01\x01\x33\x07', 2, 190, 1, 0, 0, 0,
                             arch, 64, 0, 0, 64, len(sections), 1)
        image = Cubin(header, 'k', sections, 3, 4, 5, 2, 1, arch, reg_count, param_base, 8, 0, changed=True)
        return Cubin.parse(image.to_bytes(), 'k')

    def test_occupancy_neutral_gpr_headroom_sm90_and_sm120(self) -> None:
        # SM90: 64 warps/SM (16/subp). 240 -> 255 (+15 free on 8-warp plateau); 154 -> 168 (+14); 32 -> 0 (cliff).
        self.assertEqual(occupancy_neutral_gpr_headroom(self._dummy_cubin(90, 240), False)[0], 15)
        self.assertEqual(occupancy_neutral_gpr_headroom(self._dummy_cubin(90, 154), False)[0], 14)
        self.assertEqual(occupancy_neutral_gpr_headroom(self._dummy_cubin(90, 32), False)[0], 0)
        # SM120: 48 warps/SM (12/subp). 32 -> 40 (+8 free on 48-warp plateau).
        self.assertEqual(occupancy_neutral_gpr_headroom(self._dummy_cubin(120, 32), False)[0], 8)
        # Clamps to EIATTR_MAXREG_COUNT and refuses USETMAXREG kernels.
        self.assertEqual(
            occupancy_neutral_gpr_headroom(self._dummy_cubin(90, 240, (NvAttribute(3, 0x1B, 248),)), False)[0], 8,
        )
        self.assertEqual(occupancy_neutral_gpr_headroom(self._dummy_cubin(90, 168), True)[0], 0)

    def test_immediate_auto_borrows_occupancy_neutral_gpr_when_plus_zero_unavailable(self) -> None:
        # R0..R13 all live across PC 0x10; register_count=16 (usable cap=14, 0 free GPRs at +0!).
        # SM90 plateau for 16 is 32 (+16 free GPRs), so auto borrows +1 -> R14 free with occupancy_neutral=True!
        ctrl = Control(stall=1)
        body = [
            *[(f'FADD R{i}, RZ, RZ', ctrl.apply(i)) for i in range(14)],
            ('FADD R0, R0, R1', ctrl.apply(100)),
            *[(f'FADD R0, R0, R{i}', ctrl.apply(200 + i)) for i in range(2, 14)],
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        _, report = self.splice_kernel(
            90, body, [StandaloneSite(14 * 16, 'mid')], register_count=16, extra_registers='auto',
        )
        self.assertEqual(report['extra_registers'], 1)
        self.assertTrue(report['register_selection']['occupancy_neutral'])
        fid = summarize_fidelity(
            report, missing_warp_lifetimes=0, overflow_warps=0, ring_wrapped_warps=0,
            unmatched_events=0, truncated_sync_warps=0, fallback_sms=0,
        )
        self.assertEqual(fid['status'], 'ok')

    def test_reg_sum_and_reg_last_zero_in_loop_stg_and_decode_roundtrip(self) -> None:
        ctrl = Control(stall=2)
        body = [
            ('FADD R0, R1, R2', ctrl.apply(0)),
            ('FFMA R4, R0, R1, R2', ctrl.apply(1)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [
            StandaloneSite(0x00, 'wait_k start', name='wait_k', phase='start'),
            StandaloneSite(0x10, 'wait_k end', name='wait_k', phase='end'),
        ]
        for arch in (90, 120):
            for mode in ('reg-sum', 'reg-last'):
                with self.subTest(arch=arch, mode=mode):
                    words, report = self.splice_kernel(
                        arch, body, sites, register_count=20, extra_registers='auto', record_mode=mode,
                    )
                    self.assertEqual(report['record_mode'], mode)
                    self.assertEqual(report['slab_mode'], 'register_only')
                    self.assertEqual(report['warp_slab_bytes'], 40)
                    self.assertEqual(report['extra_registers'], 0)
                    # Check 0 STG instructions inside the body between INIT and EXIT!
                    init_n = cast(int, report['init_instruction_count'])
                    s_len = report['sites'][0]['probe_instruction_count']
                    e_len = report['sites'][1]['probe_instruction_count']
                    self.assertEqual(s_len, 1)
                    self.assertEqual(e_len, 3 if mode == 'reg-sum' else 1)
                    body_slice = words[init_n:init_n + s_len + 1 + e_len + 1]
                    self.assertFalse(any((w & 0xFFF) == 0x986 for w in body_slice))
                    # Persistent GPRs must not collide with EXIT scratch.
                    rinfo = report['reg_ranges'][0]
                    exit0 = report['exits'][0]
                    exit_regs = {*exit0['gt_pair'], exit0['clk_gpr']}
                    if mode == 'reg-sum':
                        self.assertFalse({rinfo['r_start'], rinfo['r_sum'], rinfo['r_cnt']} & exit_regs)
                    else:
                        self.assertFalse({rinfo['r_start'], rinfo['r_end']} & exit_regs)

                    # Build synthetic trace.bin and verify end-to-end decoding & formatting!
                    slab = cast(int, report['warp_slab_bytes'])
                    buf = bytearray(slab * 2)
                    # Warp 0: entry=1000ns, clk=100, sm=0, exit=11000ns, exit_clk=10100 (1 GHz -> 1 ns/cyc)
                    # Warp 1 (sm=1): wraps 32-bit SM clock cleanly across 0xFFFFFFFF (0xFFFFFE00 -> 0x00002510 = 10000 cyc)
                    HEADER.pack_into(buf, 0, 1000, 100, 0, 11000, 10100, 0)
                    HEADER.pack_into(buf, slab, 1000, 0xFFFFFE00, 1, 11000, 0x00002510, 0)
                    if mode == 'reg-sum':
                        RECORD.pack_into(buf, 32, 6000, 10)        # warp 0: mean=600 cyc
                        RECORD.pack_into(buf, slab + 32, 8000, 10)  # warp 1: mean=800 cyc
                    else:
                        # Ordinary and 32-bit wrapped clocks in reg-last; check exact calibrated timestamps (H1)!
                        RECORD.pack_into(buf, 32, 200, 900)  # warp 0: entry clk=100 -> start=1100ns, end=1800ns
                        RECORD.pack_into(buf, slab + 32, 0xFFFFFF00, 0x00000100)  # wrapped delta=512 cyc inside lifetime
                    scan = StandaloneScan(bytes(buf), report, (2, 1, 1), (32, 1, 1))
                    summary = collect_trace(scan, detailed=True)
                    self.assertEqual(summary['record_mode'], mode)
                    self.assertEqual(summary['unmatched_events'], 0)
                    self.assertEqual(summary['overflow_warps'], 0)
                    if mode == 'reg-sum':
                        rs = cast(dict[str, dict[str, object]], summary['reg_summary'])['wait_k']
                        self.assertEqual(rs['active_warps'], 2)
                        self.assertEqual(rs['total_count'], 20)
                        self.assertEqual(rs['total_cycles'], 14000)
                        self.assertAlmostEqual(cast(float, rs['mean_cycles_per_visit']), 700.0)
                        # M4: Work-group coverage sees hits via site_counts (0 unseen CTAs).
                        self.assertEqual(summary['work_groups']['coverage']['unseen'], 0)
                        self.assertGreater(summary['work_groups']['coverage']['hit'], 0)
                        rendered = format_trace_summary(summary)
                        self.assertIn('Register-Only Precision Counters', rendered)
                        self.assertIn('wait_k', rendered)
                    else:
                        ps = cast(dict[str, dict[str, int]], summary['phase_stats'])['wait_k']
                        self.assertEqual(ps['count'], 2)
                        self.assertEqual(ps['p50_cycles'], 700)
                        # H1: Verify CTA 0 (sm=0) timestamps are strictly inside [1000, 11000] at [1100, 1800].
                        r0 = [r for r in cast(list[dict[str, object]], summary['ranges']) if r['sm_id'] == 0][0]
                        self.assertEqual((r0['start_ns'], r0['end_ns']), (1100, 1800))

    def test_reg_only_init_slab_bytes_recognized_on_sm90_and_sm120(self) -> None:
        # C1 regression: init_slab_bytes() must recognize register-only INIT for arbitrary range counts.
        from aiket.instrumentation.standalone import splice_standalone_sm_clock
        ctrl = Control(stall=2)
        body = [
            ('FADD R0, R1, R2', ctrl.apply(0)),
            ('FFMA R4, R0, R1, R2', ctrl.apply(1)),
            ('FMUL R5, R4, R2', ctrl.apply(2)),
            ('FADD R6, R5, R1', ctrl.apply(3)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        listing = '.text.k:\n' + '\n'.join(f'/*{16 * i:04x}*/ {asm} ;' for i, (asm, _) in enumerate(body))
        for arch in (90, 120):
            for num_ranges in (1, 2):
                sites = []
                for idx in range(num_ranges):
                    sites.append(StandaloneSite(idx * 32, f'r{idx} start', name=f'r{idx}', phase='start'))
                    sites.append(StandaloneSite(idx * 32 + 16, f'r{idx} end', name=f'r{idx}', phase='end'))
                # Build cubin with body
                names = b'\0.strtab\0.symtab\0.text.k\0.nv.info.k\0.nv.constant0.k\0.nv.info\0k\0'
                from aiket.isa.elf import Section, encode_attributes
                text = b''.join(w.to_bytes(16, 'little') for _, w in body)
                param_base = 0x380 if arch == 120 else 0x210
                info = encode_attributes([
                    NvAttribute(4, 0x17, struct.pack('<IHHI', 0, 0, 0, 0x21F000)),
                    NvAttribute(4, 0x0A, struct.pack('<IHH', 2, param_base, 8)),
                    NvAttribute(3, 0x19, 8),
                ])
                symbols = (bytes(24) + struct.pack('<IBBHQQ', names.rindex(b'k\0'), 0x12, 0, 3, 0, len(text))
                           + struct.pack('<IBBHQQ', 0, 3, 0, 5, 0, param_base + 8))
                sections = [
                    Section(names.index(n.encode() + b'\0'), k, 0, 0, 0, len(c), lk, 0, al, es, c, n)
                    for n, k, c, lk, al, es in [
                        ('', 0, b'', 0, 1, 0), ('.strtab', 3, names, 0, 1, 0), ('.symtab', 2, symbols, 1, 8, 24),
                        ('.text.k', 1, text, 2, 16, 0), ('.nv.info.k', 0x70000000, info, 0, 4, 0),
                        ('.nv.constant0.k', 1, bytes(param_base + 8), 0, 8, 0),
                        ('.nv.info', 0x70000000, encode_attributes([
                            NvAttribute(4, 0x2F, struct.pack('<II', 1, 24)),
                        ]), 0, 4, 0),
                    ]
                ]
                header = struct.pack('<16sHHIQQQIHHHHHH', b'\x7fELF\x02\x01\x01\x33\x07', 2, 190, 1, 0, 0, 0,
                                     arch, 64, 0, 0, 64, len(sections), 1)
                orig = Cubin.parse(Cubin(header, 'k', sections, 3, 4, 5, 2, 1, arch, 24, param_base, 8, 0, changed=True).to_bytes(), 'k')
                cand_bytes, rep = splice_standalone_sm_clock(orig, listing, sites, extra_registers='auto', record_mode='reg-sum')
                self.assertEqual(init_slab_bytes(Cubin.parse(cand_bytes, 'k')), rep['warp_slab_bytes'])
                self.assertEqual(rep['warp_slab_bytes'], 32 + 8 * num_ranges)

    def test_reg_only_refuses_unpaired_cfg_and_conditional_exit_reg_last(self) -> None:
        # H2: Branch bypassing start PC must be refused!
        ctrl = Control(stall=1)
        body_skip = [
            ('@P0 BRA 0x20', encode_bra(0, False, 0x00, 0x20, ctrl)),
            ('FADD R0, R1, R2', ctrl.apply(1)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        with self.assertRaisesRegex(ValueError, 'reachable from entry without passing start'):
            self.splice_kernel(
                90, body_skip,
                [StandaloneSite(0x10, 'r start', name='r', phase='start'),
                 StandaloneSite(0x20, 'r end', name='r', phase='end')],
                register_count=20, record_mode='reg-sum',
            )
        # H2: End preceding start must be refused!
        body_rev = [('FADD R0, R1, R2', ctrl.apply(0)), ('FADD R0, R0, R1', ctrl.apply(1)), ('EXIT', encode_exit(7, False, ctrl))]
        with self.assertRaisesRegex(ValueError, 'reachable from entry without passing start'):
            self.splice_kernel(
                90, body_rev,
                [StandaloneSite(0x10, 'r start', name='r', phase='start'),
                 StandaloneSite(0x00, 'r end', name='r', phase='end')],
                register_count=20, record_mode='reg-last',
            )
        # H3: reg-last refused on conditional EXIT (put @P0 EXIT after end so pairing check passes first)!
        body_cexit = [
            ('FADD R0, R1, R2', ctrl.apply(0)),
            ('FADD R0, R0, R1', ctrl.apply(1)),
            ('@P0 EXIT', encode_exit(0, False, ctrl)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        with self.assertRaisesRegex(ValueError, 'conditional/divergent EXIT'):
            self.splice_kernel(
                90, body_cexit,
                [StandaloneSite(0x00, 'r start', name='r', phase='start'),
                 StandaloneSite(0x10, 'r end', name='r', phase='end')],
                register_count=20, record_mode='reg-last',
            )

    def test_auto_growth_never_legitimizes_invalid_payload_and_respects_occupancy_callback(self) -> None:
        # H5: payload_register=16 on a 16-GPR kernel must be rejected even with extra_registers='auto'!
        ctrl = Control(stall=1)
        body = [('FADD R0, R1, R2', ctrl.apply(0)), ('EXIT', encode_exit(7, False, ctrl))]
        with self.assertRaisesRegex(ValueError, 'exceeds guaranteed GPR allocation'):
            self.splice_kernel(
                90, body, [StandaloneSite(0x00, 'm', payload_register=16)],
                register_count=16, extra_registers='auto',
            )
        # M6: Explicit occupancy callback rejecting growth must not be bypassed!
        body_tight = [
            *[(f'FADD R{i}, RZ, RZ', ctrl.apply(i)) for i in range(14)],
            ('FADD R0, R0, R1', ctrl.apply(100)),
            *[(f'FADD R0, R0, R{i}', ctrl.apply(200 + i)) for i in range(2, 14)],
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        def reject_occ(img: Cubin) -> LaunchResources:
            return LaunchResources(8 if img.register_count <= 16 else 6, img.register_count, 0, 0)
        with self.assertRaisesRegex(ValueError, 'Occupancy check rejected'):
            self.splice_kernel(
                90, body_tight, [StandaloneSite(14 * 16, 'mid')],
                register_count=16, extra_registers='auto', occupancy=reject_occ,
            )

    def test_reg_sum_wrap_warning_respects_high_clock_rate(self) -> None:
        # M3: At 2.5 GHz (0.4 ns/cyc), 1.8 seconds is 4.5e9 cycles (> 2^32) -> wrap_warning MUST be True!
        ctrl = Control(stall=1)
        body = [('FADD R0, R1, R2', ctrl.apply(0)), ('FADD R0, R0, R1', ctrl.apply(1)), ('EXIT', encode_exit(7, False, ctrl))]
        _, report = self.splice_kernel(
            90, body,
            [StandaloneSite(0x00, 'r start', name='r', phase='start'),
             StandaloneSite(0x10, 'r end', name='r', phase='end')],
            register_count=20, record_mode='reg-sum',
        )
        slab = cast(int, report['warp_slab_bytes'])
        buf = bytearray(slab)
        # 2.5 GHz -> 1.8e9 ns * 2.5 = 4.5e9 cycles (wraps 32-bit by 205,032,704)
        HEADER.pack_into(buf, 0, 1_000, 0, 0, 1_800_001_000, 205_032_704, 0)
        RECORD.pack_into(buf, 32, 105_032_704, 1000)
        scan = StandaloneScan(bytes(buf), report, (1, 1, 1), (32, 1, 1), sm_clock_mhz=2500.0)
        summary = collect_trace(scan)
        self.assertTrue(cast(dict[str, dict[str, object]], summary['reg_summary'])['r']['wrap_warning'])

    def test_reg_sum_auto_grows_occupancy_neutral_gprs_and_guards_conditional_exit(self) -> None:
        # Kernel uses R0..R15 inside the measured region -> at register_count=18 (usable=16), 0 unused GPRs at +0!
        # SM90 plateau for 18 is 32 (+14 free), so auto grows just enough for 3 persistent GPRs + scratch.
        ctrl = Control(stall=1)
        body = [
            ('FADD R0, R0, R1', ctrl.apply(50)),
            *[(f'FADD R{i}, RZ, RZ', ctrl.apply(i)) for i in range(16)],
            ('@P0 EXIT', encode_exit(0, False, ctrl)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [
            StandaloneSite(0x00, 'loop start', name='loop', phase='start'),
            StandaloneSite(16 * 16, 'loop end', name='loop', phase='end'),
        ]
        words, report = self.splice_kernel(
            90, body, sites, register_count=18, extra_registers='auto', record_mode='reg-sum',
        )
        self.assertGreater(report['extra_registers'], 0)
        self.assertTrue(report['register_selection']['occupancy_neutral'])
        # Both conditional EXIT cold stub AND unconditional EXIT must contain ISETP.NE.AND (0x20C) guards!
        self.assertEqual(report['cold_exit_stub_count'], 1)
        self.assertGreaterEqual(sum((w & 0xFFF) == 0x20C for w in words), 2)

    def test_iadd3_and_isetp_pred_and_bitfields(self) -> None:
        w = encode_iadd3_sub_acc(10, 11, 12, 10, Control(stall=1, yield_flag=False))
        self.assertEqual(w & 0xFFF, 0x210)
        self.assertEqual((w >> 16) & 0xFF, 10)
        self.assertEqual((w >> 24) & 0xFF, 11)
        self.assertEqual((w >> 32) & 0xFF, 12)
        self.assertEqual((w >> 64) & 0xFF, 10)
        self.assertEqual((w >> 72) & 1, 1)
        p = encode_isetp_pred_from_gpr(2, 13, Control(stall=13, yield_flag=True), pred_and=1)
        self.assertEqual(p & 0xFFF, 0x20C)
        self.assertEqual((p >> 81) & 7, 2)
        self.assertEqual((p >> 87) & 7, 1)

    def test_usetmaxreg_role_scoped_unused_gprs_succeeds_at_plus_zero_gpr(self) -> None:
        # Realistic FA3/MegaMoE warpgroup-specialized CFG:
        # 0x00: @!P0 BRA 0x90 (Producer WG0 -> DEALLOC 24 -> EXIT)
        # 0x10: USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x30 (48 regs -> usable R0..R45)
        # 0x20: PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x0
        # 0x30: @!P1 BRA 0x10 (retry loop)
        # 0x40: FADD R0, R1, R2       <-- post-TRY_ALLOC dom_pc (cap=48, dominates consumer + exits!)
        # 0x50: @P2 EXIT              <-- consumer early exit (cap=48)
        # 0x60: FADD R39, R0, R1      <-- range start (uses R39, leaving R40..R45 allocated-but-unused!)
        # 0x70: FADD R39, R39, R2     <-- range end
        # 0x80: EXIT                  <-- consumer exit (cap=48)
        # 0x90: USETMAXREG.DEALLOC.CTAPOOL 0x18 (24 regs)
        # 0xa0..0xf0+: Producer uses R0..R21 so global min_usable=22 has 0 free persistent GPRs!
        ctrl = Control(stall=1)
        # Consumer loop touches ALL R0..R39 so ONLY R40..R45 (6 allocated-but-unused GPRs!) are free.
        # 0x00 BRA prod, 0x10 TRY_ALLOC 48, 0x20 PLOP3, 0x30 BRA retry,
        # 0x40 FADD (preheader dom_pc!), 0x50 @P2 EXIT,
        # 0x60.. loop body: start, consumer_ops (R0..R39), end, @P3 BRA 0x60, EXIT
        consumer_ops = [(f'FADD R{i}, RZ, RZ', ctrl.apply(100 + i)) for i in range(40)]
        c_start_pc = 0x60
        c_end_pc = c_start_pc + (1 + len(consumer_ops)) * 16
        c_back_pc = c_end_pc + 16
        c_exit_pc = c_back_pc + 16
        prod_start_pc = c_exit_pc + 16
        body: list[tuple[str, int]] = [
            (f'@!P0 BRA {prod_start_pc:#x}', encode_bra(0, True, 0x00, prod_start_pc, ctrl)),
            ('USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x30', ctrl.apply(1)),
            ('PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x0', ctrl.apply(2)),
            ('@!P1 BRA 0x10', encode_bra(1, True, 0x30, 0x10, ctrl)),
            ('FADD R0, R1, R2', ctrl.apply(4)),
            ('@P2 EXIT', encode_exit(2, False, ctrl)),
            ('FADD R39, R0, R1', ctrl.apply(6)),
            *consumer_ops,
            ('FADD R39, R39, R2', ctrl.apply(7)),
            (f'@P3 BRA {c_start_pc:#x}', encode_bra(3, False, c_back_pc, c_start_pc, ctrl)),
            ('EXIT', encode_exit(7, False, ctrl)),
            ('USETMAXREG.DEALLOC.CTAPOOL 0x18', ctrl.apply(9)),
            *[(f'FADD R{i}, RZ, RZ', ctrl.apply(10 + i)) for i in range(22)],
            ('@P3 EXIT', encode_exit(3, False, ctrl)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        sites = [
            StandaloneSite(c_start_pc, 'wgmma_wait start', name='wgmma_wait', phase='start'),
            StandaloneSite(c_end_pc, 'wgmma_wait end', name='wgmma_wait', phase='end'),
        ]
        _, report = self.splice_kernel(
            90, body, sites, register_count=32, extra_registers='auto', record_mode='reg-sum',
        )
        self.assertEqual(report['extra_registers'], 0)
        scope = cast(dict[str, object], report['reg_scope'])
        self.assertEqual(scope['init_pc'], 0x40)
        self.assertEqual(scope['min_guaranteed_cap'], 48)
        self.assertEqual(scope['flush_exits'], [0x50, c_exit_pc])
        self.assertEqual(scope['allocated_unused_gprs'], [40, 41, 42, 43, 44, 45])
        self.assertEqual(len(cast(list[object], report['exits'])), 4)
        rinfo = cast(list[dict[str, object]], report['reg_ranges'])[0]
        for key in ('r_start', 'r_sum', 'r_cnt'):
            reg = cast(int, rinfo[key])
            self.assertIn(reg, (40, 41, 42, 43, 44, 45))

    def test_usetmaxreg_shared_exit_refuses_unsafe_high_gpr(self) -> None:
        # If Producer WG0 (24 regs) jumps into Consumer's EXIT, post-TRY_ALLOC does NOT dominate
        # the shared EXIT and min_cap drops to 24 -> must refuse allocating R22..R45!
        ctrl = Control(stall=1)
        body: list[tuple[str, int]] = [
            ('@!UP0 BRA 0x80', encode_bra(0, True, 0x00, 0x80, ctrl)),
            ('USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x30', ctrl.apply(1)),
            ('PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x0', ctrl.apply(2)),
            ('@!P1 BRA 0x10', encode_bra(1, True, 0x30, 0x10, ctrl)),
            ('FADD R0, R1, R2', ctrl.apply(4)),
            ('FADD R39, R0, R1', ctrl.apply(5)),
            ('FADD R39, R39, R2', ctrl.apply(6)),
            ('EXIT', encode_exit(7, False, ctrl)),  # 0x70: shared EXIT!
            ('USETMAXREG.DEALLOC.CTAPOOL 0x18', ctrl.apply(8)),
            *[(f'FADD R{i}, RZ, RZ', ctrl.apply(10 + i)) for i in range(22)],
            ('BRA 0x70', encode_bra(7, False, 0x80 + 23 * 16, 0x70, ctrl)),
        ]
        sites = [
            StandaloneSite(0x50, 'w start', name='w', phase='start'),
            StandaloneSite(0x60, 'w end', name='w', phase='end'),
        ]
        with self.assertRaisesRegex(ValueError, 'could not allocate 3 persistent GPRs'):
            self.splice_kernel(
                90, body, sites, register_count=32, extra_registers='auto', record_mode='reg-sum',
            )

    def test_reg_only_refuses_divergent_bypass_and_flags_reg_last_clock_ambiguity(self) -> None:
        from aiket.views.pipeline import build_pipeline_view

        ctrl = Control(stall=1)
        # P1-06: lane-predicated @P0 BRA 0x30 skips [0x10, 0x20] and reconverges at EXIT 0x30.
        body_div = [
            ('@P0 BRA 0x30', encode_bra(0, False, 0x00, 0x30, ctrl)),
            ('FADD R0, R1, R2', ctrl.apply(1)),
            ('FADD R0, R0, R1', ctrl.apply(2)),
            ('EXIT', encode_exit(7, False, ctrl)),
        ]
        for mode in ('reg-sum', 'reg-last'):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'non-uniform branch'):
                self.splice_kernel(
                    90, body_div,
                    [StandaloneSite(0x10, 'r start', name='r', phase='start'),
                     StandaloneSite(0x20, 'r end', name='r', phase='end')],
                    register_count=20, record_mode=mode,
                )

        # P1-09 & P2-02: out-of-lifetime reg-last timestamps must flag ambiguous_clock_warps (fidelity != ok),
        # while valid reg-last renders in build_pipeline_view without IndexError.
        body_ok = [('FADD R0, R1, R2', ctrl.apply(0)), ('FADD R0, R0, R1', ctrl.apply(1)), ('EXIT', encode_exit(7, False, ctrl))]
        _, report = self.splice_kernel(
            90, body_ok,
            [StandaloneSite(0x00, 'r start', name='r', phase='start'),
             StandaloneSite(0x10, 'r end', name='r', phase='end')],
            register_count=20, record_mode='reg-last',
        )
        slab = cast(int, report['warp_slab_bytes'])
        bad_buf = bytearray(slab)
        HEADER.pack_into(bad_buf, 0, 1000, 100, 0, 11000, 10100, 0)
        RECORD.pack_into(bad_buf, 32, 0xFFFFFF00, 0x00000100)  # outside [100, 10100]
        bad_scan = StandaloneScan(bytes(bad_buf), report, (1, 1, 1), (32, 1, 1))
        self.assertIn(0, bad_scan.ambiguous_clock_warps)
        self.assertNotEqual(collect_trace(bad_scan)['fidelity']['status'], 'ok')

        good_buf = bytearray(slab)
        HEADER.pack_into(good_buf, 0, 1000, 100, 0, 11000, 10100, 0)
        RECORD.pack_into(good_buf, 32, 200, 900)
        good_scan = StandaloneScan(bytes(good_buf), report, (1, 1, 1), (32, 1, 1))
        self.assertEqual(good_scan.ambiguous_clock_warps, set())
        view = build_pipeline_view(good_scan, (0, 0, 0))
        self.assertEqual(len(view.lanes), 1)

    def test_reg_sum_collective_guarded_uniformity_and_cycle_share(self) -> None:
        from aiket.instrumentation.standalone import _verify_reg_range_pairing
        from aiket.isa.operands import Instruction

        def _inst(pc: int, opcode: str, predicate: str | None = None, flow: str = 'fallthrough') -> Instruction:
            return Instruction(
                pc=pc,
                word=0,
                text=opcode,
                reads=frozenset(),
                writes=frozenset(),
                predicate=predicate,
                target=None,
                flow=flow,
                opcode=opcode,
            )

        # Warp-specialized entry branch at 0x00 skips consumer [0x20, 0x30] to shared EXIT 0x40,
        # but every path from 0x00 to [0x20, 0x30] passes unpredicated USETMAXREG / WARPGROUP collective at 0x10.
        succs = {0x00: {0x10, 0x40}, 0x10: {0x20}, 0x20: {0x30}, 0x30: {0x40}, 0x40: set()}
        for col_op in ('USETMAXREG.TRY_ALLOC.CTAPOOL', 'WARPGROUP.ARRIVE', 'WARPGROUP.DEPBAR.LE'):
            rows = {
                0x00: _inst(0x00, 'BRA', predicate='!P0', flow='branch'),
                0x10: _inst(0x10, col_op),
                0x20: _inst(0x20, 'FADD'),
                0x30: _inst(0x30, 'FADD'),
                0x40: _inst(0x40, 'EXIT', flow='exit'),
            }
            _verify_reg_range_pairing('r', 0x20, 0x30, 0x00, [0x40], succs, 'reg-sum', rows)

        # Predicated collective MUST still be refused.
        rows_pred = {
            0x00: _inst(0x00, 'BRA', predicate='!P0', flow='branch'),
            0x10: _inst(0x10, 'WARPGROUP.ARRIVE', predicate='P1'),
            0x20: _inst(0x20, 'FADD'),
            0x30: _inst(0x30, 'FADD'),
            0x40: _inst(0x40, 'EXIT', flow='exit'),
        }
        with self.assertRaisesRegex(ValueError, 'non-uniform branch'):
            _verify_reg_range_pairing('r', 0x20, 0x30, 0x00, [0x40], succs, 'reg-sum', rows_pred)

        # Bypass edge avoiding the collective straight into 0x20 MUST still be refused.
        succs_bypass = {0x00: {0x10, 0x20, 0x40}, 0x10: {0x20}, 0x20: {0x30}, 0x30: {0x40}, 0x40: set()}
        rows_ok = {
            0x00: _inst(0x00, 'BRA', predicate='!P0', flow='branch'),
            0x10: _inst(0x10, 'WARPGROUP.ARRIVE'),
            0x20: _inst(0x20, 'FADD'),
            0x30: _inst(0x30, 'FADD'),
            0x40: _inst(0x40, 'EXIT', flow='exit'),
        }
        with self.assertRaisesRegex(ValueError, 'non-uniform branch'):
            _verify_reg_range_pairing('r', 0x20, 0x30, 0x00, [0x40], succs_bypass, 'reg-sum', rows_ok)

        # Non-uniform branch AFTER the collective skipping [0x30, 0x40] to EXIT 0x50 MUST still be refused.
        succs_post = {0x00: {0x10}, 0x10: {0x20}, 0x20: {0x30, 0x50}, 0x30: {0x40}, 0x40: {0x50}, 0x50: set()}
        rows_post = {
            0x00: _inst(0x00, 'NOP'),
            0x10: _inst(0x10, 'USETMAXREG.TRY_ALLOC.CTAPOOL'),
            0x20: _inst(0x20, 'BRA', predicate='P1', flow='branch'),
            0x30: _inst(0x30, 'FADD'),
            0x40: _inst(0x40, 'FADD'),
            0x50: _inst(0x50, 'EXIT', flow='exit'),
        }
        with self.assertRaisesRegex(ValueError, 'non-uniform branch'):
            _verify_reg_range_pairing('r', 0x30, 0x40, 0x00, [0x50], succs_post, 'reg-sum', rows_post)

        # Verify reg-sum summary emits pct_of_active_warp_cycles and active_local_warps.
        ctrl = Control(stall=1)
        body = [('FADD R0, R1, R2', ctrl.apply(0)), ('FADD R0, R0, R1', ctrl.apply(1)), ('EXIT', encode_exit(7, False, ctrl))]
        _, report = self.splice_kernel(
            90, body,
            [StandaloneSite(0x00, 'r start', name='r', phase='start'),
             StandaloneSite(0x10, 'r end', name='r', phase='end')],
            register_count=20, record_mode='reg-sum',
        )
        slab = cast(int, report['warp_slab_bytes'])
        buf = bytearray(slab * 2)
        # Warp 0 inactive (count=0), Warp 1 active with 2500 / 10000 SM cycles = 25.0%.
        HEADER.pack_into(buf, 0, 1000, 100, 0, 11000, 10100, 0)
        RECORD.pack_into(buf, 32, 0, 0)
        HEADER.pack_into(buf, slab, 1000, 100, 0, 11000, 10100, 0)
        RECORD.pack_into(buf, slab + 32, 2500, 10)
        scan = StandaloneScan(bytes(buf), report, (1, 1, 1), (64, 1, 1), sm_clock_mhz=1000.0)
        rs = cast(dict[str, dict[str, object]], collect_trace(scan)['reg_summary'])['r']
        self.assertEqual(rs['active_warps'], 1)
        self.assertEqual(rs['active_local_warps'], [1])
        self.assertEqual(rs['pct_of_active_warp_cycles'], 25.0)
