"""Unit tests for deterministic U <-> M site matching and `aiket show` formatting."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from subprocess import CompletedProcess
import struct
import tempfile
import unittest
from unittest.mock import patch

from aiket.__main__ import main
from aiket.elf import discover_single_kernel, elf_function_names
from aiket.match import match_sites_between_cubins
from aiket.show import format_trace_summary


SAMPLE_U_LISTING = """
//--------------------- .text.demo_kernel --------------------------
\t.section\t.text.demo_kernel,"ax",@progbits
.text.demo_kernel:
\t//## File "/work/demo.cu", line 10
        /*0000*/                   LDC R1, c[0x0][0x28] ;
        /*0010*/                   S2R R10, SR_TID.X ;
        /*0020*/                   MOV R3, RZ ;
.L_x_1:
\t//## File "/work/demo.cu", line 15
        /*0030*/                   LDG.E R8, desc[UR6][R4.64] ;
\t//## File "/work/demo.cu", line 16
        /*0040*/                   FFMA R8, R8, 1.5, R7 ;
\t//## File "/work/demo.cu", line 18
        /*0050*/                   IADD3 R3, R3, 0x1, RZ ;
        /*0060*/                   ISETP.LT.AND P0, PT, R3, R9, PT ;
        /*0070*/               @P0 BRA `(.L_x_1) ;
\t//## File "/work/demo.cu", line 20
        /*0080*/                   STG.E desc[UR6][R4.64], R8 ;
        /*0090*/                   EXIT ;
//--------------------- SYMBOLS --------------------------
"""

SAMPLE_M_LISTING = """
//--------------------- .text.demo_kernel --------------------------
\t.section\t.text.demo_kernel,"ax",@progbits
.text.demo_kernel:
\t//## File "/work/demo.cu", line 10
        /*0000*/                   LDC R1, c[0x0][0x28] ;
        /*0010*/                   S2R R10, SR_TID.X ;
        /*0020*/                   MOV R20, RZ ;
.L_x_1:
\t//## File "/work/demo.cu", line 14
        /*0030*/                   VIADD R15, R20, 0xfffffffe ;
        /*0040*/                   ISETP.NE.U32.AND P2, PT, R15, 0x5a1e7001, PT ;
        /*0050*/              @!P2 PMTRIG 0x101 ;
\t//## File "/work/demo.cu", line 15
        /*0060*/                   LDG.E R8, desc[UR6][R4.64] ;
\t//## File "/work/demo.cu", line 16
        /*0070*/                   FFMA R8, R8, 1.5, R7 ;
\t//## File "/work/demo.cu", line 17
        /*0080*/                   PMTRIG 0x102 ;
\t//## File "/work/demo.cu", line 18
        /*0090*/                   IADD3 R20, R20, 0x1, RZ ;
        /*00a0*/                   ISETP.LT.AND P0, PT, R20, R9, PT ;
        /*00b0*/               @P0 BRA `(.L_x_1) ;
\t//## File "/work/demo.cu", line 20
        /*00c0*/                   STG.E desc[UR6][R4.64], R8 ;
        /*00d0*/                   EXIT ;
//--------------------- SYMBOLS --------------------------
"""


class MatchAndShowTests(unittest.TestCase):
    def test_elf_kernel_discovery_and_ambiguity(self) -> None:
        for kernels in ([], ['first'], ['first', 'second']):
            section_names = ['', '.shstrtab', '.text', '.nv.info', *('.text.' + name for name in kernels)]
            names = b'\0'.join(name.encode() for name in section_names) + b'\0'
            header = struct.pack('<16sHHIQQQIHHHHHH', b'\x7fELF\x02\x01\x01', 2, 190, 1,
                                 0, 0, 64, 90, 64, 0, 0, 64, len(section_names), 1)
            sections = bytearray()
            for index, name in enumerate(section_names):
                name_offset = names.index(name.encode() + b'\0')
                sections.extend(struct.pack('<IIQQQQIIQQ', name_offset, 3 if index == 1 else 1, 0, 0,
                                            64 * (1 + len(section_names)) if index == 1 else 0,
                                            len(names) if index == 1 else 0, 0, 0, 1, 0))
            image = header + sections + names
            with self.subTest(kernels=kernels):
                self.assertEqual(elf_function_names(image), kernels)
                if len(kernels) == 1:
                    self.assertEqual(discover_single_kernel(image), kernels[0])
                else:
                    with self.assertRaisesRegex(ValueError, f'--kernel.*found {len(kernels)}'):
                        discover_single_kernel(image)

    def test_marked_trace_requires_opt_in_for_unresolved_payload(self) -> None:
        marked_listing = SAMPLE_M_LISTING.replace('R15, R20, 0xfffffffe', 'R15, R27, 0xfffffffe')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, marked = root / 'U.cubin', root / 'M.cubin'
            original.touch()
            marked.write_bytes(b'\x00AIKET_SITE:1:start:loop_body\x00AIKET_SITE:2:end:loop_body\x00')
            argv = ['aiket', 'trace', '--cubin', str(original), '--marked', str(marked),
                    '--kernel', 'demo_kernel', '--out-dir', directory, '--dry-run']
            listings = [CompletedProcess([], 0, stdout=listing) for listing in (SAMPLE_U_LISTING, marked_listing)]
            report = dict(original_slots=10, new_slots=14, original_register_count=8,
                          candidate_register_count=8, warp_slab_bytes=64)
            stdout = StringIO()
            with (
                patch('aiket.lineinfo.shutil.which', return_value='nvdisasm'),
                patch('aiket.match.Cubin.parse'),
                patch('aiket.lineinfo.subprocess.run', side_effect=listings * 2),
                patch('aiket.__main__.optimize_standalone', return_value=report) as splice,
                redirect_stdout(stdout),
            ):
                with patch('sys.argv', argv), self.assertRaisesRegex(SystemExit, r'--sites .*--allow-review'):
                    main()
                splice.assert_not_called()
                candidate = root / 'sites.json'
                self.assertEqual(json.loads(candidate.read_text())['matching_summary']['needs_review'], 1)
                self.assertIn('AIKET Matched Sites', stdout.getvalue())
                self.assertIn('unresolved payload register R27', stdout.getvalue())
                with patch('sys.argv', [*argv, '--allow-review']):
                    main()
                self.assertEqual(splice.call_args.args, (original, candidate, root / 'patched.cubin'))

    def test_match_aiket_sentinels_recovers_u_pc_and_affine_payload(self) -> None:
        m_bytes = b'\x00AIKET_SITE:1:start:loop_body\x00AIKET_SITE:2:end:loop_body\x00'
        plan = match_sites_between_cubins(SAMPLE_U_LISTING, SAMPLE_M_LISTING, m_bytes, 'demo_kernel')
        summary = plan['matching_summary']
        assert isinstance(summary, dict)
        self.assertEqual(summary['total_sites'], 2)
        self.assertEqual(summary['auto_resolved'], 2)
        self.assertEqual(summary['needs_review'], 0)

        sites = plan['sites']
        assert isinstance(sites, list)
        s1, s2 = sites[0], sites[1]
        self.assertEqual(s1['name'], 'loop_body')
        self.assertEqual(s1['phase'], 'start')
        self.assertEqual(s1['original_pc'], 0x30)
        # R20 in M maps to R3 in U, with affine offset -2 from VIADD R15, R20, 0xfffffffe!
        self.assertEqual(s1['payload_register'], 3)
        self.assertEqual(s1['payload_addend'], -2)

        self.assertEqual(s2['name'], 'loop_body')
        self.assertEqual(s2['phase'], 'end')
        self.assertEqual(s2['original_pc'], 0x50)
        self.assertIsNone(s2['payload_register'])
        self.assertEqual(s2['payload_addend'], 0)

    def test_format_trace_summary_renders_table(self) -> None:
        decoded: dict[str, object] = {
            'kernel': 'demo_kernel',
            'active_warps': 8,
            'anchored_sms': 2,
            'effective_sm_clock_mhz': 1850.5,
            'total_events': 32,
            'total_ranges': 16,
            'unmatched_events': 0,
            'overflow_warps': 0,
            'phase_stats': {
                'loop_body': {
                    'count': 16,
                    'min_ns': 300,
                    'median_ns': 420,
                    'p95_ns': 510,
                    'max_ns': 600,
                    'median_sm_cycles': 777,
                },
            },
            'ranges': [
                {
                    'warp_index': 0,
                    'cta_id': [0, 0, 0],
                    'warp_in_cta': 0,
                    'sm_id': 4,
                    'name': 'loop_body',
                    'start_ns': 1000,
                    'end_ns': 1600,
                    'duration_ns': 600,
                    'duration_sm_cycles': 1110,
                    'payload': 2,
                },
            ],
        }
        rendered = format_trace_summary(decoded)
        self.assertIn('AIKET Standalone Trace Summary', rendered)
        self.assertIn('loop_body', rendered)
        self.assertIn('1850.50 MHz', rendered)
        self.assertIn('Payload summary: 1 unique values', rendered)

    def test_timer_store_and_unrelated_pmtrig_are_not_sentinels(self) -> None:
        listing = """.text.demo_kernel:
        /*0000*/ CS2R.32 R0, SR_GLOBALTIMERLO ;
        /*0010*/ STS [UR4], R0 ;
        /*0020*/ PMTRIG 0x1 ;
        /*0030*/ EXIT ;
        """
        with self.assertRaisesRegex(ValueError, 'No AIKET sentinel'):
            match_sites_between_cubins(SAMPLE_U_LISTING, listing, b'', 'demo_kernel')

    def test_sentinel_metadata_uses_only_declared_ids(self) -> None:
        from aiket.match import extract_aiket_site_metadata
        blob = b'\x00AIKET_SITE:1:start:softmax\x00AIKET_SITE:2:end:softmax\x00AIKET_SITE:5:sync:mid\x00'
        meta = extract_aiket_site_metadata(blob)
        self.assertEqual(meta[1], ('start', 'softmax'))
        self.assertEqual(meta[2], ('end', 'softmax'))
        self.assertEqual(meta[5], ('sync', 'mid'))
        self.assertNotIn(63, meta)
        self.assertEqual(extract_aiket_site_metadata(b'AIKET_SITE:63:point:last\x00'), {63: ('point', 'last')})


if __name__ == '__main__':
    unittest.main()
