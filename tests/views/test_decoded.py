"""The cache never returns a damaged entry and never stops the viewer."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from aiket.views.decoded import DecodedCaptures
from aiket.views.report import write_report_data
from tests.fixtures.capture import capture_bytes, save_capture
from tests.views.test_viewer import post, running_viewer, upload_body


def store(cache: DecodedCaptures, key: str, content: bytes) -> None:
    partial = cache.directory / '.partial-test'
    partial.write_bytes(content)
    cache.store(key, partial)


class CacheTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def expected(self) -> bytes:
        stream = StringIO()
        write_report_data(stream, self.root / 'run', json_lines=True)
        return stream.getvalue().encode()

    def test_a_damaged_entry_is_a_miss_and_goes_away(self) -> None:
        cache = DecodedCaptures(self.root / 'cache')
        content = bytes(range(256)) * 8
        damages: dict[str, Callable[[bytes], bytes]] = dict(
            truncated=lambda data: data[:1000], emptied=lambda data: b'',
            flipped=lambda data: data[:700] + bytes([data[700] ^ 1]) + data[701:], extended=lambda data: data + b'\0')
        for name, damage in damages.items():
            with self.subTest(damage=name):
                store(cache, 'key', content)
                store(cache, 'other', content)
                entry = next(cache.directory.glob('key.*'))
                entry.write_bytes(damage(content))
                with redirect_stderr(StringIO()) as messages:
                    self.assertIsNone(cache.open('key'))
                self.assertIn(f'{entry} is damaged', messages.getvalue())
                self.assertFalse(entry.exists())
                with cache.open('other') as intact:
                    self.assertEqual(intact.read(), content)

    def test_entries_reach_the_disk_before_they_get_their_name(self) -> None:
        cache = DecodedCaptures(self.root / 'cache')
        published: list[list[Path]] = []
        with mock.patch('aiket.views.decoded.os.fsync', side_effect=lambda number: published.append(list(cache.directory.glob('key*')))):
            store(cache, 'key', b'content')
        self.assertEqual(published, [[]])
        self.assertEqual(len(list(cache.directory.glob('key*'))), 1)

    def test_an_entry_over_the_limit_does_not_evict_the_others(self) -> None:
        cache = DecodedCaptures(self.root / 'cache', limit=250)
        store(cache, 'small', b'x' * 100)
        with redirect_stderr(StringIO()) as messages:
            store(cache, 'large', b'x' * 251)
        self.assertIn('over the cache limit', messages.getvalue())
        self.assertIsNone(cache.open('large'))
        with cache.open('small') as entry:
            self.assertEqual(len(entry.read()), 100)

    def test_viewer_replaces_a_damaged_entry_and_a_deleted_folder(self) -> None:
        save_capture(self.root / 'run')
        entries, expected = self.root / 'cache' / 'aiket' / 'decoded', self.expected()
        with running_viewer(self.root / 'cache', self.root / 'run') as host:
            self.assertEqual(post(host, '/initial/0')[2], expected)
            stored, = entries.iterdir()
            intact = stored.read_bytes()
            stored.write_bytes(intact[:len(intact) // 2])
            self.assertEqual(post(host, '/initial/0')[2], expected)
            self.assertEqual([(path, path.read_bytes()) for path in entries.iterdir()], [(stored, intact)])
            entries.rename(self.root / 'moved')
            self.assertEqual(post(host, '/initial/0')[2], expected)
            self.assertEqual([path.name for path in entries.iterdir()], [stored.name])

    def test_viewer_starts_without_a_cache_when_its_folder_cannot_be_written(self) -> None:
        save_capture(self.root / 'run')
        # A file in place of the folder fails for every user, also for root.
        (self.root / 'cache').write_text('')
        log = self.root / 'log'
        with running_viewer(self.root / 'cache', self.root / 'run', log=log) as host:
            self.assertEqual(post(host, '/initial/0')[2], self.expected())
        self.assertRegex(log.read_text(), r'not kept, because .*decoded cannot be written .*--no-cache')

    def test_a_decode_with_a_warning_repeats_it_at_every_open(self) -> None:
        save_capture(self.root / 'run')
        log = self.root / 'log'
        with running_viewer(self.root / 'cache', self.root / 'run', '--task', 'typo=0x10-0x9990', log=log) as host:
            self.assertEqual({post(host, '/initial/0')[2] for _ in range(2)}, {self.expected()})
        self.assertEqual(log.read_text().count('No adjacent recorded probes matched --task typo=0x10-0x9990'), 2)

    def test_deeply_nested_metadata_is_an_ordinary_error(self) -> None:
        raw, report, _ = capture_bytes('stop')
        body = upload_body({'patched.json': json.dumps(report).encode(), 'launch.json': b'[' * 200000 + b']' * 200000,
                            'trace.bin': raw})
        with running_viewer(self.root / 'cache') as host:
            status, _, content = post(host, '/decode', body)
        self.assertEqual(status, 400)
        self.assertIn(b'JSON', content)
