"""The cache never returns a damaged entry, and no decoder or temporary file outlives its parent."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr
import errno
from http.client import HTTPConnection
from io import StringIO
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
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


def save_endless_capture(folder: Path) -> Path:
    """Write a rank whose trace is a pipe that never ends, so that its decoder cannot finish. Return the pipe."""
    _, report, launch = capture_bytes('stop')
    (folder / 'ranks').mkdir(parents=True)
    (folder / 'patched.json').write_text(json.dumps(report))
    (folder / 'ranks' / 'launch_0.json').write_text(json.dumps(launch))
    pipe = folder / 'ranks' / 'trace_0.bin.gz'
    os.mkfifo(pipe)
    return pipe


def wait_for_reader(pipe: Path) -> int:
    """Return the write end once a decoder reads the pipe."""
    limit = time.monotonic() + 20
    while time.monotonic() < limit:
        try:
            return os.open(pipe, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as error:
            if error.errno != errno.ENXIO:
                raise
            time.sleep(0.02)
    raise TimeoutError('No decoder opened the trace')


def group_ends(group: int, seconds: float) -> bool:
    limit = time.monotonic() + seconds
    while time.monotonic() < limit:
        try:
            os.killpg(group, 0)
        except (ProcessLookupError, PermissionError):  # macOS denies a signal to a group of ended processes.
            return True
        time.sleep(0.02)
    return False


class StopTests(unittest.TestCase):
    @contextmanager
    def decoding(self, command: list[str]) -> Iterator[tuple[subprocess.Popen[str], Path]]:
        """Run a command in its own process group until its decoder reads the endless trace."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipe = save_endless_capture(root / 'run')
            for name in ('tmp', 'cache', 'out'):
                (root / name).mkdir()
            # Background jobs ignore SIGINT and hand that down, so set it as a terminal would.
            process = subprocess.Popen(
                [sys.executable, '-u', *(part.format(root=root) for part in command)], text=True, start_new_session=True,
                env={**os.environ, 'TMPDIR': str(root / 'tmp'), 'XDG_CACHE_HOME': str(root / 'cache')},
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))
            writer = connection = None
            try:
                if 'report' not in command:
                    host = process.stdout.readline().split()[2].removeprefix('http://').rstrip('/')
                    connection = HTTPConnection(host)
                    connection.request('POST', '/initial/0', b'', {'Origin': 'http://' + host})
                writer = wait_for_reader(pipe)
                yield process, root
            finally:
                process.poll()  # An ended process stays in its group until then.
                if not group_ends(process.pid, 0.1):
                    os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
                if connection:
                    connection.close()
                if writer is not None:
                    os.close(writer)

    def assert_nothing_left(self, process: subprocess.Popen[str], root: Path) -> None:
        self.assertTrue(group_ends(process.pid, 5), 'A decoder outlived its parent')
        self.assertEqual([path for name in ('tmp', 'cache', 'out') for path in (root / name).rglob('*')
                          if path not in (root / 'cache' / 'aiket', root / 'cache' / 'aiket' / 'decoded')], [])

    def test_every_way_to_stop_ends_the_decoders_and_removes_their_files(self) -> None:
        report = ['-m', 'aiket', 'report', '{root}/run', '-o', '{root}/out/run.aiket.jsonl.gz']
        for command, ended in ((report, 128), (['-m', 'aiket', 'ui', '{root}/run', '--no-open'], 0)):
            # Kill reaches the parent only. A terminal signals the whole group.
            for number, whole_group in ((signal.SIGTERM, False), (signal.SIGHUP, False), (signal.SIGHUP, True), (signal.SIGINT, True)):
                with self.subTest(command=command[2], signal=number.name, group=whole_group), self.decoding(command) as (process, root):
                    (os.killpg if whole_group else os.kill)(process.pid, number)
                    self.assertEqual(process.wait(10), ended and ended + number)
                    self.assert_nothing_left(process, root)

    def test_a_request_that_arrives_while_the_viewer_stops_starts_no_decoder(self) -> None:
        # The request holds back until the viewer has looked for decoders to stop.
        script = """
import sys, threading, time
from pathlib import Path
from aiket.__main__ import main
from aiket.views import decoded
stopping, find, start = threading.Event(), decoded.active_children, decoded.DecodedCaptures.open
def held(cache, key):
    Path(sys.argv[1], 'ready').touch()
    stopping.wait()
    return start(cache, key)
def found():
    children = find()
    stopping.set()
    time.sleep(0.5)
    return children
decoded.DecodedCaptures.open, decoded.active_children = held, found
if __name__ == '__main__':
    main(['ui', sys.argv[1] + '/run', '--no-open'])
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_endless_capture(root / 'run')
            process = subprocess.Popen([sys.executable, '-u', '-c', script, str(root)], text=True, start_new_session=True,
                                       env={**os.environ, 'XDG_CACHE_HOME': str(root / 'cache')},
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            try:
                host = process.stdout.readline().split()[2].removeprefix('http://').rstrip('/')
                connection = HTTPConnection(host)
                self.addCleanup(connection.close)
                connection.request('POST', '/initial/0', b'', {'Origin': 'http://' + host})
                limit = time.monotonic() + 10
                while not (root / 'ready').exists() and time.monotonic() < limit:
                    time.sleep(0.02)
                process.terminate()
                self.assertEqual(process.wait(5), 0)
                self.assertTrue(group_ends(process.pid, 5))
            finally:
                process.poll()  # An ended process stays in its group until then.
                if not group_ends(process.pid, 0.1):
                    os.killpg(process.pid, signal.SIGKILL)
                process.communicate()

    def run_with_signals(self, script: str) -> tuple[int, str]:
        prelude = 'import os, signal\nfrom aiket.views.report import unwind_on_signals\nsend = lambda number: os.kill(os.getpid(), number)\n'
        result = subprocess.run([sys.executable, '-c', prelude + script], text=True, capture_output=True)
        return result.returncode, result.stdout

    def test_a_second_signal_does_not_interrupt_the_cleanup(self) -> None:
        self.assertEqual(self.run_with_signals("""
unwind_on_signals()
try:
    send(signal.SIGHUP)
finally:
    send(signal.SIGHUP)
    send(signal.SIGTERM)
    print('clean')
"""), (128 + signal.SIGHUP, 'clean\n'))

    def test_nohup_keeps_the_viewer_alive_after_logout(self) -> None:
        self.assertEqual(self.run_with_signals("""
signal.signal(signal.SIGHUP, signal.SIG_IGN)
unwind_on_signals()
send(signal.SIGHUP)
print('alive')
send(signal.SIGTERM)
"""), (128 + signal.SIGTERM, 'alive\n'))
