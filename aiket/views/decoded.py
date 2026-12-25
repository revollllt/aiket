"""Decode captures in a separate process and keep the result for the next open."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json
from multiprocessing import active_children, get_context
import os
from pathlib import Path
from shutil import copyfileobj, rmtree
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import time
from typing import BinaryIO
import warnings

from .report import DECODE_PROCESSES, embedded_json, unwind_on_signals, write_block, write_report_data

SUFFIX = '.aiket.jsonl.gz'
SCRATCH = '.partial-'
CACHE_LIMIT_BYTES = 2 * 1024**3
# What a malformed or incomplete capture can raise. The browser shows the message.
CAPTURE_ERRORS = (ValueError, TypeError, OSError, EOFError, KeyError, IndexError, RecursionError)
WARNED = 3  # Exit code of a decoder that finished and printed a warning.
STARTING = Lock()  # Held while a decoder starts, and for good once the viewer stops.


@dataclass(frozen=True)
class DecodeOptions:
    """Command-line choices that change the decoded data."""
    infer_async: bool = False
    async_plan: Path | None = None
    tasks: tuple[str, ...] = ()
    task_keys: tuple[str, ...] = ()
    task_ends: tuple[int, ...] = ()
    task_names: Path | None = None


def content_digest(stream: BinaryIO) -> str:
    digest = sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


class DecodeInputs:
    """One trace to decode, and every file that can change the result.

    That is each file of a capture folder, since the decoder may read any of them, the option
    files and the AIKET package. Page templates and scripts only change how the data is shown.
    """

    def __init__(self, folders: Sequence[Path], options: DecodeOptions) -> None:
        self.folders = folders
        self.options = options
        package = Path(__file__).parents[1]
        found = {f'aiket/{path.relative_to(package)}': path for path in package.rglob('*')
                 if path.suffix not in ('.pyc', '.html', '.js')}
        for number, folder in enumerate(folders):
            for path in (*folder.glob('*'), *folder.glob('ranks/*')):
                found[f'{number}/{folder.name}/{path.relative_to(folder)}'] = path
        self.files = {name: path for name, path in sorted(found.items())
                      if path.is_file() and not path.name.startswith('.')}
        for name, option in (('async_plan', options.async_plan), ('task_names', options.task_names)):
            if option is not None:
                self.files[name] = option
        states = {name: path.stat() for name, path in self.files.items()}
        self.stamps = {name: (state.st_size, state.st_mtime_ns) for name, state in states.items()}

    @cached_property
    def key(self) -> str:
        """Identify the result by content, so a copied or uploaded capture finds the same entry."""
        digests = []
        for name, path in self.files.items():
            with path.open('rb') as stream:
                digests.append((name, content_digest(stream)))
        return sha256(json.dumps([digests, asdict(self.options)], default=str).encode()).hexdigest()

    def unchanged(self) -> bool:
        return DecodeInputs(self.folders, self.options).stamps == self.stamps


def cache_directory() -> Path:
    base = os.environ.get('XDG_CACHE_HOME', '')
    # The runtime injector keeps its own files in the parent folder.
    return (Path(base) if os.path.isabs(base) else Path.home() / '.cache') / 'aiket' / 'decoded'


class DecodedCaptures:
    """Decoded captures on disk. Each entry is a prepared trace that `aiket ui` can also open directly.

    The name of an entry holds its key and the digest of its own bytes. One rename publishes both, and
    a damaged entry shows without decompressing it.
    """

    def __init__(self, directory: Path, limit: int = CACHE_LIMIT_BYTES) -> None:
        self.directory = directory
        self.limit = limit
        self.prepare()

    def prepare(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.directory.chmod(0o700)

    def open(self, key: str) -> BinaryIO | None:
        """Return an intact entry, or None when the capture has to be decoded."""
        self.prepare()  # The user may have deleted the folder since the viewer started.
        for path in self.directory.glob(f'{key}.*{SUFFIX}'):
            try:
                entry = path.open('rb')
            except FileNotFoundError:
                continue  # Another viewer removed it.
            if f'{key}.{content_digest(entry)}{SUFFIX}' == path.name:
                entry.seek(0)
                os.utime(entry.fileno())  # Eviction goes by the modification time.
                return entry
            entry.close()
            print(f'Decoding again, because {path} is damaged.', file=sys.stderr)
            path.unlink(missing_ok=True)
        return None

    def store(self, key: str, complete: Path) -> None:
        """Publish a finished file from the same file system, then drop the least recently used entries."""
        if complete.stat().st_size > self.limit:
            # It would push out every other entry, and then itself.
            print(f'The decoded capture is not kept, because it is over the cache limit of {self.limit / 1024**3:g} GB.',
                  file=sys.stderr)
            return
        with complete.open('rb') as stream:
            digest = content_digest(stream)
            os.fsync(stream.fileno())  # Otherwise the new name can reach the disk before the data.
        complete.chmod(0o600)
        complete.replace(self.directory / f'{key}.{digest}{SUFFIX}')
        entries = []
        for entry in os.scandir(self.directory):
            try:
                state = entry.stat()
            except FileNotFoundError:
                continue  # Another viewer removed it.
            if entry.name.endswith(SUFFIX):
                entries.append((state.st_mtime_ns, state.st_size, entry.path))
            elif entry.name.startswith(SCRATCH) and time.time() - state.st_mtime > 24 * 3600:
                rmtree(entry.path, ignore_errors=True)  # Left by a viewer that was killed.
        total = 0
        for _, size, path in sorted(entries, reverse=True):
            total += size
            if total > self.limit:
                Path(path).unlink(missing_ok=True)


def user_cache() -> DecodedCaptures | None:
    """Open the cache of this user. It only saves time, so a read-only home folder must not stop the viewer."""
    directory = cache_directory()
    try:
        return DecodedCaptures(directory)
    except OSError as error:
        print(f'Decoded captures are not kept, because {directory} cannot be written ({error.strerror}). '
              'Every open decodes again. Use --no-cache to leave out this message.', file=sys.stderr)
        return None


def _decode(path: Path, folders: Sequence[Path], options: DecodeOptions) -> None:
    """Child process entry. Exit code 0 means that the file holds a complete decode to keep."""
    unwind_on_signals()
    # Without a time in the header, two viewers that decode the same capture store the same entry.
    with (gzip.GzipFile(path, 'wb', compresslevel=1, mtime=0) as packed, TextIOWrapper(packed, encoding='utf-8') as stream,
          warnings.catch_warnings(record=True) as raised):
        try:
            write_report_data(stream, folders[0], json_lines=True, passes=folders[1:], infer_async=options.infer_async,
                              async_plan=options.async_plan, tasks=options.tasks, task_keys=options.task_keys,
                              task_ends=options.task_ends, task_names=options.task_names, processes=DECODE_PROCESSES)
        except Exception as error:
            write_block(stream, 'error', embedded_json(str(error)), json_lines=True)
            if not isinstance(error, CAPTURE_ERRORS):
                raise
            sys.exit(1)
    for warning in raised:
        warnings.showwarning(warning.message, warning.category, warning.filename, warning.lineno)
    if raised:
        sys.exit(WARNED)  # A kept result would open without the warning.


def stop_decoders() -> None:
    """Stop every decoder of a viewer that is about to exit. A request that comes to start one later waits forever."""
    STARTING.acquire()
    for process in active_children():
        process.terminate()


def send_decoded(sink: BinaryIO, inputs: DecodeInputs, cache: DecodedCaptures | None) -> None:
    """Decode in a child process and send its gzip file while it grows. Keep the file only if it is complete.

    A child imports the AIKET sources as they are now, even if they changed after the viewer started.
    """
    with TemporaryDirectory(prefix=SCRATCH, dir=cache.directory if cache else None) as scratch:
        path = Path(scratch, 'trace.gz')
        path.touch()
        process = get_context('spawn').Process(target=_decode, args=(path, inputs.folders, inputs.options))
        with STARTING:
            process.start()
        try:
            with path.open('rb') as source:
                while process.exitcode is None:
                    copyfileobj(source, sink, 1024 * 1024)
                    process.join(0.05)
                copyfileobj(source, sink, 1024 * 1024)
        finally:
            process.terminate()
            process.join()
        if process.exitcode < 0:
            print(f'The decoder was stopped by signal {-process.exitcode}. The trace is incomplete.', file=sys.stderr)
        if cache and process.exitcode == 0:
            try:
                # A capture or source file that changed meanwhile no longer matches the key.
                if inputs.unchanged():
                    cache.store(inputs.key, path)
            except OSError as error:
                # The browser has the whole trace. A deleted folder only means that the next open decodes again.
                print(f'The decoded capture is not kept: {error}', file=sys.stderr)
