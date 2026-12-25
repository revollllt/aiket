"""Serve the timeline on loopback. Only a CLI path or an uploaded capture can be decoded."""
from __future__ import annotations

from collections.abc import Sequence
from functools import cache as once
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import prod
from multiprocessing import active_children
import os
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import BinaryIO
import webbrowser

from .decoded import CAPTURE_ERRORS, DecodedCaptures, DecodeInputs, DecodeOptions, SUFFIX, send_decoded
from .report import embedded_json, read_layouts, viewer_page

# A single launch or the native multi-rank layout. Never accept client paths.
CAPTURE_FILE = re.compile(
    r'(?:patched\.json|launch\.json|pm\.json|trace\.bin(?:\.gz)?|'
    r'ranks/(?:(?:launch|pm)_[A-Za-z0-9_.-]+\.json|trace_[A-Za-z0-9_.-]+\.bin(?:\.gz)?))'
)


def receive_capture(stream: BinaryIO, length: int, directory: Path) -> None:
    """Read a manifest line followed by the exact bytes of each selected file."""
    if length <= 0:
        raise ValueError('Expected a nonempty capture upload')
    header = stream.readline(min(length, 1024 * 1024))
    files = json.loads(header)
    if not isinstance(files, list) or not header.endswith(b'\n'):
        raise ValueError('Expected a capture file list')
    sizes: dict[str, int] = {}
    for item in files:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError('Expected a file name and byte count')
        name, size = item
        if not isinstance(name, str) or not CAPTURE_FILE.fullmatch(name) or name in sizes:
            raise ValueError(f'Invalid or duplicate capture file: {name!r}')
        if type(size) is not int or size < 0:
            raise ValueError(f'Invalid size for {name}')
        sizes[name] = size
    if sum(sizes.values()) + len(header) != length:
        raise ValueError('Inconsistent capture sizes')
    required = {'patched.json'}
    if not any(key.startswith('ranks/trace_') for key in sizes):
        required.add('launch.json')
        if 'trace.bin.gz' not in sizes:
            required.add('trace.bin')
    missing = required - sizes.keys()
    if missing:
        raise ValueError('Missing ' + ', '.join(sorted(missing)))
    if any(name.startswith('ranks/') for name in sizes):
        (directory / 'ranks').mkdir()
    for name, size in sizes.items():
        with (directory / name).open('xb') as sink:
            while size:
                chunk = stream.read(min(size, 1024 * 1024))
                if not chunk:
                    raise ValueError(f'Truncated upload: {name}')
                sink.write(chunk)
                size -= len(chunk)


def launch_sizes(folders: Sequence[Path]) -> list[tuple[str, int]]:
    """Name each launch in decoding order and count the CTAs in its grid, so the browser can show progress."""
    sizes = []
    for folder, captures in zip(folders, read_layouts(folders), strict=True):
        for number, capture in enumerate(captures):
            parts = [folder.name] if len(folders) > 1 else []
            if len(captures) > 1:
                parts.append(f"rank {capture.launch.get('rank', number)}")
            grid, _ = capture.shape()
            sizes.append((' · '.join(parts), prod(grid)))
    return sizes


def serve(inputs: Sequence[Path] = (), *, port: int = 0, open_browser: bool = True, combine: bool = False,
          options: DecodeOptions = DecodeOptions(), cache: DecodedCaptures | None = None) -> None:
    """Keep the UI open across imports. The browser owns the trace tabs."""
    roots = [path.resolve() for path in inputs]
    archives = {path for path in roots if path.is_file() and path.name.lower().endswith(SUFFIX)}
    if archives and combine:
        raise ValueError('--combine takes raw capture directories. Open prepared traces separately.')
    for path in roots:
        if path not in archives and not (path / 'patched.json').is_file():
            raise ValueError(f'Expected a capture folder containing patched.json or an .aiket.jsonl.gz file: {path}')
    initial = [roots] if combine else [[path] for path in roots]
    names = [' + '.join(p.name.removesuffix(SUFFIX) for p in group) for group in initial]
    page = viewer_page(interactive=True).replace('<!--CAPTURES-->', '')
    assets = {
        '/': ('text/html; charset=utf-8', page.encode()),
        '/loader.js': ('text/javascript; charset=utf-8', Path(__file__).with_name('loader.js').read_bytes()),
        '/initial': ('application/json', embedded_json(names).encode()),
    }

    @once
    def announce_cache() -> None:
        if cache:
            print(f'Decoded captures are kept in {cache.directory}, up to {cache.limit / 1024**3:g} GB. '
                  'Use --no-cache to turn this off.', flush=True)

    class Viewer(BaseHTTPRequestHandler):
        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except (BrokenPipeError, ConnectionResetError) as error:
                # Cancel can close the socket during upload, headers or decoding.
                self.close_connection = True
                self.log_message('Client disconnected: %s', error)

        def do_GET(self) -> None:
            if self.headers.get('Host') not in hosts:
                return self.send_error(403)
            if self.path not in assets:
                return self.send_error(404)
            mime, body = assets[self.path]
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                             "style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            host = self.headers.get('Host', '')
            if host not in hosts or self.headers.get('Origin') != 'http://' + host:
                return self.send_error(403)
            preload = re.fullmatch(r'/initial/([0-9]{1,9})', self.path)
            if preload and int(preload[1]) < len(initial):
                group = initial[int(preload[1])]
            elif self.path == '/decode' and self.headers.get('Content-Type') == 'application/octet-stream':
                group = []
            else:
                return self.send_error(404)

            if group and group[0] in archives:
                try:
                    with group[0].open('rb') as source:
                        self.send_trace(source)
                except FileNotFoundError:
                    return self.send_error(404)
                return

            with TemporaryDirectory(prefix='aiket-ui-') as temporary:
                try:
                    if not group:
                        # The folder name becomes the pass name and part of the cache key.
                        group = [Path(temporary, 'capture')]
                        group[0].mkdir()
                        receive_capture(self.rfile, int(self.headers.get('Content-Length', '0')), group[0])
                    launches = launch_sizes(group)
                    # Options on an explicitly preloaded kernel must not label unrelated later drops.
                    inputs = DecodeInputs(group, options if preload or not roots else DecodeOptions())
                    entry = cache.open(inputs.key) if cache else None
                except ConnectionError:
                    raise
                except CAPTURE_ERRORS as error:
                    self.send_response(400)
                    self.send_header('Content-Type', 'text/plain; charset=utf-8')
                    self.end_headers()
                    self.wfile.write(str(error).encode())
                    return
                announce_cache()
                if entry is None:
                    self.send_trace_headers(launches)
                    send_decoded(self.wfile, inputs, cache)
                else:
                    with entry:
                        self.send_trace(entry, launches)

        def send_trace(self, source: BinaryIO, launches: Sequence[tuple[str, int]] = ()) -> None:
            self.send_trace_headers(launches, os.fstat(source.fileno()).st_size)
            copyfileobj(source, self.wfile, 1024 * 1024)

        def send_trace_headers(self, launches: Sequence[tuple[str, int]], size: int | None = None) -> None:
            """Begin a gzip JSON Lines response. Its rows arrive while the rest is still decoding."""
            self.send_response(200)
            self.send_header('Content-Type', 'application/x-ndjson')
            self.send_header('Content-Encoding', 'gzip')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Aiket-Launches', json.dumps(launches))
            if size is not None:
                self.send_header('Content-Length', str(size))
            self.end_headers()

    with ThreadingHTTPServer(('127.0.0.1', port), Viewer) as server:
        hosts = {f'127.0.0.1:{server.server_port}', f'localhost:{server.server_port}'}
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'AIKET UI  {url}  (Ctrl+C to stop)', flush=True)
        if open_browser and not webbrowser.open(url):
            print('Open the URL above in a browser.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('AIKET UI stopped.', flush=True)
        finally:
            for process in active_children():
                process.terminate()
