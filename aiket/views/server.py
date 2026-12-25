"""Serve the timeline on loopback. Only a CLI path or an uploaded capture can be decoded."""
from __future__ import annotations

from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import TextIOWrapper
import json
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import BinaryIO
import webbrowser

from .report import embedded_json, viewer_page, write_block, write_report_data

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


def serve(inputs: Sequence[Path] = (), *, port: int = 0, open_browser: bool = True,
          combine: bool = False, infer_async: bool = False, async_plan: Path | None = None,
          tasks: Sequence[str] = (), task_keys: Sequence[str] = (), task_ends: Sequence[int] = (),
          task_names: Path | None = None) -> None:
    """Keep the UI open across imports. The browser owns the trace tabs."""
    roots = [path.resolve() for path in inputs]
    archives = {path for path in roots if path.is_file() and path.name.lower().endswith('.aiket.jsonl.gz')}
    if archives and combine:
        raise ValueError('--combine takes raw capture directories. Open prepared traces separately.')
    for path in roots:
        if path not in archives and not (path / 'patched.json').is_file():
            raise ValueError(f'Expected a capture folder containing patched.json or an .aiket.jsonl.gz file: {path}')
    initial = [roots] if combine else [[path] for path in roots]
    names = [' + '.join(p.name.removesuffix('.aiket.jsonl.gz') for p in group) for group in initial]
    page = viewer_page(interactive=True).replace('<!--CAPTURES-->', '')
    assets = {
        '/': ('text/html; charset=utf-8', page.encode()),
        '/loader.js': ('text/javascript; charset=utf-8', Path(__file__).with_name('loader.js').read_bytes()),
        '/initial': ('application/json', embedded_json(names).encode()),
    }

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
                        self.send_response(200)
                        self.send_header('Content-Type', 'application/x-ndjson')
                        self.send_header('Content-Encoding', 'gzip')
                        self.send_header('Cache-Control', 'no-store')
                        self.end_headers()
                        copyfileobj(source, self.wfile, 1024 * 1024)
                except FileNotFoundError:
                    return self.send_error(404)
                return

            with TemporaryDirectory(prefix='aiket-ui-') as temporary:
                if not group:
                    try:
                        receive_capture(self.rfile, int(self.headers.get('Content-Length', '0')), Path(temporary))
                    except ConnectionError:
                        raise
                    except (ValueError, OSError) as error:
                        self.send_response(400)
                        self.send_header('Content-Type', 'text/plain; charset=utf-8')
                        self.end_headers()
                        self.wfile.write(str(error).encode())
                        return
                    group = [Path(temporary)]
                self.send_response(200)
                self.send_header('Content-Type', 'application/x-ndjson')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                # Stream per CTA so the UI can count progress and index incoming rows
                # while Python is still decoding the rest of the launch.
                output = TextIOWrapper(self.wfile, encoding='utf-8', write_through=True)
                try:
                    # Options on an explicitly preloaded kernel must not label unrelated later drops.
                    if preload or not roots:
                        write_report_data(output, group[0], json_lines=True, passes=group[1:], infer_async=infer_async,
                                          async_plan=async_plan, tasks=tasks, task_keys=task_keys, task_ends=task_ends,
                                          task_names=task_names)
                    else:
                        write_report_data(output, group[0], json_lines=True)
                except ConnectionError:
                    raise
                except (ValueError, TypeError, OSError, EOFError, KeyError, IndexError) as error:
                    write_block(output, 'error', embedded_json(str(error)), json_lines=True)
                finally:
                    output.detach()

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
