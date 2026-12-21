"""Build warp slabs, save captures and read the report's embedded JSON."""
import json
import struct
import subprocess
import sys
from pathlib import Path

GRID = (2, 1, 1)
BLOCK = (64, 1, 1)


def warp_slab(capacity: int, sm: int, entry: tuple[int, int], exit: tuple[int, int],
              records: list[tuple[int, int, int]], *, head: int = 0) -> bytes:
    """Pack (global ns, SM cycle) anchors and ordinary (site ID, absolute cycle, payload) records."""
    header = struct.pack('<QIIQII', *entry, sm, *exit, head)
    words = b''.join(struct.pack('<II', ((cycle << 6) | site) & 0xffffffff, payload)
                     for site, cycle, payload in records)
    return (header + words).ljust(32 + 8 * capacity, b'\0')


def capture_bytes(mode: str, rank: int = 0) -> tuple[bytes, dict[str, object], dict[str, object]]:
    capacity = 16
    slab = 32 + capacity * 8
    sites = [('A', 'start'), ('A', 'end'), ('B', 'push'), ('pop', 'pop'),
             ('point', 'mark'), ('anchor', 'sync')]
    report = dict(kernel='example', capacity_per_warp=capacity, warp_slab_bytes=slab,
                  warp_header_bytes=32, warp_record_bytes=8, overflow_mode=mode,
                  sites=[dict(site_id=i, name=name, phase=phase, payload_ur=3, payload_addend=1)
                         for i, (name, phase) in enumerate(sites, 1)])
    launch = dict(grid=list(GRID), block=list(BLOCK), rank=rank, hostname='node',
                  host_launch_monotonic_ns=100000 + 300 * rank, host_sync_monotonic_ns=101000 + 300 * rank)
    buf = bytearray(4 * slab)
    for i in range(4):
        clock = (1 << 26) - 10 + 50 * i
        entry = (1 << 32) + 200 * i + 10000 * rank
        # The selected CTA shares an SM with a later warp. Its first few
        # nanoseconds interpolate differently if those other anchors are dropped.
        sm = 7 if i != 1 else 8
        exit_ns = entry + 200 + 20 * i
        rotation = 3 if mode == 'ring' else 0
        struct.pack_into('<QIIQII', buf, i * slab, entry, clock, sm, exit_ns, clock + 120, 32 + 8 * rotation)
        timeline = [(1, 1), (1, 2), (3, 3), (5, 4), (2, 5), (6, 6), (0, 0), (2, 8),
                    (3, 9), (4, 10), (4, 11), (2, 12), (1, 13), (2, 13), (5, 14), (3, 15)]
        for position, (site, delta) in enumerate(timeline):
            slot = (position + rotation) % capacity
            word = (((clock + delta) & ((1 << 26) - 1)) << 6) | site
            if site == 6:
                payload = (entry + 15) & 0xffffffff
            elif site == 0:
                word, payload = clock + 6, (entry + 15) >> 32
            else:
                payload = position + 5 * i
            struct.pack_into('<II', buf, i * slab + 32 + 8 * slot, word, payload)
    return bytes(buf), report, launch


def save_capture(directory: Path, mode: str = 'stop', rank: int = 0) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    raw, report, launch = capture_bytes(mode, rank)
    (directory / 'trace.bin').write_bytes(raw)
    (directory / 'patched.json').write_text(json.dumps(report))
    (directory / 'launch.json').write_text(json.dumps(launch))


def report_json(html: str, name: str) -> str:
    return html.split(f'id="{name}" type="application/json">')[1].split('</script>')[0]


def cli(*args: str | Path) -> str:
    return subprocess.run([sys.executable, '-m', 'aiket', *args], check=True, text=True, capture_output=True).stdout
