"""Service requests and deterministic scheduling on one SM."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from ..machine import MachineSpec


PartitionMode = Literal['core', 'one_subcore', 'all_subcores', 'unmapped']


@dataclass(frozen=True, slots=True)
class ServiceRequest:
    """Native unit work with its measured envelope, issue readiness and optional wait bound."""

    unit: str
    work: float
    partition_mode: PartitionMode
    subcore: int | None  # Physical partition index for one_subcore.
    start_ns: int
    end_ns: int
    ready_ns: int
    completion_bound_ns: int | None
    # Preserve attribution order when accumulating fractional demand into timeline buckets.
    visit_order: int = 0


@dataclass(frozen=True)
class QueuedJobResult:
    """One scheduled async operation on a work-conserving FIFO hardware unit."""

    arrive_rel_ns: float
    exec_start_rel_ns: float
    exec_end_rel_ns: float
    queue_wait_ns: float
    subcore: int | None
    job_index: int


def schedule_fifo_unit_jobs(
    jobs: Sequence[tuple[float, float, int | None]],
    subcore_count: int,
) -> list[QueuedJobResult]:
    """Schedule async jobs (arrive_rel_ns, service_ns, subcore_or_none) on a FIFO server.

    A concrete subcore selects one server. None reserves the shared schedule across
    all servers, including collectives and the aggregate estimate for unmapped warps.
    Scheduled intervals per server are strictly non-overlapping, guaranteeing physical
    utilization <= 100% while excess arrivals wait in the queue.
    """
    ordered = sorted(range(len(jobs)), key=lambda i: (jobs[i][0], jobs[i][1], -1 if jobs[i][2] is None else jobs[i][2]))
    server_free = [0.0] * max(1, subcore_count)
    results: list[QueuedJobResult] = []
    for job_index in ordered:
        arrive, service, sc = jobs[job_index]
        if service <= 0.0:
            continue
        elif sc is None:
            ready = max(server_free)
            exec_start = arrive if arrive >= ready else ready
            exec_end = exec_start + service
            for idx in range(len(server_free)):
                server_free[idx] = exec_end
            results.append(QueuedJobResult(arrive, exec_start, exec_end, exec_start - arrive, None, job_index))
        else:
            ready = server_free[sc]
            exec_start = arrive if arrive >= ready else ready
            exec_end = exec_start + service
            server_free[sc] = exec_end
            results.append(QueuedJobResult(arrive, exec_start, exec_end, exec_start - arrive, sc, job_index))
    return results


def fifo_peak_queue_depths(
    scheduled: Sequence[QueuedJobResult],
    bucket_rel_starts: Sequence[float],
    bucket_rel_ends: Sequence[float],
) -> tuple[tuple[int, ...], int]:
    """Compute per-bucket peak in-flight queue depth and overall max depth via sweep-line."""
    events: list[tuple[float, int]] = []
    for job in scheduled:
        events.append((job.arrive_rel_ns, 1))
        events.append((job.exec_end_rel_ns, -1))
    # Process exits (-1) before arrivals (+1) at equal timestamps so handoffs never double-count.
    events.sort(key=lambda item: (item[0], item[1]))
    num_buckets = len(bucket_rel_starts)
    depths: list[int] = [0] * num_buckets
    cur = 0
    overall_max = 0
    ev_idx = 0
    n_events = len(events)
    for b in range(num_buckets):
        b_lo = bucket_rel_starts[b]
        b_hi = bucket_rel_ends[b]
        while ev_idx < n_events and events[ev_idx][0] <= b_lo:
            cur += events[ev_idx][1]
            if cur > overall_max:
                overall_max = cur
            else:
                pass
            ev_idx += 1
        peak = cur
        while ev_idx < n_events and events[ev_idx][0] < b_hi:
            cur += events[ev_idx][1]
            if cur > peak:
                peak = cur
            else:
                pass
            if cur > overall_max:
                overall_max = cur
            else:
                pass
            ev_idx += 1
        depths[b] = peak
    while ev_idx < n_events:
        cur += events[ev_idx][1]
        if cur > overall_max:
            overall_max = cur
        else:
            pass
        ev_idx += 1
    return tuple(depths), overall_max


@dataclass(frozen=True, slots=True)
class ServicePlan:
    requests: tuple[ServiceRequest, ...]
    scheduled: tuple[QueuedJobResult, ...]

    def queue_summary(self, origin_ns: int, window_ns: int) -> dict[str, object] | None:
        """Compare scheduled completion with observed waits on this unit."""
        if not self.scheduled:
            return None
        waits = sorted(job.queue_wait_ns for job in self.scheduled)
        _, max_qdepth = fifo_peak_queue_depths(self.scheduled, (0.0,), (float(window_ns),))
        overruns: list[float] = []
        for job in self.scheduled:
            bound = self.requests[job.job_index].completion_bound_ns
            if bound is None:
                continue
            else:
                relative_bound = bound - origin_ns
            if job.exec_end_rel_ns > relative_bound + 50.0:
                overruns.append(job.exec_end_rel_ns - relative_bound)
            else:
                continue
        return {
            'timing_model': 'fifo_service_estimate',
            'completion_contradictions': len(overruns),
            'max_contradiction_ns': round(max(overruns, default=0.0), 1),
            'job_count': len(self.scheduled),
            'queued_jobs': sum(1 for w in waits if w > 0.5),
            'p50_wait_ns': round(waits[len(waits) // 2], 1),
            'p95_wait_ns': round(waits[min(len(waits) - 1, int(len(waits) * 0.95))], 1),
            'max_wait_ns': round(waits[-1], 1),
            'max_queue_depth': max_qdepth,
        }


class ServicePolicy(Protocol):
    """Plan the requests for one unit on one SM relative to its integer-ns origin."""

    def plan(self, requests: Sequence[ServiceRequest], spec: MachineSpec,
             origin_ns: int, clock_mhz: float) -> ServicePlan: ...


class SpanDemandPolicy:
    """Retain the measured envelopes for synchronous demand."""

    def plan(self, requests: Sequence[ServiceRequest], spec: MachineSpec,
             origin_ns: int, clock_mhz: float) -> ServicePlan:
        return ServicePlan(tuple(requests), ())


class FifoServicePolicy:
    """Schedule ready work, retaining the aggregate-capacity fallback for unmapped warps."""

    def plan(self, requests: Sequence[ServiceRequest], spec: MachineSpec,
             origin_ns: int, clock_mhz: float) -> ServicePlan:
        jobs: list[tuple[float, float, int | None]] = []
        for request in requests:
            width = spec.subcore_count if request.partition_mode in ('all_subcores', 'unmapped') else 1
            cycles = spec.service_cycles(request.unit, request.work, collective_subcores=width)
            duration_ns = cycles * 1000.0 / clock_mhz if request.work > 0.0 else 0.0
            jobs.append((float(request.ready_ns - origin_ns), duration_ns, request.subcore))
        return ServicePlan(tuple(requests), tuple(schedule_fifo_unit_jobs(jobs, spec.subcore_count)))
