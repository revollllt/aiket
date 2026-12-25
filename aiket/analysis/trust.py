"""Grade how far a recorded interval can be attributed to the instructions between its probes."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, NamedTuple, cast

Grade = Literal['measured', 'bounded', 'unknown']


class EndpointGrade(NamedTuple):
    grade: Grade
    reason: str | None


class SiteTrust(NamedTuple):
    opens: EndpointGrade
    closes: EndpointGrade


def site_trust(report: Mapping[str, object]) -> dict[int, SiteTrust]:
    """Grade each site as the opening and as the closing boundary of an interval."""
    pending = EndpointGrade('unknown', 'Probe boundaries have not been audited')
    entries = cast(list[Mapping[str, object]], report['sites'])
    return {cast(int, entry['site_id']): SiteTrust(pending, pending) for entry in entries}


def interval_grade(trust: Mapping[int, SiteTrust], start_site: int, end_site: int, *,
                   reliable: bool = True) -> EndpointGrade:
    """Combine both endpoints. Unreliable warp records override any site grade."""
    if not reliable:
        return EndpointGrade('unknown', 'Incomplete or ambiguous warp records')
    order: tuple[Grade, ...] = ('measured', 'bounded', 'unknown')
    opens, closes = trust[start_site].opens, trust[end_site].closes
    return max(opens, closes, key=lambda endpoint: order.index(endpoint.grade))
