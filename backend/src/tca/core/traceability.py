"""Traceability matrix: requirements x test cases.

A link comes from one of three places:

* `tms` - the case's `refs` in the test management system;
* `accepted` - a suggestion a reviewer accepted here;
* `suggested` - the trace linker thinks the case tests the requirement (not yet reviewed).

A TMS link the linker finds very unlikely is flagged as `doubtful` (a typo in a ref, or a
case that has drifted away from its requirement).
"""

from typing import Literal

import numpy as np
from pydantic import BaseModel

from tca.domain import Priority, Requirement, TestCase

# A TMS/accepted link below this linker score is shown as doubtful.
DOUBTFUL_BELOW = 0.1

Source = Literal["tms", "accepted", "suggested"]


class TraceLink(BaseModel):
    requirement: str
    case: str
    source: Source
    score: float | None = None
    doubtful: bool = False


class TraceRequirement(BaseModel):
    key: str
    title: str
    priority: Priority | None
    component: str
    covered: bool  # by a TMS or accepted link
    status: str | None  # worst status of its linked cases in the latest run


class TraceCase(BaseModel):
    id: str
    title: str
    section: str
    status: str | None  # in the latest finished run, None if never run


class TraceSummary(BaseModel):
    requirements: int
    covered: int
    covered_with_suggestions: int
    suggested_links: int
    doubtful_links: int
    unlinked_cases: int  # cases with no TMS or accepted link


class TraceMatrix(BaseModel):
    linker: str
    threshold: float
    requirements: list[TraceRequirement]
    cases: list[TraceCase]
    links: list[TraceLink]
    rejected: list[TraceLink]
    summary: TraceSummary


REQ_ORDER = ["failed", "error", "needs_review", "manual_check", "passed"]


def with_accepted(cases: list[TestCase], accepted: set[tuple[str, str]]) -> list[TestCase]:
    """Cases whose refs also include the links accepted in review."""
    extra: dict[str, list[str]] = {}
    for req, case in sorted(accepted):
        extra.setdefault(case, []).append(req)
    return [
        c.model_copy(update={"refs": c.refs + [r for r in extra[c.external_id] if r not in c.refs]})
        if c.external_id in extra
        else c
        for c in cases
    ]


def build_matrix(
    requirements: list[Requirement],
    cases: list[TestCase],
    scores: np.ndarray | None,
    suggested: np.ndarray | None,
    decisions: dict[tuple[str, str], str],
    case_status: dict[str, str],
    linker: str = "",
    threshold: float = 0.0,
) -> TraceMatrix:
    """`scores` / `suggested` are (requirements x cases) linker output (None: no linker);
    `decisions` maps (requirement, case) to "accepted" / "rejected"."""
    keys = [r.key for r in requirements]
    known = set(keys)
    links: list[TraceLink] = []
    rejected: list[TraceLink] = []

    def score(i: int, j: int) -> float | None:
        return None if scores is None else round(float(scores[i, j]), 4)

    for j, c in enumerate(cases):
        tms = {r for r in c.refs if r in known}
        for i, key in enumerate(keys):
            decision = decisions.get((key, c.external_id))
            s = score(i, j)
            if key in tms or decision == "accepted":
                links.append(
                    TraceLink(
                        requirement=key,
                        case=c.external_id,
                        source="tms" if key in tms else "accepted",
                        score=s,
                        doubtful=s is not None and s < DOUBTFUL_BELOW,
                    )
                )
            elif suggested is not None and suggested[i, j]:
                target = rejected if decision == "rejected" else links
                target.append(
                    TraceLink(requirement=key, case=c.external_id, source="suggested", score=s)
                )

    linked_cases: dict[str, list[str]] = {}
    for lk in links:
        if lk.source != "suggested":
            linked_cases.setdefault(lk.requirement, []).append(lk.case)
    covered = set(linked_cases)
    with_suggestions = covered | {lk.requirement for lk in links if lk.source == "suggested"}

    def req_status(key: str) -> str | None:
        statuses = [case_status[c] for c in linked_cases.get(key, []) if c in case_status]
        if not linked_cases.get(key):
            return None
        if not statuses:
            return "not_run"
        return next((s for s in REQ_ORDER if s in statuses), "passed")

    tms_or_accepted = {lk.case for lk in links if lk.source != "suggested"}
    return TraceMatrix(
        linker=linker,
        threshold=threshold,
        requirements=[
            TraceRequirement(
                key=r.key,
                title=r.title,
                priority=r.priority,
                component=r.component,
                covered=r.key in covered,
                status=req_status(r.key),
            )
            for r in requirements
        ],
        cases=[
            TraceCase(
                id=c.external_id,
                title=c.title,
                section=c.section,
                status=case_status.get(c.external_id),
            )
            for c in cases
        ],
        links=links,
        rejected=rejected,
        summary=TraceSummary(
            requirements=len(requirements),
            covered=len(covered),
            covered_with_suggestions=len(with_suggestions),
            suggested_links=sum(lk.source == "suggested" for lk in links),
            doubtful_links=sum(lk.doubtful for lk in links),
            unlinked_cases=sum(c.external_id not in tms_or_accepted for c in cases),
        ),
    )
