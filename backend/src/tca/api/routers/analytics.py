"""Analytics: priority / severity suggestions and failure groups."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from tca.api.deps import get_repo, require_project
from tca.core.analytics import FailureGroups, PriorityReport, failure_groups, priority_report
from tca.db import Repository
from tca.domain import Priority, Severity

router = APIRouter(prefix="/api", tags=["analytics"])
Repo = Annotated[Repository, Depends(get_repo)]


@router.get("/projects/{name}/priorities")
def priorities(name: str, repo: Repo) -> PriorityReport:
    return priority_report(repo, require_project(repo, name))


class PriorityDecision(BaseModel):
    case: str
    field: Literal["priority", "severity"]
    status: Literal["accepted", "rejected"]
    value: str  # the suggested value (accepted) or the one kept (rejected)


@router.put("/projects/{name}/priorities/decisions")
def decide_priority(name: str, body: PriorityDecision, repo: Repo) -> PriorityDecision:
    project = require_project(repo, name)
    allowed = {p.value for p in (Priority if body.field == "priority" else Severity)}
    if body.value not in allowed:
        raise HTTPException(422, f"{body.value!r} is not a valid {body.field}")
    case = next((c for c in repo.test_cases(project) if c.external_id == body.case), None)
    if case is None:
        raise HTTPException(404, f"test case {body.case} not found")
    current = getattr(case, body.field)
    report = priority_report(repo, project)
    sugg = next(
        (
            s
            for it in report.items
            if it.case == body.case
            for s in it.suggestions
            if s.field == body.field
        ),
        None,
    )
    repo.set_priority_review(
        project,
        body.case,
        body.field,
        body.status,
        original=current.value if current else None,
        value=body.value,
        confidence=sugg.confidence if sugg else None,
        model=report.model,
    )
    return body


@router.delete("/projects/{name}/priorities/decisions", status_code=204)
def undo_priority(name: str, case: str, field: str, repo: Repo) -> None:
    if not repo.delete_priority_review(require_project(repo, name), case, field):
        raise HTTPException(404, "no decision for this case")


@router.get("/runs/{run_id}/failure-groups")
def run_failure_groups(run_id: int, repo: Repo) -> FailureGroups:
    run = repo.get_run(run_id)
    if run is None:
        raise HTTPException(404, f"run {run_id} not found")
    return failure_groups(repo, run)
