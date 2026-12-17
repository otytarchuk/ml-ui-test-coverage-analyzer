"""Traceability: matrix with suggested links, reviewer decisions, exports."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from tca.api.deps import get_repo, require_project
from tca.core.export import to_html, to_xlsx
from tca.core.traceability import TraceMatrix, build_matrix
from tca.db import Repository
from tca.db.models import Project

router = APIRouter(prefix="/api/projects/{name}/trace", tags=["traceability"])
Repo = Annotated[Repository, Depends(get_repo)]


def matrix_for(repo: Repository, project: Project) -> TraceMatrix:
    from tca.execution import get_linker
    from tca.ml.trace.model import decide

    requirements = repo.requirements(project)
    cases = repo.test_cases(project)
    scores = suggested = None
    name, threshold = "", 0.0
    if requirements and cases:
        linker = get_linker()
        scores = linker.score(requirements, cases)
        suggested = decide(scores, linker.threshold, linker.extra_threshold)
        name, threshold = linker.name, linker.threshold
    decisions = {
        (d.requirement_key, d.case_external_id): d.status for d in repo.trace_links(project)
    }
    run = repo.latest_finished_run(project)
    status = {c.external_id: c.status for c in run.cases} if run else {}
    return build_matrix(requirements, cases, scores, suggested, decisions, status, name, threshold)


@router.get("")
def trace_matrix(name: str, repo: Repo) -> TraceMatrix:
    return matrix_for(repo, require_project(repo, name))


class Decision(BaseModel):
    requirement: str
    case: str
    status: Literal["accepted", "rejected"]


@router.put("/links")
def decide_link(name: str, body: Decision, repo: Repo) -> Decision:
    project = require_project(repo, name)
    if body.requirement not in {r.key for r in repo.requirements(project)}:
        raise HTTPException(404, f"requirement {body.requirement} not found")
    if body.case not in {c.external_id for c in repo.test_cases(project)}:
        raise HTTPException(404, f"test case {body.case} not found")
    matrix = matrix_for(repo, project)
    link = next(
        (
            lk
            for lk in matrix.links + matrix.rejected
            if lk.requirement == body.requirement and lk.case == body.case
        ),
        None,
    )
    repo.set_trace_link(
        project,
        body.requirement,
        body.case,
        body.status,
        score=link.score if link else None,
        model=matrix.linker,
    )
    return body


@router.delete("/links", status_code=204)
def undo_decision(name: str, requirement: str, case: str, repo: Repo) -> None:
    if not repo.delete_trace_link(require_project(repo, name), requirement, case):
        raise HTTPException(404, "no decision for this link")


@router.get("/export.xlsx")
def export_xlsx(name: str, repo: Repo) -> Response:
    data = to_xlsx(matrix_for(repo, require_project(repo, name)), name)
    return Response(
        data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="traceability-{name}.xlsx"'},
    )


@router.get("/export.html")
def export_html(name: str, repo: Repo) -> Response:
    html = to_html(matrix_for(repo, require_project(repo, name)), name)
    return Response(
        html,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="traceability-{name}.html"'},
    )
