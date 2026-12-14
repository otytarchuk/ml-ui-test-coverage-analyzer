from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel

from tca.api.deps import get_repo, require_project
from tca.core.run_metrics import CaseOutcome, RunSummary, summarize
from tca.db import Repository, session_scope
from tca.db.models import Project, RunRow
from tca.execution import execute_run
from tca.executor.config import ProjectConfig

router = APIRouter(prefix="/api", tags=["runs"])
Repo = Annotated[Repository, Depends(get_repo)]


class RunRequest(BaseModel):
    base_url: str | None = None
    cases: list[str] | None = None


class RunOut(BaseModel):
    id: int
    status: str
    base_url: str
    parser: str
    grounder: str
    threshold: float | None
    margin: float | None
    total_cases: int
    finished_cases: int
    error: str
    created_at: datetime | None
    started_at: datetime | None
    finished_at: datetime | None
    summary: RunSummary


class CaseOut(BaseModel):
    external_id: str
    title: str
    priority: str | None
    severity: str | None
    status: str
    duration_ms: int
    error: str
    trace: str
    steps: list[dict] | None = None


class RunDetail(RunOut):
    cases: list[CaseOut]


def _outcomes(run: RunRow) -> list[CaseOutcome]:
    return [
        CaseOutcome(external_id=c.external_id, status=c.status, priority=c.priority, steps=c.steps)
        for c in run.cases
    ]


def _run_out(run: RunRow, project_case_count: int) -> dict:
    return {
        "id": run.id,
        "status": run.status,
        "base_url": run.base_url,
        "parser": run.parser,
        "grounder": run.grounder,
        "threshold": run.threshold,
        "margin": run.margin,
        "total_cases": run.total_cases,
        "finished_cases": len(run.cases),
        "error": run.error,
        "created_at": run.created_at,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "summary": summarize(_outcomes(run), project_case_count),
    }


@router.get("/projects/{name}/config")
def get_config(name: str, repo: Repo) -> ProjectConfig:
    return ProjectConfig.model_validate(require_project(repo, name).config or {})


@router.put("/projects/{name}/config")
def put_config(name: str, config: ProjectConfig, repo: Repo) -> ProjectConfig:
    repo.set_project_config(require_project(repo, name), config.model_dump())
    return config


@router.post("/projects/{name}/runs", status_code=202)
async def start_run(
    name: str, body: RunRequest, request: Request, background: BackgroundTasks
) -> RunOut:
    # Own transaction: the run row must be committed before a worker can pick it up.
    with session_scope() as s:
        repo = Repository(s)
        project = require_project(repo, name)
        config = ProjectConfig.model_validate(project.config or {})
        base_url = body.base_url or config.run_base_url or config.base_url
        if not base_url:
            raise HTTPException(400, "no base_url: pass one or set it in the project config")
        run = repo.create_run(project, base_url, body.cases)
        out = RunOut.model_validate(_run_out(run, len(repo.test_cases(project))))

    pool = getattr(request.app.state, "arq", None)
    if pool is not None:
        await pool.enqueue_job("run_job", out.id)
    else:
        background.add_task(execute_run, out.id)
    return out


@router.get("/projects/{name}/runs")
def list_runs(name: str, repo: Repo) -> list[RunOut]:
    project = require_project(repo, name)
    total = len(repo.test_cases(project))
    return [RunOut.model_validate(_run_out(r, total)) for r in repo.list_runs(project)]


def _get_run(repo: Repository, run_id: int) -> RunRow:
    run = repo.get_run(run_id)
    if run is None:
        raise HTTPException(404, f"run {run_id} not found")
    return run


@router.get("/runs/{run_id}")
def get_run(run_id: int, repo: Repo) -> RunDetail:
    run = _get_run(repo, run_id)
    project = repo.s.get(Project, run.project_id)
    project_cases = len(repo.test_cases(project)) if project else run.total_cases
    return RunDetail.model_validate(
        {
            **_run_out(run, project_cases),
            "cases": [
                CaseOut.model_validate(c, from_attributes=True).model_copy(update={"steps": None})
                for c in run.cases
            ],
        }
    )


@router.get("/runs/{run_id}/cases/{external_id}")
def get_case_run(run_id: int, external_id: str, repo: Repo) -> CaseOut:
    run = _get_run(repo, run_id)
    for c in run.cases:
        if c.external_id == external_id:
            return CaseOut.model_validate(c, from_attributes=True)
    raise HTTPException(404, f"case {external_id} not in run {run_id}")
