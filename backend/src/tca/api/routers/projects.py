from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from pydantic import BaseModel

from tca.api.deps import get_repo, require_project
from tca.connectors import parse_requirements_csv, parse_testrail_csv
from tca.connectors.testrail_api import TestRailClient, TestRailError, fetch_cases
from tca.core import compute_coverage, requirement_coverage
from tca.core.analytics import apply_decisions
from tca.core.run_metrics import CaseOutcome, requirement_status
from tca.core.traceability import with_accepted
from tca.db import Repository
from tca.db.models import Project
from tca.domain import CoverageSummary, RequirementCoverage, TestCase

router = APIRouter(prefix="/api/projects", tags=["projects"])
Repo = Annotated[Repository, Depends(get_repo)]


class ImportResponse(BaseModel):
    imported: int
    warnings: list[str] = []


@router.get("")
def list_projects(repo: Repo) -> list[str]:
    return repo.list_projects()


@router.post("/{name}/import/testcases")
async def import_test_cases(name: str, file: UploadFile, repo: Repo) -> ImportResponse:
    result = parse_testrail_csv(await file.read())
    project = repo.get_or_create_project(name)
    count = repo.upsert_test_cases(project, result.test_cases)
    return ImportResponse(imported=count, warnings=result.warnings)


class TestRailImport(BaseModel):
    url: str
    user: str
    api_key: str  # used for this request only, never stored
    project_id: int
    suite_id: int | None = None


@router.post("/{name}/import/testrail")
def import_testrail(name: str, body: TestRailImport, repo: Repo) -> ImportResponse:
    try:
        with TestRailClient(body.url, body.user, body.api_key) as client:
            result = fetch_cases(client, body.project_id, body.suite_id)
    except TestRailError as e:
        raise HTTPException(502, str(e)) from e
    project = repo.get_or_create_project(name)
    count = repo.upsert_test_cases(project, result.test_cases)
    return ImportResponse(imported=count, warnings=result.warnings)


@router.post("/{name}/import/requirements")
async def import_requirements(name: str, file: UploadFile, repo: Repo) -> ImportResponse:
    items = parse_requirements_csv(await file.read())
    project = repo.get_or_create_project(name)
    return ImportResponse(imported=repo.upsert_requirements(project, items))


@router.get("/{name}/testcases")
def list_test_cases(name: str, repo: Repo) -> list[TestCase]:
    return repo.test_cases(require_project(repo, name))


def linked_cases(repo: Repository, project: Project) -> list[TestCase]:
    """Test cases with TMS refs plus the links accepted in review, and accepted priority /
    severity changes applied."""
    accepted = {
        (d.requirement_key, d.case_external_id)
        for d in repo.trace_links(project)
        if d.status == "accepted"
    }
    cases = apply_decisions(repo.test_cases(project), repo.priority_reviews(project))
    return with_accepted(cases, accepted)


@router.get("/{name}/requirements")
def list_requirements(name: str, repo: Repo) -> list[RequirementCoverage]:
    project = require_project(repo, name)
    cases = linked_cases(repo, project)
    rows = requirement_coverage(repo.requirements(project), cases)
    latest = repo.latest_finished_run(project)
    if latest is not None:
        outcomes = [CaseOutcome(external_id=c.external_id, status=c.status) for c in latest.cases]
        status = requirement_status(cases, outcomes)
        for row in rows:
            row.last_status = status.get(row.key, "not_run") if row.test_ids else None
    return rows


@router.get("/{name}/coverage")
def coverage(name: str, repo: Repo) -> CoverageSummary:
    project = require_project(repo, name)
    return compute_coverage(repo.requirements(project), linked_cases(repo, project))
