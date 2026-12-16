"""Review queue: steps the grounder wasn't sure about, and the reviewer's answers."""

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from tca.api.deps import get_repo, require_project
from tca.db import Repository
from tca.db.models import GroundingLabel
from tca.executor.dom import Candidate
from tca.executor.grounding import Scored, filter_pool
from tca.executor.memory import memory_key, norm

router = APIRouter(prefix="/api", tags=["review"])

MAX_CHOICES = 15


def _choices(a: dict) -> list[Scored]:
    """The grounder's top picks, then other elements that fit the action.

    The right element can be missing from the top 5 (six identical "Add to cart" buttons
    push the cart link out), so the reviewer also sees the rest of the plausible pool.
    """
    ranked = [Scored.model_validate(r) for r in a["ranked"]]
    seen = {r.tca_id for r in ranked}
    pool = filter_pool(
        a["action"]["type"], [Candidate.model_validate(c) for c in a["candidates"]], "", ""
    )
    extra = [Scored.of(c, 0.0) for c in pool if c.tca_id not in seen]
    return (ranked + extra)[:MAX_CHOICES]


Repo = Annotated[Repository, Depends(get_repo)]


class ReviewItem(BaseModel):
    run_id: int
    case: str
    title: str
    phase: str
    step: int
    action: int
    step_text: str
    kind: str
    target: str
    context: str
    error: str
    screenshot: str
    url_path: str
    candidates: list[Scored]
    answer: str | None = None  # selector already saved for this step, if any


class Answer(BaseModel):
    run_id: int
    case: str
    phase: str
    step: int
    action: int
    tca_id: str


class LabelOut(BaseModel):
    id: int
    run_id: int | None
    case: str
    step_text: str
    kind: str
    target: str
    context: str
    url_path: str
    selector: str
    description: str
    created_at: datetime | None


def _label_out(label: GroundingLabel) -> LabelOut:
    return LabelOut(
        id=label.id,
        run_id=label.run_id,
        case=label.case_external_id,
        step_text=label.step_text,
        kind=label.kind,
        target=label.target,
        context=label.context,
        url_path=label.url_path,
        selector=label.selector,
        description=label.description,
        created_at=label.created_at,
    )


@router.get("/projects/{name}/review")
def review_queue(name: str, repo: Repo) -> list[ReviewItem]:
    """Grounding questions from the latest finished run, oldest step first."""
    project = require_project(repo, name)
    run = repo.latest_finished_run(project)
    if run is None:
        return []
    answers = {
        (lb.kind, lb.target, lb.context, lb.url_path): lb.selector for lb in repo.labels(project)
    }
    items = []
    for case in run.cases:
        for step in case.steps or []:
            for i, a in enumerate(step.get("actions", [])):
                if a["status"] != "needs_review" or not a.get("candidates"):
                    continue
                act = a["action"]
                key = (str(act["type"]), norm(act["target"]), norm(act["context"]), a["url_path"])
                items.append(
                    ReviewItem(
                        run_id=run.id,
                        case=case.external_id,
                        title=case.title,
                        phase=step["phase"],
                        step=step["idx"],
                        action=i,
                        step_text=step["action_text"],
                        kind=act["type"],
                        target=act["target"],
                        context=act["context"],
                        error=a["error"],
                        screenshot=step.get("screenshot", ""),
                        url_path=a["url_path"],
                        candidates=_choices(a),
                        answer=answers.get(key),
                    )
                )
    return items


@router.post("/projects/{name}/review", status_code=201)
def answer(name: str, body: Answer, repo: Repo) -> LabelOut:
    project = require_project(repo, name)
    run = repo.get_run(body.run_id)
    if run is None or run.project_id != project.id:
        raise HTTPException(404, f"run {body.run_id} not found")
    case = next((c for c in run.cases if c.external_id == body.case), None)
    step = next(
        (
            s
            for s in (case.steps if case else [])
            if s["phase"] == body.phase and s["idx"] == body.step
        ),
        None,
    )
    if step is None or body.action >= len(step["actions"]):
        raise HTTPException(404, "step not found in this run")
    a = step["actions"][body.action]
    chosen = next((c for c in a.get("candidates", []) if c["tca_id"] == body.tca_id), None)
    if chosen is None:
        raise HTTPException(422, f"element {body.tca_id} was not on the page")
    cand = Candidate.model_validate(chosen)
    act = a["action"]
    kind, target, context, _ = memory_key(act["type"], act["target"], act["context"], "")
    label = repo.save_label(
        project,
        GroundingLabel(
            run_id=run.id,
            case_external_id=body.case,
            step_text=step["action_text"],
            kind=kind,
            target=target,
            context=context,
            url_path=a["url_path"],
            selector=cand.stable_selector(),
            description=cand.describe(),
            gold_tca_id=cand.tca_id,
            candidates=a["candidates"],
        ),
    )
    return _label_out(label)


@router.get("/projects/{name}/labels")
def list_labels(name: str, repo: Repo) -> list[LabelOut]:
    return [_label_out(lb) for lb in repo.labels(require_project(repo, name))]


@router.delete("/projects/{name}/labels/{label_id}", status_code=204)
def delete_label(name: str, label_id: int, repo: Repo) -> None:
    project = require_project(repo, name)
    label = repo.s.get(GroundingLabel, label_id)
    if label is None or label.project_id != project.id:
        raise HTTPException(404, f"label {label_id} not found")
    repo.s.delete(label)
