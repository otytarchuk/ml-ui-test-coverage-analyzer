"""Priority suggestions for a project and failure groups for a run (M5 analytics)."""

from pydantic import BaseModel

from tca.db import Repository
from tca.db.models import PriorityReviewRow, Project, RunRow
from tca.domain import Priority, Severity, TestCase

# ------------------------------------------------------------------------- priorities


def apply_decisions(cases: list[TestCase], reviews: list[PriorityReviewRow]) -> list[TestCase]:
    """Cases with accepted priority / severity changes applied (if the TMS value is unchanged
    since the decision)."""
    accepted = {(r.case_external_id, r.field): r for r in reviews if r.status == "accepted"}
    out = []
    for c in cases:
        update = {}
        for fld, enum in (("priority", Priority), ("severity", Severity)):
            r = accepted.get((c.external_id, fld))
            current = getattr(c, fld)
            if r is not None and r.original == (current.value if current else None):
                update[fld] = enum(r.value)
        out.append(c.model_copy(update=update) if update else c)
    return out


class ReasonOut(BaseModel):
    label: str
    value: str
    contribution: float


class FieldSuggestion(BaseModel):
    field: str
    current: str | None  # TMS value
    suggested: str
    confidence: float | None
    current_probability: float | None
    probabilities: dict[str, float]
    flag: str  # missing | suspicious
    reasons: list[ReasonOut]
    decision: str | None = None  # accepted | rejected
    decided_value: str | None = None


class CaseSuggestions(BaseModel):
    case: str
    title: str
    section: str
    priority: str | None
    severity: str | None
    suggestions: list[FieldSuggestion]


class PriorityReport(BaseModel):
    model: str
    explained: bool
    cases: int
    open_missing: int
    open_suspicious: int
    accepted: int
    rejected: int
    items: list[CaseSuggestions]


def priority_report(repo: Repository, project: Project) -> PriorityReport:
    from tca.execution import get_risk_model
    from tca.ml.risk.model import PRIORITIES, HeuristicPrioritizer

    requirements = repo.requirements(project)
    tms = repo.test_cases(project)
    reviews = repo.priority_reviews(project)
    decided = {(r.case_external_id, r.field): r for r in reviews}
    model = get_risk_model()
    by_case: dict[str, list[FieldSuggestion]] = {}
    name = HeuristicPrioritizer.name
    if model is not None:
        name = model.name
        # Context features use the TMS values: the suggestions do not move while a reviewer
        # is working through them.
        for s in model.suggest(requirements, tms):
            if not s.flag:
                continue
            by_case.setdefault(s.case, []).append(
                FieldSuggestion(
                    field=s.field,
                    current=s.current,
                    suggested=s.suggested,
                    confidence=s.confidence,
                    current_probability=s.current_probability,
                    probabilities=s.probabilities,
                    flag=s.flag,
                    reasons=[
                        ReasonOut(label=r.label, value=r.value, contribution=r.contribution)
                        for r in s.reasons
                    ],
                )  # fmt: skip
            )
    elif tms:
        preds = HeuristicPrioritizer().predict_priority(requirements, tms)
        for c, p in zip(tms, preds, strict=True):
            far = c.priority and abs(PRIORITIES.index(c.priority) - PRIORITIES.index(p)) >= 2
            if c.priority is None or far:
                by_case.setdefault(c.external_id, []).append(
                    FieldSuggestion(
                        field="priority",
                        current=c.priority.value if c.priority else None,
                        suggested=p.value,
                        confidence=None,
                        current_probability=None,
                        probabilities={},
                        flag="suspicious" if far else "missing",
                        reasons=[],
                    )  # fmt: skip
                )

    items, counts = [], {"missing": 0, "suspicious": 0, "accepted": 0, "rejected": 0}
    for c in tms:
        sugg = by_case.get(c.external_id, [])
        for s in sugg:
            d = decided.get((c.external_id, s.field))
            if d is not None and d.original == s.current:
                s.decision, s.decided_value = d.status, d.value
                counts[d.status] += 1
            else:
                counts[s.flag] += 1
        if sugg:
            items.append(
                CaseSuggestions(
                    case=c.external_id,
                    title=c.title,
                    section=c.section,
                    priority=c.priority.value if c.priority else None,
                    severity=c.severity.value if c.severity else None,
                    suggestions=sugg,
                )
            )
    return PriorityReport(
        model=name,
        explained=model is not None,
        cases=len(tms),
        open_missing=counts["missing"],
        open_suspicious=counts["suspicious"],
        accepted=counts["accepted"],
        rejected=counts["rejected"],
        items=items,
    )


# ------------------------------------------------------------------------- failure groups

HISTORY_RUNS = 5


def run_failures(repo: Repository, run: RunRow) -> list:
    """Failure records of one run (sections looked up from the project's cases)."""
    from tca.ml.failures.records import from_case_run

    project = repo.s.get(Project, run.project_id)
    sections = {c.external_id: c.section for c in repo.test_cases(project)} if project else {}
    out = []
    for c in run.cases:
        rec = from_case_run(
            run.id, c.external_id, c.title, c.status, c.error, c.steps or [],
            sections.get(c.external_id, ""),
        )  # fmt: skip
        if rec is not None:
            out.append(rec)
    return out


class GroupMember(BaseModel):
    case: str
    title: str
    status: str
    step: str
    summary: str
    screenshot: str


class FailureGroup(BaseModel):
    id: int
    label: str
    kind: str
    step: str
    size: int
    members: list[GroupMember]
    earlier_runs: list[int]  # earlier runs where the same cause failed


class FailureGroups(BaseModel):
    run_id: int
    clusterer: str
    failures: int
    groups: list[FailureGroup]


def failure_groups(repo: Repository, run: RunRow) -> FailureGroups:
    import numpy as np

    from tca.execution import get_clusterer

    project = repo.s.get(Project, run.project_id)
    history = [
        r
        for r in (repo.list_runs(project, limit=HISTORY_RUNS + 10) if project else [])
        if r.id < run.id and r.status == "done"
    ][:HISTORY_RUNS]
    records = run_failures(repo, run)
    n_now = len(records)
    for r in history:
        records += run_failures(repo, r)
    clusterer = get_clusterer()
    if not n_now:
        return FailureGroups(run_id=run.id, clusterer=clusterer.name, failures=0, groups=[])
    labels = clusterer.cluster(records)
    sim = clusterer.similarity(records[:n_now]) if hasattr(clusterer, "similarity") else None
    groups = []
    for g in sorted({labels[i] for i in range(n_now)}):
        now = [i for i in range(n_now) if labels[i] == g]
        if sim is not None and len(now) > 1:
            medoid = now[int(np.argmax(sim[np.ix_(now, now)].mean(axis=1)))]
        else:
            medoid = now[0]
        m = records[medoid]
        earlier = sorted(
            {records[i].run_id for i in range(n_now, len(records)) if labels[i] == g},
            reverse=True,
        )
        groups.append(
            FailureGroup(
                id=len(groups) + 1,
                label=m.summary(),
                kind=m.kind,
                step=m.step_text,
                size=len(now),
                members=[
                    GroupMember(
                        case=records[i].case,
                        title=records[i].title,
                        status=records[i].status,
                        step=records[i].step_text,
                        summary=records[i].summary(),
                        screenshot=records[i].screenshot,
                    )
                    for i in now
                ],
                earlier_runs=earlier,
            )
        )
    groups.sort(key=lambda gr: (-gr.size, gr.members[0].case))
    for k, gr in enumerate(groups, start=1):
        gr.id = k
    return FailureGroups(run_id=run.id, clusterer=clusterer.name, failures=n_now, groups=groups)
