import re
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from tca.db.models import (
    CaseRunRow,
    GroundingLabel,
    PriorityReviewRow,
    Project,
    RequirementRow,
    RunRow,
    StepRow,
    TestCaseRow,
    TraceLinkRow,
)
from tca.domain import Priority, Requirement, Severity, Step, TestCase


def natural_key(value: str) -> list[int | str]:
    """'REQ-2' sorts before 'REQ-10'."""
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", value)]


class Repository:
    def __init__(self, session: Session) -> None:
        self.s = session

    # projects -----------------------------------------------------------------------------
    def get_or_create_project(self, name: str) -> Project:
        project = self.s.scalar(select(Project).where(Project.name == name))
        if project is None:
            project = Project(name=name)
            self.s.add(project)
            self.s.flush()
        return project

    def get_project(self, name: str) -> Project | None:
        return self.s.scalar(select(Project).where(Project.name == name))

    def list_projects(self) -> list[str]:
        return list(self.s.scalars(select(Project.name).order_by(Project.name)))

    # upserts ------------------------------------------------------------------------------
    def upsert_requirements(self, project: Project, items: list[Requirement]) -> int:
        existing = {
            r.key: r
            for r in self.s.scalars(
                select(RequirementRow).where(RequirementRow.project_id == project.id)
            )
        }
        for item in items:
            row = existing.get(item.key) or RequirementRow(project_id=project.id, key=item.key)
            row.title = item.title
            row.description = item.description
            row.priority = item.priority.value if item.priority else None
            row.component = item.component
            self.s.add(row)
        return len(items)

    def upsert_test_cases(self, project: Project, items: list[TestCase]) -> int:
        existing = {
            c.external_id: c
            for c in self.s.scalars(
                select(TestCaseRow)
                .where(TestCaseRow.project_id == project.id)
                .options(selectinload(TestCaseRow.steps))
            )
        }
        for item in items:
            row = existing.get(item.external_id) or TestCaseRow(
                project_id=project.id, external_id=item.external_id
            )
            row.title = item.title
            row.section = item.section
            row.test_type = item.test_type
            row.priority = item.priority.value if item.priority else None
            row.severity = item.severity.value if item.severity else None
            row.preconditions = item.preconditions
            row.refs = list(item.refs)
            row.steps = [
                StepRow(idx=s.idx, action=s.action, expected=s.expected) for s in item.steps
            ]
            self.s.add(row)
        return len(items)

    # reads --------------------------------------------------------------------------------
    def requirements(self, project: Project) -> list[Requirement]:
        rows = sorted(
            self.s.scalars(select(RequirementRow).where(RequirementRow.project_id == project.id)),
            key=lambda r: natural_key(r.key),
        )
        return [
            Requirement(
                key=r.key,
                title=r.title,
                description=r.description,
                priority=Priority(r.priority) if r.priority else None,
                component=r.component,
            )
            for r in rows
        ]

    def test_cases(self, project: Project) -> list[TestCase]:
        rows = self.s.scalars(
            select(TestCaseRow)
            .where(TestCaseRow.project_id == project.id)
            .options(selectinload(TestCaseRow.steps))
            .order_by(TestCaseRow.id)
        )
        return [
            TestCase(
                external_id=c.external_id,
                title=c.title,
                section=c.section,
                test_type=c.test_type,
                priority=Priority(c.priority) if c.priority else None,
                severity=Severity(c.severity) if c.severity else None,
                preconditions=c.preconditions,
                refs=list(c.refs or []),
                steps=[Step(idx=s.idx, action=s.action, expected=s.expected) for s in c.steps],
            )
            for c in rows
        ]

    # config -------------------------------------------------------------------------------
    def set_project_config(self, project: Project, config: dict) -> None:
        project.config = config
        self.s.add(project)

    # runs ---------------------------------------------------------------------------------
    def create_run(
        self, project: Project, base_url: str, case_filter: list[str] | None = None
    ) -> RunRow:
        run = RunRow(
            project_id=project.id,
            status="queued",
            base_url=base_url,
            case_filter=case_filter or None,
            parser="",
            grounder="",
            total_cases=0,
            error="",
        )
        self.s.add(run)
        self.s.flush()
        return run

    def get_run(self, run_id: int) -> RunRow | None:
        return self.s.get(RunRow, run_id, options=[selectinload(RunRow.cases)])

    def list_runs(self, project: Project, limit: int = 50) -> list[RunRow]:
        return list(
            self.s.scalars(
                select(RunRow)
                .where(RunRow.project_id == project.id)
                .options(selectinload(RunRow.cases))
                .order_by(RunRow.id.desc())
                .limit(limit)
            )
        )

    def latest_finished_run(self, project: Project) -> RunRow | None:
        return self.s.scalar(
            select(RunRow)
            .where(RunRow.project_id == project.id, RunRow.status == "done")
            .options(selectinload(RunRow.cases))
            .order_by(RunRow.id.desc())
            .limit(1)
        )

    def add_case_run(self, run: RunRow, row: CaseRunRow) -> None:
        row.run_id = run.id
        self.s.add(row)

    # grounding labels (review queue) -----------------------------------------------------
    def labels(self, project: Project) -> list[GroundingLabel]:
        return list(
            self.s.scalars(
                select(GroundingLabel)
                .where(GroundingLabel.project_id == project.id)
                .order_by(GroundingLabel.id)
            )
        )

    def save_label(self, project: Project, label: GroundingLabel) -> GroundingLabel:
        """Insert, or replace the answer for the same step on the same page."""
        existing = self.s.scalar(
            select(GroundingLabel).where(
                GroundingLabel.project_id == project.id,
                GroundingLabel.kind == label.kind,
                GroundingLabel.target == label.target,
                GroundingLabel.context == label.context,
                GroundingLabel.url_path == label.url_path,
            )
        )
        if existing is not None:
            self.s.delete(existing)
            self.s.flush()
        label.project_id = project.id
        self.s.add(label)
        self.s.flush()
        return label

    # trace link decisions ---------------------------------------------------------------
    def trace_links(self, project: Project) -> list[TraceLinkRow]:
        return list(
            self.s.scalars(
                select(TraceLinkRow)
                .where(TraceLinkRow.project_id == project.id)
                .order_by(TraceLinkRow.id)
            )
        )

    def _trace_link(self, project: Project, requirement: str, case: str) -> TraceLinkRow | None:
        return self.s.scalar(
            select(TraceLinkRow).where(
                TraceLinkRow.project_id == project.id,
                TraceLinkRow.requirement_key == requirement,
                TraceLinkRow.case_external_id == case,
            )
        )

    def set_trace_link(
        self,
        project: Project,
        requirement: str,
        case: str,
        status: str,
        score: float | None = None,
        model: str = "",
    ) -> TraceLinkRow:
        row = self._trace_link(project, requirement, case) or TraceLinkRow(
            project_id=project.id, requirement_key=requirement, case_external_id=case
        )
        row.status, row.score, row.model = status, score, model
        self.s.add(row)
        self.s.flush()
        return row

    def delete_trace_link(self, project: Project, requirement: str, case: str) -> bool:
        row = self._trace_link(project, requirement, case)
        if row is not None:
            self.s.delete(row)
        return row is not None

    # priority / severity decisions -------------------------------------------------------
    def priority_reviews(self, project: Project) -> list[PriorityReviewRow]:
        return list(
            self.s.scalars(
                select(PriorityReviewRow)
                .where(PriorityReviewRow.project_id == project.id)
                .order_by(PriorityReviewRow.id)
            )
        )

    def _priority_review(self, project: Project, case: str, field: str) -> PriorityReviewRow | None:
        return self.s.scalar(
            select(PriorityReviewRow).where(
                PriorityReviewRow.project_id == project.id,
                PriorityReviewRow.case_external_id == case,
                PriorityReviewRow.field == field,
            )
        )

    def set_priority_review(
        self,
        project: Project,
        case: str,
        field: str,
        status: str,
        original: str | None,
        value: str,
        confidence: float | None = None,
        model: str = "",
    ) -> PriorityReviewRow:
        row = self._priority_review(project, case, field) or PriorityReviewRow(
            project_id=project.id, case_external_id=case, field=field
        )
        row.status, row.original, row.value = status, original, value
        row.confidence, row.model = confidence, model
        self.s.add(row)
        self.s.flush()
        return row

    def delete_priority_review(self, project: Project, case: str, field: str) -> bool:
        row = self._priority_review(project, case, field)
        if row is not None:
            self.s.delete(row)
        return row is not None

    @staticmethod
    def now() -> datetime:
        return datetime.now(UTC)
