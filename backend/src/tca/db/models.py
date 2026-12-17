from datetime import datetime

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    config: Mapped[dict | None] = mapped_column(JSON)


class RequirementRow(Base):
    __tablename__ = "requirements"
    __table_args__ = (UniqueConstraint("project_id", "key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    key: Mapped[str] = mapped_column(String(100))
    title: Mapped[str] = mapped_column(String(500))
    description: Mapped[str] = mapped_column(Text, default="")
    priority: Mapped[str | None] = mapped_column(String(20))
    component: Mapped[str] = mapped_column(String(200), default="")


class TestCaseRow(Base):
    __tablename__ = "test_cases"
    __table_args__ = (UniqueConstraint("project_id", "external_id"),)
    __test__ = False

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    external_id: Mapped[str] = mapped_column(String(100))
    title: Mapped[str] = mapped_column(String(500))
    section: Mapped[str] = mapped_column(String(500), default="")
    test_type: Mapped[str] = mapped_column(String(100), default="")
    priority: Mapped[str | None] = mapped_column(String(20))
    severity: Mapped[str | None] = mapped_column(String(20))
    preconditions: Mapped[str] = mapped_column(Text, default="")
    refs: Mapped[list[str]] = mapped_column(JSON, default=list)

    steps: Mapped[list["StepRow"]] = relationship(
        back_populates="test_case",
        cascade="all, delete-orphan",
        order_by="StepRow.idx",
    )


class StepRow(Base):
    __tablename__ = "steps"

    id: Mapped[int] = mapped_column(primary_key=True)
    test_case_id: Mapped[int] = mapped_column(ForeignKey("test_cases.id", ondelete="CASCADE"))
    idx: Mapped[int]
    action: Mapped[str] = mapped_column(Text)
    expected: Mapped[str] = mapped_column(Text, default="")

    test_case: Mapped[TestCaseRow] = relationship(back_populates="steps")


class RunRow(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    status: Mapped[str] = mapped_column(String(20), default="queued")
    base_url: Mapped[str] = mapped_column(String(500))
    parser: Mapped[str] = mapped_column(String(100), default="")
    grounder: Mapped[str] = mapped_column(String(200), default="")
    threshold: Mapped[float | None] = mapped_column(Float)
    margin: Mapped[float | None] = mapped_column(Float)
    total_cases: Mapped[int] = mapped_column(Integer, default=0)
    case_filter: Mapped[list[str] | None] = mapped_column(JSON)
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    cases: Mapped[list["CaseRunRow"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="CaseRunRow.id"
    )


class CaseRunRow(Base):
    """One executed test case. Steps are stored as a JSON document (StepRun list):
    they are read as a whole and become per-step rows only when the review queue needs them."""

    __tablename__ = "case_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"))
    external_id: Mapped[str] = mapped_column(String(100))
    title: Mapped[str] = mapped_column(String(500))
    priority: Mapped[str | None] = mapped_column(String(20))
    severity: Mapped[str | None] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20))
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    trace: Mapped[str] = mapped_column(String(500), default="")
    error: Mapped[str] = mapped_column(Text, default="")
    steps: Mapped[list] = mapped_column(JSON, default=list)

    run: Mapped[RunRow] = relationship(back_populates="cases")


class GroundingLabel(Base):
    """A reviewer's answer to "which element did this step mean?".

    The runner reuses it next time the same step runs on the same page (selector memory),
    and `tca train-ranker --include-labels` learns from it.
    """

    __tablename__ = "grounding_labels"
    __table_args__ = (UniqueConstraint("project_id", "kind", "target", "context", "url_path"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    run_id: Mapped[int | None] = mapped_column(ForeignKey("runs.id", ondelete="SET NULL"))
    case_external_id: Mapped[str] = mapped_column(String(100), default="")
    step_text: Mapped[str] = mapped_column(Text, default="")
    kind: Mapped[str] = mapped_column(String(20))
    target: Mapped[str] = mapped_column(String(300))  # normalised: lower-case, single spaces
    context: Mapped[str] = mapped_column(String(300), default="")
    url_path: Mapped[str] = mapped_column(String(500), default="")
    selector: Mapped[str] = mapped_column(String(500))
    description: Mapped[str] = mapped_column(Text, default="")
    gold_tca_id: Mapped[str] = mapped_column(String(20))
    candidates: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class TraceLinkRow(Base):
    """A reviewer's decision on a suggested requirement <-> test case link.

    Links from the TMS (`refs`) are not stored here; accepted rows add to them, rejected
    rows stop the same suggestion from coming back.
    """

    __tablename__ = "trace_links"
    __table_args__ = (UniqueConstraint("project_id", "requirement_key", "case_external_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    requirement_key: Mapped[str] = mapped_column(String(100))
    case_external_id: Mapped[str] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(20))  # accepted | rejected
    score: Mapped[float | None] = mapped_column(Float)
    model: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PriorityReviewRow(Base):
    """A reviewer's decision on a suggested priority or severity.

    The imported TMS value stays as it was; an accepted row overrides it here (coverage
    weights, filters), a rejected row keeps the TMS value and silences the suggestion.
    `original` is the TMS value at decision time, so a later re-import that changes it
    makes the decision stale and the suggestion is shown again.
    """

    __tablename__ = "priority_reviews"
    __table_args__ = (UniqueConstraint("project_id", "case_external_id", "field"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    case_external_id: Mapped[str] = mapped_column(String(100))
    field: Mapped[str] = mapped_column(String(20))  # priority | severity
    status: Mapped[str] = mapped_column(String(20))  # accepted | rejected
    original: Mapped[str | None] = mapped_column(String(20))
    value: Mapped[str] = mapped_column(String(20))
    confidence: Mapped[float | None] = mapped_column(Float)
    model: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
