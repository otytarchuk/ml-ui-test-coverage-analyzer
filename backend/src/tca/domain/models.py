"""Canonical, source-independent data model.

Every connector (TestRail CSV, TestRail API, Xray, ...) normalises into these models.
"""

from enum import StrEnum

from pydantic import BaseModel, Field


class Priority(StrEnum):
    """TestRail default priority scale."""

    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"

    @property
    def weight(self) -> int:
        return {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}[self.value]


class Severity(StrEnum):
    """Common TestRail custom field values."""

    BLOCKER = "Blocker"
    CRITICAL = "Critical"
    MAJOR = "Major"
    MINOR = "Minor"
    TRIVIAL = "Trivial"


class Step(BaseModel):
    idx: int = Field(ge=1)
    action: str
    expected: str = ""


class TestCase(BaseModel):
    __test__ = False  # stop pytest from collecting this class

    external_id: str
    title: str
    section: str = ""
    test_type: str = ""
    priority: Priority | None = None
    severity: Severity | None = None
    preconditions: str = ""
    refs: list[str] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)


class Requirement(BaseModel):
    key: str
    title: str
    description: str = ""
    priority: Priority | None = None
    component: str = ""


class RequirementCoverage(BaseModel):
    key: str
    title: str
    priority: Priority | None
    component: str
    test_ids: list[str]
    last_status: str | None = None  # worst linked-case status in the latest finished run

    @property
    def covered(self) -> bool:
        return bool(self.test_ids)


class CoverageSummary(BaseModel):
    total_requirements: int
    covered_requirements: int
    requirement_coverage: float
    weighted_requirement_coverage: float
    total_test_cases: int
    total_steps: int
    test_cases_by_priority: dict[str, int]
    test_cases_by_severity: dict[str, int]
    severity_priority_matrix: dict[str, dict[str, int]]
    coverage_by_component: dict[str, dict[str, int]]
    uncovered_requirements: list[str]
    orphan_refs: list[str]
    unlinked_test_cases: list[str]
