"""Static (pre-execution) coverage metrics based on requirement refs in test cases.

Execution-based metrics (pass rate, automatability) arrive with the runner in M1.
"""

from collections import Counter, defaultdict

from tca.domain import (
    CoverageSummary,
    Priority,
    Requirement,
    RequirementCoverage,
    Severity,
    TestCase,
)

UNSET = "Unset"


def requirement_coverage(
    requirements: list[Requirement], test_cases: list[TestCase]
) -> list[RequirementCoverage]:
    by_ref: dict[str, list[str]] = defaultdict(list)
    for case in test_cases:
        for ref in case.refs:
            by_ref[ref].append(case.external_id)
    return [
        RequirementCoverage(
            key=r.key,
            title=r.title,
            priority=r.priority,
            component=r.component,
            test_ids=sorted(by_ref.get(r.key, [])),
        )
        for r in requirements
    ]


def _ordered_counts(values: list[str], order: list[str]) -> dict[str, int]:
    counts = Counter(values)
    return {k: counts.get(k, 0) for k in [*order, UNSET] if counts.get(k, 0) or k != UNSET}


def compute_coverage(
    requirements: list[Requirement], test_cases: list[TestCase]
) -> CoverageSummary:
    rows = requirement_coverage(requirements, test_cases)
    covered = [r for r in rows if r.covered]

    total_weight = sum((r.priority or Priority.LOW).weight for r in rows)
    covered_weight = sum((r.priority or Priority.LOW).weight for r in covered)

    priority_order = [p.value for p in Priority]
    severity_order = [s.value for s in Severity]
    priorities = [c.priority.value if c.priority else UNSET for c in test_cases]
    severities = [c.severity.value if c.severity else UNSET for c in test_cases]

    matrix: dict[str, dict[str, int]] = {
        s: {p: 0 for p in [*priority_order, UNSET]} for s in [*severity_order, UNSET]
    }
    for sev, pri in zip(severities, priorities, strict=True):
        matrix[sev][pri] += 1

    by_component: dict[str, dict[str, int]] = defaultdict(lambda: {"covered": 0, "total": 0})
    for r in rows:
        bucket = by_component[r.component or UNSET]
        bucket["total"] += 1
        bucket["covered"] += int(r.covered)

    known_keys = {r.key for r in requirements}
    orphan_refs = sorted({ref for c in test_cases for ref in c.refs if ref not in known_keys})

    return CoverageSummary(
        total_requirements=len(rows),
        covered_requirements=len(covered),
        requirement_coverage=round(len(covered) / len(rows), 4) if rows else 0.0,
        weighted_requirement_coverage=(
            round(covered_weight / total_weight, 4) if total_weight else 0.0
        ),
        total_test_cases=len(test_cases),
        total_steps=sum(len(c.steps) for c in test_cases),
        test_cases_by_priority=_ordered_counts(priorities, priority_order),
        test_cases_by_severity=_ordered_counts(severities, severity_order),
        severity_priority_matrix=matrix,
        coverage_by_component=dict(by_component),
        uncovered_requirements=[r.key for r in rows if not r.covered],
        orphan_refs=orphan_refs,
        unlinked_test_cases=[c.external_id for c in test_cases if not c.refs],
    )
