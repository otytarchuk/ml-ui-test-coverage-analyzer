"""Execution metrics for a run: pass rate, automatability, per-priority and per-requirement status."""

from collections import Counter, defaultdict

from pydantic import BaseModel

from tca.domain import Priority, TestCase

STATUSES = ["passed", "failed", "needs_review", "manual_check", "error", "skipped"]
# Worst first, used to roll case statuses up to requirements.
REQ_ORDER = ["failed", "error", "needs_review", "manual_check", "passed"]


class CaseOutcome(BaseModel):
    external_id: str
    status: str
    priority: str | None = None
    steps: list[dict] = []


class RunSummary(BaseModel):
    cases_total: int
    cases_by_status: dict[str, int]
    pass_rate: float | None  # passed / (passed + failed); None if nothing was decided
    decided_rate: float  # cases decided automatically (passed or failed) / all cases
    automatability: float  # test steps executed without a human / all test steps
    steps_total: int
    steps_by_status: dict[str, int]
    by_priority: dict[str, dict[str, int]]
    execution_coverage: float  # executed cases / all cases in the project


def summarize(cases: list[CaseOutcome], project_case_count: int) -> RunSummary:
    case_counts = Counter(c.status for c in cases)
    passed, failed = case_counts.get("passed", 0), case_counts.get("failed", 0)

    step_counts: Counter[str] = Counter()
    for c in cases:
        step_counts.update(s["status"] for s in c.steps if s.get("phase") == "step")
    steps_total = sum(step_counts.values())
    automated = sum(step_counts.get(k, 0) for k in ("passed", "failed", "manual_check"))

    by_priority: dict[str, dict[str, int]] = {
        p: dict.fromkeys(STATUSES, 0) for p in [*(p.value for p in Priority), "Unset"]
    }
    for c in cases:
        by_priority[c.priority or "Unset"][c.status] += 1
    by_priority = {p: v for p, v in by_priority.items() if sum(v.values())}

    return RunSummary(
        cases_total=len(cases),
        cases_by_status={k: case_counts.get(k, 0) for k in STATUSES},
        pass_rate=round(passed / (passed + failed), 4) if passed + failed else None,
        decided_rate=round((passed + failed) / len(cases), 4) if cases else 0.0,
        automatability=round(automated / steps_total, 4) if steps_total else 0.0,
        steps_total=steps_total,
        steps_by_status={k: step_counts.get(k, 0) for k in STATUSES},
        by_priority=by_priority,
        execution_coverage=round(len(cases) / project_case_count, 4) if project_case_count else 0.0,
    )


def requirement_status(test_cases: list[TestCase], outcomes: list[CaseOutcome]) -> dict[str, str]:
    """Requirement key -> worst status among its linked cases in the run ('not_run' if none)."""
    status_by_case = {o.external_id: o.status for o in outcomes}
    linked: dict[str, list[str]] = defaultdict(list)
    for case in test_cases:
        if case.external_id in status_by_case:
            for ref in case.refs:
                linked[ref].append(status_by_case[case.external_id])
    result: dict[str, str] = {}
    for key, statuses in linked.items():
        result[key] = next((s for s in REQ_ORDER if s in statuses), "passed")
    return result
