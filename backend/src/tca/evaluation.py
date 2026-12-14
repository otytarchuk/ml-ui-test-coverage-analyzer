"""End-to-end evaluation of a run against known expected outcomes.

The demo app ships with seeded bugs, so for every case we know whether it *should* pass or
fail. That gives an honest, model-agnostic score for the whole pipeline
(parser + grounder + assertions), comparable across model versions.
"""

import csv
from pathlib import Path

from pydantic import BaseModel


class EvalReport(BaseModel):
    cases: int
    bugs_expected: int
    bugs_caught: int  # expected fail, got failed
    bugs_missed: int  # expected fail, got passed
    false_failures: int  # expected pass, got failed/error
    correct_passes: int  # expected pass, got passed
    needs_review: int
    manual_check: int
    decided_accuracy: float | None  # correct / (cases decided as passed or failed)
    end_to_end_accuracy: float  # correct / all cases (undecided count as wrong)
    details: list[tuple[str, str, str]]  # (case, expected, actual) for mismatches/undecided


def load_expected(path: Path) -> dict[str, str]:
    with path.open() as f:
        return {row["case_id"]: row["expected"] for row in csv.DictReader(f)}


def evaluate(statuses: dict[str, str], expected: dict[str, str]) -> EvalReport:
    caught = missed = false_fail = correct_pass = review = manual = 0
    details: list[tuple[str, str, str]] = []
    for case, want in expected.items():
        got = statuses.get(case, "not_run")
        if got == "needs_review":
            review += 1
        elif got == "manual_check":
            manual += 1
        elif want == "fail" and got == "failed":
            caught += 1
            continue
        elif want == "fail" and got == "passed":
            missed += 1
        elif want == "pass" and got in ("failed", "error"):
            false_fail += 1
        elif want == "pass" and got == "passed":
            correct_pass += 1
            continue
        details.append((case, want, got))

    correct = caught + correct_pass
    decided = caught + missed + false_fail + correct_pass
    return EvalReport(
        cases=len(expected),
        bugs_expected=sum(1 for v in expected.values() if v == "fail"),
        bugs_caught=caught,
        bugs_missed=missed,
        false_failures=false_fail,
        correct_passes=correct_pass,
        needs_review=review,
        manual_check=manual,
        decided_accuracy=round(correct / decided, 4) if decided else None,
        end_to_end_accuracy=round(correct / len(expected), 4) if expected else 0.0,
        details=details,
    )
