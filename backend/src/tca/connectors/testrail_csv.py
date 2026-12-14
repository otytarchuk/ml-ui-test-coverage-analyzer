"""Parser for TestRail "Export to CSV" files (Test Case (Steps) template).

Two layouts are supported:

* **Row per step** — columns ``Steps (Step)`` / ``Steps (Expected Result)``; the first row of
  a case carries the ``ID`` and metadata, the following rows have an empty ``ID`` and only
  continue the steps.
* **Text steps** — a single ``Steps`` and ``Expected Result`` cell per case with numbered
  lines (``1. Open ...\\n2. Click ...``).
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from tca.connectors._common import first, parse_enum, read_rows, split_refs
from tca.domain import Priority, Severity, Step, TestCase

_NUMBERED_LINE = re.compile(r"^\s*(\d+)[.)]\s*(.*)$")


@dataclass
class ImportResult:
    test_cases: list[TestCase] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _split_numbered(text: str) -> list[str]:
    """Split '1. a\\n2. b' into ['a', 'b']; unnumbered lines continue the previous item."""
    items: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        match = _NUMBERED_LINE.match(line)
        if match:
            items.append(match.group(2).strip())
        elif items:
            items[-1] = f"{items[-1]} {line.strip()}"
        else:
            items.append(line.strip())
    return items


def _text_steps(row: dict[str, str]) -> list[Step]:
    actions = _split_numbered(first(row, "Steps"))
    expected = _split_numbered(first(row, "Expected Result", "Expected"))
    return [
        Step(idx=i + 1, action=a, expected=expected[i] if i < len(expected) else "")
        for i, a in enumerate(actions)
    ]


def parse_testrail_csv(source: str | Path | bytes) -> ImportResult:
    result = ImportResult()
    current: TestCase | None = None

    for line_no, row in enumerate(read_rows(source), start=2):
        case_id = first(row, "ID", "Case ID")
        step_text = first(row, "Steps (Step)", "Step")
        step_expected = first(row, "Steps (Expected Result)", "Step Expected Result")

        if case_id:
            title = first(row, "Title")
            if not title:
                result.warnings.append(f"line {line_no}: case {case_id} has no title, skipped")
                current = None
                continue

            raw_priority = first(row, "Priority")
            raw_severity = first(row, "Severity", "Custom Severity")
            priority = parse_enum(Priority, raw_priority)
            severity = parse_enum(Severity, raw_severity)
            if raw_priority and priority is None:
                result.warnings.append(f"{case_id}: unknown priority {raw_priority!r}")
            if raw_severity and severity is None:
                result.warnings.append(f"{case_id}: unknown severity {raw_severity!r}")

            current = TestCase(
                external_id=case_id,
                title=title,
                section=first(row, "Section", "Section Hierarchy"),
                test_type=first(row, "Type"),
                priority=priority,
                severity=severity,
                preconditions=first(row, "Preconditions"),
                refs=split_refs(first(row, "References", "Refs")),
                steps=_text_steps(row),
            )
            result.test_cases.append(current)

        if step_text:
            if current is None:
                result.warnings.append(f"line {line_no}: step without a test case, skipped")
                continue
            current.steps.append(
                Step(idx=len(current.steps) + 1, action=step_text, expected=step_expected)
            )

    for case in result.test_cases:
        if not case.steps:
            result.warnings.append(f"{case.external_id}: no steps")

    return result
