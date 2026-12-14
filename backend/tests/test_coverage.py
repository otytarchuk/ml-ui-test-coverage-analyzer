from tca.core import compute_coverage
from tca.domain import Priority, Requirement, Severity, TestCase


def _req(key: str, priority: Priority, component: str = "Auth") -> Requirement:
    return Requirement(key=key, title=key, priority=priority, component=component)


def test_coverage_summary():
    reqs = [
        _req("R1", Priority.CRITICAL),
        _req("R2", Priority.LOW),
        _req("R3", Priority.HIGH, component="Cart"),
    ]
    cases = [
        TestCase(
            external_id="C1",
            title="a",
            priority=Priority.HIGH,
            severity=Severity.MAJOR,
            refs=["R1"],
        ),
        TestCase(external_id="C2", title="b", refs=["R1", "R404"]),
        TestCase(external_id="C3", title="c", priority=Priority.LOW),
    ]
    s = compute_coverage(reqs, cases)

    assert s.covered_requirements == 1
    assert s.requirement_coverage == round(1 / 3, 4)
    assert s.weighted_requirement_coverage == round(4 / (4 + 1 + 3), 4)
    assert s.uncovered_requirements == ["R2", "R3"]
    assert s.orphan_refs == ["R404"]
    assert s.unlinked_test_cases == ["C3"]
    assert s.test_cases_by_priority == {"Critical": 0, "High": 1, "Medium": 0, "Low": 1, "Unset": 1}
    assert s.severity_priority_matrix["Major"]["High"] == 1
    assert s.severity_priority_matrix["Unset"]["Unset"] == 1
    assert s.coverage_by_component == {
        "Auth": {"covered": 1, "total": 2},
        "Cart": {"covered": 0, "total": 1},
    }


def test_empty_inputs():
    s = compute_coverage([], [])
    assert s.requirement_coverage == 0.0
    assert s.test_cases_by_priority == {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}


def test_natural_key_orders_numeric_suffixes():
    from tca.db.repository import natural_key

    assert sorted(["REQ-10", "REQ-2", "REQ-1"], key=natural_key) == ["REQ-1", "REQ-2", "REQ-10"]
