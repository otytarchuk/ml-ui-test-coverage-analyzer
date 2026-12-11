from tca.connectors import parse_requirements_csv, parse_testrail_csv
from tca.domain import Priority, Severity
from tca.settings import settings

HEADER = (
    "ID,Title,Section,Type,Priority,Severity,References,Preconditions,"
    "Steps (Step),Steps (Expected Result)\n"
)
ROW_PER_STEP = (
    HEADER
    + """C1,Login works,Auth,Functional,4 - Critical,Blocker,"REQ-1, REQ-2",\
User exists,Open the page,Page shown
,,,,,,,,Click Log in,Products shown
C2,No priority,Auth,Functional,,,,,Do a thing,
"""
)

TEXT_STEPS = """ID,Title,Priority,Steps,Expected Result
C9,Text layout,High,"1. Open the page
2. Click the
   Login button","1. Page shown
2. Logged in"
"""


def test_row_per_step_layout():
    result = parse_testrail_csv(ROW_PER_STEP)
    c1, c2 = result.test_cases
    assert c1.external_id == "C1"
    assert c1.priority is Priority.CRITICAL
    assert c1.severity is Severity.BLOCKER
    assert c1.refs == ["REQ-1", "REQ-2"]
    assert [(s.idx, s.action, s.expected) for s in c1.steps] == [
        (1, "Open the page", "Page shown"),
        (2, "Click Log in", "Products shown"),
    ]
    assert c2.priority is None and c2.severity is None
    assert result.warnings == []


def test_text_steps_layout_joins_wrapped_lines():
    case = parse_testrail_csv(TEXT_STEPS).test_cases[0]
    assert [s.action for s in case.steps] == ["Open the page", "Click the Login button"]
    assert [s.expected for s in case.steps] == ["Page shown", "Logged in"]


def test_unknown_priority_and_orphan_step_are_reported():
    csv = "ID,Title,Priority,Steps (Step)\n,,,Stray step\nC5,T,Urgent,Do it\n"
    result = parse_testrail_csv(csv)
    assert len(result.test_cases) == 1
    assert result.test_cases[0].priority is None
    assert any("step without a test case" in w for w in result.warnings)
    assert any("unknown priority 'Urgent'" in w for w in result.warnings)


def test_bundled_demo_data_parses_cleanly():
    base = settings.demo_dir / "testcases"
    result = parse_testrail_csv(base / "testrail_export.csv")
    reqs = parse_requirements_csv(base / "requirements.csv")
    assert len(result.test_cases) == 31
    assert sum(len(c.steps) for c in result.test_cases) == 78
    assert result.warnings == []
    assert len(reqs) == 15
