import json
import random
from pathlib import Path

import httpx
import numpy as np
import pytest
from test_api import _upload, client  # noqa: F401 - fixture
from test_execution_units import BagOfWordsEmbedder

from tca.connectors.testrail_api import TestRailClient, TestRailError, fetch_cases
from tca.core.traceability import build_matrix, with_accepted
from tca.domain import Priority, Requirement, Severity, Step, TestCase
from tca.ml.trace.features import FEATURE_INDEX, FEATURES, featurize
from tca.ml.trace.model import CosineLinker, decide
from tca.ml.trace.synth import SPECS, generate_project
from tca.settings import settings

FIXTURES = Path(__file__).parent / "fixtures" / "testrail"


def test_generated_projects_have_consistent_gold():
    rng = random.Random(5)
    untested = 0
    for domain in SPECS:
        for k in range(10):
            p = generate_project(domain, rng, f"{domain}-{k}")
            keys = {r.key for r in p.requirements}
            assert set(p.gold) == {c.external_id for c in p.cases}
            assert all(k in keys for ks in p.gold.values() for k in ks)
            assert all(not c.refs for c in p.cases)  # the linker never sees refs
            untested += len(keys - {k for ks in p.gold.values() for k in ks})
    assert untested > 0  # coverage gaps exist in the training data


def _req(key: str, title: str, component: str = "") -> Requirement:
    return Requirement(key=key, title=title, component=component)


def _case(cid: str, title: str, section: str = "", refs: list[str] | None = None) -> TestCase:
    return TestCase(
        external_id=cid,
        title=title,
        section=section,
        refs=refs or [],
        steps=[Step(idx=1, action=title)],
    )


def test_features_rank_within_each_case():
    reqs = [_req("R1", "sign in with password", "Auth"), _req("R2", "export report as csv")]
    cases = [
        _case("C1", "sign in with a wrong password", "Auth > Login"),
        _case("C2", "export csv"),
    ]
    x = featurize(reqs, cases, BagOfWordsEmbedder())
    f = FEATURE_INDEX
    assert x.shape == (2, 2, len(FEATURES))
    assert x[0, 0, f["cos_inv_rank_case"]] == 1 and x[1, 0, f["cos_inv_rank_case"]] == 0.5
    assert x[0, 0, f["component_in_section"]] == 1 and x[0, 1, f["component_in_section"]] == 0
    assert x[0, 0, f["cos_gap_case"]] == 0 and x[1, 0, f["cos_gap_case"]] > 0


def test_decide_links_best_match_and_only_strong_extras():
    scores = np.array([[0.9, 0.3, 0.95], [0.8, 0.2, 0.92]])
    links = decide(scores, threshold=0.5, extra_threshold=0.9)
    # case 0: best R1 only (R2 is 0.8 < extra); case 1: nothing clears 0.5; case 2: both.
    assert links.tolist() == [[True, False, True], [False, False, True]]


def test_matrix_sources_decisions_and_summary():
    reqs = [_req("R1", "a"), _req("R2", "b"), _req("R3", "c")]
    cases = [_case("C1", "x", refs=["R1", "R9"]), _case("C2", "y"), _case("C3", "z")]
    scores = np.array([[0.05, 0.1, 0.1], [0.2, 0.9, 0.8], [0.1, 0.1, 0.7]])
    suggested = np.array([[False, False, False], [False, True, True], [False, False, True]])
    decisions = {("R2", "C2"): "accepted", ("R3", "C3"): "rejected"}
    m = build_matrix(reqs, cases, scores, suggested, decisions, {"C1": "failed"}, "test", 0.5)
    got = {(lk.requirement, lk.case): (lk.source, lk.doubtful) for lk in m.links}
    assert got == {
        ("R1", "C1"): ("tms", True),  # the linker scores it 0.05 -> doubtful
        ("R2", "C2"): ("accepted", False),
        ("R2", "C3"): ("suggested", False),
    }
    assert [(lk.requirement, lk.case) for lk in m.rejected] == [("R3", "C3")]
    s = m.summary
    assert (s.covered, s.covered_with_suggestions, s.suggested_links, s.unlinked_cases) == (
        2,
        2,
        1,
        1,
    )
    assert [r.status for r in m.requirements] == ["failed", "not_run", None]

    merged = with_accepted(cases, {("R2", "C2"), ("R1", "C1")})
    assert [c.refs for c in merged] == [["R1", "R9"], ["R2"], []]


def test_cosine_linker_scores_shape():
    reqs = [_req("R1", "sign in"), _req("R2", "export csv")]
    cases = [_case("C1", "sign in as admin")]
    s = CosineLinker(BagOfWordsEmbedder()).score(reqs, cases)
    assert s.shape == (2, 1) and s[0, 0] > s[1, 0]


# TestRail API ---------------------------------------------------------------------------


def _fixture(name: str) -> dict | list:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def _testrail_transport(calls: list[str], throttle_once: bool = False) -> httpx.MockTransport:
    routes = {
        "/api/v2/get_priorities": "get_priorities",
        "/api/v2/get_case_types": "get_case_types",
        "/api/v2/get_case_fields": "get_case_fields",
        "/api/v2/get_sections/3&suite_id=11": "get_sections_page1",
        "/api/v2/get_sections/3&suite_id=11&limit=2&offset=2": "get_sections_page2",
        "/api/v2/get_cases/3&suite_id=11": "get_cases_page1",
        "/api/v2/get_cases/3&suite_id=11&limit=2&offset=2": "get_cases_page2",
    }
    throttled = [throttle_once]

    def handler(request: httpx.Request) -> httpx.Response:
        query = request.url.query.decode()
        calls.append(query)
        assert request.url.path == "/index.php"
        assert request.headers["authorization"].startswith("Basic ")
        if throttled[0]:
            throttled[0] = False
            return httpx.Response(429, headers={"Retry-After": "0"})
        if query not in routes:
            return httpx.Response(400, json={"error": f"unknown {query}"})
        return httpx.Response(200, json=_fixture(routes[query]))

    return httpx.MockTransport(handler)


def test_testrail_api_cases_map_to_canonical_model(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls: list[str] = []
    tr = TestRailClient(
        "https://acme.testrail.io/", "qa@acme.test", "k", _testrail_transport(calls, True)
    )
    result = fetch_cases(tr, project_id=3, suite_id=11)

    assert [c.external_id for c in result.test_cases] == ["C1201", "C1202", "C1203"]
    pay, pdf, declined = result.test_cases
    assert pay.section == "Billing > Invoices > Online payment"
    assert (pay.priority, pay.severity, pay.test_type) == (
        Priority.CRITICAL,
        Severity.CRITICAL,
        "Functional",
    )
    assert pay.refs == ["BILL-12", "BILL-14"] and pay.preconditions.startswith("Patient")
    assert [s.action for s in pay.steps] == [
        "Open Billing",
        "Click Pay on invoice 1042",
        "Complete the card form",
    ]
    assert pay.steps[2].expected == "Invoice shows Paid"
    assert pdf.section == "Billing > Invoices" and pdf.priority == Priority.MEDIUM
    assert [(s.action, s.expected) for s in pdf.steps][1] == (
        "Click Download next to invoice 1042",
        "A PDF is downloaded",
    )
    assert declined.priority is None and declined.severity is None
    assert any("Must Test" in w for w in result.warnings)
    assert any("C1204" in w and "no title" in w for w in result.warnings)
    assert calls.count("/api/v2/get_priorities") == 2  # the throttled first call was retried
    assert "/api/v2/get_cases/3&suite_id=11&limit=2&offset=2" in calls  # followed _links.next


def test_testrail_api_bad_credentials():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "Authentication failed"})

    tr = TestRailClient("https://acme.testrail.io", "u", "bad", httpx.MockTransport(handler))
    with pytest.raises(TestRailError, match="credentials"):
        fetch_cases(tr, project_id=3)


# API ------------------------------------------------------------------------------------


def test_trace_api_suggest_accept_export(client, monkeypatch):  # noqa: F811
    import tca.execution

    linker = CosineLinker(BagOfWordsEmbedder(), threshold=0.2, extra_threshold=0.9)
    monkeypatch.setattr(tca.execution, "get_linker", lambda: linker)
    base = settings.demo_dir / "testcases"
    _upload(client, "requirements", base / "requirements.csv")
    _upload(client, "testcases", base / "testrail_export.csv")

    m = client.get("/api/projects/demo/trace").json()
    assert m["summary"]["requirements"] == 15 and m["summary"]["covered"] == 13
    tms = [lk for lk in m["links"] if lk["source"] == "tms"]
    assert ("REQ-1", "C101") in {(lk["requirement"], lk["case"]) for lk in tms}
    suggestion = next(
        lk for lk in m["links"] if lk["source"] == "suggested" and lk["case"] == "C307"
    )

    body = {"requirement": suggestion["requirement"], "case": "C307", "status": "accepted"}
    assert client.put("/api/projects/demo/trace/links", json=body).status_code == 200
    m = client.get("/api/projects/demo/trace").json()
    link = next(
        lk for lk in m["links"] if lk["case"] == "C307" and lk["requirement"] == body["requirement"]
    )
    assert link["source"] == "accepted"
    cov = client.get("/api/projects/demo/coverage").json()
    assert "C307" not in cov["unlinked_test_cases"]  # accepted links count as coverage

    bad = client.put("/api/projects/demo/trace/links", json={**body, "case": "C999"})
    assert bad.status_code == 404
    r = client.delete(
        "/api/projects/demo/trace/links",
        params={"requirement": body["requirement"], "case": "C307"},
    )
    assert r.status_code == 204
    assert "C307" in client.get("/api/projects/demo/coverage").json()["unlinked_test_cases"]

    x = client.get("/api/projects/demo/trace/export.xlsx")
    assert x.status_code == 200 and x.content[:2] == b"PK"
    from io import BytesIO

    from openpyxl import load_workbook

    wb = load_workbook(BytesIO(x.content))
    assert wb.sheetnames == ["Matrix", "Links", "Gaps", "About"]
    assert wb["Matrix"].max_row == 16
    h = client.get("/api/projects/demo/trace/export.html")
    assert h.headers["content-type"].startswith("text/html") and "REQ-15" in h.text
