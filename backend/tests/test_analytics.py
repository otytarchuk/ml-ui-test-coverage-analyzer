import json
import zlib
from collections.abc import Sequence

import numpy as np
import pytest
from test_api import _upload, client  # noqa: F401 - fixture

from tca.core.analytics import apply_decisions
from tca.db.models import PriorityReviewRow
from tca.domain import Priority, Requirement, Step, TestCase
from tca.ml.failures.evaluate import adjusted_rand, bcubed
from tca.ml.failures.model import SignatureClusterer, _cut, pair_features
from tca.ml.failures.records import from_case_run, normalize
from tca.ml.failures.synth import generate as generate_failures
from tca.ml.risk.features import FEATURE_INDEX, FEATURES, featurize
from tca.ml.risk.model import HeuristicPrioritizer, RiskModel
from tca.ml.risk.synth import PRIORITIES, generate
from tca.settings import settings

SHOP_WORDS = {"cart", "checkout", "coupon", "wishlist", "mug", "shop"}


class HashEmbedder:
    """Fixed-size hashed bag of words: deterministic, no model download."""

    name = "hash"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, zlib.crc32(w.encode()) % 64] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def _case(cid, title, section="", refs=(), priority=None, steps=1):
    return TestCase(
        external_id=cid,
        title=title,
        section=section,
        refs=list(refs),
        priority=priority,
        steps=[Step(idx=i + 1, action=f"{title} step {i}") for i in range(steps)],
    )


# ----------------------------------------------------------------------------- risk


def test_generated_suites_are_messy_but_consistent():
    projects = list(generate(2, seed=1))
    assert {p.domain for p in projects} >= {"banking", "clinic"}
    missing = corrupted = 0
    for p in projects:
        assert set(p.true_priority) == {c.external_id for c in p.cases}
        for c in p.cases:
            text = " ".join([c.title] + [s.action for s in c.steps]).lower()
            assert not SHOP_WORDS & set(text.split())
            if c.priority is None:
                missing += 1
            elif c.external_id in p.corrupted:
                far = abs(
                    PRIORITIES.index(c.priority) - PRIORITIES.index(p.true_priority[c.external_id])
                )
                assert far >= 2
                corrupted += 1
    assert missing and corrupted


def test_context_features_leave_the_case_out():
    reqs = [Requirement(key="R1", title="pay an invoice", priority=Priority.CRITICAL)]
    cases = [
        _case("C1", "pay an invoice", "Billing > Pay", ["R1"], Priority.LOW),
        _case("C2", "pay twice", "Billing", ["R1"], Priority.CRITICAL),
        _case("C3", "declined card", "Billing", ["R1"], Priority.HIGH, steps=3),
    ]
    mean, comps = np.zeros(64, dtype=np.float32), np.eye(64, dtype=np.float32)[:12]
    x = featurize(reqs, cases, HashEmbedder(), mean, comps)
    f = FEATURE_INDEX
    assert x.shape == (3, len(FEATURES))
    assert x[0, f["req_priority"]] == 4
    # C1's own Low is not in its context: the others are Critical (4) and High (3).
    assert x[0, f["section_mean"]] == pytest.approx(3.5)
    assert x[0, f["req_cases_mean"]] == pytest.approx(3.5)
    assert x[0, f["project_mean"]] == pytest.approx(3.5)
    assert x[2, f["n_steps"]] == 3
    assert x[0, f["req_cos_rank"]] == 0  # same words as the requirement -> its main case


def test_heuristic_copies_requirement_then_section():
    reqs = [Requirement(key="R1", title="x", priority=Priority.HIGH)]
    cases = [
        _case("C1", "a", "Auth", ["R1"]),
        _case("C2", "b", "Auth", [], Priority.LOW),
        _case("C3", "c", "Auth", [], Priority.LOW),
        _case("C4", "d", "Other", []),
    ]
    got = HeuristicPrioritizer().predict_priority(reqs, cases)
    assert got[:3] == [Priority.HIGH, Priority.LOW, Priority.LOW]
    assert got[3] == Priority.LOW  # project mode


def test_risk_model_trains_and_explains(tmp_path):
    from tca.ml.risk.train import train

    projects = list(generate(3, seed=2))
    meta = train(projects, tmp_path, HashEmbedder())
    assert 0 < meta["suspicious_below"] <= 0.6
    model = RiskModel(HashEmbedder(), tmp_path)
    p = projects[0]
    p.cases[0] = p.cases[0].model_copy(update={"priority": None})
    out = model.suggest(p.requirements, p.cases)
    assert len(out) == 2 * len(p.cases)
    first = [s for s in out if s.case == p.cases[0].external_id and s.field == "priority"][0]
    assert first.flag == "missing" and first.current is None
    assert sum(first.probabilities.values()) == pytest.approx(1.0, abs=1e-3)
    assert first.reasons and all(r.label for r in first.reasons)


def test_apply_decisions_only_while_tms_value_is_unchanged():
    cases = [_case("C1", "a", priority=Priority.LOW), _case("C2", "b", priority=Priority.HIGH)]
    rows = [
        PriorityReviewRow(case_external_id="C1", field="priority", status="accepted",
                          original="Low", value="Critical"),
        PriorityReviewRow(case_external_id="C2", field="priority", status="accepted",
                          original="Low", value="Critical"),  # TMS changed since
    ]  # fmt: skip
    out = apply_decisions(cases, rows)
    assert out[0].priority == Priority.CRITICAL and out[1].priority == Priority.HIGH


# ----------------------------------------------------------------------------- failures


def _step(status, actions=(), assertions=(), idx=1, text="Click Save"):
    return {"phase": "step", "idx": idx, "action_text": text, "expected_text": "",
            "status": status, "actions": list(actions), "assertions": list(assertions),
            "screenshot": f"s{idx}.png"}  # fmt: skip


def test_failure_records_from_case_runs():
    ok = _step("passed")
    review = _step("needs_review", actions=[{
        "action": {"type": "click", "target": "Save", "value": ""},
        "status": "needs_review", "error": "low grounding confidence for 'Save'"}], idx=2)  # fmt: skip
    r = from_case_run(1, "C1", "t", "needs_review", "", [ok, review])
    assert r.kind == "review" and r.target == "Save" and r.step_idx == 2
    failed = _step("failed", actions=[{"action": {"type": "observe"}, "status": "passed"}],
                   assertions=[{"assertion": {"type": "element_text", "target": "Total",
                                              "value": "$5", "text": ""},
                                "status": "failed", "actual": "$9"}])  # fmt: skip
    r = from_case_run(1, "C2", "t", "failed", "", [failed])
    assert (r.kind, r.detail, r.target, r.want, r.actual) == (
        "assertion", "element_text", "Total", "$5", "$9")  # fmt: skip
    assert "Total" in r.summary()
    r = from_case_run(1, "C3", "t", "error", "net::ERR_CONNECTION_REFUSED at http://x/", [])
    assert r.kind == "case_error"
    assert from_case_run(1, "C4", "t", "passed", "", [ok]) is None
    assert normalize("Timeout 5000ms at 'Save' http://a/b") == "timeout <n>ms at <q> <url>"


def test_signature_groups_and_cluster_metrics():
    recs = []
    for case, err in [("C1", "Timeout 5000ms exceeded."), ("C2", "Timeout 30000ms exceeded."),
                      ("C3", "net::ERR_CONNECTION_REFUSED at http://x/")]:  # fmt: skip
        recs.append(from_case_run(1, case, case, "error", err, []))
    assert SignatureClusterer().cluster(recs) == [0, 0, 1]
    assert bcubed([0, 0, 1], ["a", "a", "b"]) == (1.0, 1.0)
    assert adjusted_rand([0, 0, 1], ["a", "a", "b"]) == 1.0
    assert adjusted_rand([0, 1, 2], ["a", "a", "a"]) <= 0.0
    sim = np.array([[1, 0.9, 0.1], [0.9, 1, 0.2], [0.1, 0.2, 1]])
    assert _cut(sim, 0.8) == [0, 0, 1]
    x = pair_features(recs, HashEmbedder())
    assert x.shape == (3, 3, len(x[0, 0]))


def test_generated_failures_and_trained_clusterer(tmp_path):
    pytest.importorskip("sklearn")
    from tca.ml.failures.evaluate import evaluate
    from tca.ml.failures.model import PairClusterer
    from tca.ml.failures.train import train

    sets = list(generate_failures(4, seed=3))
    assert all(len(s.records) == len(s.causes) for s in sets)
    assert any(len(set(s.causes)) < len(s.causes) for s in sets)  # shared causes exist
    train(sets, tmp_path, HashEmbedder())
    model = PairClusterer(HashEmbedder(), tmp_path)
    score = evaluate(model, sets)
    assert score.f1 > 0.8


# ----------------------------------------------------------------------------- API


def test_priority_decisions_roundtrip(client, monkeypatch):  # noqa: F811
    import tca.execution

    base = settings.demo_dir / "testcases"
    _upload(client, "requirements", base / "requirements.csv")
    _upload(client, "testcases", base / "testrail_export.csv")
    monkeypatch.setattr(tca.execution, "get_risk_model", lambda: None)  # heuristic fallback

    r = client.get("/api/projects/demo/priorities").json()
    assert r["explained"] is False
    missing = {it["case"] for it in r["items"] for s in it["suggestions"] if s["flag"] == "missing"}
    assert {"C105", "C206"} <= missing
    c105 = next(it for it in r["items"] if it["case"] == "C105")["suggestions"][0]
    assert c105["suggested"] == "High"  # REQ-2 is High

    before = client.get("/api/projects/demo/coverage").json()["test_cases_by_priority"]
    body = {"case": "C105", "field": "priority", "status": "accepted", "value": "High"}
    assert client.put("/api/projects/demo/priorities/decisions", json=body).status_code == 200
    after = client.get("/api/projects/demo/coverage").json()["test_cases_by_priority"]
    assert after.get("High", 0) == before.get("High", 0) + 1
    r = client.get("/api/projects/demo/priorities").json()
    assert r["accepted"] == 1
    bad = client.put("/api/projects/demo/priorities/decisions", json={**body, "value": "Urgent"})
    assert bad.status_code == 422
    url = "/api/projects/demo/priorities/decisions?case=C105&field=priority"
    assert client.delete(url).status_code == 204
    assert client.delete(url).status_code == 404


def test_failure_groups_endpoint(client, monkeypatch):  # noqa: F811
    import tca.execution
    from tca.db import Repository, session_scope
    from tca.db.models import CaseRunRow

    monkeypatch.setattr(tca.execution, "get_clusterer", lambda: SignatureClusterer())
    with session_scope() as s:
        repo = Repository(s)
        project = repo.get_or_create_project("demo")
        ids = []
        for _ in range(2):
            run = repo.create_run(project, "http://x")
            run.status = "done"
            for cid in ("C1", "C2", "C3"):
                err = "net::ERR_CONNECTION_REFUSED at http://x/" if cid != "C3" else ""
                status = "error" if err else "passed"
                repo.add_case_run(run, CaseRunRow(external_id=cid, title=cid, status=status,
                                                  error=err, steps=[]))  # fmt: skip
            s.flush()
            ids.append(run.id)
    g = client.get(f"/api/runs/{ids[1]}/failure-groups").json()
    assert g["failures"] == 2 and len(g["groups"]) == 1
    assert g["groups"][0]["size"] == 2 and g["groups"][0]["earlier_runs"] == [ids[0]]
    assert client.get("/api/runs/999/failure-groups").status_code == 404


def test_demo_failure_gold_set_is_labelled():
    path = settings.demo_dir.parent / "eval" / "failures_demo.jsonl"
    rows = [json.loads(line) for line in path.open()]
    assert rows and all(r["cause"] for r in rows)
