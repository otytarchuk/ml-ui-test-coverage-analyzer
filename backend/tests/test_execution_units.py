from collections.abc import Sequence

import numpy as np

from tca.core.run_metrics import CaseOutcome, requirement_status, summarize
from tca.domain import Priority, TestCase
from tca.evaluation import evaluate
from tca.executor.config import Fixture, ProjectConfig
from tca.executor.dom import Candidate
from tca.executor.grounding import EmbeddingGrounder
from tca.executor.parsing import ActionType


class BagOfWordsEmbedder:
    """Deterministic stand-in for the real model: word-count vectors."""

    name = "bow"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vocab = sorted({w for t in texts for w in t.lower().replace(":", " ").split()})
        rows = np.array(
            [[t.lower().replace(":", " ").split().count(w) for w in vocab] for t in texts],
            dtype=np.float32,
        )
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


def cand(i: int, role: str, name: str, **kw) -> Candidate:
    return Candidate(tca_id=str(i), tag=kw.pop("tag", "button"), role=role, aria_label=name, **kw)


def test_grounder_filters_by_role_and_context():
    cands = [
        cand(0, "textbox", "Username", tag="input"),
        cand(1, "button", "Log in"),
        cand(2, "button", "Add to cart", context="Coffee Mug"),
        cand(3, "button", "Add to cart", context="Water Bottle"),
    ]
    g = EmbeddingGrounder(BagOfWordsEmbedder())
    # FILL only considers text inputs, so the button is never chosen.
    assert g.ground(ActionType.FILL, "log in", cands).candidate.tca_id == "0"
    r = g.ground(ActionType.CLICK, "Add to cart", cands, context="Water Bottle")
    assert r.candidate.tca_id == "3"
    # Without context the two identical buttons tie -> zero margin.
    assert g.ground(ActionType.CLICK, "Add to cart", cands).margin == 0.0


def test_stable_selector_preference():
    assert cand(0, "button", "Save", testid="save").stable_selector() == 'get_by_test_id("save")'
    assert cand(1, "button", "Save").stable_selector() == 'get_by_role("button", name="Save")'


def test_fixture_steps_fill_defaults_and_groups():
    cfg = ProjectConfig(
        defaults={"user": "standard_user"},
        preconditions=[
            Fixture(match=r"logged in(?: as (?P<user>\w+))?", steps=["Open {base_url}", "Log in as {user}"]),
        ],
    )  # fmt: skip
    assert cfg.fixture_steps("User is logged in.", "http://x") == [
        "Open http://x",
        "Log in as standard_user",
    ]
    assert cfg.fixture_steps("logged in as admin", "http://x")[1] == "Log in as admin"
    assert cfg.fixture_steps("nothing relevant", "http://x") == []


def test_run_summary_and_requirement_status():
    steps_ok = [
        {"phase": "step", "status": "passed"},
        {"phase": "precondition", "status": "passed"},
    ]
    outcomes = [
        CaseOutcome(external_id="C1", status="passed", priority="High", steps=steps_ok),
        CaseOutcome(external_id="C2", status="failed", priority="High", steps=[{"phase": "step", "status": "failed"}]),
        CaseOutcome(external_id="C3", status="needs_review", steps=[{"phase": "step", "status": "needs_review"}, {"phase": "step", "status": "skipped"}]),
    ]  # fmt: skip
    s = summarize(outcomes, project_case_count=4)
    assert s.pass_rate == 0.5
    assert s.automatability == 0.5  # 2 of 4 test steps ran without a human
    assert s.execution_coverage == 0.75
    assert s.by_priority["High"]["failed"] == 1 and s.by_priority["Unset"]["needs_review"] == 1

    cases = [
        TestCase(external_id="C1", title="a", priority=Priority.HIGH, refs=["R1", "R2"]),
        TestCase(external_id="C2", title="b", refs=["R2"]),
        TestCase(external_id="C9", title="c", refs=["R3"]),
    ]
    assert requirement_status(cases, outcomes) == {"R1": "passed", "R2": "failed"}


def test_evaluate_counts():
    expected = {"C1": "pass", "C2": "fail", "C3": "fail", "C4": "pass", "C5": "pass"}
    got = {"C1": "passed", "C2": "failed", "C3": "passed", "C4": "failed", "C5": "needs_review"}
    r = evaluate(got, expected)
    assert (r.bugs_caught, r.bugs_missed, r.false_failures, r.correct_passes, r.needs_review) == (
        1,
        1,
        1,
        1,
        1,
    )
    assert r.decided_accuracy == 0.5
    assert r.end_to_end_accuracy == 0.4
