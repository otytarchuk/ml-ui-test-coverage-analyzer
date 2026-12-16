import random
import re

import numpy as np
import pytest
from test_api import client  # noqa: F401 - fixture
from test_execution_units import BagOfWordsEmbedder, cand

from tca.executor.dom import Candidate
from tca.executor.grounding import EmbeddingGrounder
from tca.executor.memory import SelectorMemory, url_key
from tca.executor.parsing import ActionType
from tca.ml.grounding.features import FEATURE_INDEX, FEATURES, featurize, is_icon_only
from tca.ml.grounding.synth import DEMO_LABELS, generate_page


def test_synthetic_pages_have_gold_and_no_demo_labels():
    rng = random.Random(3)
    for _ in range(150):
        page = generate_page(rng)
        keys = set(re.findall(r'data-gold="(g\d+)"', page.html))
        assert page.queries and all(q.gold in keys for q in page.queries)
        names = re.findall(r'>([^<>]+)</(?:a|button|label|option)>|aria-label="([^"]+)"', page.html)
        for text, aria in names:
            assert (text or aria).strip().lower() not in DEMO_LABELS


def test_features_mark_icons_and_repeated_names():
    pool = [
        cand(0, "link", "Shopping basket", text="🧺 2"),
        cand(1, "button", "Add to basket", text="Add to basket", context="Desk Lamp"),
        cand(2, "button", "Add to basket", text="Add to basket", context="Yoga Mat"),
    ]
    assert is_icon_only(pool[0]) and not is_icon_only(pool[1])
    x = featurize(ActionType.CLICK, "basket icon", "", "", pool, np.array([0.7, 0.8, 0.8]))
    assert x.shape == (3, len(FEATURES))
    f = FEATURE_INDEX
    assert x[0, f["q_icon_x_icon_only"]] == 1 and x[1, f["q_icon_x_icon_only"]] == 0
    assert x[1, f["dup_count"]] == 2 and x[0, f["dup_count"]] == 1
    assert x[1, f["cos_rank"]] == 0 and x[0, f["cos_gap"]] == pytest.approx(0.1)


def test_selector_memory_matches_normalised_step_on_same_page():
    assert url_key("http://localhost:8711/#/products") == "/#/products"
    assert url_key("http://demo-app/#/products?x=1") == "/#/products?x=1"
    mem = SelectorMemory()
    mem.add("click", "cart icon", "", "/#/products", 'get_by_role("link", name="Shopping cart")')
    hit = mem.lookup(ActionType.CLICK, "Cart  Icon", "", "http://other-host/#/products")
    assert hit == 'get_by_role("link", name="Shopping cart")'
    assert mem.lookup(ActionType.CLICK, "cart icon", "", "http://x/#/cart") is None


def _toy_rows(n: int) -> list[dict]:
    """Pages where cosine alone is fooled: icon links next to repeated card buttons."""
    rng = random.Random(0)
    rows = []
    for page in range(n):
        noun = rng.choice(["basket", "bag", "trolley", "box"])
        cands = [cand(0, "link", f"View your shopping {noun}", text="🛍", context="nav")]
        for i, item in enumerate(rng.sample(["Lamp", "Mat", "Hat", "Pot", "Pan"], 3), start=1):
            cands.append(cand(i, "button", f"Add to {noun}", context=item))
        cands.append(cand(9, "link", "Help", context="nav"))
        rows.append(
            {
                "page": page,
                "kind": "click",
                "target": f"{noun} icon",
                "context": "",
                "gold": "0",
                "candidates": [c.model_dump() for c in cands],
            }
        )
    return rows


def test_ranker_learns_icon_queries(tmp_path):
    pytest.importorskip("sklearn")
    from tca.ml.grounding.model import RankerGrounder
    from tca.ml.grounding.train import train

    embedder = BagOfWordsEmbedder()
    rows = _toy_rows(240)
    pool = [Candidate.model_validate(c) for c in rows[0]["candidates"]]
    baseline = EmbeddingGrounder(embedder)
    assert baseline.ground(ActionType.CLICK, rows[0]["target"], pool).candidate.tca_id != "0"

    meta = train(rows, tmp_path, baseline)
    assert meta["train_groups"] > 100
    g = RankerGrounder(embedder, tmp_path).ground(ActionType.CLICK, rows[0]["target"], pool)
    assert g.candidate.tca_id == "0"
    assert 0.0 <= g.confidence <= 1.0
    assert g.ranked[0].tca_id == "0" and g.ranked[0].selector.startswith('get_by_role("link"')


def test_review_queue_roundtrip(client):  # noqa: F811
    from tca.db import Repository, session_scope
    from tca.db.models import CaseRunRow

    candidates = [
        cand(3, "link", "Shopping cart", text="🛒", x=900, y=10, w=40, h=20).model_dump(),
        cand(7, "button", "Add to cart", context="Desk Lamp").model_dump(),
    ]
    action = {
        "action": {
            "type": "click",
            "target": "cart icon",
            "context": "",
            "value": "",
            "url": "",
            "raw": "",
        },
        "status": "needs_review",
        "error": "ambiguous target",
        "ranked": [{"tca_id": "7", "description": "button: Add to cart", "score": 0.8}],
        "url_path": "/#/products",
        "candidates": candidates,
    }
    with session_scope() as s:
        repo = Repository(s)
        project = repo.get_or_create_project("demo")
        run = repo.create_run(project, "http://x")
        run.status = "done"
        repo.add_case_run(
            run,
            CaseRunRow(
                external_id="C1", title="Open cart", status="needs_review",
                steps=[{"phase": "step", "idx": 2, "action_text": "Click the cart icon",
                        "status": "needs_review", "actions": [action], "screenshot": "x.png"}],
            ),
        )  # fmt: skip
        run_id = run.id

    items = client.get("/api/projects/demo/review").json()
    assert len(items) == 1 and items[0]["target"] == "cart icon" and items[0]["answer"] is None
    body = {"run_id": run_id, "case": "C1", "phase": "step", "step": 2, "action": 0, "tca_id": "3"}
    r = client.post("/api/projects/demo/review", json=body)
    assert r.status_code == 201, r.text
    assert r.json()["selector"] == 'get_by_role("link", name="Shopping cart")'
    # Answering again replaces the old answer instead of adding a second one.
    client.post("/api/projects/demo/review", json=body)
    labels = client.get("/api/projects/demo/labels").json()
    assert len(labels) == 1
    assert client.get("/api/projects/demo/review").json()[0]["answer"] == labels[0]["selector"]
    bad = client.post("/api/projects/demo/review", json={**body, "tca_id": "99"})
    assert bad.status_code == 422
    assert client.delete(f"/api/projects/demo/labels/{labels[0]['id']}").status_code == 204
    assert client.get("/api/projects/demo/labels").json() == []
