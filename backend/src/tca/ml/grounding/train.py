"""Train the element ranker: LightGBM LambdaRank over (query, candidate) features.

Groups are grounding decisions; exactly one candidate per group is relevant. Pages are
split train / calibration / test, so the calibration and the reported numbers come from
pages the trees never saw. The top-1 probability (softmax over a group's scores) is mapped
to "how often top-1 is right" with isotonic regression, stored as a small lookup table so
the runtime needs only lightgbm and numpy.
"""

import json
import random
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from tca.executor.dom import Candidate
from tca.executor.grounding import EmbeddingGrounder, filter_pool
from tca.ml.grounding.features import FEATURES, featurize

MODEL_FILE = "ranker.txt"
CALIBRATION_FILE = "calibration.json"
META_FILE = "meta.json"


class Group:
    __slots__ = ("x", "y", "row")

    def __init__(self, x: np.ndarray, y: np.ndarray, row: dict) -> None:
        self.x, self.y, self.row = x, y, row


def build_groups(rows: Iterable[dict], scorer: EmbeddingGrounder) -> list[Group]:
    """Apply the runtime filters, embed and featurize. Rows whose gold is filtered out are
    skipped (the ranker can't fix those; they are counted by the evaluation instead)."""
    prepared = []
    texts: set[str] = set()
    for row in rows:
        cands = [Candidate.model_validate(c) for c in row["candidates"]]
        pool = filter_pool(row["kind"], cands, row.get("context", ""), row.get("value", ""))
        if row["gold"] not in {c.tca_id for c in pool} or not row["target"]:
            continue
        query = f"{row['target']} {row.get('context', '')}".strip()
        prepared.append((row, pool, query))
        texts.add(query)
        texts.update(c.describe() for c in pool)
    scorer.embedder.embed(sorted(texts))  # one big batch fills the cache

    groups = []
    for row, pool, query in prepared:
        ids = [c.tca_id for c in pool]
        cos = scorer.cosines(query, pool)
        x = featurize(
            row["kind"], row["target"], row.get("context", ""), row.get("value", ""), pool, cos
        )
        y = np.array([1 if i == row["gold"] else 0 for i in ids], dtype=np.int32)
        groups.append(Group(x, y, row))
    return groups


def softmax(scores: np.ndarray) -> np.ndarray:
    e = np.exp(scores - scores.max())
    return e / e.sum()


def split_by_page(rows: list[dict], seed: int = 0) -> tuple[list[dict], list[dict], list[dict]]:
    pages = sorted({r["page"] for r in rows})
    random.Random(seed).shuffle(pages)
    n = len(pages)
    val = set(pages[: n * 15 // 100])
    test = set(pages[n * 15 // 100 : n * 30 // 100])
    return (
        [r for r in rows if r["page"] not in val | test],
        [r for r in rows if r["page"] in val],
        [r for r in rows if r["page"] in test],
    )


def _stack(groups: list[Group]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    return (
        np.vstack([g.x for g in groups]),
        np.concatenate([g.y for g in groups]),
        [len(g.y) for g in groups],
    )


def train(
    rows: list[dict],
    out: Path,
    scorer: EmbeddingGrounder,
    extra_rows: list[dict] | None = None,
    seed: int = 0,
) -> dict:
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    start = time.monotonic()
    train_rows, val_rows, test_rows = split_by_page(rows, seed)
    train_rows = train_rows + list(extra_rows or [])  # reviewed corrections always train
    tr = build_groups(train_rows, scorer)
    va = build_groups(val_rows, scorer)
    te = build_groups(test_rows, scorer)
    x_tr, y_tr, g_tr = _stack(tr)
    x_va, y_va, g_va = _stack(va)

    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    )
    model.fit(
        x_tr, y_tr, group=g_tr,
        eval_X=(x_va,), eval_y=(y_va,), eval_group=[g_va], eval_at=[1],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )  # fmt: skip
    booster = model.booster_

    # Calibrate on the held-out calibration pages.
    p_top, correct = [], []
    for g in va:
        p = softmax(booster.predict(g.x, num_threads=1))
        p_top.append(float(p.max()))
        correct.append(float(g.y[int(p.argmax())] == 1))
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_top, correct)

    out.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out / MODEL_FILE))
    (out / CALIBRATION_FILE).write_text(
        json.dumps({"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()})
    )
    importance = dict(
        sorted(
            zip(FEATURES, booster.feature_importance("gain").round(1).tolist(), strict=True),
            key=lambda kv: -kv[1],
        )
    )
    meta = {
        "features": FEATURES,
        "embedding_model": scorer.embedder.name,
        "train_groups": len(tr),
        "val_groups": len(va),
        "test_groups": len(te),
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "train_seconds": round(time.monotonic() - start, 1),
        "importance_gain": importance,
    }
    (out / META_FILE).write_text(json.dumps(meta, indent=2))
    return meta
