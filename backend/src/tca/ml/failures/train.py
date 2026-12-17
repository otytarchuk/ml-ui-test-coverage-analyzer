"""Train the "same cause?" pair model on generated failures, split by domain.

Same domain split as the other models. The clustering cut is the one with the best mean
B-cubed F1 on the calibration domain; the embedding baseline gets its cut tuned the same way.
"""

import json
import time
from pathlib import Path

import numpy as np

from tca.executor.grounding import Embedder
from tca.ml.failures.evaluate import evaluate
from tca.ml.failures.model import (
    MODEL_FILE,
    PAIR_FEATURES,
    EmbeddingClusterer,
    PairClusterer,
    pair_features,
)
from tca.ml.failures.synth import FailureSet
from tca.ml.trace.train import TEST_DOMAINS, VAL_DOMAINS


def domain_of(fs: FailureSet) -> str:
    return fs.name.rsplit("-", 1)[0]


def split_by_domain(
    sets: list[FailureSet],
) -> tuple[list[FailureSet], list[FailureSet], list[FailureSet]]:
    return (
        [s for s in sets if domain_of(s) not in VAL_DOMAINS + TEST_DOMAINS],
        [s for s in sets if domain_of(s) in VAL_DOMAINS],
        [s for s in sets if domain_of(s) in TEST_DOMAINS],
    )


def best_cut(clusterer, sets: list[FailureSet]) -> tuple[float, float]:
    best, best_f1 = 0.5, -1.0
    for t in np.linspace(0.3, 0.98, 35):
        clusterer.threshold = float(t)
        f1 = evaluate(clusterer, sets).f1
        if f1 > best_f1:
            best, best_f1 = float(t), f1
    clusterer.threshold = best
    return best, best_f1


def train(sets: list[FailureSet], out: Path, embedder: Embedder, c: float = 1.0) -> dict:
    from sklearn.linear_model import LogisticRegression

    start = time.monotonic()
    texts = set()
    for fs in sets:
        for r in fs.records:
            texts.update([r.error_text(), r.step() or r.title])
    embedder.embed(sorted(texts))
    tr, va, _ = split_by_domain(sets)
    xs, ys = [], []
    for fs in tr:
        x = pair_features(fs.records, embedder)
        iu = np.triu_indices(len(fs.records), k=1)
        gold = np.array(fs.causes)
        xs.append(x[iu])
        ys.append((gold[:, None] == gold[None, :])[iu])
    x, y = np.concatenate(xs), np.concatenate(ys).astype(int)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    lr = LogisticRegression(alpha=1.0 / c, max_iter=2000, class_weight="balanced").fit(
        (x - mean) / scale, y
    )
    meta = {
        "features": PAIR_FEATURES,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": lr.coef_[0].tolist(),
        "intercept": float(lr.intercept_[0]),
        "threshold": 0.5,
        "embedding_model": embedder.name,
        "train_sets": len(tr),
        "train_pairs": int(len(y)),
        "positive_pairs": int(y.sum()),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / MODEL_FILE).write_text(json.dumps(meta, indent=2))
    model = PairClusterer(embedder, out)
    meta["threshold"], meta["val_f1"] = (round(v, 3) for v in best_cut(model, va))
    base = EmbeddingClusterer(embedder)
    meta["embedding_baseline"] = {"threshold": round(best_cut(base, va)[0], 3)}
    meta["train_seconds"] = round(time.monotonic() - start, 1)
    (out / MODEL_FILE).write_text(json.dumps(meta, indent=2))
    return meta
