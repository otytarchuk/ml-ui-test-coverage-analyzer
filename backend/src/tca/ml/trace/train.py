"""Train the trace linker on generated projects, split by domain.

Train and calibration domains are disjoint from the test domains, so the reported numbers
say how the linker does on an app it has never seen. The threshold is the one with the
best F1 on the calibration domains.
"""

import json
import time
from pathlib import Path

import numpy as np

from tca.executor.grounding import Embedder
from tca.ml.trace.evaluate import best_thresholds, gold_matrix
from tca.ml.trace.features import FEATURES, featurize
from tca.ml.trace.model import MODEL_FILE, sigmoid
from tca.ml.trace.synth import TraceProject

VAL_DOMAINS = ("chat",)
TEST_DOMAINS = ("clinic", "fitness")


def split_by_domain(
    projects: list[TraceProject],
) -> tuple[list[TraceProject], list[TraceProject], list[TraceProject]]:
    return (
        [p for p in projects if p.domain not in VAL_DOMAINS + TEST_DOMAINS],
        [p for p in projects if p.domain in VAL_DOMAINS],
        [p for p in projects if p.domain in TEST_DOMAINS],
    )


def _xy(
    projects: list[TraceProject], embedder: Embedder
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    xs, ys = [], []
    for p in projects:
        if p.requirements and p.cases:
            xs.append(featurize(p.requirements, p.cases, embedder))
            ys.append(gold_matrix(p))
    return xs, ys


def prefetch(projects: list[TraceProject], embedder: Embedder) -> None:
    """Embed every text of every project in one batch (the embedder caches them)."""
    from tca.ml.trace.features import case_text, req_text

    texts = set()
    for p in projects:
        texts.update(req_text(r) for r in p.requirements)
        texts.update(r.title for r in p.requirements)
        texts.update(case_text(c) for c in p.cases)
        texts.update(c.title for c in p.cases)
    embedder.embed(sorted(texts))


def train(projects: list[TraceProject], out: Path, embedder: Embedder, c: float = 1.0) -> dict:
    from sklearn.linear_model import LogisticRegression

    start = time.monotonic()
    prefetch(projects, embedder)
    tr, va, _ = split_by_domain(projects)
    xs, ys = _xy(tr, embedder)
    x = np.concatenate([a.reshape(-1, len(FEATURES)) for a in xs])
    y = np.concatenate([a.ravel() for a in ys])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    model = LogisticRegression(alpha=1.0 / c, max_iter=2000).fit((x - mean) / scale, y)
    coef, intercept = model.coef_[0], float(model.intercept_[0])

    vxs, vys = _xy(va, embedder)
    v_scores = [sigmoid(((a - mean) / scale) @ coef + intercept) for a in vxs]
    threshold, extra = best_thresholds(v_scores, vys)
    # The cosine baseline gets its thresholds tuned the same way, on the same domain.
    cos_t, cos_extra = best_thresholds([a[..., 0] for a in vxs], vys)

    meta = {
        "features": FEATURES,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": coef.tolist(),
        "intercept": intercept,
        "threshold": round(threshold, 4),
        "extra_threshold": round(extra, 4),
        "cosine_baseline": {"threshold": round(cos_t, 4), "extra_threshold": round(cos_extra, 4)},
        "embedding_model": embedder.name,
        "train_projects": len(tr),
        "train_pairs": int(len(y)),
        "positive_pairs": int(y.sum()),
        "val_domains": list(VAL_DOMAINS),
        "test_domains": list(TEST_DOMAINS),
        "train_seconds": round(time.monotonic() - start, 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / MODEL_FILE).write_text(json.dumps(meta, indent=2))
    return meta
