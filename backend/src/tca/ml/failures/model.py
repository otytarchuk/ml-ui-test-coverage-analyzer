"""Group failures into causes.

* `SignatureClusterer` - baseline: the usual dedup key (kind + type + target + error text
  with numbers and quoted strings masked); equal keys = one group.
* `EmbeddingClusterer` - baseline: bge-small cosine of error + step text, average-linkage
  clustering with a distance cut tuned on generated runs.
* `PairClusterer` - ours: a logistic "same cause?" model over pair features (both
  cosines, same target / type / signature / section / case, ...) trained on generated
  failures; average-linkage clustering on 1 - P(same cause).

Clustering is scipy's hierarchical clustering: no new dependency, CPU, instant at the
size of one run's failures.
"""

import json
import re
from pathlib import Path
from typing import Protocol

import numpy as np

from tca.executor.grounding import Embedder
from tca.ml.failures.records import FailureRecord, normalize

MODEL_FILE = "clusterer.json"

PAIR_FEATURES = [
    "cos_error",
    "cos_step",
    "same_kind",
    "same_detail",
    "same_target",
    "target_overlap",
    "same_signature",
    "same_actual",
    "same_case",
    "same_step",
    "both_precondition",
    "same_section",
    "want_overlap",
    "same_status",
]

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if len(t) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _embeddings(records: list[FailureRecord], embedder: Embedder) -> tuple[np.ndarray, np.ndarray]:
    return (
        embedder.embed([r.error_text() for r in records]),
        embedder.embed([r.step() or r.title for r in records]),
    )


def pair_features(records: list[FailureRecord], embedder: Embedder) -> np.ndarray:
    """(n, n, len(PAIR_FEATURES)) features of every pair."""
    n = len(records)
    x = np.zeros((n, n, len(PAIR_FEATURES)), dtype=np.float32)
    if n == 0:
        return x
    e_err, e_step = _embeddings(records, embedder)
    x[..., 0] = e_err @ e_err.T
    x[..., 1] = e_step @ e_step.T
    tgt = [_tokens(r.target) for r in records]
    want = [_tokens(r.want) for r in records]
    sig = [r.signature() for r in records]
    act = [normalize(r.actual) for r in records]
    sec = [r.section.split(">")[0].strip().lower() for r in records]
    for i in range(n):
        a = records[i]
        for j in range(i + 1, n):
            b = records[j]
            v = [
                a.kind == b.kind,
                a.detail == b.detail,
                bool(a.target) and a.target.lower().strip() == b.target.lower().strip(),
                _jaccard(tgt[i], tgt[j]),
                sig[i] == sig[j],
                bool(act[i]) and act[i] == act[j],
                a.case == b.case,
                bool(a.step_text) and a.step_text == b.step_text,
                a.phase == b.phase == "precondition",
                bool(sec[i]) and sec[i] == sec[j],
                _jaccard(want[i], want[j]),
                a.status == b.status,
            ]
            x[i, j, 2:] = v
            x[j, i, 2:] = v
    return x


def _cut(similarity: np.ndarray, threshold: float) -> list[int]:
    """Average-linkage clusters of pairs with mean similarity >= threshold."""
    n = len(similarity)
    if n == 0:
        return []
    if n == 1:
        return [0]
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    dist = np.clip(1.0 - similarity, 0.0, None).astype(np.float64)
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2
    z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(z, t=1.0 - threshold, criterion="distance")
    # Renumber by first appearance so group ids are stable.
    order: dict[int, int] = {}
    return [order.setdefault(int(lb), len(order)) for lb in labels]


class Clusterer(Protocol):
    name: str

    def cluster(self, records: list[FailureRecord]) -> list[int]: ...


class SignatureClusterer:
    name = "signature"

    def cluster(self, records: list[FailureRecord]) -> list[int]:
        ids: dict[str, int] = {}
        return [ids.setdefault(r.signature(), len(ids)) for r in records]


class EmbeddingClusterer:
    def __init__(self, embedder: Embedder, threshold: float = 0.85) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.name = f"embedding-cosine:{embedder.name}"

    def similarity(self, records: list[FailureRecord]) -> np.ndarray:
        if not records:
            return np.zeros((0, 0))
        e_err, e_step = _embeddings(records, self.embedder)
        return (e_err @ e_err.T + e_step @ e_step.T) / 2

    def cluster(self, records: list[FailureRecord]) -> list[int]:
        return _cut(self.similarity(records), self.threshold)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class PairClusterer:
    def __init__(self, embedder: Embedder, model_dir: Path) -> None:
        meta = json.loads((model_dir / MODEL_FILE).read_text())
        if meta["features"] != PAIR_FEATURES:
            raise ValueError("failure clusterer was trained with different features; retrain it")
        self.embedder = embedder
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.scale = np.array(meta["scale"], dtype=np.float32)
        self.coef = np.array(meta["coef"], dtype=np.float32)
        self.intercept = float(meta["intercept"])
        self.threshold = float(meta["threshold"])
        self.name = f"pair-logistic:{embedder.name}"

    def similarity(self, records: list[FailureRecord]) -> np.ndarray:
        x = pair_features(records, self.embedder)
        p = sigmoid(((x - self.mean) / self.scale) @ self.coef + self.intercept)
        if len(p):
            np.fill_diagonal(p, 1.0)
        return p

    def cluster(self, records: list[FailureRecord]) -> list[int]:
        return _cut(self.similarity(records), self.threshold)
