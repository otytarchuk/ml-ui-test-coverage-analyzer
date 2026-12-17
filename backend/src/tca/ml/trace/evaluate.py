"""Score a linker on projects with known links.

* precision / recall / F1 of the pairs at or above the linker's threshold;
* recall@1 / recall@3: for cases that test something, is a right requirement the
  linker's first (top three) suggestion?
"""

from dataclasses import dataclass, field

import numpy as np

from tca.ml.trace.model import Linker, decide
from tca.ml.trace.synth import TraceProject


@dataclass
class LinkScore:
    linker: str
    projects: int = 0
    cases: int = 0
    gold_links: int = 0
    predicted: int = 0
    correct: int = 0
    hit1: int = 0
    hit3: int = 0
    errors: list[dict] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.correct / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        return self.correct / self.gold_links if self.gold_links else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def r_at_1(self) -> float:
        return self.hit1 / self.cases if self.cases else 0.0

    @property
    def r_at_3(self) -> float:
        return self.hit3 / self.cases if self.cases else 0.0


def gold_matrix(p: TraceProject) -> np.ndarray:
    keys = [r.key for r in p.requirements]
    y = np.zeros((len(keys), len(p.cases)), dtype=np.int8)
    for j, c in enumerate(p.cases):
        for k in p.gold.get(c.external_id, []):
            if k in keys:
                y[keys.index(k), j] = 1
    return y


def evaluate(linker: Linker, projects: list[TraceProject]) -> LinkScore:
    s = LinkScore(linker.name, projects=len(projects))
    for p in projects:
        if not p.requirements or not p.cases:
            continue
        scores = linker.score(p.requirements, p.cases)
        y = gold_matrix(p)
        pred = decide(scores, linker.threshold, linker.extra_threshold)
        s.gold_links += int(y.sum())
        s.predicted += int(pred.sum())
        s.correct += int((pred & (y == 1)).sum())
        keys = [r.key for r in p.requirements]
        for j, c in enumerate(p.cases):
            order = np.argsort(-scores[:, j])
            gold = set(np.flatnonzero(y[:, j]))
            if gold:
                s.cases += 1
                s.hit1 += int(order[0] in gold)
                s.hit3 += int(bool(gold & set(order[:3])))
            wrong = [keys[i] for i in np.flatnonzero(pred[:, j]) if i not in gold]
            missed = [keys[i] for i in gold if not pred[i, j]]
            if wrong or missed:
                s.errors.append(
                    {
                        "case": f"{c.external_id} {c.title}",
                        "gold": [keys[i] for i in sorted(gold)],
                        "extra": wrong,
                        "missed": missed,
                        "top": [(keys[i], round(float(scores[i, j]), 3)) for i in order[:3]],
                    }
                )
    return s


def best_thresholds(scores: list[np.ndarray], golds: list[np.ndarray]) -> tuple[float, float]:
    """(threshold, extra_threshold) with the best pair-level F1 over the given projects."""
    flat = np.concatenate([a.ravel() for a in scores])
    grid = np.unique(np.quantile(flat, np.linspace(0.6, 0.999, 60)))
    best, best_f1 = (0.5, 0.9), -1.0
    for t in grid:
        for t2 in grid[grid >= t]:
            tp = fp = fn = 0
            for sc, y in zip(scores, golds, strict=True):
                pred = decide(sc, t, t2)
                tp += int((pred & (y == 1)).sum())
                fp += int((pred & (y == 0)).sum())
                fn += int((~pred & (y == 1)).sum())
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            if f1 > best_f1:
                best, best_f1 = (float(t), float(t2)), f1
    return best
