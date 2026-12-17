"""Score a clusterer against known causes.

* B-cubed precision / recall / F1: for each failure, how much of its predicted group shares
  its cause, and how much of its cause ended up in its group;
* adjusted Rand index;
* groups found vs true causes.
"""

from collections import Counter
from dataclasses import dataclass, field
from math import comb

from tca.ml.failures.model import Clusterer
from tca.ml.failures.synth import FailureSet


def bcubed(pred: list[int], gold: list[str]) -> tuple[float, float]:
    n = len(pred)
    p = r = 0.0
    for i in range(n):
        same_pred = [j for j in range(n) if pred[j] == pred[i]]
        same_gold = [j for j in range(n) if gold[j] == gold[i]]
        both = sum(1 for j in same_pred if gold[j] == gold[i])
        p += both / len(same_pred)
        r += both / len(same_gold)
    return p / n, r / n


def adjusted_rand(pred: list[int], gold: list[str]) -> float:
    n = len(pred)
    if n < 2:
        return 1.0
    pairs = Counter(zip(pred, gold, strict=True))
    sum_ij = sum(comb(v, 2) for v in pairs.values())
    sum_a = sum(comb(v, 2) for v in Counter(pred).values())
    sum_b = sum(comb(v, 2) for v in Counter(gold).values())
    expected = sum_a * sum_b / comb(n, 2)
    top = (sum_a + sum_b) / 2
    return 1.0 if top == expected else (sum_ij - expected) / (top - expected)


@dataclass
class ClusterScore:
    clusterer: str
    sets: int = 0
    failures: int = 0
    causes: int = 0
    groups: int = 0
    _p: float = 0.0
    _r: float = 0.0
    _ari: float = 0.0
    details: list[dict] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self._p / self.sets if self.sets else 0.0

    @property
    def recall(self) -> float:
        return self._r / self.sets if self.sets else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def ari(self) -> float:
        return self._ari / self.sets if self.sets else 0.0


def evaluate(clusterer: Clusterer, sets: list[FailureSet]) -> ClusterScore:
    s = ClusterScore(clusterer.name)
    for fs in sets:
        if not fs.records:
            continue
        pred = clusterer.cluster(fs.records)
        p, r = bcubed(pred, fs.causes)
        s.sets += 1
        s.failures += len(pred)
        s.causes += len(set(fs.causes))
        s.groups += len(set(pred))
        s._p, s._r, s._ari = s._p + p, s._r + r, s._ari + adjusted_rand(pred, fs.causes)
        s.details.append(
            {
                "set": fs.name,
                "rows": [
                    (g, c, f"run {rec.run_id} {rec.case}: {rec.summary()}")
                    for g, c, rec in sorted(
                        zip(pred, fs.causes, fs.records, strict=True), key=lambda t: t[0]
                    )
                ],
            }
        )
    return s
