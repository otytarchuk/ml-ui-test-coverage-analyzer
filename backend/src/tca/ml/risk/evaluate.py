"""Score priority predictors on suites with known priorities.

* accuracy, macro-F1 and "within one level" against the true priority;
* on generated suites, how well the suspicious-priority flag finds the planted wrong
  priorities (precision / recall).
"""

from dataclasses import dataclass, field

import numpy as np

from tca.domain import Priority
from tca.ml.risk.model import PRIORITIES, HeuristicPrioritizer, RiskModel
from tca.ml.risk.synth import RiskProject


@dataclass
class PriorityScore:
    predictor: str
    cases: int = 0
    correct: int = 0
    within_one: int = 0
    confusion: np.ndarray = field(default_factory=lambda: np.zeros((4, 4), dtype=int))
    flagged: int = 0
    flagged_right: int = 0
    planted: int = 0
    rows: list[dict] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return self.correct / self.cases if self.cases else 0.0

    @property
    def within(self) -> float:
        return self.within_one / self.cases if self.cases else 0.0

    @property
    def macro_f1(self) -> float:
        f1s = []
        for k in range(4):
            tp = self.confusion[k, k]
            fp = self.confusion[:, k].sum() - tp
            fn = self.confusion[k, :].sum() - tp
            if tp + fp + fn:
                f1s.append(2 * tp / (2 * tp + fp + fn))
        return float(np.mean(f1s)) if f1s else 0.0

    @property
    def flag_precision(self) -> float:
        return self.flagged_right / self.flagged if self.flagged else 0.0

    @property
    def flag_recall(self) -> float:
        return self.flagged_right / self.planted if self.planted else 0.0


def _score(
    s: PriorityScore,
    p: RiskProject,
    preds: list[Priority],
    flags: list[bool],
    probs: np.ndarray | None,
) -> None:
    for i, c in enumerate(p.cases):
        gold = p.true_priority.get(c.external_id)
        if gold is None:
            continue
        g, k = PRIORITIES.index(gold), PRIORITIES.index(preds[i])
        s.cases += 1
        s.correct += int(g == k)
        s.within_one += int(abs(g - k) <= 1)
        s.confusion[g, k] += 1
        planted = c.external_id in p.corrupted
        s.planted += int(planted)
        s.flagged += int(flags[i])
        s.flagged_right += int(flags[i] and planted)
        s.rows.append(
            {
                "case": f"{c.external_id} {c.title}",
                "tms": c.priority.value if c.priority else None,
                "gold": gold.value,
                "predicted": preds[i].value,
                "flag": flags[i],
                "p": None if probs is None else [round(float(v), 2) for v in probs[i]],
            }
        )


def evaluate_heuristic(projects: list[RiskProject]) -> PriorityScore:
    h = HeuristicPrioritizer()
    s = PriorityScore(h.name)
    for p in projects:
        preds = h.predict_priority(p.requirements, p.cases)
        # The heuristic's flag: the TMS value is two or more levels from its guess.
        flags = [
            c.priority is not None and abs(PRIORITIES.index(c.priority) - PRIORITIES.index(q)) >= 2
            for c, q in zip(p.cases, preds, strict=True)
        ]
        _score(s, p, preds, flags, None)
    return s


def evaluate_majority(projects: list[RiskProject], majority: Priority) -> PriorityScore:
    s = PriorityScore(f"majority:{majority.value}")
    for p in projects:
        _score(s, p, [majority] * len(p.cases), [False] * len(p.cases), None)
    return s


def evaluate_model(model: RiskModel, projects: list[RiskProject]) -> PriorityScore:
    s = PriorityScore(model.name)
    for p in projects:
        pp, _ = model.probabilities(p.requirements, p.cases)
        if not len(pp):
            continue
        preds = [PRIORITIES[int(k)] for k in pp.argmax(axis=1)]
        flags = [
            c.priority is not None
            and c.priority != preds[i]
            and pp[i, PRIORITIES.index(c.priority)] < model.suspicious_below
            for i, c in enumerate(p.cases)
        ]
        _score(s, p, preds, flags, pp)
    return s
