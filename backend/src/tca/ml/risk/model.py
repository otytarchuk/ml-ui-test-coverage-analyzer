"""Priority / severity suggestions for test cases.

* `HeuristicPrioritizer` - baseline: copy the linked requirement's priority, else the most
  common priority of the section, else of the project.
* `RiskModel` - ours: two LightGBM multiclass models (priority, severity) over the
  features in `features.py`. Each suggestion comes with SHAP contributions from LightGBM's
  own `pred_contrib`, grouped into a few readable reasons.

A case is flagged when its priority is missing, or when the model gives the priority it
has in the TMS less than `suspicious_below` probability.
"""

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tca.domain import Priority, Requirement, Severity, TestCase
from tca.executor.grounding import Embedder
from tca.ml.risk.features import FEATURE_INDEX, FEATURES, GROUPS, featurize, group_of

META_FILE = "risk.json"
PRIORITY_FILE = "priority.txt"
SEVERITY_FILE = "severity.txt"

PRIORITIES = [Priority.LOW, Priority.MEDIUM, Priority.HIGH, Priority.CRITICAL]
SEVERITIES = [Severity.TRIVIAL, Severity.MINOR, Severity.MAJOR, Severity.CRITICAL, Severity.BLOCKER]


@dataclass
class Reason:
    group: str
    label: str
    value: str
    contribution: float  # log-odds towards the suggested class (+ = for, - = against)


@dataclass
class Suggestion:
    case: str
    field: str  # "priority" | "severity"
    current: str | None
    suggested: str
    confidence: float  # probability of the suggested value
    current_probability: float | None  # the model's probability of the TMS value
    probabilities: dict[str, float]
    flag: str  # "missing" | "suspicious" | "" (agrees)
    reasons: list[Reason] = field(default_factory=list)


def _mode(values: list[Priority]) -> Priority | None:
    if not values:
        return None
    counts = Counter(values)
    top = max(counts.values())
    # Ties go to the higher priority (cheaper to over-test than to skip).
    return max((p for p, n in counts.items() if n == top), key=PRIORITIES.index)


class HeuristicPrioritizer:
    name = "heuristic:requirement-section-project"

    def predict_priority(
        self, requirements: list[Requirement], cases: list[TestCase]
    ) -> list[Priority]:
        req_p = {r.key: r.priority for r in requirements if r.priority}
        out = []
        for i, c in enumerate(cases):
            linked = [req_p[r] for r in c.refs if r in req_p]
            if linked:
                out.append(max(linked, key=PRIORITIES.index))
                continue
            others = [o for j, o in enumerate(cases) if j != i and o.priority]
            sec = c.section.split(">")[0].strip().lower()
            same = [o.priority for o in others if o.section.split(">")[0].strip().lower() == sec]
            out.append(
                (sec and _mode(same)) or _mode([o.priority for o in others]) or Priority.MEDIUM
            )
        return out


def _describe(group: str, x: np.ndarray) -> str:
    f = FEATURE_INDEX

    def level(v: float) -> str:
        if np.isnan(v):
            return "unknown"
        return PRIORITIES[int(round(min(4, max(1, v)))) - 1].value

    if group == "req_priority":
        return level(x[f["req_priority"]])
    if group == "req_linked":
        return "yes" if x[f["req_linked"]] else "no"
    if group == "section":
        v = x[f["section_mean"]]
        return "none" if np.isnan(v) else f"mostly {level(v)} ({int(x[f['section_n']])} cases)"
    if group == "req_cases":
        v = x[f["req_cases_mean"]]
        return "none" if np.isnan(v) else f"mostly {level(v)}"
    if group == "project":
        return f"mostly {level(x[f['project_mean']])}"
    if group == "steps":
        return f"{int(x[f['n_steps']])} steps, {int(x[f['n_fill']])} inputs"
    if group == "happy_path":
        r = x[f["req_cos_rank"]]
        return "no requirement" if np.isnan(r) else ("yes" if r == 0 else "no, a side case")
    if group == "preconditions":
        return "yes" if x[f["has_preconditions"]] else "none"
    if group == "wording":
        return "title and steps"
    return ""


class RiskModel:
    def __init__(self, embedder: Embedder, model_dir: Path) -> None:
        import lightgbm as lgb

        meta = json.loads((model_dir / META_FILE).read_text())
        if meta["features"] != FEATURES:
            raise ValueError("risk model was trained with different features; retrain it")
        self.meta = meta
        self.embedder = embedder
        self.pca_mean = np.array(meta["pca_mean"], dtype=np.float32)
        self.pca_components = np.array(meta["pca_components"], dtype=np.float32)
        self.suspicious_below = float(meta["suspicious_below"])
        self.priority = lgb.Booster(model_file=str(model_dir / PRIORITY_FILE))
        self.severity = lgb.Booster(model_file=str(model_dir / SEVERITY_FILE))
        self.name = f"lightgbm+pca:{embedder.name}"

    def features(self, requirements: list[Requirement], cases: list[TestCase]) -> np.ndarray:
        return featurize(requirements, cases, self.embedder, self.pca_mean, self.pca_components)

    def probabilities(
        self, requirements: list[Requirement], cases: list[TestCase]
    ) -> tuple[np.ndarray, np.ndarray]:
        x = self.features(requirements, cases)
        if not len(x):
            return np.zeros((0, 4)), np.zeros((0, 5))
        return (
            self.priority.predict(x, num_threads=1),
            self.severity.predict(x, num_threads=1),
        )

    def _reasons(self, booster, x: np.ndarray, cls: int, n_classes: int) -> list[Reason]:
        contrib = booster.predict(x[None, :], pred_contrib=True, num_threads=1)[0]
        width = len(FEATURES) + 1
        values = contrib[cls * width : (cls + 1) * width - 1]
        groups: dict[str, float] = {}
        for name, v in zip(FEATURES, values, strict=True):
            g = group_of(name)
            groups[g] = groups.get(g, 0.0) + float(v)
        ranked = sorted(groups.items(), key=lambda kv: -abs(kv[1]))
        return [
            Reason(g, GROUPS[g], _describe(g, x), round(v, 3)) for g, v in ranked if abs(v) >= 0.05
        ][:5]

    def suggest(
        self, requirements: list[Requirement], cases: list[TestCase], explain: bool = True
    ) -> list[Suggestion]:
        x = self.features(requirements, cases)
        if not len(x):
            return []
        pp = self.priority.predict(x, num_threads=1)
        ps = self.severity.predict(x, num_threads=1)
        out = []
        for i, c in enumerate(cases):
            for fld, probs, labels, current, booster in (
                ("priority", pp[i], PRIORITIES, c.priority, self.priority),
                ("severity", ps[i], SEVERITIES, c.severity, self.severity),
            ):
                k = int(np.argmax(probs))
                cur_p = float(probs[labels.index(current)]) if current else None
                if current is None:
                    flag = "missing"
                elif (
                    labels[k] != current
                    and cur_p is not None
                    and cur_p < self.suspicious_below
                    # Severity has five close levels: only flag a jump of two or more.
                    and (fld == "priority" or abs(k - labels.index(current)) >= 2)
                ):
                    flag = "suspicious"
                else:
                    flag = ""
                out.append(
                    Suggestion(
                        case=c.external_id,
                        field=fld,
                        current=current.value if current else None,
                        suggested=labels[k].value,
                        confidence=round(float(probs[k]), 4),
                        current_probability=round(cur_p, 4) if cur_p is not None else None,
                        probabilities={
                            lb.value: round(float(p), 4)
                            for lb, p in zip(labels, probs, strict=True)
                        },
                        flag=flag,
                        reasons=self._reasons(booster, x[i], k, len(labels))
                        if explain and flag
                        else [],
                    )
                )
        return out
