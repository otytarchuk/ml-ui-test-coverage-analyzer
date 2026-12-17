"""Features of one test case for the priority / severity model.

Three kinds, and the case's own TMS priority is never among them (that is what the model
checks):

* wording: the bge-small embedding of title + steps, compressed with PCA fitted on the
  training suites;
* shape: number of steps, action types from the rule parser, preconditions;
* context: priority of the linked requirement, and the TMS priorities of the *other*
  cases in the same section / for the same requirement / in the whole project.
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from tca.domain import Requirement, TestCase
from tca.executor.grounding import Embedder
from tca.executor.parsing import ActionType, RuleStepParser

N_TEXT = 12
TEXT_FEATURES = [f"text_{i}" for i in range(N_TEXT)]
OTHER_FEATURES = [
    "req_priority",  # highest priority of the linked requirements (1 = Low .. 4 = Critical)
    "req_linked",
    "req_cos",  # cosine of the case to its requirement's text
    "req_cos_rank",  # 0 = the requirement's closest case (usually the happy path)
    "section_mean",  # mean TMS priority of the other cases in the section
    "section_n",
    "req_cases_mean",  # ... of the other cases linked to the same requirement
    "project_mean",  # ... of every other case in the project
    "n_steps",
    "n_click",
    "n_fill",
    "n_navigate",
    "n_assert",
    "has_preconditions",
    "title_words",
]
FEATURES = TEXT_FEATURES + OTHER_FEATURES
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURES)}

# Readable groups for the "why" view: SHAP values of a group's features are added up.
GROUPS = {
    "wording": "Wording of the case",
    "req_priority": "Priority of the linked requirement",
    "req_linked": "Linked to a requirement",
    "happy_path": "Main flow of its requirement",
    "section": "Other cases in the same section",
    "req_cases": "Other cases for the same requirement",
    "project": "Usual priority in this project",
    "steps": "Number and kind of steps",
    "preconditions": "Preconditions",
}


def group_of(feature: str) -> str:
    if feature.startswith("text_") or feature == "title_words":
        return "wording"
    if feature.startswith("section_"):
        return "section"
    if feature.startswith("req_cases"):
        return "req_cases"
    if feature.startswith("project_"):
        return "project"
    if feature.startswith("n_"):
        return "steps"
    if feature in ("req_cos", "req_cos_rank"):
        return "happy_path"
    if feature == "has_preconditions":
        return "preconditions"
    return feature


def risk_text(c: TestCase) -> str:
    parts = [c.title]
    for s in c.steps:
        parts += [s.action, s.expected]
    return ". ".join(p for p in parts if p)


def _section_key(section: str) -> str:
    return section.split(">")[0].strip().lower()


_PARSER = RuleStepParser()


def _shape(c: TestCase) -> list[float]:
    counts = defaultdict(int)
    n_assert = 0
    for s in c.steps:
        parsed = _PARSER.parse(s.action, s.expected)
        for a in parsed.actions:
            counts[a.type] += 1
        n_assert += len(parsed.assertions)
    return [
        len(c.steps),
        counts[ActionType.CLICK] + counts[ActionType.CHECK] + counts[ActionType.SELECT],
        counts[ActionType.FILL],
        counts[ActionType.NAVIGATE],
        n_assert,
        float(bool(c.preconditions.strip())),
        len(c.title.split()),
    ]


def _loo_mean(values: list[float], own: float | None) -> float:
    """Mean of the group without this case's own value (NaN if nothing is left)."""
    total, n = sum(values), len(values)
    if own is not None:
        total, n = total - own, n - 1
    return total / n if n > 0 else np.nan


def embed_cases(cases: Sequence[TestCase], embedder: Embedder) -> np.ndarray:
    if not cases:
        return np.zeros((0, 384), dtype=np.float32)
    return embedder.embed([risk_text(c) for c in cases])


def featurize(
    requirements: list[Requirement],
    cases: list[TestCase],
    embedder: Embedder,
    pca_mean: np.ndarray,
    pca_components: np.ndarray,
) -> np.ndarray:
    """(n_cases, len(FEATURES)) matrix."""
    n = len(cases)
    x = np.full((n, len(FEATURES)), np.nan, dtype=np.float32)
    if n == 0:
        return x
    emb = embed_cases(cases, embedder)
    x[:, :N_TEXT] = (emb - pca_mean) @ pca_components.T
    if requirements:
        remb = embedder.embed([f"{r.title}. {r.description}".strip(" .") for r in requirements])
        cos = emb @ remb.T  # (cases, requirements)
    req_index = {r.key: j for j, r in enumerate(requirements)}

    req_p = {r.key: r.priority.weight for r in requirements if r.priority}
    known = {r.key for r in requirements}
    own = [c.priority.weight if c.priority else None for c in cases]
    by_section: dict[str, list[float]] = defaultdict(list)
    by_req: dict[str, list[float]] = defaultdict(list)
    for c, p in zip(cases, own, strict=True):
        if p is None:
            continue
        by_section[_section_key(c.section)].append(p)
        for r in c.refs:
            by_req[r].append(p)
    everything = [p for p in own if p is not None]

    for i, c in enumerate(cases):
        f = FEATURE_INDEX
        linked = [r for r in c.refs if r in known]
        prios = [req_p[r] for r in linked if r in req_p]
        x[i, f["req_priority"]] = max(prios) if prios else np.nan
        x[i, f["req_linked"]] = float(bool(linked))
        if linked:
            j = max((req_index[r] for r in linked), key=lambda j: cos[i, j])
            mates = [k for k, o in enumerate(cases) if requirements[j].key in o.refs]
            x[i, f["req_cos"]] = cos[i, j]
            x[i, f["req_cos_rank"]] = sum(1 for k in mates if cos[k, j] > cos[i, j])
        sec = by_section[_section_key(c.section)] if c.section.strip() else []
        x[i, f["section_mean"]] = _loo_mean(sec, own[i]) if sec else np.nan
        x[i, f["section_n"]] = len(sec) - (own[i] is not None) if sec else 0
        peers = [v for r in linked for v in by_req[r]]
        n_own = sum(1 for r in linked if own[i] is not None and by_req[r])
        x[i, f["req_cases_mean"]] = (
            (sum(peers) - n_own * own[i]) / (len(peers) - n_own)
            if own[i] is not None and len(peers) > n_own
            else (sum(peers) / len(peers) if own[i] is None and peers else np.nan)
        )
        x[i, f["project_mean"]] = _loo_mean(everything, own[i]) if everything else np.nan
        x[i, N_TEXT + OTHER_FEATURES.index("n_steps") :] = _shape(c)
    return x
