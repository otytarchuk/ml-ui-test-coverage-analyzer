"""Features for a (requirement, test case) pair.

Everything is computed inside one project: cosine and TF-IDF scores are also turned into
ranks and gaps ("is this the best requirement for the case, and by how much?"), which
carry over between projects much better than raw similarities. TMS refs are never used.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

from tca.domain import Requirement, TestCase
from tca.executor.grounding import Embedder

FEATURES = [
    "cos_full",  # requirement title + description vs the whole case
    "cos_title",  # requirement title vs case title
    "cos_inv_rank_case",  # 1 / (1 + rank of this requirement among the case's options)
    "cos_gap_case",  # best cosine for the case minus this one
    "cos_z_case",
    "cos_z_req",  # this case vs the other cases for the same requirement
    "case_top_margin",  # how clearly the case's best requirement beats its second best
    "tfidf",
    "tfidf_inv_rank_case",
    "tfidf_gap_case",
    "title_recall",  # share of requirement title words found in the case
    "desc_recall",
    "case_title_recall",  # share of case title words found in the requirement
    "component_in_section",
    "component_in_case",
    "n_requirements_log",
]
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURES)}

STOP = set(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "from",
        "at",
        "as",
        "is",
        "are",
        "be",
        "been",
        "was",
        "were",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "can",
        "cannot",
        "not",
        "no",
        "into",
        "than",
        "then",
        "after",
        "before",
        "when",
        "while",
        "all",
        "any",
        "each",
        "per",
        "has",
        "have",
        "had",
        "do",
        "does",
        "user",
        "users",
        "their",
        "they",
        "them",
        "his",
        "her",
        "our",
        "your",
        "you",
        "we",
        "i",
        "me",
        "my",
        "shown",
        "displayed",
        "shows",
        "appears",
        "see",
        "sees",
        "page",
        "click",
        "open",
        "enter",
        "is",
    ]
)


def stem(word: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


def req_text(r: Requirement) -> str:
    return f"{r.title}. {r.description}".strip(" .")


def case_text(c: TestCase) -> str:
    parts = [c.title, c.section, c.preconditions]
    for s in c.steps:
        parts += [s.action, s.expected]
    return ". ".join(p for p in parts if p)


def _zscore(m: np.ndarray, axis: int) -> np.ndarray:
    mu = m.mean(axis=axis, keepdims=True)
    sd = m.std(axis=axis, keepdims=True)
    return (m - mu) / np.where(sd > 1e-6, sd, 1.0)


def _inv_rank(m: np.ndarray) -> np.ndarray:
    """Per column (case): 1 for the best requirement, 1/2 for the second, ..."""
    ranks = (-m).argsort(axis=0).argsort(axis=0)
    return 1.0 / (1.0 + ranks)


def _tfidf(req_docs: list[list[str]], case_docs: list[list[str]]) -> np.ndarray:
    docs = req_docs + case_docs
    df = Counter(t for d in docs for t in set(d))
    n = len(docs)
    vocab = {t: i for i, t in enumerate(sorted(df))}
    idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in sorted(df)], dtype=np.float32)

    def vec(d: list[str]) -> np.ndarray:
        v = np.zeros(len(vocab), dtype=np.float32)
        for t, k in Counter(d).items():
            v[vocab[t]] = (1 + math.log(k)) * idf[vocab[t]]
        return v / (np.linalg.norm(v) or 1.0)

    if not vocab:
        return np.zeros((len(req_docs), len(case_docs)), dtype=np.float32)
    rv = np.stack([vec(d) for d in req_docs])
    cv = np.stack([vec(d) for d in case_docs])
    return rv @ cv.T


def _recall(part: Sequence[str], whole: set[str]) -> float:
    s = set(part)
    return len(s & whole) / len(s) if s else 0.0


def embed_texts(
    embedder: Embedder, requirements: list[Requirement], cases: list[TestCase]
) -> tuple[np.ndarray, ...]:
    groups = [
        [req_text(r) for r in requirements],
        [r.title for r in requirements],
        [case_text(c) for c in cases],
        [c.title for c in cases],
    ]
    vecs = embedder.embed([t for g in groups for t in g])  # one call: one vector space
    bounds = np.cumsum([0] + [len(g) for g in groups])
    return tuple(vecs[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True))


def featurize(
    requirements: list[Requirement], cases: list[TestCase], embedder: Embedder
) -> np.ndarray:
    """Return an array of shape (n_requirements, n_cases, n_features)."""
    nr, nc = len(requirements), len(cases)
    x = np.zeros((nr, nc, len(FEATURES)), dtype=np.float32)
    if not nr or not nc:
        return x
    r_full, r_title, c_full, c_title = embed_texts(embedder, requirements, cases)
    cos = r_full @ c_full.T
    f = FEATURE_INDEX
    x[..., f["cos_full"]] = cos
    x[..., f["cos_title"]] = r_title @ c_title.T
    x[..., f["cos_inv_rank_case"]] = _inv_rank(cos)
    x[..., f["cos_gap_case"]] = cos.max(axis=0, keepdims=True) - cos
    x[..., f["cos_z_case"]] = _zscore(cos, 0)
    x[..., f["cos_z_req"]] = _zscore(cos, 1)
    top2 = -np.sort(-cos, axis=0)[:2] if nr > 1 else np.vstack([cos, cos])
    x[..., f["case_top_margin"]] = (top2[0] - top2[1])[None, :]

    r_tok = [tokens(req_text(r)) for r in requirements]
    r_title_tok = [tokens(r.title) for r in requirements]
    r_desc_tok = [tokens(r.description) for r in requirements]
    c_tok = [tokens(case_text(c)) for c in cases]
    c_title_tok = [tokens(c.title) for c in cases]
    tf = _tfidf(r_tok, c_tok)
    x[..., f["tfidf"]] = tf
    x[..., f["tfidf_inv_rank_case"]] = _inv_rank(tf)
    x[..., f["tfidf_gap_case"]] = tf.max(axis=0, keepdims=True) - tf

    c_sets = [set(t) for t in c_tok]
    section_sets = [set(tokens(c.section)) for c in cases]
    title_sets = [set(t) for t in c_title_tok]
    for i, r in enumerate(requirements):
        r_set = set(r_tok[i])
        comp = tokens(r.component)
        for j in range(nc):
            x[i, j, f["title_recall"]] = _recall(r_title_tok[i], c_sets[j])
            x[i, j, f["desc_recall"]] = _recall(r_desc_tok[i], c_sets[j])
            x[i, j, f["case_title_recall"]] = _recall(c_title_tok[j], r_set)
            x[i, j, f["component_in_section"]] = _recall(comp, section_sets[j])
            x[i, j, f["component_in_case"]] = _recall(comp, c_sets[j] | title_sets[j])
    x[..., f["n_requirements_log"]] = math.log(nr)
    return x
