"""Features for ranking candidate elements against a step's target phrase.

One row per (query, candidate) pair. The embedding similarity carries most of the meaning;
the rest are cheap signals it misses: shared words, what kind of element the step asks for
("icon", "link", "field"), whether a name is repeated many times on the page, where the
element sits, and the element's own identifiers.
"""

import re
from difflib import SequenceMatcher

import numpy as np

from tca.executor.dom import Candidate, _humanize
from tca.executor.parsing import ActionType, content_tokens

KINDS = ["click", "fill", "select", "check", "uncheck", "assert"]
ROLE_GROUPS = {
    "button": {"button", "menuitem", "tab", "switch", "option"},
    "link": {"link"},
    "field": {"textbox", "searchbox", "spinbutton"},
    "combo": {"combobox", "listbox"},
    "toggle": {"checkbox", "radio"},
    "text": {"text", "heading"},
}
QUERY_ROLE_WORDS = {
    "button": {"button", "btn"},
    "link": {"link", "tab", "menu"},
    "field": {"field", "input", "box", "textbox", "textarea"},
    "combo": {"dropdown", "select", "list", "picker"},
    "toggle": {"checkbox", "radio", "toggle", "switch", "option"},
    "icon": {"icon", "symbol", "logo"},
}
HEADER_WORDS = ("header", "nav", "toolbar")

FEATURES = [
    "cos", "cos_rank", "cos_gap", "cos_z", "cos_second_gap",
    "tok_recall", "tok_precision", "tok_jaccard", "fuzzy_name", "exact_name",
    "ident_recall", "fuzzy_ident", "label_recall", "ctx_recall", "context_given_match",
    "first_token_match",
    *[f"kind_{k}" for k in KINDS],
    *[f"role_{g}" for g in ROLE_GROUPS],
    "qword_present", "qword_role_match", "q_icon", "icon_only", "q_icon_x_icon_only",
    "dup_count", "dup_log", "name_len", "query_len", "has_testid", "has_id",
    "y_rel", "x_rel", "area_log", "in_header", "pool_size_log", "value_in_options",
]  # fmt: skip
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURES)}

_LETTER = re.compile(r"[a-zA-Z]")


def _tokens(text: str) -> set[str]:
    return set(content_tokens(text))


def _role_group(role: str) -> str:
    return next((g for g, roles in ROLE_GROUPS.items() if role in roles), "text")


def _fuzzy(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _recall(q: set[str], other: set[str]) -> float:
    return len(q & other) / len(q) if q else 0.0


def is_icon_only(c: Candidate) -> bool:
    """Accessible name comes from aria-label/title; visible text has no letters."""
    return bool(c.aria_label or c.title) and not _LETTER.search(c.text)


def featurize(
    kind: ActionType | str,
    target: str,
    context: str,
    value: str,
    pool: list[Candidate],
    cos: np.ndarray,
) -> np.ndarray:
    """Feature matrix, one row per candidate in `pool` (same order)."""
    n = len(pool)
    x = np.zeros((n, len(FEATURES)), dtype=np.float32)
    if n == 0:
        return x
    kind = str(kind)
    q = _tokens(target)
    q_words = set(re.findall(r"[a-z]+", target.lower()))
    q_groups = {g for g, words in QUERY_ROLE_WORDS.items() if q_words & words}
    first = content_tokens(target)[:1]
    ctx_tokens = _tokens(context)

    order = np.argsort(-cos, kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    best = float(cos[order[0]])
    second = float(cos[order[1]]) if n > 1 else best
    std = float(cos.std()) or 1.0
    mean = float(cos.mean())

    names = [c.name.lower() for c in pool]
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1

    f = FEATURE_INDEX
    for i, c in enumerate(pool):
        row = x[i]
        name_t = _tokens(c.name)
        idents = " ".join(_humanize(s) for s in (c.testid, c.elem_id, c.name_attr) if s)
        ident_t = _tokens(idents)
        group = _role_group(c.role)

        row[f["cos"]] = cos[i]
        row[f["cos_rank"]] = rank[i]
        row[f["cos_gap"]] = best - cos[i]
        row[f["cos_z"]] = (cos[i] - mean) / std
        row[f["cos_second_gap"]] = cos[i] - second if rank[i] == 0 else cos[i] - best
        row[f["tok_recall"]] = _recall(q, name_t)
        row[f["tok_precision"]] = _recall(name_t, q)
        row[f["tok_jaccard"]] = len(q & name_t) / len(q | name_t) if q | name_t else 0.0
        row[f["fuzzy_name"]] = _fuzzy(target, c.name)
        row[f["exact_name"]] = float(target.strip().lower() == names[i])
        row[f["ident_recall"]] = _recall(q, ident_t)
        row[f["fuzzy_ident"]] = _fuzzy(target, idents)
        row[f["label_recall"]] = _recall(q, _tokens(f"{c.label} {c.placeholder} {c.title}"))
        row[f["ctx_recall"]] = _recall(q | ctx_tokens, _tokens(c.context))
        row[f["context_given_match"]] = float(
            bool(context) and context.lower() in f"{c.context} {c.name}".lower()
        )
        row[f["first_token_match"]] = float(bool(first) and first[0] in name_t)
        if kind in KINDS:
            row[f[f"kind_{kind}"]] = 1.0
        row[f[f"role_{group}"]] = 1.0
        role_words = q_groups - {"icon"}
        row[f["qword_present"]] = float(bool(role_words))
        row[f["qword_role_match"]] = float(group in role_words)
        icon_only = is_icon_only(c)
        row[f["q_icon"]] = float("icon" in q_groups)
        row[f["icon_only"]] = float(icon_only)
        row[f["q_icon_x_icon_only"]] = float("icon" in q_groups and icon_only)
        row[f["dup_count"]] = counts[names[i]]
        row[f["dup_log"]] = np.log1p(counts[names[i]] - 1)
        row[f["name_len"]] = len(name_t)
        row[f["query_len"]] = len(q)
        row[f["has_testid"]] = float(bool(c.testid))
        row[f["has_id"]] = float(bool(c.elem_id))
        row[f["y_rel"]] = min(c.y / 800.0, 4.0)
        row[f["x_rel"]] = min(c.x / 1280.0, 1.0)
        row[f["area_log"]] = np.log1p(max(c.w, 0) * max(c.h, 0))
        row[f["in_header"]] = float(any(w in c.context.lower() for w in HEADER_WORDS))
        row[f["pool_size_log"]] = np.log1p(n)
        row[f["value_in_options"]] = float(
            bool(value) and any(value.lower() in o.lower() for o in c.options)
        )
    return x
