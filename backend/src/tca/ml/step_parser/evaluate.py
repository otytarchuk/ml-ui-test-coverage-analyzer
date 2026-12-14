"""Score a step parser against a gold JSONL set (see eval/)."""

import json
import re
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from tca.executor.parsing import StepParser, content_tokens

_GENERIC = re.compile(
    r"\b(?:field|input|box|textbox|text box|checkbox|dropdown|drop-down|list|button|link|option|tab|filter|menu|selector|the|a|an)s?\b"
)


def norm_target(text: str) -> str:
    text = text.lower().strip().strip("'\"")
    text = _GENERIC.sub(" ", text)
    return " ".join(re.findall(r"[a-z0-9$€+.@_-]+", text))


def norm_value(text: str) -> str:
    return text.strip().strip("'\"").strip().lower()


def action_key(a: dict) -> tuple:
    if a["type"] == "navigate":  # only the destination matters
        return (a["type"], "", "", a.get("url", ""))
    # Target and context together identify the element ("Remove" + "Coffee Mug" picks the
    # same button as "Remove Coffee Mug"), so they are compared as one bag of words.
    element = " ".join(sorted(norm_target(f"{a.get('target', '')} {a.get('context', '')}").split()))
    return (a["type"], element, norm_value(a.get("value", "")), a.get("url", ""))


def assertion_key(a: dict) -> tuple:
    return (
        a["type"],
        frozenset(content_tokens(a.get("text", ""))),
        norm_target(a.get("target", "")),
        norm_value(a.get("value", "")),
    )


class ParserScore(BaseModel):
    parser: str
    rows: int
    action_rows: int
    expected_rows: int
    exact_match: float  # whole step parsed exactly right
    action_exact: float
    expected_exact: float
    action_f1: float  # micro F1 over (type, target, value, context, url) tuples
    type_accuracy: float  # sequence of action types right
    errors: list[dict]


def _f1(gold: Counter, pred: Counter) -> tuple[int, int, int]:
    tp = sum((gold & pred).values())
    return tp, sum(pred.values()), sum(gold.values())


def score(parser: StepParser, gold_path: Path) -> ParserScore:
    rows = [json.loads(line) for line in gold_path.read_text().splitlines() if line.strip()]
    exact = {"action": [0, 0], "expected": [0, 0]}
    tp = n_pred = n_gold = 0
    type_ok = 0
    errors = []
    for row in rows:
        if row["kind"] == "action":
            parsed = parser.parse(row["text"])
            pred = [action_key(a.model_dump(mode="json")) for a in parsed.actions]
            gold = [action_key(a) for a in row["actions"]]
            t, p, g = _f1(Counter(gold), Counter(pred))
            tp, n_pred, n_gold = tp + t, n_pred + p, n_gold + g
            type_ok += [k[0] for k in pred] == [k[0] for k in gold]
        else:
            parsed = parser.parse("Look at the page", row["text"])
            pred = [assertion_key(a.model_dump(mode="json")) for a in parsed.assertions]
            gold = [assertion_key(a) for a in row["assertions"]]
        ok = Counter(pred) == Counter(gold)
        exact[row["kind"]][0] += ok
        exact[row["kind"]][1] += 1
        if not ok:
            errors.append(
                {
                    "id": row["id"],
                    "text": row["text"],
                    "gold": [list(map(str, k)) for k in gold],
                    "pred": [list(map(str, k)) for k in pred],
                }
            )

    def rate(a: int, b: int) -> float:
        return round(a / b, 4) if b else 0.0

    precision, recall = rate(tp, n_pred), rate(tp, n_gold)
    return ParserScore(
        parser=parser.name,
        rows=len(rows),
        action_rows=exact["action"][1],
        expected_rows=exact["expected"][1],
        exact_match=rate(exact["action"][0] + exact["expected"][0], len(rows)),
        action_exact=rate(*exact["action"]),
        expected_exact=rate(*exact["expected"]),
        action_f1=round(2 * precision * recall / (precision + recall), 4)
        if precision + recall
        else 0.0,
        type_accuracy=rate(type_ok, exact["action"][1]),
        errors=errors,
    )
