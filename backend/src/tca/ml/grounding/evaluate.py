"""Compare grounders on decisions with a known right element."""

from collections.abc import Iterable

from pydantic import BaseModel

from tca.executor.dom import Candidate
from tca.executor.grounding import Grounder


class GrounderScore(BaseModel):
    grounder: str
    n: int
    top1: float  # right element ranked first
    acted_right: float  # confident enough to act, and right
    acted_wrong: float  # confident enough to act, and wrong: a silent mistake
    abstained: float  # sent to review
    errors: list[dict] = []


def score(
    grounder: Grounder, rows: Iterable[dict], threshold: float, margin: float
) -> GrounderScore:
    n = top1 = right = wrong = abstain = 0
    errors = []
    for row in rows:
        cands = [Candidate.model_validate(c) for c in row["candidates"]]
        g = grounder.ground(
            row["kind"], row["target"], cands, row.get("context", ""), row.get("value", "")
        )
        n += 1
        ok = g.candidate is not None and g.candidate.tca_id == row["gold"]
        top1 += ok
        acts = g.candidate is not None and g.confidence >= threshold and g.margin >= margin
        if not acts:
            abstain += 1
        elif ok:
            right += 1
        else:
            wrong += 1
        if not ok or not acts:
            gold = next((c for c in cands if c.tca_id == row["gold"]), None)
            errors.append(
                {
                    "id": row.get("id", row.get("page")),
                    "query": f"{row['kind']} {row['target']!r} {row.get('context', '')!r}",
                    "gold": gold.describe() if gold else "?",
                    "got": g.candidate.describe() if g.candidate else None,
                    "confidence": g.confidence,
                    "margin": g.margin,
                    "acted": acts,
                }
            )
    d = max(n, 1)
    return GrounderScore(
        grounder=grounder.name,
        n=n,
        top1=top1 / d,
        acted_right=right / d,
        acted_wrong=wrong / d,
        abstained=abstain / d,
        errors=errors,
    )
