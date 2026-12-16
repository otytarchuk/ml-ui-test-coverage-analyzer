"""Element grounding: which DOM element does "the Login button" refer to?

Baseline = pre-trained sentence embeddings (bge-small, ONNX via fastembed) + cosine
similarity, after simple role/context filters. Every decision logs its ranked candidates
so a learning-to-rank model can be trained on them later.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from pydantic import BaseModel

from tca.executor.dom import CHECK_ROLES, CLICK_ROLES, FILL_ROLES, SELECT_ROLES, Candidate
from tca.executor.parsing import ActionType


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalised embeddings, one row per text."""
        ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.name = model_name
        self._model = None
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(self.name)
            for text, vec in zip(missing, self._model.embed(missing), strict=True):
                v = np.asarray(vec, dtype=np.float32)
                self._cache[text] = v / (np.linalg.norm(v) or 1.0)
        return np.stack([self._cache[t] for t in texts])


class Scored(BaseModel):
    tca_id: str
    description: str
    score: float
    selector: str = ""
    # Bounding box in page pixels at decision time, for drawing on the step screenshot.
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0

    @classmethod
    def of(cls, cand: Candidate, score: float) -> "Scored":
        return cls(
            tca_id=cand.tca_id,
            description=cand.describe(),
            score=round(float(score), 4),
            selector=cand.stable_selector(),
            x=cand.x,
            y=cand.y,
            w=cand.w,
            h=cand.h,
        )


class GroundingResult(BaseModel):
    candidate: Candidate | None
    confidence: float
    margin: float = 1.0  # top-1 minus top-2 score; ~0 means the choice is ambiguous
    ranked: list[Scored]  # top-k, for review UI and future ranker training
    query: str
    grounder: str


ROLE_FILTER: dict[ActionType | str, set[str]] = {
    ActionType.CLICK: CLICK_ROLES,
    ActionType.FILL: FILL_ROLES,
    ActionType.SELECT: SELECT_ROLES,
    ActionType.CHECK: CHECK_ROLES,
    ActionType.UNCHECK: CHECK_ROLES,
}


def filter_pool(
    kind: ActionType | str, candidates: list[Candidate], context: str, value: str
) -> list[Candidate]:
    """Hard filters shared by all grounders: role fits the action, context, select option."""
    roles = ROLE_FILTER.get(kind)
    pool = [c for c in candidates if roles is None or c.role in roles]
    if context:
        ctx = context.lower()
        in_ctx = [c for c in pool if ctx in c.context.lower() or ctx in c.name.lower()]
        pool = in_ctx or pool
    if value and kind in (ActionType.FILL, ActionType.SELECT):
        v = value.lower()
        with_option = [c for c in pool if any(v in o.lower() for o in c.options)]
        pool = with_option or pool
    return pool


class Grounder(Protocol):
    name: str
    threshold: float  # default operating point: act only at or above this confidence
    margin: float  # ... and with at least this gap to the runner-up

    def ground(
        self,
        kind: ActionType | str,
        target: str,
        candidates: list[Candidate],
        context: str = "",
        value: str = "",
    ) -> "GroundingResult": ...


class EmbeddingGrounder:
    threshold = 0.6
    margin = 0.02

    def __init__(self, embedder: Embedder, top_k: int = 5) -> None:
        self.embedder = embedder
        self.top_k = top_k
        self.name = f"embedding-cosine:{embedder.name}"

    def cosines(self, query: str, pool: list[Candidate]) -> np.ndarray:
        vectors = self.embedder.embed([query, *(c.describe() for c in pool)])
        return vectors[1:] @ vectors[0]

    def ground(
        self,
        kind: ActionType | str,
        target: str,
        candidates: list[Candidate],
        context: str = "",
        value: str = "",
    ) -> GroundingResult:
        query = f"{target} {context}".strip()
        pool = filter_pool(kind, candidates, context, value)
        if not pool or not query:
            return GroundingResult(
                candidate=None, confidence=0.0, ranked=[], query=query, grounder=self.name
            )
        scores = self.cosines(query, pool)
        order = np.argsort(-scores, kind="stable")
        ranked = [Scored.of(pool[i], scores[i]) for i in order[: self.top_k]]
        best = pool[int(order[0])]
        margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 1.0
        return GroundingResult(
            candidate=best,
            confidence=round(float(scores[order[0]]), 4),
            margin=round(margin, 4),
            ranked=ranked,
            query=query,
            grounder=self.name,
        )
