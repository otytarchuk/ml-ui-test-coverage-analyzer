"""Element grounding: which DOM element does "the Login button" refer to?

M1 baseline = pre-trained sentence embeddings (bge-small, ONNX via fastembed) + cosine
similarity, after simple role/context filters. Every decision logs its ranked candidates
so the M3 learning-to-rank model has training data from day one.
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


class EmbeddingGrounder:
    def __init__(self, embedder: Embedder, top_k: int = 5) -> None:
        self.embedder = embedder
        self.top_k = top_k
        self.name = f"embedding-cosine:{embedder.name}"

    def _filter(
        self, kind: ActionType | str, candidates: list[Candidate], context: str, value: str
    ) -> list[Candidate]:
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

    def ground(
        self,
        kind: ActionType | str,
        target: str,
        candidates: list[Candidate],
        context: str = "",
        value: str = "",
    ) -> GroundingResult:
        query = f"{target} {context}".strip()
        pool = self._filter(kind, candidates, context, value)
        if not pool or not query:
            return GroundingResult(
                candidate=None, confidence=0.0, ranked=[], query=query, grounder=self.name
            )
        descriptions = [c.describe() for c in pool]
        vectors = self.embedder.embed([query, *descriptions])
        scores = vectors[1:] @ vectors[0]
        order = np.argsort(-scores)
        ranked = [
            Scored(
                tca_id=pool[i].tca_id, description=descriptions[i], score=round(float(scores[i]), 4)
            )
            for i in order[: self.top_k]
        ]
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
