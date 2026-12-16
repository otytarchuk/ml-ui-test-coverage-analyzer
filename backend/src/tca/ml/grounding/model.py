"""Runtime ranker grounder: embeddings + features -> LightGBM scores -> calibrated top-1."""

import json
from pathlib import Path

import numpy as np

from tca.executor.dom import Candidate
from tca.executor.grounding import Embedder, EmbeddingGrounder, GroundingResult, Scored, filter_pool
from tca.executor.parsing import ActionType
from tca.ml.grounding.features import FEATURES, featurize
from tca.ml.grounding.train import CALIBRATION_FILE, MODEL_FILE, softmax


class RankerGrounder:
    """Same interface as EmbeddingGrounder.

    `confidence` is the calibrated probability that the top-ranked element is the right
    one; `margin` is the gap between the top two softmax probabilities, so four identical
    buttons share the probability and land in review instead of being guessed.
    """

    # Operating point on calibrated probabilities (see `tca eval-grounder`).
    threshold = 0.7
    margin = 0.2

    def __init__(self, embedder: Embedder, model_dir: Path, top_k: int = 5) -> None:
        import lightgbm as lgb

        self.scorer = EmbeddingGrounder(embedder, top_k)
        self.top_k = top_k
        self.booster = lgb.Booster(model_file=str(model_dir / MODEL_FILE))
        if self.booster.num_feature() != len(FEATURES):
            raise ValueError(
                f"ranker in {model_dir} expects {self.booster.num_feature()} features, "
                f"code has {len(FEATURES)}: retrain with `tca train-ranker`"
            )
        cal = json.loads((model_dir / CALIBRATION_FILE).read_text())
        self._cal_x = np.asarray(cal["x"], dtype=np.float64)
        self._cal_y = np.asarray(cal["y"], dtype=np.float64)
        self.name = f"lgbm-lambdarank+{self.scorer.name}"

    def calibrate(self, p: float) -> float:
        return float(np.interp(p, self._cal_x, self._cal_y))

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
        cos = self.scorer.cosines(query, pool)
        x = featurize(kind, target, context, value, pool, cos)
        probs = softmax(
            self.booster.predict(x, num_threads=1)
        )  # tiny batches: threads only add overhead
        order = np.argsort(-probs, kind="stable")
        p1 = float(probs[order[0]])
        p2 = float(probs[order[1]]) if len(order) > 1 else 0.0
        return GroundingResult(
            candidate=pool[int(order[0])],
            confidence=round(self.calibrate(p1), 4),
            margin=round(p1 - p2, 4),
            ranked=[Scored.of(pool[i], probs[i]) for i in order[: self.top_k]],
            query=query,
            grounder=self.name,
        )
