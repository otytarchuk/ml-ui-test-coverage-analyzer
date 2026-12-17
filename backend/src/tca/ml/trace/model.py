"""Trace linkers: score every (requirement, test case) pair of a project.

* `CosineLinker` - baseline: embedding cosine of the two texts, one global threshold.
* `LogisticLinker` - ours: logistic regression over the pair features in `features.py`,
  trained on generated projects. Small enough to ship as a JSON file of weights, and
  each weight can be read ("same component in the section" counts this much).
"""

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from tca.domain import Requirement, TestCase
from tca.executor.grounding import Embedder
from tca.ml.trace.features import FEATURE_INDEX, FEATURES, featurize

MODEL_FILE = "linker.json"


class Linker(Protocol):
    name: str
    threshold: float  # a case's best requirement is linked at or above this score
    extra_threshold: float  # any other requirement of the case needs this much

    def score(self, requirements: list[Requirement], cases: list[TestCase]) -> np.ndarray:
        """(n_requirements, n_cases) scores."""
        ...


def decide(scores: np.ndarray, threshold: float, extra_threshold: float) -> np.ndarray:
    """Which pairs are links. A test case usually checks one requirement, so its best match
    needs `threshold` and every further one the stricter `extra_threshold`."""
    if scores.size == 0:
        return np.zeros(scores.shape, dtype=bool)
    best = scores == scores.max(axis=0, keepdims=True)
    return (best & (scores >= threshold)) | (scores >= extra_threshold)


class CosineLinker:
    def __init__(
        self, embedder: Embedder, threshold: float = 0.63, extra_threshold: float = 0.71
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.extra_threshold = extra_threshold
        self.name = f"embedding-cosine:{embedder.name}"

    def score(self, requirements: list[Requirement], cases: list[TestCase]) -> np.ndarray:
        x = featurize(requirements, cases, self.embedder)
        return x[..., FEATURE_INDEX["cos_full"]]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class LogisticLinker:
    def __init__(self, embedder: Embedder, model_dir: Path) -> None:
        meta = json.loads((model_dir / MODEL_FILE).read_text())
        if meta["features"] != FEATURES:
            raise ValueError("linker was trained with different features; retrain it")
        self.embedder = embedder
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.scale = np.array(meta["scale"], dtype=np.float32)
        self.coef = np.array(meta["coef"], dtype=np.float32)
        self.intercept = float(meta["intercept"])
        self.threshold = float(meta["threshold"])
        self.extra_threshold = float(meta["extra_threshold"])
        self.name = f"logistic+embedding-cosine:{embedder.name}"

    def score(self, requirements: list[Requirement], cases: list[TestCase]) -> np.ndarray:
        x = featurize(requirements, cases, self.embedder)
        return sigmoid(((x - self.mean) / self.scale) @ self.coef + self.intercept)
