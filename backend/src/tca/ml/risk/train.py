"""Train the priority and severity models on generated suites, split by domain.

Same split as the trace linker: five domains to train, `chat` to pick the number of trees
and the suspicious-priority threshold, `clinic` + `fitness` held out for the test numbers.
The models learn the *true* priorities; the TMS values they see in the context features
are the messy ones (missing, a few wrong).
"""

import json
import time
from pathlib import Path

import numpy as np

from tca.executor.grounding import Embedder
from tca.ml.risk.features import FEATURES, N_TEXT, risk_text
from tca.ml.risk.model import META_FILE, PRIORITIES, PRIORITY_FILE, SEVERITIES, SEVERITY_FILE
from tca.ml.risk.synth import RiskProject
from tca.ml.trace.train import TEST_DOMAINS, VAL_DOMAINS

PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 30,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 4,
    "seed": 0,
}


def split_by_domain(
    projects: list[RiskProject],
) -> tuple[list[RiskProject], list[RiskProject], list[RiskProject]]:
    return (
        [p for p in projects if p.domain not in VAL_DOMAINS + TEST_DOMAINS],
        [p for p in projects if p.domain in VAL_DOMAINS],
        [p for p in projects if p.domain in TEST_DOMAINS],
    )


def fit_pca(vectors: np.ndarray, k: int = N_TEXT) -> tuple[np.ndarray, np.ndarray]:
    mean = vectors.mean(axis=0)
    _, _, vt = np.linalg.svd(vectors - mean, full_matrices=False)
    return mean, vt[:k]


def _xy(projects: list[RiskProject], embedder: Embedder, mean, comps):
    from tca.ml.risk.features import featurize

    xs, yp, ys = [], [], []
    for p in projects:
        x = featurize(p.requirements, p.cases, embedder, mean, comps)
        xs.append(x)
        yp += [PRIORITIES.index(p.true_priority[c.external_id]) for c in p.cases]
        ys += [SEVERITIES.index(p.true_severity[c.external_id]) for c in p.cases]
    return np.concatenate(xs), np.array(yp), np.array(ys)


def best_flag_threshold(model, projects: list[RiskProject]) -> tuple[float, float]:
    """Threshold on P(TMS priority) with the best F1 for finding planted wrong priorities."""
    rows = []  # (p of the TMS value, is argmax different, planted)
    for p in projects:
        pp, _ = model.probabilities(p.requirements, p.cases)
        for i, c in enumerate(p.cases):
            if c.priority is None:
                continue
            k = PRIORITIES.index(c.priority)
            rows.append((pp[i, k], int(pp[i].argmax()) != k, c.external_id in p.corrupted))
    best, best_f1 = 0.1, -1.0
    for t in np.linspace(0.01, 0.6, 60):
        tp = sum(1 for q, diff, y in rows if diff and q < t and y)
        fp = sum(1 for q, diff, y in rows if diff and q < t and not y)
        fn = sum(1 for _, _, y in rows if y) - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1:
            best, best_f1 = float(t), f1
    return best, best_f1


def train(projects: list[RiskProject], out: Path, embedder: Embedder) -> dict:
    import lightgbm as lgb

    from tca.ml.risk.model import RiskModel

    start = time.monotonic()
    tr, va, _ = split_by_domain(projects)
    texts = sorted({risk_text(c) for p in projects for c in p.cases})
    embedder.embed(texts)  # one batch; the embedder caches every text
    train_texts = sorted({risk_text(c) for p in tr for c in p.cases})
    mean, comps = fit_pca(embedder.embed(train_texts))

    x, yp, ys = _xy(tr, embedder, mean, comps)
    vx, vyp, vys = _xy(va, embedder, mean, comps)
    boosters, rounds = {}, {}
    for name, n_class, y, vy in (
        ("priority", len(PRIORITIES), yp, vyp),
        ("severity", len(SEVERITIES), ys, vys),
    ):
        params = {**PARAMS, "objective": "multiclass", "num_class": n_class}
        dtrain = lgb.Dataset(x, y, feature_name=FEATURES, free_raw_data=False)
        dval = lgb.Dataset(vx, vy, reference=dtrain)
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=600,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        boosters[name], rounds[name] = booster, booster.best_iteration

    out.mkdir(parents=True, exist_ok=True)
    boosters["priority"].save_model(str(out / PRIORITY_FILE), num_iteration=rounds["priority"])
    boosters["severity"].save_model(str(out / SEVERITY_FILE), num_iteration=rounds["severity"])
    meta = {
        "features": FEATURES,
        "pca_mean": mean.tolist(),
        "pca_components": comps.tolist(),
        "suspicious_below": 0.1,
        "embedding_model": embedder.name,
        "trees": rounds,
        "train_projects": len(tr),
        "train_cases": int(len(yp)),
        "majority_priority": PRIORITIES[int(np.bincount(yp).argmax())].value,
        "val_domains": list(VAL_DOMAINS),
        "test_domains": list(TEST_DOMAINS),
    }
    (out / META_FILE).write_text(json.dumps(meta))
    model = RiskModel(embedder, out)
    t, f1 = best_flag_threshold(model, va)
    meta["suspicious_below"] = round(t, 3)
    meta["val_flag_f1"] = round(f1, 3)
    gain = boosters["priority"].feature_importance("gain")
    meta["top_features"] = [FEATURES[i] for i in np.argsort(-gain)[:10] if gain[i] > 0]
    meta["train_seconds"] = round(time.monotonic() - start, 1)
    (out / META_FILE).write_text(json.dumps(meta))
    return meta
