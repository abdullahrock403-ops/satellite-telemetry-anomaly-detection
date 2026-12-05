"""Step 3 - five kinds of anomaly detector, all with the same interface.

Every model is an sklearn Pipeline whose `score_samples(X)` returns an ANOMALY SCORE:
higher = more anomalous. Then step 4 can evaluate all of them with exactly the same code.

| model            | labels used in training          | features                         |
|------------------|----------------------------------|----------------------------------|
| Z-score          | none                             | scale-free (28)                  |
| IQR              | none                             | scale-free (28)                  |
| Isolation Forest | none                             | scale-free (28)                  |
| Autoencoder      | only to keep NORMAL segments     | scale-free (28)                  |
| Random Forest    | full labels                      | chosen set from step 2 (35)      |
| XGBoost          | full labels                      | chosen set from step 2 (35)      |

Why the unsupervised models get a "scale-free" set: raw-unit statistics (mean, min, max...)
differ by ~5 orders of magnitude between channels (1e-5 vs ~1). A distance- or
density-based model would then flag whole channels as "unusual" instead of unusual segments.
Supervised trees can learn per-channel thresholds, so they keep the raw statistics.
The amplitude information is not lost: the channel-relative ratios stay in both sets.

Leakage rules: everything with fitted state (channel references, scalers, models) is inside
the Pipeline, so it is fitted on training rows only - including inside every CV fold.
Hyperparameters are fixed, sensible defaults chosen before looking at any results (no tuning),
which keeps the comparison fair and the test split clean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from xgboost import XGBClassifier

from src.data import SEED
from src.features import FEATURE_GROUPS, OWN_FEATURES_NO_TIMING, ChannelAmplitude

RAW_UNIT = ["mean", "std", "min", "max", "range", "median", "iqr"]
SCALE_FREE = [f for f in OWN_FEATURES_NO_TIMING if f not in RAW_UNIT]   # 25 (+3 ratios = 28)
assert set(RAW_UNIT) <= set(FEATURE_GROUPS["stats_raw"])


class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        self.dropped_ = [c for c in self.columns if c in X]
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.columns if c in X])


# ---------------------------------------------------------------- unsupervised baselines
class ZScoreDetector(BaseEstimator):
    """Classic statistical baseline: how many 'spreads' is the most extreme feature from
    the typical value?  robust=False: (x - mean) / std.  robust=True: (x - median) / IQR,
    which is not pulled around by the anomalies that sit, unlabelled, in the training data.
    Score = max |z| over features. Fitted without labels."""

    def __init__(self, robust: bool = False):
        self.robust = robust

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        if self.robust:
            self.center_ = np.median(X, axis=0)
            q1, q3 = np.percentile(X, [25, 75], axis=0)
            spread = q3 - q1
        else:
            self.center_ = X.mean(axis=0)
            spread = X.std(axis=0)
        fallback = X.std(axis=0)                     # IQR is 0 for mostly-constant features
        spread = np.where(spread > 0, spread, fallback)
        self.spread_ = np.where(spread > 0, spread, 1.0)
        return self

    def score_samples(self, X):
        return np.abs((np.asarray(X, float) - self.center_) / self.spread_).max(axis=1)


class IForestDetector(BaseEstimator):
    """Isolation Forest: anomalies are easier to isolate with random splits.
    sklearn's score_samples is 'higher = more normal', so the sign is flipped here."""

    def __init__(self, n_estimators: int = 500, random_state: int = SEED):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y=None):
        self.model_ = IsolationForest(n_estimators=self.n_estimators,
                                      random_state=self.random_state, n_jobs=-1).fit(X)
        return self

    def score_samples(self, X):
        return -self.model_.score_samples(X)


# ---------------------------------------------------------------- autoencoder
class AutoencoderDetector(BaseEstimator):
    """Learns to compress and rebuild NORMAL segments only. Anomalies were never seen, so
    they are rebuilt badly: score = mean squared reconstruction error.

    Inputs go through a QuantileTransformer (fitted on the normal training rows) so heavy-
    tailed counts (jumps, peaks) do not dominate the error. 15% of the normal training rows
    are held out for early stopping. No test data is used."""

    def __init__(self, hidden=(16, 8), lr=1e-3, batch_size=64, max_epochs=500,
                 patience=25, val_frac=0.15, random_state: int = SEED):
        self.hidden = hidden
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_frac = val_frac
        self.random_state = random_state

    def _net(self, d):
        import torch.nn as nn
        dims = [d, *self.hidden]
        enc = [m for a, b in zip(dims[:-1], dims[1:]) for m in (nn.Linear(a, b), nn.ReLU())]
        rev = dims[::-1]
        dec = [m for a, b in zip(rev[:-1], rev[1:]) for m in (nn.Linear(a, b), nn.ReLU())]
        return nn.Sequential(*enc, *dec[:-1])          # linear output layer

    def fit(self, X, y=None):
        import torch
        X = np.asarray(X, float)
        if y is not None:
            X = X[np.asarray(y) == 0]                   # normal segments only
        rng = np.random.default_rng(self.random_state)
        torch.manual_seed(self.random_state)
        self.qt_ = QuantileTransformer(n_quantiles=min(1000, len(X)),
                                       output_distribution="normal",
                                       random_state=self.random_state).fit(X)
        Z = torch.tensor(self.qt_.transform(X), dtype=torch.float32)
        idx = rng.permutation(len(Z))
        n_val = max(1, int(self.val_frac * len(Z)))
        val, tr = Z[idx[:n_val]], Z[idx[n_val:]]

        self.net_ = self._net(Z.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        best, best_state, wait, self.history_ = np.inf, None, 0, []
        for epoch in range(self.max_epochs):
            self.net_.train()
            for b in torch.randperm(len(tr)).split(self.batch_size):
                opt.zero_grad()
                loss = loss_fn(self.net_(tr[b]), tr[b])
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                v = loss_fn(self.net_(val), val).item()
            self.history_.append(v)
            if v < best - 1e-5:
                best, wait = v, 0
                best_state = {k: t.clone() for k, t in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.n_epochs_ = epoch + 1
        return self

    def score_samples(self, X):
        import torch
        Z = torch.tensor(self.qt_.transform(np.asarray(X, float)), dtype=torch.float32)
        self.net_.eval()
        with torch.no_grad():
            return ((self.net_(Z) - Z) ** 2).mean(dim=1).numpy()


# ---------------------------------------------------------------- supervised
class ProbaScorer(BaseEstimator):
    """Wraps a classifier so score_samples = predicted probability of 'anomaly'."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        from sklearn.base import clone
        self.model_ = clone(self.estimator).fit(X, y)
        self.feature_names_in_ = np.asarray(X.columns) if hasattr(X, "columns") else None
        return self

    def score_samples(self, X):
        return self.model_.predict_proba(X)[:, 1]


def _rf():
    return RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED)


def _xgb():
    return XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1,
                         random_state=SEED)


MODEL_INFO = {  # name -> (labels used, uses scale-free inputs)
    "Z-score": ("none", True),
    "IQR (robust z-score)": ("none", True),
    "Isolation Forest": ("none", True),
    "Autoencoder": ("normal only", True),
    "Random Forest": ("full", False),
    "XGBoost": ("full", False),
}


def make_model(name: str, scale_free: bool | None = None) -> Pipeline:
    """Fresh, unfitted pipeline. Input: DataFrame with model_input_columns() + 'channel'."""
    labels, default_sf = MODEL_INFO[name]
    scale_free = default_sf if scale_free is None else scale_free
    detector = {
        "Z-score": lambda: ZScoreDetector(robust=False),
        "IQR (robust z-score)": lambda: ZScoreDetector(robust=True),
        "Isolation Forest": IForestDetector,
        "Autoencoder": AutoencoderDetector,
        "Random Forest": lambda: ProbaScorer(_rf()),
        "XGBoost": lambda: ProbaScorer(_xgb()),
    }[name]()
    steps = [("channel", ChannelAmplitude(keep_raw=True))]
    if scale_free:
        steps.append(("scale_free", DropColumns(RAW_UNIT)))
    steps.append(("model", detector))
    return Pipeline(steps)


def model_input_columns() -> list[str]:
    return OWN_FEATURES_NO_TIMING + ["channel"]


def uses_labels(name: str) -> str:
    return MODEL_INFO[name][0]
