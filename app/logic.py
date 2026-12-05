"""Pure functions used by the dashboard (kept apart so they can be unit-tested)."""
from __future__ import annotations

import numpy as np


def confusion(y, s, t) -> dict:
    """Counts and rates when segments with score >= t raise an alarm."""
    y, s = np.asarray(y), np.asarray(s)
    pred = s >= t
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1)


def status(train: int, anomaly: int, score: float, t: float) -> str:
    if train == 1:
        return "train (not scored)"
    flagged = score >= t
    if anomaly == 1:
        return "caught anomaly" if flagged else "missed anomaly"
    return "false alarm" if flagged else "normal"
