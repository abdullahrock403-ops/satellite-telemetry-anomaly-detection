"""Reproduce every result in this repository from scratch, in order.

    python -m src.pipeline          (about 15 minutes on a laptop CPU)

1. download + verify the data (Zenodo, md5)    -> data/raw/
2. exploration                                 -> reports/eda_summary.json, figures 01-04
3. feature comparison (CV on train only)       -> reports/feature_comparison.json, 05-06
4. model training + CV comparison              -> models/, reports/model_cv.json, 07
5. the single test-set evaluation              -> reports/test_metrics.json, 08-12
6. explainability                              -> reports/explainability.json, 13-16
7. robustness: chronological split             -> reports/chronological_split.json, 17
8. frozen data for the dashboard               -> app/data/
All randomness is seeded (2137), so the numbers come out identical.
"""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")

from src import app_data, chrono, data, eda, evaluate, explain, feature_eval, train  # noqa: E402

STEPS = [("download data", data.download), ("exploration", eda.run),
         ("feature comparison", feature_eval.run), ("train models", train.run),
         ("test evaluation", lambda: evaluate.run()), ("explainability", explain.run),
         ("chronological split", chrono.run),
         ("dashboard data", app_data.build)]

if __name__ == "__main__":
    for name, fn in STEPS:
        t0 = time.perf_counter()
        fn()
        matplotlib.pyplot.close("all")
        print(f"[done] {name:20s} {time.perf_counter() - t0:6.0f}s", flush=True)
