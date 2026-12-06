"""Step 6 - freeze everything the dashboard needs into app/data/.

The dashboard only READS these files. It never retrains or rescores, so:
  * the numbers in the app are exactly the numbers in reports/ and the README;
  * the deployed app needs only streamlit + pandas (no torch / sklearn / shap install).

Inputs: data/raw/segments.csv, reports/test_scores.csv, reports/test_metrics.json,
        reports/model_cv.json, reports/shap_test_random_forest.csv.
Run:  python -m src.app_data      (after src.train, src.evaluate and src.explain)
"""
from __future__ import annotations

import json
import shutil

import pandas as pd

from src import paper
from src.data import ROOT, load_segments, segment_table

APP_DATA = ROOT / "app" / "data"
REPORTS = ROOT / "reports"


def build():
    APP_DATA.mkdir(parents=True, exist_ok=True)
    segments = load_segments()

    # 1) raw signal, compact
    sig = segments[["segment", "timestamp", "value"]].copy()
    sig["segment"] = sig.segment.astype("int32")
    sig.to_parquet(APP_DATA / "signal.parquet", index=False, compression="zstd")

    # 2) one row per segment + test scores of every model (train rows have no scores:
    #    the models were trained on them, so scoring them would look unrealistically good)
    meta = segment_table(segments).reset_index()
    scores = pd.read_csv(REPORTS / "test_scores.csv").drop(columns=["channel", "anomaly"])
    meta = meta.merge(scores, on="segment", how="left")
    meta.to_parquet(APP_DATA / "segments.parquet", index=False)

    # 3) SHAP values of the Random Forest on the test split
    pd.read_csv(REPORTS / "shap_test_random_forest.csv").to_parquet(
        APP_DATA / "shap_random_forest.parquet", index=False)

    # 4) metrics + published baselines
    for name in ["test_metrics.json", "model_cv.json", "explainability.json",
                 "chronological_split.json"]:
        shutil.copy(REPORTS / name, APP_DATA / name)
    paper.table().to_json(APP_DATA / "paper_baselines.json", orient="records", indent=1)
    with open(APP_DATA / "SOURCE.txt", "w") as f:
        f.write("Built by `python -m src.app_data` from data/raw (OPSSAT-AD, Zenodo record "
                "15108715) and reports/. Paper baselines: " + paper.SOURCE + "\n")
    return {p.name: p.stat().st_size for p in APP_DATA.iterdir()}


if __name__ == "__main__":
    for k, v in build().items():
        print(f"{k:32s} {v / 1e6:6.2f} MB")
