"""The dashboard runs, and its numbers are identical to the evaluation report."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1] / "app"
DATA = APP / "data"
sys.path.insert(0, str(APP))


@pytest.fixture(scope="module")
def frozen():
    meta = pd.read_parquet(DATA / "segments.parquet")
    metrics = json.loads((DATA / "test_metrics.json").read_text())
    return meta[meta.train == 0], metrics


def test_app_data_covers_the_whole_test_split(frozen):
    test, metrics = frozen
    assert len(test) == metrics["test_set"]["segments"] == 529
    assert int(test.anomaly.sum()) == metrics["test_set"]["anomalies"] == 113
    signal = pd.read_parquet(DATA / "signal.parquet", columns=["segment"])
    assert set(test.segment) <= set(signal.segment)


@pytest.mark.parametrize("rule", ["paper_style", "tuned", "recall_90", "recall_95", "recall_99"])
def test_app_counts_match_the_report(frozen, rule):
    test, metrics = frozen
    from logic import confusion   # same function the dashboard uses
    for model, r in metrics["results"].items():
        c = confusion(test.anomaly.to_numpy(), test[model].to_numpy(), r[rule]["threshold"])
        assert (c["tp"], c["fp"], c["fn"]) == (r[rule]["tp"], r[rule]["fp"], r[rule]["fn"]), model


def test_dashboard_renders_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
    assert at.metric[0].value == "109 / 113"          # Random Forest, F1-tuned threshold
    at.selectbox(key="model").set_value("Autoencoder")
    at.radio(key="rule").set_value("recall_95")
    at.run()
    assert not at.exception
    assert at.metric[2].value == "50 / 416"            # same as reports/test_metrics.json
