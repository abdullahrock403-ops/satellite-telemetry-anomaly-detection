"""Every detector: same interface, higher score = more anomalous, reproducible with a seed."""
import numpy as np
import pandas as pd
import pytest

from src.models import MODEL_INFO, RAW_UNIT, ZScoreDetector, make_model, model_input_columns


@pytest.fixture(scope="module")
def toy():
    """Synthetic feature table: anomalies are shifted far away on a few features."""
    rng = np.random.default_rng(0)
    cols = model_input_columns()
    n = 240
    X = pd.DataFrame(rng.normal(size=(n, len(cols) - 1)), columns=cols[:-1])
    X[["range", "std"]] = np.abs(X[["range", "std"]]) + 0.5
    X["channel"] = rng.choice(["A", "B"], size=n)
    y = pd.Series((np.arange(n) % 5 == 0).astype(int))
    X.loc[y == 1, ["max_jump", "max_abs_diff2", "n_peaks"]] += 6
    return X, y


@pytest.mark.parametrize("name", list(MODEL_INFO))
def test_detector_ranks_anomalies_higher(name, toy):
    X, y = toy
    tr = np.arange(len(X)) < 180
    s = make_model(name).fit(X[tr], y[tr]).score_samples(X[~tr])
    assert s.shape == ((~tr).sum(),) and np.isfinite(s).all()
    assert s[y[~tr].values == 1].mean() > s[y[~tr].values == 0].mean()


@pytest.mark.parametrize("name", ["Isolation Forest", "Autoencoder", "XGBoost"])
def test_fixed_seed_is_reproducible(name, toy):
    X, y = toy
    a = make_model(name).fit(X, y).score_samples(X)
    b = make_model(name).fit(X, y).score_samples(X)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_unsupervised_models_never_see_raw_unit_features(toy):
    X, y = toy
    m = make_model("Isolation Forest").fit(X, y)
    seen = m[:-1].transform(X.head()).columns
    assert not set(RAW_UNIT) & set(seen)
    assert {"range_vs_channel", "std_vs_channel", "mean_vs_channel"} <= set(seen)


def test_autoencoder_trains_on_normal_rows_only(toy):
    X, y = toy
    ae = make_model("Autoencoder").fit(X, y)[-1]
    assert ae.qt_.n_features_in_ == 28
    assert ae.qt_.quantiles_.shape[0] == min(1000, int((y == 0).sum()))


def test_robust_zscore_ignores_a_single_outlier():
    X = np.vstack([np.arange(10.0)[:, None], [[1000.0]]])
    plain, robust = ZScoreDetector(False).fit(X), ZScoreDetector(True).fit(X)
    assert robust.score_samples([[1000.0]])[0] > 50 > plain.score_samples([[1000.0]])[0]


def test_thresholds_are_picked_correctly():
    from src.evaluate import f1_threshold, metrics, recall_threshold
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.75, 0.4, 0.8, 0.9, 0.95])
    assert recall_threshold(y, s, 1.0) == 0.4          # lowest anomaly score -> catch all
    assert recall_threshold(y, s, 0.75) == 0.8         # may miss one of four
    # t=0.4 -> TP 4, FP 1: F1 0.889 beats t=0.8 -> TP 3, FP 0: F1 0.857
    assert f1_threshold(y, s) == 0.4
    m = metrics(y, s, 0.4)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (4, 1, 0, 3)
    assert m["f1"] == pytest.approx(8 / 9)
