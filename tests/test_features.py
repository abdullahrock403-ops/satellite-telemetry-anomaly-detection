"""Feature functions checked on synthetic signals with known answers."""
import numpy as np
import pandas as pd
import pytest

from src.features import (CHANNEL_FEATURES, OWN_FEATURES, ChannelAmplitude, _runs,
                          segment_features)

ARC = np.sin(np.linspace(0, np.pi, 100))  # smooth "normal" telemetry shape


def test_runs_finds_true_blocks():
    assert _runs(np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1], bool)) == [(1, 2), (4, 1), (7, 3)]
    assert _runs(np.array([], bool)) == []


def test_all_features_present_and_finite():
    f = segment_features(ARC)
    assert set(OWN_FEATURES) <= set(f)
    assert all(np.isfinite(v) for v in f.values())


def test_dropout_to_zero_is_detected():
    x = ARC.copy()
    x[40:50] = 0.0                          # signal drops to zero mid-segment
    f, normal = segment_features(x), segment_features(ARC)
    assert normal["n_interior_zero_runs"] == 0  # zeros at the edges are not drop-outs
    assert f["n_interior_zero_runs"] == 1
    assert f["max_interior_zero_run_frac"] == pytest.approx(0.10)
    assert f["max_jump"] > 0.9 and normal["max_jump"] < 0.05


def test_spike_raises_jump_features():
    x = ARC.copy()
    x[30] += 0.5
    f, normal = segment_features(x), segment_features(ARC)
    assert f["n_jumps_25pct"] >= 2 and normal["n_jumps_25pct"] == 0
    assert f["high_freq_ratio"] > normal["high_freq_ratio"]
    assert f["roughness"] > normal["roughness"]


def test_extra_humps_raise_peak_count():
    humps = np.abs(np.sin(np.linspace(0, 3 * np.pi, 120)))
    assert segment_features(ARC)["n_peaks"] == 1
    assert segment_features(humps)["n_peaks"] == 3


def test_shape_features_are_scale_free():
    a, b = segment_features(ARC), segment_features(ARC * 1e-5)
    for k in ["xn_mean", "max_jump", "n_peaks", "spectral_centroid", "roughness"]:
        assert a[k] == pytest.approx(b[k])
    assert a["range"] == pytest.approx(b["range"] * 1e5)  # raw stats keep the units


def test_constant_segment_does_not_crash():
    f = segment_features(np.zeros(20))
    assert all(np.isfinite(v) for v in f.values())
    assert f["n_peaks"] == 0 and f["zero_frac"] == 1.0


def test_timing_uses_real_timestamps():
    ts = pd.date_range("2022-01-01", periods=6, freq="5s").delete(3)  # one missing sample
    f = segment_features(np.arange(5.0), ts.values, sampling=5)
    assert f["duration_s"] == 25.0
    assert f["n_time_gaps"] == 1
    assert f["max_gap_ratio"] == 2.0


def test_channel_amplitude_uses_training_reference_only():
    train = pd.DataFrame({"channel": ["A", "A", "B"], "range": [1.0, 3.0, 10.0],
                          "std": [1.0, 1.0, 2.0], "mean": [-1.0, 1.0, 5.0]})
    tf = ChannelAmplitude().fit(train)
    test = pd.DataFrame({"channel": ["A", "C"], "range": [4.0, 4.0],
                         "std": [2.0, 2.0], "mean": [2.0, 2.0]}, index=[10, 11])
    out = tf.transform(test)
    assert "channel" not in out and set(CHANNEL_FEATURES) <= set(out)
    assert out.loc[10, "range_vs_channel"] == pytest.approx(2.0)   # 4 / median(1, 3)
    assert out.loc[10, "mean_vs_channel"] == pytest.approx(2.0)    # 2 / median(|-1|, |1|)
    assert np.isfinite(out.loc[11]).all()                          # unseen channel -> global ref
