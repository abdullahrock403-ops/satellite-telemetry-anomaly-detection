"""Step 2 - feature engineering from the raw telemetry (segments.csv).

Each segment is summarised by numbers that describe the anomaly types seen in step 1:
  drop-outs to zero   -> zeros_flat group
  jumps / spikes      -> jumps group
  distorted shape     -> peaks, shape and frequency groups
  wrong amplitude     -> stats_raw group + ChannelAmplitude (amplitude vs the channel's norm)

Leakage rules:
  * segment_features() looks at ONE segment only, so it cannot leak across segments.
  * Anything that compares a segment with OTHER segments (ChannelAmplitude) is an sklearn
    transformer, fitted on the training split only (inside each CV fold as well).

Channels have very different scales (about 1e-5 vs 0-1.5), so most shape features are
computed on the segment rescaled to 0-1 ("xn"), which makes them comparable across channels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal as sig
from scipy.stats import kurtosis, skew
from sklearn.base import BaseEstimator, TransformerMixin

from src.data import ROOT

PROCESSED = ROOT / "data" / "processed"

FEATURE_GROUPS = {
    "stats_raw": ["mean", "std", "min", "max", "range", "median", "iqr", "skew", "kurtosis"],
    "shape": ["xn_mean", "xn_std", "peak_position", "edge_level", "roughness",
              "direction_changes"],
    "jumps": ["max_jump", "mean_abs_diff", "std_diff", "n_jumps_10pct", "n_jumps_25pct",
              "max_abs_diff2", "max_rate_per_s"],
    "zeros_flat": ["zero_frac", "n_interior_zero_runs", "max_interior_zero_run_frac",
                   "longest_flat_run_frac"],
    "peaks": ["n_peaks", "n_peaks_smooth"],
    "frequency": ["spectral_centroid", "high_freq_ratio", "spectral_entropy",
                  "dominant_freq"],
    # Length / timing: partly an artifact of how segments were cut (step 1: len alone
    # gives test ROC-AUC 0.71). Kept separate so models can be compared without them.
    "timing": ["len", "duration_s", "n_time_gaps", "max_gap_ratio"],
}
CHANNEL_FEATURES = ["range_vs_channel", "std_vs_channel", "mean_vs_channel"]
OWN_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
OWN_FEATURES_NO_TIMING = [f for g, fs in FEATURE_GROUPS.items() if g != "timing" for f in fs]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True values."""
    if mask.size == 0:
        return []
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return [(s, e - s) for s, e in zip(edges[::2], edges[1::2])]


def segment_features(values: np.ndarray, timestamps: np.ndarray | None = None,
                     sampling: float = 1.0) -> dict:
    """All hand-crafted features for one telemetry segment."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    rng = float(x.max() - x.min())
    xn = (x - x.min()) / rng if rng > 0 else np.zeros(n)
    d = np.diff(xn)
    ad = np.abs(d)
    f: dict[str, float] = {}

    # --- raw statistics (channel units) ---
    q1, q3 = np.percentile(x, [25, 75])
    f.update(mean=x.mean(), std=x.std(), min=x.min(), max=x.max(), range=rng,
             median=np.median(x), iqr=q3 - q1,
             skew=float(np.nan_to_num(skew(x))), kurtosis=float(np.nan_to_num(kurtosis(x))))

    # --- scale-free shape ---
    smooth = np.convolve(xn, np.ones(5) / 5, mode="same") if n >= 5 else xn
    f["xn_mean"] = xn.mean()
    f["xn_std"] = xn.std()
    f["peak_position"] = int(np.argmax(xn)) / max(n - 1, 1)
    f["edge_level"] = (xn[0] + xn[-1]) / 2                      # normal arcs start/end low
    inner = slice(2, n - 2) if n > 4 else slice(None)
    f["roughness"] = float(np.std((xn - smooth)[inner]))        # noise around a smooth curve
    signs = np.sign(d[d != 0])
    f["direction_changes"] = float(np.sum(signs[1:] != signs[:-1]) / n) if signs.size > 1 else 0.0

    # --- jumps / rate of change ---
    f["max_jump"] = ad.max() if ad.size else 0.0                # largest step, fraction of range
    f["mean_abs_diff"] = ad.mean() if ad.size else 0.0
    f["std_diff"] = d.std() if d.size else 0.0
    f["n_jumps_10pct"] = int(np.sum(ad > 0.10))
    f["n_jumps_25pct"] = int(np.sum(ad > 0.25))
    f["max_abs_diff2"] = float(np.abs(np.diff(xn, n=2)).max()) if n > 2 else 0.0
    f["max_rate_per_s"] = float(np.abs(np.diff(x)).max() / sampling) if n > 1 else 0.0

    # --- drop-outs and flat runs ---
    zero = x == 0
    f["zero_frac"] = zero.mean()
    interior = [(s, ln) for s, ln in _runs(zero) if s > 0 and s + ln < n]  # zeros between data
    f["n_interior_zero_runs"] = len(interior)
    f["max_interior_zero_run_frac"] = max((ln for _, ln in interior), default=0) / n
    flat = _runs(np.diff(x) == 0)
    f["longest_flat_run_frac"] = (max((ln for _, ln in flat), default=0) + (1 if flat else 0)) / n

    # --- peaks (same prominence rule as the dataset authors: 10% of range) ---
    f["n_peaks"] = len(sig.find_peaks(xn, prominence=0.1)[0]) if rng > 0 else 0
    f["n_peaks_smooth"] = len(sig.find_peaks(smooth, prominence=0.1)[0]) if rng > 0 else 0

    # --- frequency domain ---
    # Shape frequencies are in CYCLES PER SEGMENT (a normal arc is ~1 cycle whatever its
    # length). Cycles per SAMPLE would make the dominant frequency ~1/len, i.e. a hidden
    # length feature. high_freq_ratio stays per-sample: it measures sample-to-sample noise.
    if n >= 8 and rng > 0:
        p = np.abs(np.fft.rfft(xn - xn.mean())) ** 2
        per_sample = np.fft.rfftfreq(n)
        p, per_sample = p[1:], per_sample[1:]
        per_segment = per_sample * n
        total = p.sum()
        if total > 0:
            pn = p / total
            f["spectral_centroid"] = float((per_segment * pn).sum())
            f["high_freq_ratio"] = float(pn[per_sample > 0.1].sum())
            f["spectral_entropy"] = float(-(pn * np.log(pn + 1e-12)).sum() / np.log(len(pn)))
            f["dominant_freq"] = float(per_segment[np.argmax(p)])
    for k in FEATURE_GROUPS["frequency"]:
        f.setdefault(k, 0.0)

    # --- timing ---
    f["len"] = n
    if timestamps is not None and n > 1:
        ts = pd.DatetimeIndex(pd.to_datetime(timestamps))
        t = np.asarray((ts - ts[0]).total_seconds())   # unit-safe (pandas 3 uses us, not ns)
        gaps = np.diff(t)
        f["duration_s"] = float(t[-1] - t[0])
        f["n_time_gaps"] = int(np.sum(gaps > 1.5 * sampling))
        f["max_gap_ratio"] = float(gaps.max() / sampling)
    else:
        f["duration_s"] = (n - 1) * sampling
        f["n_time_gaps"] = 0
        f["max_gap_ratio"] = 1.0
    return {k: float(v) for k, v in f.items()}


def build_feature_table(segments: pd.DataFrame, cache: bool = True) -> pd.DataFrame:
    """One row per segment: metadata + all own features. Cached in data/processed/."""
    path = PROCESSED / "own_features.csv"
    if cache and path.exists():
        return pd.read_csv(path, index_col="segment")
    rows = {}
    for sid, s in segments.groupby("segment", sort=True):
        meta = s.iloc[0]
        rows[sid] = {"channel": meta.channel, "anomaly": int(meta.anomaly),
                     "train": int(meta.train), "sampling": int(meta.sampling),
                     **segment_features(s.value.values, s.timestamp.values, meta.sampling)}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "segment"
    if cache:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        table.to_csv(path)
    return table


class ChannelAmplitude(BaseEstimator, TransformerMixin):
    """Amplitude relative to what is typical for the segment's channel.

    Fit: per-channel medians of range / std / |mean| over the TRAINING segments
    (labels are not used, so it is also valid for unsupervised models).
    Transform: adds range_vs_channel, std_vs_channel, mean_vs_channel and drops `channel`.
    Catches "right shape, wrong level" anomalies that scale-free features cannot see.
    """

    def __init__(self, keep_raw: bool = True):
        self.keep_raw = keep_raw  # False: drop the raw range/std/mean inputs after use

    def fit(self, X: pd.DataFrame, y=None):
        g = X.groupby("channel")
        self.ref_ = pd.DataFrame({"range": g["range"].median(), "std": g["std"].median(),
                                  "mean": g["mean"].apply(lambda s: s.abs().median())})
        self.global_ = self.ref_.median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        ref = self.ref_.reindex(X["channel"]).fillna(self.global_)
        ref.index = X.index
        tiny = 1e-12
        X["range_vs_channel"] = X["range"] / (ref["range"] + tiny)
        X["std_vs_channel"] = X["std"] / (ref["std"] + tiny)
        X["mean_vs_channel"] = X["mean"].abs() / (ref["mean"] + tiny)
        return X.drop(columns=["channel"] + ([] if self.keep_raw else ["range", "std", "mean"]))

    def get_feature_names_out(self, input_features=None):
        drop = {"channel"} | (set() if self.keep_raw else {"range", "std", "mean"})
        cols = [c for c in (input_features or []) if c not in drop]
        return np.array(cols + CHANNEL_FEATURES)
