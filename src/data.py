"""Loading and validating the OPSSAT-AD dataset.

Source: ESA OPS-SAT CubeSat telemetry, OPSSAT-AD benchmark (KP Labs, 2024)
https://zenodo.org/records/15108715  -  paper: https://arxiv.org/abs/2407.04730

Files (data/raw/):
  segments.csv  one row per telemetry sample: channel, timestamp, value,
                segment id, anomaly (0/1), train (1 = official train split)
  dataset.csv   one row per segment with 18 features engineered by the authors

Note: the `label` column in segments.csv reads "anomaly" for EVERY row, including
normal segments, so it is ignored. The 0/1 `anomaly` column is the ground truth.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ZENODO_RECORD = "https://zenodo.org/api/records/15108715/files/{name}/content"
SEED = 2137  # same seed as the authors' example code

# md5 checksums published on Zenodo
CHECKSUMS = {
    "segments.csv": "72f109630abb933a386106897a631188",
    "dataset.csv": "5246fdc5e4630a4cecbf7fb6bc8b795e",
}

# The 18 features the benchmark paper's example code uses (dataset.csv)
PROVIDED_FEATURES = [
    "mean", "var", "std", "len", "duration", "len_weighted", "gaps_squared", "n_peaks",
    "smooth10_n_peaks", "smooth20_n_peaks", "var_div_duration", "var_div_len",
    "diff_peaks", "diff2_peaks", "diff_var", "diff2_var", "kurtosis", "skew",
]


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> None:
    """Download the two CSVs from Zenodo (e.g. on Colab) and verify checksums."""
    import urllib.request

    RAW.mkdir(parents=True, exist_ok=True)
    for name, md5 in CHECKSUMS.items():
        path = RAW / name
        if force or not path.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(ZENODO_RECORD.format(name=name), path)
        if _md5(path) != md5:
            raise ValueError(f"{name}: checksum mismatch - file is corrupted or changed")


def load_segments() -> pd.DataFrame:
    """Raw telemetry: one row per sample, sorted by segment then time."""
    df = pd.read_csv(RAW / "segments.csv", parse_dates=["timestamp"])
    df = df.drop(columns=["label"])  # constant "anomaly" string, misleading
    return df.sort_values(["segment", "timestamp"]).reset_index(drop=True)


def load_features() -> pd.DataFrame:
    """Authors' engineered features: one row per segment, indexed by segment id."""
    return pd.read_csv(RAW / "dataset.csv", index_col="segment")


def validate(segments: pd.DataFrame, features: pd.DataFrame) -> dict:
    """Integrity checks. Raises on any problem; returns the facts it verified."""
    per_seg = segments.groupby("segment")
    for col in ["channel", "anomaly", "train", "sampling"]:
        varying = int((per_seg[col].nunique() > 1).sum())
        if varying:
            raise ValueError(f"{varying} segments have more than one '{col}' value")
    if set(segments.segment.unique()) != set(features.index):
        raise ValueError("segment ids differ between segments.csv and dataset.csv")
    meta = per_seg[["channel", "anomaly", "train", "sampling"]].first()
    if not meta.equals(features.loc[meta.index, ["channel", "anomaly", "train", "sampling"]]):
        raise ValueError("segment metadata disagrees between the two files")
    if segments.isna().any().any() or features.isna().any().any():
        raise ValueError("missing values found")
    return {
        "n_samples": int(len(segments)),
        "n_segments": int(features.shape[0]),
        "n_channels": int(segments.channel.nunique()),
        "n_train": int((features.train == 1).sum()),
        "n_test": int((features.train == 0).sum()),
        "anomaly_rate_train": float(features.loc[features.train == 1, "anomaly"].mean()),
        "anomaly_rate_test": float(features.loc[features.train == 0, "anomaly"].mean()),
    }


def segment_table(segments: pd.DataFrame) -> pd.DataFrame:
    """One row per segment with metadata, length and time span."""
    g = segments.groupby("segment")
    out = g[["channel", "anomaly", "train", "sampling"]].first()
    out["n_points"] = g.size()
    out["start"] = g.timestamp.min()
    out["end"] = g.timestamp.max()
    return out


def official_split(features: pd.DataFrame, columns: list[str] | None = None):
    """Official OPSSAT-AD split (train column). Returns X_train, X_test, y_train, y_test."""
    columns = columns or PROVIDED_FEATURES
    tr, te = features.train == 1, features.train == 0
    return (features.loc[tr, columns], features.loc[te, columns],
            features.loc[tr, "anomaly"], features.loc[te, "anomaly"])
