"""Step 1 - data exploration. Produces figures and a JSON summary.

Run:  python -m src.eda       (or call the functions from notebooks/01_data_exploration.ipynb)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data import ROOT, SEED, load_features, load_segments, segment_table, validate
from src.viz import ANOMALY, INK_2, NORMAL, TEST, TRAIN, plt

FIG = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"


def balance_table(seg: pd.DataFrame) -> pd.DataFrame:
    """Per-channel counts of normal/anomalous segments in train and test."""
    t = (seg.assign(split=seg.train.map({1: "train", 0: "test"}))
            .groupby(["channel", "split"]).anomaly.agg(["size", "sum"])
            .rename(columns={"size": "segments", "sum": "anomalies"}).unstack("split"))
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t = t.fillna(0).astype(int)
    t["segments_total"] = t.segments_train + t.segments_test
    t["anomalies_total"] = t.anomalies_train + t.anomalies_test
    t["anomaly_rate"] = (t.anomalies_total / t.segments_total).round(3)
    t["test_share"] = (t.segments_test / t.segments_total).round(3)
    return t[["segments_total", "anomalies_total", "anomaly_rate", "segments_train",
              "anomalies_train", "segments_test", "anomalies_test", "test_share"]]


def plot_balance(table: pd.DataFrame):
    order = table.sort_values("segments_total").index
    t = table.loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    normal = t.segments_total - t.anomalies_total
    ax.barh(order, normal, color=NORMAL, height=0.65, label="normal")
    ax.barh(order, t.anomalies_total, left=normal + 4, color=ANOMALY, height=0.65,
            label="anomaly")
    for i, (n, a) in enumerate(zip(normal, t.anomalies_total)):
        ax.text(n + a + 12, i, f"{a}/{n + a}", va="center", fontsize=8, color=INK_2)
    ax.set_xlabel("Segments")
    ax.set_title("Segments per channel (anomalies / total)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    y = np.arange(len(order))
    rate_tr = t.anomalies_train / t.segments_train
    rate_te = (t.anomalies_test / t.segments_test.replace(0, np.nan))
    ax.barh(y + 0.18, rate_tr, 0.34, color=TRAIN, label="train")
    ax.barh(y - 0.18, rate_te, 0.34, color=TEST, label="test")
    ax.set_yticks(y, order)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Anomaly rate: train vs test")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "01_class_balance_per_channel.png")
    return fig


def pick_examples(seg: pd.DataFrame, rng) -> dict:
    """One normal and one anomalous segment per channel, near the class's median length."""
    out = {}
    for ch, g in seg.groupby("channel"):
        for label in (0, 1):
            cand = g[g.anomaly == label]
            if cand.empty:
                out[(ch, label)] = None
                continue
            med = cand.n_points.median()
            near = cand.iloc[(cand.n_points - med).abs().argsort()[:5]]
            out[(ch, label)] = int(rng.choice(near.index))
    return out


def plot_examples(segments: pd.DataFrame, seg: pd.DataFrame, examples: dict):
    channels = sorted(seg.channel.unique())
    fig, axes = plt.subplots(len(channels), 2, figsize=(11, 1.55 * len(channels)))
    by_id = dict(tuple(segments.groupby("segment")))
    for r, ch in enumerate(channels):
        # shared y-range per channel so normal vs anomaly are directly comparable
        ids = [examples[(ch, 0)], examples[(ch, 1)]]
        vals = pd.concat([by_id[i].value for i in ids if i is not None])
        lo, hi = vals.min(), vals.max()
        pad = (hi - lo) * 0.08 or 1e-6
        for c, label in enumerate((0, 1)):
            ax = axes[r, c]
            sid = examples[(ch, label)]
            if sid is None:
                ax.axis("off")
                ax.text(0.5, 0.5, f"{ch}: no anomalous segments in this channel",
                        ha="center", va="center", transform=ax.transAxes, color=INK_2)
                continue
            s = by_id[sid]
            ax.plot(np.arange(len(s)), s.value.values, color=NORMAL if label == 0 else ANOMALY)
            ax.set_ylim(lo - pad, hi + pad)
            ax.tick_params(labelsize=7)
            ax.set_title(f"{ch} · {'normal' if label == 0 else 'anomaly'} · segment {sid}"
                         f" · {len(s)} pts @ {s.sampling.iloc[0]}s", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Sample index")
    fig.suptitle("Normal (left) vs anomalous (right) segments, same y-scale per channel",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "02_normal_vs_anomaly_examples.png")
    return fig


def plot_lengths(seg: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.logspace(np.log10(seg.n_points.min()), np.log10(seg.n_points.max()), 30)
    for label, color, name in [(0, NORMAL, "normal"), (1, ANOMALY, "anomaly")]:
        ax.hist(seg.loc[seg.anomaly == label, "n_points"], bins=bins, color=color, alpha=0.6,
                label=f"{name} (median {seg.loc[seg.anomaly == label, 'n_points'].median():.0f})")
    ax.set_xscale("log")
    ax.set_xlabel("Points per segment (log scale)")
    ax.set_ylabel("Segments")
    ax.set_title("Segment length by class")
    ax.legend()
    fig.savefig(FIG / "03_segment_length_by_class.png")
    return fig


def plot_timeline(seg: pd.DataFrame):
    channels = sorted(seg.channel.unique())
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, ch in enumerate(channels):
        g = seg[seg.channel == ch]
        for split, color, dy in [(1, TRAIN, 0.12), (0, TEST, -0.12)]:
            h = g[g.train == split]
            ax.scatter(h.start, np.full(len(h), i + dy), s=6, color=color,
                       label=("train" if split else "test") if i == 0 else None)
        a = g[g.anomaly == 1]
        ax.scatter(a.start, np.full(len(a), i + 0.32), s=6, marker="|", color=ANOMALY,
                   label="anomalous segment" if i == 0 else None)
    ax.set_yticks(range(len(channels)), channels)
    ax.set_title("Official split over time: train and test segments are interleaved")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12))
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "04_split_timeline.png")
    return fig


def shortcut_check(features: pd.DataFrame) -> dict:
    """How well does segment LENGTH alone separate the classes on the official test set?

    A high score means models can 'cheat' by learning how segments were cut,
    so every model must be compared against this trivial baseline.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    te = features[features.train == 0]
    out = {"test_anomaly_rate (PR-AUC of random scores)": float(te.anomaly.mean()),
           "anomaly_rate_by_sampling": {f"{k}s": float(v) for k, v in
                                        features.groupby("sampling").anomaly.mean().items()}}
    for col in ["len", "duration"]:
        out[f"{col}_only_test_roc_auc"] = float(roc_auc_score(te.anomaly, te[col]))
        out[f"{col}_only_test_pr_auc"] = float(average_precision_score(te.anomaly, te[col]))
    return out


def run():
    FIG.mkdir(parents=True, exist_ok=True)
    segments, features = load_segments(), load_features()
    facts = validate(segments, features)
    seg = segment_table(segments)
    table = balance_table(seg)
    examples = pick_examples(seg, np.random.default_rng(SEED))

    plot_balance(table)
    plot_examples(segments, seg, examples)
    plot_lengths(seg)
    plot_timeline(seg)

    ordered = seg.sort_values("start")
    summary = {
        **facts,
        "anomaly_rate_overall": float(seg.anomaly.mean()),
        "sampling_seconds": {str(k): int(v) for k, v in seg.sampling.value_counts().items()},
        "segment_length": {k: float(v) for k, v in
                           seg.n_points.describe()[["min", "50%", "mean", "max"]].items()},
        "median_length_by_class": {"normal": float(seg[seg.anomaly == 0].n_points.median()),
                                   "anomaly": float(seg[seg.anomaly == 1].n_points.median())},
        "time_range": [str(seg.start.min()), str(seg.end.max())],
        "split_switches_along_time": int((ordered.train.diff() != 0).sum()),
        "shortcut_check": shortcut_check(features),
        "per_channel": table.reset_index().to_dict(orient="records"),
        "example_segments": {f"{ch}_{'anomaly' if a else 'normal'}": s
                             for (ch, a), s in examples.items()},
    }
    with open(REPORTS / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary, table


if __name__ == "__main__":
    summary, table = run()
    print(table.to_string())
