"""Robustness check - a CHRONOLOGICAL split ("train on the past, test on the future").

The official split interleaves train and test segments in time (step 1). In operations a
detector is always trained on the past and run on the future, which is harder: neighbouring
segments cannot help, and the data can drift.

Split: inside every channel, segments are sorted by start time; the first 75% train, the
last 25% test (the official split is 75 / 25 too). Splitting per channel keeps every channel in
both parts.

Protocol (identical to the main evaluation, only the split changes):
  * the same six pipelines and hyperparameters (make_model), fitted on the chronological train;
  * thresholds from that train only (paper-style rule, F1 on out-of-fold scores, recall targets);
  * test labels only for the final numbers. Nothing in the models was changed after this check.

Honest caveat: the feature design (step 2) was decided with CV on the OFFICIAL train split,
which contains ~74% of this chronological test set. Those were coarse choices (which feature
groups to keep), but this check is therefore not a fully untouched hold-out.

Run:  python -m src.chrono
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data import ROOT, SEED, load_segments, segment_table
from src.evaluate import RECALL_TARGETS, f1_threshold, metrics, per_channel, recall_threshold
from src.feature_eval import load_all
from src.models import MODEL_INFO, make_model, model_input_columns
from src.train import LABEL_COLORS
from src.viz import ANOMALY, INK_2, plt

FIG = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
MODELS = list(MODEL_INFO)
TEST_FRACTION = 0.25


def chronological_split(seg: pd.DataFrame, test_fraction: float = TEST_FRACTION) -> pd.Series:
    """1 = train, 0 = test. Per channel: the latest `test_fraction` of segments are test."""
    order = seg.sort_values(["channel", "start"])
    n = order.groupby("channel").segment_id.transform("size")
    pos = order.groupby("channel").cumcount()
    is_train = (pos < np.ceil(n * (1 - test_fraction))).astype(int)
    return is_train.reindex(seg.index)


def load() -> pd.DataFrame:
    df = load_all()
    seg = segment_table(load_segments()).assign(segment_id=lambda d: d.index)
    df["chrono_train"] = chronological_split(seg).reindex(df.index)
    df["start"] = seg.start.reindex(df.index)
    return df


def oof(name, X, y):
    out = np.empty(len(X))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        out[va] = make_model(name).fit(X.iloc[tr], y.iloc[tr]).score_samples(X.iloc[va])
    return out


def plot_compare(official: dict, chrono: dict, rates: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, key, title in [(axes[0], "auc_roc", "ROC-AUC (does not depend on the anomaly rate)"),
                           (axes[1], "auc_pr", "AUC-PR (random guessing = anomaly rate)")]:
        for i, m in zip(y, MODELS):
            c = LABEL_COLORS[MODEL_INFO[m][0]]
            a, b = official[m][key], chrono[m][key]
            ax.plot([a, b], [i, i], color=INK_2, lw=1, zorder=1)
            ax.scatter(a, i, s=55, facecolor="white", edgecolor=c, lw=1.6, zorder=2,
                       label="official split (interleaved)" if i == y[0] else None)
            ax.scatter(b, i, s=55, color=c, zorder=3,
                       label="chronological split (future)" if i == y[0] else None)
            ax.text(max(a, b) + 0.012, i, f"{a:.3f} → {b:.3f}", va="center", fontsize=7.5,
                    color=INK_2)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0.2 if key == "auc_pr" else 0.5, 1.13)
        ax.grid(axis="y", visible=False)
    for r, ls, lab, ty in [(rates["official"], ":", f"random, official ({rates['official']:.2f})", -0.85),
                           (rates["chrono"], "--", f"random, chronological ({rates['chrono']:.2f})", -0.45)]:
        axes[1].axvline(r, color=ANOMALY, lw=0.8, ls=ls)
        axes[1].text(r + 0.005, ty, lab, fontsize=7, color=ANOMALY)
    axes[0].set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axes[1].set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_yticks(y, MODELS)
    axes[0].set_ylim(-1, len(MODELS) - 0.4)
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Robustness: trained on the past, tested on the future (last 25% of each channel)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "17_chronological_split.png")
    return fig


def run():
    df = load()
    cols = model_input_columns()
    tr, te = df[df.chrono_train == 1], df[df.chrono_train == 0]
    Xtr, ytr, Xte, yte = tr[cols], tr.anomaly, te[cols], te.anomaly
    assert tr.groupby("channel").start.max().le(te.groupby("channel").start.min()).all()

    results, channels = {}, {}
    for n in MODELS:
        model = make_model(n).fit(Xtr, ytr)
        s_te, s_tr = model.score_samples(Xte), model.score_samples(Xtr)
        o = oof(n, Xtr, ytr)
        sup = MODEL_INFO[n][0] == "full"
        th = {"paper_style": 0.5 + 1e-12 if sup
              else float(np.nextafter(np.percentile(s_tr, 80), np.inf)),
              "tuned": f1_threshold(ytr, o),
              **{f"recall_{int(r * 100)}": recall_threshold(ytr, o, r) for r in RECALL_TARGETS}}
        results[n] = {k: {kk: (float(v) if isinstance(v, (float, np.floating)) else v)
                          for kk, v in metrics(yte, s_te, t).items()} for k, t in th.items()}
        results[n]["labels_used"] = MODEL_INFO[n][0]
        channels[n] = per_channel(te, s_te, th["tuned"])

    official = json.load(open(REPORTS / "test_metrics.json"))
    off = {m: official["results"][m]["tuned"] for m in MODELS}
    chr_ = {m: results[m]["tuned"] for m in MODELS}
    rates = {"official": official["test_set"]["anomalies"] / official["test_set"]["segments"],
             "chrono": float(yte.mean())}
    plot_compare(off, chr_, rates)

    length = te["len"].values
    out = {
        "split": "per channel: earliest 75% of segments (by start time) = train, latest 25% = test",
        "train": {"segments": int(len(tr)), "anomalies": int(ytr.sum()),
                  "anomaly_rate": float(ytr.mean()),
                  "period": [str(tr.start.min()), str(tr.start.max())]},
        "test": {"segments": int(len(te)), "anomalies": int(yte.sum()),
                 "anomaly_rate": float(yte.mean()),
                 "period": [str(te.start.min()), str(te.start.max())],
                 "share_also_in_official_train": float((te.train == 1).mean())},
        "results": results,
        "official_vs_chronological_tuned": {
            m: {"official_auc_pr": off[m]["auc_pr"], "chrono_auc_pr": chr_[m]["auc_pr"],
                "official_auc_roc": off[m]["auc_roc"], "chrono_auc_roc": chr_[m]["auc_roc"],
                "chrono_auc_pr_lift_over_random": chr_[m]["auc_pr"] / rates["chrono"],
                "official_auc_pr_lift_over_random": off[m]["auc_pr"] / rates["official"]}
            for m in MODELS},
        "segment_length_alone": {"auc_pr": float(average_precision_score(yte, length)),
                                 "auc_roc": float(roc_auc_score(yte, length))},
        "per_channel_tuned": {m: channels[m].reset_index().to_dict(orient="records")
                              for m in ["Random Forest", "Autoencoder"]},
        "caveat": "feature design used CV on the official train split, which overlaps this test "
                  "set; models, hyperparameters and threshold rules were not changed after "
                  "this check",
    }
    with open(REPORTS / "chronological_split.json", "w") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return out, channels


def summary_table(out: dict) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        c, o = out["results"][m]["tuned"], out["official_vs_chronological_tuned"][m]
        rows.append({"model": m, "labels": MODEL_INFO[m][0],
                     "ROC-AUC official": o["official_auc_roc"], "ROC-AUC chrono": c["auc_roc"],
                     "AUC-PR official": o["official_auc_pr"], "AUC-PR chrono": c["auc_pr"],
                     "F1 chrono": c["f1"], "precision": c["precision"], "recall": c["recall"],
                     "false alarms": c["fp"], "missed": c["fn"]})
    return pd.DataFrame(rows).set_index("model")


if __name__ == "__main__":
    out, ch = run()
    pd.set_option("display.width", 220)
    print(json.dumps({k: out[k] for k in ["train", "test", "segment_length_alone"]}, indent=1))
    print(summary_table(out).round(3).to_string())
    for m in ["Random Forest", "Autoencoder"]:
        print(m, {k: (out["results"][m][k]["fp"], out["results"][m][k]["fn"])
                  for k in out["results"][m] if k != "labels_used"})
    print("\nRF per channel:\n", ch["Random Forest"].to_string())
