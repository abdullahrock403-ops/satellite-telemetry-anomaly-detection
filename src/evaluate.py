"""Step 4 - the ONE evaluation on the official test split.

Rules that keep this honest:
  * Models are the ones fitted in step 3 on the full training split (models/*.joblib).
  * Every decision threshold is chosen from TRAINING data only:
      - "paper-style": the benchmark's rule, so we can compare with its Table 3.
        Supervised: probability > 0.5. Unsupervised: contamination 0.2, i.e. flag scores
        above the 80th percentile of the model's scores on the training split (PyOD rule).
      - "tuned": the threshold that maximises F1 on OUT-OF-FOLD training scores
        (5-fold CV on train). For unsupervised models this uses the labels for the
        threshold only, so it is reported separately and flagged.
      - "recall target": the threshold that reaches 90 / 95 / 99 % recall out-of-fold on train.
  * The test labels are used only to compute the final numbers below.
  * 95% bootstrap confidence intervals show how much the numbers could move with a
    different test sample of the same size (529 segments, 113 anomalies).

Run:  python -m src.evaluate
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from src import paper
from src.data import ROOT, SEED
from src.feature_eval import length_proxies, load_all, make_pipeline
from src.features import OWN_FEATURES_NO_TIMING
from src.models import MODEL_INFO, make_model, model_input_columns
from src.train import LABEL_COLORS, model_path
from src.viz import ANOMALY, GRID, INK, INK_2, NORMAL, TEST, TRAIN, plt

FIG = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
MODELS = list(MODEL_INFO)
RECALL_TARGETS = (0.90, 0.95, 0.99)
N_BOOT = 2000


# ---------------------------------------------------------------- scores and thresholds
def split():
    df = load_all()
    return df[df.train == 1], df[df.train == 0]


def oof_scores(name: str, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Out-of-fold scores on train: every segment scored by a model that did not see it."""
    out = np.empty(len(X))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        out[va] = make_model(name).fit(X.iloc[tr], y.iloc[tr]).score_samples(X.iloc[va])
    return out


def f1_threshold(y, s) -> float:
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def recall_threshold(y, s, target: float) -> float:
    """Highest threshold whose recall (score >= t) is still >= target."""
    pos = np.sort(np.asarray(s)[np.asarray(y) == 1])
    k = int(np.floor((1 - target) * len(pos) + 1e-9))
    return float(pos[k])


def metrics(y, s, t) -> dict:
    pred = (np.asarray(s) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(t),
            "auc_pr": average_precision_score(y, s), "auc_roc": roc_auc_score(y, s),
            "accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "mcc": matthews_corrcoef(y, pred),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def bootstrap_ci(y, s, t, n=N_BOOT, seed=SEED) -> dict:
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    pr, f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        pr.append(average_precision_score(y[i], s[i]))
        f1.append(f1_score(y[i], (s[i] >= t).astype(int), zero_division=0))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"auc_pr_95ci": q(pr), "f1_95ci": q(f1)}


def reproduce_paper_iforest() -> dict:
    """Same algorithm, two feature sets: is our Isolation Forest better because of the features?
    Paper setting: the 18 provided features, StandardScaler fitted on normal training rows
    (as in the authors' modeling_examples.ipynb), IsolationForest with default parameters."""
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    from src.data import PROVIDED_FEATURES, load_features
    df = load_features()
    tr, te = df[df.train == 1], df[df.train == 0]
    sc = StandardScaler().fit(tr.loc[tr.anomaly == 0, PROVIDED_FEATURES])
    m = IsolationForest(random_state=SEED).fit(sc.transform(tr[PROVIDED_FEATURES]))
    s = -m.score_samples(sc.transform(te[PROVIDED_FEATURES]))
    return {"auc_pr": float(average_precision_score(te.anomaly, s)),
            "auc_roc": float(roc_auc_score(te.anomaly, s)),
            "paper_reported_auc_pr": 0.347, "paper_reported_auc_roc": 0.635}


def per_channel(test: pd.DataFrame, s: np.ndarray, t: float) -> pd.DataFrame:
    d = test[["channel", "anomaly"]].assign(pred=(s >= t).astype(int))
    g = d.groupby("channel")
    out = pd.DataFrame({
        "segments": g.size(), "anomalies": g.anomaly.sum(),
        "tp": g.apply(lambda x: int(((x.pred == 1) & (x.anomaly == 1)).sum())),
        "fp": g.apply(lambda x: int(((x.pred == 1) & (x.anomaly == 0)).sum())),
        "fn": g.apply(lambda x: int(((x.pred == 0) & (x.anomaly == 1)).sum()))})
    out["recall"] = (out.tp / out.anomalies.replace(0, np.nan)).round(3)
    out["precision"] = (out.tp / (out.tp + out.fp).replace(0, np.nan)).round(3)
    out["reliable"] = out.anomalies >= 5          # too few anomalies -> do not over-read
    return out


# ---------------------------------------------------------------- figures
def plot_pr_curves(test, scores, length_score):
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    styles = {"Random Forest": (TRAIN, "-"), "XGBoost": (TRAIN, "--"),
              "Autoencoder": (TEST, "-"), "Isolation Forest": (INK_2, "-"),
              "IQR (robust z-score)": (INK_2, "--"), "Z-score": (INK_2, ":")}
    for n in MODELS:
        p, r, _ = precision_recall_curve(test.anomaly, scores[n])
        c, ls = styles[n]
        ax.plot(r, p, color=c, ls=ls, lw=1.6,
                label=f"{n} (AP {average_precision_score(test.anomaly, scores[n]):.3f})")
    p, r, _ = precision_recall_curve(test.anomaly, length_score)
    ax.plot(r, p, color=ANOMALY, lw=1, ls="-.",
            label=f"segment length alone (AP {average_precision_score(test.anomaly, length_score):.3f})")
    ax.axhline(test.anomaly.mean(), color=INK_2, lw=0.8, ls=":")
    ax.set_xlabel("Recall (share of anomalies caught)")
    ax.set_ylabel("Precision (share of alarms that are real)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall on the official TEST split (529 segments, 113 anomalies)",
                 fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    fig.savefig(FIG / "08_test_pr_curves.png")
    return fig


def plot_confusions(results, names):
    fig, axes = plt.subplots(1, len(names), figsize=(3.0 * len(names), 3.1))
    for ax, n in zip(axes, names):
        m = results[n]["tuned"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow([[0, 1], [1, 0]], cmap=plt.matplotlib.colors.ListedColormap(
            ["#eef3fb", "#fbe9e7"]), vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=14, color=INK,
                    fontweight="bold")
        ax.set_xticks([0, 1], ["normal", "anomaly"])
        ax.set_yticks([0, 1], ["normal", "anomaly"])
        ax.set_xlabel("predicted")
        ax.set_title(f"{n}\nP {m['precision']:.2f} · R {m['recall']:.2f} · F1 {m['f1']:.2f}",
                     fontsize=9)
        ax.grid(False)
    axes[0].set_ylabel("actual")
    fig.suptitle("Test confusion matrices (threshold tuned on train, out-of-fold F1)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "09_confusion_matrices.png")
    return fig


def plot_tradeoff(test, scores, results, names):
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4), sharey=True)
    y = test.anomaly.values
    for ax, n in zip(axes, names):
        s = scores[n]
        ts = np.unique(s)
        fa = np.array([((s >= t) & (y == 0)).sum() for t in ts])
        miss = np.array([((s < t) & (y == 1)).sum() for t in ts])
        ax.plot(fa, miss, color=LABEL_COLORS[MODEL_INFO[n][0]], lw=1.6)
        marks = [("tuned", "F1-tuned", "o")] + [
            (f"recall_{int(r * 100)}", f"recall ≥{int(r * 100)}% (train)", m)
            for r, m in zip(RECALL_TARGETS, ["s", "^", "D"])]
        for key, label, marker in marks:
            m = results[n][key]
            ax.scatter(m["fp"], m["fn"], marker=marker, s=45, color=INK, zorder=3,
                       label=f"{label}: {m['fp']} false alarms, {m['fn']} missed")
        ax.set_xlim(-2, 60)
        ax.set_ylim(-2, 60)
        ax.set_xlabel(f"False alarms (of {int((y == 0).sum())} normal segments)")
        ax.set_title(n, fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel(f"Missed anomalies (of {int(y.sum())})")
    fig.suptitle("The trade-off: every threshold is a point on the curve "
                 "(thresholds chosen on TRAIN, results on TEST)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "10_threshold_tradeoff.png")
    return fig


def plot_per_channel(channel_tables, names):
    chans = channel_tables[names[0]].index
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    y = np.arange(len(chans))
    w = 0.8 / len(names)
    for k, n in enumerate(names):
        t = channel_tables[n]
        c = [TRAIN, TEST, INK_2][k]
        axes[0].barh(y + (k - 1) * w, t.fn, w, color=c, label=n)
        axes[1].barh(y + (k - 1) * w, t.fp, w, color=c, label=n)
    base = channel_tables[names[0]]
    axes[0].set_yticks(y, [f"{ch}  ({a} anom. / {s})" + ("" if r else "  *")
                           for ch, a, s, r in zip(chans, base.anomalies, base.segments,
                                                  base.reliable)])
    axes[0].set_title("Missed anomalies per channel")
    axes[1].set_title("False alarms per channel")
    axes[1].legend(fontsize=8, loc="lower right")
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.text(0.01, 0.01, "* fewer than 5 test anomalies: too few to judge that channel",
             fontsize=7.5, color=INK_2)
    fig.suptitle("Test errors by channel (F1-tuned threshold)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "11_per_channel_errors.png")
    return fig


def plot_paper(ours: dict):
    pt = paper.table()
    rows = [(f"{r.model} (paper)", r.auc_pr, GRID if r.type == "unsupervised" else "#9db8dc")
            for r in pt.itertuples()]
    rows += [(f"{n} (ours)", ours[n], LABEL_COLORS[MODEL_INFO[n][0]]) for n in MODELS]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, 8.5))
    for i, (lab, v, c) in enumerate(rows):
        ax.barh(i, v, color=c, height=0.75)
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
    for tick, r in zip(ax.get_yticklabels(), rows):
        if "(ours)" in r[0]:
            tick.set_fontweight("bold")
            tick.set_color(INK)
    ax.set_xlim(0, 1.07)
    ax.set_xlabel("AUC-PR on the official test split")
    ax.set_title("Our models (bold) vs the 30 published baselines\n"
                 "(arXiv:2407.04730 Table 3; same test split)", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "12_vs_paper_baselines.png")
    return fig


# ---------------------------------------------------------------- main
def run():
    train, test = split()
    cols = model_input_columns()
    Xtr, ytr, Xte, yte = train[cols], train.anomaly, test[cols], test.anomaly

    scores, results, channels = {}, {}, {}
    for n in MODELS:
        model = joblib.load(model_path(n))
        s_test = model.score_samples(Xte)
        s_train = model.score_samples(Xtr)
        oof = oof_scores(n, Xtr, ytr)
        supervised = MODEL_INFO[n][0] == "full"
        thresholds = {"paper_style": 0.5 + 1e-12 if supervised
                      else float(np.nextafter(np.percentile(s_train, 80), np.inf)),
                      "tuned": f1_threshold(ytr, oof),
                      **{f"recall_{int(r * 100)}": recall_threshold(ytr, oof, r)
                         for r in RECALL_TARGETS}}
        results[n] = {k: metrics(yte, s_test, t) for k, t in thresholds.items()}
        results[n]["labels_used"] = MODEL_INFO[n][0]
        results[n]["bootstrap"] = bootstrap_ci(yte, s_test, thresholds["tuned"])
        scores[n] = s_test
        channels[n] = per_channel(test, s_test, thresholds["tuned"])

    # robustness: Random Forest without ANY length-related feature (strict set, step 2)
    strict = [c for c in OWN_FEATURES_NO_TIMING if c not in length_proxies(train)]
    rf_strict = make_pipeline(True).fit(train[strict + ["channel"]], ytr)
    s_strict = rf_strict.predict_proba(test[strict + ["channel"]])[:, 1]
    length = test["len"].values

    best = max(MODELS, key=lambda n: results[n]["tuned"]["auc_pr"])
    focus = ["Random Forest", "Autoencoder", "Isolation Forest"]
    plot_pr_curves(test, scores, length)
    plot_confusions(results, ["Random Forest", "XGBoost", "Autoencoder", "Isolation Forest"])
    plot_tradeoff(test, scores, results, ["Random Forest", "Autoencoder"])
    plot_per_channel(channels, focus)
    plot_paper({n: results[n]["tuned"]["auc_pr"] for n in MODELS})

    pd.DataFrame({"segment": test.index, "channel": test.channel.values,
                  "anomaly": yte.values, **{n: scores[n] for n in MODELS}}
                 ).to_csv(REPORTS / "test_scores.csv", index=False)
    rnd = lambda d: {k: (float(v) if isinstance(v, float) else v) for k, v in d.items()}  # noqa: E731
    out = {
        "protocol": "models fitted on full train (step 3); thresholds chosen on train only; "
                    "test labels used only for these numbers",
        "test_set": {"segments": int(len(test)), "anomalies": int(yte.sum())},
        "results": {n: {k: (rnd(v) if isinstance(v, dict) and "auc_pr" in v else v)
                        for k, v in r.items()} for n, r in results.items()},
        "best_by_auc_pr": best,
        "robustness": {
            "random_forest_strict_no_length_features": {
                "n_features": len(strict) + 3,
                "auc_pr": float(average_precision_score(yte, s_strict)),
                "auc_roc": float(roc_auc_score(yte, s_strict))},
            "iforest_on_provided_features_reproduced": reproduce_paper_iforest(),
            "segment_length_alone": {"auc_pr": float(average_precision_score(yte, length)),
                                     "auc_roc": float(roc_auc_score(yte, length))}},
        "per_channel_tuned": {n: channels[n].reset_index().to_dict(orient="records")
                              for n in focus},
        "paper_baselines": {"source": paper.SOURCE,
                            "best_supervised": "FCNN", "best_supervised_auc_pr": 0.979,
                            "best_unsupervised": "MO-GAAL", "best_unsupervised_auc_pr": 0.779,
                            "iforest_auc_pr": 0.347},
    }
    with open(REPORTS / "test_metrics.json", "w") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return out, channels


def summary_table(out: dict, threshold: str = "tuned") -> pd.DataFrame:
    rows = []
    for n, r in out["results"].items():
        m = r[threshold]
        rows.append({"model": n, "labels": r["labels_used"], **{
            k: m[k] for k in ["auc_pr", "auc_roc", "f1", "precision", "recall", "mcc",
                              "fp", "fn"]},
            "auc_pr_95ci": r["bootstrap"]["auc_pr_95ci"]})
    return pd.DataFrame(rows).set_index("model")


if __name__ == "__main__":
    out, ch = run()
    pd.set_option("display.width", 200)
    for th in ["paper_style", "tuned"]:
        print(f"\n== threshold: {th} ==")
        print(summary_table(out, th).round(3).to_string())
    for n, r in out["results"].items():
        print(n, {k: (r[k]["fp"], r[k]["fn"]) for k in r if k.startswith("recall")})
    print("\nrobustness:", json.dumps(out["robustness"], indent=1))
    print("\nper channel RF:\n", ch["Random Forest"].to_string())
    print("\nper channel AE:\n", ch["Autoencoder"].to_string())
