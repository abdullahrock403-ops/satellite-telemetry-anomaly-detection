"""Step 3 - train every model, compare them with cross-validation on TRAIN, save them.

Protocol (the same as step 2, so numbers are comparable):
  * official train split only; RepeatedStratifiedKFold(5 folds x 3 repeats, seed 2137)
  * every model sees exactly the same 15 folds -> paired, fold-by-fold comparison
  * each pipeline is re-fitted from scratch inside every fold (no leakage)
The test split is still untouched; it is used once, in step 4.

After CV, each model is fitted on the full training split and saved to models/.

Run:  python -m src.train
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from src.data import ROOT, SEED
from src.feature_eval import load_all
from src.models import MODEL_INFO, make_model, model_input_columns, uses_labels
from src.viz import ANOMALY, INK_2, TEST, TRAIN, plt

FIG = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
LABEL_COLORS = {"none": INK_2, "normal only": TEST, "full": TRAIN}
UNSUPERVISED = [n for n, (lab, _) in MODEL_INFO.items() if lab != "full"]


def model_path(name: str):
    return MODELS / f"{name.split(' (')[0].lower().replace(' ', '_')}.joblib"


def load_train() -> tuple[pd.DataFrame, pd.Series]:
    df = load_all()
    train = df[df.train == 1]
    return train[model_input_columns()], train["anomaly"]


def cv_model(name: str, X: pd.DataFrame, y: pd.Series, **kw) -> dict:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    roc, pr, secs = [], [], []
    for tr, va in cv.split(X, y):
        t0 = time.perf_counter()
        model = make_model(name, **kw).fit(X.iloc[tr], y.iloc[tr])
        secs.append(time.perf_counter() - t0)
        s = model.score_samples(X.iloc[va])
        roc.append(roc_auc_score(y.iloc[va], s))
        pr.append(average_precision_score(y.iloc[va], s))
    return {"labels_used": uses_labels(name),
            "roc_auc_mean": float(np.mean(roc)), "roc_auc_std": float(np.std(roc)),
            "pr_auc_mean": float(np.mean(pr)), "pr_auc_std": float(np.std(pr)),
            "fit_seconds_per_fold": float(np.mean(secs)),
            "pr_auc_folds": [round(v, 5) for v in pr]}


def paired(res: dict, a: str, b: str) -> dict:
    d = np.array(res[a]["pr_auc_folds"]) - np.array(res[b]["pr_auc_folds"])
    return {"a": a, "b": b, "mean_pr_auc_gain": float(d.mean()),
            "folds_a_better": int((d > 0).sum()), "folds_tied": int((d == 0).sum()),
            "n_folds": int(len(d))}


def plot_cv(res: dict, length_only_pr: float, base_rate: float):
    names = list(res)[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for i, n in enumerate(names):
        r = res[n]
        color = LABEL_COLORS[r["labels_used"]]
        ax.barh(i, r["pr_auc_mean"], 0.6, color=color, alpha=0.35)
        ax.scatter(r["pr_auc_folds"], np.full(15, i) + np.linspace(-0.2, 0.2, 15),
                   s=9, color=color, zorder=3)
        ax.text(1.01, i, f"{r['pr_auc_mean']:.3f} ± {r['pr_auc_std']:.3f}", va="center",
                fontsize=8, color=INK_2)
    ax.set_yticks(range(len(names)),
                  [f"{n}  [{res[n]['labels_used']}]" for n in names])
    ax.axvline(base_rate, color=INK_2, lw=0.8, ls=":")
    ax.axvline(length_only_pr, color=ANOMALY, lw=0.8, ls="--")
    ax.text(base_rate + 0.005, -0.75, "random", fontsize=7, color=INK_2)
    ax.text(length_only_pr + 0.005, -0.75, "segment length alone", fontsize=7, color=ANOMALY)
    ax.set_ylim(-1, len(names) - 0.4)
    ax.set_xlim(0, 1.17)
    ax.set_xlabel("PR-AUC (dots = the 15 CV folds, bar = mean)")
    ax.set_title("Models compared with 5-fold CV x 3 on the train split  "
                 "[labels used in training]", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "07_model_cv_comparison.png")
    return fig


def run(save: bool = True):
    X, y = load_train()
    res = {n: cv_model(n, X, y) for n in MODEL_INFO}

    # design check: do unsupervised models really do better on scale-free inputs?
    design = {n: {"scale_free_28": res[n]["pr_auc_mean"],
                  "all_35": cv_model(n, X, y, scale_free=False)["pr_auc_mean"]}
              for n in ["Z-score", "IQR (robust z-score)", "Isolation Forest"]}

    best_unsup = max(UNSUPERVISED, key=lambda n: res[n]["pr_auc_mean"])
    comparisons = [paired(res, "XGBoost", "Random Forest"),
                   paired(res, "Random Forest", best_unsup),
                   paired(res, "Autoencoder", "Isolation Forest"),
                   paired(res, "IQR (robust z-score)", "Z-score")]
    step2 = json.load(open(REPORTS / "feature_comparison.json"))
    length_only = step2["feature_set_cv"]["Length only (shortcut baseline)"]["pr_auc_mean"]
    plot_cv(res, length_only, float(y.mean()))

    if save:
        MODELS.mkdir(exist_ok=True)
        for n in MODEL_INFO:
            model = make_model(n).fit(X, y)
            joblib.dump(model, model_path(n))

    out = {"protocol": "Each pipeline re-fitted inside RepeatedStratifiedKFold(5x3, seed 2137) "
                       "on the official train split; test split untouched",
           "features": "step-2 set 'Own, no timing'; unsupervised models drop raw-unit stats",
           "cv": res, "paired_fold_comparisons": comparisons,
           "best_unsupervised": best_unsup,
           "design_check_unsupervised_inputs_pr_auc": design,
           "reference_length_only_pr_auc": length_only,
           "reference_random_pr_auc": float(y.mean())}
    with open(REPORTS / "model_cv.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    out = run()
    table = pd.DataFrame(out["cv"]).T.drop(columns="pr_auc_folds")
    print(table.to_string())
    print("\nPaired:")
    for c in out["paired_fold_comparisons"]:
        print(f"  {c['a']} vs {c['b']}: {c['mean_pr_auc_gain']:+.4f}, "
              f"{c['folds_a_better']}/{c['n_folds']} folds")
    print("\nDesign check:", json.dumps(out["design_check_unsupervised_inputs_pr_auc"], indent=1))
