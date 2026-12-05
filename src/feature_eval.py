"""Step 2 - compare feature sets WITHOUT touching the test set.

All comparisons use repeated stratified 5-fold cross-validation on the official TRAIN split
(5 folds x 3 repeats). The test split is reserved for the final evaluation in step 4, so
choices made here cannot overfit to it.

The same model is used for every feature set (Random Forest, fixed seed), so differences
come from the features, not the model. Per-fold preprocessing (ChannelAmplitude) is inside a
Pipeline, so it is re-fitted on each training fold.

Run:  python -m src.feature_eval
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.data import PROVIDED_FEATURES, ROOT, SEED, load_features, load_segments
from src.features import (CHANNEL_FEATURES, FEATURE_GROUPS, OWN_FEATURES,
                          OWN_FEATURES_NO_TIMING, ChannelAmplitude, build_feature_table)
from src.viz import ANOMALY, INK_2, NORMAL, TEST, TRAIN, plt

FIG = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
PROVIDED_ONLY = [c for c in PROVIDED_FEATURES if c not in OWN_FEATURES and c != "duration"]
LENGTH_PROXY_RHO = 0.5  # |Spearman| with segment length above this = possible length proxy


def load_all() -> pd.DataFrame:
    """Own features + the authors' provided features, one row per segment."""
    own = build_feature_table(load_segments())
    prov = load_features()[PROVIDED_FEATURES].add_prefix("p_")
    return own.join(prov)


def length_proxies(train: pd.DataFrame) -> list[str]:
    """Own non-timing features with |Spearman rho| > 0.5 vs segment length (train only)."""
    return [c for c in OWN_FEATURES_NO_TIMING
            if abs(np.nan_to_num(spearmanr(train[c], train["len"]).statistic)) > LENGTH_PROXY_RHO]


def feature_sets(train: pd.DataFrame) -> dict:
    p = lambda cols: [f"p_{c}" for c in cols]  # noqa: E731
    strict = [c for c in OWN_FEATURES_NO_TIMING if c not in length_proxies(train)]
    return {
        "Length only (shortcut baseline)": (p(["len"]), False),
        "Provided (authors, 18)": (p(PROVIDED_FEATURES), False),
        f"Own, all ({len(OWN_FEATURES) + 3})": (OWN_FEATURES, True),
        f"Own, no timing ({len(OWN_FEATURES_NO_TIMING) + 3})": (OWN_FEATURES_NO_TIMING, True),
        f"Own, no timing, no length proxies ({len(strict) + 3})": (strict, True),
        f"Own + provided ({len(OWN_FEATURES) + 3 + len(PROVIDED_ONLY)})":
            (OWN_FEATURES + p(PROVIDED_ONLY), True),
    }


def make_pipeline(use_channel: bool, keep_raw: bool = True) -> Pipeline:
    steps = [("channel", ChannelAmplitude(keep_raw=keep_raw))] if use_channel else []
    steps.append(("rf", RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED)))
    return Pipeline(steps)


def cv_score(df: pd.DataFrame, cols: list, use_channel: bool, keep_raw: bool = True) -> dict:
    X = df[cols + (["channel"] if use_channel else [])]
    y = df["anomaly"]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    r = cross_validate(make_pipeline(use_channel, keep_raw), X, y, cv=cv,
                       scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"}, n_jobs=1)
    return {"roc_auc_mean": float(r["test_roc_auc"].mean()),
            "roc_auc_std": float(r["test_roc_auc"].std()),
            "pr_auc_mean": float(r["test_pr_auc"].mean()),
            "pr_auc_std": float(r["test_pr_auc"].std()),
            "pr_auc_folds": r["test_pr_auc"].round(5).tolist()}


def paired(results: pd.DataFrame, a: str, b: str) -> dict:
    """Fold-by-fold PR-AUC comparison (same CV splits for every feature set)."""
    d = np.array(results.loc[a, "pr_auc_folds"]) - np.array(results.loc[b, "pr_auc_folds"])
    return {"a": a, "b": b, "mean_pr_auc_gain": float(d.mean()),
            "folds_a_better": int((d > 0).sum()), "folds_tied": int((d == 0).sum()),
            "n_folds": int(len(d))}


def univariate(train: pd.DataFrame) -> pd.DataFrame:
    """Per-feature separation on TRAIN: ROC-AUC of the feature alone (direction-free)."""
    rows = []
    for c in OWN_FEATURES:
        auc = roc_auc_score(train.anomaly, train[c])
        rho = spearmanr(train[c], train["len"]).statistic
        group = next(g for g, fs in FEATURE_GROUPS.items() if c in fs)
        rows.append({"feature": c, "group": group, "auc": max(auc, 1 - auc),
                     "higher_means": "anomaly" if auc >= 0.5 else "normal",
                     "spearman_with_len": float(np.nan_to_num(rho))})
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)


def group_ablation(train: pd.DataFrame) -> pd.DataFrame:
    """CV PR-AUC when each feature group is removed from the 'own, all' set."""
    base = cv_score(train, OWN_FEATURES, True)["pr_auc_mean"]
    rows = []
    for g, fs in FEATURE_GROUPS.items():
        cols = [c for c in OWN_FEATURES if c not in fs]
        if g == "stats_raw":  # channel ratios still need range/std/mean as inputs
            r = cv_score(train, cols + ["range", "std", "mean"], True, keep_raw=False)
        else:
            r = cv_score(train, cols, True)
        rows.append({"group_removed": g, "n_features": len(fs),
                     "pr_auc": r["pr_auc_mean"], "change": r["pr_auc_mean"] - base})
    rows.append({"group_removed": "channel amplitude", "n_features": 3,
                 "pr_auc": (v := cv_score(train, OWN_FEATURES, False)["pr_auc_mean"]),
                 "change": v - base})
    return pd.DataFrame(rows).sort_values("change").reset_index(drop=True)


def plot_comparison(results: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    names = list(results.index)[::-1]
    y = np.arange(len(names))
    r = results.loc[names]
    ax.barh(y + 0.18, r.roc_auc_mean, 0.34, xerr=r.roc_auc_std, color=TRAIN,
            label="ROC-AUC", error_kw={"lw": 1, "ecolor": INK_2})
    ax.barh(y - 0.18, r.pr_auc_mean, 0.34, xerr=r.pr_auc_std, color=TEST,
            label="PR-AUC", error_kw={"lw": 1, "ecolor": INK_2})
    for i, (a, sa, b, sb) in enumerate(zip(r.roc_auc_mean, r.roc_auc_std,
                                           r.pr_auc_mean, r.pr_auc_std)):
        ax.text(a + sa + 0.015, i + 0.18, f"{a:.3f}", va="center", fontsize=8, color=INK_2)
        ax.text(b + sb + 0.015, i - 0.18, f"{b:.3f}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1.12)
    ax.axvline(0.2014, color=INK_2, lw=0.8, ls=":")
    ax.set_ylim(-1.0, len(names) - 0.4)
    ax.text(0.205, -0.8, "PR-AUC of random guessing (20%)", fontsize=7, color=INK_2)
    ax.set_title("Feature sets compared (Random Forest, 5-fold CV x 3 on train, mean ± std)",
                 pad=24)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "05_feature_set_comparison.png")
    return fig


def plot_univariate(uni: pd.DataFrame, top: int = 20):
    u = uni.head(top).iloc[::-1]
    proxy = u.spearman_with_len.abs() > LENGTH_PROXY_RHO
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(u.feature, u.auc - 0.5, left=0.5, color=np.where(proxy, ANOMALY, NORMAL), height=0.7)
    for i, (a, rho) in enumerate(zip(u.auc, u.spearman_with_len)):
        ax.text(a + 0.005, i, f"{a:.2f}  (ρ len {rho:+.2f})", va="center", fontsize=7.5,
                color=INK_2)
    ax.set_xlim(0.5, 1.02)
    ax.set_xlabel("ROC-AUC of the feature alone (train split)")
    ax.set_title(f"Top {top} own features: red = strongly tied to segment length "
                 f"(|ρ| > {LENGTH_PROXY_RHO})", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "06_univariate_feature_strength.png")
    return fig


def run():
    df = load_all()
    train = df[df.train == 1]
    results = pd.DataFrame({name: cv_score(train, cols, ch)
                            for name, (cols, ch) in feature_sets(train).items()}).T
    names = list(results.index)
    comparisons = [paired(results, names[2], names[1]),   # own all vs provided
                   paired(results, names[3], names[1]),   # own no timing vs provided
                   paired(results, names[4], names[1]),   # strict vs provided
                   paired(results, names[2], names[3]),   # own all vs own no timing
                   paired(results, names[3], names[4]),   # no timing vs strict
                   paired(results, names[5], names[2])]   # combined vs own all
    uni = univariate(train)
    abl = group_ablation(train)
    plot_comparison(results)
    plot_univariate(uni)
    out = {
        "protocol": "RandomForest(500 trees, seed 2137), RepeatedStratifiedKFold(5x3) on the "
                    "official train split only; test split untouched",
        "n_train_segments": int(len(train)),
        "feature_set_cv": results.drop(columns="pr_auc_folds").round(4).to_dict(orient="index"),
        "paired_fold_comparisons": comparisons,
        "chosen_feature_set": names[3],
        "why_chosen": "Same accuracy as 'own, all' but without length/timing features, "
                      "so the model cannot exploit how segments were cut. The stricter set "
                      "(also without features correlated with length) loses only ~0.002 "
                      "PR-AUC and still beats the provided features in every fold, so the "
                      "gain does not come from segment length.",
        "group_ablation_pr_auc": abl.round(4).to_dict(orient="records"),
        "univariate_train": uni.round(4).to_dict(orient="records"),
        "length_proxies_removed_in_strict_set": length_proxies(train),
    }
    with open(REPORTS / "feature_comparison.json", "w") as f:
        json.dump(out, f, indent=2)
    return results, uni, abl, comparisons


if __name__ == "__main__":
    res, uni, abl, comp = run()
    print(res.drop(columns="pr_auc_folds").round(3).to_string())
    print("\nPaired fold comparisons:")
    for c in comp:
        print(f"  {c['a']}  vs  {c['b']}: gain {c['mean_pr_auc_gain']:+.4f}, "
              f"better in {c['folds_a_better']}/{c['n_folds']} folds (ties {c['folds_tied']})")
    print("\nGroup ablation (own, all):\n", abl.round(4).to_string())
    print("\nTop univariate:\n", uni.head(12).round(3).to_string())
