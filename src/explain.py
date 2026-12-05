"""Step 5 - why do the models decide what they decide?

Three views, on the TEST split, using the models saved in step 3:
  1. Global (Random Forest, XGBoost): mean |SHAP| per feature and per feature group, plus
     permutation importance as an independent cross-check (SHAP explains the model's
     output; permutation importance measures how much test PR-AUC depends on a feature).
  2. Local: for single segments (caught anomalies, every missed anomaly and every false alarm
     of the Random Forest) the raw signal next to the features that pushed the score up or down.
  3. Autoencoder: which features it rebuilds worst on anomalies. Its anomaly score is the
     mean of these per-feature errors, so they are its explanation.

Run:  python -m src.explain
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr

from src.data import ROOT, SEED, load_segments
from src.evaluate import split
from src.feature_eval import length_proxies
from src.features import CHANNEL_FEATURES, FEATURE_GROUPS
from src.models import model_input_columns
from src.train import model_path
from src.viz import ANOMALY, INK, INK_2, NORMAL, TEST, TRAIN, plt

FIG = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
GROUP = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
GROUP.update({c: "channel amplitude" for c in CHANNEL_FEATURES})
GROUP_COLORS = {"jumps": "#2a78d6", "zeros_flat": "#eb6834", "frequency": "#7a5cc4",
                "peaks": "#1b9e77", "stats_raw": "#8c8c8c", "shape": "#c9a227",
                "channel amplitude": "#d6392e", "timing": "#000000"}


def tree_shap(name: str, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values (contribution to P(anomaly) for RF, to log-odds for XGBoost)."""
    pipe = joblib.load(model_path(name))
    Xt = pipe[:-1].transform(X)
    sv = shap.TreeExplainer(pipe[-1].model_).shap_values(Xt)
    sv = np.asarray(sv)
    if sv.ndim == 3:                                  # (n, features, classes)
        sv = sv[..., 1]
    return pd.DataFrame(sv, index=X.index, columns=Xt.columns), Xt


def importance_table(sv: pd.DataFrame) -> pd.DataFrame:
    imp = sv.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"mean_abs_shap": imp, "share": imp / imp.sum(),
                         "group": imp.index.map(GROUP)})


def group_share(imp: pd.DataFrame) -> pd.Series:
    return imp.groupby("group").share.sum().sort_values(ascending=False)


def perm_importance(name: str, X, y) -> pd.Series:
    """Drop in test PR-AUC when one input column is shuffled (10 repeats)."""
    pipe = joblib.load(model_path(name))
    Xt = pipe[:-1].transform(X)
    est = pipe[-1].model_
    r = permutation_importance(est, Xt, y, scoring="average_precision", n_repeats=10,
                               random_state=SEED, n_jobs=1)
    return pd.Series(r.importances_mean, Xt.columns).sort_values(ascending=False)


def ae_feature_errors(X: pd.DataFrame) -> pd.DataFrame:
    import torch
    pipe = joblib.load(model_path("Autoencoder"))
    Xt = pipe[:-1].transform(X)
    det = pipe[-1]
    Z = torch.tensor(det.qt_.transform(Xt.values), dtype=torch.float32)
    det.net_.eval()
    with torch.no_grad():
        err = ((det.net_(Z) - Z) ** 2).numpy()
    return pd.DataFrame(err, index=X.index, columns=Xt.columns)


# ---------------------------------------------------------------- figures
def plot_global(imp_rf, imp_xgb, top=15):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    t = imp_rf.head(top).iloc[::-1]
    ax.barh(t.index, t.share, color=[GROUP_COLORS[g] for g in t.group])
    for i, v in enumerate(t.share):
        ax.text(v + 0.002, i, f"{v:.1%}", va="center", fontsize=7.5, color=INK_2)
    ax.set_xlabel("Share of total mean |SHAP|")
    ax.set_title(f"Random Forest: top {top} features", fontsize=10)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    g_rf, g_xgb = group_share(imp_rf), group_share(imp_xgb)
    order = g_rf.index[::-1]
    y = np.arange(len(order))
    ax.barh(y + 0.2, g_rf[order], 0.38, color=[GROUP_COLORS[g] for g in order],
            label="Random Forest")
    ax.barh(y - 0.2, g_xgb.reindex(order).fillna(0), 0.38,
            color=[GROUP_COLORS[g] for g in order], alpha=0.45, label="XGBoost (lighter)")
    for i, g in enumerate(order):
        ax.text(g_rf[g] + 0.005, i + 0.2, f"{g_rf[g]:.0%}", va="center", fontsize=7.5,
                color=INK_2)
        ax.text(g_xgb.get(g, 0) + 0.005, i - 0.2, f"{g_xgb.get(g, 0):.0%}", va="center",
                fontsize=7.5, color=INK_2)
    ax.set_yticks(y, order)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("By feature group (no timing features in the model)", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.suptitle("What the supervised models rely on (SHAP, test split)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "13_shap_global.png")
    return fig


def plot_beeswarm(sv, Xt):
    np.random.seed(SEED)              # shap jitters the dots randomly; fixed for identical images
    plt.figure()
    shap.summary_plot(sv.values, Xt, max_display=15, show=False, plot_size=(8, 6))
    fig = plt.gcf()
    fig.axes[0].set_title("Random Forest: how each feature value moves P(anomaly)", fontsize=10)
    fig.savefig(FIG / "14_shap_beeswarm.png")
    return fig


def plot_local(cases: pd.DataFrame, sv: pd.DataFrame, Xt: pd.DataFrame, segments):
    by_id = dict(tuple(segments.groupby("segment")))
    n = len(cases)
    fig, axes = plt.subplots(n, 2, figsize=(11.5, 1.9 * n),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    for r, (sid, c) in enumerate(cases.iterrows()):
        s = by_id[sid]
        ax = axes[r, 0]
        ax.plot(np.arange(len(s)), s.value.values,
                color=ANOMALY if c.anomaly else NORMAL, lw=1.2)
        ax.set_title(f"{c.case} · segment {sid} · {c.channel} · truth: "
                     f"{'anomaly' if c.anomaly else 'normal'} · P(anomaly) {c.score:.2f}",
                     fontsize=8)
        ax.tick_params(labelsize=7)
        ax = axes[r, 1]
        contrib = sv.loc[sid].reindex(sv.loc[sid].abs().sort_values(ascending=False).index)[:6]
        contrib = contrib.iloc[::-1]
        ax.barh([f"{f} = {Xt.loc[sid, f]:.3g}" for f in contrib.index], contrib.values,
                color=[ANOMALY if v > 0 else NORMAL for v in contrib.values])
        ax.axvline(0, color=INK, lw=0.6)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", visible=False)
    axes[0, 1].set_title("top SHAP contributions (red = towards anomaly)", fontsize=8)
    fig.suptitle("Random Forest, single test segments: caught, missed and false alarms",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(FIG / "15_shap_local_cases.png")
    return fig


def plot_ae(err: pd.DataFrame, y: pd.Series, top=12):
    ratio = (err[y == 1].mean() / err[y == 0].mean()).sort_values(ascending=False)
    t = ratio.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(t.index, t.values, color=[GROUP_COLORS[GROUP[f]] for f in t.index])
    for i, v in enumerate(t.values):
        ax.text(v + 0.1, i, f"{v:.1f}×", va="center", fontsize=7.5, color=INK_2)
    ax.axvline(1, color=INK_2, lw=0.8, ls=":")
    ax.set_xlim(0, t.values.max() * 1.12)
    ax.set_xlabel("Reconstruction error on anomalies ÷ on normal segments (test)")
    ax.set_title("Autoencoder: which features it fails to rebuild on anomalies", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "16_autoencoder_feature_errors.png")
    return fig, ratio


# ---------------------------------------------------------------- main
def run():
    train, test = split()
    X, y = test[model_input_columns()], test.anomaly
    metrics = json.load(open(REPORTS / "test_metrics.json"))["results"]

    sv_rf, Xt = tree_shap("Random Forest", X)
    sv_xgb, _ = tree_shap("XGBoost", X)
    imp_rf, imp_xgb = importance_table(sv_rf), importance_table(sv_xgb)
    perm = perm_importance("Random Forest", X, y)
    common = imp_rf.index
    rank_agreement = spearmanr(imp_rf.mean_abs_shap[common], perm[common]).statistic
    proxies = length_proxies(train)
    proxy_share = float(imp_rf.loc[imp_rf.index.isin(proxies), "share"].sum())

    # local cases: every RF error at the F1-tuned threshold + two caught anomalies
    t = metrics["Random Forest"]["tuned"]["threshold"]
    score = joblib.load(model_path("Random Forest")).score_samples(X)
    d = test[["channel", "anomaly"]].assign(score=score, pred=(score >= t).astype(int))
    missed = d[(d.anomaly == 1) & (d.pred == 0)].assign(case="MISSED")
    false = d[(d.anomaly == 0) & (d.pred == 1)].assign(case="FALSE ALARM")
    caught = (d[(d.anomaly == 1) & (d.pred == 1)].sort_values("score", ascending=False)
              .groupby("channel").head(1).head(2).assign(case="CAUGHT"))
    cases = pd.concat([caught, missed, false])

    err = ae_feature_errors(X)
    segments = load_segments()
    plot_global(imp_rf, imp_xgb)
    plot_beeswarm(sv_rf, Xt)
    plot_local(cases, sv_rf, Xt, segments)
    _, ae_ratio = plot_ae(err, y)

    # the 3 CADC0892 anomalies the autoencoder missed (step 4): what does each model see?
    t_ae = metrics["Autoencoder"]["tuned"]["threshold"]
    ae_score = err.mean(axis=1)
    c892 = d[(d.channel == "CADC0892") & (d.anomaly == 1)].assign(ae_score=ae_score)
    ae_missed = c892[c892.ae_score < t_ae].index
    cadc0892 = {int(s): {
        "rf_p_anomaly": round(float(d.loc[s, "score"]), 3),
        "ae_score": round(float(ae_score[s]), 3), "ae_threshold": round(t_ae, 3),
        "rf_top_shap": sv_rf.loc[s].sort_values(ascending=False).head(3).round(3).to_dict(),
        "ae_top_errors": err.loc[s].sort_values(ascending=False).head(3).round(2).to_dict(),
        "max_jump": round(float(test.loc[s, "max_jump"]), 3)} for s in ae_missed}
    normal_jump = train[(train.anomaly == 0)].max_jump

    sv_rf.to_csv(REPORTS / "shap_test_random_forest.csv")
    out = {
        "random_forest_top_features": imp_rf.head(10).round(4).reset_index(
            names="feature").to_dict(orient="records"),
        "group_share_random_forest": group_share(imp_rf).round(3).to_dict(),
        "group_share_xgboost": group_share(imp_xgb).round(3).to_dict(),
        "permutation_importance_rf_top10": perm.head(10).round(4).to_dict(),
        "shap_vs_permutation_rank_spearman": round(float(rank_agreement), 3),
        "length_proxy_features_share_of_shap": round(proxy_share, 3),
        "length_proxy_features": proxies,
        "local_cases": [{"segment": int(s), **{k: (v if isinstance(v, str) else
                                                    round(float(v), 3))
                                               for k, v in r[["case", "channel", "anomaly",
                                                              "score"]].items()},
                         "top_shap": sv_rf.loc[s].abs().sort_values(ascending=False)
                         .head(3).index.tolist()} for s, r in cases.iterrows()],
        "autoencoder_error_ratio_top10": ae_ratio.head(10).round(2).to_dict(),
        "cadc0892_autoencoder_misses": cadc0892,
        "normal_train_share_max_jump_ge_0.35": round(float((normal_jump >= 0.35).mean()), 3),
    }
    with open(REPORTS / "explainability.json", "w") as f:
        json.dump(out, f, indent=2)
    return out, imp_rf, perm, cases


if __name__ == "__main__":
    out, imp, perm, cases = run()
    print(imp.head(12).round(4).to_string())
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("random_forest_top_features", "local_cases")}, indent=1))
    print(cases.to_string())
