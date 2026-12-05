"""Satellite telemetry anomaly detection: interactive dashboard.

Reads only the frozen files in app/data/ (built by `python -m src.app_data`), so every number
shown here is identical to the numbers in reports/ and the README.

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from logic import confusion, status

DATA = Path(__file__).parent / "data"
MODELS = ["Random Forest", "XGBoost", "Autoencoder", "Isolation Forest",
          "IQR (robust z-score)", "Z-score"]
LABELS = {"Random Forest": "full labels", "XGBoost": "full labels",
          "Autoencoder": "normal data only", "Isolation Forest": "no labels",
          "IQR (robust z-score)": "no labels", "Z-score": "no labels"}
RULES = {"tuned": "F1-tuned on train (out-of-fold)",
         "recall_95": "Catch ≥95% of anomalies (set on train)",
         "recall_99": "Catch ≥99% of anomalies (set on train)",
         "paper_style": "Benchmark rule (p > 0.5 / contamination 20%)",
         "custom": "Custom (slider)"}
STATUS_COLORS = {"caught anomaly": "#d6392e", "missed anomaly": "#7a1f1a",
                 "false alarm": "#eb6834", "normal": "#2a78d6", "train (not scored)": "#c8c8c8"}
REPO = "https://github.com/abdullahrock403-ops/satellite-telemetry-anomaly-detection"

st.set_page_config(page_title="Satellite telemetry anomaly detection", layout="wide")
alt.data_transformers.disable_max_rows()


@st.cache_data
def load():
    meta = pd.read_parquet(DATA / "segments.parquet")
    signal = pd.read_parquet(DATA / "signal.parquet")
    shap = pd.read_parquet(DATA / "shap_random_forest.parquet").set_index("segment")
    metrics = json.loads((DATA / "test_metrics.json").read_text())
    cv = json.loads((DATA / "model_cv.json").read_text())
    expl = json.loads((DATA / "explainability.json").read_text())
    paper = pd.DataFrame(json.loads((DATA / "paper_baselines.json").read_text()))
    return meta, signal, shap, metrics, cv, expl, paper


meta, signal, shap, metrics, cv, expl, paper = load()
test = meta[meta.train == 0]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Model", MODELS, key="model", help="All scores are on the official TEST split.")
    st.caption(f"Training used: **{LABELS[model]}**")
    rule = st.radio("Alarm threshold", list(RULES), format_func=RULES.get, key="rule")
    s_test = test[model].to_numpy()
    lo, hi = float(np.min(s_test)), float(np.max(s_test))
    if rule == "custom":
        default = metrics["results"][model]["tuned"]["threshold"]
        threshold = st.slider("Threshold (model score)", lo, hi, float(np.clip(default, lo, hi)),
                              (hi - lo) / 500, format="%.4f")
    else:
        threshold = metrics["results"][model][rule]["threshold"]
        st.caption(f"Threshold = `{threshold:.4g}`, chosen from training data only.")
    channel = st.selectbox("Channel", sorted(meta.channel.unique()), key="channel")
    show_train = st.checkbox("Also draw training segments (grey, not scored)", value=False)
    st.divider()
    st.caption(f"[Code and full report on GitHub]({REPO})")

meta = meta.assign(score=meta[model])
meta["status"] = [status(r.train, r.anomaly, r.score, threshold) for r in meta.itertuples()]
c = confusion(test.anomaly.to_numpy(), s_test, threshold)

# ---------------------------------------------------------------- header
st.title("🛰️ Satellite telemetry anomaly detection")
st.markdown(
    "ESA **OPS-SAT** CubeSat telemetry ([OPSSAT-AD benchmark](https://zenodo.org/records/15108715)). "
    "Each segment of a sensor signal is scored by a model, and segments above the threshold raise an "
    "alarm. Everything shown is on the **official test split** (529 segments, 113 anomalies), which "
    "was never used for training or for choosing thresholds.")

k = st.columns(5)
k[0].metric("Anomalies caught", f"{c['tp']} / {c['tp'] + c['fn']}")
k[1].metric("Missed anomalies", c["fn"])
k[2].metric("False alarms", f"{c['fp']} / {c['fp'] + c['tn']}")
k[3].metric("Precision", f"{c['precision']:.1%}")
k[4].metric("Recall", f"{c['recall']:.1%}")

tab_mon, tab_seg, tab_cmp, tab_about = st.tabs(
    ["📡 Channel monitor", "🔍 Segment inspector", "📊 Model comparison", "ℹ️ About"])

# ---------------------------------------------------------------- channel monitor
with tab_mon:
    m_ch = meta[meta.channel == channel]
    if not show_train:
        m_ch = m_ch[m_ch.train == 0]
    sig = (signal.merge(m_ch[["segment", "status", "score", "anomaly", "start"]], on="segment")
           .sort_values(["start", "timestamp"]).reset_index(drop=True))
    sig["position"] = sig.index  # segments placed end to end: gaps between them removed
    t_ch = m_ch[m_ch.train == 0]
    cc = confusion(t_ch.anomaly.to_numpy(), t_ch.score.to_numpy(), threshold)
    st.subheader(f"{channel}: {len(t_ch)} test segments, {int(t_ch.anomaly.sum())} anomalies")
    if t_ch.anomaly.sum() == 0:
        st.info("This channel has no anomalies in the test set, so any alarm here is a false alarm.")
    elif t_ch.anomaly.sum() < 5:
        st.warning("Fewer than 5 test anomalies in this channel: too few to judge it on its own.")
    st.caption(f"In this channel: {cc['tp']} caught · {cc['fn']} missed · {cc['fp']} false alarms. "
               "Segments are drawn end to end (time gaps removed; hover for the real time). "
               "Drag to pan, scroll to zoom.")
    order = [s for s in STATUS_COLORS if s in set(sig.status)]
    chart = (alt.Chart(sig).mark_line(strokeWidth=1.3).encode(
        x=alt.X("position:Q", title="samples, segments placed end to end"),
        y=alt.Y("value:Q", title="sensor value", scale=alt.Scale(zero=False)),
        detail="segment:N",
        color=alt.Color("status:N", title=None,
                        scale=alt.Scale(domain=order, range=[STATUS_COLORS[s] for s in order]),
                        legend=alt.Legend(orient="top")),
        tooltip=["segment:N", "status:N", alt.Tooltip("score:Q", format=".3f"),
                 alt.Tooltip("timestamp:T", format="%Y-%m-%d %H:%M:%S")])
             .properties(height=380).interactive(bind_y=False))
    st.altair_chart(chart, use_container_width=True)

    table = (t_ch[["segment", "start", "n_points", "anomaly", "score", "status"]]
             .sort_values("score", ascending=False)
             .rename(columns={"anomaly": "truth (1 = anomaly)", "score": f"{model} score"}))
    st.markdown("**Test segments, highest score first** (open one in the *Segment inspector* tab)")
    st.dataframe(table, hide_index=True, use_container_width=True, height=260)

# ---------------------------------------------------------------- segment inspector
with tab_seg:
    t_ch = meta[(meta.channel == channel) & (meta.train == 0)].sort_values("score", ascending=False)
    pick = st.selectbox(
        f"Test segment in {channel} (sorted by {model} score)", t_ch.segment,
        format_func=lambda s: (f"segment {s} · score {t_ch.set_index('segment').score[s]:.3f} · "
                               f"{t_ch.set_index('segment').status[s]}"))
    row = meta.set_index("segment").loc[pick]
    left, right = st.columns([1.3, 1])
    with left:
        seg = signal[signal.segment == pick].reset_index(drop=True)
        seg["sample"] = seg.index
        st.altair_chart(alt.Chart(seg).mark_line(
            color=STATUS_COLORS[row.status], strokeWidth=1.6).encode(
            x=alt.X("sample:Q", title=f"sample ({row.sampling}s apart)"),
            y=alt.Y("value:Q", title="sensor value", scale=alt.Scale(zero=False)),
            tooltip=["sample", alt.Tooltip("value:Q", format=".4g")]).properties(
            height=300, title=f"Segment {pick} · truth: {'ANOMALY' if row.anomaly else 'normal'}"
                              f" · {row.status}"), use_container_width=True)
        st.markdown("**Every model's verdict on this segment** (each at its F1-tuned threshold)")
        st.dataframe(pd.DataFrame([{
            "model": m, "trained with": LABELS[m], "score": row[m],
            "threshold": metrics["results"][m]["tuned"]["threshold"],
            "alarm": "🔴 yes" if row[m] >= metrics["results"][m]["tuned"]["threshold"] else "no"}
            for m in MODELS]), hide_index=True, use_container_width=True)
    with right:
        st.markdown("**Why the Random Forest scored it this way (SHAP)**")
        contrib = shap.loc[pick]
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:8]
        d = pd.DataFrame({"feature": top.index, "contribution": top.values})
        d["direction"] = np.where(d.contribution > 0, "towards anomaly", "towards normal")
        st.altair_chart(alt.Chart(d).mark_bar().encode(
            x=alt.X("contribution:Q", title="change in P(anomaly)"),
            y=alt.Y("feature:N", sort=None, title=None,
                    axis=alt.Axis(labelLimit=260, labelOverlap=False)),
            color=alt.Color("direction:N", scale=alt.Scale(
                domain=["towards anomaly", "towards normal"], range=["#d6392e", "#2a78d6"]),
                legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["feature", alt.Tooltip("contribution:Q", format="+.3f")]).properties(
            height=300), use_container_width=True)
        st.caption("SHAP splits the Random Forest's probability into one contribution per feature. "
                   "Jump features (`max_jump`, `max_abs_diff2`) measure sudden steps; "
                   "`zeros_flat` features measure drop-outs to zero; `n_peaks` counts humps.")

# ---------------------------------------------------------------- comparison
with tab_cmp:
    st.subheader("All models on the test split")
    rule_key = "tuned" if rule == "custom" else rule
    rows = []
    for m in MODELS:
        r = metrics["results"][m]
        q = r[rule_key]
        rows.append({"model": m, "trained with": LABELS[m], "AUC-PR": q["auc_pr"],
                     "AUC-PR 95% CI": "{:.3f}–{:.3f}".format(*r["bootstrap"]["auc_pr_95ci"]),
                     "AUC-ROC": q["auc_roc"], "F1": q["f1"], "precision": q["precision"],
                     "recall": q["recall"], "false alarms": q["fp"], "missed": q["fn"],
                     "CV AUC-PR (train)": cv["cv"][m]["pr_auc_mean"]})
    st.caption(f"Threshold rule for F1 / precision / recall / counts: **{RULES[rule_key]}**. "
               "AUC-PR and AUC-ROC do not depend on the threshold.")
    st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True,
                 use_container_width=True)

    st.subheader("Against the 30 published baselines (same test split)")
    ours = pd.DataFrame({"model": [f"{m} (ours)" for m in MODELS],
                         "auc_pr": [metrics["results"][m]["tuned"]["auc_pr"] for m in MODELS],
                         "source": "this project"})
    theirs = paper.assign(model=paper.model + " (paper)",
                          source="paper, " + paper.type)[["model", "auc_pr", "source"]]
    both = pd.concat([ours, theirs]).sort_values("auc_pr", ascending=False)
    st.altair_chart(alt.Chart(both).mark_bar().encode(
        x=alt.X("auc_pr:Q", title="AUC-PR (test)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("model:N", sort=None, title=None,
                axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        color=alt.Color("source:N", scale=alt.Scale(
            domain=["this project", "paper, supervised", "paper, unsupervised"],
            range=["#d6392e", "#9db8dc", "#d9d9d9"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["model", alt.Tooltip("auc_pr:Q", format=".3f")]).properties(height=720),
        use_container_width=True)
    st.caption("Published values: Ruszczak et al., arXiv:2407.04730, Table 3. We reproduced their "
               "Isolation Forest (AP 0.348 vs 0.347 published); the same algorithm on our features reaches 0.739.")

    st.subheader(f"False alarms vs missed anomalies: {model}")
    y = test.anomaly.to_numpy()
    ts = np.unique(s_test)
    curve = pd.DataFrame({"threshold": ts,
                          "false alarms": [int(((s_test >= t) & (y == 0)).sum()) for t in ts],
                          "missed anomalies": [int(((s_test < t) & (y == 1)).sum()) for t in ts]})
    here = pd.DataFrame({"false alarms": [c["fp"]], "missed anomalies": [c["fn"]]})
    x_max = max(60, int(c["fp"] * 1.3) + 5)      # zoom on the useful region
    y_max = max(40, int(c["fn"] * 1.3) + 5)
    curve = curve[(curve["false alarms"] <= x_max) & (curve["missed anomalies"] <= y_max)]
    st.altair_chart((alt.Chart(curve).mark_line(interpolate="step-after", color="#2a78d6").encode(
        x=alt.X("false alarms:Q", title=f"false alarms (of {int((y == 0).sum())} normal)",
                scale=alt.Scale(domain=[0, x_max])),
        y=alt.Y("missed anomalies:Q", title=f"missed anomalies (of {int(y.sum())})",
                scale=alt.Scale(domain=[0, y_max])),
        tooltip=[alt.Tooltip("threshold:Q", format=".4g"), "false alarms", "missed anomalies"])
        + alt.Chart(here).mark_point(size=140, filled=True, color="#d6392e").encode(
        x="false alarms:Q", y="missed anomalies:Q")).properties(height=320),
        use_container_width=True)
    st.caption("Each point on the line is one possible threshold; the red dot is the current one. "
               "Lower is fewer missed faults, left is fewer false alarms. Which point is right is a "
               "business decision: a missed fault can cost a mission, a false alarm costs engineer time.")

# ---------------------------------------------------------------- about
with tab_about:
    top_groups = expl["group_share_random_forest"]
    st.markdown(f"""
### What this is
An end-to-end anomaly-detection project on real spacecraft telemetry: nine sensor channels from
ESA's OPS-SAT CubeSat, cut into 2,123 labelled segments (OPSSAT-AD benchmark, official train/test split).

### How it works
1. **Features** (36 per segment, own design): jumps and rate of change, drop-outs to zero, peaks,
   frequency content and amplitude relative to the channel's norm. Segment-length features are
   deliberately left out, because length alone separates the classes (a dataset artifact).
2. **Models**, from no labels to full labels: Z-score / IQR, Isolation Forest, an autoencoder
   trained on normal data only (PyTorch), Random Forest and XGBoost.
3. **Honest evaluation:** every choice (features, models, thresholds) was made with
   cross-validation on the training split. The test split was used once, for the final numbers.
4. **Explainability:** SHAP shows the Random Forest relies on jump features
   ({top_groups['jumps']:.0%}), drop-outs ({top_groups['zeros_flat']:.0%}) and frequency
   ({top_groups['frequency']:.0%}). Features correlated with segment length account for only
   {expl['length_proxy_features_share_of_shap']:.0%}.

### Limitations
- The official split interleaves train and test segments in time; a chronological split would be harder.
- Nine channels from one satellite; some channels have only 1–2 test anomalies.
- Near-flat segments can trigger false alarms, because rescaling them inflates tiny sensor steps.

Source code, notebooks and full report: [{REPO}]({REPO})
""")
