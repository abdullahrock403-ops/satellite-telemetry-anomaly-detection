"""OPS-SAT Mission Control: satellite telemetry anomaly detection dashboard.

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
STATUS_COLORS = {"caught anomaly": "#ff5a4e", "missed anomaly": "#ffb020",
                 "false alarm": "#c084fc", "normal": "#38bdf8", "train (not scored)": "#475569"}
ICON = {"caught anomaly": "🔴", "missed anomaly": "🟠", "false alarm": "🟣", "normal": "🔵"}
REPO = "https://github.com/abdullahrock403-ops/satellite-telemetry-anomaly-detection"

st.set_page_config(page_title="OPS-SAT Mission Control · anomaly detection", page_icon="🛰️",
                   layout="wide")
alt.data_transformers.disable_max_rows()

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
html, body, .stMarkdown, button, input {font-family: 'Inter', sans-serif !important;}
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1px 1px at 12% 18%, rgba(255,255,255,.55) 50%, transparent 51%),
    radial-gradient(1px 1px at 72% 12%, rgba(255,255,255,.45) 50%, transparent 51%),
    radial-gradient(1.5px 1.5px at 38% 64%, rgba(255,255,255,.35) 50%, transparent 51%),
    radial-gradient(1px 1px at 88% 52%, rgba(255,255,255,.5) 50%, transparent 51%),
    radial-gradient(1px 1px at 22% 86%, rgba(255,255,255,.4) 50%, transparent 51%),
    radial-gradient(1200px 600px at 85% -10%, rgba(56,189,248,.10), transparent 60%),
    radial-gradient(900px 500px at -10% 110%, rgba(255,90,78,.08), transparent 60%),
    #070b17;
  background-attachment: fixed;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: rgba(13,19,38,.92); border-right: 1px solid rgba(120,160,255,.12);}
.block-container {padding-top: 2rem; max-width: 1250px;}
.hero {display: flex; align-items: center; gap: 1.4rem; padding: 1.2rem 1.5rem; margin-bottom: 1rem;
  border-radius: 18px; border: 1px solid rgba(120,160,255,.18);
  background: linear-gradient(120deg, rgba(37,99,235,.22), rgba(13,19,38,.6) 55%, rgba(255,90,78,.16));}
.hero h1 {font-size: 1.75rem; margin: 0; padding: 0; letter-spacing: .3px;}
.hero p {margin: .25rem 0 0; opacity: .8;}
.tag {font-family: 'JetBrains Mono', monospace; font-size: .72rem; letter-spacing: 1.5px;
  color: #38bdf8; text-transform: uppercase;}
.orbit {position: relative; width: 74px; height: 74px; flex: none;}
.planet {position: absolute; inset: 22px; border-radius: 50%;
  background: radial-gradient(circle at 35% 35%, #7dd3fc, #1d4ed8 60%, #0b1a4a);
  box-shadow: 0 0 18px rgba(56,189,248,.55);}
.ring {position: absolute; inset: 0; border-radius: 50%; border: 1px dashed rgba(148,163,184,.4);
  animation: spin 7s linear infinite;}
.ring::after {content: "🛰️"; position: absolute; top: -10px; left: 27px; font-size: 16px;}
@keyframes spin {to {transform: rotate(360deg);}}
[data-testid="stMetric"] {background: rgba(255,255,255,.035); border: 1px solid rgba(120,160,255,.16);
  border-radius: 14px; padding: .75rem 1rem;}
[data-testid="stMetricValue"] {font-family: 'JetBrains Mono', monospace; font-size: 1.55rem;}
[data-testid="stMetricValue"] > div {overflow: visible; text-overflow: clip;}
.grid {display: grid; grid-template-columns: repeat(auto-fill, minmax(215px, 1fr)); gap: .7rem;}
.ch {min-height: 120px; padding: .8rem .95rem; border-radius: 14px; background: rgba(255,255,255,.035);
  border: 1px solid rgba(120,160,255,.14);}
.ch .name {font-family: 'JetBrains Mono', monospace; font-weight: 600; font-size: .95rem;}
.ch .row {font-size: .8rem; opacity: .85; margin-top: .3rem; line-height: 1.55;}
.light {display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: .45rem;
  box-shadow: 0 0 10px currentColor;}
.verdicts {display: grid; grid-template-columns: repeat(3, 1fr); gap: .5rem;}
.v {padding: .55rem .7rem; border-radius: 12px; border: 1px solid rgba(120,160,255,.14);
  background: rgba(255,255,255,.03); font-size: .82rem;}
.v b {display: block; font-size: .9rem;}
.v.alarm {border-color: rgba(255,90,78,.55); background: rgba(255,90,78,.10);}
.mono {font-family: 'JetBrains Mono', monospace;}
.legend span {margin-right: 1rem; font-size: .82rem;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load():
    meta = pd.read_parquet(DATA / "segments.parquet")
    signal = pd.read_parquet(DATA / "signal.parquet")
    shap = pd.read_parquet(DATA / "shap_random_forest.parquet").set_index("segment")
    metrics = json.loads((DATA / "test_metrics.json").read_text())
    cv = json.loads((DATA / "model_cv.json").read_text())
    expl = json.loads((DATA / "explainability.json").read_text())
    paper = pd.DataFrame(json.loads((DATA / "paper_baselines.json").read_text()))
    chrono = json.loads((DATA / "chronological_split.json").read_text())
    return meta, signal, shap, metrics, cv, expl, paper, chrono


meta, signal, shap, metrics, cv, expl, paper, chrono = load()
test = meta[meta.train == 0]
CHANNELS = sorted(meta.channel.unique())


def hero(tag: str, title: str, text: str):
    st.markdown(f"""<div class="hero"><div class="orbit"><div class="planet"></div><div class="ring"></div></div>
<div><div class="tag">{tag}</div><h1>{title}</h1><p>{text}</p></div></div>""", unsafe_allow_html=True)


def legend(statuses):
    st.markdown('<div class="legend">' + "".join(
        f'<span><span class="light" style="color:{STATUS_COLORS[s]};background:{STATUS_COLORS[s]}">'
        f'</span>{s}</span>' for s in statuses) + "</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- control panel (all pages)
with st.sidebar:
    st.markdown("### 🎛️ Control panel")
    model = st.selectbox("Detector", MODELS, key="model",
                         help="All scores are on the official TEST split.")
    st.caption(f"Trained with: **{LABELS[model]}**")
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
    st.selectbox("Channel", CHANNELS, key="channel")
    st.divider()
    st.caption(f"ESA OPS-SAT · OPSSAT-AD benchmark · [GitHub]({REPO})")

meta = meta.assign(score=meta[model])
meta["status"] = [status(r.train, r.anomaly, r.score, threshold) for r in meta.itertuples()]
test = meta[meta.train == 0]
c = confusion(test.anomaly.to_numpy(), s_test, threshold)
channel = st.session_state.channel


def kpis():
    k = st.columns(5)
    k[0].metric("Anomalies caught", f"{c['tp']} / {c['tp'] + c['fn']}")
    k[1].metric("Missed anomalies", c["fn"])
    k[2].metric("False alarms", f"{c['fp']} / {c['fp'] + c['tn']}")
    k[3].metric("Precision", f"{c['precision']:.1%}")
    k[4].metric("Recall", f"{c['recall']:.1%}")


def open_channel(ch: str):
    st.session_state.channel = ch


# ---------------------------------------------------------------- pages
def overview_page():
    hero("ESA OPS-SAT · official test split", "Mission Control",
         f"Fault detection on real CubeSat telemetry: 9 sensor channels, 529 test segments, "
         f"113 anomalies. Detector: <b>{model}</b> · threshold: <b>{RULES[rule]}</b>.")
    kpis()
    st.markdown("#### 📡 Channel status")
    st.caption("Per channel on the test split, with the current detector and threshold. "
               "🔴 missed a fault · 🟣 false alarm only · 🟢 every fault caught, no false alarm.")
    cols = st.columns(3)
    for i, ch in enumerate(CHANNELS):
        t = test[test.channel == ch]
        cc = confusion(t.anomaly.to_numpy(), t.score.to_numpy(), threshold)
        col = "#ff5a4e" if cc["fn"] else "#c084fc" if cc["fp"] else "#22c55e"
        note = " · too few faults to judge" if 0 < t.anomaly.sum() < 5 else \
            " · no faults in test" if t.anomaly.sum() == 0 else ""
        with cols[i % 3]:
            st.markdown(f"""<div class="ch"><div class="name"><span class="light" style="color:{col};background:{col}"></span>{ch}</div>
<div class="row">{len(t)} segments · {int(t.anomaly.sum())} faults{note}<br>
caught <b>{cc['tp']}</b> · missed <b>{cc['fn']}</b> · false alarms <b>{cc['fp']}</b></div></div>""",
                        unsafe_allow_html=True)
            if st.button("Open telemetry →", key=f"open_{ch}", on_click=open_channel, args=(ch,),
                         width="stretch"):
                st.switch_page(monitor)

    st.markdown("#### 🚨 Alarm log")
    log = test[test.score >= threshold].sort_values("start", ascending=False)
    log = log.assign(verdict=[f"{ICON[s]} {s}" for s in log.status],
                     time=log.start.dt.strftime("%Y-%m-%d %H:%M"))
    st.caption(f"{len(log)} alarms raised on the test split, newest first: "
               f"{c['tp']} real faults, {c['fp']} false alarms.")
    st.dataframe(
        log[["time", "channel", "segment", "score", "verdict"]], hide_index=True, width="stretch",
        height=320, column_config={"score": st.column_config.ProgressColumn(
            f"{model} score", min_value=lo, max_value=hi, format="%.3f")})


def monitor_page():
    m_ch = meta[meta.channel == channel]
    t_ch = m_ch[m_ch.train == 0]
    cc = confusion(t_ch.anomaly.to_numpy(), t_ch.score.to_numpy(), threshold)
    hero(f"Telemetry · {model}", f"Channel {channel}",
         f"{len(t_ch)} test segments, {int(t_ch.anomaly.sum())} faults: {cc['tp']} caught · "
         f"{cc['fn']} missed · {cc['fp']} false alarms. Change the channel in the control panel.")
    if not st.toggle("Also draw training segments (grey, not scored)", value=False):
        m_ch = t_ch
    if t_ch.anomaly.sum() == 0:
        st.info("This channel has no anomalies in the test set, so any alarm here is a false alarm.")
    elif t_ch.anomaly.sum() < 5:
        st.warning("Fewer than 5 test anomalies in this channel: too few to judge it on its own.")

    sig = (signal.merge(m_ch[["segment", "status", "score", "anomaly", "start"]], on="segment")
           .sort_values(["start", "timestamp"]).reset_index(drop=True))
    sig["position"] = sig.index  # segments placed end to end: gaps between them removed
    bands = (sig[sig.anomaly == 1].groupby("segment").position.agg(["min", "max"]).reset_index())
    order = [s for s in STATUS_COLORS if s in set(sig.status)]
    legend(order)
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    band = alt.Chart(bands).mark_rect(color="#ff5a4e", opacity=0.10).encode(x="min:Q", x2="max:Q")
    line = alt.Chart(sig).mark_line(strokeWidth=1.3).encode(
        x=alt.X("position:Q", title="samples, segments placed end to end"),
        y=alt.Y("value:Q", title="sensor value", scale=alt.Scale(zero=False)),
        detail="segment:N",
        color=alt.Color("status:N", legend=None,
                        scale=alt.Scale(domain=order, range=[STATUS_COLORS[s] for s in order])),
        tooltip=["segment:N", "status:N", alt.Tooltip("score:Q", format=".3f"),
                 alt.Tooltip("timestamp:T", format="%Y-%m-%d %H:%M:%S")]).add_params(zoom)
    st.altair_chart((band + line).properties(height=400), width="stretch")
    st.caption("Shaded: segments labelled as faults. Time gaps are removed; hover for the real "
               "time. Drag to pan, scroll to zoom.")

    st.markdown("##### Test segments, highest score first")
    table = t_ch.sort_values("score", ascending=False).assign(
        truth=np.where(t_ch.sort_values("score", ascending=False).anomaly == 1, "fault", "normal"),
        verdict=lambda d: [f"{ICON[s]} {s}" for s in d.status])
    st.dataframe(table[["segment", "start", "n_points", "truth", "score", "verdict"]],
                 hide_index=True, width="stretch", height=280,
                 column_config={"score": st.column_config.ProgressColumn(
                     f"{model} score", min_value=lo, max_value=hi, format="%.3f")})


def inspector_page():
    t_ch = meta[(meta.channel == channel) & (meta.train == 0)].sort_values("score", ascending=False)
    hero(f"Segment inspector · {channel}", "Why did the detector decide that?",
         "One test segment: its signal, every detector's verdict, and the SHAP explanation of the "
         "Random Forest.")
    idx = t_ch.set_index("segment")
    pick = st.selectbox(f"Test segment in {channel}, sorted by {model} score", t_ch.segment,
                        format_func=lambda s: f"{ICON[idx.status[s]]} segment {s} · score "
                                              f"{idx.score[s]:.3f} · {idx.status[s]}")
    row = meta.set_index("segment").loc[pick]
    left, right = st.columns([1.35, 1])
    with left:
        seg = signal[signal.segment == pick].reset_index(drop=True)
        seg["sample"] = seg.index
        col = STATUS_COLORS[row.status]
        base = alt.Chart(seg).encode(
            x=alt.X("sample:Q", title=f"sample ({row.sampling}s apart)"),
            y=alt.Y("value:Q", title="sensor value", scale=alt.Scale(zero=False)))
        area = base.mark_area(opacity=0.25, color=alt.Gradient(
            gradient="linear", stops=[alt.GradientStop(color=col, offset=0),
                                      alt.GradientStop(color="rgba(0,0,0,0)", offset=1)],
            x1=1, x2=1, y1=0, y2=1))
        line = base.mark_line(color=col, strokeWidth=1.8).encode(
            tooltip=["sample", alt.Tooltip("value:Q", format=".4g")])
        st.altair_chart((area + line).properties(
            height=300, title=f"Segment {pick} · truth: {'FAULT' if row.anomaly else 'normal'} · "
                              f"{row.status}"), width="stretch")
        st.markdown("**Every detector's verdict** (each at its F1-tuned threshold)")
        cards = []
        for m in MODELS:
            t = metrics["results"][m]["tuned"]["threshold"]
            alarm = row[m] >= t
            cards.append(f'<div class="v {"alarm" if alarm else ""}"><b>{"🚨 alarm" if alarm else "✓ quiet"}'
                         f'</b>{m}<br><span class="mono">{row[m]:.3f}</span> / thr '
                         f'<span class="mono">{t:.3g}</span><br><span style="opacity:.7">{LABELS[m]}</span></div>')
        st.markdown(f'<div class="verdicts">{"".join(cards)}</div>', unsafe_allow_html=True)
    with right:
        st.markdown("**Why the Random Forest scored it this way (SHAP)**")
        contrib = shap.loc[pick]
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:8]
        d = pd.DataFrame({"feature": top.index, "contribution": top.values})
        d["direction"] = np.where(d.contribution > 0, "towards fault", "towards normal")
        st.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("contribution:Q", title="change in P(fault)"),
            y=alt.Y("feature:N", sort=None, title=None,
                    axis=alt.Axis(labelLimit=260, labelOverlap=False)),
            color=alt.Color("direction:N", scale=alt.Scale(
                domain=["towards fault", "towards normal"], range=["#ff5a4e", "#38bdf8"]),
                legend=alt.Legend(orient="bottom", title=None, columns=2, labelLimit=200)),
            tooltip=["feature", alt.Tooltip("contribution:Q", format="+.3f")]).properties(
            height=320), width="stretch")
        st.caption("SHAP splits the Random Forest's probability into one contribution per feature. "
                   "Jump features (`max_jump`, `max_abs_diff2`) measure sudden steps; "
                   "`zeros_flat` features measure drop-outs to zero; `n_peaks` counts humps.")


def arena_page():
    hero("Official test split · 529 segments", "Detector arena",
         "Six detectors, from no labels to full labels, against the 30 published baselines.")
    rule_key = "tuned" if rule == "custom" else rule
    rows = []
    for m in MODELS:
        r = metrics["results"][m]
        q = r[rule_key]
        rows.append({"detector": m, "trained with": LABELS[m], "AUC-PR": q["auc_pr"],
                     "AUC-PR 95% CI": "{:.3f}–{:.3f}".format(*r["bootstrap"]["auc_pr_95ci"]),
                     "AUC-ROC": q["auc_roc"], "F1": q["f1"], "precision": q["precision"],
                     "recall": q["recall"], "false alarms": q["fp"], "missed": q["fn"],
                     "CV AUC-PR (train)": cv["cv"][m]["pr_auc_mean"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "AUC-PR": st.column_config.ProgressColumn("AUC-PR", min_value=0, max_value=1, format="%.3f"),
        **{k: st.column_config.NumberColumn(format="%.3f") for k in
           ["AUC-ROC", "F1", "precision", "recall", "CV AUC-PR (train)"]}})
    st.caption(f"F1 / precision / recall / counts use: **{RULES[rule_key]}**. AUC-PR and AUC-ROC "
               "do not depend on the threshold.")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("##### Against the 30 published baselines")
        ours = pd.DataFrame({"model": [f"{m} (ours)" for m in MODELS],
                             "auc_pr": [metrics["results"][m]["tuned"]["auc_pr"] for m in MODELS],
                             "source": "this project"})
        theirs = paper.assign(model=paper.model + " (paper)",
                              source="paper, " + paper.type)[["model", "auc_pr", "source"]]
        both = pd.concat([ours, theirs]).sort_values("auc_pr", ascending=False)
        st.altair_chart(alt.Chart(both).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("auc_pr:Q", title="AUC-PR (test)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("model:N", sort=None, title=None,
                    axis=alt.Axis(labelLimit=240, labelOverlap=False, labelFontSize=10)),
            color=alt.Color("source:N", scale=alt.Scale(
                domain=["this project", "paper, supervised", "paper, unsupervised"],
                range=["#ff5a4e", "#38bdf8", "#475569"]),
                legend=alt.Legend(orient="bottom", title=None, columns=3, labelLimit=200)),
            tooltip=["model", alt.Tooltip("auc_pr:Q", format=".3f")]).properties(height=680),
            width="stretch")
        st.caption("Published values: Ruszczak et al., arXiv:2407.04730, Table 3. Their Isolation "
                   "Forest reproduced: AP 0.348 vs 0.347 published; on our features it reaches 0.739.")
    with right:
        st.markdown(f"##### False alarms vs missed faults · {model}")
        y = test.anomaly.to_numpy()
        ts = np.unique(s_test)
        curve = pd.DataFrame({"threshold": ts,
                              "false alarms": [int(((s_test >= t) & (y == 0)).sum()) for t in ts],
                              "missed faults": [int(((s_test < t) & (y == 1)).sum()) for t in ts]})
        here = pd.DataFrame({"false alarms": [c["fp"]], "missed faults": [c["fn"]]})
        x_max = max(60, int(c["fp"] * 1.3) + 5)
        y_max = max(40, int(c["fn"] * 1.3) + 5)
        curve = curve[(curve["false alarms"] <= x_max) & (curve["missed faults"] <= y_max)]
        st.altair_chart((alt.Chart(curve).mark_line(interpolate="step-after", color="#38bdf8",
                                                    strokeWidth=2).encode(
            x=alt.X("false alarms:Q", title=f"false alarms (of {int((y == 0).sum())} normal)",
                    scale=alt.Scale(domain=[0, x_max])),
            y=alt.Y("missed faults:Q", title=f"missed faults (of {int(y.sum())})",
                    scale=alt.Scale(domain=[0, y_max])),
            tooltip=[alt.Tooltip("threshold:Q", format=".4g"), "false alarms", "missed faults"])
            + alt.Chart(here).mark_point(size=180, filled=True, color="#ff5a4e").encode(
            x="false alarms:Q", y="missed faults:Q")).properties(height=360), width="stretch")
        st.caption("Each point on the line is one possible threshold; the red dot is the current "
                   "one. Which point is right is a business decision: a missed fault can cost a "
                   "mission, a false alarm costs engineer time.")


def robustness_page():
    hero("Train on the past, test on the future", "Robustness check",
         "Each channel's segments sorted by time: the earliest 75% trained the detectors, the "
         "latest 25% tested them. Nothing was changed after seeing the results.")
    ch, rs = chrono["official_vs_chronological_tuned"], chrono["results"]
    k = st.columns(4)
    rf = rs["Random Forest"]["tuned"]
    k[0].metric("Faults in the future test", f"{chrono['test']['anomaly_rate']:.0%}",
                f"{100 * (chrono['test']['anomaly_rate'] - chrono['train']['anomaly_rate']):+.0f} points vs past",
                delta_color="off")
    k[1].metric("Random Forest ROC-AUC", f"{ch['Random Forest']['chrono_auc_roc']:.3f}",
                f"{ch['Random Forest']['chrono_auc_roc'] - ch['Random Forest']['official_auc_roc']:+.3f}"
                " vs official split")
    k[2].metric("Faults caught in the future", f"{rf['tp']} / {rf['tp'] + rf['fn']}",
                f"{rf['fp']} false alarms", delta_color="off")
    k[3].metric("Segment length alone, ROC-AUC", f"{chrono['segment_length_alone']['auc_roc']:.2f}",
                "shortcut fades", delta_color="off")
    d = pd.DataFrame([{"detector": m, "split": s, "ROC-AUC": ch[m][f"{k_}_auc_roc"]}
                      for m in MODELS for s, k_ in [("official", "official"),
                                                    ("chronological", "chrono")]])
    st.markdown("##### ROC-AUC: official split → chronological split")
    x = alt.X("min(ROC-AUC):Q", title="ROC-AUC", scale=alt.Scale(domain=[0.75, 1]))
    rule_ = alt.Chart(d).mark_rule(color="#64748b", strokeWidth=3).encode(
        y=alt.Y("detector:N", sort=MODELS, title=None), x=x, x2="max(ROC-AUC):Q")
    dots = alt.Chart(d).mark_circle(size=170, opacity=1).encode(
        y=alt.Y("detector:N", sort=MODELS), x=alt.X("ROC-AUC:Q", title="ROC-AUC",
                                                 scale=alt.Scale(domain=[0.75, 1])),
        color=alt.Color("split:N", scale=alt.Scale(domain=["official", "chronological"],
                                                     range=["#38bdf8", "#ff5a4e"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["detector", "split", alt.Tooltip("ROC-AUC:Q", format=".3f")])
    st.altair_chart((rule_ + dots).properties(height=300), width="stretch")
    ae = rs["Autoencoder"]["recall_95"]["recall"]
    st.markdown(f"""
- **The supervised detectors hold up:** the Random Forest catches {rf['tp']} of {rf['tp'] + rf['fn']}
  future faults with {rf['fp']} false alarms.
- **The autoencoder drifts the most:** its 95%-recall threshold, set on the past, reaches only
  {ae:.0%} recall on the future. Thresholds must be re-checked after deployment.
- **AUC-PR is not comparable between the splits** (the future has {chrono['test']['anomaly_rate']:.0%}
  faults vs {chrono['train']['anomaly_rate']:.0%}), so ROC-AUC is shown.
- **Caveat:** {chrono['caveat']}.""")


def about_page():
    g = expl["group_share_random_forest"]
    hero("Project", "About this dashboard", "How the detectors were built and evaluated.")
    st.markdown(f"""
An end-to-end anomaly-detection project on real spacecraft telemetry: nine sensor channels from
ESA's OPS-SAT CubeSat, cut into 2,123 labelled segments (OPSSAT-AD benchmark, official train/test split).

1. **Features** (36 per segment, own design): jumps and rate of change, drop-outs to zero, peaks,
   frequency content and amplitude relative to the channel's norm. Segment-length features are
   deliberately left out, because length alone separates the classes (a dataset artifact).
2. **Detectors**, from no labels to full labels: Z-score / IQR, Isolation Forest, an autoencoder
   trained on normal data only (PyTorch), Random Forest and XGBoost.
3. **Honest evaluation:** every choice (features, models, thresholds) was made with
   cross-validation on the training split. The test split was used once, for the final numbers.
4. **Explainability:** SHAP shows the Random Forest relies on jump features ({g['jumps']:.0%}),
   drop-outs ({g['zeros_flat']:.0%}) and frequency ({g['frequency']:.0%}). Features correlated
   with segment length account for only {expl['length_proxy_features_share_of_shap']:.0%}.

**Limitations.** The official split interleaves train and test segments in time (see the
Robustness page). Nine channels from one satellite; some channels have only 1–2 test anomalies.
Near-flat segments can trigger false alarms, because rescaling them inflates tiny sensor steps.

Every number here is read from the frozen files in `app/data/`, identical to the report.
Source code, notebooks and full report: [{REPO}]({REPO})
""")


overview = st.Page(overview_page, title="Mission control", icon="🛰️", default=True)
monitor = st.Page(monitor_page, title="Telemetry monitor", icon="📡", url_path="telemetry")
pg = st.navigation([overview, monitor,
                    st.Page(inspector_page, title="Segment inspector", icon="🔍", url_path="inspector"),
                    st.Page(arena_page, title="Detector arena", icon="📊", url_path="arena"),
                    st.Page(robustness_page, title="Robustness", icon="⏳", url_path="robustness"),
                    st.Page(about_page, title="About", icon="ℹ️", url_path="about")])
pg.run()
