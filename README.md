# 🛰️ Satellite Telemetry Anomaly Detection

[![tests](https://github.com/abdullahrock403-ops/satellite-telemetry-anomaly-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/abdullahrock403-ops/satellite-telemetry-anomaly-detection/actions/workflows/tests.yml)

Detecting faults in real spacecraft sensor data from ESA's **OPS-SAT** CubeSat, using the public
**OPSSAT-AD** benchmark. The project compares six detectors, from fully unsupervised to fully
supervised, on the benchmark's official train/test split. It explains their decisions with SHAP
and ships an interactive dashboard.

The same problem appears wherever sensors watch expensive equipment: **predictive maintenance** in
energy, oil & gas and aviation, and **time-series anomaly detection** in general.

**▶ Live dashboard: https://satellite-telemetry-anomaly-detection-gpwff7g4zvgir9jtaacwbr.streamlit.app/**

[![Dashboard](reports/figures/dashboard.jpg)](https://satellite-telemetry-anomaly-detection-gpwff7g4zvgir9jtaacwbr.streamlit.app/)

## Results at a glance

| | This project | Best of the 30 published baselines<sup>1</sup> |
|---|---|---|
| Supervised | **Random Forest: AUC-PR 0.994** (95% CI 0.985–0.999) | FCNN: 0.979 |
| Trained on normal data only | **Autoencoder: 0.950** | (fully unsupervised) MO-GAAL: 0.779 |
| Unsupervised, same algorithm | **Isolation Forest: 0.739** | Isolation Forest: 0.347 |

- With an operating threshold chosen on the training data, the Random Forest **catches 109 of the 113 test anomalies with 2 false alarms out of 416 normal segments**.
- The gain comes from the **features**, not from a different algorithm. Reproducing the paper's Isolation Forest on its 18 provided features gives AUC-PR 0.348 (published: 0.347). The same algorithm on this project's features reaches 0.739.
- The models detect **signal shape, not a dataset shortcut**. Segment length alone reaches AUC-PR 0.44 on the test split. A Random Forest with every length-related feature removed still reaches 0.991.
- The result **survives a "train on the past, test on the future" split**. Random Forest ROC-AUC is 0.998 on the official split and 0.992 on the chronological one ([details](#robustness-train-on-the-past-test-on-the-future)).

<sup>1</sup> Ruszczak et al., *The OPS-SAT benchmark for detecting anomalies in satellite telemetry*, [arXiv:2407.04730](https://arxiv.org/abs/2407.04730), Table 3 (same test split).

## The problem and the data

OPS-SAT is a 3U CubeSat that ESA operated as an in-orbit laboratory. The OPSSAT-AD dataset
([Zenodo 15108715](https://zenodo.org/records/15108715)) contains telemetry from **9 sensor channels**
cut into **2,123 segments**, each labelled normal or anomalous. The official split has
1,594 training segments and 529 test segments (113 anomalies, 21.4%).

![Normal vs anomalous segments](reports/figures/02_normal_vs_anomaly_examples.png)

Normal segments are smooth arcs. The anomalies are mainly **drop-outs to zero**, **jumps and spikes**,
**extra humps** and **the wrong amplitude**.

Two findings from the exploration shaped everything after it ([notebook 01](notebooks/01_data_exploration.ipynb)):
- **A length shortcut.** Anomalous segments are much longer (median 184 vs 54 points). Length alone gives ROC-AUC 0.71 on the test split. This is an artifact of how segments were cut, not satellite behaviour, so every model is checked against it.
- **The split is not chronological.** Train and test segments alternate in time, which is easier than live operations. A chronological split was therefore added as a robustness check (see below).

## Approach

All reusable code lives in [`src/`](src). The notebooks only call it and present the results.

### 1. Features ([notebook 02](notebooks/02_feature_engineering.ipynb))
I designed 36 features per segment, one group for each anomaly type. Shape features are computed
on the segment rescaled to 0–1, so they work on channels whose units differ by five orders of magnitude.

| Group | Catches |
|---|---|
| jumps (largest step, largest 2nd difference, max rate) | spikes, discontinuities |
| zeros / flat runs (zero runs *inside* the segment) | drop-outs |
| peaks, shape, frequency (in cycles per segment) | distorted shapes, noise |
| amplitude relative to the channel's typical value | wrong level |
| timing (length, duration, gaps) | **kept out of the models** (shortcut) |

The features were compared using **cross-validation on the training split only** (Random Forest,
5 folds × 3 repeats). The test split was not used. They beat the authors' 18 features in
**15 of 15 folds** (AUC-PR 0.979 vs 0.961). Sanity check: the 7 features that exist in both
tables match the authors' values exactly on all 2,123 segments.

### 2. Models ([notebook 03](notebooks/03_models.ipynb))
| Model | Labels used in training |
|---|---|
| Z-score, IQR (robust z-score) | none |
| Isolation Forest | none |
| Autoencoder (PyTorch, trained on normal segments only, score = reconstruction error) | normal data only |
| Random Forest, XGBoost | full labels |

Every model is an sklearn `Pipeline`. Anything with fitted state (channel references, scalers)
is inside it, so it is re-fitted within every CV fold. Hyperparameters are fixed defaults, chosen
without tuning. Seeds are fixed (2137), and the whole pipeline reproduces exactly.

### 3. Evaluation ([notebook 04](notebooks/04_evaluation.ipynb))
The test split is used **once**. Every alarm threshold is chosen from training data only:
the benchmark's own rule (for comparability), F1 on out-of-fold training scores, or a recall target.
95% confidence intervals come from 2,000 bootstrap resamples of the test set.

## Results (official test split, F1-tuned threshold chosen on train)

| Model | Labels used | CV AUC-PR (train) | Test AUC-PR [95% CI] | Test AUC-ROC | F1 | Precision | Recall | False alarms / 416 | Missed / 113 |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | full labels | 0.979 | **0.994** [0.985–0.999] | 0.998 | 0.973 | 0.982 | 0.965 | 2 | 4 |
| XGBoost | full labels | 0.975 | **0.993** [0.980–1.000] | 0.996 | 0.964 | 0.991 | 0.938 | 1 | 7 |
| Autoencoder | normal data only | 0.907 | **0.950** [0.920–0.974] | 0.984 | 0.868 | 0.929 | 0.814 | 7 | 21 |
| Isolation Forest | none | 0.713 | **0.739** [0.648–0.825] | 0.911 | 0.691 | 0.721 | 0.664 | 29 | 38 |
| IQR (robust z-score) | none | 0.578 | **0.653** [0.562–0.738] | 0.842 | 0.589 | 0.595 | 0.584 | 45 | 47 |
| Z-score | none | 0.508 | **0.546** [0.457–0.653] | 0.809 | 0.579 | 0.525 | 0.646 | 66 | 40 |

![Comparison with the published baselines](reports/figures/12_vs_paper_baselines.png)

### False alarms vs missed anomalies
A threshold trades one error for the other, and the right point is a business decision. With
thresholds set on training data, the results on test are:

| Operating point (set on train) | Random Forest | Autoencoder |
|---|---|---|
| F1-tuned | 2 false alarms, 4 missed | 7 false alarms, 21 missed |
| catch ≥ 95% | 9 false alarms, 4 missed | 50 false alarms, 4 missed |
| catch ≥ 99% | 61 false alarms, 1 missed | 190 false alarms, 0 missed |

![Threshold trade-off](reports/figures/10_threshold_tradeoff.png)

Per-channel results are in [notebook 04](notebooks/04_evaluation.ipynb). CADC0884 has no test
anomalies, and no model raised a false alarm there. CADC0886 and CADC0890 have only 1–2 test
anomalies each, too few to judge on their own.

## Explainability ([notebook 05](notebooks/05_explainability.ipynb))

![SHAP](reports/figures/13_shap_global.png)

- The Random Forest relies on **jumps (35%)**, **drop-outs (18%)**, **frequency (14%)** and **peaks (11%)**. That is the physical description of the anomalies. XGBoost agrees, and SHAP agrees with permutation importance (rank correlation 0.92).
- Features correlated with segment length account for only **6%** of the explanation.
- **Every test error was inspected** ([figure](reports/figures/15_shap_local_cases.png)). The misses are very small kinks in smooth arcs. One false alarm is an almost flat segment: rescaling it to 0–1 inflates tiny sensor steps into apparent jumps. This is a concrete limitation and a clear next improvement.
- **A hypothesis that the data rejected:** I expected the autoencoder to miss CADC0892 anomalies because of their amplitude. In fact they contain clear jumps. The autoencoder's *mean* error over 28 features dilutes one or two strong signals, while the supervised model learns which features matter.

## Robustness: train on the past, test on the future ([notebook 06](notebooks/06_chronological_split.ipynb))

In operations a detector is trained on the past and run on the future. To check that, each
channel's segments were sorted by time: the earliest 75% trained the models and the latest 25%
tested them. Everything else stayed the same (pipelines, hyperparameters, threshold rules set on
training data only), and nothing was changed after seeing the results.

The future turned out to contain **twice as many anomalies** (33% vs 16%): a real distribution
shift. AUC-PR therefore isn't comparable between the splits (random guessing scores 0.21 vs 0.33),
but ROC-AUC is.

| Model | ROC-AUC official → chronological | AUC-PR official → chronological | Future test: false alarms / 351, missed / 176 |
|---|---|---|---|
| Random Forest | 0.998 → **0.992** | 0.994 → 0.988 | 7, 9 |
| XGBoost | 0.996 → **0.988** | 0.993 → 0.985 | 4, 12 |
| Autoencoder | 0.984 → **0.950** | 0.950 → 0.930 | 24, 25 |
| Isolation Forest | 0.911 → **0.896** | 0.739 → 0.775 | 51, 48 |
| IQR (robust z-score) | 0.842 → **0.827** | 0.653 → 0.704 | 31, 85 |
| Z-score | 0.809 → **0.777** | 0.546 → 0.552 | 84, 58 |

![Chronological split](reports/figures/17_chronological_split.png)

- **The supervised models hold up.** The Random Forest catches 167 of 176 future anomalies with 7 false alarms.
- **The autoencoder drifts the most.** Its 95%-recall threshold, set on past data, reaches only 89% recall on the future. Thresholds must be re-checked after deployment.
- **The length shortcut fades over time.** Length alone falls to ROC-AUC 0.59, while the models stay high.
- **A weak spot:** on CADC0894 the Random Forest catches only 3 of 8 future anomalies.
- **Caveat:** the feature design (step 2) used CV on the official train split, which contains 74% of this chronological test set. Those were coarse decisions, but this is not a perfectly untouched hold-out.

## Dashboard

[Live on Streamlit Cloud](https://satellite-telemetry-anomaly-detection-gpwff7g4zvgir9jtaacwbr.streamlit.app/) · locally: `streamlit run app/streamlit_app.py`

A dark "mission control" dashboard. The control panel (detector, threshold rule or a custom
threshold, channel) applies to every page:
- **Mission control:** headline counts, a status light for each of the 9 channels (missed fault /
  false alarm only / all clear), and an alarm log of every alarm on the test split.
- **Telemetry monitor:** the signal of a channel. Each test segment is coloured as caught /
  missed / false alarm / normal, and labelled faults are shaded.
- **Segment inspector:** a segment's signal, every detector's verdict at its threshold, and the
  SHAP reasons.
- **Detector arena:** metrics, the 30 published baselines, and an interactive false-alarm /
  missed-anomaly curve.
- **Robustness:** official vs chronological split (train on the past, test on the future).

The app reads frozen results from `app/data/` (built by `python -m src.app_data`). It never
retrains, so its numbers are identical to this README, and a test checks that.

## How to run

```bash
git clone https://github.com/abdullahrock403-ops/satellite-telemetry-anomaly-detection
cd satellite-telemetry-anomaly-detection
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # small CPU build
pip install -r requirements.txt -r requirements-dev.txt

python -m src.pipeline              # download + verify data, then every step (~15 min on CPU)
streamlit run app/streamlit_app.py  # dashboard
pytest                              # 32 tests
```

The data is downloaded from Zenodo and verified against md5 checksums. Every random step is
seeded, so the pipeline reproduces the numbers above exactly. This was verified by running it
from a fresh clone and comparing every value in `reports/*.json`. Tested with Python 3.12 on Windows (CPU).
Each notebook starts with a setup cell for Google Colab (clone + download); Colab itself has not been tested.

```
src/        data loading, features, models, training, evaluation, explainability, pipeline
notebooks/  01 exploration · 02 features · 03 models · 04 evaluation · 05 explainability · 06 chronological split
reports/    all metrics as JSON + figures/
app/        Streamlit dashboard + frozen data
tests/      features, models, thresholds, explainability, dashboard
```

## Limitations
- **Interleaved official split.** The headline numbers use the official split, which interleaves train and test in time. On a chronological split the supervised models stay strong, but the autoencoder and the thresholds drift (see Robustness).
- **Small scope.** Nine channels from one satellite. Several channels have very few anomalies.
- **Test scores are higher than CV scores** (e.g. Random Forest 0.994 vs 0.979). No choice was made on the test set, so this is sampling noise on 529 segments. The CV estimate is the more conservative number.
- **Near-flat or very short segments** can cause false alarms (see Explainability).
- **Segment-level labels.** The benchmark labels whole segments, so this project does not locate the exact anomalous sample.

## Future work
- Per-channel thresholds and periodic threshold re-calibration, since thresholds drift over time (chronological check).
- Ignore shape features when a segment's absolute range is tiny (fixes the near-flat false alarm).
- Score the autoencoder by its top-k per-feature errors instead of the mean. Evaluating this needs a new held-out set, because the test set has already been used.
- A sequence model (1-D CNN or LSTM autoencoder) on the raw signal, to localise anomalies inside a segment.

## Data and credits
OPSSAT-AD dataset by KP Labs ([Zenodo 15108715](https://zenodo.org/records/15108715), MIT / CC-BY-4.0).
Benchmark: B. Ruszczak, K. Kotowski, D. Evans, J. Nalepa, [arXiv:2407.04730](https://arxiv.org/abs/2407.04730).
Code in this repository: MIT License.
