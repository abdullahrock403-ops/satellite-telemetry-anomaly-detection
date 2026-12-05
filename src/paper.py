"""Published baselines: Table 3 of Ruszczak et al., "The OPS-SAT benchmark for detecting
anomalies in satellite telemetry", arXiv:2407.04730 v1 (29 Jun 2024).

Values are copied exactly as printed. All are computed on the same official test split
(529 segments, 113 anomalies), using the 18 provided features, PyOD defaults, no tuning,
contamination 0.2 for unsupervised models.
(The paper states 1494 training segments, but its own class counts, 1273 + 321, sum to
1594, which matches the dataset; 1494 is a typo.)
"""
SOURCE = "arXiv:2407.04730 v1, Table 3"
COLUMNS = ["auc_pr", "auc_roc", "accuracy", "f1", "precision", "recall", "mcc"]

SUPERVISED = {
    "FCNN": (0.979, 0.989, 0.977, 0.946, 0.963, 0.929, 0.932),
    "XGBOD": (0.975, 0.992, 0.966, 0.918, 0.944, 0.894, 0.897),
    "RF+ICCS": (0.963, 0.985, 0.955, 0.883, 0.978, 0.805, 0.862),
    "LSVC": (0.934, 0.968, 0.926, 0.808, 0.911, 0.726, 0.771),
    "LR": (0.931, 0.969, 0.924, 0.800, 0.920, 0.708, 0.764),
    "AdaBoost": (0.923, 0.962, 0.934, 0.836, 0.890, 0.788, 0.797),
    "Linear+L2": (0.901, 0.958, 0.905, 0.722, 0.970, 0.575, 0.703),
}
UNSUPERVISED = {
    "MO-GAAL": (0.779, 0.865, 0.907, 0.726, 0.985, 0.575, 0.710),
    "AnoGAN": (0.668, 0.756, 0.868, 0.588, 0.877, 0.442, 0.563),
    "SO-GAAL": (0.660, 0.749, 0.885, 0.655, 0.906, 0.513, 0.627),
    "OCSVM": (0.659, 0.787, 0.845, 0.647, 0.630, 0.664, 0.548),
    "KNN": (0.658, 0.852, 0.824, 0.575, 0.594, 0.558, 0.465),
    "ABOD": (0.644, 0.843, 0.832, 0.582, 0.620, 0.549, 0.479),
    "INNE": (0.643, 0.806, 0.847, 0.646, 0.638, 0.655, 0.549),
    "ALAD": (0.629, 0.744, 0.870, 0.596, 0.879, 0.451, 0.570),
    "LMDD": (0.623, 0.767, 0.854, 0.628, 0.691, 0.575, 0.542),
    "SOD": (0.621, 0.797, 0.737, 0.505, 0.423, 0.628, 0.348),
    "COF": (0.603, 0.774, 0.794, 0.576, 0.514, 0.655, 0.448),
    "LODA": (0.597, 0.748, 0.822, 0.588, 0.583, 0.593, 0.475),
    "LUNAR": (0.540, 0.792, 0.813, 0.407, 0.630, 0.301, 0.342),
    "CBLOF": (0.493, 0.642, 0.756, 0.427, 0.429, 0.425, 0.272),
    "DIF": (0.465, 0.797, 0.790, 0.035, 1.000, 0.018, 0.118),
    "VAE": (0.450, 0.680, 0.796, 0.349, 0.547, 0.257, 0.272),
    "GMM": (0.426, 0.713, 0.737, 0.393, 0.388, 0.398, 0.225),
    "DeepSVDD": (0.375, 0.610, 0.775, 0.279, 0.442, 0.204, 0.184),
    "PCA": (0.373, 0.612, 0.728, 0.357, 0.360, 0.354, 0.185),
    "IForest": (0.347, 0.635, 0.701, 0.295, 0.297, 0.292, 0.105),
    "ECOD": (0.340, 0.637, 0.720, 0.345, 0.345, 0.345, 0.167),
    "COPOD": (0.328, 0.627, 0.703, 0.270, 0.284, 0.257, 0.084),
    "SOS": (0.308, 0.524, 0.705, 0.264, 0.283, 0.248, 0.081),
}


def table():
    import pandas as pd
    rows = [{"model": k, "type": t, **dict(zip(COLUMNS, v))}
            for t, d in (("supervised", SUPERVISED), ("unsupervised", UNSUPERVISED))
            for k, v in d.items()]
    return pd.DataFrame(rows)
