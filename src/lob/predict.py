"""Short-term price direction prediction from order book features.

Walk-forward style chronological split with a gap, so no future information
leaks into training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["obi_1", "obi_w", "spread_ticks", "ofi_10", "ofi_50", "ret_10", "log_depth_ratio"]


def build_dataset(feat: pd.DataFrame, horizon: int = 50) -> pd.DataFrame:
    tick = (feat.spread / feat.spread_ticks).median()
    d = feat.copy()
    d["ofi_10"] = d.ofi.rolling(10, min_periods=1).sum()
    d["ofi_50"] = d.ofi.rolling(50, min_periods=1).sum()
    d["ret_10"] = (d.mid - d.mid.shift(10)) / tick
    d["log_depth_ratio"] = np.log((d.depth_bid + 1) / (d.depth_ask + 1))
    d["fwd"] = (d.mid.shift(-horizon) - d.mid) / tick
    d = d[d.valid].dropna(subset=FEATURES + ["fwd"])
    d = d[d.fwd != 0].copy()
    d["y"] = (d.fwd > 0).astype(int)
    return d


def train_and_evaluate(feat: pd.DataFrame, horizon: int = 50, train_frac: float = 0.7) -> dict:
    d = build_dataset(feat, horizon)
    if len(d) < 200:
        raise ValueError("Not enough non-zero price moves to train a model.")
    cut = int(len(d) * train_frac)
    train = d.iloc[:cut]
    test = d.iloc[cut + horizon:]  # gap of one horizon to avoid label overlap
    results = {"n_train": len(train), "n_test": len(test), "horizon": horizon,
               "base_rate": float(max(test.y.mean(), 1 - test.y.mean()))}

    for name, cols in [("obi_only", ["obi_w"]), ("full", FEATURES)]:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train[cols], train.y)
        prob = model.predict_proba(test[cols])[:, 1]
        results[name] = {
            "accuracy": float(accuracy_score(test.y, prob > 0.5)),
            "auc": float(roc_auc_score(test.y, prob)),
            "coefficients": dict(zip(cols, model[-1].coef_[0].round(4).tolist())),
        }
        if name == "full":
            results["test_frame"] = test.assign(prob_up=prob)[["time", "obi_w", "fwd", "y", "prob_up"]]
    return results
