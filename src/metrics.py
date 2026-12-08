"""Accuracy measures, all on the total price in yen."""

from __future__ import annotations

import numpy as np
import pandas as pd

# column names of the result tables
N, MED, MEAN, W10, W20, BIAS, RMSE = ("n", "median_abs_error_pct", "mean_abs_error_pct",
                                      "within_10pct", "within_20pct", "median_bias_pct", "rmse_log")


def score(actual, pred) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    ape = np.abs(pred / actual - 1)
    return {
        N: len(actual),
        MED: 100 * np.median(ape),
        MEAN: 100 * np.mean(ape),
        W10: 100 * np.mean(ape <= 0.10),
        W20: 100 * np.mean(ape <= 0.20),
        BIAS: 100 * np.median(pred / actual - 1),   # + = predicts too high
        RMSE: float(np.sqrt(np.mean((np.log(pred) - np.log(actual)) ** 2))),
    }


def score_groups(df: pd.DataFrame, pred, label: str) -> list[dict]:
    """Overall and units of 40 m² or more (family size).
    label: "transaction" (transaction survey) or "contract" (agent contract prices)."""
    out = []
    for grp, m in [("all", np.ones(len(df), bool)), ("40m2+", (df["面積_㎡"] >= 40).to_numpy())]:
        out.append({"data": label, "subset": grp, **score(df["価格_円"].to_numpy()[m], np.asarray(pred)[m])})
    return out
