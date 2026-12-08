"""Stage 1: predict how much the 23-ward market moves, from macro data with lags.

Target (one value per quarter t)
    g(t) = median log price per m² of quarter t  −  city level over quarters t-5 … t-2
i.e. how far the market has moved since the level the property model uses
(features.py). If g could be predicted, the property model's level would be less stale.

Features known at the start of quarter t
    each indicator's 1-year change, taken PUB_LAG + L quarters before t,
    for L in LAGS (extra delay on top of the publication lag).
    1-year changes, not levels: levels drift with time and act as a "date stamp".

Predictors compared (all refitted for every quarter t on quarters ≤ t-2 only,
because quarter t-1's transactions are not fully published at the start of t)
    zero        g = 0  (what the property model does now)
    mean        g = average of past g (a constant drift)
    momentum    g = 0.875 × (last year's change in the city level)
    mom_ols     linear regression of g on that momentum
    macro       Ridge on momentum + all macro features (weights learned)
    macro_only  Ridge on macro features only
    macro_sel   momentum + for each indicator only the lag most correlated with g
                in that fit's own training quarters, then Ridge

Selection uses only quarters before the validation period (rolling, out of sample).

Outputs (outputs/stage1/)
    lag_corr.csv          correlation of g with each indicator at each lag (training quarters)
    predictions.csv       g and every predictor's ĝ for every quarter (used by stage 2)
    scores.csv            RMSE by period
    coefficients.csv      Ridge weights (standardized) of the final pre-validation fit
    *.png                 figures

Run:  .venv/bin/python src/stage1.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import LAG_FROM, LAG_TO, SHIFT_H, qindex
from prepare import ROOT, TEST_START, VALID_START, load_clean

OUT = ROOT / "outputs" / "stage1"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": ["Helvetica Neue", "Hiragino Sans", "sans-serif"], "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110, "savefig.bbox": "tight"})

LAGS = [0, 2, 4, 6]
FIRST_EVAL = "2012Q1"
MIN_TRAIN = 12
# name: (label, transform, publication lag in quarters)
INDICATORS = {
    "jgb10y":       ("10-year JGB yield", "diff", 1),
    "call_rate":    ("Call rate", "diff", 1),
    "loan_rate":    ("Banks' new long-term lending rate", "diff", 2),
    "usdjpy":       ("USD/JPY", "logdiff", 1),
    "nikkei225":    ("Nikkei 225", "logdiff", 1),
    "cpi_tokyo":    ("Tokyo CPI", "logdiff", 1),
    "rent_tokyo":   ("Tokyo rent", "logdiff", 1),
    "real_gdp":     ("Real GDP", "logdiff", 2),
    "constr_cost":  ("Construction cost (non-wood housing)", "logdiff", 2),
    "starts_condo": ("Tokyo condo housing starts", "logdiff", 2),
}


def city_series() -> pd.DataFrame:
    d = load_clean()
    d = d[d["成約価格フラグ"] == 0]
    d = d.assign(qi=qindex(d["quarter"]), lu=np.log(d["unit_man"]))
    med = d.groupby("qi")["lu"].median()
    lag = pd.Series({qi: d.loc[d["qi"].between(qi - LAG_FROM, qi - LAG_TO), "lu"].median()
                     for qi in med.index}).dropna()
    c = pd.DataFrame({"med": med, "city_lag": lag})
    c["g"] = c["med"] - c["city_lag"]
    c["momentum"] = c["city_lag"] - c["city_lag"].shift(4)
    c["quarter"] = [f"{qi // 4}Q{qi % 4 + 1}" for qi in c.index]
    return c


def macro_features(qi_index) -> pd.DataFrame:
    q = pd.read_csv(ROOT / "DATA" / "macro" / "macro_stage1_quarterly.csv", index_col=0)
    q.index = qindex(pd.Series(q.index)).values
    full = pd.RangeIndex(q.index.min(), max(q.index.max(), max(qi_index)) + 1)
    q = q.reindex(full)
    feats = {}
    for k, (_, tr, pub) in INDICATORS.items():
        ch = q[k].diff(4) if tr == "diff" else np.log(q[k]).diff(4)
        for L in LAGS:
            feats[f"{k}_L{L}"] = ch.shift(pub + L)
    return pd.DataFrame(feats).reindex(qi_index)


def predictors():
    ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 26)))
    return {
        "momentum_ols": (["momentum"], lambda: LinearRegression()),
        "macro": (["momentum"] + MACRO_COLS, ridge),
        "macro_only": (MACRO_COLS, ridge),
        "macro_sel": (["momentum"] + MACRO_COLS, SelectedLagRidge),
    }


class SelectedLagRidge:
    """Per indicator keep only the lag with the largest |corr| with g (fit data only)."""

    def fit(self, X, y):
        self.cols = ["momentum"] + [max((f"{k}_L{L}" for L in LAGS), key=lambda c: abs(X[c].corr(y)))
                                    for k in INDICATORS]
        self.m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 26))).fit(X[self.cols], y)
        return self

    def predict(self, X):
        return self.m.predict(X[self.cols])


def rolling_predictions(c: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=c.index)
    out["zero"] = 0.0
    out["mean"] = pd.Series({t: c.loc[c.index <= t - 2, "g"].dropna().mean() for t in c.index})
    out["momentum"] = SHIFT_H * c["momentum"]
    for name, (cols, make) in predictors().items():
        preds = {}
        for t in c.index:
            tr = c.loc[(c.index <= t - 2)].dropna(subset=cols + ["g"])
            x = c.loc[[t], cols]
            if len(tr) < MIN_TRAIN or x.isna().any(axis=None):
                continue
            preds[t] = make().fit(tr[cols], tr["g"]).predict(x)[0]
        out[name] = pd.Series(preds)
    return out


def main():
    global MACRO_COLS
    c = city_series()
    c = c.join(macro_features(c.index))
    MACRO_COLS = [f"{k}_L{L}" for k in INDICATORS for L in LAGS]
    train_q = c["quarter"] < VALID_START

    # ---- 1. which lag matters? (training quarters only)
    tr = c[train_q]
    lag_corr = pd.DataFrame({INDICATORS[k][0]: {f"lag_{L}q": tr["g"].corr(tr[f"{k}_L{L}"]) for L in LAGS}
                             for k in INDICATORS}).T.round(2)
    lag_corr.insert(0, "publication_lag_q", [INDICATORS[k][2] for k in INDICATORS])
    lag_corr.loc["(reference) market rise over the last year"] = [None] + [round(tr["g"].corr(tr["momentum"]), 2)] + [None] * 3
    lag_corr.to_csv(OUT / "lag_corr.csv")

    # ---- 2. rolling out-of-sample predictions
    pred = rolling_predictions(c)
    pred.insert(0, "g", c["g"])
    pred.insert(0, "quarter", c["quarter"])
    pred.to_csv(OUT / "predictions.csv", index=False)

    periods = {"backtest within training (2012Q1-2024Q2)": (FIRST_EVAL, VALID_START),
               "validation (2024Q3-2025Q2)": (VALID_START, TEST_START)}
    methods = ["zero", "mean", "momentum", "momentum_ols", "macro", "macro_only", "macro_sel"]
    rows = []
    for lab, (a, b) in periods.items():
        p = pred[(pred["quarter"] >= a) & (pred["quarter"] < b)].dropna(subset=methods)
        for m in methods:
            e = p[m] - p["g"]
            rows.append({"period": lab, "method": m, "n_quarters": len(p),
                         "rmse_pct": 100 * np.sqrt((e ** 2).mean()), "mean_bias_pct": 100 * e.mean()})
    scores = pd.DataFrame(rows).round(2)
    scores.to_csv(OUT / "scores.csv", index=False)

    # ---- 3. weights of the final pre-validation fit
    cols, make = predictors()["macro"]
    fit_rows = c[train_q].dropna(subset=cols + ["g"])
    model = make().fit(fit_rows[cols], fit_rows["g"])
    coef = pd.Series(model[-1].coef_, index=cols)
    tab = pd.DataFrame({INDICATORS[k][0]: {f"lag_{L}q": coef[f"{k}_L{L}"] for L in LAGS} for k in INDICATORS}).T
    tab.loc["market rise over the last year"] = [coef["momentum"], None, None, None]
    tab = (tab * 100).round(2)   # % of log price per 1 s.d. of the feature
    tab.to_csv(OUT / "coefficients.csv")

    # ---- figures
    fig, ax = plt.subplots(figsize=(10, 4))
    x = c["quarter"].str[:4].astype(int) + (c["quarter"].str[-1].astype(int) - 1) / 4
    ax.plot(x, 100 * pred["g"], color="black", lw=1.8, label="Actual move g")
    for m, col, lab in [("momentum", "#a0aec0", "Extend the recent rise"), ("macro", "#dd6b20", "Economic data + recent rise (Ridge)")]:
        ax.plot(x, 100 * pred[m], color=col, lw=1.4, label=lab)
    ax.axhline(0, color="black", lw=.5)
    ax.axvspan(2024.5, 2025.5, color="#a0aec0", alpha=.25, lw=0)
    ax.axvspan(2025.5, x.max() + .25, color="#a0aec0", alpha=.5, lw=0)
    ax.set_ylabel("Market move (%, log difference x 100)")
    ax.set_title("Stage 1: how far the 23-ward market moved from its level 2-5 quarters earlier\n"
                 "(each prediction is fitted on past data only)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "stage1_predictions.png")
    plt.close(fig)

    with pd.option_context("display.width", 200):
        print("== Correlation by lag (training quarters) ==")
        print(lag_corr.to_string())
        print("\n== Prediction error ==")
        print(scores.to_string(index=False))
        print(f"\nRidge regularization strength alpha = {model[-1].alpha_:.3g}")
        print("== Ridge weights (% per 1 s.d. of the feature) ==")
        print(tab.to_string())


if __name__ == "__main__":
    main()
