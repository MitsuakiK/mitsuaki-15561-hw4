"""2. Model building: fit on the training period, choose settings on the validation period.

The test period is NOT touched here (see evaluate.py).
  train = 2005Q3 … 2024Q2 (rows without a market level, i.e. the first quarters, dropped)
  valid = 2024Q3 … 2025Q2
Models are fitted on the transaction survey only. Settings are chosen by the log-price
RMSE on the validation-period transaction survey.

Outputs: outputs/models/tuning.csv, valid_results.csv, params.json

Run:  .venv/bin/python src/train.py
"""

from __future__ import annotations

import itertools
import json
import time

import pandas as pd

from features import add_market_levels
from metrics import MED, RMSE, score, score_groups
from models import GBT, Linear, StationRule, WardRule
from prepare import ROOT, load_clean

OUT = ROOT / "outputs" / "models"
OUT.mkdir(parents=True, exist_ok=True)

GBT_GRID = {"max_leaf_nodes": [31, 127, 255], "min_samples_leaf": [20, 100], "learning_rate": [0.05]}
LINEAR_GRID = {"alpha": [0.1, 1.0, 10.0]}


def load_model_data() -> pd.DataFrame:
    df = add_market_levels(load_clean())
    n0 = len(df)
    df = df.dropna(subset=["ward_lag"]).reset_index(drop=True)
    df.attrs["dropped_no_market_level"] = n0 - len(df)
    return df


def main():
    df = load_model_data()
    print(f"Dropped rows in the first quarters with no market level yet: {df.attrs['dropped_no_market_level']:,} rows")
    train = df[(df["split"] == "train") & (df["成約価格フラグ"] == 0)]
    valid = df[df["split"] == "valid"]
    v_tx, v_sei = valid[valid["成約価格フラグ"] == 0], valid[valid["成約価格フラグ"] == 1]
    print(f"Training {len(train):,} rows ({train['quarter'].min()}-{train['quarter'].max()})  "
          f"Validation: transaction {len(v_tx):,} / contract {len(v_sei):,}")

    # ---- tuning
    tuning, best = [], {}
    for kind, grid in [("linear", LINEAR_GRID), ("gbt", GBT_GRID), ("gbt_macro", GBT_GRID)]:
        for vals in itertools.product(*grid.values()):
            p = dict(zip(grid.keys(), vals))
            t = time.time()
            m = Linear(**p) if kind == "linear" else GBT(macro=(kind == "gbt_macro"), **p)
            m.fit(train)
            s = score(v_tx["価格_円"], m.predict(v_tx))
            it = getattr(getattr(m, "model", None), "n_iter_", None)
            tuning.append({"model": kind, **p, "n_iter": it, **s, "seconds": round(time.time() - t, 1)})
            print(kind, p, f"RMSE={s[RMSE]:.4f}  median error={s[MED]:.2f}%  it={it}")
            if kind not in best or s[RMSE] < best[kind][1]:
                best[kind] = (p, s[RMSE])
    pd.DataFrame(tuning).round(4).to_csv(OUT / "tuning.csv", index=False)
    params = {k: v[0] for k, v in best.items()}
    params["gbt_raw"] = params["gbt"]
    (OUT / "params.json").write_text(json.dumps(params, indent=2))

    # ---- all models with the chosen settings, on validation
    models = [WardRule(), StationRule(), Linear(**params["linear"]),
              GBT(target="lu", **params["gbt_raw"]), GBT(**params["gbt"]),
              GBT(macro=True, **params["gbt_macro"])]
    rows = []
    for m in models:
        m.fit(train)
        for d, lab in [(v_tx, "transaction"), (v_sei, "contract")]:   # validation period
            rows += [{"model": m.name, **r} for r in score_groups(d, m.predict(d), lab)]
    res = pd.DataFrame(rows).round(2)
    res.to_csv(OUT / "valid_results.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.drop(columns=[RMSE]).to_string(index=False))


if __name__ == "__main__":
    main()
