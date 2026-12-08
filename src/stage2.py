"""Stage 2: use the stage-1 market-move prediction ĝ inside the property model.

The property model's market level becomes  ward_lag + ĝ(t)  instead of ward_lag.
ĝ comes from outputs/stage1/predictions.csv (rolling, out of sample: each quarter's ĝ
was fitted on quarters ≤ t-2 only), so training rows use honest ĝ values too.
Early quarters without a macro ĝ (not enough history) fall back to the momentum ĝ.

Validation period only (test not touched).  Output: outputs/models/stage2_valid.csv

Run:  .venv/bin/python src/stage2.py   (after src/stage1.py)
"""

from __future__ import annotations

import json

import pandas as pd

from metrics import BIAS, MED, W10, score_groups
from models import GBT, StationRule
from prepare import ROOT
from train import OUT, load_model_data

S1 = ROOT / "outputs" / "stage1" / "predictions.csv"


def add_stage1(df: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_csv(S1)[["quarter", "mean", "momentum", "macro"]]
    p["macro"] = p["macro"].fillna(p["momentum"])
    p = p.rename(columns={"mean": "g_mean", "momentum": "g_momentum", "macro": "g_macro"})
    return df.merge(p, on="quarter", how="left")


def main():
    prm = json.loads((OUT / "params.json").read_text())
    df = add_stage1(load_model_data())
    train = df[(df["split"] == "train") & (df["成約価格フラグ"] == 0)]
    valid = df[df["split"] == "valid"]
    sets = [(valid[valid["成約価格フラグ"] == 0], "transaction"), (valid[valid["成約価格フラグ"] == 1], "contract")]
    shifts = [None, "g_mean", "g_momentum", "g_macro"]
    models = [StationRule(s) for s in shifts] + [GBT(shift=s, mom=False, **prm["gbt"]) for s in shifts]
    rows = []
    for m in models:
        m.fit(train)
        for d, lab in sets:
            rows += [{"model": m.name, **r} for r in score_groups(d, m.predict(d), lab)]
        print(m.name, flush=True)
    res = pd.DataFrame(rows).round(2)
    res.to_csv(OUT / "stage2_valid.csv", index=False)
    for grp in ["all", "40m2+"]:
        print(f"== {grp} ==")
        print(res[res["subset"] == grp].pivot_table(index="model", columns="data", sort=False,
              values=[MED, W10, BIAS]).to_string())


if __name__ == "__main__":
    main()
