"""3. Evaluation: final evaluation on the test period (2025Q3 to 2026Q2). Run only once.

All models and settings were fixed using the validation period only (params.json,
exp_adjusted.py, exp_extra.py). Nothing is changed here: the models are refitted on the
transaction survey for the training + validation periods (up to 2025Q2) and then predict
the test period. The settings are not tuned after looking at the test results.

Models compared
  No ML   ward price per m2 x area, station price per m2 x area (raw market level)
  ML      linear regression (raw market level)
          gradient boosting version 5 (raw market level, no trend input)
          gradient boosting final model (adjusted market level + renovation + layout type)

Output: outputs/test/test_results.csv, test_by_quarter.csv, test_predictions.csv
Run:    .venv/bin/python src/evaluate.py
"""

from __future__ import annotations

import json

import pandas as pd

from features import AttrAdjuster, add_extra, add_market_levels
from glossary import english
from metrics import BIAS, MED, N, W10, score, score_groups
from models import GBT, Linear, StationRule, WardRule
from prepare import ROOT, load_clean

OUT = ROOT / "outputs" / "test"
OUT.mkdir(parents=True, exist_ok=True)
PRM = json.loads((ROOT / "outputs" / "models" / "params.json").read_text())
FINAL_GROUPS = ("renovation", "layout")
FINAL_NAME = "Gradient boosting (final: adjusted market level + renovation + layout)"


def build(clean, adjuster=None):
    df = add_extra(add_market_levels(clean, adjuster))
    return df.dropna(subset=["ward_lag"]).reset_index(drop=True)


def main():
    clean = load_clean()
    fit_rows = lambda d: d[(d["split"] != "test") & (d["成約価格フラグ"] == 0)]
    adj = AttrAdjuster().fit(fit_rows(clean))
    data = {"raw": build(clean), "adj": build(clean, adj)}

    runs = [("raw", "No ML", WardRule()),
            ("raw", "No ML", StationRule()),
            ("raw", "ML", Linear(**PRM["linear"])),
            ("raw", "ML", GBT(mom=False, **PRM["gbt"])),
            ("adj", "ML", GBT(mom=False, groups=FINAL_GROUPS, **PRM["gbt"]))]
    names = ["Ward price per m2 x area", "Station price per m2 x area", "Linear regression",
             "Gradient boosting (version 5)", FINAL_NAME]

    rows, by_q, preds = [], [], []
    for (kind, typ, m), name in zip(runs, names):
        df = data[kind]
        m.fit(fit_rows(df))
        test = df[df["split"] == "test"]
        p = pd.Series(m.predict(test), index=test.index)
        for flag, lab in [(0, "transaction"), (1, "contract")]:
            d = test[test["成約価格フラグ"] == flag]
            rows += [{"group": typ, "model": name, **r} for r in score_groups(d, p[d.index], lab)]
            for q, g in d.groupby("quarter"):
                by_q.append({"model": name, "data": lab, "quarter": q, **score(g["価格_円"], p[g.index])})
        if name == FINAL_NAME:
            preds = test[["quarter", "成約価格フラグ", "市区町村名", "最寄駅：名称", "面積_㎡", "築年数",
                          "駅距離_分", "間取り", "改装", "価格_円"]].assign(予測価格_円=p.round(-4))
        print(name, flush=True)

    res = pd.DataFrame(rows).round(2)
    res.to_csv(OUT / "test_results.csv", index=False)
    pd.DataFrame(by_q).round(2).to_csv(OUT / "test_by_quarter.csv", index=False)
    # English column names and category values (ward names in English; station names stay as in the source)
    english(preds).to_csv(OUT / "test_predictions.csv", index=False)
    with pd.option_context("display.width", 250):
        for grp in ["all", "40m2+"]:
            print(f"== Test period, {grp} ==")
            print(res[res["subset"] == grp].pivot_table(index="model", columns="data", sort=False,
                  values=[N, MED, W10, BIAS]).to_string())
        q = pd.DataFrame(by_q).round(2)
        print("== Final model by quarter ==")
        print(q[q["model"] == FINAL_NAME][
            ["data", "quarter", N, MED, W10, BIAS]].to_string(index=False))


if __name__ == "__main__":
    main()
