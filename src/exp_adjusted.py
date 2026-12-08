"""Improvement A: does an "attribute-adjusted market level" help? (validation period only,
the test period is not used).

  raw : ward / station market level = median of the actual price per m² (as before)
  adj : ward / station market level = median price per m² converted to "an average property"
        (the effect of each attribute is estimated on the training-period transaction survey only)

Output: outputs/models/exp_adjusted_valid.csv, outputs/models/attr_effects_train.csv
Run:    .venv/bin/python src/exp_adjusted.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from features import AttrAdjuster, add_market_levels
from glossary import english
from metrics import BIAS, MED, W10, score_groups
from models import GBT, StationRule, WardRule
from prepare import load_clean
from train import OUT


def build(adjuster=None):
    df = add_market_levels(load_clean(), adjuster)
    return df.dropna(subset=["ward_lag"]).reset_index(drop=True)


def level_noise(df):
    w = df.groupby(["市区町村名", "qi"])["ward_lag"].first().unstack(0).sort_index()
    return 100 * w.diff().std().mean()


def main():
    prm = json.loads((OUT / "params.json").read_text())
    clean = load_clean()
    adj = AttrAdjuster().fit(clean[(clean["split"] == "train") & (clean["成約価格フラグ"] == 0)])
    english(adj.table().to_frame("effect_pct")).to_csv(OUT / "attr_effects_train.csv")

    data = {"raw": build(None), "adj": build(adj)}
    print("Quarter-to-quarter noise of the ward market level (%):", {k: round(level_noise(v), 2) for k, v in data.items()})

    runs = [("raw", WardRule()), ("raw", StationRule()),
            ("adj", WardRule()), ("adj", StationRule()),
            ("adj", StationRule("attr_effect")),
            ("raw", GBT(mom=False, **prm["gbt"])),
            ("adj", GBT(mom=False, **prm["gbt"])),
            ("adj", GBT(mom=False, shift="attr_effect", **prm["gbt"]))]
    rows = []
    for kind, m in runs:
        df = data[kind]
        train = df[(df["split"] == "train") & (df["成約価格フラグ"] == 0)]
        valid = df[df["split"] == "valid"]
        m.fit(train)
        name = ("[adjusted level] " if kind == "adj" else "[raw level] ") + m.name
        for flag, lab in [(0, "transaction"), (1, "contract")]:
            d = valid[valid["成約価格フラグ"] == flag]
            rows += [{"model": name, **r} for r in score_groups(d, m.predict(d), lab)]
        print(name, flush=True)
    res = pd.DataFrame(rows).round(2)
    res.to_csv(OUT / "exp_adjusted_valid.csv", index=False)
    with pd.option_context("display.width", 250):
        for grp in ["all", "40m2+"]:
            print(f"== {grp} ==")
            print(res[res["subset"] == grp].pivot_table(index="model", columns="data", sort=False,
                  values=[MED, W10, BIAS]).to_string())
    print(english(adj.table().to_frame("effect_pct")).to_string())


if __name__ == "__main__":
    main()
