"""Improvement experiments on the VALIDATION period only (test not touched).

A. Bias correction: move the market level forward by the recent rise (shift = ward / city)
B. Fewer economic indicators: all / rates only / year-on-year changes only
C. Drop the ward's recent rise (ward_mom) from the inputs

GBT settings come from outputs/models/params.json (chosen by train.py).
Output: outputs/models/experiments_valid.csv

Run:  .venv/bin/python src/experiments.py
"""

from __future__ import annotations

import json
import time

import pandas as pd

from metrics import BIAS, MED, W10, score_groups
from models import GBT, Linear, StationRule, WardRule
from prepare import ROOT
from train import OUT, load_model_data


def main():
    p = json.loads((OUT / "params.json").read_text())
    df = load_model_data()
    train = df[(df["split"] == "train") & (df["成約価格フラグ"] == 0)]
    valid = df[df["split"] == "valid"]
    sets = [(valid[valid["成約価格フラグ"] == 0], "transaction"), (valid[valid["成約価格フラグ"] == 1], "contract")]

    exps = [("A", WardRule(s)) for s in (None, "ward", "city")]
    exps += [("A", StationRule(s)) for s in (None, "ward", "city")]
    exps += [("A", Linear(shift=s, **p["linear"])) for s in (None, "city")]
    exps += [("A", GBT(shift=s, **p["gbt"])) for s in (None, "ward", "city")]
    exps += [("C", GBT(mom=False, **p["gbt"]))]
    exps += [("B", GBT(macro=m, **p["gbt_macro"])) for m in ("all", "rates", "changes")]
    exps += [("B", GBT(macro="changes", mom=False, **p["gbt_macro"]))]

    rows = []
    for grp, m in exps:
        t = time.time()
        m.fit(train)
        for d, lab in sets:
            rows += [{"experiment": grp, "model": m.name, **r} for r in score_groups(d, m.predict(d), lab)]
        print(f"{m.name}  ({time.time() - t:.0f}s)", flush=True)
    res = pd.DataFrame(rows).round(2)
    res.to_csv(OUT / "experiments_valid.csv", index=False)
    show = res[res["subset"] == "all"].pivot_table(
        index=["experiment", "model"], columns="data",
        values=[MED, W10, BIAS], sort=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(show.to_string())
        print(res[res["subset"] == "40m2+"].pivot_table(
            index=["experiment", "model"], columns="data",
            values=[MED, BIAS], sort=False).to_string())


if __name__ == "__main__":
    main()
