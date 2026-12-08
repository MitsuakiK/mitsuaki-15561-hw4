"""Do the MLIT columns not used so far (renovation, zoning / floor-area ratio / building
coverage, layout type, use) help as extra inputs? Built on the improvement-A model
(attribute-adjusted market level) and compared on the validation period only.
The test period is not used.

Output: outputs/models/exp_extra_valid.csv
Run:    .venv/bin/python src/exp_extra.py
"""

from __future__ import annotations

import json

import pandas as pd

from features import EXTRA_GROUPS, AttrAdjuster, add_extra, add_market_levels
from metrics import BIAS, MED, W10, score_groups
from models import GBT
from prepare import load_clean
from train import OUT


def main():
    prm = json.loads((OUT / "params.json").read_text())
    clean = load_clean()
    adj = AttrAdjuster().fit(clean[(clean["split"] == "train") & (clean["成約価格フラグ"] == 0)])
    df = add_extra(add_market_levels(clean, adj)).dropna(subset=["ward_lag"]).reset_index(drop=True)
    train = df[(df["split"] == "train") & (df["成約価格フラグ"] == 0)]
    valid = df[df["split"] == "valid"]

    # The last combination is the two groups that helped on both price sources
    # (added after looking at the validation results)
    variants = [()] + [(g,) for g in EXTRA_GROUPS] + [tuple(EXTRA_GROUPS), ("renovation", "layout")]
    rows = []
    for groups in variants:
        m = GBT(mom=False, groups=groups, **prm["gbt"]).fit(train)
        for flag, lab in [(0, "transaction"), (1, "contract")]:
            d = valid[valid["成約価格フラグ"] == flag]
            rows += [{"model": m.name, **r} for r in score_groups(d, m.predict(d), lab)]
        print(m.name, flush=True)
    res = pd.DataFrame(rows).round(2)
    res.to_csv(OUT / "exp_extra_valid.csv", index=False)
    with pd.option_context("display.width", 250):
        for grp in ["all", "40m2+"]:
            print(f"== {grp} ==")
            print(res[res["subset"] == grp].pivot_table(index="model", columns="data", sort=False,
                  values=[MED, W10, BIAS]).to_string())


if __name__ == "__main__":
    main()
