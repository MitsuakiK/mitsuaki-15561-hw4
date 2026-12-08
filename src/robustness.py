"""Does the accuracy hold for other periods and other ways of splitting the data?
(Settings are not changed, and nothing is tuned after looking at these results.)

1. walk   rolling test, moved one year at a time
          Test year Y = July of Y to June of Y+1 (Y = 2015 ... 2025). Trained only on earlier sales.
          The attribute effects (AttrAdjuster) are also re-estimated from that training data each time.
          Y = 2025 is the same as the main test in evaluate.py.
2. random random split: 2/3 training, 1/3 test (units from all periods mixed together).
          The model can learn from other sales in the same period, so this is easier than real use.

Models  No ML: ward / station price per m2 x area (raw market level),
        final model: gradient boosting (adjusted market level + renovation + layout type)
The market levels (ward / station medians 2 to 5 quarters earlier) are built the same way in both.

Output: outputs/test/robust_walk.csv, robust_random.csv, robust_walk.png
Run:    .venv/bin/python src/robustness.py [walk|random|plot]
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import AttrAdjuster, add_extra, add_market_levels
from metrics import BIAS, MED, W10, score_groups
from models import GBT, StationRule, WardRule
from prepare import ROOT, load_clean

OUT = ROOT / "outputs" / "test"
OUT.mkdir(parents=True, exist_ok=True)
PRM = json.loads((ROOT / "outputs" / "models" / "params.json").read_text())
FINAL_GROUPS = ("renovation", "layout")
WARD_RULE, STATION_RULE = "No ML: ward price per m2 x area", "No ML: station price per m2 x area"
FINAL = "Final model: gradient boosting"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110, "savefig.bbox": "tight"})


def run_fold(clean: pd.DataFrame, is_train: pd.Series, is_test: pd.Series, tag: dict) -> list[dict]:
    """is_train / is_test: boolean masks on clean (training uses transaction-survey rows only)."""
    tr_mask = is_train & (clean["成約価格フラグ"] == 0)
    adj = AttrAdjuster().fit(clean[tr_mask])
    clean = clean.assign(_tr=tr_mask, _te=is_test)
    raw = add_market_levels(clean).dropna(subset=["ward_lag"])
    adjd = add_extra(add_market_levels(clean, adj)).dropna(subset=["ward_lag"])
    rows = []
    for name, df, m in [(WARD_RULE, raw, WardRule()),
                        (STATION_RULE, raw, StationRule()),
                        (FINAL, adjd, GBT(mom=False, groups=FINAL_GROUPS, **PRM["gbt"]))]:
        m.fit(df[df["_tr"]])
        test = df[df["_te"]]
        for flag, lab in [(0, "transaction"), (1, "contract")]:
            d = test[test["成約価格フラグ"] == flag]
            if len(d) >= 200:
                rows += [{**tag, "model": name, **r} for r in score_groups(d, m.predict(d), lab)]
    return rows


def walk(clean):
    out = OUT / "robust_walk.csv"
    rows = []
    for y in range(2015, 2026):
        start, end = f"{y}Q3", f"{y + 1}Q3"
        tag = {"test_period": f"{y}-07 to {y + 1}-06", "training_data_until": f"{y}-06"}
        rows += run_fold(clean, clean["quarter"] < start,
                         (clean["quarter"] >= start) & (clean["quarter"] < end), tag)
        pd.DataFrame(rows).round(2).to_csv(out, index=False)
        print(tag["test_period"], flush=True)
    res = pd.DataFrame(rows).round(2)
    plot_walk(res)
    show(res, "test_period")


def random_split(clean):
    rng = np.random.default_rng(0)
    is_test = pd.Series(rng.random(len(clean)) < 1 / 3, index=clean.index)
    rows = run_fold(clean, ~is_test, is_test, {"split": "Random: 2/3 training, 1/3 test (all periods)"})
    # For reference: the same random 1/3, keeping only the period of the time-based test (from July 2025)
    recent = is_test & (clean["quarter"] >= "2025Q3")
    rows += run_fold(clean, ~is_test, recent, {"split": "Random (only units sold Jul 2025 to Jun 2026)"})
    res = pd.DataFrame(rows).round(2)
    res.to_csv(OUT / "robust_random.csv", index=False)
    show(res, "split")


def plot_walk(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    top = res.loc[res["data"] == "transaction", MED].max() + 2
    colors = {WARD_RULE: "#cbd5e0", STATION_RULE: "#a0aec0", FINAL: "#2b6cb0"}
    for ax, (grp, title) in zip(axes, [("all", "all sizes"), ("40m2+", "40 m² or more")]):
        r = res[(res["data"] == "transaction") & (res["subset"] == grp)]
        for name, c in colors.items():
            s = r[r["model"] == name]
            ax.plot(s["test_period"].str[:4].astype(int), s[MED], marker="o", color=c, label=name)
        ax.set_title(f"Transaction survey, {title}")
        ax.set_xlabel("Test year (July of that year to June of the next)")
        ax.set_ylim(0, top)
    axes[0].set_ylabel("Median absolute error of the price (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Rolling test: each year predicted by a model trained only on earlier data", y=1.04)
    fig.savefig(OUT / "robust_walk.png")
    plt.close(fig)


def show(res, key):
    with pd.option_context("display.width", 250):
        print(res.pivot_table(index=[key, "model"], columns=["data", "subset"], sort=False,
                              values=MED).to_string())
        print(res[res["model"] == FINAL].pivot_table(index=key, columns=["data", "subset"],
              sort=False, values=[W10, BIAS]).to_string())


if __name__ == "__main__":
    what = sys.argv[1:] or ["walk", "random"]
    if what == ["plot"]:          # only redraw the chart from the saved CSV
        plot_walk(pd.read_csv(OUT / "robust_walk.csv"))
        sys.exit()
    clean = load_clean()
    if "random" in what:
        random_split(clean)
    if "walk" in what:
        walk(clean)
