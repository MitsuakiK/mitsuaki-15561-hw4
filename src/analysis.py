"""4. Analysis: what the final model looks at, and where it misses.

Uses
  * the final model (same as evaluate.py; trained on the transaction survey up to June 2025)
  * the test-period predictions (outputs/test/test_predictions.csv)
Nothing here is used to change settings or to re-select the model (the test set is only looked at).

Outputs (outputs/analysis/)
  importance.csv / .png      which inputs matter (how much the error grows when that column is shuffled)
  effect_age_walk.png        effect of building age, walk time and floor area (change one, keep the rest)
  effect_combo.png           combined effects (age x walk time, age x renovation)
  effect_single.csv / effect_combo.csv   the numbers behind the two effect charts
  errors_by_group.csv        error by ward, floor area, building age, price range, walk time and renovation
  errors_by_group.png, errors_by_ward.png
  pred_vs_actual.png         predicted vs. actual prices
  big_misses.csv             the largest misses
Run:  .venv/bin/python src/analysis.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import FINAL_GROUPS, PRM, build
from features import AttrAdjuster
from glossary import WARDS, en
from metrics import BIAS, MED, N, W10
from models import GBT
from prepare import ROOT, load_clean

OUT = ROOT / "outputs" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY, LIGHT = "#2b6cb0", "#dd6b20", "#718096", "#cbd5e0"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.color": "#edf2f7", "axes.axisbelow": True})
# model input (source column name) -> chart label
LABELS = {"面積_㎡": "Floor area", "築年数": "Building age", "駅距離_分": "Walk time", "部屋数": "Number of rooms",
          "市区町村名": "Ward", "建物の構造": "Structure", "ward_lag": "Ward market level",
          "station_rel_lag": "Station market level (vs. ward)", "station_n_log": "Number of sales at the station",
          "district_rel": "District effect", "改装済み": "Renovated or not",
          "間取り型": "Layout type (LDK etc.)", "納戸あり": "Storage room (S)"}
# English column names / values of the analysis tables
INC = "error_increase_pts"
SEED = 0


def fit_final():
    clean = load_clean()
    fit = lambda d: d[(d["split"] != "test") & (d["成約価格フラグ"] == 0)]
    df = build(clean, AttrAdjuster().fit(fit(clean)))
    m = GBT(mom=False, groups=FINAL_GROUPS, **PRM["gbt"]).fit(fit(df))
    return m, df[df["split"] == "test"]


def ape_median(m, X, y):
    return 100 * np.median(np.abs(np.exp(m.model.predict(X) - y) - 1))


def importance(m, test):
    t = test[test["成約価格フラグ"] == 0].sample(6000, random_state=SEED)
    X, y = m._prep(t), (t["lu"] - m._base(t)).to_numpy()
    base = ape_median(m, X, y)
    rng = np.random.default_rng(SEED)
    rows = []
    for c in X.columns:
        inc = []
        for _ in range(5):
            Xp = X.copy()
            Xp[c] = Xp[c].to_numpy()[rng.permutation(len(Xp))]
            inc.append(ape_median(m, Xp, y) - base)
        rows.append({"input": LABELS.get(c, c), "feature": en(c), "error_before_pct": base,
                     "error_shuffled_pct": base + np.mean(inc), INC: np.mean(inc)})
    imp = pd.DataFrame(rows).sort_values(INC, ascending=False).round(2)
    imp.to_csv(OUT / "importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    r = imp.iloc[::-1]
    ax.barh(r["input"], r[INC], color=BLUE, height=0.6)
    for yv, v in enumerate(r[INC]):
        ax.text(v + 0.1, yv, f"{v:.1f}", va="center", fontsize=8, color="#2d3748")
    ax.set_xlabel("Increase in median error when that input is shuffled (percentage points; e.g. 11.1% -> 26.6% is +15.5)")
    ax.set_title(f"Which inputs matter (test period, transaction survey; error as is {base:.1f}%)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "importance.png")
    plt.close(fig)
    return imp, base


def curve(m, t, col, grid, fixed=None):
    """Average predicted price per m2 when every row's `col` is set to each grid value (other inputs kept)."""
    X = m._prep(t)
    if fixed:
        for k, v in fixed.items():
            X[k] = v
    out = []
    for g in grid:
        Xg = X.copy()
        Xg[col] = g
        out.append(np.exp(m.model.predict(Xg)).mean())
    return np.array(out)


def effects(m, test):
    t = test[test["成約価格フラグ"] == 0].sample(3000, random_state=SEED)
    specs = [("築年数", np.arange(0, 56, 1), 20, "Building age (years)", "a 20-year-old unit"),
             ("駅距離_分", np.arange(1, 26, 1), 5, "Walk time (minutes)", "a 5-minute walk"),
             ("面積_㎡", np.arange(15, 151, 5), 60, "Floor area (m²)", "60 m²")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    tabs = {}
    for ax, (col, grid, ref, xl, rl) in zip(axes, specs):
        c = curve(m, t, col, grid)
        rel = 100 * (c / c[list(grid).index(ref)] - 1)
        tabs[en(col)] = pd.Series(rel, index=grid)
        ax.plot(grid, rel, color=BLUE, lw=2)
        ax.axhline(0, color=GRAY, lw=.8)
        ax.set_xlabel(xl)
        ax.set_title(f"{xl.split(' (')[0]} (vs. {rl})", loc="left", fontsize=10)
    axes[0].set_ylabel("Difference in price per m² (%)")
    fig.suptitle("Learned effects: change one input, keep everything else (average over 3,000 test-period sales)", y=1.03)
    fig.savefig(OUT / "effect_age_walk.png")
    plt.close(fig)

    # combined effects: if the two lines are not parallel, the effects do not simply add up
    age = np.arange(0, 56, 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    combo = {}
    for walk, col, ls in [(3, BLUE, "-"), (15, ORANGE, "--")]:
        c = curve(m, t, "築年数", age, {"駅距離_分": walk})
        combo[f"{walk}-minute walk"] = c
    ref = combo["3-minute walk"][0]
    for (lab, c), col, ls in zip(combo.items(), [BLUE, ORANGE], ["-", "--"]):
        axes[0].plot(age, 100 * (c / ref - 1), color=col, lw=2, ls=ls, label=lab)
    axes[0].set_title("Building age x walk time (vs. a new unit, 3-minute walk)", loc="left", fontsize=10)
    renov = {}
    for r_, lab in [(0.0, "Not renovated"), (1.0, "Renovated")]:
        renov[lab] = curve(m, t, "築年数", age, {"改装済み": r_})
    ref = renov["Not renovated"][0]
    for (lab, c), col, ls in zip(renov.items(), [GRAY, ORANGE], ["-", "--"]):
        axes[1].plot(age, 100 * (c / ref - 1), color=col, lw=2, ls=ls, label=lab)
    axes[1].set_title("Building age x renovation (vs. a new, not renovated unit)", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xlabel("Building age (years)")
        ax.axhline(0, color=GRAY, lw=.8)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Difference in price per m² (%)")
    fig.suptitle("Combined effects: if the gap between the two lines changes with age, the effects do not simply add up", y=1.03)
    fig.savefig(OUT / "effect_combo.png")
    plt.close(fig)

    curves = pd.DataFrame({"age_years": age,
                           **{f"walk{k.split('-')[0]}": 100 * (v / combo["3-minute walk"][0] - 1) for k, v in combo.items()},
                           "not_renovated": 100 * (renov["Not renovated"] / renov["Not renovated"][0] - 1),
                           "renovated": 100 * (renov["Renovated"] / renov["Not renovated"][0] - 1)})
    curves.round(2).to_csv(OUT / "effect_combo.csv", index=False)
    pd.concat({k: v for k, v in tabs.items()}, names=["input", "value"]).rename("price_per_m2_diff_pct").round(2) \
        .to_csv(OUT / "effect_single.csv")
    gap_walk = 100 * (combo["15-minute walk"] / combo["3-minute walk"] - 1)
    gap_renov = 100 * (renov["Renovated"] / renov["Not renovated"] - 1)
    tab = pd.DataFrame({"walk15_vs_walk3_pct": gap_walk, "renovated_vs_not_pct": gap_renov},
                       index=age).loc[[0, 5, 10, 20, 30, 40, 50]].round(1)
    tab.index.name = "age_years"
    single = pd.DataFrame(tabs).round(1)
    return single, tab


def bins(df):
    """Groups for the error table. df: test_predictions.csv (English column names; areas come in 5 m² steps)."""
    # categories in the same order as the original (Japanese) labels, so the table rows keep their order
    return {
        "ward": pd.Categorical(df["ward"], categories=[WARDS[w] for w in sorted(WARDS)]),
        "floor_area": pd.cut(df["area_m2"], [0, 25, 40, 60, 80, 200],
                             labels=["<=25m2", "30-40m2", "45-60m2", "65-80m2", "85m2+"]),
        "building_age": pd.cut(df["age_years"], [-1, 5, 15, 25, 35, 45, 200],
                               labels=["<=5y", "6-15y", "16-25y", "26-35y", "36-45y", "46y+"]),
        "price_range": pd.cut(df["price_yen"], [0, 3e7, 5e7, 8e7, 1.2e8, 1e12],
                              labels=["<30M yen", "30-50M yen", "50-80M yen", "80-120M yen", "120M+ yen"]),
        "walk_time": pd.cut(df["walk_min"], [-1, 5, 10, 15, 200], labels=["<=5min", "6-10min", "11-15min", "16min+"]),
        "renovation": pd.Categorical(df["renovation"].fillna("not stated"),
                                     categories=["renovated", "not renovated", "not stated"]),
    }


def errors_by_group():
    p = pd.read_csv(ROOT / "outputs" / "test" / "test_predictions.csv")
    p["ratio"] = p["predicted_price_yen"] / p["price_yen"] - 1
    rows = []
    for flag, lab in [(0, "transaction"), (1, "contract")]:
        d = p[p["contract_price"] == flag]
        for k, s in bins(d).items():
            for v, g in d.groupby(s, observed=True):
                if len(g) < 50:
                    continue
                rows.append({"data": lab, "dimension": k, "bin": v, N: len(g),
                             MED: 100 * g["ratio"].abs().median(),
                             W10: 100 * (g["ratio"].abs() <= .1).mean(),
                             BIAS: 100 * g["ratio"].median()})
    res = pd.DataFrame(rows).round(1)
    res.to_csv(OUT / "errors_by_group.csv", index=False)

    keys = {"floor_area": "Floor area", "building_age": "Building age", "price_range": "Actual price",
            "renovation": "Renovation"}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, (k, title) in zip(axes, keys.items()):
        r = res[(res["data"] == "transaction") & (res["dimension"] == k)]
        ax.bar(r["bin"].astype(str), r[MED], color=BLUE, width=0.6)
        for i, v in enumerate(r[MED]):
            ax.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.tick_params(axis="x", labelsize=8, rotation=30)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Median absolute error of the price (%)")
    fig.suptitle("Which units are hard to price (test period, transaction survey)", y=1.03)
    fig.savefig(OUT / "errors_by_group.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = res[(res["data"] == "transaction") & (res["dimension"] == "ward")].sort_values(MED)
    ax.bar(w["bin"], w[MED], color=BLUE, width=0.6)
    ax.tick_params(axis="x", rotation=60, labelsize=8)
    ax.set_ylabel("Median absolute error of the price (%)")
    ax.set_title("Error by ward (test period, transaction survey)", loc="left")
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "errors_by_ward.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (flag, lab) in zip(axes, [(0, "Transaction survey"), (1, "Agent contract prices")]):
        d = p[p["contract_price"] == flag]
        ax.hexbin(d["price_yen"] / 1e4, d["predicted_price_yen"] / 1e4, xscale="log", yscale="log", gridsize=45,
                  bins="log", cmap="Blues", mincnt=1, extent=(np.log10(800), np.log10(4e4)) * 2)
        lim = [800, 4e4]
        ax.plot(lim, lim, color=GRAY, lw=1)
        for f in (0.9, 1.1):
            ax.plot(lim, [l * f for l in lim], color=GRAY, lw=.6, ls="--")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Actual price (¥10,000, log scale)")
        ax.set_title(lab, loc="left", fontsize=10)
    axes[0].set_ylabel("Predicted price (¥10,000, log scale)")
    fig.suptitle("Predicted vs. actual (test period). Dashed lines = ±10%", y=1.0)
    fig.savefig(OUT / "pred_vs_actual.png")
    plt.close(fig)

    d = p[p["contract_price"] == 0].assign(error_pct=lambda x: (100 * x["ratio"]).round(0))
    big = pd.concat([d.nsmallest(8, "ratio"), d.nlargest(8, "ratio")])
    big = big.drop(columns=["contract_price", "ratio"])
    big.to_csv(OUT / "big_misses.csv", index=False)
    share_big = {lab: round(100 * (p.loc[p["contract_price"] == f, "ratio"].abs() > .3).mean(), 1)
                 for f, lab in [(0, "transaction"), (1, "contract")]}
    return res, big, share_big


def main():
    res, big, share_big = errors_by_group()
    m, test = fit_final()
    imp, base = importance(m, test)
    single, combo = effects(m, test)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(f"== Input importance (error as is {base:.2f}%) ==")
        print(imp.to_string(index=False))
        print("\n== Difference in price per m2 when one input is changed (%) ==")
        print(single.loc[[c for c in single.index if c in (0, 1, 3, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150)]].to_string())
        print("\n== Combined effects ==")
        print(combo.to_string())
        print("\n== Error by group ==")
        print(res[res["dimension"] != "ward"].to_string(index=False))
        print(res[res["dimension"] == "ward"].sort_values(["data", MED]).to_string(index=False))
        print("\nShare missed by more than 30% (%):", share_big)
        print(big.to_string(index=False))


if __name__ == "__main__":
    main()
