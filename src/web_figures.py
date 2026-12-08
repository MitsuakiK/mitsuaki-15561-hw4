"""English figures for the webpage (docs/figures/). Reads only saved results; refits nothing.

Needs: src/prepare.py data, outputs/test/*.csv (evaluate.py, robustness.py),
       outputs/analysis/*.csv (analysis.py), outputs/models/*.csv (train.py, exp_*.py)
Run:   .venv/bin/python src/web_figures.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from metrics import MED
from prepare import ROOT, TEST_START, VALID_START, load_clean

FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
T, A = ROOT / "outputs" / "test", ROOT / "outputs" / "analysis"
BLUE, LBLUE, ORANGE, GRAY, LGRAY, INK = "#2b6cb0", "#90cdf4", "#dd6b20", "#718096", "#cbd5e0", "#2d3748"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#a0aec0",
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.grid": True, "grid.color": "#edf2f7", "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
# model names in outputs/test/test_results.csv (evaluate.py) -> chart labels
MODEL_EN = {"Ward price per m2 x area": "No AI: ward median m² price × area",
            "Station price per m2 x area": "No AI: station median m² price × area",
            "Linear regression": "AI: linear regression",
            "Gradient boosting (version 5)": "AI: gradient boosting (earlier version)",
            "Gradient boosting (final: adjusted market level + renovation + layout)": "AI: gradient boosting (final)"}
COLOR = {"No AI": LGRAY, "AI: linear": LBLUE, "AI: gradient boosting (earlier": LBLUE, "AI: gradient boosting (final": BLUE}


def col_for(name):
    return next(c for k, c in COLOR.items() if name.startswith(k))


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def market():
    d = load_clean()
    d = d[d["成約価格フラグ"] == 0]
    q = d.groupby("quarter")["unit_man"].median()
    x = q.index.str[:4].astype(int) + (q.index.str[-1].astype(int) - 1) / 4
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(x, q.values * 10, color=BLUE, lw=2)
    v0 = int(VALID_START[:4]) + (int(VALID_START[-1]) - 1) / 4
    t0 = int(TEST_START[:4]) + (int(TEST_START[-1]) - 1) / 4
    ax.axvspan(v0, t0, color=LGRAY, alpha=.5, lw=0)
    ax.axvspan(t0, x.max() + .25, color=GRAY, alpha=.3, lw=0)
    ax.text(v0 - .2, q.max() * 10 * 1.02, "validation", ha="right", fontsize=8, color=INK)
    ax.text(t0 + .05, q.max() * 10 * 1.02, "test", fontsize=8, color=INK)
    ax.set_ylabel("Median price (¥1,000 per m²)")
    ax.set_title("Used-condo prices in Tokyo's 23 wards roughly doubled since 2013")
    ax.set_ylim(0, q.max() * 10 * 1.12)
    save(fig, "market.png")


def compare():
    r = pd.read_csv(T / "test_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharex=True)
    for ax, (data, grp, title) in zip(axes, [("transaction", "all", "Transaction survey · all sizes"),
                                             ("transaction", "40m2+", "Transaction survey · ≥ 40 m² (family size)"),
                                             ("contract", "all", "Agent contract prices · all sizes (never trained on)")]):
        s = r[(r["data"] == data) & (r["subset"] == grp)].iloc[::-1]
        names = [MODEL_EN[m] for m in s["model"]]
        ax.barh(range(len(s)), s[MED], color=[col_for(n) for n in names], height=.62)
        for i, v in enumerate(s[MED]):
            ax.text(v + .4, i, f"{v:.1f}%", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(len(s)), names if ax is axes[0] else [""] * len(s))
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[1].set_xlabel("Median absolute error of the predicted price, test period (Jul 2025 – Jun 2026)")
    axes[0].set_xlim(0, 34)
    save(fig, "compare.png")


def versions():
    v = [("No AI: ward m² price × area", 21.05, LGRAY), ("No AI: station m² price × area", 20.01, LGRAY),
         ("Linear regression", 15.39, LBLUE), ("Gradient boosting, predicts m² price directly", 12.88, LBLUE),
         ("…predicts the gap to the local market level", 12.39, LBLUE),
         ("…+ macro data as inputs (rejected)", 16.27, LGRAY),
         ("…without ward momentum (simpler)", 12.21, LBLUE),
         ("…+ 2-stage macro forecast (rejected)", 13.19, LGRAY),
         ("…market level standardized for unit mix", 11.35, LBLUE),
         ("…+ renovation flag + layout type (final)", 10.32, BLUE)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (lab, val, c) in enumerate(v[::-1]):
        ax.barh(i, val, color=c, height=.62)
        ax.text(val + .3, i, f"{val:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(v)), [x[0] for x in v[::-1]])
    ax.set_xlabel("Median absolute error, validation period (Jul 2024 – Jun 2025)")
    ax.set_title("How the model was chosen: every step judged on the validation period only")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 24)
    save(fig, "versions.png")


def walk():
    r = pd.read_csv(T / "robust_walk.csv")
    r = r[(r["data"] == "transaction")]
    # model names in robust_walk.csv (robustness.py) -> chart labels
    names = {"No ML: ward price per m2 x area": ("No AI: ward m² price × area", LGRAY, "-"),
             "No ML: station price per m2 x area": ("No AI: station m² price × area", GRAY, "-"),
             "Final model: gradient boosting": ("AI: gradient boosting (final)", BLUE, "-")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (grp, title) in zip(axes, [("all", "All sizes"), ("40m2+", "≥ 40 m² (family size)")]):
        for k, (lab, c, ls) in names.items():
            s = r[(r["model"] == k) & (r["subset"] == grp)]
            ax.plot(s["test_period"].str[:4].astype(int), s[MED], marker="o", ms=5, color=c, lw=2, label=lab)
        ax.set_title(title)
        ax.set_xlabel("Test year (July of that year – June of the next)")
        ax.set_ylim(0, 28)
    axes[0].set_ylabel("Median absolute error (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Rolling test: each year predicted by a model trained only on earlier years",
                 x=0.06, ha="left", fontweight="bold", y=1.02)
    save(fig, "rolling.png")


# "feature" column of importance.csv (analysis.py) -> chart labels
IMP_EN = {"age_years": "Building age", "area_m2": "Floor area", "station_rel_lag": "Station price level vs. ward",
          "renovated": "Renovated or not", "layout_type": "Layout type (LDK, DK, K, R…)", "ward_lag": "Ward market level",
          "district_rel": "Neighbourhood (district) effect", "walk_min": "Walk to station", "ward": "Ward",
          "rooms": "Number of rooms", "station_n_log": "Number of sales at the station", "structure": "Structure (RC, SRC…)",
          "storage_room": "Storage room (S)"}


def importance():
    r = pd.read_csv(A / "importance.csv")
    base = r["error_before_pct"].iloc[0]
    r = r.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(range(len(r)), r["error_shuffled_pct"] - base, left=base, color=BLUE, height=.6)
    for i, (after, inc) in enumerate(zip(r["error_shuffled_pct"], r["error_increase_pts"])):
        ax.text(after + .3, i, f"{after:.1f}%  (+{inc:.1f} pts)", va="center", fontsize=8.5, color=INK)
    ax.axvline(base, color=INK, lw=1)
    ax.set_yticks(range(len(r)), [IMP_EN[c] for c in r["feature"]])
    ax.set_xlim(0, r["error_shuffled_pct"].max() + 8)
    ax.set_xlabel("Median absolute error (%) after randomly shuffling that one input (test period, transactions)")
    ax.set_title(f"What the model relies on: how much worse it gets without each input (vertical line = model as is, {base:.1f}%)", fontsize=10)
    ax.grid(axis="y", visible=False)
    save(fig, "importance.png")


def effects():
    s = pd.read_csv(A / "effect_single.csv")
    specs = [("age_years", "Building age (years)", 20, "20-year-old"), ("walk_min", "Walk to station (minutes)", 5, "5-minute walk"),
             ("area_m2", "Floor area (m²)", 60, "60 m²")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, (k, xl, ref, rl) in zip(axes, specs):
        d = s[s["input"] == k]
        ax.plot(d["value"], d["price_per_m2_diff_pct"], color=BLUE, lw=2)
        ax.axhline(0, color=GRAY, lw=.8)
        ax.set_xlabel(xl)
        ax.set_title(f"vs. a {rl} unit", fontsize=10, fontweight="normal")
    axes[0].set_ylabel("Difference in price per m² (%)")
    fig.suptitle("Learned effects: change one input, keep everything else (average over 3,000 test sales)",
                 x=0.06, ha="left", fontweight="bold", y=1.03)
    save(fig, "effects.png")

    c = pd.read_csv(A / "effect_combo.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    axes[0].plot(c["age_years"], c["walk3"], color=BLUE, lw=2, label="3-minute walk")
    axes[0].plot(c["age_years"], c["walk15"], color=ORANGE, lw=2, ls="--", label="15-minute walk")
    axes[0].set_title("Age × walk: the gap stays similar (≈ additive)", fontsize=10)
    axes[1].plot(c["age_years"], c["not_renovated"], color=GRAY, lw=2, label="Not renovated")
    axes[1].plot(c["age_years"], c["renovated"], color=ORANGE, lw=2, ls="--", label="Renovated")
    axes[1].set_title("Age × renovation: the gap widens with age (interaction)", fontsize=10)
    for ax in axes:
        ax.set_xlabel("Building age (years)")
        ax.axhline(0, color=GRAY, lw=.8)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Price per m² vs. a new unit (%)")
    save(fig, "combo.png")


def errors():
    r = pd.read_csv(A / "errors_by_group.csv")
    r = r[r["data"] == "transaction"]
    # "dimension" and "bin" values of errors_by_group.csv (analysis.py) -> axis title and tick labels
    en = {"floor_area": ("Floor area", {"<=25m2": "≤25", "30-40m2": "30–40", "45-60m2": "45–60", "65-80m2": "65–80",
                                        "85m2+": "85+"}),
          "building_age": ("Building age (years)", {"<=5y": "≤5", "6-15y": "6–15", "16-25y": "16–25", "26-35y": "26–35",
                                                    "36-45y": "36–45", "46y+": "46+"}),
          "price_range": ("Actual price (¥ million)", {"<30M yen": "<30", "30-50M yen": "30–50", "50-80M yen": "50–80",
                                                       "80-120M yen": "80–120", "120M+ yen": "120+"})}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
    for ax, (k, (title, lab)) in zip(axes, en.items()):
        s = r[r["dimension"] == k]
        ax.bar([lab[v] for v in s["bin"]], s[MED], color=BLUE, width=.6)
        for i, v in enumerate(s[MED]):
            ax.text(i, v + .3, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
        ax.set_xlabel(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Median absolute error (%)")
    fig.suptitle("Where the final model struggles (test period, transactions)", x=0.06, ha="left",
                 fontweight="bold", y=1.03)
    save(fig, "errors.png")


def pred_actual():
    p = pd.read_csv(T / "test_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    lim = [800, 40000]
    fmt = FuncFormatter(lambda v, _: f"{v / 100:g}")
    for ax, (flag, title) in zip(axes, [(0, "Transaction survey"), (1, "Agent contract prices")]):
        d = p[p["contract_price"] == flag]
        ax.hexbin(d["price_yen"] / 1e4, d["predicted_price_yen"] / 1e4, xscale="log", yscale="log", gridsize=45, bins="log",
                  cmap="Blues", mincnt=1, extent=(np.log10(lim[0]), np.log10(lim[1])) * 2)
        ax.plot(lim, lim, color=INK, lw=1)
        for f in (.9, 1.1):
            ax.plot(lim, [l * f for l in lim], color=INK, lw=.6, ls="--")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xticks([1000, 2000, 5000, 10000, 20000])
        ax.set_yticks([1000, 2000, 5000, 10000, 20000])
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.minorticks_off()
        ax.set_xlabel("Actual price (¥ million)")
        ax.set_title(f"{title} (n = {len(d):,})", fontsize=10)
    axes[0].set_ylabel("Predicted price (¥ million)")
    fig.suptitle("Predicted vs. actual, test period. Dashed lines = ±10%", x=0.06, ha="left", fontweight="bold")
    save(fig, "pred_actual.png")


def numbers():
    """Key numbers for the page text (checked by hand against the CSVs)."""
    r = pd.read_csv(T / "test_results.csv")
    rr = pd.read_csv(T / "robust_random.csv")
    w = pd.read_csv(T / "robust_walk.csv")
    final = w[(w["model"].str.startswith("Final model")) & (w["data"] == "transaction") & (w["subset"] == "all")][MED]
    out = {"test": r.round(1).to_dict("records"),
           "random": rr.round(1).to_dict("records"),
           "walk_final_range": [float(final.min()), float(final.max())]}
    (ROOT / "outputs" / "web_numbers.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    for f in (market, compare, versions, walk, importance, effects, errors, pred_actual, numbers):
        f()
        print("done", f.__name__)
