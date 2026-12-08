"""1. Exploratory data analysis (EDA).

Figures -> outputs/eda/*.png, numbers -> outputs/eda/eda_numbers.json

To avoid "peeking" at the test period, every statistic that could steer modeling
choices uses only data before the test period (quarter < TEST_START). The price
trend chart shows the whole period with the test quarters shaded, for context.

Run:  .venv/bin/python src/eda.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from glossary import WARDS, en
from prepare import ROOT, TEST_START, load_clean

OUT = ROOT / "outputs" / "eda"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Hiragino Sans", "sans-serif"],
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 110, "savefig.bbox": "tight",
})
C_TX, C_SEI, C_GRAY = "#2b6cb0", "#dd6b20", "#a0aec0"

MACRO = {
    "m_jgb10y": "10-year JGB yield (%)",
    "m_call_rate": "Call rate (%)",
    "m_usdjpy": "USD/JPY",
    "m_nikkei_log": "Nikkei 225 (log)",
    "m_cpi_tokyo": "Tokyo CPI",
    "m_cpi_tokyo_yoy": "Tokyo CPI, YoY (%)",
    "m_rent_tokyo_yoy": "Tokyo rent, YoY (%)",
    "m_real_gdp_yoy": "Real GDP, YoY (%)",
}

nums: dict = {}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def qnum(q: pd.Series) -> pd.Series:
    """'2013Q2' -> 2013.375 (for x axes)."""
    return q.str[:4].astype(int) + (q.str[-1].astype(int) - 1) / 4


df = load_clean()
nums["cleaning_log"] = df.attrs["cleaning_log"]
pre = df[df["quarter"] < TEST_START]          # train + valid only
tx = pre[pre["成約価格フラグ"] == 0]           # transaction survey only

# ---------------------------------------------------------------- A. trend
g = (df.groupby(["quarter", "成約価格フラグ"])
       .agg(med=("unit_man", "median"), n=("unit_man", "size")).reset_index())
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1.2]})
for flag, c, lab in [(0, C_TX, "Transaction survey"), (1, C_SEI, "Agent contract prices")]:
    s = g[g["成約価格フラグ"] == flag]
    ax.plot(qnum(s["quarter"]), s["med"], color=c, label=lab, lw=1.8)
    ax2.bar(qnum(s["quarter"]) + (0.06 if flag else -0.06), s["n"], width=0.12, color=c)
t0 = qnum(pd.Series([TEST_START]))[0]
for a in (ax, ax2):
    a.axvspan(t0, qnum(g["quarter"]).max() + 0.25, color=C_GRAY, alpha=0.25, lw=0)
ax.text(t0 + 0.05, ax.get_ylim()[0] + 2, "Test\nperiod", va="bottom", fontsize=9)
ax.set_ylabel("Median price per m² (¥10k/m²)")
ax.set_title("Used condos in Tokyo's 23 wards: price per m² by quarter")
ax.legend(frameon=False)
ax2.set_ylabel("Sales")
save(fig, "A_price_trend")

yr = tx.groupby("取引年")["unit_man"].median()
nums["trend"] = {
    "unit_median_2005_2012_min": round(float(yr.loc[2005:2012].min()), 1),
    "unit_median_2013": round(float(yr.loc[2013]), 1),
    "unit_median_last_pre_test_year": round(float(yr.iloc[-1]), 1),
    "last_pre_test_year": int(yr.index[-1]),
    "max_quarter_median_pre_test": round(float(g[(g["quarter"] < TEST_START) & (g["成約価格フラグ"] == 0)]["med"].max()), 1),
    "test_quarter_median_tx": g[(g["quarter"] >= TEST_START) & (g["成約価格フラグ"] == 0)]
        .set_index("quarter")["med"].round(1).to_dict(),
}

# ---------------------------------------------------------------- B. wards
recent = tx[tx["quarter"] >= "2022Q3"]   # 3 years before the test period
w = recent.groupby("市区町村名")["unit_man"].agg(["median", "size"]).sort_values("median")
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh([WARDS[x] for x in w.index], w["median"], color=C_TX)
for i, (m, n) in enumerate(zip(w["median"], w["size"])):
    ax.text(m + 1, i, f"{m:.0f} (n={n:,})", va="center", fontsize=8)
ax.set_xlabel("Median price per m² (¥10k/m²)")
ax.set_title("Price per m² by ward (2022Q3-2025Q2, transaction survey)")
save(fig, "B_ward_unit_price")
nums["ward"] = {"highest": WARDS[w.index[-1]], "highest_med": round(float(w["median"].iloc[-1]), 1),
                "lowest": WARDS[w.index[0]], "lowest_med": round(float(w["median"].iloc[0]), 1),
                "ratio": round(float(w["median"].iloc[-1] / w["median"].iloc[0]), 2)}

# ---------------------------------------------------------------- C. station
st = (recent.groupby(["市区町村名", "最寄駅：名称"])["unit_man"]
            .agg(["median", "size"]).reset_index())
st = st[st["size"] >= 30]
order = w.index.tolist()
fig, ax = plt.subplots(figsize=(8, 7))
for i, ward in enumerate(order):
    s = st[st["市区町村名"] == ward]
    ax.scatter(s["median"], np.full(len(s), i) + np.random.default_rng(i).uniform(-.2, .2, len(s)),
               s=np.clip(s["size"] / 4, 6, 60), color=C_TX, alpha=0.55, lw=0)
    ax.scatter(w.loc[ward, "median"], i, marker="|", s=200, color="black")
ax.set_yticks(range(len(order)), [WARDS[x] for x in order])
ax.set_xlabel("Median price per m² by station (¥10k/m²)   | = ward median, dot size = sales")
ax.set_title("Within one ward, the market level differs a lot by station\n(2022Q3-2025Q2, stations with 30+ sales)")
save(fig, "C_station_within_ward")

spread = st.groupby("市区町村名")["median"].agg(lambda s: s.max() / s.min())
nums["station"] = {
    "n_stations_ge30": int(len(st)),
    "within_ward_max_over_min_median": round(float(spread.median()), 2),
    "within_ward_max_over_min_max": round(float(spread.max()), 2),
    "ward_with_max_spread": WARDS[spread.idxmax()],
}

# How much of the (time-adjusted) price variation does each location level explain?
d = tx.copy()
d["y"] = np.log(d["unit_man"]) - d.groupby("quarter")["unit_man"].transform(lambda s: np.log(s).mean())
tot = ((d["y"] - d["y"].mean()) ** 2).sum()
r2 = {}
for key, cols in [("ward", ["市区町村名"]), ("station", ["最寄駅：名称"]), ("district", ["市区町村名", "地区名"])]:
    fit = d.groupby(cols)["y"].transform("mean")
    r2[key] = round(float(1 - ((d["y"] - fit) ** 2).sum() / tot), 3)
r2_n = {k: int(tx.groupby(c)["unit_man"].ngroups) for k, c in
        [("ward", ["市区町村名"]), ("station", ["最寄駅：名称"]), ("district", ["市区町村名", "地区名"])]}
nums["location_r2_log_unit_after_quarter"] = r2
nums["location_n_groups"] = r2_n

# ------------------------------------------------- D. age / distance / area
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
a = recent.dropna(subset=["築年数"])
b = a.groupby(pd.cut(a["築年数"], [-1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 80]), observed=True)["unit_man"]
axes[0].plot(range(len(b.median())), b.median().values, marker="o", color=C_TX)
axes[0].fill_between(range(len(b.median())), b.quantile(.25).values, b.quantile(.75).values, color=C_TX, alpha=.15)
axes[0].set_xticks(range(len(b.median())), ["0-5", "6-10", "11-15", "16-20", "21-25", "26-30", "31-35",
                                           "36-40", "41-45", "46-50", "51+"], rotation=45, fontsize=8)
axes[0].set_xlabel("Building age (years)"); axes[0].set_ylabel("Price per m² (¥10k/m²)")
axes[0].set_title("Building age")
a = recent.dropna(subset=["駅距離_分"])
b = a.groupby(pd.cut(a["駅距離_分"], [-1, 2, 4, 6, 8, 10, 12, 15, 20, 30, 120]), observed=True)["unit_man"]
lab = ["0-2", "3-4", "5-6", "7-8", "9-10", "11-12", "13-15", "16-20", "21-30", "31+"]
axes[1].plot(range(len(lab)), b.median().values, marker="o", color=C_TX)
axes[1].fill_between(range(len(lab)), b.quantile(.25).values, b.quantile(.75).values, color=C_TX, alpha=.15)
axes[1].set_xticks(range(len(lab)), lab, rotation=45, fontsize=8)
axes[1].set_xlabel("Walk time to station (min)"); axes[1].set_title("Walk time to station")
b = recent.groupby(pd.cut(recent["面積_㎡"], [10, 20, 30, 40, 50, 60, 70, 80, 100, 200]), observed=True)["unit_man"]
lab = ["10-20", "20-30", "30-40", "40-50", "50-60", "60-70", "70-80", "80-100", "100-200"]
axes[2].plot(range(len(lab)), b.median().values, marker="o", color=C_TX)
axes[2].fill_between(range(len(lab)), b.quantile(.25).values, b.quantile(.75).values, color=C_TX, alpha=.15)
axes[2].set_xticks(range(len(lab)), lab, rotation=45, fontsize=8)
axes[2].set_xlabel("Floor area (m²)"); axes[2].set_title("Floor area")
fig.suptitle("Property attributes and price per m² (2022Q3-2025Q2, line = median, band = 25-75%)", y=1.02)
save(fig, "D_age_distance_area")

age = recent.groupby(pd.cut(recent["築年数"], [-1, 5, 25, 45, 80]), observed=True)["unit_man"].median()
nums["attributes"] = {
    "unit_median_age_0_5": round(float(age.iloc[0]), 1),
    "unit_median_age_46plus": round(float(age.iloc[-1]), 1),
    "corr_spearman_age": round(float(recent["築年数"].corr(recent["unit_man"], method="spearman")), 3),
    "corr_spearman_walk": round(float(recent["駅距離_分"].corr(recent["unit_man"], method="spearman")), 3),
    "corr_spearman_area": round(float(recent["面積_㎡"].corr(recent["unit_man"], method="spearman")), 3),
}

# ---------------------------------------------------------------- E. macro
q = tx.groupby("quarter").agg(lu=("unit_man", lambda s: np.log(s).median()),
                              **{k: (k, "first") for k in MACRO}).reset_index()
q["x"] = qnum(q["quarter"])
fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True)
for ax, (k, lab) in zip(axes.flat, MACRO.items()):
    ax.plot(q["x"], q[k], color=C_SEI, lw=1.5)
    ax.set_title(lab, fontsize=10)
    ax2 = ax.twinx()
    ax2.plot(q["x"], q["lu"], color=C_TX, lw=1, alpha=.6)
    ax2.set_yticks([])
fig.suptitle("Economic indicators (orange) and log median price per m² (blue), up to 2025Q2", y=1.01)
save(fig, "E_macro_vs_price")

# correlation: levels vs 1-year changes (levels share a trend -> look inflated)
q4 = q.set_index("quarter")
chg = q4[["lu"] + list(MACRO)].diff(4).dropna()
lev = q4[["lu"] + list(MACRO)]
nums["macro_corr"] = {
    k: {"level": round(float(lev["lu"].corr(lev[k])), 2),
        "change_1y": round(float(chg["lu"].corr(chg[k])), 2)} for k in MACRO}
nums["macro_n_quarters_pre_test"] = int(len(q))
full_macro = df.groupby("quarter")[list(MACRO)].first()
nums["macro_range"] = {
    k: {"pre_test_min": round(float(full_macro.loc[full_macro.index < TEST_START, k].min()), 3),
        "pre_test_max": round(float(full_macro.loc[full_macro.index < TEST_START, k].max()), 3),
        "test_min": round(float(full_macro.loc[full_macro.index >= TEST_START, k].min()), 3),
        "test_max": round(float(full_macro.loc[full_macro.index >= TEST_START, k].max()), 3)}
    for k in MACRO}

fig, ax = plt.subplots(figsize=(6, 4))
ks = list(MACRO)
x = np.arange(len(ks))
ax.bar(x - .2, [nums["macro_corr"][k]["level"] for k in ks], .4, color=C_GRAY, label="Levels")
ax.bar(x + .2, [nums["macro_corr"][k]["change_1y"] for k in ks], .4, color=C_SEI, label="1-year changes")
ax.axhline(0, color="black", lw=.6)
ax.set_xticks(x, [MACRO[k] for k in ks], rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Correlation with log median price per m²")
ax.set_title("High correlation in levels is often weak in changes")
ax.legend(frameon=False, fontsize=8)
save(fig, "E2_macro_correlation")

# ------------------------------------------------- F. two price types
both = pre[pre["quarter"] >= "2021Q1"]
cmp_ = both.groupby("成約価格フラグ").agg(**{
    "n": ("unit_man", "size"), "median_price_per_m2_10k_yen": ("unit_man", "median"),
    "median_area_m2": ("面積_㎡", "median"), "median_age_years": ("築年数", "median"),
    "median_walk_min": ("駅距離_分", "median"),
    "median_price_10k_yen": ("価格_円", lambda s: s.median() / 1e4)}).round(1)
cmp_.index = ["transaction survey", "agent contract prices"]
nums["price_type_compare_2021Q1_2025Q2"] = cmp_.to_dict(orient="index")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for flag, c, lab in [(0, C_TX, "Transaction survey"), (1, C_SEI, "Agent contract prices")]:
    s = both[both["成約価格フラグ"] == flag]
    axes[0].hist(s["unit_man"], bins=np.arange(0, 400, 10), density=True, histtype="step", color=c, lw=1.6, label=lab)
    axes[1].hist(s["築年数"].dropna(), bins=np.arange(0, 70, 2), density=True, histtype="step", color=c, lw=1.6)
axes[0].set_xlabel("Price per m² (¥10k/m²)"); axes[1].set_xlabel("Building age (years)")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("How the two price sources differ (2021Q1-2025Q2)")
save(fig, "F_price_type_compare")

# ------------------------------------------------- G. target distribution
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].hist(tx["価格_円"] / 1e4, bins=np.arange(0, 30000, 250), color=C_TX)
axes[0].set_xlabel("Price (¥10k)"); axes[0].set_title("Total price: long right tail")
axes[1].hist(tx["log_price"], bins=80, color=C_TX)
axes[1].set_xlabel("log(price)"); axes[1].set_title("Log price: close to symmetric")
save(fig, "G_target_distribution")
nums["target"] = {"skew_price": round(float(tx["価格_円"].skew()), 2),
                  "skew_log_price": round(float(tx["log_price"].skew()), 2)}

# ------------------------------------------------- H. missing (model features)
feat = ["面積_㎡", "築年数", "駅距離_分", "部屋数", "最寄駅：名称", "地区名", "建物の構造", "改装", "容積率（％）"]
miss = df.groupby("成約価格フラグ")[feat].apply(lambda g: g.isna().mean() * 100).round(1).T
miss.columns = ["transaction_survey_pct", "agent_contract_prices_pct"]
miss.index = [en(c) for c in miss.index]   # English feature names
nums["missing_pct"] = miss.to_dict(orient="index")

(OUT / "eda_numbers.json").write_text(json.dumps(nums, ensure_ascii=False, indent=2, default=str))
print(json.dumps(nums, ensure_ascii=False, indent=1, default=str))
