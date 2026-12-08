"""Turn the raw macro files into one quarterly table that can be joined to transactions.

Input : DATA/macro/raw/*   (from src/fetch_macro.py)
Output: DATA/macro/macro_monthly.csv    monthly values (for charts / checks)
        DATA/macro/macro_quarterly.csv  one row per quarter

Leakage rule ("only what was published before the quarter started"):
  * Market data (10y JGB, call rate, USD/JPY, Nikkei) are known daily, and Tokyo-ku
    CPI for month m is published at the end of month m. For transaction quarter t we
    use the average over quarter t-1.
  * Real GDP for quarter q is first published about 1.5 months after q ends, so for
    transaction quarter t we use quarter t-2.
Columns starting with "m_" follow this rule and are the only ones the model may use.
Columns ending in "_same_q" are same-quarter values, kept for exploratory charts only.

Note: GDP and CPI are downloaded as they are today (latest revision), not as first
published. This is a known limitation and is written on the webpage.

Run:  .venv/bin/python src/build_macro.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "DATA" / "macro" / "raw"
OUT = ROOT / "DATA" / "macro"

FIRST_Q = pd.Period("2005Q3", "Q")
ERA_OFFSET = {"S": 1925, "H": 1988, "R": 2018}  # Showa / Heisei / Reiwa era -> western year


def parse_japanese_date(s: str) -> pd.Timestamp:
    """'H17.7.1' -> 2005-07-01."""
    era, y, m, d = s[0], *s[1:].split(".")
    return pd.Timestamp(ERA_OFFSET[era] + int(y), int(m), int(d))


def load_jgb10y() -> pd.Series:
    df = pd.read_csv(RAW / "mof_jgbcm_all.csv", encoding="cp932", skiprows=1, na_values="-")
    # "基準日" = reference date
    df = df[df["基準日"].str.match(r"^[SHR]\d+\.\d+\.\d+$", na=False)]
    # "10年" = the 10-year yield column
    s = pd.Series(df["10年"].astype(float).values, index=df["基準日"].map(parse_japanese_date).values)
    return s.dropna().resample("MS").mean().rename("jgb10y")


def load_boj(file: str, name: str) -> pd.Series:
    data = json.loads((RAW / file).read_text(encoding="utf-8"))
    vals = data["RESULTSET"][0]["VALUES"]
    idx = pd.to_datetime([str(d) for d in vals["SURVEY_DATES"]], format="%Y%m")
    return pd.Series(vals["VALUES"], index=idx, dtype="float").rename(name)


def load_cpi_tokyo() -> pd.DataFrame:
    df = pd.read_csv(RAW / "estat_cpi_tokyo_ku.csv", encoding="cp932", dtype=str)
    date_col = df.columns[0]
    df = df[df[date_col].str.fullmatch(r"\d{6}", na=False)]
    out = pd.DataFrame(
        {
            "cpi_tokyo": pd.to_numeric(df["総合"], errors="coerce").values,   # "総合" = all items
            # market rent only: "rent excluding the imputed rent of owner-occupied homes"
            "rent_tokyo": pd.to_numeric(df["持家の帰属家賃を除く家賃"], errors="coerce").values,
        },
        index=pd.to_datetime(df[date_col], format="%Y%m").values,
    )
    return out


def load_fred(file: str, name: str) -> pd.Series:
    df = pd.read_csv(RAW / file, na_values=["", "."])
    s = pd.Series(df.iloc[:, 1].astype(float).values, index=pd.to_datetime(df.iloc[:, 0]).values)
    return s.rename(name)


def main() -> None:
    nikkei_daily = load_fred("fred_nikkei225.csv", "nikkei225").dropna()
    monthly = pd.concat(
        [
            load_jgb10y(),
            load_boj("boj_call_rate.json", "call_rate"),
            load_boj("boj_usdjpy.json", "usdjpy"),
            load_cpi_tokyo(),
            nikkei_daily.resample("MS").mean(),
        ],
        axis=1,
        sort=True,
    )
    monthly = monthly[monthly.index >= "2004-01-01"]
    monthly.index.name = "month"

    # ---- quarterly averages (same quarter) ----
    q = monthly.groupby(monthly.index.to_period("Q")).mean()
    gdp = load_fred("fred_jpnrgdpexp.csv", "real_gdp")
    gdp.index = gdp.index.to_period("Q")
    q = q.join(gdp, how="outer")
    q.index.name = "quarter"

    # A quarter average is only valid if every month is present.
    months_present = monthly.notna().groupby(monthly.index.to_period("Q")).sum()
    for col in months_present.columns:
        q.loc[months_present.index[months_present[col] < 3], col] = np.nan

    # ---- features known at the start of each transaction quarter ----
    lag1 = q.shift(1)  # quarter t-1
    lag2 = q.shift(2)  # quarter t-2
    feat = pd.DataFrame(index=q.index)
    feat["m_jgb10y"] = lag1["jgb10y"]
    feat["m_jgb10y_chg_1y"] = lag1["jgb10y"] - q["jgb10y"].shift(5)
    feat["m_call_rate"] = lag1["call_rate"]
    feat["m_usdjpy"] = lag1["usdjpy"]
    feat["m_nikkei_log"] = np.log(lag1["nikkei225"])
    feat["m_nikkei_yoy"] = lag1["nikkei225"] / q["nikkei225"].shift(5) - 1
    feat["m_cpi_tokyo"] = lag1["cpi_tokyo"]
    feat["m_cpi_tokyo_yoy"] = lag1["cpi_tokyo"] / q["cpi_tokyo"].shift(5) - 1
    feat["m_rent_tokyo_yoy"] = lag1["rent_tokyo"] / q["rent_tokyo"].shift(5) - 1
    feat["m_real_gdp_yoy"] = lag2["real_gdp"] / q["real_gdp"].shift(6) - 1

    same_q = q.add_suffix("_same_q")
    out = feat.join(same_q)

    # Extend the index so the newest transaction quarters get their lagged features
    last_needed = max(out.index.max(), pd.Period("2026Q2", "Q"))
    out = out.reindex(pd.period_range(FIRST_Q, last_needed, freq="Q"))
    out.index.name = "quarter"

    # Join key matching the transaction CSV, e.g. "2005年第3四半期" (= "2005, 3rd quarter")
    out.insert(0, "取引時期", [f"{p.year}年第{p.quarter}四半期" for p in out.index])
    out.index = out.index.astype(str)

    monthly.index = monthly.index.strftime("%Y-%m")
    monthly.to_csv(OUT / "macro_monthly.csv", float_format="%.6g")
    out.to_csv(OUT / "macro_quarterly.csv", float_format="%.6g")

    # ---- quality report ----
    print(f"quarters: {out.index[0]} .. {out.index[-1]} ({len(out)})")
    feat_cols = [c for c in out.columns if c.startswith("m_")]
    missing = out[feat_cols].isna().sum()
    print("missing values in model features:")
    print(missing[missing > 0].to_string() if missing.any() else "  none")
    print(out[feat_cols].describe().T[["min", "mean", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
