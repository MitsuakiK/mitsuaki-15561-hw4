"""Quarterly macro table for the stage-1 model (predicting the market move).

Adds three series to the ones in DATA/macro/macro_monthly.csv:
  * loan_rate      Bank of Japan average contracted rate on new long-term loans,
                   domestic banks (includes housing loans)
  * constr_cost    MLIT construction cost deflator, "non-wood housing" (RC, SRC, ...; close
                   to condos). The FY2011, FY2015 and FY2020 bases are chained using the
                   ratio over overlapping months
  * starts_condo   MLIT building starts statistics: condos for sale started in Tokyo
                   (quarterly total)

Output: DATA/macro/macro_stage1_quarterly.csv — SAME-QUARTER values (no lag yet).
The publication lag of each series is applied in stage1.py (PUB_LAG).

Run:  .venv/bin/python src/build_macro_extra.py
"""

from __future__ import annotations

import json
import re
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "DATA" / "macro" / "raw"
OUT = ROOT / "DATA" / "macro" / "macro_stage1_quarterly.csv"
ERA = {"平成": 1988, "令和": 2018}   # Heisei / Reiwa era -> western year
warnings.filterwarnings("ignore", message=".*xlrd engine is deprecated.*")


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def load_loan_rate() -> pd.Series:
    data = json.loads((RAW / "boj_loan_rate_long.json").read_text(encoding="utf-8"))
    v = data["RESULTSET"][0]["VALUES"]
    idx = pd.to_datetime([str(d) for d in v["SURVEY_DATES"]], format="%Y%m")
    return pd.Series(v["VALUES"], index=idx, dtype="float").rename("loan_rate")


def _deflator_new(file: str) -> pd.Series:
    """2015/2020-base sheets: col0 = year, col1 = month, col6 = non-wood housing ("非木造住宅")."""
    d = pd.read_excel(RAW / file, sheet_name=0, header=None)
    assert "非木造住宅" in str(d.iloc[6, 6]), f"unexpected layout in {file}"
    d = d[_num(d[0]).notna() & _num(d[1]).notna()]
    idx = pd.to_datetime(dict(year=_num(d[0]).astype(int), month=_num(d[1]).astype(int), day=1))
    return pd.Series(_num(d[6]).values, index=idx.values).dropna()


def _deflator_2011() -> pd.Series:
    """2011-base sheet: year written once per fiscal year in col0 ("2011年"), month in col1
    ("4月" = April), col6 = non-wood housing ("非木造住宅")."""
    d = pd.read_excel(RAW / "mlit_construction_deflator_2011base.xls", sheet_name=0, header=None)
    assert "非木造" in str(d.iloc[6, 6]), "unexpected layout in 2011-base file"
    out, year = {}, None
    for c0, c1, v in zip(d[0], d[1], d[6]):
        m0 = re.match(r"(\d{4})年(?!度)", unicodedata.normalize("NFKC", str(c0)))
        if m0:
            year = int(m0.group(1))
        m1 = re.match(r"(\d{1,2})月", unicodedata.normalize("NFKC", str(c1)))
        if year and m1 and pd.notna(_num(v)):
            out[pd.Timestamp(year, int(m1.group(1)), 1)] = float(v)
    return pd.Series(out).sort_index()


def load_constr_cost() -> pd.Series:
    """Chain the three bases: newest base kept as is, older ones rescaled at the overlap."""
    s20 = _deflator_new("mlit_construction_deflator.xlsx")
    s15 = _deflator_new("mlit_construction_deflator_2015base.xlsx")
    s11 = _deflator_2011()
    out = s20
    for older in (s15, s11):
        ov = older.index.intersection(out.index)
        ratio = (out[ov] / older[ov]).iloc[:12].mean()   # first 12 overlapping months
        out = pd.concat([older[older.index < out.index.min()] * ratio, out])
    return out.sort_index().rename("constr_cost")


def load_starts() -> pd.DataFrame:
    x = pd.ExcelFile(RAW / "mlit_housing_starts_pref.xls")
    rows = {}
    for sh in x.sheet_names:
        d = pd.read_excel(x, sh, header=None)
        title = unicodedata.normalize("NFKC", " ".join(str(v) for v in d.iloc[1].dropna()))
        # sheet title like "令和8年 10月分" = "Reiwa 8, October" ("元" = year 1 of an era)
        m = re.search(r"(平成|令和)(\d+|元)年\s*(\d+)月分", title)
        if not m:
            continue
        y = ERA[m.group(1)] + (1 if m.group(2) == "元" else int(m.group(2)))
        hdr = [str(v) for v in d.iloc[2].tolist()]
        col_condo = hdr.index("うちマンション")            # "of which condos"
        row = d[d[1].astype(str).str.strip() == "東京"].iloc[0]   # Tokyo row
        rows[pd.Timestamp(y, int(m.group(3)), 1)] = {"starts_total": _num(row[2]),
                                                     "starts_condo": _num(row[col_condo])}
    return pd.DataFrame(rows).T.sort_index()


def main():
    m = pd.read_csv(ROOT / "DATA" / "macro" / "macro_monthly.csv", index_col=0)
    m.index = pd.to_datetime(m.index)
    extra = pd.concat([load_loan_rate(), load_constr_cost(), load_starts()], axis=1)
    monthly = m.join(extra, how="outer")
    monthly = monthly[monthly.index >= "2003-01-01"]

    per = monthly.index.to_period("Q")
    sums = ["starts_total", "starts_condo"]
    q = monthly.drop(columns=sums).groupby(per).mean().join(monthly[sums].groupby(per).sum(min_count=3))
    n = monthly.notna().groupby(per).sum()
    q = q.where(n[q.columns] >= 3)            # need all three months
    gdp = pd.read_csv(RAW / "fred_jpnrgdpexp.csv", na_values=["", "."])
    gdp = pd.Series(gdp.iloc[:, 1].astype(float).values,
                    index=pd.to_datetime(gdp.iloc[:, 0]).dt.to_period("Q"), name="real_gdp")
    q = q.join(gdp, how="left")
    q.index = q.index.astype(str)
    q.index.name = "quarter"
    q.to_csv(OUT, float_format="%.6g")
    print(q.loc["2004Q1":].describe().T[["count", "min", "max"]].round(2).to_string())
    print("first/last quarter with data:")
    for c in q.columns:
        s = q[c].dropna()
        print(f"  {c:14s} {s.index.min()} .. {s.index.max()}")


if __name__ == "__main__":
    main()
