"""Build the base dataset: transactions + quarterly macro features.

No rows are removed here. Cleaning decisions (23 wards only?, which price type?,
outliers?) are left for the analysis step; this script only adds numeric helper
columns and flags so those decisions are easy to make.

The helper columns keep Japanese names (like the raw MLIT columns) because the rest
of the code indexes them by these names; src/glossary.py gives their English names.

Input : DATA/Tokyo_20053_20262.csv           (MLIT Real Estate Information Library)
        DATA/macro/macro_quarterly.csv        (src/build_macro.py)
        DATA/macro/macro_monthly.csv
Output: DATA/base_data.xlsx                   (for people: a README sheet + data sheets)
        DATA/base_data_transactions.csv       (same transaction sheet, faster for code)

Run:  .venv/bin/python src/build_base_data.py
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "DATA"
TX_FILE = DATA / "Tokyo_20053_20262.csv"
if not TX_FILE.exists():                       # the public repo ships the zipped download only
    TX_FILE = DATA / "Tokyo_20053_20262.zip"

# Representative value (minutes) when the walk time to the station is given as a range.
# Keys are the raw values in the MLIT data ("30-60 min", "1h-1h30", "1h30-2h", "2h or more").
STATION_RANGE_MINUTES = {"30分～60分": 45, "1H～1H30": 75, "1H30～2H": 105, "2H～": 120}

# raw columns that identify the same sale: period, ward code, district, station, walk time,
# price, layout, floor area, year built, structure
DUP_KEY = ["取引時期", "市区町村コード", "地区名", "最寄駅：名称", "最寄駅：距離（分）", "取引価格（総額）",
           "間取り", "面積（㎡）", "建築年", "建物の構造"]


def build_transactions() -> pd.DataFrame:
    df = pd.read_csv(TX_FILE, encoding="cp932", dtype=str)
    n0 = len(df)

    # --- time ---  (raw format: "2005年第3四半期" = "2005, 3rd quarter")
    period = df["取引時期"].str.extract(r"(\d{4})年第(\d)四半期").astype(int)
    df["取引年"] = period[0]
    df["四半期"] = period[1]
    df["quarter"] = df["取引年"].astype(str) + "Q" + df["四半期"].astype(str)

    # --- area ---  (1 if in Tokyo's 23 wards)
    code = df["市区町村コード"].astype(int)
    df["23区フラグ"] = code.between(13101, 13123).astype(int)

    # --- price & size ---
    df["価格_円"] = pd.to_numeric(df["取引価格（総額）"], errors="raise").astype("int64")
    area_raw = df["面積（㎡）"]
    df["面積_上限表記フラグ"] = area_raw.str.contains("以上", na=False).astype(int)   # "以上" = "or more"
    df["面積_㎡"] = pd.to_numeric(area_raw.str.replace(r"[,㎡以上]", "", regex=True), errors="coerce")
    df["㎡単価_円"] = (df["価格_円"] / df["面積_㎡"]).round(0)

    # --- station distance ---
    dist_raw = df["最寄駅：距離（分）"]
    df["駅距離_範囲表記フラグ"] = dist_raw.isin(STATION_RANGE_MINUTES).astype(int)
    df["駅距離_分"] = pd.to_numeric(dist_raw.replace(STATION_RANGE_MINUTES), errors="coerce")

    # --- building age ---  (raw "戦前" = "pre-war", otherwise "1985年" = "1985")
    built = df["建築年"]
    df["戦前フラグ"] = (built == "戦前").astype(int)
    df["建築年_西暦"] = pd.to_numeric(built.str.extract(r"^(\d{4})年$")[0], errors="coerce")
    df["築年数"] = df["取引年"] - df["建築年_西暦"]

    # --- layout ---  (full-width -> half-width, leading number = rooms, e.g. 3LDK -> 3)
    madori = df["間取り"].fillna("").map(lambda s: unicodedata.normalize("NFKC", s))
    df["間取り_半角"] = madori.replace("", np.nan)
    df["部屋数"] = pd.to_numeric(madori.str.extract(r"^(\d+)")[0], errors="coerce")

    # --- other flags ---
    # "成約価格情報" = agent contract prices (the other raw value is the transaction survey)
    df["成約価格フラグ"] = (df["価格情報区分"] == "成約価格情報").astype(int)
    df["特殊事情フラグ"] = df["取引の事情等"].notna().astype(int)   # special circumstances noted
    for c in ["建ぺい率（％）", "容積率（％）"]:                      # building coverage, floor-area ratio
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Same listing contents appearing in both price types in the same quarter
    keyed = df[DUP_KEY].fillna("")
    kinds = df.groupby([keyed[c] for c in DUP_KEY])["価格情報区分"].transform("nunique")
    df["両区分重複候補フラグ"] = (kinds > 1).astype(int)

    assert len(df) == n0, "rows must not be dropped here"
    return df


def main() -> None:
    tx = build_transactions()
    macro_q = pd.read_csv(DATA / "macro" / "macro_quarterly.csv")
    macro_m = pd.read_csv(DATA / "macro" / "macro_monthly.csv")
    m_cols = [c for c in macro_q.columns if c.startswith("m_")]

    merged = tx.merge(macro_q[["取引時期"] + m_cols], on="取引時期", how="left", validate="many_to_one")
    assert len(merged) == len(tx)
    missing_macro = merged[m_cols].isna().any(axis=1).sum()

    # ---------- summary tables ----------
    by_year = (merged.pivot_table(index="取引年", columns="価格情報区分", values="価格_円", aggfunc="size", fill_value=0)
               .assign(total=lambda d: d.sum(axis=1)))
    med = merged[merged["23区フラグ"] == 1].groupby("取引年")["㎡単価_円"].median().rename("median_price_per_m2_yen_23_wards")
    by_year = by_year.join(med).reset_index()
    # English headers: year, and the two raw price-type values
    by_year = by_year.rename(columns={"取引年": "year", "不動産取引価格情報": "transaction_survey",
                                      "成約価格情報": "agent_contract_prices"})
    by_year.columns.name = None

    na_rate = (merged.isna().mean() * 100).round(1).rename("missing_pct").reset_index().rename(columns={"index": "column"})

    # ---------- README sheet ----------
    # Derived columns keep their Japanese names in the data; the English name is in brackets.
    readme = [
        ("Purpose", "Base data for predicting used-condo prices in Tokyo from property information plus economic data (interest rates etc.)."),
        ("Scripts", "src/fetch_macro.py -> src/build_macro.py -> src/build_base_data.py (running them in this order rebuilds the data)"),
        ("Created", "2026-12-07"),
        ("", ""),
        ("[Sheets]", ""),
        ("transactions", f"One row = one sale. {len(merged):,} rows. Raw columns (unchanged) + numeric helper columns + economic data (m_ columns). No rows removed."),
        ("macro_quarterly", "Economic data by quarter. m_ columns = value already published at the start of the quarter (for the model); _same_q columns = average over the same quarter (for charts)."),
        ("macro_monthly", "Economic data by month (for charts and checks)."),
        ("sales_by_year", "Number of sales by year and price type, and the median price per m² in the 23 wards."),
        ("missing_rate", "Share of missing values in each column of the transactions sheet."),
        ("", ""),
        ("[Sources]", ""),
        ("Transaction prices", "MLIT Real Estate Information Library https://www.reinfolib.mlit.go.jp/realEstatePrices/ (Tokyo, used condos etc., 2005Q3-2026Q2, transaction survey + agent contract prices)"),
        ("10-year JGB yield", "Ministry of Finance https://www.mof.go.jp/jgbs/reference/interest_rate/data/jgbcm_all.csv"),
        ("Call rate, USD/JPY", "Bank of Japan time-series data search API (FM02/STRACLUCON, FM08/FXERM07)"),
        ("CPI, rent (Tokyo wards)", "Statistics Bureau e-Stat, 2020-base CPI, sub-group indices, Tokyo wards, monthly (statInfId=000032103981)"),
        ("Nikkei 225, real GDP", "FRED (NIKKEI225, JPNRGDPEXP)"),
        ("", ""),
        ("[Added columns]", ""),
        ("取引年 / 四半期 / quarter", "[year / quarter_no / quarter] The sale period split up (e.g. 2005, 3, 2005Q3)."),
        ("23区フラグ", "[in_23_wards] 1 if the ward code is 13101-13123."),
        ("価格_円 / 面積_㎡ / ㎡単価_円", "[price_yen / area_m2 / price_per_m2_yen] Price and floor area as numbers, and price / area. An area written as '2,000 m² or more' becomes 2000 with 面積_上限表記フラグ (area_is_upper_bound) = 1."),
        ("駅距離_分", "[walk_min] Walk time to the nearest station. Ranges get a representative value (30-60 min -> 45, 1h-1h30 -> 75, 1h30-2h -> 105, 2h+ -> 120) and 駅距離_範囲表記フラグ (walk_is_range) = 1."),
        ("建築年_西暦 / 築年数", "[year_built / age_years] Year built as a number, and sale year - year built. 'Pre-war' is left blank with 戦前フラグ (prewar) = 1."),
        ("間取り_半角 / 部屋数", "[layout_ascii / rooms] Layout converted to half-width characters, and its leading number (e.g. 3LDK -> 3)."),
        ("成約価格フラグ", "[contract_price] 1 if the price type is agent contract prices (0 for the transaction survey)."),
        ("特殊事情フラグ", "[special_circumstances] 1 if special circumstances are noted (auction, sale between related parties, etc.)."),
        ("両区分重複候補フラグ", "[possible_duplicate] 1 if a sale with the same district, station, walk time, price, layout, area, year built and structure appears in both price types in the same quarter (possibly the same sale)."),
        ("m_jgb10y and other m_ columns", "Economic data: the value already published at the start of the sale quarter (market data and CPI: previous-quarter average; GDP: two quarters earlier). See the macro_quarterly sheet."),
        ("", ""),
        ("[Open decisions (for the next step)]", ""),
        ("Area", "Use the 23 wards only, or all of Tokyo."),
        ("Price type", f"Agent contract prices exist only from 2021. Use the transaction survey only, or both. Possible duplicates: {int(merged['両区分重複候補フラグ'].sum()):,} rows."),
        ("Outliers", f"Prices range from {merged['価格_円'].min():,} to {merged['価格_円'].max():,} yen. Rule for dropping extreme values (whole-building sales etc.). Special circumstances flag = 1: {int(merged['特殊事情フラグ'].sum()):,} rows."),
        ("Target", "Total price as is, its log, or price per m²."),
        ("Test period", "Split by time (e.g. the last 4 quarters as the test set). Counts for 2026Q2 may still change."),
        ("", ""),
        ("[Caveats and limits]", ""),
        ("Revised values", "GDP and CPI are current revised values, slightly different from the values published at the time."),
        ("Missing economic data", f"Sales with missing m_ columns: {missing_macro:,} rows."),
        ("Flat 35 rate", "Not used: past rates are only available as charts in PDFs, not as numbers. The 10-year JGB yield is used instead."),
        ("Real estate price index (MLIT)", "Not used: it is built from the same transaction data as the target, and its 2026 release is delayed."),
    ]
    readme_df = pd.DataFrame(readme, columns=["item", "description"])

    # ---------- write ----------
    merged.to_csv(DATA / "base_data_transactions.csv", index=False, encoding="utf-8-sig")

    out = DATA / "base_data.xlsx"
    with pd.ExcelWriter(out, engine="xlsxwriter", engine_kwargs={"options": {"strings_to_urls": False}}) as xw:
        sheets = [
            ("README", readme_df),
            ("transactions", merged),
            ("macro_quarterly", macro_q),
            ("macro_monthly", macro_m),
            ("sales_by_year", by_year),
            ("missing_rate", na_rate),
        ]
        bold = xw.book.add_format({"bold": True})
        for name, frame in sheets:
            frame.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes(1, 0)
            if name == "README":
                ws.set_column(0, 0, 34)
                ws.set_column(1, 1, 120)
                for i, (k, v) in enumerate(readme, start=1):
                    if k.startswith("["):
                        ws.write(i, 0, k, bold)
            else:
                ws.set_column(0, frame.shape[1] - 1, 14)
                ws.autofilter(0, 0, len(frame), frame.shape[1] - 1)

    print(f"rows: {len(merged):,}  columns: {merged.shape[1]}")
    print(f"rows missing macro features: {missing_macro}")
    print(f"possible duplicates across the two price types: {int(merged['両区分重複候補フラグ'].sum()):,}")
    print(f"saved {out.relative_to(ROOT)} and base_data_transactions.csv")


if __name__ == "__main__":
    main()
