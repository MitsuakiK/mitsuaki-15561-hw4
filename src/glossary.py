"""English names for the Japanese column names and values of the MLIT data.

The code keeps the source data's own column names (Japanese) so that every step
can be traced back to the raw CSV. Everything written to outputs/ is passed through
`english()` so that tables and charts are in English.
"""

from __future__ import annotations

import pandas as pd

# column names: source (or derived) name -> English
COLUMNS = {
    # raw MLIT columns
    "種類": "type", "価格情報区分": "price_source", "市区町村コード": "ward_code",
    "都道府県名": "prefecture", "市区町村名": "ward", "地区名": "district",
    "最寄駅：名称": "station", "最寄駅：距離（分）": "walk_raw", "取引価格（総額）": "price_raw",
    "間取り": "layout", "面積（㎡）": "area_raw", "建築年": "built_raw", "建物の構造": "structure",
    "用途": "use_raw", "今後の利用目的": "future_use", "都市計画": "zoning",
    "建ぺい率（％）": "coverage_raw", "容積率（％）": "far_raw", "取引時期": "period_raw",
    "改装": "renovation", "取引の事情等": "circumstances", "取引年": "year", "四半期": "quarter_no",
    # derived in src/build_base_data.py
    "23区フラグ": "in_23_wards", "価格_円": "price_yen", "面積_上限表記フラグ": "area_is_upper_bound",
    "面積_㎡": "area_m2", "㎡単価_円": "price_per_m2_yen", "駅距離_範囲表記フラグ": "walk_is_range",
    "駅距離_分": "walk_min", "戦前フラグ": "prewar", "建築年_西暦": "year_built", "築年数": "age_years",
    "間取り_半角": "layout_ascii", "部屋数": "rooms", "成約価格フラグ": "contract_price",
    "特殊事情フラグ": "special_circumstances", "両区分重複候補フラグ": "possible_duplicate",
    # derived in src/features.py
    "改装済み": "renovated", "容積率": "floor_area_ratio", "建ぺい率": "building_coverage",
    "納戸あり": "storage_room", "間取り型": "layout_type", "用途_": "use",
    "構造": "structure", "区年": "ward_year",
    # outputs
    "予測価格_円": "predicted_price_yen",
}

WARDS = {
    "千代田区": "Chiyoda", "中央区": "Chuo", "港区": "Minato", "新宿区": "Shinjuku", "文京区": "Bunkyo",
    "台東区": "Taito", "墨田区": "Sumida", "江東区": "Koto", "品川区": "Shinagawa", "目黒区": "Meguro",
    "大田区": "Ota", "世田谷区": "Setagaya", "渋谷区": "Shibuya", "中野区": "Nakano", "杉並区": "Suginami",
    "豊島区": "Toshima", "北区": "Kita", "荒川区": "Arakawa", "板橋区": "Itabashi", "練馬区": "Nerima",
    "足立区": "Adachi", "葛飾区": "Katsushika", "江戸川区": "Edogawa",
}

# category values (whole-cell match)
VALUES = {
    # structure
    "ＲＣ": "RC", "ＳＲＣ": "SRC", "鉄骨造": "steel", "ＳＲＣ、ＲＣ": "SRC+RC", "軽量鉄骨造": "light steel",
    "ＲＣ、鉄骨造": "RC+steel", "ＳＲＣ、鉄骨造": "SRC+steel", "木造": "wood", "ブロック造": "block",
    "ＲＣ、木造": "RC+wood", "ＲＣ、軽量鉄骨造": "RC+light steel", "不明": "unknown",
    # layout type
    "オープンフロア": "open floor", "スタジオ": "studio", "メゾネット": "maisonette",
    # zoning
    "商業": "commercial", "準工業": "quasi-industrial", "近隣商業": "neighborhood commercial",
    "１種住居": "residential 1", "２種住居": "residential 2", "準住居": "quasi-residential",
    "１中住専": "mid-rise exclusive 1", "２中住専": "mid-rise exclusive 2",
    "１低住専": "low-rise exclusive 1", "２低住専": "low-rise exclusive 2",
    "工業": "industrial", "工業専用": "exclusively industrial", "準都計": "quasi-city-planning",
    "非線引き": "unzoned", "調整区域": "urbanization control",
    # renovation / use
    "改装済み": "renovated", "未改装": "not renovated", "住宅": "residential", "住宅以外": "non-residential",
    # price source and evaluation groups
    "取引": "transaction", "成約": "contract", "全体": "all", "40㎡以上": "40m2+",
    **WARDS,
}

# substrings used inside labels (e.g. one-hot names "築年数_(5.0, 10.0]")
_PARTS = sorted({**COLUMNS, **VALUES, "㎡": "m2"}.items(), key=lambda kv: -len(kv[0]))


def en(text):
    """Translate one label (column name, value or composite label)."""
    if not isinstance(text, str):
        return text
    if text in COLUMNS:
        return COLUMNS[text]
    if text in VALUES:
        return VALUES[text]
    for ja, e in _PARTS:
        text = text.replace(ja, e)
    return text


def en_value(v):
    """Translate a cell value: whole-value match only, so place names such as
    station and district names (which have no standard English form) stay as they are."""
    return VALUES.get(v, v) if isinstance(v, str) else v


def english(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with English column names, index labels and category values."""
    out = df.copy()
    out.columns = [en(c) for c in out.columns]
    if not pd.api.types.is_numeric_dtype(out.index):
        out.index = out.index.map(en)
    if out.index.name:
        out.index.name = en(out.index.name)
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].astype(object).map(en_value)
    return out
