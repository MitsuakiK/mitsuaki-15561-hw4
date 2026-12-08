"""Features for the price models (step 2, modeling).

Market level features
------------------------------------
Prices roughly doubled 2013→2025 and the test quarters are above anything in the
training data. Tree models cannot predict above the largest value they saw, so the
models do not predict the price directly. Instead:

  * ward_lag    = median log(price per m²) of the ward over quarters t-5 … t-2
  * station_lag = same for the nearest station, shrunk toward ward_lag when the
                  station has few sales (n / (n + K_SHRINK))
  * target  y   = log(price per m²) - ward_lag   (how far above/below the local market)
  * prediction  = exp(ward_lag + ŷ) × floor area

Only quarters up to t-2 are used, because a quarter's transactions are published
by MLIT a few months after it ends: at the start of quarter t, quarter t-1 is not
yet fully available. Levels are computed from the transaction survey only (one
consistent source across all years).

District encoding
-----------------
The district (地区名) has ~860 values. `district_rel` = smoothed mean of y in that district,
computed from training rows only (out-of-fold for the training rows themselves, so
a row never sees its own price).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

K_SHRINK = 10      # station level: weight of the ward level, in "sales"
K_DISTRICT = 20    # district encoding: weight of the overall mean, in "sales"
LAG_FROM, LAG_TO = 5, 2   # window t-5 … t-2 (4 quarters)

PROPERTY = ["面積_㎡", "築年数", "駅距離_分", "部屋数"]
CATEG = ["市区町村名", "建物の構造"]
MARKET = ["ward_lag", "station_rel_lag", "ward_mom", "station_n_log"]
ENCODED = ["district_rel"]
MACRO = ["m_jgb10y", "m_jgb10y_chg_1y", "m_call_rate", "m_usdjpy", "m_nikkei_log",
         "m_nikkei_yoy", "m_cpi_tokyo", "m_cpi_tokyo_yoy", "m_rent_tokyo_yoy", "m_real_gdp_yoy"]


def qindex(q: pd.Series) -> pd.Series:
    return q.str[:4].astype(int) * 4 + q.str[-1].astype(int) - 1


class AttrAdjuster:
    """Improvement A: estimate the effect of a unit's attributes (age, walk time, floor
    area, rooms, structure) so that each sale can be converted to the price per m² of
    an average ("standard") unit.

    log(price per m²) = attribute effects + ward × year level, fitted by linear regression.
    The ward × year levels are included so that differences in place and time are not
    mistaken for attribute effects. Attributes are binned (e.g. age 0-5, 6-10, ...), so
    the effects can bend.
    effect(df) = how much higher (log, ~%) the unit's attributes put it than an average unit.
    Fitted on transaction-survey rows of the training period only."""

    BINS = {"築年数": [-1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 200],
            "駅距離_分": [-1, 3, 6, 10, 15, 20, 200],
            "面積_㎡": [0, 20, 30, 40, 50, 60, 70, 80, 100, 200],
            "部屋数": [-1, 0, 1, 2, 3, 20]}

    def _cats(self, df):
        X = pd.DataFrame(index=df.index)
        for c, b in self.BINS.items():
            X[c] = pd.cut(df[c], b).astype(str)          # missing becomes its own bin "nan"
        X["構造"] = df["建物の構造"].fillna("不明").astype(str)   # 構造 = structure, 不明 = unknown
        return X

    def fit(self, df: pd.DataFrame):
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import OneHotEncoder
        X = self._cats(df)
        X["区年"] = df["市区町村名"].astype(str) + df["取引年"].astype(str)
        self.enc = OneHotEncoder(handle_unknown="ignore", min_frequency=30).fit(X)
        lr = LinearRegression().fit(self.enc.transform(X), np.log(df["unit_man"]))
        names = self.enc.get_feature_names_out()
        keep = ~pd.Series(names).str.startswith("区年_").to_numpy()
        self.coef = np.where(keep, lr.coef_, 0.0)       # keep the attribute effects only (drop ward × year, 区年)
        self.offset = 0.0
        self.offset = float(self.effect(df).mean())       # average unit = 0
        return self

    def effect(self, df: pd.DataFrame) -> pd.Series:
        X = self._cats(df)
        X["区年"] = "unused"
        return pd.Series(self.enc.transform(X) @ self.coef - self.offset, index=df.index)

    def table(self) -> pd.Series:
        """Effect of each category (%, relative to the dropped/base category)."""
        names = self.enc.get_feature_names_out()
        s = pd.Series(100 * self.coef, index=names)
        return s[s != 0].round(1)


def add_market_levels(df: pd.DataFrame, adjuster: AttrAdjuster | None = None) -> pd.DataFrame:
    """Add ward/station lagged levels to every row (both price types).
    adjuster given (improvement A): levels are medians of the "standardized" price per m²
    (lu - attr_effect) instead of the raw price per m²."""
    df = df.copy()
    df["qi"] = qindex(df["quarter"])
    df["lu_raw"] = np.log(df["unit_man"])
    df["attr_effect"] = adjuster.effect(df) if adjuster is not None else 0.0
    df["lu"] = df["lu_raw"] - df["attr_effect"]     # value used for the market levels
    src = df[df["成約価格フラグ"] == 0]
    rows = []
    for qi in sorted(df["qi"].unique()):
        win = src[src["qi"].between(qi - LAG_FROM, qi - LAG_TO)]
        if win.empty:
            continue
        w = win.groupby("市区町村名")["lu"].median().rename("ward_lag")
        s = win.groupby(["市区町村名", "最寄駅：名称"])["lu"].agg(["median", "size"])
        s.columns = ["st_med", "st_n"]
        s = s.reset_index()
        s["qi"] = qi
        rows.append((qi, w, s))
    wl = pd.concat([w.to_frame().assign(qi=qi).reset_index() for qi, w, _ in rows])
    sl = pd.concat([s for _, _, s in rows])
    df = df.merge(wl, on=["市区町村名", "qi"], how="left")
    df = df.merge(sl, on=["市区町村名", "最寄駅：名称", "qi"], how="left")
    df["st_n"] = df["st_n"].fillna(0)
    wgt = df["st_n"] / (df["st_n"] + K_SHRINK)
    df["station_rel_lag"] = (wgt * (df["st_med"] - df["ward_lag"])).fillna(0)
    df["station_n_log"] = np.log1p(df["st_n"])
    # momentum: change of the ward level over the past year (also lagged)
    prev = wl.assign(qi=wl["qi"] + 4).rename(columns={"ward_lag": "ward_lag_prev"})
    df = df.merge(prev, on=["市区町村名", "qi"], how="left")
    df["ward_mom"] = df["ward_lag"] - df["ward_lag_prev"]
    # level of the 23 wards as a whole and its change over a year (more sales, more stable)
    city = pd.Series({qi: src.loc[src["qi"].between(qi - LAG_FROM, qi - LAG_TO), "lu"].median()
                      for qi in sorted(df["qi"].unique())}, name="city_lag").dropna()
    city_mom = (city - city.reindex(city.index - 4).to_numpy()).rename("city_mom")
    df = df.merge(city_mom, left_on="qi", right_index=True, how="left")
    df["lu"] = df["lu_raw"]                          # the target is the actual price per m²
    df["y"] = df["lu"] - df["ward_lag"]
    return df.drop(columns=["st_med", "ward_lag_prev"])


# The lag window t-5…t-2 is centred 3.5 quarters before the sale; to move the level
# forward to the sale quarter, add 3.5/4 of the past year's change ("shift").
SHIFT_H = (LAG_FROM + LAG_TO) / 2 / 4


def market_level(df: pd.DataFrame, shift: str | None = None) -> pd.Series:
    """Log price-per-m² level the price is measured against.
    shift=None: ward_lag / "ward": + H × ward trend / "city": + H × 23-ward trend"""
    if shift is None:
        return df["ward_lag"]
    if shift in df.columns:          # a stage-1 prediction column, e.g. "g_macro"
        return df["ward_lag"] + df[shift].fillna(0)
    mom = df["ward_mom"] if shift == "ward" else df["city_mom"]
    return df["ward_lag"] + SHIFT_H * mom.fillna(0)


class DistrictEncoder:
    """Smoothed mean of y per (ward, district), fitted on training rows only."""

    def __init__(self, k: float = K_DISTRICT, n_folds: int = 5, seed: int = 0):
        self.k, self.n_folds, self.seed = k, n_folds, seed

    @staticmethod
    def _key(df):
        return df["市区町村名"].astype(str) + "|" + df["地区名"].astype(str)

    def _table(self, key, y):
        g = pd.DataFrame({"key": key.values, "y": y.values}).groupby("key")["y"].agg(["sum", "size"])
        return (g["sum"] + self.k * self.mu) / (g["size"] + self.k)

    def fit_transform(self, df: pd.DataFrame) -> pd.Series:
        key, y = self._key(df), df["y"]
        self.mu = float(y.mean())
        out = pd.Series(np.nan, index=df.index)
        for tr, te in KFold(self.n_folds, shuffle=True, random_state=self.seed).split(df):
            tab = self._table(key.iloc[tr], y.iloc[tr])
            out.iloc[te] = key.iloc[te].map(tab).fillna(self.mu).values
        self.table_ = self._table(key, y)
        return out - self.mu

    def transform(self, df: pd.DataFrame) -> pd.Series:
        return self._key(df).map(self.table_).fillna(self.mu) - self.mu


# MLIT columns not used at first (tested 2026-12-08). In the agent contract prices,
# renovation, floor-area ratio and use are almost always blank.
EXTRA_GROUPS = {
    "renovation": ["改装済み"],                        # renovated (1/0/missing)
    "zoning": ["都市計画", "容積率", "建ぺい率"],        # zoning, floor-area ratio, coverage
    "layout": ["間取り型", "納戸あり"],                  # layout type (LDK, DK, ...), storage room
    "use": ["用途_"],                                   # residential or not
}
EXTRA_CATEG = ["都市計画", "間取り型", "用途_"]


def add_extra(df: pd.DataFrame) -> pd.DataFrame:
    """Unused MLIT columns turned into model inputs (missing stays missing)."""
    df = df.copy()
    df["改装済み"] = df["改装"].map({"改装済み": 1.0, "未改装": 0.0})
    df["容積率"] = pd.to_numeric(df["容積率（％）"], errors="coerce")
    df["建ぺい率"] = pd.to_numeric(df["建ぺい率（％）"], errors="coerce")
    m = df["間取り_半角"].astype("string")
    df["納戸あり"] = m.str.contains(r"\+S", regex=True).astype(float).where(m.notna())
    df["間取り型"] = m.str.replace(r"^\d+", "", regex=True).str.replace(r"\+.*$", "", regex=True)
    df["用途_"] = df["用途"].where(df["用途"].isna(), df["用途"].where(df["用途"] == "住宅", "住宅以外"))
    return df


MACRO_SETS = {
    "all": MACRO,
    "rates": ["m_jgb10y", "m_jgb10y_chg_1y", "m_call_rate"],
    "changes": ["m_jgb10y_chg_1y", "m_nikkei_yoy", "m_cpi_tokyo_yoy", "m_rent_tokyo_yoy", "m_real_gdp_yoy"],
}


def feature_list(macro: bool | str | None, mom: bool = True, groups=()) -> list[str]:
    """macro: False/None = no macro, True = all, or a key of MACRO_SETS.
    mom: include ward_mom (ward change over the past year). groups: keys of EXTRA_GROUPS."""
    extra = MACRO if macro is True else MACRO_SETS.get(macro, []) if macro else []
    market = MARKET if mom else [c for c in MARKET if c != "ward_mom"]
    more = [c for g in groups for c in EXTRA_GROUPS[g]]
    return PROPERTY + CATEG + market + ENCODED + more + extra


def categories(train: pd.DataFrame) -> dict[str, list[str]]:
    """Category lists fixed from the training data (unseen values -> missing)."""
    return {c: sorted(train[c].dropna().astype(str).unique()) for c in CATEG + EXTRA_CATEG if c in train}


def to_matrix(df: pd.DataFrame, cols: list[str], cats: dict[str, list[str]]) -> pd.DataFrame:
    X = df[cols].copy()
    for c in CATEG + EXTRA_CATEG:
        if c in X:
            X[c] = pd.Categorical(X[c].astype("string"), categories=cats[c])
    return X
