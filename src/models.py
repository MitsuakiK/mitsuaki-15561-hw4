"""Models compared in this project. Every model has fit(train_df) and
predict(df) -> predicted total price in yen.

Non-AI baselines (rules a person could apply with a spreadsheet):
  WardRule     recent median price per m² of the ward × floor area
  StationRule  recent median price per m² of the nearest station (shrunk toward the
               ward when the station has few sales) × floor area
ML models:
  Linear       linear regression (Ridge); predicts the gap to the market level
  GBT          gradient-boosted trees; predicts the gap to the market level (final model)
               target="lu" predicts log price per m² directly (for comparison)
               macro=True/"rates"/"changes" adds economic indicators

shift (features.market_level): the market level the price is measured against.
  None   = ward median over quarters t-5 … t-2
  "ward" = plus 3.5 quarters of the ward's change over the past year
  "city" = plus the same for the 23 wards as a whole
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEG, DistrictEncoder, categories, feature_list, market_level, to_matrix

SHIFT_LABEL = {None: "", "ward": " (shifted by ward trend)", "city": " (shifted by 23-ward trend)",
               "g_momentum": " (two-stage: recent trend)", "g_mean": " (two-stage: past average change)",
               "g_macro": " (two-stage: economic data)",
               "attr_effect": " (+ linear attribute effects)"}
MACRO_LABEL = {False: "", None: "", True: " + economic data", "all": " + economic data",
               "rates": " + interest rates only", "changes": " + economic data (changes only)"}


def _price(log_unit_man, area):
    return np.exp(log_unit_man) * 10_000 * area


class WardRule:
    def __init__(self, shift=None):
        self.shift = shift
        self.name = "No ML: ward price per m2 x area" + SHIFT_LABEL[shift]

    def fit(self, train):
        return self

    def predict(self, df):
        return _price(market_level(df, self.shift), df["面積_㎡"])


class StationRule(WardRule):
    def __init__(self, shift=None):
        self.shift = shift
        self.name = "No ML: station price per m2 x area" + SHIFT_LABEL[shift]

    def predict(self, df):
        return _price(market_level(df, self.shift) + df["station_rel_lag"], df["面積_㎡"])


class _Learned:
    """Shared plumbing: target, district encoding, feature matrix."""
    macro = False
    mom = True
    shift = None
    target = "rel"   # "rel" = relative to the market level, "lu" = log price per m² itself
    groups = ()      # extra inputs, keys of features.EXTRA_GROUPS

    def _base(self, df):
        return market_level(df, self.shift) if self.target == "rel" else 0

    def _prep_fit(self, train):
        train = train.assign(y=train["lu"] - self._base(train))
        self.enc = DistrictEncoder()
        train = train.assign(district_rel=self.enc.fit_transform(train))
        self.cols = feature_list(self.macro, self.mom, self.groups)
        self.cats = categories(train)
        return to_matrix(train, self.cols, self.cats), train["y"]

    def _prep(self, df):
        df = df.assign(district_rel=self.enc.transform(df))
        return to_matrix(df, self.cols, self.cats)

    def predict(self, df):
        return _price(self._base(df) + self.model.predict(self._prep(df)), df["面積_㎡"])


class Linear(_Learned):
    def __init__(self, alpha: float = 1.0, shift=None):
        self.alpha, self.shift = alpha, shift
        self.name = "Linear regression" + SHIFT_LABEL[shift]

    def fit(self, train):
        X, y = self._prep_fit(train)
        num = [c for c in self.cols if c not in CATEG]
        pre = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
             num + ["log_area"]),
            ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                                  OneHotEncoder(handle_unknown="ignore")), CATEG),
        ])
        self.model = make_pipeline(pre, Ridge(alpha=self.alpha))
        self.model.fit(self._lin(X), y)
        return self

    @staticmethod
    def _lin(X):
        return X.assign(log_area=np.log(X["面積_㎡"])).astype({c: object for c in CATEG})

    def _prep(self, df):
        return self._lin(super()._prep(df))


class GBT(_Learned):
    def __init__(self, macro=False, target: str = "rel", shift=None, mom: bool = True, groups=(), **params):
        self.macro, self.target, self.shift, self.mom, self.groups = macro, target, shift, mom, tuple(groups)
        self.params = dict(learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50,
                           l2_regularization=1.0, max_iter=2000, early_stopping=True,
                           validation_fraction=0.1, n_iter_no_change=30, random_state=0)
        self.params.update(params)
        if target == "lu":
            self.name = "Gradient boosting (price per m2 directly)" + MACRO_LABEL[macro]
        else:
            self.name = ("Gradient boosting" + SHIFT_LABEL[shift] + ("" if mom else " (no trend input)")
                         + MACRO_LABEL[macro] + "".join(f" + {g}" for g in self.groups))

    def fit(self, train):
        X, y = self._prep_fit(train)
        self.model = HistGradientBoostingRegressor(categorical_features="from_dtype", **self.params)
        self.model.fit(X, y)
        return self
