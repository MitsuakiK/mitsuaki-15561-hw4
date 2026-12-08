"""Analysis dataset: apply the agreed cleaning rules to the base data.

Shared by the EDA and modeling scripts so every step uses the same rows.

Rules (agreed 2026-12-07):
  1. Tokyo's 23 wards only
  2. drop sales with special circumstances (auctions, sales between related parties, ...)
  3. drop rows whose area is written as an upper bound ("2000㎡以上" = 2,000 m² or more)
  4. keep 10 m² <= floor area <= 200 m²  (whole-building sales and tiny units are out of scope)
  5. keep ¥100k <= price per m² <= ¥5M
  6. building age < 0 (sold before completion) -> 0
Both price sources are kept; `成約価格フラグ` (contract-price flag) tells them apart.
Modeling trains on the transaction survey (不動産取引価格情報, flag 0) and uses the
agent contract prices (成約価格情報, flag 1) only as an extra test set.

Run alone to print the cleaning log:  .venv/bin/python src/prepare.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE_CSV = ROOT / "DATA" / "base_data_transactions.csv"

AREA_MIN, AREA_MAX = 10, 200
UNIT_MIN, UNIT_MAX = 100_000, 5_000_000

# Time split (by quarter label). Test = latest 4 quarters, validation = 4 before.
VALID_START, TEST_START = "2024Q3", "2025Q3"


def load_clean(verbose: bool = False) -> pd.DataFrame:
    df = pd.read_csv(BASE_CSV, low_memory=False)
    log = [("base data (all of Tokyo)", len(df))]

    steps = [
        ("23 wards only", df["23区フラグ"] == 1),
        ("drop special circumstances (auctions etc.)", df["特殊事情フラグ"] == 0),
        ("drop areas written as an upper bound", df["面積_上限表記フラグ"] == 0),
        (f"floor area {AREA_MIN}-{AREA_MAX} m2", df["面積_㎡"].between(AREA_MIN, AREA_MAX)),
        (f"price per m2 {UNIT_MIN:,}-{UNIT_MAX:,} yen",
         df["㎡単価_円"].between(UNIT_MIN, UNIT_MAX)),
    ]
    keep = pd.Series(True, index=df.index)
    for name, cond in steps:
        keep &= cond
        log.append((name, int(keep.sum())))
    df = df[keep].copy()

    n_neg = int((df["築年数"] < 0).sum())
    df.loc[df["築年数"] < 0, "築年数"] = 0
    log.append((f"negative building age set to 0 in {n_neg} rows (no rows removed)", len(df)))

    df["log_price"] = np.log(df["価格_円"])
    df["unit_man"] = df["㎡単価_円"] / 10_000  # price per m² in units of ¥10,000 (万円)
    df["split"] = np.where(df["quarter"] >= TEST_START, "test",
                           np.where(df["quarter"] >= VALID_START, "valid", "train"))

    if verbose:
        for name, n in log:
            print(f"{n:>8,}  {name}")
        print(pd.crosstab(df["split"], df["成約価格フラグ"], margins=True))
    df.attrs["cleaning_log"] = log
    return df


if __name__ == "__main__":
    load_clean(verbose=True)
