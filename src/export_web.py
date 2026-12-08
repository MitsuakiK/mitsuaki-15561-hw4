"""5. Export the final model for the webpage's price calculator (runs in the browser).

The deployed model is the final model (standardized market level + renovation + layout
type) refitted on ALL transaction-survey rows up to 2026Q2, with the same settings that
were evaluated in evaluate.py. It prices a property "as of 2026Q3": the market levels
are medians of quarters 2025Q2 … 2026Q1 (t-5 … t-2), exactly as in training.

Writes docs/model.json with
  * the gradient-boosted trees (in the model's internal feature order)
  * category lists (ward, structure, layout type)
  * lookup tables: ward level, station level and sale counts, district encoding
  * typical error band from the test period (actual ÷ predicted quantiles)
and checks that a plain re-implementation of the trees (the same logic as the
JavaScript in docs/app.js) reproduces sklearn's predictions.

Run:  .venv/bin/python src/export_web.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from evaluate import FINAL_GROUPS, PRM, build
from features import K_SHRINK, LAG_FROM, LAG_TO, AttrAdjuster, qindex
from models import GBT
from prepare import ROOT, load_clean

WEB = ROOT / "docs"
WEB.mkdir(parents=True, exist_ok=True)
TARGET_Q = "2026Q3"


def export_trees(model):
    """Trees in the model's internal column order (categoricals first)."""
    pre = model._preprocessor
    order = []
    for name, _, cols in pre.transformers_:
        if name == "remainder":
            continue
        idx = np.flatnonzero(cols) if np.asarray(cols).dtype == bool else list(cols)
        order += [int(i) for i in idx]
    enc = pre.named_transformers_["encoder"]
    trees = []
    for (p,) in model._predictors:
        n = p.nodes
        bits = p.raw_left_cat_bitsets
        trees.append({
            "f": n["feature_idx"].tolist(),
            # JSON has no Infinity: ±inf thresholds become ±1e308 (same comparisons for real inputs)
            "t": [float(np.clip(v, -1e308, 1e308)) for v in n["num_threshold"]],
            "l": n["left"].tolist(), "r": n["right"].tolist(),
            "m": n["missing_go_to_left"].astype(int).tolist(),
            "leaf": n["is_leaf"].astype(int).tolist(),
            "v": [float(v) for v in n["value"]],
            "c": n["is_categorical"].astype(int).tolist(),
            "b": n["bitset_idx"].tolist(),
            "bits": bits.astype(np.int64).tolist(),
        })
    return order, [list(map(str, c)) for c in enc.categories_], trees, float(np.ravel(model._baseline_prediction)[0])


def tree_predict(x, trees, base):
    """x: internal-order feature vector (categoricals as codes, NaN = missing). Same as app.js."""
    s = base
    for t in trees:
        i = 0
        while not t["leaf"][i]:
            v = x[t["f"][i]]
            if v != v:                                   # missing
                left = t["m"][i] == 1
            elif t["c"][i]:
                code = int(v)
                word = t["bits"][t["b"][i]][code // 32] if code < 256 else 0
                left = ((word >> (code % 32)) & 1) == 1
            else:
                left = v <= t["t"][i]
            i = t["l"][i] if left else t["r"][i]
        s += t["v"][i]
    return s


def to_internal(X: pd.DataFrame, order, cats):
    """Turn the model's input frame into internal-order vectors (as app.js does)."""
    rows = np.empty((len(X), len(order)))
    n_cat = len(cats)
    for j, col_i in enumerate(order):
        col = X.iloc[:, col_i]
        if j < n_cat:
            mp = {c: k for k, c in enumerate(cats[j])}
            rows[:, j] = [mp.get(str(v), np.nan) if pd.notna(v) else np.nan for v in col]
        else:
            rows[:, j] = pd.to_numeric(col, errors="coerce").to_numpy(float)
    return rows


def level_tables(df_adj: pd.DataFrame, qi: int):
    """Ward / station levels for quarter qi from the standardized price per m2 (lu - attr_effect)."""
    src = df_adj[(df_adj["成約価格フラグ"] == 0) & df_adj["qi"].between(qi - LAG_FROM, qi - LAG_TO)]
    lu = src["lu_raw"] - src["attr_effect"]
    ward = lu.groupby(src["市区町村名"]).median()
    st = lu.groupby([src["市区町村名"], src["最寄駅：名称"]]).agg(["median", "size"])
    return ward, st


def main():
    clean = load_clean()
    tr_rows = lambda d: d[d["成約価格フラグ"] == 0]
    adj = AttrAdjuster().fit(tr_rows(clean))
    df = build(clean, adj)
    m = GBT(mom=False, groups=FINAL_GROUPS, **PRM["gbt"]).fit(tr_rows(df))
    print("trees:", m.model.n_iter_)

    order, cats, trees, base = export_trees(m.model)

    # ---- check 1: re-implemented trees == sklearn on real rows
    sample = df[df["quarter"] >= "2025Q3"].sample(400, random_state=0)
    X = m._prep(sample)
    ours = np.array([tree_predict(r, trees, base) for r in to_internal(X, order, cats)])
    diff = np.abs(ours - m.model.predict(X)).max()
    print("max |re-implementation - sklearn| =", diff)
    assert diff < 1e-9

    # ---- check 2: lookup tables reproduce the levels used in training (last full quarter)
    qi_last = int(df["qi"].max())
    ward, st = level_tables(df, qi_last)
    chk = df[df["qi"] == qi_last].drop_duplicates("市区町村名").set_index("市区町村名")["ward_lag"]
    assert np.allclose(chk, ward.reindex(chk.index)), "ward level mismatch"

    # ---- tables for the target quarter
    qi = int(qindex(pd.Series([TARGET_Q]))[0])
    ward, st = level_tables(df, qi)
    stations = {}
    for (w, s), r in st.iterrows():
        stations.setdefault(w, {})[s] = [round(float(r["median"]), 6), int(r["size"])]
    enc = m.enc
    district = {}
    for key, v in enc.table_.items():
        w, d = key.split("|", 1)
        if d != "nan":
            district.setdefault(w, {})[d] = round(float(v - enc.mu), 6)

    # ---- typical error band (test period, transaction survey, model trained to 2025Q2)
    p = pd.read_csv(ROOT / "outputs" / "test" / "test_predictions.csv")
    p = p[p["contract_price"] == 0]
    ratio = p["price_yen"] / p["predicted_price_yen"]
    band = {f"q{int(q * 100)}": round(float(ratio.quantile(q)), 4) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}

    out = {
        "as_of": TARGET_Q, "trained_until": str(df["quarter"].max()), "n_train": int(len(tr_rows(df))),
        "input_columns": list(X.columns), "order": order, "categories": cats,
        "baseline": base, "trees": trees,
        "k_shrink": K_SHRINK,
        "ward_level": {w: round(float(v), 6) for w, v in ward.items()},
        "stations": stations, "district": district,
        "band": band,
        # model.json keeps the source (Japanese) column, ward and category names: docs/app.js uses them as keys
        "ranges": {c: [float(tr_rows(df)[c].quantile(.005)), float(tr_rows(df)[c].quantile(.995))]
                   for c in ["面積_㎡", "築年数", "駅距離_分"]},
    }
    (WEB / "model.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print("wrote", WEB / "model.json", f"{(WEB / 'model.json').stat().st_size / 1e6:.1f} MB")
    print("input columns:", list(X.columns))
    print("categories:", [len(c) for c in cats], "band:", band)

    # test vectors for the JavaScript check (tests/check_web.js): inputs as strings ("" = missing)
    h = X.head(30)
    rows = [["" if pd.isna(v) else str(v) for v in r] for r in h.astype(object).itertuples(index=False)]
    (ROOT / "outputs" / "web_check.json").write_text(json.dumps(
        {"X": rows, "y": m.model.predict(h).tolist()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
