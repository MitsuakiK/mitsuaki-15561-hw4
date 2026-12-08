# What is a fair price for a used condo in Tokyo?

A machine-learning model that prices second-hand condominiums in Tokyo's 23 wards. It is evaluated on a later year it never saw and compared with rules of thumb (ward or station price per m² × floor area).

- **Webpage:** <https://mitsuakik.github.io/mitsuaki-15561-hw4/> (source in `docs/`, published with GitHub Pages)
- **Final model:** gradient-boosted trees (scikit-learn `HistGradientBoostingRegressor`). The model predicts how far a unit sits above or below its ward's recent, unit-mix-standardized market level.
- **Test year (Jul 2025 – Jun 2026), transaction survey:** median absolute error of the price **10.9%**, against **21.1%** for the best rule of thumb.

## Data

| File | Source |
|---|---|
| `DATA/Tokyo_20053_20262.zip` | MLIT Real Estate Information Library (不動産情報ライブラリ), <https://www.reinfolib.mlit.go.jp/realEstatePrices/>. Filters: Tokyo, used condominiums (中古マンション等), transaction survey + contract prices, 2005 Q3 – 2026 Q2. Downloaded manually as CSV (Shift-JIS) and kept unmodified. |
| `DATA/macro/raw/` | Economic indicators (MOF JGB yields, Bank of Japan API, e-Stat CPI, FRED, MLIT construction deflator and housing starts). `manifest.csv` records each URL and download time. They were tested but are not used by the final model. |

The raw files are committed so the results can be reproduced without downloading anything. `src/fetch_macro.py` re-downloads the macro series, but the sources may have been revised since.

## Setup

Python 3.13 (tested with 3.13.2) and, for the JavaScript check only, Node.js.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Reproducing every number and figure

Run from the repository root, in this order. Each script prints its key numbers and writes to `outputs/` (or `docs/` for the webpage).

| Step | Command | Produces |
|---|---|---|
| 1. Data | `.venv/bin/python src/build_macro.py` <br> `.venv/bin/python src/build_macro_extra.py` <br> `.venv/bin/python src/build_base_data.py` | `DATA/macro/*.csv`, `DATA/base_data_transactions.csv` (all rows plus helper columns). Cleaning rules are applied in `src/prepare.py` (`load_clean(verbose=True)` prints each rule and the rows it removes). |
| 2. Exploratory analysis | `.venv/bin/python src/eda.py` | `outputs/eda/` |
| 3. Models (validation year only) | `.venv/bin/python src/train.py` | hyper-parameter tuning (`outputs/models/tuning.csv`, `params.json`) and baselines, linear and gradient boosting (`valid_results.csv`) |
| | `.venv/bin/python src/experiments.py` | macro inputs and the momentum feature (`experiments_valid.csv`) |
| | `.venv/bin/python src/stage1.py` <br> `.venv/bin/python src/stage2.py` | two-stage macro forecast (`outputs/stage1/`, `stage2_valid.csv`) |
| | `.venv/bin/python src/exp_adjusted.py` | unit-mix-standardized market level (`exp_adjusted_valid.csv`, `attr_effects_train.csv`) |
| | `.venv/bin/python src/exp_extra.py` | renovation flag, layout type, zoning, use (`exp_extra_valid.csv`) |
| 4. Test (run once) | `.venv/bin/python src/evaluate.py` | `outputs/test/test_results.csv`, `test_by_quarter.csv`, `test_predictions.csv` |
| 5. Robustness | `.venv/bin/python src/robustness.py` | rolling yearly test 2015–2025 and random 2/3–1/3 split (`outputs/test/robust_*.csv`), about 30 min |
| 6. Analysis | `.venv/bin/python src/analysis.py` | importance, learned effects, errors by group, largest misses (`outputs/analysis/`) |
| 7. Webpage | `.venv/bin/python src/web_figures.py` <br> `.venv/bin/python src/export_web.py` <br> `node tests/check_web.js` | English figures (`docs/figures/`). The final model refitted on all data up to 2026 Q2, exported for the in-browser calculator (`docs/model.json`). The check that the JavaScript predictor matches scikit-learn exactly (prints `max abs diff 0`). |

The development chart on the webpage (`docs/figures/versions.png`) uses the validation results in `outputs/models/*.csv` from step 3.

To view the webpage locally: `python3 -m http.server 8000 --directory docs`, then open <http://localhost:8000>. The calculator loads `model.json`, so opening the file directly does not work.

## Method in brief

- **Split by time.** Train on sales up to Jun 2024, choose the design on Jul 2024 – Jun 2025 (validation), then test once on Jul 2025 – Jun 2026 after refitting on data up to Jun 2025. Agent contract prices (成約価格情報) are never used for training and serve as a second test set.
- **Target.** The target is log price per m² minus the ward's market level, where the market level is the median over the quarters 2–5 before the sale (only data that would already be published). Predicted price = exp(level + prediction) × area.
- **Standardized market level.** Before taking medians, each sale is converted to a "standard unit" using age, walk, size, rooms and structure effects. These effects come from a linear regression with ward × year fixed effects, fitted on training rows only (`AttrAdjuster` in `src/features.py`).
- **Other inputs.** The model also uses the station level (shrunk toward the ward level when a station has few sales), an out-of-fold district encoding, floor area, age, walk time, rooms, layout type, storage room, structure and the renovation flag. Missing values go to the model as missing.
- **Metrics.** Median absolute percentage error of the price, share within ±10%, and median bias (positive = too high). Results are given for all sizes and for units of 40 m² or more.

## Handling errors and unexpected inputs

- `src/prepare.py` drops special-circumstance sales, floor areas outside 10–200 m² and ¥/m² outside 100k–5M, and sets negative building ages to 0. It logs every step.
- Unseen categories become missing values. Stations with few sales are shrunk toward their ward, and unknown stations or districts fall back to the ward level.
- The calculator (`docs/app.js`, `validate()`) rejects non-numeric, negative or out-of-range inputs with a message, and warns about rare-but-valid inputs.

## Japanese names in the code

The MLIT files are in Japanese. Inside the code, data columns keep their source names so that every step can be traced back to the raw CSV; every table and chart in `outputs/` and `docs/` is written in English. `src/glossary.py` holds the full mapping. The main columns:

| In the code | Meaning |
|---|---|
| `市区町村名` | ward |
| `地区名` | district (town name) |
| `最寄駅：名称` | nearest station |
| `価格_円` | price (yen) |
| `面積_㎡` | floor area (m²) |
| `㎡単価_円` | price per m² (yen) |
| `築年数` | building age (years) |
| `駅距離_分` | walk to the station (minutes) |
| `部屋数` | number of rooms |
| `建物の構造` | structure (RC, SRC, steel, ...) |
| `改装` / `改装済み` | renovation / renovated (1/0) |
| `間取り型` / `納戸あり` | layout type (LDK, DK, ...) / has storage room |
| `成約価格フラグ` | 1 = agent contract price, 0 = transaction survey |
| `特殊事情フラグ` | sale with special circumstances (dropped) |

Station and district names have no standard English form, so they stay in Japanese in the tables and in the calculator.

## Repository layout

```
src/        all code (one script per step above; shared code in prepare.py, features.py, models.py, metrics.py, glossary.py)
DATA/       raw downloads (zipped transactions, macro raw files) and derived macro tables
outputs/    every table and figure produced by the scripts
docs/       the webpage (index.html, app.js, model.json, figures/)
tests/      check that the in-browser model equals the Python model
```

## Notes

- No API keys or credentials are used.
- Building this project involved an AI coding agent (Claude Code). The reflection report on that collaboration is submitted separately.
