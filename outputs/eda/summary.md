# Exploratory analysis: summary (results of `src/eda.py`)

Numbers are in `eda_numbers.json`, figures are the PNGs in this folder. Every figure that informed modeling choices uses **only data before the test period (2025 Q3 onward)**.

## Rows analysed (`src/prepare.py`)
416,372 rows → 23 wards 351,910 → drop special circumstances 348,423 → drop areas written as an upper bound 348,421 → floor area 10–200 m² 348,111 → price per m² ¥100k–¥5M **347,168 rows** (negative building age set to 0 in 458 rows).
Split: training 281,251 / validation 33,169 / test 32,748 (of which transaction survey: 225,710 / 14,143 / 11,715).

## Findings
1. **The market roughly doubled since 2013** (A): median price per m² went from ¥600k (2013) to ¥1.11M (2025). The test period is at ¥1.15–1.20M, above the highest level in the training period (¥1.12M). → The model has to predict levels it has never seen.
2. **Location matters most** (B, C): ward medians range from ¥1.60M per m² (Minato) to ¥570k (Adachi), about 2.8×. Within a ward, station medians differ by 1.6× on average (2.5× in Koto). After removing time effects, ward explains 31% of the variation in price per m², station 38% and district 41%. → **Worth including the station.**
3. **Building age and walk time matter too** (D): age 0–5 years ¥1.36M per m², 46+ years ¥670k. Prices drop sharply beyond about a 12-minute walk. Floor area has a U shape: small and large units have higher prices per m². → These relationships are not straight lines, which suits tree-based models.
4. **Beware of spurious correlation in economic data** (E, E2): the Nikkei and CPI correlate 0.84–0.92 with prices in levels, but only 0.1–0.55 in year-on-year changes. The 10-year JGB yield is −0.62 in levels and +0.11 in changes. → Much of the level correlation may only reflect that both moved over time.
5. **Economic data in the test period is outside the training range**: the 10-year JGB yield peaked at 1.89% in training but is 1.42–2.21% in the test period. Nikkei, CPI and rents are also at record highs.
6. **The two price sources differ** (F): in 2021 Q1 – 2025 Q2, the transaction survey has a median of 40 m² and ¥34M, the agent contract prices 60 m² and ¥52M. The transaction survey probably contains more small (e.g. investment studio) units.
7. **Predict the log price** (G): skewness of the total price is 5.1, of its log 0.0.
8. **Few missing values**: the planned features are mostly ≤5% missing. The agent contract prices, however, have no renovation or floor-area-ratio fields.
