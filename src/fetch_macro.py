"""Download the raw macroeconomic series used in the model.

Every file is saved unchanged under DATA/macro/raw/, and a manifest
(DATA/macro/raw/manifest.csv) records the source URL and the download time,
so the numbers on the webpage can be traced back to their sources.

Run:  .venv/bin/python src/fetch_macro.py            (all)
      .venv/bin/python src/fetch_macro.py NAME ...   (only some series)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "DATA" / "macro" / "raw"

START = "200401"  # one year before the first transaction quarter (2005Q3), for lags / YoY
END = "202612"

BOJ_API = "https://www.stat-search.boj.or.jp/api/v1/getDataCode"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
ESTAT_FILE = "https://www.e-stat.go.jp/stat-search/file-download?fileKind=1&statInfId={stat_id}"

# name -> (description, URL, output file name)
SOURCES: dict[str, dict[str, str]] = {
    "jgb10y": {
        "desc": "Ministry of Finance, JGB interest rates (daily, 10-year)",
        "url": "https://www.mof.go.jp/jgbs/reference/interest_rate/data/jgbcm_all.csv",
        "file": "mof_jgbcm_all.csv",
    },
    "call_rate": {
        "desc": "Bank of Japan, uncollateralized overnight call rate, monthly average (FM02/STRACLUCON)",
        "url": f"{BOJ_API}?format=json&lang=en&db=FM02&startDate={START}&endDate={END}&code=STRACLUCON",
        "file": "boj_call_rate.json",
    },
    "usdjpy": {
        "desc": "Bank of Japan, USD/JPY spot at 17:00 in the Tokyo market, monthly average (FM08/FXERM07)",
        "url": f"{BOJ_API}?format=json&lang=en&db=FM08&startDate={START}&endDate={END}&code=FXERM07",
        "file": "boj_usdjpy.json",
    },
    "cpi_tokyo": {
        "desc": "Statistics Bureau, 2020-base CPI, Tokyo wards, sub-group indices, monthly (e-Stat 000032103981)",
        "url": ESTAT_FILE.format(stat_id="000032103981"),
        "file": "estat_cpi_tokyo_ku.csv",
    },
    "nikkei225": {
        "desc": "Nikkei 225 stock average, daily (FRED NIKKEI225)",
        "url": FRED_CSV.format(series="NIKKEI225"),
        "file": "fred_nikkei225.csv",
    },
    "real_gdp": {
        "desc": "Real GDP, quarterly, seasonally adjusted (FRED JPNRGDPEXP)",
        "url": FRED_CSV.format(series="JPNRGDPEXP"),
        "file": "fred_jpnrgdpexp.csv",
    },
    # ---- added 2026-12-08 (extra indicators for the two-stage model) ----
    "loan_rate_long": {
        "desc": "Bank of Japan, average contracted interest rate on new long-term loans, domestic banks, monthly (IR04/DLLR2CIDBNL3), includes housing loans",
        "url": f"{BOJ_API}?format=json&lang=en&db=IR04&startDate={START}&endDate={END}&code=DLLR2CIDBNL3",
        "file": "boj_loan_rate_long.json",
    },
    "construction_deflator": {
        "desc": "MLIT construction cost deflator, monthly (up to September 2026, published 2026-11-30)",
        "url": "https://www.mlit.go.jp/statistics/details/content/deftsuki_2609.xlsx",
        "file": "mlit_construction_deflator.xlsx",
    },
    "construction_deflator_2015": {
        "desc": "MLIT construction cost deflator, FY2015 base, monthly, April 2011 - March 2026 (e-Stat 000040459203)",
        "url": "https://www.e-stat.go.jp/stat-search/file-download?statInfId=000040459203&fileKind=0",
        "file": "mlit_construction_deflator_2015base.xlsx",
    },
    "construction_deflator_2011": {
        "desc": "MLIT construction cost deflator, FY2011 base, monthly, up to March 2019 (e-Stat 000031832586)",
        "url": "https://www.e-stat.go.jp/stat-search/file-download?statInfId=000031832586&fileKind=0",
        "file": "mlit_construction_deflator_2011base.xls",
    },
    "housing_starts": {
        "desc": "MLIT building starts statistics, housing starts by prefecture, monthly time series (up to October 2026)",
        "url": "https://www.mlit.go.jp/sogoseisaku/jouhouka/content/kenbetu810.xls",
        "file": "mlit_housing_starts_pref.xls",
    },
}


def download(url: str, dest: Path, retries: int = 3) -> int:
    """Download url to dest and return the number of bytes. Raises on failure."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=120, headers={"User-Agent": "hw4-macro-fetch/1.0"})
            r.raise_for_status()
            if len(r.content) < 200:
                raise ValueError(f"response too small ({len(r.content)} bytes)")
            if dest.suffix == ".json":
                status = json.loads(r.content).get("STATUS")
                if status != 200:
                    raise ValueError(f"BOJ API returned STATUS={status}")
            dest.write_bytes(r.content)
            return len(r.content)
        except (requests.RequestException, ValueError) as e:
            last_err = e
            print(f"  attempt {attempt} failed: {e}", file=sys.stderr)
            time.sleep(3 * attempt)
    raise RuntimeError(f"could not download {url}") from last_err


def main(only: list[str] | None = None) -> None:
    """only: download just these series and keep the other manifest rows."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows, failed = [], []
    manifest = RAW_DIR / "manifest.csv"
    if only and manifest.exists():
        with open(manifest, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["name"] not in only]
    for name, src in SOURCES.items():
        if only and name not in only:
            continue
        dest = RAW_DIR / src["file"]
        print(f"- {name}: {src['desc']}")
        try:
            size = download(src["url"], dest)
        except RuntimeError as e:
            print(f"  FAILED: {e}", file=sys.stderr)
            failed.append(name)
            continue
        rows.append(
            {
                "name": name,
                "description": src["desc"],
                "url": src["url"],
                "file": src["file"],
                "bytes": size,
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        print(f"  saved {dest.relative_to(ROOT)} ({size:,} bytes)")
        time.sleep(1)  # be polite to the servers

    with open(RAW_DIR / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["name"])
        w.writeheader()
        w.writerows(rows)

    if failed:
        sys.exit(f"Failed series: {', '.join(failed)}")


if __name__ == "__main__":
    # .venv/bin/python src/fetch_macro.py                 -> all series
    # .venv/bin/python src/fetch_macro.py name1 name2     -> only these series
    main(sys.argv[1:] or None)
