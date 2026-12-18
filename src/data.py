"""Download raw series and align them to month-end.

Every download is saved as-is to data/raw/ and recorded in
data/raw/manifest.json with its source, download date and SHA-256 hash.
"""

from __future__ import annotations

import hashlib
import io
import json
from datetime import date

import pandas as pd
import requests

from src.config import DATA_RAW, DOWNLOAD_START

MANIFEST = DATA_RAW / "manifest.json"
TIMEOUT = 60

FRED_SERIES = {
    "us10y": "DGS10",
    "vix": "VIXCLS",
    "cpi": "CPIAUCNS",
}


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(name: str, source: str, series_id: str, path) -> None:
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    manifest[name] = {
        "source": source,
        "series_id": series_id,
        "file": path.name,
        "downloaded": date.today().isoformat(),
        "sha256": _sha256(path),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def data_version() -> str:
    """Short hash over all raw files listed in the manifest."""
    manifest = json.loads(MANIFEST.read_text())
    joined = "".join(manifest[k]["sha256"] for k in sorted(manifest))
    return hashlib.sha256(joined.encode()).hexdigest()[:12]


# ---------------------------------------------------------------- FRED

def fetch_fred(name: str) -> None:
    """Download one FRED series as CSV (no API key needed)."""
    series_id = FRED_SERIES[name]
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    resp = requests.get(
        url, params={"id": series_id, "cosd": DOWNLOAD_START}, timeout=TIMEOUT
    )
    resp.raise_for_status()
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    path = DATA_RAW / f"{name}.csv"
    path.write_bytes(resp.content)
    _record(name, "FRED", series_id, path)


def load_fred(name: str) -> pd.Series:
    """Read a downloaded FRED file. Missing values ('.') become NaN."""
    path = DATA_RAW / f"{name}.csv"
    df = pd.read_csv(path, na_values=["."])
    df.columns = ["date", name]
    s = df.set_index(pd.to_datetime(df["date"]))[name].astype(float)
    s.index.name = "date"
    return s


# --------------------------------------------------------------- Yahoo

YAHOO_SERIES = {
    "gold": "GC=F",
    "spx": "^GSPC",
    "dxy": "DX-Y.NYB",
}


def fetch_yahoo(name: str) -> None:
    """Download daily unadjusted closes from Yahoo Finance via yfinance."""
    import yfinance as yf

    ticker = YAHOO_SERIES[name]
    df = yf.download(
        ticker,
        start=DOWNLOAD_START,
        interval="1d",
        auto_adjust=False,
        progress=False,
        multi_level_index=False,
    )
    if df.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    path = DATA_RAW / f"{name}.csv"
    df[["Close"]].rename(columns={"Close": name}).to_csv(path, index_label="date")
    _record(name, "Yahoo Finance", ticker, path)


def load_yahoo(name: str) -> pd.Series:
    path = DATA_RAW / f"{name}.csv"
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return df[name].astype(float)


# ----------------------------------------------------------------- GPR

GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"


def fetch_gpr() -> None:
    """Download the Caldara-Iacoviello monthly GPR export."""
    resp = requests.get(GPR_URL, timeout=TIMEOUT)
    resp.raise_for_status()
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    path = DATA_RAW / "gpr.xls"
    path.write_bytes(resp.content)
    _record("gpr", "Caldara and Iacoviello", "GPR (data_gpr_export.xls)", path)


def load_gpr() -> pd.Series:
    """Monthly GPR index, dated to the first day of the month it describes."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = pd.read_excel(DATA_RAW / "gpr.xls", engine="xlrd")
    s = df.set_index(pd.to_datetime(df["month"]))["GPR"].astype(float).dropna()
    s.index.name = "date"
    s.name = "gpr"
    return s


# ----------------------------------------------------------- alignment

def to_month_end(daily: pd.Series, as_of: pd.Timestamp | None = None) -> pd.Series:
    """Last valid observation in each calendar month, indexed by month-end.

    The month that contains ``as_of`` (default: today) is dropped because
    it is not complete yet.
    """
    as_of = pd.Timestamp(as_of or date.today()).normalize()
    monthly = daily.dropna().resample("ME").last()
    return monthly[monthly.index < as_of.to_period("M").to_timestamp("M")]


def released(monthly: pd.Series, lag_months: int) -> pd.Series:
    """Re-date a monthly series from the month it describes to the
    month-end at which it was available.

    A value describing month m (dated to any day in m) is moved to the
    end of month m + lag_months.
    """
    out = monthly.copy()
    out.index = (out.index.to_period("M") + lag_months).to_timestamp("M")
    return out


# ---------------------------------------------------------------- gold

def load_gold() -> pd.Series:
    """Daily gold price in USD: Yahoo continuous front-month COMEX future.

    History starts in late August 2000; earlier months are missing on
    purpose rather than filled from a different source.
    """
    return load_yahoo("gold")


# --------------------------------------------------------------- panel

MARKET_DAILY = ("us10y", "vix")
YAHOO_DAILY = ("spx", "dxy")


def assemble_panel(raw: dict[str, pd.Series],
                   as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Monthly table of what was known at each month-end.

    ``raw`` maps names to raw series: daily for gold, us10y, vix, spx and
    dxy; monthly (dated to the month described) for cpi and gpr.
    Row t holds month-end t values for daily series, and the latest
    released value for CPI and GPR (one month behind, see config).
    """
    from src.config import RELEASE_LAG_MONTHS, STUDY_START

    cols = {}
    for name in ("gold",) + MARKET_DAILY + YAHOO_DAILY:
        cols[name] = to_month_end(raw[name], as_of)
    for name in ("cpi", "gpr"):
        cols[name] = released(raw[name], RELEASE_LAG_MONTHS[name])

    panel = pd.DataFrame(cols)
    last_complete = min(cols[n].index[-1] for n in ("gold",) + MARKET_DAILY + YAHOO_DAILY)
    # Keep one year before the study start for 12-month changes.
    start = pd.Timestamp(STUDY_START) - pd.DateOffset(months=12)
    panel = panel.loc[(panel.index >= start) & (panel.index <= last_complete)]
    panel.index.name = "month_end"
    return panel


def build_panel(as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Load every downloaded raw file and assemble the monthly panel."""
    raw = {"gold": load_gold(), "cpi": load_fred("cpi"), "gpr": load_gpr()}
    for name in MARKET_DAILY:
        raw[name] = load_fred(name)
    for name in YAHOO_DAILY:
        raw[name] = load_yahoo(name)
    return assemble_panel(raw, as_of)


def fetch_all() -> None:
    """Download every raw series."""
    for name in FRED_SERIES:
        fetch_fred(name)
    for name in YAHOO_SERIES:
        fetch_yahoo(name)
    fetch_gpr()


def fetch_gold() -> None:
    fetch_yahoo("gold")
