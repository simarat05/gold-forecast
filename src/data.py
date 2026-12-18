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
