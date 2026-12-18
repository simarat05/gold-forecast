"""Monthly update for the dashboard: next-month forecast and track record.

Run once a month after the month-end:

    python -m src.live --fetch

The dashboard model was fixed before the final test
(reports/final_test_plan.md). Each run:

1. forecasts the newest month-end with the same walk-forward rule as the
   backtest (trained on earlier months only, one-month embargo), and logs
   the call in reports/live/live_calls.csv with the date it was made;
2. fills in outcomes for logged calls whose month has now finished;
3. writes the full track record: development backtest, final test and
   live calls, each labelled by where it came from.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import config

MODEL = ("logit", "macro_mom")      # chosen by the rule in final_test_plan.md
BASELINE = ("majority", "none")
LIVE_DIR = config.REPORTS / "live"


def _factories():
    from src import models as m
    from src.features import FEATURE_SETS

    return {
        MODEL: lambda: m.logit(FEATURE_SETS["macro_mom"]),
        BASELINE: m.MajorityDirection,
    }


def forecast_row(dataset: pd.DataFrame, row: int, make_model) -> pd.DataFrame:
    """Forecast one row with a model trained on rows 0 .. row - 1 - gap."""
    train = dataset.iloc[: row - config.GAP_MONTHS]
    train = train[train["y_ret"].notna()]
    model = make_model().fit(train, train["y_ret"])
    out = model.predict(dataset.iloc[[row]])
    if "threshold" not in out:
        out["threshold"] = 0.5
    return out[["p_up", "threshold"]]


def _backtest(name: str, source: str) -> pd.DataFrame:
    """Saved walk-forward forecasts for one model and stage."""
    prefix = {"development": "dev", "final test": "final"}[source]
    p = pd.read_csv(config.REPORTS / "predictions" / f"{prefix}_{name[0]}_{name[1]}.csv",
                    index_col=0, parse_dates=True)
    if "threshold" not in p:
        p["threshold"] = 0.5
    return p[["p_up", "threshold", "y_ret", "y_up"]]


def update(dataset: pd.DataFrame, data_version: str, now: datetime | None = None) -> dict:
    """Log the newest forecast, fill outcomes and rebuild the track record."""
    now = now or datetime.now(timezone.utc)
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    calls_path = LIVE_DIR / "live_calls.csv"
    calls = (pd.read_csv(calls_path, index_col=0, parse_dates=True)
             if calls_path.exists() else pd.DataFrame())

    final_end = pd.Timestamp(json.loads(
        (config.REPORTS / "FINAL_TEST_DONE.json").read_text())["last_forecast"])
    factories = _factories()

    # Log a forecast for every month-end after the final test not yet logged.
    for i in range(len(dataset)):
        t = dataset.index[i]
        if t <= final_end or t in calls.index:
            continue
        m = forecast_row(dataset, i, factories[MODEL])
        b = forecast_row(dataset, i, factories[BASELINE])
        row = pd.DataFrame({
            "p_up": m["p_up"].values, "threshold": m["threshold"].values,
            "baseline_p_up": b["p_up"].values,
            "made_at": now.isoformat(timespec="seconds"),
            "data_version": data_version,
        }, index=[t])
        calls = pd.concat([calls, row])
    calls.index.name = "month_end"

    # Outcomes for logged calls whose next month is now complete.
    known = dataset["y_ret"].reindex(calls.index)
    calls["y_ret"] = known
    calls["y_up"] = (known > 0).astype(float).where(known.notna())
    calls.to_csv(calls_path)

    # Track record: development, final test, live.
    parts = []
    for source in ("development", "final test"):
        m = _backtest(MODEL, source)
        b = _backtest(BASELINE, source)
        parts.append(pd.DataFrame({
            "source": source, "p_up": m["p_up"], "threshold": m["threshold"],
            "baseline_p_up": b["p_up"], "y_ret": m["y_ret"], "y_up": m["y_up"]}))
    parts.append(calls.assign(source="live")[
        ["source", "p_up", "threshold", "baseline_p_up", "y_ret", "y_up"]])
    rec = pd.concat(parts)
    rec.index.name = "month_end"
    rec["call_up"] = (rec["p_up"] > rec["threshold"]).astype(int)
    rec["baseline_call_up"] = (rec["baseline_p_up"] > 0.5).astype(int)
    done = rec["y_up"].notna()
    rec["hit"] = (rec["call_up"] == rec["y_up"]).astype(float).where(done)
    rec["baseline_hit"] = (rec["baseline_call_up"] == rec["y_up"]).astype(float).where(done)
    rec.to_csv(LIVE_DIR / "track_record.csv")

    latest = calls.iloc[-1]
    target_month = (calls.index[-1] + pd.offsets.MonthEnd(1)).strftime("%B %Y")
    info = {
        "forecast_made_at_month_end": str(calls.index[-1].date()),
        "target_month": target_month,
        "p_up": float(latest["p_up"]),
        "threshold": float(latest["threshold"]),
        "call": "up" if latest["p_up"] > latest["threshold"] else "down",
        "baseline_p_up": float(latest["baseline_p_up"]),
        "model": f"{MODEL[0]} ({MODEL[1]})",
        "updated_at": now.isoformat(timespec="seconds"),
        "data_version": data_version,
    }
    (LIVE_DIR / "latest_forecast.json").write_text(json.dumps(info, indent=2))
    return info


def main(argv=None):
    import argparse

    from src import data
    from src.features import make_dataset

    ap = argparse.ArgumentParser(description="Monthly dashboard update.")
    ap.add_argument("--fetch", action="store_true", help="download fresh data first")
    args = ap.parse_args(argv)
    if args.fetch:
        data.fetch_all()
    np.random.seed(config.SEED)
    info = update(make_dataset(data.build_panel()), data.data_version())
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
