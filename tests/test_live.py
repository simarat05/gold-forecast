"""Live update tests (synthetic data, temporary report folder)."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import config, live
from src.models import MajorityDirection, run_walk_forward
from src.validate import walk_forward


def _dataset(n=90, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    from src.features import ALL_FEATURES

    df = pd.DataFrame(rng.normal(size=(n, len(ALL_FEATURES))), index=idx, columns=ALL_FEATURES)
    df["y_ret"] = rng.normal(0.005, 0.04, n)
    df["y_up"] = (df["y_ret"] > 0).astype(float)
    df.iloc[-1, df.columns.get_loc("y_ret")] = np.nan   # live row
    df.iloc[-1, df.columns.get_loc("y_up")] = np.nan
    return df


def _setup(tmp_path, monkeypatch, ds, final_end):
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    monkeypatch.setattr(live, "LIVE_DIR", tmp_path / "live")
    (tmp_path / "predictions").mkdir()
    (tmp_path / "FINAL_TEST_DONE.json").write_text(json.dumps({"last_forecast": final_end}))
    rows = ds.loc[:final_end].iloc[-24:]
    for stage in ("dev", "final"):
        for name in ("logit_macro_mom", "majority_none"):
            pd.DataFrame({"p_up": 0.55, "y_ret": rows["y_ret"], "y_up": rows["y_up"]},
                         index=rows.index).to_csv(tmp_path / "predictions" / f"{stage}_{name}.csv")


def test_forecast_row_matches_walk_forward():
    ds = _dataset()
    i = len(ds) - 2
    split = walk_forward(len(ds), i, i, gap=config.GAP_MONTHS)
    a = run_walk_forward(MajorityDirection, ds, split)["p_up"].iloc[0]
    b = live.forecast_row(ds, i, MajorityDirection)["p_up"].iloc[0]
    assert a == b


def test_update_logs_each_month_once_and_fills_outcomes(tmp_path, monkeypatch):
    ds = _dataset()
    final_end = str(ds.index[-4].date())
    _setup(tmp_path, monkeypatch, ds, final_end)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

    # First update: three month-ends after the final test get logged.
    live.update(ds.iloc[:-1].assign(**{"y_ret": ds["y_ret"].iloc[:-1]}), "v1", now=t0)
    calls = pd.read_csv(tmp_path / "live" / "live_calls.csv", index_col=0, parse_dates=True)
    assert list(calls.index) == list(ds.index[-3:-1])

    # Next month: one new row; earlier calls keep their original timestamp.
    info = live.update(ds, "v2", now=datetime(2026, 2, 1, tzinfo=timezone.utc))
    calls = pd.read_csv(tmp_path / "live" / "live_calls.csv", index_col=0, parse_dates=True)
    assert list(calls.index) == list(ds.index[-3:])
    assert calls["made_at"].iloc[0].startswith("2026-01-01")
    assert calls["y_up"].iloc[:-1].notna().all() and np.isnan(calls["y_up"].iloc[-1])
    assert info["forecast_made_at_month_end"] == str(ds.index[-1].date())

    rec = pd.read_csv(tmp_path / "live" / "track_record.csv", index_col=0)
    assert set(rec["source"]) == {"development", "final test", "live"}
