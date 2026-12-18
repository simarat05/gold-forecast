"""Month-end alignment and release-lag tests (synthetic data, no downloads)."""

import numpy as np
import pandas as pd

from src.data import released, to_month_end


def _daily(start="2020-01-01", end="2020-04-15"):
    idx = pd.bdate_range(start, end)
    return pd.Series(np.arange(len(idx), dtype=float), index=idx)


def test_month_end_takes_last_trading_day_value():
    s = _daily()
    m = to_month_end(s, as_of="2020-04-15")
    # 31 Jan 2020 was a Friday: its value must be the January value.
    assert m.loc["2020-01-31"] == s.loc["2020-01-31"]
    # 29 Feb 2020 was a Saturday: use Friday 28 Feb.
    assert m.loc["2020-02-29"] == s.loc["2020-02-28"]


def test_month_end_index_is_calendar_month_end():
    m = to_month_end(_daily(), as_of="2020-04-15")
    assert (m.index == m.index.to_period("M").to_timestamp("M")).all()


def test_incomplete_current_month_is_dropped():
    m = to_month_end(_daily(), as_of="2020-04-15")
    assert m.index[-1] == pd.Timestamp("2020-03-31")


def test_missing_values_fall_back_to_last_valid_day():
    s = _daily()
    s.loc["2020-03-31"] = np.nan  # e.g. a FRED holiday marked "."
    m = to_month_end(s, as_of="2020-04-15")
    assert m.loc["2020-03-31"] == s.loc["2020-03-30"]


def test_release_lag_moves_value_to_later_month_end():
    cpi = pd.Series([1.0, 2.0, 3.0],
                    index=pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]))
    avail = released(cpi, 1)
    # January CPI is first usable at the end of February.
    assert avail.loc["2020-02-29"] == 1.0
    assert avail.loc["2020-04-30"] == 3.0
    assert pd.Timestamp("2020-01-31") not in avail.index


def test_week_end_drops_current_week_and_uses_friday():
    from src.data import to_week_end

    s = _daily("2026-11-30", "2026-12-18")
    w = to_week_end(s, as_of="2026-12-18")          # a Friday: week not closed
    assert w.index[-1] == pd.Timestamp("2026-12-11")
    assert (w.index.weekday == 4).all()
    w2 = to_week_end(s, as_of="2026-12-19")         # Saturday: week closed
    assert w2.index[-1] == pd.Timestamp("2026-12-18")
