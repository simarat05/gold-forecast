"""Leakage test: no feature may use information from after its date.

For a prediction date T, every raw observation that was not yet known at
the close of T is replaced with noise. Daily data dated after T is not
known; a CPI or GPR value describing month m is not known until the end
of month m + release lag. The full pipeline (raw -> panel -> features) is
then rerun, and every feature row dated T or earlier must be unchanged.
"""

import numpy as np
import pandas as pd
import pytest

from src.data import assemble_panel
from src.features import ALL_FEATURES, make_features

AS_OF = pd.Timestamp("2005-06-15")
DAILY = ("gold", "us10y", "vix", "spx", "dxy")
MONTHLY = ("cpi", "gpr")
# Real-world release timing, fixed here on purpose and independent of the
# config: a value for month m is public by the end of month m + 1.
TRUE_RELEASE_LAG = {"cpi": 1, "gpr": 1}


def _raw(seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("1998-06-01", AS_OF)
    months = pd.date_range("1998-06-01", AS_OF, freq="MS")
    raw = {}
    for name in DAILY:
        raw[name] = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))) * 100,
                              index=days)
    for name in MONTHLY:
        raw[name] = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, len(months)))) * 100,
                              index=months)
    return raw


def _known_at(name, index, t):
    """Boolean mask: which raw observations were known at month-end t."""
    if name in MONTHLY:
        avail = (index.to_period("M") + TRUE_RELEASE_LAG[name]).to_timestamp("M")
        return avail <= t
    return index <= t


def _scramble_after(raw, t, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    for name, s in raw.items():
        s = s.copy()
        unknown = ~_known_at(name, s.index, t)
        s[unknown] = rng.uniform(1, 1000, unknown.sum())
        out[name] = s
    return out


def _features(raw):
    return make_features(assemble_panel(raw, as_of=AS_OF))


PREDICTION_DATES = pd.to_datetime(["2000-01-31", "2001-09-30", "2003-02-28", "2005-04-30"])


@pytest.mark.parametrize("t", PREDICTION_DATES)
def test_features_do_not_use_future_information(t):
    raw = _raw()
    base = _features(raw)
    scrambled = _features(_scramble_after(raw, t))
    pd.testing.assert_frame_equal(base.loc[:t], scrambled.loc[:t])
    # Sanity: the scrambling did change something after t.
    assert not base.loc[t:].iloc[1:].equals(scrambled.loc[t:].iloc[1:])


def test_every_feature_is_checked():
    assert set(_features(_raw()).columns) == set(ALL_FEATURES)


def test_leak_detector_catches_a_leaky_feature():
    """The check must fail for a feature that peeks one month ahead."""
    raw = _raw()
    t = PREDICTION_DATES[1]

    def leaky(r):
        f = _features(r)
        f["gold_ret1"] = f["gold_ret1"].shift(-1)
        return f

    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(leaky(raw).loc[:t],
                                      leaky(_scramble_after(raw, t)).loc[:t])


@pytest.mark.parametrize("name", MONTHLY)
def test_missing_release_lag_would_be_caught(name, monkeypatch):
    """With the pipeline's release lag set to zero, the check must fail."""
    from src import config

    monkeypatch.setitem(config.RELEASE_LAG_MONTHS, name, 0)
    raw = _raw()
    t = PREDICTION_DATES[2]
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(_features(raw).loc[:t],
                                      _features(_scramble_after(raw, t)).loc[:t])


# ---------------------------------------------------------------- weekly

WEEKLY_DATES = pd.to_datetime(["2001-03-02", "2002-11-29", "2004-06-04", "2005-05-27"])


def _weekly_features(raw):
    from src.data import assemble_weekly_panel
    from src.features import make_weekly_features

    return make_weekly_features(assemble_weekly_panel(raw, as_of=AS_OF))


@pytest.mark.parametrize("t", WEEKLY_DATES)
def test_weekly_features_do_not_use_future_information(t):
    raw = _raw()
    base = _weekly_features(raw)
    scrambled = _weekly_features(_scramble_after(raw, t))
    pd.testing.assert_frame_equal(base.loc[:t], scrambled.loc[:t])
    assert not base.loc[t:].iloc[1:].equals(scrambled.loc[t:].iloc[1:])


@pytest.mark.parametrize("name", MONTHLY)
def test_weekly_missing_release_lag_would_be_caught(name, monkeypatch):
    from src import config

    monkeypatch.setitem(config.RELEASE_LAG_MONTHS, name, 0)
    raw = _raw()
    t = WEEKLY_DATES[2]
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(_weekly_features(raw).loc[:t],
                                      _weekly_features(_scramble_after(raw, t)).loc[:t])
