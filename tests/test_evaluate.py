"""Metric tests against known values."""

import numpy as np
import pandas as pd

from src.evaluate import (diebold_mariano, direction_metrics, return_metrics,
                          wilson_interval)


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(54, 100)
    assert np.isclose(lo, 0.4423, atol=1e-3)
    assert np.isclose(hi, 0.6347, atol=1e-3)


def test_direction_metrics_constant_probability():
    y = pd.Series([1, 0, 1, 1])
    m = direction_metrics(y, pd.Series([0.6] * 4))
    assert m["accuracy"] == 0.75
    assert m["balanced_accuracy"] == 0.5
    assert np.isnan(m["roc_auc"])


def test_dm_identical_forecasts_give_nan_and_better_model_is_negative():
    rng = np.random.default_rng(0)
    e = rng.normal(size=200)
    assert np.isnan(diebold_mariano(e, e)[0])
    stat, p = diebold_mariano(0.5 * e, e)
    assert stat < 0 and p < 0.01


def test_oos_r2_is_zero_for_the_benchmark_itself():
    rng = np.random.default_rng(1)
    y = pd.Series(rng.normal(size=50))
    m = pd.Series(np.full(50, 0.1))
    r = return_metrics(y, m, m)
    assert np.isclose(r["oos_r2_vs_mean"], 0.0)


def test_score_adds_dm_tests_against_majority():
    from src.evaluate import score

    rng = np.random.default_rng(2)
    y = (rng.uniform(size=300) < 0.55).astype(float)
    good = np.where(y == 1, 0.7, 0.3)  # informative forecast
    preds = pd.DataFrame({"y_up": y, "p_up": good, "ret_hat": np.nan, "y_ret": 0.0})
    row = score(preds, pd.Series(np.zeros(300)), pd.Series(np.full(300, 0.55)))
    assert row["dir_dm_p_logloss_vs_majority"] < 0.01
    assert row["dir_dm_p_hits_vs_majority"] < 0.01
