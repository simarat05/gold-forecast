"""Baseline and runner tests (synthetic data)."""

import numpy as np
import pandas as pd

from src.models import (HistoricalMean, LaggedOLS, MajorityDirection,
                        ZeroReturn, run_walk_forward)
from src.validate import dev_splits


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    x = rng.normal(size=n)
    y = 0.5 * x + rng.normal(scale=0.1, size=n)
    df = pd.DataFrame({"x": x, "y_ret": y}, index=idx)
    df["y_up"] = (df["y_ret"] > 0).astype(float)
    return df


def test_baselines_use_training_rows_only():
    df = _data()
    splits = dev_splits(len(df), min_train=36, final_test=12, gap=1)
    preds = run_walk_forward(HistoricalMean, df, splits)
    for s, (_, row) in zip(splits, preds.iterrows()):
        assert np.isclose(row["ret_hat"], df["y_ret"].iloc[s.train].mean())


def test_majority_probability_is_training_up_rate():
    df = _data()
    m = MajorityDirection().fit(df.iloc[:50], df["y_ret"].iloc[:50])
    assert m.p_ == (df["y_ret"].iloc[:50] > 0).mean()


def test_zero_return_is_zero():
    df = _data()
    assert (ZeroReturn().fit(df, df["y_ret"]).predict(df)["ret_hat"] == 0).all()


def test_ols_recovers_a_real_signal_out_of_sample():
    df = _data()
    splits = dev_splits(len(df), min_train=36, final_test=12, gap=1)
    preds = run_walk_forward(lambda: LaggedOLS(["x"]), df, splits)
    assert np.corrcoef(preds["ret_hat"], preds["y_ret"])[0, 1] > 0.9
    assert ((preds["p_up"] > 0.5) == (preds["y_up"] == 1)).mean() > 0.8


def test_ols_imputer_is_fitted_inside_training_window():
    df = _data()
    df.loc[df.index[:10], "x"] = np.nan
    df.loc[df.index[-1], "x"] = 1e6  # extreme future value
    m = LaggedOLS(["x"]).fit(df.iloc[:60], df["y_ret"].iloc[:60])
    fill = m.model_.named_steps["simpleimputer"].statistics_[0]
    assert np.isclose(fill, df["x"].iloc[:60].median())
