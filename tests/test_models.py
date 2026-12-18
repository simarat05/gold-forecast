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


def test_choose_threshold_prefers_half_on_ties_and_finds_shift():
    from src.models import choose_threshold

    y = np.array([0, 0, 1, 1])
    assert choose_threshold(y, np.array([0.1, 0.2, 0.8, 0.9])) == 0.5
    # All probabilities sit above 0.5: the best threshold separates them.
    t = choose_threshold(y, np.array([0.55, 0.56, 0.60, 0.61]))
    assert 0.56 <= t < 0.60


def test_tuned_model_picks_params_and_recovers_signal():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from src.models import Tuned

    df = _data(n=150)
    splits = dev_splits(len(df), min_train=60, final_test=12, gap=1)
    factory = lambda: Tuned("ridge", "return",
                            lambda alpha: make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
                            [{"alpha": a} for a in (0.1, 1e6)], ["x"])
    preds = run_walk_forward(factory, df, splits)
    assert (preds["params"] == "{'alpha': 0.1}").all()
    assert np.corrcoef(preds["ret_hat"], preds["y_ret"])[0, 1] > 0.9


def test_tuned_direction_outputs_probability_and_threshold():
    from sklearn.linear_model import LogisticRegression

    from src.models import Tuned

    df = _data(n=150)
    m = Tuned("logit", "direction", lambda alpha: LogisticRegression(alpha=alpha),
              [{"alpha": 1.0}], ["x"], calibrate=True).fit(df.iloc[:100], df["y_ret"].iloc[:100])
    out = m.predict(df.iloc[100:])
    assert out["p_up"].between(0, 1).all()
    assert out["threshold"].between(0.3, 0.7).all()
    assert ((out["p_up"] > out["threshold"]) == (df["y_up"].iloc[100:] == 1)).mean() > 0.8


def test_refit_every_reuses_older_models_only():
    df = _data(n=120)
    splits = dev_splits(len(df), min_train=36, final_test=12, gap=1)
    preds = run_walk_forward(HistoricalMean, df, splits, refit_every=4)
    n = preds["n_train"].to_numpy()
    # Training size steps up every 4 forecasts and never exceeds what the
    # forecast row itself would be allowed to use.
    assert (n[::4][1:] - n[::4][:-1] == 4).all()
    allowed = np.array([len(s.train) for s in splits])
    assert (n <= allowed).all()


def test_tuned_lgbm_is_reproducible():
    from src.models import lgbm

    df = _data(n=100)
    a = lgbm("direction", ["x"]).fit(df, df["y_ret"]).predict(df.iloc[-5:])
    b = lgbm("direction", ["x"]).fit(df, df["y_ret"]).predict(df.iloc[-5:])
    pd.testing.assert_frame_equal(a, b)
