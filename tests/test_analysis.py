"""Analysis helper tests (synthetic data)."""

import numpy as np
import pandas as pd

from src.analysis import calibration_table, regime_errors, regimes


def _preds(n=200, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.3, 0.8, n)
    y = (rng.uniform(size=n) < p).astype(float)
    idx = pd.date_range("2005-09-30", periods=n, freq="ME")
    return pd.DataFrame({"p_up": p, "y_up": y, "ret_hat": 0.0,
                         "y_ret": rng.normal(0, 0.05, n)}, index=idx)


def test_calibration_table_bins_cover_all_forecasts():
    t = calibration_table(_preds(), bins=5)
    assert t["n"].sum() == 200 and len(t) == 5
    assert (t["mean_p"].diff().dropna() > 0).all()


def test_calibration_table_constant_probability_is_one_bin():
    p = _preds(); p["p_up"] = 0.56
    assert len(calibration_table(p)) == 1


def test_regimes_and_errors():
    idx = pd.date_range("2004-01-31", periods=60, freq="ME")
    panel = pd.DataFrame({"vix": np.linspace(10, 40, 60), "gold": np.linspace(400, 800, 60),
                          "dxy": np.linspace(90, 80, 60)}, index=idx)
    lab = regimes(panel)
    assert lab["vix"].iloc[0] == "normal VIX" and lab["vix"].iloc[-1] == "high VIX"
    assert lab["gold_trend"].iloc[-1] == "gold up 12m"
    assert lab["gold_trend"].iloc[:12].isna().all()
    preds = _preds(n=30)
    preds.index = idx[-30:]
    err = regime_errors({"m": preds}, lab, pd.Series(0.0, index=preds.index))
    vix = err[err["split"] == "vix"]
    assert vix["n"].sum() == 30
    assert np.allclose(err["rmse_ratio_vs_mean"].dropna(), 1.0)


def test_shap_walk_forward_explains_each_forecast():
    from src.analysis import shap_walk_forward
    from src.models import lgbm
    from src.validate import dev_splits

    rng = np.random.default_rng(0)
    idx = pd.date_range("2000-01-31", periods=90, freq="ME")
    df = pd.DataFrame({"a": rng.normal(size=90), "b": rng.normal(size=90)}, index=idx)
    df["y_ret"] = 0.05 * df["a"] + rng.normal(0, 0.01, 90)
    df["y_up"] = (df["y_ret"] > 0).astype(float)
    splits = dev_splits(len(df), min_train=60, final_test=24, gap=1)
    sv = shap_walk_forward(lambda: lgbm("return", ["a", "b"]), df, splits)
    assert sv.shape == (len(splits), 2)
    assert sv["a"].abs().mean() > sv["b"].abs().mean()
