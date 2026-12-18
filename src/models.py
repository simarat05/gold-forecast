"""Models and the walk-forward runner.

Every model exposes fit(X, y_ret) and predict(X) -> DataFrame with
columns ``ret_hat`` (forecast log return) and ``p_up`` (probability of
an up month). All preprocessing lives inside the model and is fitted on
the training rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from src.validate import Split


# ----------------------------------------------------------- baselines

class MajorityDirection:
    """Always calls the direction seen most often in training.

    p_up is the training up-rate (the unconditional frequency), so it is
    also the natural calibrated do-nothing probability.
    """

    name = "majority"
    features: list[str] = []

    def fit(self, X, y):
        self.p_ = float((y > 0).mean())
        return self

    def predict(self, X):
        n = len(X)
        return pd.DataFrame({"ret_hat": np.nan, "p_up": self.p_}, index=X.index[:n])


class ZeroReturn:
    """No-change forecast: next month's log return is zero."""

    name = "zero"
    features: list[str] = []

    def fit(self, X, y):
        return self

    def predict(self, X):
        return pd.DataFrame({"ret_hat": 0.0, "p_up": np.nan}, index=X.index)


class HistoricalMean:
    """Forecast is the mean training return; p_up is the training up-rate."""

    name = "hist_mean"
    features: list[str] = []

    def fit(self, X, y):
        self.mu_ = float(y.mean())
        self.p_ = float((y > 0).mean())
        return self

    def predict(self, X):
        return pd.DataFrame({"ret_hat": self.mu_, "p_up": self.p_}, index=X.index)


class LaggedOLS:
    """OLS of next-month return on month-end features, refit every month.

    p_up = P(return > 0) under a normal error with the training residual
    standard deviation.
    """

    name = "ols"

    def __init__(self, features):
        self.features = list(features)

    def fit(self, X, y):
        self.model_ = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
        self.model_.fit(X[self.features], y)
        resid = y - self.model_.predict(X[self.features])
        self.sigma_ = float(np.std(resid, ddof=len(self.features) + 1))
        return self

    def predict(self, X):
        r = self.model_.predict(X[self.features])
        return pd.DataFrame({"ret_hat": r, "p_up": norm.cdf(r / self.sigma_)},
                            index=X.index)


# -------------------------------------------------------------- runner

def run_walk_forward(make_model, data: pd.DataFrame, splits: list[Split],
                     target: str = "y_ret") -> pd.DataFrame:
    """Fit a fresh model at every split and forecast the single test row.

    Training rows without a target are dropped. Returns one row per
    forecast with the forecast, the realised return and direction.
    """
    out = []
    for s in splits:
        train = data.iloc[s.train]
        train = train[train[target].notna()]
        test = data.iloc[[s.test]]
        model = make_model().fit(train, train[target])
        pred = model.predict(test)
        pred["y_ret"] = test["y_ret"].values
        pred["y_up"] = test["y_up"].values
        pred["n_train"] = len(train)
        out.append(pred)
    return pd.concat(out)
