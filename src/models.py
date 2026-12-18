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
                     target: str = "y_ret", refit_every: int = 1) -> pd.DataFrame:
    """Fit a fresh model and forecast the single test row of each split.

    With ``refit_every`` > 1 the model is refitted only on every k-th
    split and reused in between; a reused model has seen strictly older
    data, so this cannot leak. Training rows without a target are
    dropped. Returns one row per forecast with the forecast, the realised
    return and direction, and the training size of the model used.
    """
    out, model, n_train = [], None, 0
    for k, s in enumerate(splits):
        if model is None or k % refit_every == 0:
            train = data.iloc[s.train]
            train = train[train[target].notna()]
            model = make_model().fit(train, train[target])
            n_train = len(train)
        test = data.iloc[[s.test]]
        pred = model.predict(test)
        pred["y_ret"] = test["y_ret"].values
        pred["y_up"] = test["y_up"].values
        pred["n_train"] = n_train
        out.append(pred)
    return pd.concat(out)


# ------------------------------------------------------- tuned models

THRESHOLD_GRID = np.round(np.linspace(0.30, 0.70, 41), 3)


def choose_threshold(y_up: np.ndarray, p: np.ndarray) -> float:
    """Threshold with the best balanced accuracy on validation forecasts.

    Ties go to the threshold closest to 0.5. If validation holds only one
    class, 0.5 is returned.
    """
    from sklearn.metrics import balanced_accuracy_score

    if len(np.unique(y_up)) < 2:
        return 0.5
    scores = np.array([balanced_accuracy_score(y_up, (p > t).astype(int))
                       for t in THRESHOLD_GRID])
    best = np.flatnonzero(np.isclose(scores, scores.max()))
    return float(THRESHOLD_GRID[best[np.argmin(np.abs(THRESHOLD_GRID[best] - 0.5))]])


class PlattCalibrator:
    """Logistic regression on the logit of raw probabilities."""

    def fit(self, p, y):
        from sklearn.linear_model import LogisticRegression

        self.lr_ = LogisticRegression(alpha=1.0).fit(self._logit(p), y)
        return self

    def transform(self, p):
        return self.lr_.predict_proba(self._logit(p))[:, 1]

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).reshape(-1, 1)


class Tuned:
    """A model whose hyperparameters are chosen inside the training window.

    kind: "direction" (classifier on y > 0, outputs p_up) or "return"
    (regressor on y, outputs ret_hat). ``build(**params)`` returns an
    unfitted sklearn-style estimator. All preprocessing must be inside the
    estimator so it is refitted on each inner and outer training set.
    """

    def __init__(self, name, kind, build, grid, features, calibrate=False,
                 n_blocks=3, block=12):
        self.name, self.kind, self.build = name, kind, build
        self.grid, self.features, self.calibrate = list(grid), list(features), calibrate
        self.n_blocks, self.block = n_blocks, block

    def _target(self, y):
        return (y > 0).astype(int) if self.kind == "direction" else y

    def _raw(self, model, X):
        Xf = X[self.features]
        if self.kind == "direction":
            return model.predict_proba(Xf)[:, 1]
        return model.predict(Xf)

    def _loss(self, y, f):
        if self.kind == "direction":
            from sklearn.metrics import log_loss
            return log_loss((y > 0).astype(int), np.clip(f, 1e-6, 1 - 1e-6), labels=[0, 1])
        return float(np.mean((y - f) ** 2))

    def fit(self, X, y):
        from src.validate import block_inner_splits

        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        splits = block_inner_splits(len(X), self.n_blocks, self.block)
        y_val = np.concatenate([y.iloc[va].to_numpy() for _, va in splits])
        best = None
        for params in self.grid:
            f = np.concatenate([
                self._raw(self.build(**params).fit(X.iloc[tr][self.features],
                                                   self._target(y.iloc[tr])), X.iloc[va])
                for tr, va in splits])
            loss = self._loss(y_val, f)
            if best is None or loss < best[0]:
                best = (loss, params, f)
        _, self.params_, f_val = best

        if self.kind == "direction":
            up = (y_val > 0).astype(int)
            self.calibrator_ = None
            if self.calibrate and len(np.unique(up)) == 2:
                self.calibrator_ = PlattCalibrator().fit(f_val, up)
                f_val = self.calibrator_.transform(f_val)
            self.threshold_ = choose_threshold(up, f_val)

        self.model_ = self.build(**self.params_).fit(X[self.features], self._target(y))
        return self

    def predict(self, X):
        f = self._raw(self.model_, X)
        out = pd.DataFrame(index=X.index)
        if self.kind == "direction":
            out["p_raw"] = f
            out["p_up"] = self.calibrator_.transform(f) if self.calibrator_ else f
            out["ret_hat"] = np.nan
            out["threshold"] = self.threshold_
        else:
            out["ret_hat"] = f
            out["p_up"] = np.nan
        out["params"] = str(self.params_)
        return out


# ---------------------------------------------------- model builders

def _linear(est):
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def logit(features, block=12):
    from sklearn.linear_model import LogisticRegression

    # alpha = 1 / C (inverse of the old C). Larger alpha = stronger penalty.
    return Tuned("logit", "direction",
                 lambda alpha: _linear(LogisticRegression(alpha=alpha, max_iter=2000)),
                 [{"alpha": a} for a in (1000, 100, 10, 1)], features, block=block)


def ridge(features, block=12):
    from sklearn.linear_model import Ridge

    return Tuned("ridge", "return", lambda alpha: _linear(Ridge(alpha=alpha)),
                 [{"alpha": a} for a in (1, 10, 100, 1000, 10000)], features, block=block)


def lasso(features, block=12):
    from sklearn.linear_model import Lasso

    return Tuned("lasso", "return",
                 lambda alpha: _linear(Lasso(alpha=alpha, max_iter=10000)),
                 [{"alpha": a} for a in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)], features,
                 block=block)


def elastic_net(features, block=12):
    from sklearn.linear_model import ElasticNet

    return Tuned("enet", "return",
                 lambda alpha, l1_ratio: _linear(
                     ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000)),
                 [{"alpha": a, "l1_ratio": r}
                  for a in (1e-4, 1e-3, 1e-2) for r in (0.2, 0.5, 0.8)], features,
                 block=block)


BOOST_GRID = [{"max_depth": d, "n_estimators": n} for d in (1, 2) for n in (50, 200)]


def _lgbm(kind, max_depth, n_estimators):
    import lightgbm as lgb

    from src.config import SEED

    cls = lgb.LGBMClassifier if kind == "direction" else lgb.LGBMRegressor
    return cls(n_estimators=n_estimators, learning_rate=0.05, max_depth=max_depth,
               num_leaves=2 ** max_depth, min_child_samples=20, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
               random_state=SEED, n_jobs=1, deterministic=True, verbose=-1)


def _xgb(kind, max_depth, n_estimators):
    import xgboost as xgb

    from src.config import SEED

    cls = xgb.XGBClassifier if kind == "direction" else xgb.XGBRegressor
    return cls(n_estimators=n_estimators, learning_rate=0.05, max_depth=max_depth,
               min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
               reg_lambda=1.0, random_state=SEED, n_jobs=1, tree_method="hist")


def lgbm(kind, features, calibrate=False, block=12):
    name = "lgbm" + ("_cal" if calibrate else "")
    return Tuned(name, kind, lambda **p: _lgbm(kind, **p), BOOST_GRID, features,
                 calibrate=calibrate, block=block)


def xgboost(kind, features, calibrate=False, block=12):
    name = "xgb" + ("_cal" if calibrate else "")
    return Tuned(name, kind, lambda **p: _xgb(kind, **p), BOOST_GRID, features,
                 calibrate=calibrate, block=block)
