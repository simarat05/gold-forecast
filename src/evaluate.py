"""Metrics, tests and the results table."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, log_loss, roc_auc_score)


# ----------------------------------------------------------- direction

def wilson_interval(hits: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(0.5 + level / 2)
    p = hits / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def direction_metrics(y_up: pd.Series, p_up: pd.Series,
                      threshold: float = 0.5) -> dict:
    """Classification metrics. AUCs are NaN when p_up is constant."""
    y = y_up.astype(int).to_numpy()
    p = np.clip(p_up.to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    call = (p > threshold).astype(int)
    hits = int((call == y).sum())
    lo, hi = wilson_interval(hits, len(y))
    constant = np.allclose(p, p[0])
    return {
        "n": len(y),
        "accuracy": hits / len(y),
        "acc_ci_low": lo,
        "acc_ci_high": hi,
        "balanced_accuracy": balanced_accuracy_score(y, call),
        "roc_auc": np.nan if constant else roc_auc_score(y, p),
        "pr_auc": np.nan if constant else average_precision_score(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "up_rate": y.mean(),
    }


# -------------------------------------------------------------- return

def diebold_mariano(e_model: np.ndarray, e_bench: np.ndarray, h: int = 1) -> tuple[float, float]:
    """DM test on squared errors with the Harvey et al. (1997) correction.

    Returns (statistic, one-sided p-value) for H1: the model has lower
    expected squared error than the benchmark. Negative statistic favours
    the model.
    """
    d = np.asarray(e_model) ** 2 - np.asarray(e_bench) ** 2
    n = len(d)
    d_bar = d.mean()
    gamma = [np.sum((d[k:] - d_bar) * (d[:n - k] - d_bar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return (np.nan, np.nan)
    dm = d_bar / np.sqrt(var)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return (float(dm), float(stats.t.cdf(dm, df=n - 1)))


def return_metrics(y: pd.Series, ret_hat: pd.Series,
                   bench_mean: pd.Series) -> dict:
    """Error metrics plus out-of-sample R^2 and DM tests.

    ``bench_mean`` is the historical-mean forecast for the same months,
    so oos_r2_vs_mean is the Campbell-Thompson statistic.
    """
    y, f, m = (np.asarray(a, dtype=float) for a in (y, ret_hat, bench_mean))
    e, e0, em = y - f, y, y - m
    dm0, p0 = diebold_mariano(e, e0)
    dmm, pm = diebold_mariano(e, em)
    return {
        "n": len(y),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.mean(np.abs(e))),
        "oos_r2_vs_zero": float(1 - np.sum(e**2) / np.sum(e0**2)),
        "oos_r2_vs_mean": float(1 - np.sum(e**2) / np.sum(em**2)),
        "dm_vs_zero": dm0, "dm_p_vs_zero": p0,
        "dm_vs_mean": dmm, "dm_p_vs_mean": pm,
    }
