"""Calibration, regime error analysis and SHAP explanations.

All of this runs on development forecasts only. Regime labels are used
to split errors after the fact; they are never model inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ----------------------------------------------------------- calibration


def calibration_table(preds: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """Mean forecast probability against the observed up-rate, by bin.

    Bins are quantiles of the forecast probability so each holds roughly
    the same number of months. Includes a Wilson interval on each rate.
    """
    from src.evaluate import wilson_interval

    p, y = preds["p_up"].astype(float), preds["y_up"].astype(int)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant probability: one bin
        groups = pd.Series(0, index=p.index)
    else:
        groups = pd.cut(p, edges, include_lowest=True, labels=False)
    rows = []
    for g, idx in p.groupby(groups).groups.items():
        hits, n = int(y.loc[idx].sum()), len(idx)
        lo, hi = wilson_interval(hits, n)
        rows.append({"bin": int(g), "n": n, "mean_p": p.loc[idx].mean(),
                     "up_rate": hits / n, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def plot_calibration(preds_by_model: dict[str, pd.DataFrame], path, bins: int = 5):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--", label="perfect")
    for name, preds in preds_by_model.items():
        t = calibration_table(preds, bins)
        ax.errorbar(t["mean_p"], t["up_rate"],
                    yerr=[t["up_rate"] - t["ci_low"], t["ci_high"] - t["up_rate"]],
                    marker="o", capsize=3, lw=1, label=name)
    ax.set_xlim(0.2, 0.9); ax.set_ylim(0.2, 0.9)
    ax.set_xlabel("forecast probability of an up month")
    ax.set_ylabel("observed share of up months")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=120)
    return fig


# --------------------------------------------------------------- regimes

PERIODS = [
    ("2005-09", "2007-07", "pre-crisis"),
    ("2007-08", "2009-06", "financial crisis"),
    ("2009-07", "2012-12", "QE and gold peak"),
    ("2013-01", "2015-12", "taper and gold bear"),
    ("2016-01", "2019-12", "late cycle"),
    ("2020-01", "2021-12", "COVID"),
    ("2022-01", "2023-12", "rate hikes"),
    ("2024-01", "2026-12", "2024 onward"),
]


def regimes(panel: pd.DataFrame) -> pd.DataFrame:
    """Regime labels for each forecast month-end t.

    - vix: "high VIX" if VIX at t is above 25, else "normal VIX".
    - gold_trend: sign of gold's trailing 12-month return at t.
    - dollar_trend: sign of the dollar index's trailing 12-month change.
    - period: named calendar period.
    """
    out = pd.DataFrame(index=panel.index)
    out["vix"] = np.where(panel["vix"] > 25, "high VIX", "normal VIX")
    g12 = np.log(panel["gold"]).diff(12)
    out["gold_trend"] = np.where(g12 > 0, "gold up 12m", "gold down 12m")
    out["gold_trend"] = out["gold_trend"].where(g12.notna())
    d12 = np.log(panel["dxy"]).diff(12)
    out["dollar_trend"] = np.where(d12 > 0, "dollar up 12m", "dollar down 12m")
    out["period"] = pd.Series(pd.NA, index=out.index, dtype="object")
    for start, end, name in PERIODS:
        out.loc[start:end, "period"] = name
    return out


def regime_errors(preds_by_model: dict[str, pd.DataFrame], labels: pd.DataFrame,
                  bench_mean: pd.Series) -> pd.DataFrame:
    """Direction accuracy and RMSE ratio to the historical mean, by regime."""
    rows = []
    for name, preds in preds_by_model.items():
        lab = labels.reindex(preds.index)
        for col in labels.columns:
            for regime, idx in preds.groupby(lab[col]).groups.items():
                p = preds.loc[idx]
                row = {"model": name, "split": col, "regime": regime, "n": len(p),
                       "up_rate": p["y_up"].mean()}
                if p["p_up"].notna().all():
                    thr = p["threshold"] if "threshold" in p else 0.5
                    row["accuracy"] = ((p["p_up"] > thr).astype(int) == p["y_up"]).mean()
                if p["ret_hat"].notna().all():
                    e = p["y_ret"] - p["ret_hat"]
                    em = p["y_ret"] - bench_mean.loc[idx]
                    row["rmse"] = float(np.sqrt(np.mean(e**2)))
                    row["rmse_ratio_vs_mean"] = float(np.sqrt(np.mean(e**2) / np.mean(em**2)))
                rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ SHAP

def shap_walk_forward(make_model, data: pd.DataFrame, splits) -> pd.DataFrame:
    """SHAP values for every walk-forward forecast of a tuned tree model.

    Each forecast is explained by the model that made it (fitted on its
    own training window), so the explanations are out-of-sample.
    Values are on the model's raw output scale (log-odds for classifiers).
    """
    import shap

    out = []
    for s in splits:
        train = data.iloc[s.train]
        train = train[train["y_ret"].notna()]
        test = data.iloc[[s.test]]
        model = make_model().fit(train, train["y_ret"])
        explainer = shap.TreeExplainer(model.model_)
        vals = explainer.shap_values(test[model.features])
        vals = np.asarray(vals[1] if isinstance(vals, list) else vals).reshape(1, -1)
        out.append(pd.DataFrame(vals, index=test.index, columns=model.features))
    return pd.concat(out)
