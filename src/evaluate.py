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
                      threshold=0.5) -> dict:
    """Classification metrics. AUCs are NaN when p_up is constant.

    ``threshold`` is a number or one value per forecast (each chosen on
    validation data inside that forecast's training window).
    """
    y = y_up.astype(int).to_numpy()
    p = np.clip(p_up.to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    call = (p > np.asarray(threshold, dtype=float)).astype(int)
    hits = int((call == y).sum())
    lo, hi = wilson_interval(hits, len(y))
    constant = np.allclose(p, p[0]) or len(np.unique(y)) < 2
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


# ------------------------------------------------------- results table

def score(preds: pd.DataFrame, bench_mean: pd.Series) -> dict:
    """Direction and return metrics for one model's forecasts."""
    row = {}
    if preds["p_up"].notna().all():
        thr = preds["threshold"] if "threshold" in preds else 0.5
        row.update({f"dir_{k}": v for k, v in
                    direction_metrics(preds["y_up"], preds["p_up"], thr).items()})
    if preds["ret_hat"].notna().all():
        row.update({f"ret_{k}": v for k, v in
                    return_metrics(preds["y_ret"], preds["ret_hat"], bench_mean).items()})
    return row


def model_specs():
    """(label, target, feature set, factory). Baselines first.

    target: "both", "direction" or "return".
    """
    from src import models as m
    from src.features import FEATURE_SETS

    specs = [
        ("majority", "direction", "none", m.MajorityDirection),
        ("zero", "return", "none", m.ZeroReturn),
        ("hist_mean", "both", "none", m.HistoricalMean),
    ]
    for fs in ("macro", "macro_mom"):
        f = FEATURE_SETS[fs]
        specs.append(("ols", "both", fs, lambda f=f: m.LaggedOLS(f)))
    for fs in ("macro", "macro_mom"):
        f = FEATURE_SETS[fs]
        specs += [
            ("logit", "direction", fs, lambda f=f: m.logit(f)),
            ("ridge", "return", fs, lambda f=f: m.ridge(f)),
            ("lasso", "return", fs, lambda f=f: m.lasso(f)),
            ("enet", "return", fs, lambda f=f: m.elastic_net(f)),
            ("lgbm_clf", "direction", fs, lambda f=f: m.lgbm("direction", f)),
            ("lgbm_clf_cal", "direction", fs, lambda f=f: m.lgbm("direction", f, True)),
            ("xgb_clf", "direction", fs, lambda f=f: m.xgboost("direction", f)),
            ("xgb_clf_cal", "direction", fs, lambda f=f: m.xgboost("direction", f, True)),
            ("lgbm_reg", "return", fs, lambda f=f: m.lgbm("return", f)),
            ("xgb_reg", "return", fs, lambda f=f: m.xgboost("return", f)),
        ]
    return specs


def _git_commit() -> str:
    import subprocess

    from src import config
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True,
                              cwd=config.ROOT).stdout.strip()
    except OSError:
        return ""


def run_development(dataset: pd.DataFrame, data_version: str,
                    specs=None, n_jobs: int = 1) -> pd.DataFrame:
    """Score every model on the development walk-forward and log the run."""
    import json
    from datetime import datetime, timezone

    from joblib import Parallel, delayed

    from src import config
    from src.models import HistoricalMean, run_walk_forward
    from src.validate import dev_splits

    np.random.seed(config.SEED)
    commit = _git_commit()  # recorded at the start, before any later commit
    labelled = dataset[dataset["y_ret"].notna()]
    splits = dev_splits(len(labelled), min_train=config.MIN_TRAIN_MONTHS,
                        final_test=config.FINAL_TEST_MONTHS, gap=config.GAP_MONTHS)
    if not splits:
        raise ValueError("Not enough labelled months for any development forecast")
    bench = run_walk_forward(HistoricalMean, labelled, splits)["ret_hat"]

    specs = specs if specs is not None else model_specs()
    all_preds = Parallel(n_jobs=n_jobs)(
        delayed(run_walk_forward)(factory, labelled, splits) for *_, factory in specs)

    pred_dir = config.REPORTS / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows, log = [], []
    for (label, target, fset, _), preds in zip(specs, all_preds):
        preds.to_csv(pred_dir / f"dev_{label}_{fset}.csv", index_label="month_end")
        row = {"model": label, "target": target, "features": fset, **score(preds, bench)}
        rows.append(row)
        log.append({
            "timestamp": stamp, "stage": "development", "model": label,
            "target": target, "features": fset, "seed": config.SEED,
            "data_version": data_version, "git_commit": commit,
            "first_forecast": preds.index[0].date().isoformat(),
            "last_forecast": preds.index[-1].date().isoformat(),
            "min_train": config.MIN_TRAIN_MONTHS, "gap": config.GAP_MONTHS,
            "metrics": json.dumps({k: v for k, v in row.items()
                                   if k not in ("model", "target", "features")},
                                  default=float),
        })

    log_path = config.REPORTS / "experiments.csv"
    if log_path.exists():
        old = pd.read_csv(log_path)
        pd.concat([old, pd.DataFrame(log)]).to_csv(log_path, index=False)
    else:
        pd.DataFrame(log).to_csv(log_path, index=False)
    return pd.DataFrame(rows)


SUMMARY_COLUMNS = {
    "model": "Model", "target": "Target", "features": "Features", "dir_n": "N",
    "dir_accuracy": "Accuracy", "dir_acc_ci_low": "Acc 95% low",
    "dir_acc_ci_high": "Acc 95% high", "dir_balanced_accuracy": "Bal. acc",
    "dir_roc_auc": "ROC-AUC", "dir_log_loss": "Log-loss", "dir_brier": "Brier",
    "ret_rmse": "RMSE", "ret_mae": "MAE", "ret_oos_r2_vs_zero": "OOS R2 vs zero",
    "ret_oos_r2_vs_mean": "OOS R2 vs mean", "ret_dm_p_vs_mean": "DM p vs mean",
}


def to_markdown(table: pd.DataFrame) -> str:
    """Compact markdown version of the results table (no extra deps)."""
    cols = [c for c in SUMMARY_COLUMNS if c in table.columns]
    head = [SUMMARY_COLUMNS[c] for c in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in table[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, str):
                cells.append(v)
            elif pd.isna(v):
                cells.append("")
            elif c == "dir_n":
                cells.append(str(int(v)))
            else:
                cells.append(f"{v:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    import argparse

    from src import config, data
    from src.features import make_dataset

    ap = argparse.ArgumentParser(description="Rebuild the results table.")
    ap.add_argument("--fetch", action="store_true", help="download all raw data first")
    ap.add_argument("--jobs", type=int, default=4, help="parallel workers")
    args = ap.parse_args(argv)

    if args.fetch:
        data.fetch_all()
    panel = data.build_panel()
    dataset = make_dataset(panel)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(config.DATA_PROCESSED / "dataset.csv", index_label="month_end")

    table = run_development(dataset, data.data_version(), n_jobs=args.jobs)
    table.to_csv(config.REPORTS / "results_dev.csv", index=False)
    (config.REPORTS / "results_dev.md").write_text(to_markdown(table))
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
