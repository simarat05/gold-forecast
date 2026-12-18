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
    return dm_test(np.asarray(e_model) ** 2, np.asarray(e_bench) ** 2, h)


def dm_test(loss_model: np.ndarray, loss_bench: np.ndarray, h: int = 1) -> tuple[float, float]:
    """DM test on any per-forecast loss (squared error, log-loss, 0/1 miss).

    One-sided p-value for H1: the model's expected loss is lower.
    """
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_bench, dtype=float)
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

def _logloss_each(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def score(preds: pd.DataFrame, bench_mean: pd.Series,
          bench_p: pd.Series | None = None) -> dict:
    """Direction and return metrics for one model's forecasts.

    ``bench_p`` is the majority baseline's probability for the same
    forecasts; direction models are DM-tested against it on log-loss and
    on misses (0/1 loss, majority calls up when its probability > 0.5).
    """
    row = {}
    if preds["p_up"].notna().all():
        thr = preds["threshold"] if "threshold" in preds else 0.5
        row.update({f"dir_{k}": v for k, v in
                    direction_metrics(preds["y_up"], preds["p_up"], thr).items()})
        if bench_p is not None:
            y = preds["y_up"].to_numpy()
            ll = dm_test(_logloss_each(y, preds["p_up"]), _logloss_each(y, bench_p))
            miss_m = ((preds["p_up"] > thr).astype(int) != y).astype(float)
            miss_b = ((bench_p > 0.5).astype(int) != y).astype(float)
            hit = dm_test(miss_m.to_numpy(), miss_b.to_numpy())
            row["dir_dm_p_logloss_vs_majority"] = ll[1]
            row["dir_dm_p_hits_vs_majority"] = hit[1]
    if preds["ret_hat"].notna().all():
        row.update({f"ret_{k}": v for k, v in
                    return_metrics(preds["y_ret"], preds["ret_hat"], bench_mean).items()})
    return row


def model_specs(freq: str = "monthly"):
    """(label, target, feature set, factory). Baselines first.

    target: "both", "direction" or "return". The weekly check uses the
    same models with 52-week tuning blocks, minus the uncalibrated
    boosting classifiers (to keep run time down).
    """
    from src import config
    from src import models as m
    from src.features import FEATURE_SETS, WEEKLY_FEATURE_SETS

    weekly = freq == "weekly"
    sets = WEEKLY_FEATURE_SETS if weekly else FEATURE_SETS
    b = config.WEEKLY["block"] if weekly else 12
    specs = [
        ("majority", "direction", "none", m.MajorityDirection),
        ("zero", "return", "none", m.ZeroReturn),
        ("hist_mean", "both", "none", m.HistoricalMean),
    ]
    for fs in ("macro", "macro_mom"):
        f = sets[fs]
        specs.append(("ols", "both", fs, lambda f=f: m.LaggedOLS(f)))
    for fs in ("macro", "macro_mom"):
        f = sets[fs]
        specs += [
            ("logit", "direction", fs, lambda f=f: m.logit(f, block=b)),
            ("ridge", "return", fs, lambda f=f: m.ridge(f, block=b)),
            ("lasso", "return", fs, lambda f=f: m.lasso(f, block=b)),
            ("enet", "return", fs, lambda f=f: m.elastic_net(f, block=b)),
        ]
        if not weekly:
            specs += [
                ("lgbm_clf", "direction", fs, lambda f=f: m.lgbm("direction", f)),
                ("xgb_clf", "direction", fs, lambda f=f: m.xgboost("direction", f)),
            ]
        specs += [
            ("lgbm_clf_cal", "direction", fs,
             lambda f=f: m.lgbm("direction", f, True, block=b)),
            ("xgb_clf_cal", "direction", fs,
             lambda f=f: m.xgboost("direction", f, True, block=b)),
            ("lgbm_reg", "return", fs, lambda f=f: m.lgbm("return", f, block=b)),
            ("xgb_reg", "return", fs, lambda f=f: m.xgboost("return", f, block=b)),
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


def _settings(freq: str) -> dict:
    from src import config

    if freq == "weekly":
        return dict(config.WEEKLY)
    return {"min_train": config.MIN_TRAIN_MONTHS, "final_test": config.FINAL_TEST_MONTHS,
            "gap": config.GAP_MONTHS, "block": 12, "refit_every": 1}


def run_development(dataset: pd.DataFrame, data_version: str, specs=None,
                    n_jobs: int = 1, freq: str = "monthly",
                    stage: str = "development") -> pd.DataFrame:
    """Score every model on a walk-forward and log the run.

    stage "development" forecasts every month before the final test;
    stage "final" forecasts only the final-test months (run once).
    """
    import json
    from datetime import datetime, timezone

    from joblib import Parallel, delayed

    from src import config
    from src.models import HistoricalMean, run_walk_forward
    from src.validate import dev_splits, final_splits

    np.random.seed(config.SEED)
    commit = _git_commit()  # recorded at the start, before any later commit
    st = _settings(freq)
    labelled = dataset[dataset["y_ret"].notna()]
    if stage == "final":
        splits = final_splits(len(labelled), final_test=st["final_test"], gap=st["gap"])
    else:
        splits = dev_splits(len(labelled), min_train=st["min_train"],
                            final_test=st["final_test"], gap=st["gap"])
    if not splits:
        raise ValueError("Not enough labelled rows for any development forecast")
    # Benchmark on the same refit schedule as the models, so that the
    # historical-mean model compared with itself scores exactly zero.
    bench_preds = run_walk_forward(HistoricalMean, labelled, splits,
                                   refit_every=st["refit_every"])
    bench, bench_p = bench_preds["ret_hat"], bench_preds["p_up"]

    specs = specs if specs is not None else model_specs(freq)
    all_preds = Parallel(n_jobs=n_jobs)(
        delayed(run_walk_forward)(factory, labelled, splits, refit_every=st["refit_every"])
        for *_, factory in specs)

    prefix = ("final" if stage == "final" else "dev") if freq == "monthly" else "weekly_dev"
    stage_name = {"final": "final_test", "development": "development"}[stage]
    if freq == "weekly":
        stage_name += "_weekly"
    pred_dir = config.REPORTS / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows, log = [], []
    for (label, target, fset, _), preds in zip(specs, all_preds):
        preds.to_csv(pred_dir / f"{prefix}_{label}_{fset}.csv", index_label="date")
        row = {"model": label, "target": target, "features": fset, **score(preds, bench, bench_p)}
        rows.append(row)
        log.append({
            "timestamp": stamp,
            "stage": stage_name,
            "model": label, "target": target, "features": fset, "seed": config.SEED,
            "data_version": data_version, "git_commit": commit,
            "first_forecast": preds.index[0].date().isoformat(),
            "last_forecast": preds.index[-1].date().isoformat(),
            "min_train": st["min_train"], "gap": st["gap"],
            "refit_every": st["refit_every"],
            "metrics": json.dumps({k: v for k, v in row.items()
                                   if k not in ("model", "target", "features")},
                                  default=float),
        })

    log_path = config.REPORTS / "experiments.csv"
    new = pd.DataFrame(log)
    if log_path.exists():
        new = pd.concat([pd.read_csv(log_path), new])
    new.to_csv(log_path, index=False)
    return pd.DataFrame(rows)


def ablation(table: pd.DataFrame) -> pd.DataFrame:
    """Macro only against macro plus momentum, for every model with both."""
    keep = ["dir_accuracy", "dir_balanced_accuracy", "dir_log_loss", "dir_brier",
            "ret_rmse", "ret_oos_r2_vs_mean"]
    t = table[table["features"].isin(["macro", "macro_mom"])]
    rows = []
    for model, g in t.groupby("model", sort=False):
        if set(g["features"]) != {"macro", "macro_mom"}:
            continue
        a = g.set_index("features").loc["macro"]
        b = g.set_index("features").loc["macro_mom"]
        for k in keep:
            if pd.notna(a.get(k)) and pd.notna(b.get(k)):
                rows.append({"model": model, "metric": k, "macro": a[k],
                             "macro_mom": b[k], "change": b[k] - a[k]})
    return pd.DataFrame(rows)


SUMMARY_COLUMNS = {
    "model": "Model", "target": "Target", "features": "Features", "dir_n": "N",
    "dir_accuracy": "Accuracy", "dir_acc_ci_low": "Acc 95% low",
    "dir_acc_ci_high": "Acc 95% high", "dir_balanced_accuracy": "Bal. acc",
    "dir_roc_auc": "ROC-AUC", "dir_log_loss": "Log-loss", "dir_brier": "Brier",
    "dir_dm_p_logloss_vs_majority": "DM p log-loss vs maj.",
    "dir_dm_p_hits_vs_majority": "DM p hits vs maj.",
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


def ablation_markdown(ab: pd.DataFrame) -> str:
    lines = ["| Model | Metric | Macro | Macro + momentum | Change |", "|---|---|---|---|---|"]
    for _, r in ab.iterrows():
        lines.append(f"| {r['model']} | {r['metric']} | {r['macro']:.4f} | "
                     f"{r['macro_mom']:.4f} | {r['change']:+.4f} |")
    return "\n".join(lines) + "\n"


FINAL_LOCK = "FINAL_TEST_DONE.json"


def run_final(dataset: pd.DataFrame, data_version: str, n_jobs: int = 1) -> pd.DataFrame:
    """The one-time final test (see reports/final_test_plan.md).

    Refuses to run if the lock file exists. Writes the lock before
    returning, with the commit and data version used.
    """
    import json
    from datetime import datetime, timezone

    from src import config

    lock = config.REPORTS / FINAL_LOCK
    if lock.exists():
        raise RuntimeError(f"Final test already run ({lock}). It is run only once.")
    commit = _git_commit()
    table = run_development(dataset, data_version, n_jobs=n_jobs, stage="final")
    table.to_csv(config.REPORTS / "results_final.csv", index=False)
    (config.REPORTS / "results_final.md").write_text(to_markdown(table))
    lock.write_text(json.dumps({
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit, "data_version": data_version,
        "first_forecast": str(dataset[dataset["y_ret"].notna()].index[-config.FINAL_TEST_MONTHS].date()),
        "last_forecast": str(dataset[dataset["y_ret"].notna()].index[-1].date()),
    }, indent=2))
    return table


def main(argv=None):
    import argparse

    from src import config, data
    from src.features import make_dataset, make_weekly_dataset

    ap = argparse.ArgumentParser(description="Rebuild the development results tables.")
    ap.add_argument("--fetch", action="store_true", help="download all raw data first")
    ap.add_argument("--jobs", type=int, default=4, help="parallel workers")
    ap.add_argument("--weekly", action="store_true", help="also run the weekly check")
    ap.add_argument("--analysis", action="store_true",
                    help="also write calibration, SHAP and regime outputs")
    ap.add_argument("--final", action="store_true",
                    help="run the one-time final test only (see final_test_plan.md)")
    args = ap.parse_args(argv)

    if args.fetch:
        data.fetch_all()
    version = data.data_version()
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    dataset = make_dataset(data.build_panel())
    dataset.to_csv(config.DATA_PROCESSED / "dataset.csv", index_label="month_end")
    if args.final:
        table = run_final(dataset, version, n_jobs=args.jobs)
        with pd.option_context("display.float_format", "{:.4f}".format):
            print(table.to_string(index=False))
        return
    table = run_development(dataset, version, n_jobs=args.jobs)
    table.to_csv(config.REPORTS / "results_dev.csv", index=False)
    (config.REPORTS / "results_dev.md").write_text(to_markdown(table))
    ab = ablation(table)
    ab.to_csv(config.REPORTS / "ablation_dev.csv", index=False)
    (config.REPORTS / "ablation_dev.md").write_text(ablation_markdown(ab))
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))

    if args.weekly:
        weekly = make_weekly_dataset(data.build_weekly_panel())
        weekly.to_csv(config.DATA_PROCESSED / "dataset_weekly.csv", index_label="week_end")
        wt = run_development(weekly, version, n_jobs=args.jobs, freq="weekly")
        wt.to_csv(config.REPORTS / "results_weekly_dev.csv", index=False)
        (config.REPORTS / "results_weekly_dev.md").write_text(to_markdown(wt))
        wab = ablation(wt)
        wab.to_csv(config.REPORTS / "ablation_weekly_dev.csv", index=False)
        (config.REPORTS / "ablation_weekly_dev.md").write_text(ablation_markdown(wab))

    if args.analysis:
        from src.analysis import run_analysis
        run_analysis(dataset, n_jobs=args.jobs)


if __name__ == "__main__":
    main()
