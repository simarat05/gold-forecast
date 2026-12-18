# Gold direction forecasting

Can macro data and momentum predict whether gold goes up or down next
month? This repository answers that with a walk-forward study built to
avoid look-ahead bias, and the answer is **no, not better than always
calling "up"**.

![Dashboard](reports/figures/dashboard.png)

**Live dashboard:** https://gold-forecast-hdprnkv9zwmjw67ag3de7m.streamlit.app/

## Result in brief

Monthly data from August 2000 to November 2026. 242 out-of-sample
development forecasts (September 2005 to October 2025), then a final test
on the newest 12 months, run once.

| | Majority / mean baseline | Best model on the main metric | Verdict |
|---|---|---|---|
| **Direction** (log-loss, lower is better) | 0.690 (always up: 55.8% hit rate, 95% CI 49.5–61.9%) | 0.695, logistic regression on macro + momentum | worse than the baseline |
| **Return** (out-of-sample R² against the historical mean) | 0 | −2.9%, ridge on macro features | worse than the baseline |
| **Final test, 12 months** | always up: 5/12 right | dashboard model: 6/12 right (95% CI 25–75%) | too few months to tell apart |
| **Weekly check**, 1,058 weeks | log-loss 0.6841 | 0.6832, logistic regression (DM p = 0.35) | no significant difference |

- **No model beats the do-nothing baselines out of sample.** That covers 25
  models: OLS, regularised linear and boosting, for both targets. Every
  return model has a negative out-of-sample R² against the historical
  mean, and no Diebold-Mariano test against a baseline is significant.
- **The best-looking hit rate is chance.** One of ten direction models,
  calibrated XGBoost on macro + momentum, reached 57.0% accuracy against
  55.8% for always up. It is the best of ten tries, its log-loss is worse
  than the baseline's, and the DM test on its hits gives p = 0.37. On
  macro features alone the same model scores 48.4%.
- **The earlier study's R² came from same-month regressors.** That study
  reported an in-sample R² of 0.197. Here, last month's macro variables
  explain 0.7% of next month's return in-sample (F-test p = 0.90) and
  −5.4% out of sample. The 0.197 most likely used regressors from the same
  month as the return, which describe that month rather than forecast the
  next one.
- **Adding momentum does not help.** It makes OLS and the uncalibrated
  boosting models worse and leaves the regularised linear models about
  unchanged. Boosting relies on momentum heavily (see SHAP), and that
  reliance does not carry over out of sample.

This is consistent with gold being close to a random walk at a monthly
horizon. A clear negative result, measured honestly, is the finding.

## Problem

- **Primary target:** the direction of gold's next-month log return, as a
  calibrated probability.
- **Secondary target:** the next-month log return, judged against a zero
  forecast and the historical mean.
- **Horizons:** monthly is the main result; weekly is a robustness check.
- **Out of scope:** predicting the price level (a trending series makes
  any model look good), deep learning, trading backtests.

## Data

Seven variables, the same as the original macro study, plus gold's own
momentum. Every source, series ID, download date and file hash is in
[`data/SOURCES.md`](data/SOURCES.md) and `data/raw/manifest.json`.

| Variable | Source | Series ID |
|---|---|---|
| Gold | Yahoo Finance (COMEX front-month future) | `GC=F` |
| US Dollar Index (ICE DXY) | Yahoo Finance | `DX-Y.NYB` |
| S&P 500 (price index) | Yahoo Finance | `^GSPC` |
| 10-year Treasury yield | FRED | `DGS10` |
| VIX | FRED | `VIXCLS` |
| CPI, all items, not seasonally adjusted | FRED | `CPIAUCNS` |
| Geopolitical Risk index | Caldara and Iacoviello | `GPR` (monthly export) |

All series were downloaded on 18 December 2026. Data version:
`364ecf958892`.

**Features** (all backward-looking):

- **Macro:** one-month changes in the dollar index, the 10-year yield,
  VIX, the S&P 500 and GPR, plus CPI inflation over 12 months.
- **Momentum:** gold's log return over the past 1, 3, 6 and 12 months.

**Why the study starts in August 2000.** The plan was January 2000, but
the gold series starts on 30 August 2000. FRED's London gold price was
discontinued in 2022, the free World Bank series is a monthly *average*
(averaging makes returns look falsely predictable from their own past),
and the LBMA site blocks automated downloads. Gold is not spliced from
two sources, because that would create a fake return at the join.

## Leakage handling

- **One time convention.** Row *t* holds what was known at the close of
  month *t*. Daily series use the last valid observation in each calendar
  month. The current, unfinished month is dropped.
- **Release lags.** CPI and GPR are published after the month they
  describe, so a value for month *m* is used only from the end of month
  *m* + 1. October 2025 CPI was never published (US government
  shutdown), so the latest released value is carried forward rather than
  interpolated from later data.
- **Walk-forward only.** Expanding window, a 60-month minimum, and a
  one-month embargo between the last training target and the forecast. No
  random split anywhere.
- **Preprocessing inside the window.** Imputers and scalers sit inside
  each model pipeline and are fitted on that forecast's training rows only.
- **Tuning inside the window.** Hyperparameters, the decision threshold
  and Platt calibration are chosen on three time-ordered 12-month
  validation blocks at the end of each training window.
- **Final test touched once.** The plan was committed before the run
  ([`reports/final_test_plan.md`](reports/final_test_plan.md)). The run
  writes `reports/FINAL_TEST_DONE.json` and refuses to run again.
- **Tests.** `tests/test_leakage.py` replaces every raw value that was not
  yet public at a prediction date with noise, rebuilds the panel and
  features, and checks that nothing dated on or before that date changes.
  It also checks that it would catch a feature that peeks one month ahead,
  and CPI or GPR used without their release lag. The same checks run for
  the weekly data.

## Models

1. **Baselines:**
   - always predict the majority direction (its probability is the
     training up-rate);
   - zero return;
   - historical-mean return;
   - the earlier study's OLS rebuilt with lagged regressors and refitted
     every month.
2. **Regularised linear:** logistic regression for direction; ridge,
   lasso and elastic net for the return.
3. **Boosting:** LightGBM and XGBoost for both targets.
   - Small by design: depth 1–2, at most 200 trees, row and column
     subsampling.
   - Each classifier is run raw and with Platt calibration.

Every non-baseline model is run on two feature sets, macro only and macro
+ momentum, which is the ablation.

**No deep learning, on purpose.** With about 300 monthly observations and
a signal this weak, deep models would fit noise. Boosting with shallow
trees is already more flexible than the data supports.

## Evaluation

- **Direction:**
  - accuracy with a 95% Wilson interval, and balanced accuracy;
  - ROC-AUC, PR-AUC, log-loss and Brier score;
  - calibration curves, and a threshold chosen on validation data;
  - Diebold-Mariano tests against the majority baseline, on per-forecast
    log-loss and on misses.
- **Return:** RMSE, MAE, out-of-sample R² against zero and against the
  historical mean, and a Diebold-Mariano test (with the Harvey correction)
  against each.
- **Explanation:** SHAP for LightGBM, computed forecast by forecast with
  the model that made each forecast.
- **Error analysis by regime,** labelled after the fact and never used as
  inputs: VIX level, gold and dollar 12-month trends, and named periods.
  The original study's regime definitions were not available, so these
  are my own.

Full tables:

| What | Files |
|---|---|
| Development results | [`reports/results_dev.md`](reports/results_dev.md) |
| Final test | [`reports/results_final.md`](reports/results_final.md) |
| Weekly check | [`reports/results_weekly_dev.md`](reports/results_weekly_dev.md) |
| Ablation | [`reports/ablation_dev.md`](reports/ablation_dev.md) |
| Calibration, regimes, SHAP | `reports/calibration_dev.csv`, `reports/regime_errors_dev.csv`, `reports/shap_dev_*.csv` |
| Walkthroughs | `notebooks/01_data` to `04_evaluation` |

## Dashboard

```bash
streamlit run app/app.py
```

The dashboard shows:

- next month's direction probability from the dashboard model, which was
  chosen by a fixed rule before the final test (best development
  log-loss among non-baseline models);
- the always-up baseline next to it;
- a rolling hit rate for both;
- every call so far, labelled as development backtest, final test or
  live.

To update it each month after month-end:

```bash
python -m src.live --fetch
```

Each update logs the new call with the date it was made and fills in
outcomes once they are known.

**First live call.** The December 2026 call uses only data up to 30
November 2026, but it was logged on 18 December, 18 days into the month
it forecasts, so it was not recorded in advance. The first call logged
before its target month starts is the one made after the end of December
2026.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python -m src.evaluate --fetch --weekly --analysis
```

```bash
python -m pytest
```

- `python -m src.evaluate` rebuilds the development tables, the weekly
  check (`--weekly`), and the calibration, SHAP and regime outputs
  (`--analysis`). It takes about 8 minutes on 4 cores.
- The seed is fixed (42) and dependencies are pinned; two runs on the same
  data gave identical tables.
- Every run is logged to `reports/experiments.csv` with its seed, data
  version and git commit.
- `--fetch` downloads fresh data. Yahoo can revise history, so a new
  download can shift the numbers slightly; the manifest hash records
  which data was used.
- The final test (`--final`) has already run and is locked.

Python 3.13.

## Limits

- **Small samples.** 242 monthly development forecasts give a 95%
  interval of about ±6 points on a hit rate. The final test has only 12
  forecasts, an interval of about ±25 points: it can show a gross failure
  but cannot confirm skill. In the final-test year gold fell in 7 of 12
  months, which flattered the zero-return forecast and hurt always-up.
- **Remaining look-ahead.** The data is today's version, not what was
  available at the time:
  - GPR can be revised by its authors;
  - Yahoo market data can be revised;
  - the CPI series used is essentially never revised, but the files are
    still current downloads.
- **Gold is a continuous futures series.** It is not the spot price.
  Daily moves above 6% were checked against known market events, and no
  jumps from contract rolls were found.
- **Shortcuts for run time:**
  - tuning uses three validation blocks rather than a full inner
    walk-forward;
  - the weekly check refits every four weeks and leaves out the
    uncalibrated boosting classifiers.
- **Multiple comparisons.** Many models were scored. Any single good
  number in the tables should be read with that in mind; the conclusion
  rests on the pattern across models and tests.
- **ROC-AUC below 0.5.** Most direction models, and the majority
  baseline, score between 0.44 and 0.49 in development. The baseline's
  probability is the training up-rate, which drifts from month to month,
  so its ROC-AUC is not fixed at 0.5. A value below 0.5 means months with
  a higher forecast were slightly less likely to be up. With 242
  forecasts the standard error of an AUC near 0.5 is about 0.04, so these
  values are within roughly 1.5 standard errors of 0.5, that is, noise.
  They support the conclusion that no model ranks up months above down
  months, and none should be read as a model that predicts the reverse.

## Repository layout

```text
data/        SOURCES.md (raw/ and processed/ are not committed)
notebooks/   01_data, 02_baselines, 03_models, 04_evaluation
src/         data.py, features.py, validate.py, models.py, evaluate.py,
             analysis.py, live.py, config.py
tests/       leakage, alignment, splits, models, metrics, pipeline, live
app/         Streamlit dashboard
reports/     results tables, predictions, figures, experiment log
```
