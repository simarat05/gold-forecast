# Final test plan

Written and committed before the final test is run. Nothing below is
changed after seeing the final-test results.

## What is tested

- **Period:** the newest 12 months with a known outcome. Forecasts are
  made at the month-ends from 30 November 2025 to 31 October 2026 for the
  returns of December 2025 to November 2026.
- **Procedure:** the same expanding-window walk-forward as development,
  with a one-month embargo. Each forecast's model is trained (and tuned
  on its own inner validation blocks) only on months before it, so the
  final-test months are added to training one at a time as they would
  have been in real use.
- **Models:** all 25 monthly models in `src.evaluate.model_specs()`, with
  the code, grids, seeds and features exactly as used in development. No
  model is added, removed or changed.
- **Run once:** `python -m src.evaluate --final` writes
  `reports/FINAL_TEST_DONE.json` and refuses to run again while that file
  exists.

## What counts

- **Direction:** accuracy with a 95% Wilson interval, balanced accuracy,
  log-loss and Brier score against the majority baseline.
- **Return:** RMSE and out-of-sample R² against the historical mean.
- 12 forecasts are far too few for significance. A 95% interval on a
  12-call hit rate is roughly ±25 percentage points, so the final test
  can show a gross failure but cannot confirm skill. The development
  walk-forward (242 months) remains the main evidence.

## Dashboard model (chosen now, by a fixed rule)

The non-baseline direction model with the lowest development log-loss:
**logistic regression on macro plus momentum features** (development
log-loss 0.6949 against 0.6900 for the majority baseline). It is shown
next to the majority baseline, and the dashboard says that it has not
beaten that baseline.
