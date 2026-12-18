"""Features and targets from the monthly panel.

Row t of the feature table uses only panel rows at or before t (the
information available at month-end t). Targets describe month t+1 and
are built separately so they can never leak into features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MACRO_FEATURES = [
    "dxy_ret1",     # log change in the dollar index over the month
    "us10y_chg1",   # change in the 10-year yield, percentage points
    "vix_chg1",     # log change in VIX
    "spx_ret1",     # S&P 500 log return
    "infl_yoy",     # CPI log change over 12 months (latest released value)
    "gpr_chg1",     # log change in GPR (latest released values)
]
MOMENTUM_FEATURES = ["gold_ret1", "gold_ret3", "gold_ret6", "gold_ret12"]
ALL_FEATURES = MACRO_FEATURES + MOMENTUM_FEATURES

FEATURE_SETS = {
    "macro": MACRO_FEATURES,
    "macro_mom": ALL_FEATURES,
    "mom": MOMENTUM_FEATURES,
}


def make_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking features only: every operation is a lag or diff."""
    lp = np.log(panel[["gold", "dxy", "vix", "spx", "cpi", "gpr"]])
    f = pd.DataFrame(index=panel.index)
    f["dxy_ret1"] = lp["dxy"].diff(1)
    f["us10y_chg1"] = panel["us10y"].diff(1)
    f["vix_chg1"] = lp["vix"].diff(1)
    f["spx_ret1"] = lp["spx"].diff(1)
    f["infl_yoy"] = panel["infl_yoy"]
    f["gpr_chg1"] = lp["gpr"].diff(1)
    for k in (1, 3, 6, 12):
        f[f"gold_ret{k}"] = lp["gold"].diff(k)
    return f[ALL_FEATURES]


def make_targets(panel: pd.DataFrame) -> pd.DataFrame:
    """Next-month gold log return and its direction (1 = up)."""
    nxt = np.log(panel["gold"]).diff(1).shift(-1)
    t = pd.DataFrame({"y_ret": nxt}, index=panel.index)
    t["y_up"] = (nxt > 0).astype(float).where(nxt.notna())
    return t


def make_dataset(panel: pd.DataFrame, start: str | None = None) -> pd.DataFrame:
    """Features and targets joined; rows before ``start`` are dropped.

    Rows with missing features are kept (models impute inside the
    training window). The final row has no target and is the live
    forecast row.
    """
    from src.config import STUDY_START

    df = make_features(panel).join(make_targets(panel))
    return df.loc[pd.Timestamp(start or STUDY_START):]


# -------------------------------------------------------------- weekly

WEEKLY_MOMENTUM = ["gold_ret1w", "gold_ret4w", "gold_ret13w", "gold_ret26w", "gold_ret52w"]
WEEKLY_FEATURE_SETS = {
    "macro": MACRO_FEATURES,
    "macro_mom": MACRO_FEATURES + WEEKLY_MOMENTUM,
}


def make_weekly_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Weekly analogue of make_features: 1-week changes for market series,
    latest released CPI and GPR changes, gold momentum over 1-52 weeks."""
    lp = np.log(panel[["gold", "dxy", "vix", "spx"]])
    f = pd.DataFrame(index=panel.index)
    f["dxy_ret1"] = lp["dxy"].diff(1)
    f["us10y_chg1"] = panel["us10y"].diff(1)
    f["vix_chg1"] = lp["vix"].diff(1)
    f["spx_ret1"] = lp["spx"].diff(1)
    f["infl_yoy"] = panel["infl_yoy"]
    f["gpr_chg1"] = panel["gpr_chg1"]
    for k in (1, 4, 13, 26, 52):
        f[f"gold_ret{k}w"] = lp["gold"].diff(k)
    return f[MACRO_FEATURES + WEEKLY_MOMENTUM]


def make_weekly_dataset(panel: pd.DataFrame, start: str | None = None) -> pd.DataFrame:
    """Weekly features joined with next-week return and direction."""
    from src.config import STUDY_START

    df = make_weekly_features(panel).join(make_targets(panel))
    return df.loc[pd.Timestamp(start or STUDY_START):]
