"""Project-wide settings. Everything that affects results lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

SEED = 42

# Download window. One extra year before the study start so that
# 12-month macro changes are defined from the study start.
DOWNLOAD_START = "1999-01-01"
# First month-end with a gold price (Yahoo GC=F starts 30 Aug 2000).
STUDY_START = "2000-08-31"

# Final test: the newest 12 months with a complete target. Touched once.
FINAL_TEST_MONTHS = 12

# Walk-forward settings.
MIN_TRAIN_MONTHS = 60
GAP_MONTHS = 1

# Publication lag, in months, applied to series released after the
# month they describe. Value for month m is used only from the end of
# month m + lag.
RELEASE_LAG_MONTHS = {
    "cpi": 1,
    "gpr": 1,
}

# Weekly robustness check (Friday closes, next-week return).
WEEKLY = {
    "min_train": 260,     # five years of weeks
    "final_test": 52,     # newest 52 weeks held out, like the monthly 12
    "gap": 1,             # one-week embargo
    "block": 52,          # inner tuning blocks of 52 weeks
    "refit_every": 4,     # refit roughly monthly to keep run time sane
}
