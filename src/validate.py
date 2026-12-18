"""Walk-forward splits. No random splits anywhere in this project.

Row i is the forecast made at month-end t_i for the return over month
t_i + 1. Its target becomes known at t_i + 1, so a model forecasting at
row i may legitimately train on rows up to i - 1. The embargo (gap)
drops the newest ``gap`` of those rows as well, so training rows are
0 .. i - 1 - gap.

The newest ``FINAL_TEST_MONTHS`` rows with a target form the final test.
Development splits never include them as test or training rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import FINAL_TEST_MONTHS, GAP_MONTHS, MIN_TRAIN_MONTHS


@dataclass(frozen=True)
class Split:
    train: np.ndarray   # positional indices
    test: int           # positional index of the single forecast row


def walk_forward(n_rows: int, first_test: int, last_test: int,
                 gap: int = GAP_MONTHS) -> list[Split]:
    """Expanding window, one forecast per step, test rows first_test..last_test."""
    splits = []
    for i in range(first_test, last_test + 1):
        train_end = i - 1 - gap
        if train_end < 0:
            raise ValueError("first_test leaves no training rows")
        splits.append(Split(train=np.arange(0, train_end + 1), test=i))
    return splits


def dev_splits(n_rows: int, min_train: int = MIN_TRAIN_MONTHS,
               final_test: int = FINAL_TEST_MONTHS,
               gap: int = GAP_MONTHS) -> list[Split]:
    """Development walk-forward: everything before the final test."""
    first_test = min_train + gap
    last_test = n_rows - final_test - 1
    return walk_forward(n_rows, first_test, last_test, gap)


def final_splits(n_rows: int, final_test: int = FINAL_TEST_MONTHS,
                 gap: int = GAP_MONTHS) -> list[Split]:
    """Final test walk-forward over the newest rows. Run once, at the end."""
    return walk_forward(n_rows, n_rows - final_test, n_rows - 1, gap)


def inner_splits(n_train: int, n_val: int, gap: int = GAP_MONTHS) -> list[Split]:
    """Nested walk-forward inside one training window, for tuning.

    The last ``n_val`` training rows are forecast one at a time with an
    expanding window and the same embargo. Nothing outside the training
    window is used.
    """
    return walk_forward(n_train, n_train - n_val, n_train - 1, gap)


def block_inner_splits(n_train: int, n_blocks: int = 3, block: int = 12,
                       gap: int = GAP_MONTHS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Time-ordered validation blocks inside one training window, for tuning.

    The last ``n_blocks * block`` training rows are split into consecutive
    blocks. Each block is forecast by a model trained on all rows before
    it, minus the embargo. Returns (train_idx, val_idx) pairs. Only rows
    inside the training window are used.
    """
    out = []
    first_val = n_train - n_blocks * block
    for k in range(n_blocks):
        start = first_val + k * block
        train_end = start - 1 - gap
        if train_end < 0:
            raise ValueError("training window too short for the inner blocks")
        out.append((np.arange(0, train_end + 1), np.arange(start, start + block)))
    return out
