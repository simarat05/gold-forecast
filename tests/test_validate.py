"""Walk-forward split tests."""

import numpy as np

from src.validate import dev_splits, final_splits, inner_splits

N = 300


def test_training_rows_end_before_test_with_gap():
    for s in dev_splits(N, min_train=60, final_test=12, gap=1):
        assert s.train.max() == s.test - 2
        assert s.train.min() == 0


def test_window_is_expanding_and_steps_one_row():
    splits = dev_splits(N, min_train=60, final_test=12, gap=1)
    tests = [s.test for s in splits]
    assert tests == list(range(tests[0], tests[-1] + 1))
    sizes = [len(s.train) for s in splits]
    assert sizes == sorted(sizes) and sizes[0] == 60


def test_final_test_rows_never_appear_in_development():
    final_rows = set(range(N - 12, N))
    for s in dev_splits(N, min_train=60, final_test=12, gap=1):
        assert s.test not in final_rows
        assert not final_rows & set(s.train.tolist())


def test_final_splits_cover_exactly_the_last_rows():
    fs = final_splits(N, final_test=12, gap=1)
    assert [s.test for s in fs] == list(range(N - 12, N))
    assert all(s.train.max() == s.test - 2 for s in fs)


def test_dev_and_final_tests_together_cover_every_forecast_row():
    dev = [s.test for s in dev_splits(N, min_train=60, final_test=12, gap=1)]
    fin = [s.test for s in final_splits(N, final_test=12, gap=1)]
    assert dev[-1] + 1 == fin[0]


def test_inner_splits_stay_inside_training_window():
    n_train = 100
    for s in inner_splits(n_train, n_val=24, gap=1):
        assert s.test < n_train
        assert s.train.max() == s.test - 2
    assert np.all([s.test >= n_train - 24 for s in inner_splits(n_train, 24, 1)])


def test_block_inner_splits_are_ordered_and_inside_window():
    from src.validate import block_inner_splits

    n_train = 80
    splits = block_inner_splits(n_train, n_blocks=3, block=12, gap=1)
    assert len(splits) == 3
    vals = np.concatenate([v for _, v in splits])
    assert vals.tolist() == list(range(n_train - 36, n_train))
    for tr, va in splits:
        assert tr.max() == va.min() - 2
        assert va.max() < n_train
