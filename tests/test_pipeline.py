"""End-to-end smoke test on synthetic raw data (no downloads)."""

import pandas as pd

from src import config
from src.data import assemble_panel
from src.evaluate import model_specs, run_development
from src.features import make_dataset
from tests.test_leakage import _raw


def test_development_run_writes_table_and_log(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    monkeypatch.setattr(config, "MIN_TRAIN_MONTHS", 40)
    raw = _raw()
    dataset = make_dataset(assemble_panel(raw, as_of=pd.Timestamp("2005-06-15")))
    table = run_development(dataset, data_version="test")

    assert list(table["model"])[:3] == ["majority", "zero", "hist_mean"]
    assert len(table) == len(model_specs())
    assert (tmp_path / "experiments.csv").exists()
    log = pd.read_csv(tmp_path / "experiments.csv")
    assert set(log["seed"]) == {config.SEED}
    assert set(log["data_version"]) == {"test"}

    # The newest 12 labelled months are never forecast in development.
    labelled = dataset[dataset["y_ret"].notna()]
    last_dev = pd.Timestamp(log["last_forecast"].iloc[0])
    assert last_dev == labelled.index[-config.FINAL_TEST_MONTHS - 1]
