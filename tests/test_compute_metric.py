import json

import pytest

from vlmrm.cli.compute_metric import integrate_human_labels


def metric_config():
    return {
        "targets_csv_name": "targets.csv",
        "dataset_paths": ["alpha", "beta"],
        "run_names": ["first-run", "second-run"],
        "labels": ["0.00", "1.00"],
        "run_column_name": "Run",
    }


@pytest.mark.parametrize(
    ("field", "partial"),
    [("dataset_paths", ["alpha"]), ("run_names", ["first-run"])],
)
def test_mismatched_run_mapping_is_rejected_before_reading_data(
    tmp_path, monkeypatch, field, partial
):
    monkeypatch.chdir(tmp_path)
    config = {**metric_config(), field: partial}

    with pytest.raises(ValueError, match="dataset_paths and run_names must have"):
        integrate_human_labels(json.dumps(config))


def test_each_configured_run_appears_in_the_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for dataset, rows in (("alpha", "1\n1\n"), ("beta", "0\n1\n")):
        directory = tmp_path / "runs" / "dataset" / dataset
        directory.mkdir(parents=True)
        (directory / "targets.csv").write_text(rows)

    integrate_human_labels(json.dumps(metric_config()))

    output = capsys.readouterr().out
    assert "first-run" in output
    assert "second-run" in output
