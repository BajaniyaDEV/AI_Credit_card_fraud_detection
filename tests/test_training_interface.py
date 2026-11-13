from __future__ import annotations

import json

import pandas as pd
import pytest

from src.duplicate_analysis import run_duplicate_analysis
from src.evaluate import check_split_allowed
from src.train import build_models, train_models


def test_build_models_exposes_required_training_models() -> None:
	models = build_models("class_weight", random_state=7)

	assert {"logistic_regression", "decision_tree", "random_forest"}.issubset(models)
	assert all(model.random_state == 7 for model in models.values() if hasattr(model, "random_state"))


def test_build_models_rejects_unknown_strategy() -> None:
	with pytest.raises(ValueError, match="strategy must be"):
		build_models("unknown")


def test_baseline_training_reports_validation_only_and_saves_reproducibility_files(
	synthetic_transactions, tmp_path
) -> None:
	data_path = tmp_path / "creditcard.csv"
	synthetic_transactions.to_csv(data_path, index=False)
	reports = tmp_path / "reports"

	configuration = train_models(
		data_path,
		output_dir=tmp_path / "models",
		reports_dir=reports,
		strategies=("class_weight",),
		model_names=("logistic_regression",),
	)

	assert configuration["evaluation"]["test_set_evaluated"] is False
	assert "final_test_results" not in configuration
	assert not (reports / "final_test_comparison.csv").exists()
	assert not (reports / "figures" / "final_test").exists()
	for name in (
		"validation_comparison.csv",
		"split_summary.csv",
		"split_assignments.csv.gz",
		"preprocessing_config.json",
		"model_hyperparameters.json",
		"baseline_logistic_regression.json",
		"experiment_config.json",
		"run_history.jsonl",
	):
		assert (reports / name).is_file(), name

	assignments = pd.read_csv(reports / "split_assignments.csv.gz")
	assert len(assignments) == len(synthetic_transactions)
	assert set(assignments["split"]) == {"train", "validation", "test"}

	baseline = json.loads((reports / "baseline_logistic_regression.json").read_text(encoding="utf-8"))
	assert baseline["split"] == "validation"
	assert set(baseline["confusion_matrix"]) == {"TP", "FP", "TN", "FN"}
	assert baseline["hyperparameters"]["params"]["class_weight"] == "balanced"

	preprocessing = json.loads((reports / "preprocessing_config.json").read_text(encoding="utf-8"))
	assert "hours_since_start_mod24" in preprocessing["input_columns"]
	assert "transaction_hour" not in preprocessing["input_columns"]


def test_final_evaluation_flag_is_required_for_the_test_split() -> None:
	check_split_allowed("validation", final_evaluation=False)
	check_split_allowed("test", final_evaluation=True)
	with pytest.raises(ValueError, match="reserved for the final"):
		check_split_allowed("test", final_evaluation=False)


def test_duplicate_analysis_compares_policies_on_validation(synthetic_transactions, tmp_path) -> None:
	data = pd.concat([synthetic_transactions, synthetic_transactions.iloc[:30]], ignore_index=True)
	data_path = tmp_path / "creditcard.csv"
	data.to_csv(data_path, index=False)

	result = run_duplicate_analysis(data_path, tmp_path / "reports")
	rows = {row["DuplicatePolicy"]: row for row in result["policies"]}

	assert result["split_scored"] == "validation"
	assert result["duplicate_summary"]["extra_copies"] == 30
	assert rows["remove"]["RowsRemoved"] == 30
	assert rows["group"]["validation_rows_with_copy_in_train"] == 0
	assert rows["remove"]["validation_rows_with_copy_in_train"] == 0
