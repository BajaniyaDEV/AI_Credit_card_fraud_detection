"""One-time final test evaluation of the locked model selection.

Run ``python -m src.thresholding`` first: it chooses the model and threshold on the
validation split and writes ``reports/final_model_selection.json``. This script then
scores ONLY that model at ONLY that threshold on the held-out test split, once, and
stores the result together with the test-exposure disclosure.

Usage::

    python -m src.final_evaluation --final-evaluation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

try:
	from .data_loader import discover_csv, load_dataset
	from .modeling import evaluate_predictions, prepare_model_splits
	from .operating_point import bootstrap_operating_points, workload_metrics
	from .reproducibility import (
		append_run_history,
		file_sha256,
		git_state,
		load_experiment_config,
		verify_split,
	)
	from .thresholding import FINAL_RESULT_FILE, load_selection_lock
except ImportError:
	from data_loader import discover_csv, load_dataset
	from modeling import evaluate_predictions, prepare_model_splits
	from operating_point import bootstrap_operating_points, workload_metrics
	from reproducibility import (
		append_run_history,
		file_sha256,
		git_state,
		load_experiment_config,
		verify_split,
	)
	from thresholding import FINAL_RESULT_FILE, load_selection_lock


def check_final_run_allowed(
	reports_dir: str | Path,
	final_evaluation: bool,
	allow_rerun: bool,
) -> dict[str, Any]:
	"""Return the locked selection, or raise if the final test run is not allowed."""
	if not final_evaluation:
		raise ValueError(
			"The test split is reserved for the final evaluation. "
			"Pass --final-evaluation to confirm this is the one final run."
		)
	selection = load_selection_lock(reports_dir)
	if selection is None:
		raise FileNotFoundError(
			"No locked selection found. Run `python -m src.thresholding` first so the model "
			"and threshold are fixed on the validation split before the test split is scored."
		)
	if (Path(reports_dir) / FINAL_RESULT_FILE).is_file() and not allow_rerun:
		raise RuntimeError(
			f"{FINAL_RESULT_FILE} already exists. The final test evaluation should run once. "
			"Pass --allow-rerun only if you will report the additional test run."
		)
	return selection


def run_final_evaluation(
	data_path: str | Path | None = None,
	models_dir: str | Path = "models",
	reports_dir: str | Path = "reports",
	final_evaluation: bool = False,
	allow_rerun: bool = False,
	bootstrap_rounds: int = 2000,
) -> dict[str, Any]:
	reports_path = Path(reports_dir)
	selection = check_final_run_allowed(reports_path, final_evaluation, allow_rerun)
	model_path = Path(models_dir) / selection["model"]
	if file_sha256(model_path) != selection["model_sha256"]:
		raise RuntimeError(
			f"{model_path} changed after the selection was locked. Re-run the validation "
			"analysis instead of testing a model that was not the one selected."
		)
	source = Path(data_path) if data_path else discover_csv()
	data = load_dataset(source)
	experiment = load_experiment_config(reports_path)
	prepared = prepare_model_splits(
		data,
		random_state=int(experiment.get("random_state", 42)),
		duplicate_policy=experiment.get("duplicates", {}).get("policy", "group"),
	)
	verify_split(prepared, experiment)

	model = joblib.load(model_path)
	y_test = np.asarray(prepared["y_test"], dtype=int)
	scores = model.predict_proba(prepared["x_test"])[:, 1]
	threshold = float(selection["threshold"])
	locked = workload_metrics(y_test, scores, threshold)
	reference = workload_metrics(y_test, scores, 0.5)
	threshold_free = evaluate_predictions(y_test, (scores >= threshold).astype(int), scores)
	bootstrap = bootstrap_operating_points(
		y_test,
		{model_path.stem: scores},
		{model_path.stem: threshold},
		recall_target=float(selection["recall_goal"]),
		rounds=bootstrap_rounds,
		random_state=int(experiment.get("random_state", 42)),
	)["models"][model_path.stem]

	previous_runs = 0
	previous_path = reports_path / FINAL_RESULT_FILE
	if previous_path.is_file():
		previous_runs = int(json.loads(previous_path.read_text(encoding="utf-8")).get("test_runs", 1))
	validation = selection["validation"]
	result = {
		"split": "test",
		"test_runs": previous_runs + 1,
		"model": selection["model"],
		"threshold": threshold,
		"selection_locked_at_utc": selection["locked_at_utc"],
		"selection_rule": selection["selection_rule"],
		"test_rows": int(len(y_test)),
		"test_fraud_cases": int(y_test.sum()),
		"at_locked_threshold": locked,
		"bootstrap_95": {
			"recall": bootstrap["recall_ci"],
			"precision": bootstrap["precision_ci"],
			"false_positives": bootstrap["false_positives_ci"],
			"rounds": bootstrap_rounds,
			"stratified": True,
		},
		"pr_auc": threshold_free["PR-AUC"],
		"roc_auc": threshold_free["ROC-AUC"],
		"at_default_threshold_0_5_for_reference": reference,
		"validation_vs_test": {
			"validation_recall": validation["recall"],
			"test_recall": locked["Recall"],
			"validation_precision": validation["precision"],
			"test_precision": locked["Precision"],
		},
		"test_exposure_disclosure": selection["test_exposure_disclosure"],
		"how_to_read": (
			"This is the only test score used in the report. The model and threshold were fixed "
			"on validation before this run. Earlier development runs had printed test scores, so "
			"the test set is not perfectly untouched; treat this as a slightly optimistic estimate "
			"and rely on the intervals rather than the point value."
		),
		"git": git_state(),
	}
	previous_path.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
	config_path = reports_path / "threshold_config.json"
	if config_path.is_file():
		configuration = json.loads(config_path.read_text(encoding="utf-8"))
		configuration["test_set_evaluated"] = True
		config_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
	append_run_history(
		reports_path,
		{
			"command": "final_evaluation",
			"test_set_evaluated": True,
			"test_runs": result["test_runs"],
			"model": selection["model"],
			"threshold": threshold,
			"test_recall": locked["Recall"],
			"test_precision": locked["Precision"],
			"test_false_positives": locked["False Positives"],
		},
	)
	return result


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--data")
	parser.add_argument("--models", default="models")
	parser.add_argument("--reports", default="reports")
	parser.add_argument("--final-evaluation", action="store_true",
		help="Confirm this is the one final scoring of the test split.")
	parser.add_argument("--allow-rerun", action="store_true",
		help="Score the test split again (the extra run is counted and recorded).")
	parser.add_argument("--bootstrap-rounds", type=int, default=2000)
	args = parser.parse_args()
	result = run_final_evaluation(
		args.data, args.models, args.reports, args.final_evaluation, args.allow_rerun, args.bootstrap_rounds
	)
	print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
	main()
