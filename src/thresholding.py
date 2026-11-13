"""Validation-only threshold analysis for saved fraud model pipelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

try:
	from .data_loader import discover_csv, load_dataset
	from .modeling import evaluate_predictions, prepare_model_splits
	from .reproducibility import append_run_history, display_path, load_experiment_config, verify_split
except ImportError:
	from data_loader import discover_csv, load_dataset
	from modeling import evaluate_predictions, prepare_model_splits
	from reproducibility import append_run_history, display_path, load_experiment_config, verify_split


DEFAULT_THRESHOLD = 0.5
DEFAULT_START = 0.05
DEFAULT_STOP = 0.99
DEFAULT_STEP = 0.01
DEFAULT_RECALL_TARGET = 0.90
DEFAULT_PRECISION_TARGET = 0.80
PRIMARY_MODELS = (
	"random_forest__class_weight.joblib",
	"xgboost__class_weight.joblib",
)


def validate_threshold(threshold: float) -> float:
	"""Validate and normalize a classification threshold."""
	value = float(threshold)
	if not 0 <= value <= 1:
		raise ValueError("threshold must be between 0 and 1")
	return value


def classify_probabilities(probabilities: Any, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
	"""Convert continuous fraud probabilities into deterministic binary labels."""
	threshold = validate_threshold(threshold)
	values = np.asarray(probabilities, dtype=float)
	if values.ndim != 1:
		raise ValueError("probabilities must be a one-dimensional sequence")
	if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
		raise ValueError("probabilities must be finite values between 0 and 1")
	return (values >= threshold).astype(int)


def threshold_grid(
	start: float = DEFAULT_START,
	stop: float = DEFAULT_STOP,
	step: float = DEFAULT_STEP,
) -> np.ndarray:
	"""Return an inclusive, validated threshold grid."""
	if step <= 0 or start > stop:
		raise ValueError("threshold grid requires start <= stop and a positive step")
	validate_threshold(start)
	validate_threshold(stop)
	values = np.arange(start, stop + step / 2, step)
	return np.round(values, 10)


def calculate_threshold_metrics(
	y_true: Iterable[int],
	probabilities: Any,
	threshold: float,
) -> dict[str, Any]:
	"""Calculate threshold-dependent confusion metrics and threshold-independent PR-AUC."""
	truth = np.asarray(list(y_true), dtype=int)
	values = np.asarray(probabilities, dtype=float)
	if len(truth) != len(values):
		raise ValueError("y_true and probabilities must have the same length")
	predictions = classify_probabilities(values, threshold)
	metrics = evaluate_predictions(truth, predictions, values)
	matrix = confusion_matrix(truth, predictions, labels=[0, 1])
	true_negative, false_positive, false_negative, true_positive = matrix.ravel()
	return {
		"threshold": validate_threshold(threshold),
		"Precision": metrics["Precision"],
		"Recall": metrics["Recall"],
		"F1": metrics["F1"],
		"ROC-AUC": metrics["ROC-AUC"],
		"PR-AUC": metrics["PR-AUC"],
		"True Negatives": int(true_negative),
		"False Positives": int(false_positive),
		"False Negatives": int(false_negative),
		"True Positives": int(true_positive),
	}


def evaluate_thresholds(
	y_true: Iterable[int],
	probabilities: Any,
	thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
	"""Evaluate a probability vector over a configurable threshold grid."""
	grid = thresholds if thresholds is not None else threshold_grid()
	return pd.DataFrame(
		[calculate_threshold_metrics(y_true, probabilities, threshold) for threshold in grid]
	)


def select_threshold(
	metrics: pd.DataFrame,
	objective: str,
	recall_target: float = DEFAULT_RECALL_TARGET,
	precision_target: float = DEFAULT_PRECISION_TARGET,
) -> dict[str, Any]:
	"""Select a threshold from validation metrics using an explicit operating objective."""
	if metrics.empty:
		raise ValueError("metrics must contain at least one threshold")
	if objective not in {"f1", "high_recall", "precision"}:
		raise ValueError("objective must be f1, high_recall, or precision")
	validate_threshold(recall_target)
	validate_threshold(precision_target)
	candidates = metrics.copy()
	if objective == "f1":
		selected = candidates.sort_values(
			["F1", "Precision", "Recall", "threshold"],
			ascending=[False, False, False, True],
		).iloc[0]
	elif objective == "high_recall":
		eligible = candidates[candidates["Recall"] >= recall_target]
		if eligible.empty:
			eligible = candidates
		selected = eligible.sort_values(
			["Recall", "F1", "Precision", "threshold"],
			ascending=[False, False, False, True],
		).iloc[0]
	else:
		eligible = candidates[candidates["Precision"] >= precision_target]
		if eligible.empty:
			eligible = candidates
		selected = eligible.sort_values(
			["Precision", "Recall", "F1", "threshold"],
			ascending=[False, False, False, True],
		).iloc[0]
	return {
		"objective": objective,
		"threshold": float(selected["threshold"]),
		"recall_target": recall_target,
		"precision_target": precision_target,
		**{column: selected[column].item() for column in metrics.columns if column != "threshold"},
	}


def _plot_validation_curves(
	validation_tables: dict[str, pd.DataFrame],
	output_dir: str | Path,
) -> None:
	output_path = Path(output_dir)
	output_path.mkdir(parents=True, exist_ok=True)
	plots = {
		"Precision": "precision_vs_threshold.png",
		"Recall": "recall_vs_threshold.png",
		"F1": "f1_vs_threshold.png",
		"False Positives": "false_positives_vs_threshold.png",
		"False Negatives": "false_negatives_vs_threshold.png",
	}
	for metric, filename in plots.items():
		figure, axis = plt.subplots(figsize=(8, 5))
		for label, table in validation_tables.items():
			axis.plot(table["threshold"], table[metric], label=label)
		axis.set(title=f"Validation {metric} by classification threshold", xlabel="Threshold", ylabel=metric)
		axis.grid(alpha=0.25)
		axis.legend()
		figure.tight_layout()
		figure.savefig(output_path / filename, dpi=160)
		plt.close(figure)


def load_configured_threshold(
	model_path: str | Path,
	config_path: str | Path = "reports/threshold_config.json",
) -> float:
	"""Load a model-specific operating threshold, falling back to 0.5."""
	path = Path(config_path)
	if not path.exists():
		return DEFAULT_THRESHOLD
	configuration = json.loads(path.read_text(encoding="utf-8"))
	default = validate_threshold(configuration.get("default_threshold", DEFAULT_THRESHOLD))
	model_key = Path(model_path).name
	selected = configuration.get("operating_points", {}).get(model_key, {})
	return validate_threshold(selected.get("threshold", default))


def run_threshold_analysis(
	data_path: str | Path | None = None,
	models_dir: str | Path = "models",
	reports_dir: str | Path = "reports",
	model_names: tuple[str, ...] = PRIMARY_MODELS,
	random_state: int | None = None,
	recall_target: float = DEFAULT_RECALL_TARGET,
	precision_target: float = DEFAULT_PRECISION_TARGET,
	final_evaluation: bool = False,
) -> dict[str, Any]:
	"""Select thresholds on the validation split.

	The test split is scored only when ``final_evaluation`` is True, and then only at
	0.5 and at the threshold already chosen on validation.
	"""
	source = Path(data_path) if data_path else discover_csv()
	data = load_dataset(source)
	models_path = Path(models_dir)
	reports_path = Path(reports_dir)
	experiment = load_experiment_config(reports_path)
	if random_state is None:
		random_state = int(experiment.get("random_state", 42))
	duplicate_policy = experiment.get("duplicates", {}).get("policy", "group")
	prepared = prepare_model_splits(
		data, random_state=random_state, duplicate_policy=duplicate_policy
	)
	verify_split(prepared, experiment)
	figure_path = reports_path / "figures" / "threshold"
	figure_path.mkdir(parents=True, exist_ok=True)
	validation_tables: dict[str, pd.DataFrame] = {}
	validation_rows: list[dict[str, Any]] = []
	comparison_rows: list[dict[str, Any]] = []
	operating_points: dict[str, dict[str, Any]] = {}

	for model_name in model_names:
		model_path = models_path / model_name
		if not model_path.exists():
			raise FileNotFoundError(f"Required threshold model artifact not found: {model_path}")
		model = joblib.load(model_path)
		validation_probabilities = model.predict_proba(prepared["x_validation"])[:, 1]
		validation_table = evaluate_thresholds(
			prepared["y_validation"], validation_probabilities
		)
		label = model_path.stem
		validation_tables[label] = validation_table
		for row in validation_table.to_dict(orient="records"):
			validation_rows.append({"Model": label, "Split": "validation", **row})
		f1_point = select_threshold(
			validation_table,
			"f1",
			recall_target=recall_target,
			precision_target=precision_target,
		)
		high_recall_point = select_threshold(
			validation_table,
			"high_recall",
			recall_target=recall_target,
			precision_target=precision_target,
		)
		precision_point = select_threshold(
			validation_table,
			"precision",
			recall_target=recall_target,
			precision_target=precision_target,
		)
		operating_points[model_name] = {
			"objective": "f1",
			"threshold": f1_point["threshold"],
			"validation_f1": f1_point["F1"],
			"validation_precision": f1_point["Precision"],
			"validation_recall": f1_point["Recall"],
		}
		for point in (f1_point, high_recall_point, precision_point):
			validation_rows.append(
				{
					"Model": label,
					"Split": "validation_selection",
					**point,
				}
			)
		if not final_evaluation:
			continue
		test_probabilities = model.predict_proba(prepared["x_test"])[:, 1]
		selected_threshold = f1_point["threshold"]
		for threshold_type, objective, threshold in (
			("default", "none", DEFAULT_THRESHOLD),
			("selected", "f1", selected_threshold),
		):
			metrics = calculate_threshold_metrics(
				prepared["y_test"], test_probabilities, threshold
			)
			comparison_rows.append(
				{
					"Model": label,
					"Split": "test",
					"ThresholdType": threshold_type,
					"Objective": objective,
					**metrics,
				}
			)

	validation_frame = pd.DataFrame(validation_rows)
	comparison_frame = pd.DataFrame(comparison_rows)
	validation_frame.to_csv(reports_path / "threshold_validation.csv", index=False)
	if final_evaluation:
		comparison_frame.to_csv(reports_path / "final_test_thresholds.csv", index=False)
	_plot_validation_curves(validation_tables, figure_path)
	configuration = {
		"default_threshold": DEFAULT_THRESHOLD,
		"selection_split": "validation",
		"final_evaluation_split": "test",
		"test_set_evaluated": final_evaluation,
		"random_state": random_state,
		"duplicate_policy": duplicate_policy,
		"threshold_grid": {
			"start": DEFAULT_START,
			"stop": DEFAULT_STOP,
			"step": DEFAULT_STEP,
		},
		"recall_target": recall_target,
		"precision_target": precision_target,
		"operating_points": operating_points,
		"source": display_path(source),
	}
	(reports_path / "threshold_config.json").write_text(
		json.dumps(configuration, indent=2), encoding="utf-8"
	)
	append_run_history(
		reports_path,
		{
			"command": "threshold_analysis",
			"test_set_evaluated": final_evaluation,
			"operating_points": operating_points,
		},
	)
	return {
		"configuration": configuration,
		"validation": validation_frame,
		"comparison": comparison_frame,
	}


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--data")
	parser.add_argument("--models", default="models")
	parser.add_argument("--reports", default="reports")
	parser.add_argument("--random-state", type=int, default=None)
	parser.add_argument("--recall-target", type=float, default=DEFAULT_RECALL_TARGET)
	parser.add_argument("--precision-target", type=float, default=DEFAULT_PRECISION_TARGET)
	parser.add_argument(
		"--final-evaluation",
		action="store_true",
		help="Also score the selected thresholds on the TEST split. Use only once, at the end.",
	)
	args = parser.parse_args()
	result = run_threshold_analysis(
		args.data,
		args.models,
		args.reports,
		random_state=args.random_state,
		recall_target=args.recall_target,
		precision_target=args.precision_target,
		final_evaluation=args.final_evaluation,
	)
	print(json.dumps(result["configuration"], indent=2))


if __name__ == "__main__":
	main()
