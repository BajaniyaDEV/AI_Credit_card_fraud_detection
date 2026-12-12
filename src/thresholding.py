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
	from .operating_point import (
		DEFAULT_ALERT_BUDGET,
		DEFAULT_BOOTSTRAP_ROUNDS,
		DEFAULT_RECALL_GOAL,
		SECONDS_PER_DAY,
		compare_models,
	)
	from .reproducibility import (
		append_run_history,
		display_path,
		file_sha256,
		git_state,
		load_experiment_config,
		verify_split,
	)
except ImportError:
	from data_loader import discover_csv, load_dataset
	from modeling import evaluate_predictions, prepare_model_splits
	from operating_point import (
		DEFAULT_ALERT_BUDGET,
		DEFAULT_BOOTSTRAP_ROUNDS,
		DEFAULT_RECALL_GOAL,
		SECONDS_PER_DAY,
		compare_models,
	)
	from reproducibility import (
		append_run_history,
		display_path,
		file_sha256,
		git_state,
		load_experiment_config,
		verify_split,
	)


DEFAULT_THRESHOLD = 0.5
DEFAULT_START = 0.05
DEFAULT_STOP = 0.99
DEFAULT_STEP = 0.01
DEFAULT_RECALL_TARGET = 0.90
DEFAULT_PRECISION_TARGET = 0.80
SELECTION_LOCK_FILE = "final_model_selection.json"
FINAL_RESULT_FILE = "final_test_result.json"
# Alerts the analysts can review per calendar day. Every transaction at or above the
# locked threshold is still flagged; when a day has more alerts than this, the highest
# scores are reviewed and the rest go to an overflow queue. It never changes a threshold.
DEFAULT_DAILY_ALERT_CAPACITY = 250


def discover_models(models_dir: str | Path) -> tuple[str, ...]:
	"""Return every saved model pipeline (the preprocessing artifact is not a model)."""
	return tuple(
		path.name
		for path in sorted(Path(models_dir).glob("*.joblib"))
		if path.name != "preprocessing.joblib"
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


def load_daily_alert_capacity(config_path: str | Path = "reports/threshold_config.json") -> int:
	"""Load ``daily_alert_capacity`` (alerts reviewed per day), falling back to 250."""
	path = Path(config_path)
	if not path.exists():
		return DEFAULT_DAILY_ALERT_CAPACITY
	configuration = json.loads(path.read_text(encoding="utf-8"))
	value = configuration.get("daily_alert_capacity", DEFAULT_DAILY_ALERT_CAPACITY)
	if isinstance(value, bool) or not isinstance(value, int) or value < 1:
		raise ValueError("daily_alert_capacity must be a positive whole number")
	return value


def _plot_operating_points(
	validation_scores: dict[str, np.ndarray],
	y_validation: np.ndarray,
	comparison: dict[str, Any],
	recall_goal: float,
	output_dir: str | Path,
) -> None:
	"""Workload curve (false alarms vs recall) and false alarms at the shared goal."""
	output_path = Path(output_dir)
	output_path.mkdir(parents=True, exist_ok=True)
	truth = np.asarray(y_validation, dtype=int)
	fraud_total = int(truth.sum())

	figure, axis = plt.subplots(figsize=(9, 6))
	for label, scores in validation_scores.items():
		order = np.argsort(-scores, kind="stable")
		caught = np.cumsum(truth[order])
		false_alarms = np.cumsum(1 - truth[order])
		axis.step(caught / fraud_total, np.maximum(false_alarms, 0.8), where="post", label=label)
	axis.axvline(recall_goal, color="black", linestyle="--", linewidth=1, label=f"Recall goal {recall_goal:.2f}")
	axis.set_yscale("log")
	axis.set(
		title=f"Validation false alarms needed for each recall level ({fraud_total} fraud cases)",
		xlabel="Recall (share of validation fraud caught)",
		ylabel="False alarms (log scale)",
		xlim=(0.4, 1.0),
	)
	axis.grid(alpha=0.25, which="both")
	axis.legend(fontsize=8)
	figure.tight_layout()
	figure.savefig(output_path / "false_alarms_vs_recall.png", dpi=160)
	plt.close(figure)

	table = comparison["table"]
	goal = table[table["Operating goal"].str.startswith("recall")].sort_values("False Positives")
	figure, axis = plt.subplots(figsize=(9, 5))
	positions = np.arange(len(goal))
	values = goal["False Positives"].to_numpy(dtype=float)
	low = goal["False alarms bootstrap low"].to_numpy(dtype=float)
	high = goal["False alarms bootstrap high"].to_numpy(dtype=float)
	errors = np.vstack([np.clip(values - low, 0, None), np.clip(high - values, 0, None)])
	axis.barh(positions, np.maximum(values, 0.8), xerr=errors, color="#4C78A8", capsize=3)
	axis.set_yticks(positions, goal["Model"])
	axis.invert_yaxis()
	axis.set_xscale("log")
	axis.set(
		title=f"False alarms at each model's recall >= {recall_goal:.2f} threshold\n(validation, 95% stratified bootstrap interval at that threshold)",
		xlabel="False alarms (log scale)",
	)
	axis.grid(alpha=0.25, axis="x", which="both")
	figure.tight_layout()
	figure.savefig(output_path / "false_alarms_at_recall_goal.png", dpi=160)
	plt.close(figure)


def load_selection_lock(reports_dir: str | Path = "reports") -> dict[str, Any] | None:
	path = Path(reports_dir) / SELECTION_LOCK_FILE
	if not path.is_file():
		return None
	return json.loads(path.read_text(encoding="utf-8"))


def write_selection_lock(
	reports_dir: str | Path,
	selection: dict[str, Any],
	allow_relock: bool = False,
) -> Path:
	"""Record the chosen model and threshold BEFORE the test split is scored.

	Once the final test result exists the lock is frozen: changing the selection after
	seeing test scores would turn the test set into another validation set.
	"""
	reports_path = Path(reports_dir)
	path = reports_path / SELECTION_LOCK_FILE
	if (reports_path / FINAL_RESULT_FILE).is_file() and not allow_relock:
		raise RuntimeError(
			f"{FINAL_RESULT_FILE} already exists, so the model selection is frozen. "
			"Pass --allow-relock only if you will report the change and the extra test exposure."
		)
	previous = load_selection_lock(reports_path)
	record = {**selection, "relocked_after_test": bool(allow_relock and (reports_path / FINAL_RESULT_FILE).is_file())}
	if previous and previous.get("relocked_after_test"):
		record["relocked_after_test"] = True
	path.write_text(json.dumps(record, indent=2), encoding="utf-8")
	return path


def run_threshold_analysis(
	data_path: str | Path | None = None,
	models_dir: str | Path = "models",
	reports_dir: str | Path = "reports",
	model_names: tuple[str, ...] | None = None,
	random_state: int | None = None,
	recall_target: float = DEFAULT_RECALL_TARGET,
	precision_target: float = DEFAULT_PRECISION_TARGET,
	recall_goal: float = DEFAULT_RECALL_GOAL,
	alert_budget: int = DEFAULT_ALERT_BUDGET,
	bootstrap_rounds: int = DEFAULT_BOOTSTRAP_ROUNDS,
	allow_relock: bool = False,
) -> dict[str, Any]:
	"""Compare every saved model on the VALIDATION split under one shared operating goal.

	The test split is never scored here; see ``src.final_evaluation`` for the one-time
	final test run of the locked selection.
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
	model_names = model_names or discover_models(models_path)
	if not model_names:
		raise FileNotFoundError(f"No model artifacts found in {models_path}")
	figure_path = reports_path / "figures" / "threshold"
	figure_path.mkdir(parents=True, exist_ok=True)
	y_validation = np.asarray(prepared["y_validation"], dtype=int)

	# Workload is also expressed per day at the full dataset's volume.
	time_span_days = float(data["Time"].max() - data["Time"].min()) / SECONDS_PER_DAY if "Time" in data else 0.0
	transactions_per_day = len(data) / time_span_days if time_span_days > 0 else None

	validation_tables: dict[str, pd.DataFrame] = {}
	validation_scores: dict[str, np.ndarray] = {}
	validation_rows: list[dict[str, Any]] = []
	f1_points: dict[str, dict[str, Any]] = {}

	for model_name in model_names:
		model_path = models_path / model_name
		if not model_path.exists():
			raise FileNotFoundError(f"Required threshold model artifact not found: {model_path}")
		model = joblib.load(model_path)
		validation_probabilities = model.predict_proba(prepared["x_validation"])[:, 1]
		label = model_path.stem
		validation_scores[label] = validation_probabilities
		validation_table = evaluate_thresholds(y_validation, validation_probabilities)
		validation_tables[label] = validation_table
		for row in validation_table.to_dict(orient="records"):
			validation_rows.append({"Model": label, "Split": "validation", **row})
		for objective in ("f1", "high_recall", "precision"):
			point = select_threshold(
				validation_table,
				objective,
				recall_target=recall_target,
				precision_target=precision_target,
			)
			if objective == "f1":
				f1_points[label] = point
			validation_rows.append({"Model": label, "Split": "validation_selection", **point})

	comparison = compare_models(
		y_validation,
		validation_scores,
		recall_target=recall_goal,
		alert_budget=alert_budget,
		transactions_per_day=transactions_per_day,
		rounds=bootstrap_rounds,
		random_state=random_state,
	)
	comparison_table = comparison["table"]
	comparison_table.insert(1, "Split", "validation")
	comparison_table.to_csv(reports_path / "operating_point_comparison.csv", index=False)

	operating_points: dict[str, dict[str, Any]] = {}
	goal_rows = comparison_table[comparison_table["Operating goal"].str.startswith("recall")]
	for row in goal_rows.to_dict(orient="records"):
		label = row["Model"]
		if int(row["Alerts"]) == len(y_validation):
			# Too few distinct scores: the goal would flag every transaction, which is not
			# a usable operating point for the app, so keep the F1 threshold instead.
			operating_points[f"{label}.joblib"] = {
				"objective": "f1 (recall goal reachable only by flagging everything)",
				"threshold": f1_points[label]["threshold"],
				"validation_recall": f1_points[label]["Recall"],
				"validation_precision": f1_points[label]["Precision"],
				"validation_false_positives": int(f1_points[label]["False Positives"]),
				"validation_alerts": int(
					f1_points[label]["False Positives"] + f1_points[label]["True Positives"]
				),
				"f1_threshold_for_reference": f1_points[label]["threshold"],
			}
			continue
		operating_points[f"{label}.joblib"] = {
			"objective": f"recall>={recall_goal:.2f}_fewest_alerts",
			"threshold": float(row["threshold"]),
			"validation_recall": row["Recall"],
			"validation_precision": row["Precision"],
			"validation_false_positives": int(row["False Positives"]),
			"validation_alerts": int(row["Alerts"]),
			"f1_threshold_for_reference": f1_points[label]["threshold"],
		}

	validation_frame = pd.DataFrame(validation_rows)
	validation_frame.to_csv(reports_path / "threshold_validation.csv", index=False)
	_plot_validation_curves(validation_tables, figure_path)
	_plot_operating_points(validation_scores, y_validation, comparison, recall_goal, figure_path)

	bootstrap = comparison["bootstrap"]
	uncertainty = {
		"split": "validation",
		"validation_rows": int(len(y_validation)),
		"validation_fraud_cases": int(y_validation.sum()),
		"one_fraud_case_equals_recall_points": round(100 / int(y_validation.sum()), 2),
		"recall_goal": recall_goal,
		"alert_budget": alert_budget,
		"transactions_per_day_full_volume": transactions_per_day,
		"best_model": comparison["best_model"],
		"runner_up": comparison["runner_up"],
		"ranking_by_false_alarms_at_goal": comparison["ranking"],
		"bootstrap": bootstrap,
		"pairwise_false_alarm_difference_vs_best": comparison["pairwise_vs_best"],
		"note": (
			"Bootstrap is stratified (fraud and legitimate rows resampled separately) and paired "
			"(same resample for every model). 'False alarms at goal' re-selects the threshold "
			"inside each resample, so it includes threshold-selection noise."
		),
	}
	(reports_path / "operating_point_uncertainty.json").write_text(
		json.dumps(uncertainty, indent=2), encoding="utf-8"
	)

	best_label = comparison["best_model"]
	best_row = goal_rows[goal_rows["Model"] == best_label].iloc[0]
	selection = {
		"locked_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
		"selection_split": "validation",
		"selection_rule": (
			f"Among all {len(model_names)} trained models, the one needing the fewest validation "
			f"false alarms to reach recall >= {recall_goal:.2f}; its threshold is the highest score "
			"that meets that recall on validation."
		),
		"model": f"{best_label}.joblib",
		"model_sha256": file_sha256(models_path / f"{best_label}.joblib"),
		"threshold": float(best_row["threshold"]),
		"recall_goal": recall_goal,
		"validation": {
			"recall": float(best_row["Recall"]),
			"precision": float(best_row["Precision"]),
			"true_positives": int(best_row["True Positives"]),
			"false_positives": int(best_row["False Positives"]),
			"alerts": int(best_row["Alerts"]),
		},
		"share_of_bootstrap_rounds_cheapest": bootstrap["models"][best_label]["share_of_rounds_cheapest"],
		"split_fingerprint": experiment.get("split", {}).get("fingerprint"),
		"git": git_state(),
		"test_exposure_disclosure": (
			"An earlier version of the pipeline printed test-set scores during development. "
			"Those scores were discarded and were not used to choose any model or threshold; "
			"this selection was made on the validation split only and locked before the final "
			"test run. Because the test set was seen before, the final test result may still "
			"be slightly optimistic and is reported with that caveat."
		),
	}
	write_selection_lock(reports_path, selection, allow_relock=allow_relock)

	# Keep the review capacity across re-runs; it is an operations setting, not a result.
	daily_alert_capacity = load_daily_alert_capacity(reports_path / "threshold_config.json")
	configuration = {
		"default_threshold": DEFAULT_THRESHOLD,
		"selection_split": "validation",
		"final_evaluation_split": "test",
		"test_set_evaluated": (reports_path / FINAL_RESULT_FILE).is_file(),
		"random_state": random_state,
		"duplicate_policy": duplicate_policy,
		"threshold_grid": {
			"start": DEFAULT_START,
			"stop": DEFAULT_STOP,
			"step": DEFAULT_STEP,
		},
		"operating_goal": {
			"rule": f"recall >= {recall_goal:.2f} on validation with the fewest alerts",
			"recall_goal": recall_goal,
			"alert_budget_for_comparison": alert_budget,
		},
		"recall_target": recall_target,
		"precision_target": precision_target,
		"daily_alert_capacity": daily_alert_capacity,
		"selected_model": f"{best_label}.joblib",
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
			"test_set_evaluated": False,
			"recall_goal": recall_goal,
			"selected_model": f"{best_label}.joblib",
			"selected_threshold": float(best_row["threshold"]),
			"ranking": comparison["ranking"],
		},
	)
	return {
		"configuration": configuration,
		"validation": validation_frame,
		"comparison": comparison_table,
		"uncertainty": uncertainty,
		"selection": selection,
	}


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--data")
	parser.add_argument("--models", default="models")
	parser.add_argument("--reports", default="reports")
	parser.add_argument("--random-state", type=int, default=None)
	parser.add_argument("--recall-target", type=float, default=DEFAULT_RECALL_TARGET)
	parser.add_argument("--precision-target", type=float, default=DEFAULT_PRECISION_TARGET)
	parser.add_argument("--recall-goal", type=float, default=DEFAULT_RECALL_GOAL,
		help="Shared operating goal: minimum validation recall (default 0.80).")
	parser.add_argument("--alert-budget", type=int, default=DEFAULT_ALERT_BUDGET,
		help="Secondary comparison: maximum validation alerts (default 100).")
	parser.add_argument("--bootstrap-rounds", type=int, default=DEFAULT_BOOTSTRAP_ROUNDS)
	parser.add_argument("--allow-relock", action="store_true",
		help="Change the locked selection even though the final test result exists.")
	args = parser.parse_args()
	result = run_threshold_analysis(
		args.data,
		args.models,
		args.reports,
		random_state=args.random_state,
		recall_target=args.recall_target,
		precision_target=args.precision_target,
		recall_goal=args.recall_goal,
		alert_budget=args.alert_budget,
		bootstrap_rounds=args.bootstrap_rounds,
		allow_relock=args.allow_relock,
	)
	columns = ["Model", "threshold", "Alerts", "True Positives", "False Positives", "Recall", "Precision"]
	goal = result["comparison"]
	print(goal[goal["Operating goal"].str.startswith("recall")][columns].sort_values("False Positives").to_string(index=False))
	print(f"\nSelected (locked): {result['selection']['model']} at threshold {result['selection']['threshold']:.4f}")


if __name__ == "__main__":
	main()
