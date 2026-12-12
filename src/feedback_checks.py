"""Feedback checks on the locked random forest. VALIDATION split only.

``python -m src.feedback_checks`` writes ``reports/feedback_checks.json`` with:

(a) the random forest's threshold table from 0.04 to 0.15 (alerts, TP, FP, and alerts per
    day at full volume = alerts / validation rows x transactions per day);
(b) a stratified bootstrap (2,000 rounds) comparing thresholds 0.10 and 0.08:
    P(recall >= 0.80), false-alarm interval, and P(alerts per day > the daily capacity);
(c) a per-day check (Day 1 = Time < 86,400 s, Day 2 = the rest): result at the locked
    threshold, the threshold that reaches 80% recall within each day, and a simulation of
    the daily review capacity (250 alerts/day at full volume);
(d) a sensitivity check: the random forest retrained without ``Time``, and without
    ``Time`` and ``hours_since_start_mod24``;
(e) train vs validation PR-AUC for the class-weighted random forest, XGBoost, decision
    tree and logistic regression (an overfitting check);
(f) agreement between the API, the Streamlit scoring path and the batch job on 200
    validation rows. It runs against a temporary copy of ``reports/`` in a separate
    process, so the real ``threshold_config.json`` is never modified.

The test split is created (so the split can be verified) but never scored. Results are
compared with the values the team expects, and any difference is listed in
``expected_results_check``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from io import StringIO
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

try:
	from .data_loader import discover_csv, load_dataset
	from .modeling import prepare_model_splits
	from .operating_point import (
		DEFAULT_RECALL_GOAL,
		SECONDS_PER_DAY,
		required_true_positives,
		threshold_for_recall,
		workload_metrics,
	)
	from .paths import PROJECT_ROOT
	from .preprocessing import build_preprocessor, build_sampling_pipeline
	from .reproducibility import (
		append_run_history,
		display_path,
		file_sha256,
		git_state,
		load_experiment_config,
		verify_split,
	)
	from .schemas import RAW_TRANSACTION_COLUMNS
	from .thresholding import load_configured_threshold, load_daily_alert_capacity, load_selection_lock
	from .train import build_models
except ImportError:
	from data_loader import discover_csv, load_dataset
	from modeling import prepare_model_splits
	from operating_point import (
		DEFAULT_RECALL_GOAL,
		SECONDS_PER_DAY,
		required_true_positives,
		threshold_for_recall,
		workload_metrics,
	)
	from paths import PROJECT_ROOT
	from preprocessing import build_preprocessor, build_sampling_pipeline
	from reproducibility import (
		append_run_history,
		display_path,
		file_sha256,
		git_state,
		load_experiment_config,
		verify_split,
	)
	from schemas import RAW_TRANSACTION_COLUMNS
	from thresholding import load_configured_threshold, load_daily_alert_capacity, load_selection_lock
	from train import build_models


OUTPUT_FILE = "feedback_checks.json"
TABLE_THRESHOLDS = tuple(round(value / 100, 2) for value in range(4, 16))  # 0.04 ... 0.15
COMPARISON_THRESHOLD = 0.08
DEFAULT_BOOTSTRAP_ROUNDS = 2000
DEFAULT_DAILY_ALERT_CAPACITY = 250
DEFAULT_AGREEMENT_ROWS = 200
TIME_FEATURES = ("Time", "hours_since_start_mod24")
PR_AUC_MODELS = (
	"random_forest__class_weight",
	"xgboost__class_weight",
	"decision_tree__class_weight",
	"logistic_regression__class_weight",
)
# Validation results the team expects (from the threshold analysis and earlier checks).
EXPECTED_RESULTS = {
	"threshold 0.10": {"alerts": 92, "true_positives": 76, "false_positives": 16},
	"threshold 0.08": {"alerts": 97, "true_positives": 76, "false_positives": 21},
	"Day 1 at 0.10": {"true_positives": 46, "false_positives": 9},
	"Day 2 at 0.10": {"true_positives": 30, "false_positives": 7},
}


# ---------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------

def _builtin(value: Any) -> Any:
	"""json.dumps fallback for numpy and path values."""
	if isinstance(value, np.integer):
		return int(value)
	if isinstance(value, np.floating):
		return None if math.isnan(value) else float(value)
	if isinstance(value, np.bool_):
		return bool(value)
	if isinstance(value, np.ndarray):
		return value.tolist()
	if isinstance(value, Path):
		return display_path(value)
	raise TypeError(f"Cannot serialise {type(value).__name__}")


def _interval(values: np.ndarray, confidence: float = 0.95) -> list[float]:
	tail = (1 - confidence) / 2 * 100
	low, high = np.percentile(values, [tail, 100 - tail])
	return [float(low), float(high)]


def transactions_per_day(time_seconds: Any, total_rows: int) -> float:
	"""Full-volume daily transactions: all rows divided by the days the data covers.

	Same formula as ``src.thresholding`` (284,807 rows over 172,792 s = about 142,410 a day).
	"""
	values = np.asarray(time_seconds, dtype=float)
	span_days = float(values.max() - values.min()) / SECONDS_PER_DAY
	if span_days <= 0:
		raise ValueError("Time must span more than zero seconds to compute a daily volume")
	return total_rows / span_days


def day_labels(time_seconds: Any) -> np.ndarray:
	"""Day 1 = Time < 86,400 s after the first transaction, Day 2 = the rest."""
	return np.where(np.asarray(time_seconds, dtype=float) < SECONDS_PER_DAY, "Day 1", "Day 2")


# ---------------------------------------------------------------------------------------
# (a) Threshold table
# ---------------------------------------------------------------------------------------

def threshold_table(
	y_true: Any,
	scores: Any,
	thresholds: Sequence[float] = TABLE_THRESHOLDS,
	per_day_volume: float | None = None,
) -> list[dict[str, Any]]:
	"""Alerts, TP, FP and full-volume alerts per day at each threshold."""
	rows = []
	for threshold in thresholds:
		metrics = workload_metrics(y_true, scores, threshold, per_day_volume)
		rows.append(
			{
				"threshold": float(threshold),
				"alerts": metrics["Alerts"],
				"true_positives": metrics["True Positives"],
				"false_positives": metrics["False Positives"],
				"false_negatives": metrics["False Negatives"],
				"recall": metrics["Recall"],
				"precision": metrics["Precision"],
				"alerts_per_day_full_volume": metrics.get("Alerts per day (full volume)"),
			}
		)
	return rows


# ---------------------------------------------------------------------------------------
# (b) Bootstrap of two fixed thresholds
# ---------------------------------------------------------------------------------------

def bootstrap_thresholds(
	y_true: Any,
	scores: Any,
	thresholds: Sequence[float],
	per_day_volume: float,
	daily_capacity: int = DEFAULT_DAILY_ALERT_CAPACITY,
	recall_goal: float = DEFAULT_RECALL_GOAL,
	rounds: int = DEFAULT_BOOTSTRAP_ROUNDS,
	random_state: int = 42,
) -> dict[str, Any]:
	"""Stratified, paired bootstrap of fixed thresholds on the validation split.

	Each round resamples fraud and legitimate rows separately (so every resample keeps the
	same number of fraud cases), in the same order as ``operating_point``'s bootstrap, and
	scores every threshold on the same resample.
	"""
	truth = np.asarray(y_true, dtype=int).ravel()
	values = np.asarray(scores, dtype=float).ravel()
	fraud_index = np.flatnonzero(truth == 1)
	legit_index = np.flatnonzero(truth == 0)
	needed = required_true_positives(len(fraud_index), recall_goal)
	rows = len(truth)
	rng = np.random.default_rng(random_state)
	true_positives = np.empty((len(thresholds), rounds))
	false_positives = np.empty((len(thresholds), rounds))
	for round_index in range(rounds):
		fraud_scores = values[rng.choice(fraud_index, size=len(fraud_index), replace=True)]
		legit_scores = values[rng.choice(legit_index, size=len(legit_index), replace=True)]
		for position, threshold in enumerate(thresholds):
			true_positives[position, round_index] = (fraud_scores >= threshold).sum()
			false_positives[position, round_index] = (legit_scores >= threshold).sum()

	summary: dict[str, Any] = {}
	for position, threshold in enumerate(thresholds):
		tp = true_positives[position]
		fp = false_positives[position]
		alerts = tp + fp
		per_day = alerts / rows * per_day_volume
		summary[f"{threshold:.2f}"] = {
			"threshold": float(threshold),
			"recall_median": float(np.median(tp / len(fraud_index))),
			"recall_ci95": [value / len(fraud_index) for value in _interval(tp)],
			"p_recall_at_least_goal": float((tp >= needed).mean()),
			"false_positives_median": float(np.median(fp)),
			"false_positives_ci95": _interval(fp),
			"alerts_median": float(np.median(alerts)),
			"alerts_ci95": _interval(alerts),
			"alerts_per_day_full_volume_ci95": _interval(per_day),
			"p_alerts_per_day_above_capacity": float((per_day > daily_capacity).mean()),
		}
	result: dict[str, Any] = {
		"rounds": rounds,
		"random_state": random_state,
		"stratified": True,
		"paired": True,
		"fraud_cases": int(len(fraud_index)),
		"recall_goal": recall_goal,
		"true_positives_needed_for_goal": needed,
		"daily_alert_capacity": daily_capacity,
		"transactions_per_day_full_volume": per_day_volume,
		"thresholds": summary,
	}
	if len(thresholds) == 2:
		extra_tp = true_positives[1] - true_positives[0]
		extra_fp = false_positives[1] - false_positives[0]
		result[f"difference_{thresholds[1]:.2f}_minus_{thresholds[0]:.2f}"] = {
			"extra_true_positives_median": float(np.median(extra_tp)),
			"extra_true_positives_ci95": _interval(extra_tp),
			"p_catches_more_fraud": float((extra_tp > 0).mean()),
			"extra_false_positives_median": float(np.median(extra_fp)),
			"extra_false_positives_ci95": _interval(extra_fp),
		}
	return result


# ---------------------------------------------------------------------------------------
# (c) Per-day check and daily capacity simulation
# ---------------------------------------------------------------------------------------

def simulate_daily_capacity(
	y_true: Any,
	scores: Any,
	threshold: float,
	capacity: int,
) -> dict[str, Any]:
	"""Flag every score >= threshold; review the highest scores up to ``capacity``.

	The rest go to the overflow queue. Ties are broken by row order (stable sort).
	"""
	truth = np.asarray(y_true, dtype=int).ravel()
	values = np.asarray(scores, dtype=float).ravel()
	flagged = np.flatnonzero(values >= threshold)
	order = flagged[np.argsort(-values[flagged], kind="stable")]
	reviewed, overflow = order[:capacity], order[capacity:]
	fraud_total = int(truth.sum())
	return {
		"capacity": int(capacity),
		"alerts": int(len(order)),
		"reviewed": int(len(reviewed)),
		"overflow": int(len(overflow)),
		"true_positives_reviewed": int(truth[reviewed].sum()),
		"false_positives_reviewed": int(len(reviewed) - truth[reviewed].sum()),
		"true_positives_in_overflow": int(truth[overflow].sum()),
		"false_positives_in_overflow": int(len(overflow) - truth[overflow].sum()),
		"recall_reviewed": truth[reviewed].sum() / fraud_total if fraud_total else None,
		"lowest_reviewed_score": float(values[reviewed[-1]]) if len(reviewed) else None,
	}


def per_day_check(
	y_true: Any,
	scores: Any,
	validation_time: Any,
	full_time: Any,
	threshold: float,
	daily_capacity: int = DEFAULT_DAILY_ALERT_CAPACITY,
	recall_goal: float = DEFAULT_RECALL_GOAL,
) -> dict[str, Any]:
	"""Split validation by day and check the threshold and the capacity within each day.

	Full-day row counts come from the whole dataset (``full_time``), never from constants.
	The capacity applies at full volume, so within the validation rows of a day it is
	scaled down by (validation rows that day / all rows that day) and rounded down.
	"""
	truth = np.asarray(y_true, dtype=int).ravel()
	values = np.asarray(scores, dtype=float).ravel()
	validation_days = day_labels(validation_time)
	full_days = day_labels(full_time)
	result: dict[str, Any] = {
		"definition": "Day 1 = Time < 86,400 s since the first transaction; Day 2 = the rest",
		"threshold": float(threshold),
		"daily_alert_capacity_full_volume": int(daily_capacity),
		"recall_goal": recall_goal,
		"days": {},
	}
	for day in ("Day 1", "Day 2"):
		mask = validation_days == day
		day_truth, day_scores = truth[mask], values[mask]
		validation_rows = int(mask.sum())
		full_rows = int((full_days == day).sum())
		scale = full_rows / validation_rows if validation_rows else float("nan")
		at_threshold = workload_metrics(day_truth, day_scores, threshold)
		entry: dict[str, Any] = {
			"all_rows_that_day": full_rows,
			"validation_rows": validation_rows,
			"validation_fraud": int(day_truth.sum()),
			"at_locked_threshold": {
				"alerts": at_threshold["Alerts"],
				"true_positives": at_threshold["True Positives"],
				"false_positives": at_threshold["False Positives"],
				"recall": at_threshold["Recall"],
				"projected_alerts_per_day_full_volume": at_threshold["Alerts"] * scale,
			},
		}
		if day_truth.sum():
			goal_threshold = threshold_for_recall(day_truth, day_scores, recall_goal)
			at_goal = workload_metrics(day_truth, day_scores, goal_threshold)
			entry["threshold_for_recall_goal"] = {
				"threshold": goal_threshold,
				"alerts": at_goal["Alerts"],
				"true_positives": at_goal["True Positives"],
				"false_positives": at_goal["False Positives"],
				"recall": at_goal["Recall"],
				"projected_alerts_per_day_full_volume": at_goal["Alerts"] * scale,
			}
		scaled_capacity = int(math.floor(daily_capacity * validation_rows / full_rows)) if full_rows else 0
		simulation = simulate_daily_capacity(day_truth, day_scores, threshold, scaled_capacity)
		projected = at_threshold["Alerts"] * scale
		entry["capacity_simulation"] = {
			**simulation,
			"capacity_scaled_to_validation_rows": scaled_capacity,
			"projected_alerts_per_day_full_volume": projected,
			"projected_overflow_per_day_full_volume": max(0.0, projected - daily_capacity),
			"exceeds_capacity": projected > daily_capacity,
		}
		result["days"][day] = entry
	return result


# ---------------------------------------------------------------------------------------
# (d) Sensitivity to the time features, (e) train vs validation PR-AUC
# ---------------------------------------------------------------------------------------

def _goal_summary(y_true: Any, scores: Any, threshold: float, recall_goal: float) -> dict[str, Any]:
	goal_threshold = threshold_for_recall(y_true, scores, recall_goal)
	at_goal = workload_metrics(y_true, scores, goal_threshold)
	at_threshold = workload_metrics(y_true, scores, threshold)
	return {
		"pr_auc": float(average_precision_score(y_true, scores)),
		"threshold_for_recall_goal": goal_threshold,
		"false_positives_at_recall_goal": at_goal["False Positives"],
		"alerts_at_recall_goal": at_goal["Alerts"],
		f"at_threshold_{threshold:.2f}": {
			"alerts": at_threshold["Alerts"],
			"true_positives": at_threshold["True Positives"],
			"false_positives": at_threshold["False Positives"],
			"recall": at_threshold["Recall"],
		},
	}


def retrain_random_forest(
	x_train: pd.DataFrame,
	y_train: pd.Series,
	x_validation: pd.DataFrame,
	drop_columns: Sequence[str] = (),
	random_state: int = 42,
) -> np.ndarray:
	"""Fit the deployed random forest recipe (same hyperparameters) and score validation."""
	train = x_train.drop(columns=list(drop_columns))
	validation = x_validation.drop(columns=list(drop_columns))
	estimator = build_models("class_weight", random_state, y_train)["random_forest"]
	pipeline = build_sampling_pipeline(estimator, build_preprocessor(train), "class_weight", random_state)
	pipeline.fit(train, y_train)
	return pipeline.predict_proba(validation)[:, 1]


def time_feature_sensitivity(
	prepared: dict[str, Any],
	locked_scores: np.ndarray,
	threshold: float,
	recall_goal: float = DEFAULT_RECALL_GOAL,
	random_state: int = 42,
) -> dict[str, Any]:
	y_validation = np.asarray(prepared["y_validation"], dtype=int)
	variants = {
		"locked model (all features)": None,
		"retrained, all features (control for retraining noise)": (),
		"retrained without Time": ("Time",),
		"retrained without Time and hours_since_start_mod24": TIME_FEATURES,
	}
	results: dict[str, Any] = {}
	for label, dropped in variants.items():
		if dropped is None:
			scores = locked_scores
		else:
			scores = retrain_random_forest(
				prepared["x_train"], prepared["y_train"], prepared["x_validation"], dropped, random_state
			)
		results[label] = {
			"dropped_features": list(dropped or ()),
			**_goal_summary(y_validation, scores, threshold, recall_goal),
		}
	return {
		"model": "random_forest, class_weight (same hyperparameters as the deployed model)",
		"note": "Retrained models are fitted on the training split and scored on validation only; they are not saved.",
		"variants": results,
	}


def train_validation_pr_auc(
	models_dir: Path,
	prepared: dict[str, Any],
	names: Sequence[str] = PR_AUC_MODELS,
) -> list[dict[str, Any]]:
	"""In-sample (train) vs validation PR-AUC for each saved model; a large gap means overfitting."""
	rows = []
	for name in names:
		path = models_dir / f"{name}.joblib"
		if not path.is_file():
			rows.append({"model": name, "available": False})
			continue
		model = joblib.load(path)
		train_ap = average_precision_score(prepared["y_train"], model.predict_proba(prepared["x_train"])[:, 1])
		validation_ap = average_precision_score(
			prepared["y_validation"], model.predict_proba(prepared["x_validation"])[:, 1]
		)
		rows.append(
			{
				"model": name,
				"available": True,
				"train_pr_auc": float(train_ap),
				"validation_pr_auc": float(validation_ap),
				"gap": float(train_ap - validation_ap),
			}
		)
	return rows


# ---------------------------------------------------------------------------------------
# (f) API vs Streamlit vs batch agreement
# ---------------------------------------------------------------------------------------

def select_agreement_rows(
	x_validation: pd.DataFrame,
	y_validation: Any,
	scores: Any,
	rows: int = DEFAULT_AGREEMENT_ROWS,
	random_state: int = 42,
) -> pd.DataFrame:
	"""Pick validation rows that exercise both decisions and the region near the threshold.

	A quarter are fraud cases, a quarter are the highest-scoring legitimate rows (where a
	tiny numeric difference could flip a decision) and the rest are random legitimate rows.
	"""
	truth = np.asarray(y_validation, dtype=int)
	values = np.asarray(scores, dtype=float)
	rng = np.random.default_rng(random_state)
	fraud = np.flatnonzero(truth == 1)
	legit = np.flatnonzero(truth == 0)
	fraud_take = min(len(fraud), rows // 4)
	high_take = min(len(legit), rows // 4)
	chosen_fraud = rng.choice(fraud, size=fraud_take, replace=False)
	high_legit = legit[np.argsort(-values[legit], kind="stable")[:high_take]]
	remaining = np.setdiff1d(legit, high_legit)
	random_legit = rng.choice(remaining, size=min(len(remaining), rows - fraud_take - high_take), replace=False)
	positions = np.sort(np.concatenate([chosen_fraud, high_legit, random_legit]))
	return x_validation.iloc[positions][list(RAW_TRANSACTION_COLUMNS)].reset_index(drop=True)


def api_streamlit_batch_agreement(
	rows: pd.DataFrame,
	model_path: Path,
	reports_dir: Path,
	changed_threshold: float = 0.5,
	workdir: Path | None = None,
) -> dict[str, Any]:
	"""Score the same rows through the API, the Streamlit path and a batch job.

	Runs in a separate Python process whose ``FRAUD_REPORTS_DIR`` points to a TEMPORARY
	copy of ``reports_dir`` (and whose database and batch folder are temporary), so the
	real ``threshold_config.json`` and ``data/fraud.db`` are never touched. The second
	pass changes the threshold in the temporary copy to check that all three paths follow
	the same configuration file.
	"""
	real_config = reports_dir / "threshold_config.json"
	before = file_sha256(real_config)
	owned = workdir is None
	workdir = Path(tempfile.mkdtemp(prefix="feedback-agreement-")) if owned else workdir
	try:
		temp_reports = workdir / "reports"
		temp_reports.mkdir(parents=True, exist_ok=True)
		for name in ("threshold_config.json", "threshold_validation.csv", "validation_comparison.csv", "monitoring_baseline.json"):
			if (reports_dir / name).is_file():
				shutil.copy2(reports_dir / name, temp_reports / name)
		rows_path = workdir / "rows.csv"
		rows.to_csv(rows_path, index=False)
		spec = {
			"rows_csv": str(rows_path),
			"model_path": str(model_path),
			"changed_threshold": changed_threshold,
			"output": str(workdir / "agreement.json"),
		}
		spec_path = workdir / "spec.json"
		spec_path.write_text(json.dumps(spec), encoding="utf-8")
		environment = {
			**os.environ,
			"FRAUD_REPORTS_DIR": str(temp_reports),
			"FRAUD_MODEL_PATH": str(model_path),
			"DATABASE_URL": f"sqlite:///{(workdir / 'agreement.db').as_posix()}",
			"FRAUD_BATCH_DIR": str(workdir / "batch_jobs"),
			"AUTH_REQUIRED": "false",
		}
		completed = subprocess.run(
			[sys.executable, "-m", "src.feedback_checks", "--agreement-worker", str(spec_path)],
			cwd=PROJECT_ROOT,
			env=environment,
			capture_output=True,
			text=True,
		)
		if completed.returncode != 0:
			raise RuntimeError(f"Agreement worker failed:\n{completed.stderr[-4000:]}")
		result = json.loads((workdir / "agreement.json").read_text(encoding="utf-8"))
	finally:
		if owned:
			shutil.rmtree(workdir, ignore_errors=True)
	result["real_threshold_config_unchanged"] = file_sha256(real_config) == before
	result["all_paths_agree"] = all(
		pass_result["decisions_agree"] and pass_result["max_probability_difference"] <= 1e-12
		and pass_result["all_paths_use_configured_threshold"]
		for pass_result in result["passes"].values()
	)
	return result


def _agreement_worker(spec_path: Path) -> None:
	"""Runs inside the subprocess started by ``api_streamlit_batch_agreement``."""
	from fastapi.testclient import TestClient

	from backend.main import THRESHOLD_CONFIG_PATH, app
	from src.predict import predict_transaction

	spec = json.loads(spec_path.read_text(encoding="utf-8"))
	rows = pd.read_csv(spec["rows_csv"])
	records = [{column: float(value) for column, value in row.items()} for row in rows.to_dict(orient="records")]
	model_path = Path(spec["model_path"])
	csv_bytes = rows.to_csv(index=False).encode("utf-8")

	def score_all(expected_threshold: float) -> dict[str, Any]:
		with TestClient(app) as client:
			api = []
			for record in records:
				response = client.post("/predict", json=record)
				response.raise_for_status()
				api.append(response.json())
			# The Streamlit app scores with src.predict.predict_transaction (app/app.py).
			streamlit = [predict_transaction(record, model_path) for record in records]
			created = client.post("/predict/batch/jobs", files={"file": ("rows.csv", csv_bytes, "text/csv")})
			created.raise_for_status()
			job_id = created.json()["job_id"]
			status = client.get(f"/predict/batch/jobs/{job_id}").json()
			if status.get("status") != "completed":
				raise RuntimeError(f"Batch job did not complete: {status}")
			batch = pd.read_csv(StringIO(client.get(f"/predict/batch/jobs/{job_id}/download").text))
		api_probability = np.array([item["fraud_probability"] for item in api])
		streamlit_probability = np.array([item["fraud_probability"] for item in streamlit])
		batch_probability = batch["fraud_probability"].to_numpy(dtype=float)
		api_decision = np.array([item["prediction"] for item in api])
		streamlit_decision = np.array([item["prediction"] for item in streamlit])
		batch_decision = batch["prediction"].to_numpy()
		thresholds = {
			"api": sorted({item["threshold"] for item in api}),
			"streamlit": sorted({item["threshold"] for item in streamlit}),
			"batch": sorted(set(batch["threshold"].astype(float))),
		}
		difference = max(
			np.abs(api_probability - streamlit_probability).max(),
			np.abs(api_probability - batch_probability).max(),
		)
		return {
			"rows": len(records),
			"configured_threshold": expected_threshold,
			"thresholds_used": thresholds,
			"all_paths_use_configured_threshold": all(values == [expected_threshold] for values in thresholds.values()),
			"fraud_decisions": {
				"api": int((api_decision == "FRAUD").sum()),
				"streamlit": int((streamlit_decision == "FRAUD").sum()),
				"batch": int((batch_decision == "FRAUD").sum()),
			},
			"decisions_agree": bool((api_decision == streamlit_decision).all() and (api_decision == batch_decision).all()),
			"max_probability_difference": float(difference),
		}

	config_path = Path(THRESHOLD_CONFIG_PATH)
	model_key = model_path.name
	passes = {"temporary copy of the committed config": score_all(load_configured_threshold(model_path, config_path))}
	configuration = json.loads(config_path.read_text(encoding="utf-8"))
	configuration.setdefault("operating_points", {}).setdefault(model_key, {})["threshold"] = spec["changed_threshold"]
	config_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
	passes[f"temporary copy with the threshold changed to {spec['changed_threshold']}"] = score_all(
		float(spec["changed_threshold"])
	)
	output = {
		"method": (
			"Separate process; FRAUD_REPORTS_DIR points to a temporary copy of reports/. API = POST "
			"/predict, Streamlit = src.predict.predict_transaction as called by app/app.py, batch = "
			"POST /predict/batch/jobs and the downloaded CSV."
		),
		"passes": passes,
	}
	Path(spec["output"]).write_text(json.dumps(output, indent=2, default=_builtin), encoding="utf-8")


# ---------------------------------------------------------------------------------------
# Expected-results comparison and the full run
# ---------------------------------------------------------------------------------------

def compare_with_expected(observed: dict[str, dict[str, int]], expected: dict[str, dict[str, int]] = EXPECTED_RESULTS) -> list[dict[str, Any]]:
	"""List every expected count next to the observed one."""
	rows = []
	for check, values in expected.items():
		for key, expected_value in values.items():
			actual = observed.get(check, {}).get(key)
			rows.append(
				{
					"check": check,
					"quantity": key,
					"expected": expected_value,
					"observed": actual,
					"match": actual == expected_value,
				}
			)
	return rows


def run_feedback_checks(
	data_path: str | Path | None = None,
	models_dir: str | Path = "models",
	reports_dir: str | Path = "reports",
	output_path: str | Path | None = None,
	bootstrap_rounds: int = DEFAULT_BOOTSTRAP_ROUNDS,
	daily_capacity: int | None = None,
	agreement_rows: int = DEFAULT_AGREEMENT_ROWS,
	skip_sensitivity: bool = False,
	skip_agreement: bool = False,
) -> dict[str, Any]:
	models_path = Path(models_dir)
	reports_path = Path(reports_dir)
	source = Path(data_path) if data_path else discover_csv()
	data = load_dataset(source)
	experiment = load_experiment_config(reports_path)
	random_state = int(experiment.get("random_state", 42))
	duplicate_policy = experiment.get("duplicates", {}).get("policy", "group")
	prepared = prepare_model_splits(data, random_state=random_state, duplicate_policy=duplicate_policy)
	verify_split(prepared, experiment)

	lock = load_selection_lock(reports_path) or {}
	model_name = lock.get("model", "random_forest__class_weight.joblib")
	model_path = models_path / model_name
	config_path = reports_path / "threshold_config.json"
	threshold = load_configured_threshold(model_path, config_path)
	if lock and float(lock.get("threshold", threshold)) != threshold:
		raise RuntimeError("threshold_config.json and final_model_selection.json disagree on the threshold")
	if daily_capacity is None:
		daily_capacity = load_daily_alert_capacity(config_path)
	model_sha = file_sha256(model_path)
	model = joblib.load(model_path)
	y_validation = np.asarray(prepared["y_validation"], dtype=int)
	scores = model.predict_proba(prepared["x_validation"])[:, 1]
	per_day_volume = transactions_per_day(data["Time"], len(data))
	validation_time = prepared["x_validation"]["Time"].to_numpy()

	table = threshold_table(y_validation, scores, TABLE_THRESHOLDS, per_day_volume)
	bootstrap = bootstrap_thresholds(
		y_validation,
		scores,
		(threshold, COMPARISON_THRESHOLD),
		per_day_volume,
		daily_capacity,
		rounds=bootstrap_rounds,
		random_state=random_state,
	)
	days = per_day_check(y_validation, scores, validation_time, data["Time"].to_numpy(), threshold, daily_capacity)

	by_threshold = {row["threshold"]: row for row in table}
	observed = {
		"threshold 0.10": {key: by_threshold[0.10][key] for key in ("alerts", "true_positives", "false_positives")},
		"threshold 0.08": {key: by_threshold[0.08][key] for key in ("alerts", "true_positives", "false_positives")},
		"Day 1 at 0.10": {
			"true_positives": days["days"]["Day 1"]["at_locked_threshold"]["true_positives"],
			"false_positives": days["days"]["Day 1"]["at_locked_threshold"]["false_positives"],
		},
		"Day 2 at 0.10": {
			"true_positives": days["days"]["Day 2"]["at_locked_threshold"]["true_positives"],
			"false_positives": days["days"]["Day 2"]["at_locked_threshold"]["false_positives"],
		},
	}
	expected_check = compare_with_expected(observed)

	result: dict[str, Any] = {
		"command": "python -m src.feedback_checks",
		"generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
		"split": "validation",
		"test_split_scored": False,
		"source": display_path(source),
		"source_sha256": file_sha256(source),
		"split_fingerprint": experiment.get("split", {}).get("fingerprint"),
		"random_state": random_state,
		"model": model_name,
		"model_sha256": model_sha,
		"model_matches_locked_sha256": lock.get("model_sha256") == model_sha if lock else None,
		"locked_threshold": threshold,
		"validation_rows": int(len(y_validation)),
		"validation_fraud": int(y_validation.sum()),
		"full_volume": {
			"dataset_rows": int(len(data)),
			"time_span_days": float(data["Time"].max() - data["Time"].min()) / SECONDS_PER_DAY,
			"transactions_per_day": per_day_volume,
			"alerts_per_day_formula": "alerts / validation rows x transactions per day",
		},
		"daily_alert_capacity": daily_capacity,
		"a_threshold_table": table,
		"b_bootstrap_0_10_vs_0_08": bootstrap,
		"c_per_day": days,
	}
	if not skip_sensitivity:
		result["d_time_feature_sensitivity"] = time_feature_sensitivity(prepared, scores, threshold, random_state=random_state)
		result["e_train_vs_validation_pr_auc"] = train_validation_pr_auc(models_path, prepared)
	if not skip_agreement:
		rows = select_agreement_rows(prepared["x_validation"], y_validation, scores, agreement_rows, random_state)
		result["f_api_streamlit_batch_agreement"] = api_streamlit_batch_agreement(rows, model_path, reports_path)
	result["expected_results_check"] = expected_check
	result["all_expected_results_match"] = all(row["match"] for row in expected_check)
	result["git"] = git_state()

	destination = Path(output_path) if output_path else reports_path / OUTPUT_FILE
	destination.write_text(json.dumps(result, indent=2, default=_builtin), encoding="utf-8")
	append_run_history(
		reports_path,
		{
			"command": "feedback_checks",
			"test_set_evaluated": False,
			"model": model_name,
			"locked_threshold": threshold,
			"all_expected_results_match": result["all_expected_results_match"],
			"output": display_path(destination),
		},
	)
	return result


def main(argv: list[str] | None = None) -> None:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--data")
	parser.add_argument("--models", default="models")
	parser.add_argument("--reports", default="reports")
	parser.add_argument("--output", help="Defaults to <reports>/feedback_checks.json")
	parser.add_argument("--bootstrap-rounds", type=int, default=DEFAULT_BOOTSTRAP_ROUNDS)
	parser.add_argument("--daily-capacity", type=int, default=None, help="Alerts analysts can review per day (default: daily_alert_capacity in threshold_config.json)")
	parser.add_argument("--agreement-rows", type=int, default=DEFAULT_AGREEMENT_ROWS)
	parser.add_argument("--skip-sensitivity", action="store_true", help="Skip (d) and (e), which retrain/score extra models")
	parser.add_argument("--skip-agreement", action="store_true", help="Skip (f), the API/Streamlit/batch agreement check")
	parser.add_argument("--agreement-worker", help=argparse.SUPPRESS)
	args = parser.parse_args(argv)
	if args.agreement_worker:
		_agreement_worker(Path(args.agreement_worker))
		return
	result = run_feedback_checks(
		args.data,
		args.models,
		args.reports,
		args.output,
		bootstrap_rounds=args.bootstrap_rounds,
		daily_capacity=args.daily_capacity,
		agreement_rows=args.agreement_rows,
		skip_sensitivity=args.skip_sensitivity,
		skip_agreement=args.skip_agreement,
	)
	for row in result["expected_results_check"]:
		flag = "ok " if row["match"] else "DIFF"
		print(f"[{flag}] {row['check']:<16} {row['quantity']:<16} expected {row['expected']:>4}  observed {row['observed']}")
	if "f_api_streamlit_batch_agreement" in result:
		agreement = result["f_api_streamlit_batch_agreement"]
		print(f"API / Streamlit / batch agree: {agreement['all_paths_agree']}; real threshold_config.json unchanged: {agreement['real_threshold_config_unchanged']}")
	print(f"Wrote {display_path(Path(args.output) if args.output else Path(args.reports) / OUTPUT_FILE)}")


if __name__ == "__main__":
	main()
