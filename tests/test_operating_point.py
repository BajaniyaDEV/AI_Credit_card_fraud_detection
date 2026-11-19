from __future__ import annotations

import json

import numpy as np
import pytest

from src.final_evaluation import check_final_run_allowed
from src.operating_point import (
	bootstrap_operating_points,
	compare_models,
	required_true_positives,
	threshold_for_alert_budget,
	threshold_for_recall,
	wilson_interval,
	workload_metrics,
)
from src.thresholding import FINAL_RESULT_FILE, SELECTION_LOCK_FILE, write_selection_lock


def test_required_true_positives_handles_float_rounding() -> None:
	assert required_true_positives(95, 0.80) == 76
	assert required_true_positives(10, 0.85) == 9
	with pytest.raises(ValueError):
		required_true_positives(0, 0.8)


def test_threshold_for_recall_is_the_cheapest_threshold_meeting_the_goal() -> None:
	truth = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0])
	scores = np.array([0.9, 0.8, 0.6, 0.2, 0.7, 0.5, 0.3, 0.1, 0.05])
	threshold = threshold_for_recall(truth, scores, 0.75)
	metrics = workload_metrics(truth, scores, threshold)

	assert threshold == 0.6
	assert metrics["Recall"] == 0.75
	assert metrics["False Positives"] == 1
	# Any higher threshold misses the goal.
	assert workload_metrics(truth, scores, 0.61)["Recall"] < 0.75


def test_alert_budget_never_exceeds_budget_even_with_ties() -> None:
	scores = np.array([0.9, 0.8, 0.8, 0.8, 0.3, 0.1])
	assert (scores >= threshold_for_alert_budget(scores, 2)).sum() == 1
	assert (scores >= threshold_for_alert_budget(scores, 4)).sum() == 4
	assert (scores >= threshold_for_alert_budget(scores, 100)).sum() == 6


def test_wilson_interval_matches_known_value() -> None:
	low, high = wilson_interval(74, 95)
	assert low == pytest.approx(0.6855, abs=1e-3)
	assert high == pytest.approx(0.8506, abs=1e-3)
	assert wilson_interval(0, 10)[0] == 0.0


def test_bootstrap_is_reproducible_and_keeps_fraud_count() -> None:
	rng = np.random.default_rng(0)
	truth = np.r_[np.ones(20, dtype=int), np.zeros(500, dtype=int)]
	strong = np.r_[rng.uniform(0.6, 1.0, 20), rng.uniform(0.0, 0.7, 500)]
	weak = np.r_[rng.uniform(0.3, 1.0, 20), rng.uniform(0.0, 0.9, 500)]
	scores = {"strong": strong, "weak": weak}
	thresholds = {name: threshold_for_recall(truth, values, 0.8) for name, values in scores.items()}

	first = bootstrap_operating_points(truth, scores, thresholds, rounds=200, random_state=1)
	second = bootstrap_operating_points(truth, scores, thresholds, rounds=200, random_state=1)

	assert first["models"] == second["models"]
	assert first["fraud_cases"] == 20
	shares = sum(model["share_of_rounds_cheapest"] for model in first["models"].values())
	assert shares == pytest.approx(1.0)
	assert first["models"]["strong"]["share_of_rounds_cheapest"] > 0.5


def test_compare_models_ranks_by_false_alarms_at_shared_goal() -> None:
	truth = np.r_[np.ones(10, dtype=int), np.zeros(200, dtype=int)]
	good = np.r_[np.linspace(0.9, 0.5, 10), np.linspace(0.6, 0.0, 200)]
	poor = np.r_[np.linspace(0.9, 0.2, 10), np.linspace(0.8, 0.0, 200)]
	result = compare_models(truth, {"good": good, "poor": poor}, recall_target=0.8, alert_budget=15, rounds=50)

	assert result["best_model"] == "good"
	goals = set(result["table"]["Operating goal"])
	assert {"recall >= 0.80, fewest alerts", "at most 15 alerts", "default threshold 0.5"} == goals
	goal_rows = result["table"][result["table"]["Operating goal"].str.startswith("recall")]
	assert (goal_rows["Recall"] >= 0.8).all()


def test_final_test_run_requires_flag_lock_and_runs_once(tmp_path) -> None:
	with pytest.raises(ValueError, match="final evaluation"):
		check_final_run_allowed(tmp_path, final_evaluation=False, allow_rerun=False)
	with pytest.raises(FileNotFoundError, match="locked selection"):
		check_final_run_allowed(tmp_path, final_evaluation=True, allow_rerun=False)

	write_selection_lock(tmp_path, {"model": "m.joblib", "threshold": 0.3})
	assert check_final_run_allowed(tmp_path, True, False)["threshold"] == 0.3

	(tmp_path / FINAL_RESULT_FILE).write_text("{}", encoding="utf-8")
	with pytest.raises(RuntimeError, match="already exists"):
		check_final_run_allowed(tmp_path, True, False)
	# After the test run the selection is frozen unless the change is declared.
	with pytest.raises(RuntimeError, match="frozen"):
		write_selection_lock(tmp_path, {"model": "other.joblib", "threshold": 0.5})
	write_selection_lock(tmp_path, {"model": "other.joblib", "threshold": 0.5}, allow_relock=True)
	lock = json.loads((tmp_path / SELECTION_LOCK_FILE).read_text(encoding="utf-8"))
	assert lock["relocked_after_test"] is True
