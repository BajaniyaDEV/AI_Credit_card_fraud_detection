from __future__ import annotations

import numpy as np
import pytest

from src.feedback_checks import (
	TABLE_THRESHOLDS,
	bootstrap_thresholds,
	compare_with_expected,
	day_labels,
	per_day_check,
	simulate_daily_capacity,
	threshold_table,
	transactions_per_day,
)


def _toy_scores():
	# 5 fraud and 15 legitimate rows with known scores.
	truth = np.array([1, 1, 1, 1, 1] + [0] * 15)
	scores = np.array([0.9, 0.5, 0.12, 0.10, 0.03] + [0.11, 0.09, 0.08] + [0.0] * 12)
	return truth, scores


def test_threshold_table_counts_and_full_volume_alerts_per_day() -> None:
	truth, scores = _toy_scores()

	table = {row["threshold"]: row for row in threshold_table(truth, scores, (0.08, 0.10), per_day_volume=1000)}

	assert TABLE_THRESHOLDS[0] == 0.04 and TABLE_THRESHOLDS[-1] == 0.15 and len(TABLE_THRESHOLDS) == 12
	assert (table[0.10]["alerts"], table[0.10]["true_positives"], table[0.10]["false_positives"]) == (5, 4, 1)
	assert (table[0.08]["alerts"], table[0.08]["true_positives"], table[0.08]["false_positives"]) == (7, 4, 3)
	# alerts / validation rows x transactions per day
	assert table[0.10]["alerts_per_day_full_volume"] == pytest.approx(5 / 20 * 1000)


def test_transactions_per_day_uses_the_time_span() -> None:
	assert transactions_per_day([0, 43_200, 172_800], 300) == pytest.approx(150)
	with pytest.raises(ValueError):
		transactions_per_day([5, 5], 2)


def test_bootstrap_is_reproducible_and_reports_probabilities() -> None:
	truth, scores = _toy_scores()

	first = bootstrap_thresholds(truth, scores, (0.10, 0.08), per_day_volume=1000, daily_capacity=300, rounds=200)
	second = bootstrap_thresholds(truth, scores, (0.10, 0.08), per_day_volume=1000, daily_capacity=300, rounds=200)

	assert first == second
	for summary in first["thresholds"].values():
		assert 0.0 <= summary["p_recall_at_least_goal"] <= 1.0
		assert 0.0 <= summary["p_alerts_per_day_above_capacity"] <= 1.0
		assert summary["false_positives_ci95"][0] <= summary["false_positives_median"] <= summary["false_positives_ci95"][1]
	# Stratified resampling keeps all 5 fraud cases; 4 of 5 = 0.8 meets the goal at 0.10.
	assert first["true_positives_needed_for_goal"] == 4
	difference = first["difference_0.08_minus_0.10"]
	assert difference["extra_true_positives_median"] == 0.0
	assert difference["extra_false_positives_median"] >= 0.0


def test_capacity_simulation_reviews_highest_scores_first() -> None:
	truth = np.array([0, 1, 0, 1, 0, 1])
	scores = np.array([0.95, 0.90, 0.30, 0.20, 0.15, 0.05])

	result = simulate_daily_capacity(truth, scores, threshold=0.10, capacity=2)

	assert result["alerts"] == 5
	assert result["reviewed"] == 2 and result["overflow"] == 3
	assert result["lowest_reviewed_score"] == 0.90
	assert (result["true_positives_reviewed"], result["false_positives_reviewed"]) == (1, 1)
	assert (result["true_positives_in_overflow"], result["false_positives_in_overflow"]) == (1, 2)


def test_per_day_check_counts_full_days_from_the_data() -> None:
	full_time = np.array([10, 20, 30, 86_399, 86_400, 90_000, 100_000, 172_000, 172_500, 172_700])
	validation_time = np.array([10, 30, 86_400, 172_000])
	truth = np.array([1, 0, 1, 0])
	scores = np.array([0.9, 0.2, 0.4, 0.05])

	result = per_day_check(truth, scores, validation_time, full_time, threshold=0.10, daily_capacity=5)

	assert list(day_labels([0, 86_399, 86_400])) == ["Day 1", "Day 1", "Day 2"]
	day1, day2 = result["days"]["Day 1"], result["days"]["Day 2"]
	assert (day1["all_rows_that_day"], day2["all_rows_that_day"]) == (4, 6)
	assert (day1["validation_rows"], day2["validation_rows"]) == (2, 2)
	assert day1["at_locked_threshold"]["true_positives"] == 1
	assert day1["at_locked_threshold"]["false_positives"] == 1
	# 2 alerts in 2 of 4 rows -> 4 alerts at full volume, within the capacity of 5.
	assert day1["capacity_simulation"]["projected_alerts_per_day_full_volume"] == pytest.approx(4)
	assert day1["capacity_simulation"]["exceeds_capacity"] is False
	# Capacity scaled to validation rows: floor(5 x 2 / 4) = 2.
	assert day1["capacity_simulation"]["capacity_scaled_to_validation_rows"] == 2


def test_expected_results_differences_are_reported() -> None:
	rows = compare_with_expected(
		{"threshold 0.10": {"alerts": 92, "true_positives": 75}},
		{"threshold 0.10": {"alerts": 92, "true_positives": 76}},
	)

	assert [row["match"] for row in rows] == [True, False]
	assert rows[1]["observed"] == 75 and rows[1]["expected"] == 76


def test_api_streamlit_and_batch_agree_without_touching_the_real_config(synthetic_transactions) -> None:
	import os
	from pathlib import Path

	from src.feedback_checks import api_streamlit_batch_agreement
	from src.schemas import RAW_TRANSACTION_COLUMNS

	reports_dir = Path(os.environ["FRAUD_REPORTS_DIR"])
	model_path = Path(os.environ["FRAUD_MODEL_PATH"])
	before = (reports_dir / "threshold_config.json").read_bytes()
	rows = synthetic_transactions[list(RAW_TRANSACTION_COLUMNS)].iloc[::20].reset_index(drop=True)

	result = api_streamlit_batch_agreement(rows, model_path, reports_dir, changed_threshold=0.6)

	assert result["all_paths_agree"] is True
	assert result["real_threshold_config_unchanged"] is True
	assert (reports_dir / "threshold_config.json").read_bytes() == before
	committed, changed = result["passes"].values()
	assert committed["configured_threshold"] == 0.25 and changed["configured_threshold"] == 0.6
	assert committed["rows"] == changed["rows"] == len(rows)
	assert changed["thresholds_used"] == {"api": [0.6], "streamlit": [0.6], "batch": [0.6]}
