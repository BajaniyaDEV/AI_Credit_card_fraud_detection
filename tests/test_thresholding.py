from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.thresholding import (
	calculate_threshold_metrics,
	classify_probabilities,
	evaluate_thresholds,
	load_configured_threshold,
	select_threshold,
	validate_threshold,
)


def test_threshold_boundaries_use_greater_than_or_equal() -> None:
	assert classify_probabilities([0.5, 0.49], 0.5).tolist() == [1, 0]
	metrics = calculate_threshold_metrics([0, 1], [0.5, 0.5], 0.5)
	assert metrics["True Positives"] == 1
	assert metrics["False Positives"] == 1


def test_threshold_metrics_and_selection_are_reproducible() -> None:
	truth = [0, 0, 1, 1]
	probabilities = [0.1, 0.4, 0.6, 0.9]
	metrics = evaluate_thresholds(truth, probabilities, thresholds=[0.5, 0.7])
	selected = select_threshold(metrics, "f1")

	assert list(metrics["threshold"]) == [0.5, 0.7]
	assert selected["threshold"] in {0.5, 0.7}
	assert metrics["PR-AUC"].nunique() == 1


def test_invalid_threshold_inputs_raise() -> None:
	with pytest.raises(ValueError, match="between 0 and 1"):
		validate_threshold(-0.1)
	with pytest.raises(ValueError, match="one-dimensional"):
		classify_probabilities(np.array([[0.5]]))
	with pytest.raises(ValueError, match="same length"):
		calculate_threshold_metrics([0], [0.1, 0.2], 0.5)


def test_threshold_config_falls_back_and_loads_model_value(tmp_path) -> None:
	config_path = tmp_path / "threshold_config.json"
	config_path.write_text(
		'{"default_threshold": 0.5, "operating_points": '
		'{"random_forest__class_weight.joblib": {"threshold": 0.37}}}',
		encoding="utf-8",
	)

	assert load_configured_threshold("models/random_forest__class_weight.joblib", config_path) == 0.37
	assert load_configured_threshold("models/unknown.joblib", config_path) == 0.5
