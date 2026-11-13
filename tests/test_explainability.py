from __future__ import annotations

from pathlib import Path

import joblib
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.explainability import explain_transaction, initialize_shap_explainer
from src.features import engineer_features
from src.preprocessing import build_preprocessor, build_sampling_pipeline


def _tree_artifact(small_dataset, tmp_path: Path) -> Path:
	features = engineer_features(small_dataset.drop(columns=["Class"]))
	pipeline = build_sampling_pipeline(
		RandomForestClassifier(n_estimators=12, class_weight="balanced", random_state=42),
		build_preprocessor(features),
		"class_weight",
	)
	pipeline.fit(features, small_dataset["Class"])
	path = tmp_path / "random_forest__class_weight.joblib"
	joblib.dump(pipeline, path)
	return path


def test_shap_explainer_initialization_and_feature_alignment(small_dataset, tmp_path) -> None:
	model_path = _tree_artifact(small_dataset, tmp_path)

	metadata = initialize_shap_explainer(model_path)
	explanation = explain_transaction(
		small_dataset.drop(columns=["Class"]).iloc[1].to_dict(), model_path
	)

	assert metadata["model_type"] == "RandomForestClassifier"
	assert len(explanation["feature_names"]) == len(explanation["shap_values"])
	assert set(explanation["feature_names"]) == set(explanation["feature_values"])


def test_shap_explains_legitimate_and_fraud_direction(small_dataset, tmp_path) -> None:
	model_path = _tree_artifact(small_dataset, tmp_path)
	features = small_dataset.drop(columns=["Class"])

	legitimate = explain_transaction(features.iloc[1].to_dict(), model_path, threshold=1.0)
	fraud = explain_transaction(features.iloc[0].to_dict(), model_path, threshold=0.0)

	assert legitimate["prediction"] == "LEGITIMATE"
	assert fraud["prediction"] == "FRAUD"
	assert all(row["direction"] == "fraud" for row in fraud["positive_fraud_contributors"])
	assert all(row["direction"] == "legitimate" for row in legitimate["negative_legitimate_contributors"])


def test_shap_rejects_invalid_inputs(small_dataset, tmp_path) -> None:
	model_path = _tree_artifact(small_dataset, tmp_path)

	with pytest.raises(ValueError, match="transaction"):
		explain_transaction({}, model_path)
	with pytest.raises(ValueError, match="threshold"):
		explain_transaction(small_dataset.iloc[0].drop("Class").to_dict(), model_path, threshold=2.0)
	with pytest.raises(FileNotFoundError, match="Model artifact"):
		initialize_shap_explainer(tmp_path / "missing.joblib")
