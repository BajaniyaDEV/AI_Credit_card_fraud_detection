"""SHAP explanations for fitted fraud-detection pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

try:
	from .data_loader import discover_csv, load_dataset
	from .features import engineer_features
	from .preprocessing import prepare_data
	from .reproducibility import load_experiment_config
except ImportError:
	from data_loader import discover_csv, load_dataset
	from features import engineer_features
	from preprocessing import prepare_data
	from reproducibility import load_experiment_config


DEFAULT_SAMPLE_SIZE = 1000
DEFAULT_RANDOM_STATE = 42


def _load_pipeline(model_path: str | Path) -> Any:
	path = Path(model_path)
	if not path.exists():
		raise FileNotFoundError(f"Model artifact not found: {path}")
	pipeline = joblib.load(path)
	if not hasattr(pipeline, "named_steps"):
		raise ValueError("Model artifact must be a fitted pipeline with named steps.")
	if "preprocessor" not in pipeline.named_steps or "model" not in pipeline.named_steps:
		raise ValueError("Model pipeline must contain 'preprocessor' and 'model' steps.")
	return pipeline


def _dense_matrix(matrix: Any) -> np.ndarray:
	"""Convert sparse or dense transformer output to a numeric 2D array."""
	if hasattr(matrix, "toarray"):
		matrix = matrix.toarray()
	array = np.asarray(matrix, dtype=float)
	if array.ndim != 2:
		raise ValueError(f"Expected a 2D model input matrix, received shape {array.shape}.")
	return array


def _feature_names(pipeline: Any) -> list[str]:
	return [str(name) for name in pipeline.named_steps["preprocessor"].get_feature_names_out()]


def _transform(pipeline: Any, features: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
	preprocessor = pipeline.named_steps["preprocessor"]
	matrix = _dense_matrix(preprocessor.transform(features))
	names = _feature_names(pipeline)
	if matrix.shape[1] != len(names):
		raise ValueError(
			f"Transformed feature count ({matrix.shape[1]}) does not match feature names ({len(names)})."
		)
	return matrix, names


def _build_explainer(estimator: Any, background: np.ndarray | None = None) -> Any:
	"""Select a SHAP explainer compatible with the fitted estimator."""
	if isinstance(estimator, (RandomForestClassifier,)) or estimator.__class__.__module__.startswith(
		"xgboost"
	):
		return shap.TreeExplainer(estimator)
	if isinstance(estimator, LogisticRegression):
		if background is None:
			raise ValueError("A transformed background sample is required for Logistic Regression SHAP.")
		return shap.LinearExplainer(estimator, background)
	raise ValueError(f"SHAP explanation is not configured for {type(estimator).__name__}.")


def _load_validation_sample(source: str | Path, sample_size: int, random_state: int) -> pd.DataFrame:
	"""Return a class-balanced sample drawn only from the validation split.

	Using validation rows keeps the held-out test split untouched until the final
	model comparison.
	"""
	experiment = load_experiment_config()
	prepared = prepare_data(
		load_dataset(source),
		random_state=int(experiment.get("random_state", random_state)),
		duplicate_policy=experiment.get("duplicates", {}).get("policy", "group"),
	)
	features = prepared["x_validation"]
	target = prepared["y_validation"]
	half = max(1, sample_size // 2)
	fraud = features[target == 1]
	legitimate = features[target == 0]
	selected_fraud = fraud.sample(n=min(len(fraud), half), random_state=random_state)
	selected_legitimate = legitimate.sample(
		n=min(len(legitimate), sample_size - len(selected_fraud)), random_state=random_state
	)
	sample = pd.concat([selected_fraud, selected_legitimate])
	if sample.empty:
		raise ValueError("No usable rows were found for the SHAP explanation sample.")
	return sample.sample(frac=1, random_state=random_state).reset_index(drop=True)


def _fraud_output(values: Any) -> np.ndarray:
	"""Normalize SHAP binary-class output to fraud-class contributions."""
	if isinstance(values, list):
		values = values[1] if len(values) > 1 else values[0]
	array = np.asarray(values, dtype=float)
	if array.ndim == 3:
		array = array[:, :, 1]
	if array.ndim != 2:
		raise ValueError(f"Expected SHAP values with two dimensions, received shape {array.shape}.")
	return array


def _fraud_base_value(explainer: Any) -> float:
	base_value = np.asarray(explainer.expected_value, dtype=float)
	if base_value.ndim == 0:
		return float(base_value)
	return float(base_value[1] if base_value.size > 1 else base_value.flat[0])


def initialize_shap_explainer(model_path: str | Path) -> dict[str, Any]:
	"""Load a supported artifact and return its pipeline, estimator, and explainer metadata."""
	pipeline = _load_pipeline(model_path)
	estimator = pipeline.named_steps["model"]
	feature_names = _feature_names(pipeline)
	if isinstance(estimator, LogisticRegression):
		return {
			"pipeline": pipeline,
			"estimator": estimator,
			"feature_names": feature_names,
			"model_type": type(estimator).__name__,
			"requires_background": True,
		}
	explainer = _build_explainer(estimator)
	return {
		"pipeline": pipeline,
		"estimator": estimator,
		"explainer": explainer,
		"feature_names": feature_names,
		"model_type": type(estimator).__name__,
		"requires_background": False,
	}


def explain_transaction(
	transaction: dict[str, Any],
	model_path: str | Path = "models/random_forest__class_weight.joblib",
	threshold: float = 0.5,
	top_n: int = 10,
	background_data: pd.DataFrame | None = None,
) -> dict[str, Any]:
	"""Explain one transaction using SHAP contributions aligned to model features."""
	if not transaction:
		raise ValueError("transaction must contain at least one feature value")
	if not 0 <= threshold <= 1:
		raise ValueError("threshold must be between 0 and 1")
	if top_n < 1:
		raise ValueError("top_n must be at least 1")
	metadata = initialize_shap_explainer(model_path)
	pipeline = metadata["pipeline"]
	frame = engineer_features(pd.DataFrame([transaction]))
	matrix, feature_names = _transform(pipeline, frame)
	estimator = metadata["estimator"]
	if metadata["requires_background"]:
		if background_data is None or background_data.empty:
			raise ValueError("background_data is required for Logistic Regression SHAP explanations.")
		background_frame = engineer_features(background_data)
		background_matrix, _ = _transform(pipeline, background_frame)
		explainer = _build_explainer(estimator, background_matrix)
	else:
		explainer = metadata["explainer"]
	contributions = _fraud_output(explainer.shap_values(matrix))[0]
	probability = float(pipeline.predict_proba(frame)[:, 1][0])
	feature_values = matrix[0]
	rows = [
		{
			"feature": feature_name,
			"value": float(value),
			"shap_contribution": float(contribution),
			"direction": "fraud" if contribution > 0 else "legitimate",
		}
		for feature_name, value, contribution in zip(feature_names, feature_values, contributions)
	]
	positive = sorted(
		[row for row in rows if row["shap_contribution"] > 0],
		key=lambda row: row["shap_contribution"],
		reverse=True,
	)[:top_n]
	negative = sorted(
		[row for row in rows if row["shap_contribution"] < 0],
		key=lambda row: row["shap_contribution"],
	)[:top_n]
	return {
		"model": str(model_path),
		"model_type": metadata["model_type"],
		"prediction": "FRAUD" if probability >= threshold else "LEGITIMATE",
		"fraud_probability": probability,
		"threshold": threshold,
		"feature_names": feature_names,
		"feature_values": {row["feature"]: row["value"] for row in rows},
		"shap_values": {row["feature"]: row["shap_contribution"] for row in rows},
		"positive_fraud_contributors": positive,
		"negative_legitimate_contributors": negative,
		"base_value": _fraud_base_value(explainer),
	}


def generate_global_explanations(
	model_path: str | Path,
	data_path: str | Path | None = None,
	output_dir: str | Path = "reports/figures/shap",
	sample_size: int = DEFAULT_SAMPLE_SIZE,
	random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
	"""Generate SHAP global plots from a reproducible bounded post-training sample."""
	if sample_size < 1:
		raise ValueError("sample_size must be at least 1")
	source = Path(data_path) if data_path else discover_csv()
	sample = _load_validation_sample(source, sample_size, random_state)
	metadata = initialize_shap_explainer(model_path)
	features = engineer_features(sample)
	matrix, feature_names = _transform(metadata["pipeline"], features)
	if metadata["requires_background"]:
		background = matrix[: min(200, len(matrix))]
		explainer = _build_explainer(metadata["estimator"], background)
	else:
		explainer = metadata["explainer"]
	values = _fraud_output(explainer.shap_values(matrix))
	output_path = Path(output_dir)
	output_path.mkdir(parents=True, exist_ok=True)
	prefix = Path(model_path).stem
	display_data = pd.DataFrame(matrix, columns=feature_names)
	shap.summary_plot(values, display_data, show=False, max_display=min(20, len(feature_names)))
	plt.tight_layout()
	plt.savefig(output_path / f"{prefix}_summary.png", dpi=160)
	plt.close()
	shap.summary_plot(
		values,
		display_data,
		plot_type="bar",
		show=False,
		max_display=min(20, len(feature_names)),
	)
	plt.tight_layout()
	plt.savefig(output_path / f"{prefix}_feature_importance.png", dpi=160)
	plt.close()
	return {
		"model": str(model_path),
		"model_type": metadata["model_type"],
		"sample_split": "validation",
		"sample_size": len(sample),
		"feature_count": len(feature_names),
		"feature_names": feature_names,
		"output_dir": str(output_path),
	}


def save_transaction_explanation_plot(
	explanation: dict[str, Any],
	output_path: str | Path,
	title: str | None = None,
) -> None:
	"""Save a local SHAP waterfall plot from an explanation response."""
	values = np.array(list(explanation["shap_values"].values()), dtype=float)
	features = np.array(list(explanation["feature_values"].values()), dtype=float)
	names = list(explanation["shap_values"])
	shap_explanation = shap.Explanation(
		values=values,
		base_values=explanation["base_value"],
		data=features,
		feature_names=names,
	)
	shap.plots.waterfall(shap_explanation, max_display=min(20, len(names)), show=False)
	if title:
		plt.title(title)
	plt.tight_layout()
	plt.savefig(output_path, dpi=160, bbox_inches="tight")
	plt.close()
