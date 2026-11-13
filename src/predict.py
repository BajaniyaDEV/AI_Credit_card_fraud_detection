"""Make a fraud prediction for one transaction."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:
	from .features import engineer_features
	from .schemas import validate_transaction
	from .thresholding import load_configured_threshold, validate_threshold
except ImportError:
	from features import engineer_features
	from schemas import validate_transaction
	from thresholding import load_configured_threshold, validate_threshold


def predict_transaction(
	transaction: dict,
	model_path: str | Path = "models/random_forest__class_weight.joblib",
	threshold: float | None = None,
	threshold_config_path: str | Path = "reports/threshold_config.json",
) -> dict:
	"""Return continuous fraud probability and threshold-based classification."""
	model_path = Path(model_path)
	if not model_path.is_absolute():
		model_path = PROJECT_ROOT / model_path
	threshold_config_path = Path(threshold_config_path)
	if not threshold_config_path.is_absolute():
		threshold_config_path = PROJECT_ROOT / threshold_config_path
	model = joblib.load(model_path)
	validated_transaction = validate_transaction(transaction)
	frame = engineer_features(pd.DataFrame([validated_transaction]))
	probability = float(model.predict_proba(frame)[:, 1][0])
	operating_threshold = (
		load_configured_threshold(model_path, threshold_config_path)
		if threshold is None
		else validate_threshold(threshold)
	)
	comparison = "at or above" if probability >= operating_threshold else "below"
	risk_factors = [
		f"Fraud probability {probability:.3f} is {comparison} the operating threshold "
		f"{operating_threshold:.2f}.",
		"Request a SHAP explanation (/explain) to see which features pushed this score.",
	]
	classification = "FRAUD" if probability >= operating_threshold else "LEGITIMATE"
	return {
		"prediction": classification,
		"final_classification": classification,
		"fraud_probability": probability,
		"threshold": operating_threshold,
		"risk_factors": risk_factors,
	}
