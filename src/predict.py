"""Make a fraud prediction for one transaction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

try:
	from .features import engineer_features
	from .paths import PROJECT_ROOT, configured_model_path, configured_threshold_config_path
	from .schemas import validate_transaction
	from .thresholding import load_configured_threshold, validate_threshold
except ImportError:
	from features import engineer_features
	from paths import PROJECT_ROOT, configured_model_path, configured_threshold_config_path
	from schemas import validate_transaction
	from thresholding import load_configured_threshold, validate_threshold


@lru_cache(maxsize=8)
def _load_model_version(path: str, modified_ns: int, size: int):
	return joblib.load(path)


def load_model(model_path: str | Path):
	"""Load a model pipeline once and reuse it until the file on disk changes."""
	stat = Path(model_path).stat()
	return _load_model_version(str(model_path), stat.st_mtime_ns, stat.st_size)


def _from_project_root(path: str | Path) -> Path:
	path = Path(path)
	return path if path.is_absolute() else PROJECT_ROOT / path


def predict_transaction(
	transaction: dict,
	model_path: str | Path | None = None,
	threshold: float | None = None,
	threshold_config_path: str | Path | None = None,
) -> dict:
	"""Return continuous fraud probability and threshold-based classification.

	By default the model and the threshold configuration come from ``src.paths``
	(``FRAUD_MODEL_PATH`` and ``FRAUD_REPORTS_DIR``), exactly like the API, so the
	Streamlit app and the API always apply the same threshold.
	"""
	model_path = configured_model_path() if model_path is None else _from_project_root(model_path)
	threshold_config_path = (
		configured_threshold_config_path()
		if threshold_config_path is None
		else _from_project_root(threshold_config_path)
	)
	model = load_model(model_path)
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
