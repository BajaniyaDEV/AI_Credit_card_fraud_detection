"""One place that resolves the model, reports and data paths from environment variables.

The API (``backend/main.py``), the Streamlit app (``app/app.py``), ``src.predict`` and
``scripts/bootstrap.py`` all call these helpers, so they read the same model file and the
same ``threshold_config.json``. Relative values are resolved against the project root,
so the result does not depend on the current working directory.

Environment variables (all optional):

* ``FRAUD_MODEL_PATH``  - approved model artifact
  (default ``models/random_forest__class_weight.joblib``)
* ``FRAUD_REPORTS_DIR`` - folder with ``threshold_config.json`` and the other reports
  (default ``reports``)
* ``FRAUD_DATA_DIR``    - folder with the labelled ``creditcard.csv`` (default ``data/raw``)

The functions read the environment each time they are called, so a process that sets a
variable before calling them gets the new value.
"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = "models/random_forest__class_weight.joblib"
DEFAULT_REPORTS_DIR = "reports"
DEFAULT_DATA_DIR = "data/raw"
THRESHOLD_CONFIG_FILE = "threshold_config.json"


def project_path(variable: str, default: str | Path) -> Path:
	"""Resolve a path from an environment variable, relative to the project root.

	An unset or empty variable falls back to ``default``.
	"""
	path = Path(os.getenv(variable) or str(default))
	return path if path.is_absolute() else PROJECT_ROOT / path


def configured_model_path() -> Path:
	"""The approved model artifact used by the API and, by default, by the Streamlit app."""
	return project_path("FRAUD_MODEL_PATH", DEFAULT_MODEL_PATH)


def configured_reports_dir() -> Path:
	"""The reports folder that holds ``threshold_config.json``."""
	return project_path("FRAUD_REPORTS_DIR", DEFAULT_REPORTS_DIR)


def configured_threshold_config_path() -> Path:
	"""The threshold configuration every scoring path must read."""
	return configured_reports_dir() / THRESHOLD_CONFIG_FILE


def configured_data_dir() -> Path:
	"""The folder with the labelled source dataset."""
	return project_path("FRAUD_DATA_DIR", DEFAULT_DATA_DIR)
