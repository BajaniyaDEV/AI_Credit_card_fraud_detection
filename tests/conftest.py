"""Shared fixtures.

The API tests must not depend on the real (git-ignored) model artifacts or write to
the real ``data/fraud.db``. Before any test module imports ``backend.main``, this
file builds a small model, reports, and an empty SQLite database in a temporary
directory and points the backend at them through environment variables.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


TEST_THRESHOLD = 0.25
_ARTIFACT_DIR = Path(tempfile.mkdtemp(prefix="fraud-tests-"))


def _synthetic_transactions(rows: int = 240, seed: int = 7) -> pd.DataFrame:
	"""Return labelled rows with the real Time, V1-V28, Amount schema."""
	from src.schemas import RAW_TRANSACTION_COLUMNS

	rng = np.random.default_rng(seed)
	data = pd.DataFrame(rng.normal(size=(rows, len(RAW_TRANSACTION_COLUMNS))), columns=RAW_TRANSACTION_COLUMNS)
	data["Time"] = np.sort(rng.integers(0, 172_800, size=rows)).astype(float)
	data["Amount"] = rng.gamma(2.0, 40.0, size=rows).round(2)
	data["Class"] = (np.arange(rows) % 12 == 0).astype(int)
	data.loc[data["Class"] == 1, "V14"] -= 4.0
	return data


def _build_test_artifacts(root: Path) -> None:
	import joblib
	from sklearn.ensemble import RandomForestClassifier

	from src.features import engineer_features
	from src.preprocessing import build_preprocessor, build_sampling_pipeline

	models_dir = root / "models"
	reports_dir = root / "reports"
	raw_dir = root / "raw"
	for directory in (models_dir, reports_dir, raw_dir):
		directory.mkdir(parents=True, exist_ok=True)

	data = _synthetic_transactions()
	data.to_csv(raw_dir / "creditcard.csv", index=False)
	features = engineer_features(data.drop(columns=["Class"]))
	pipeline = build_sampling_pipeline(
		RandomForestClassifier(n_estimators=15, class_weight="balanced_subsample", random_state=42),
		build_preprocessor(features),
		"class_weight",
	)
	pipeline.fit(features, data["Class"])
	model_path = models_dir / "random_forest__class_weight.joblib"
	joblib.dump(pipeline, model_path)

	from src.monitoring import build_baseline

	(reports_dir / "monitoring_baseline.json").write_text(
		json.dumps(
			{
				"model": model_path.name,
				"model_stem": model_path.stem,
				"split": "train",
				**build_baseline(features, pipeline.predict_proba(features)[:, 1], TEST_THRESHOLD),
			}
		),
		encoding="utf-8",
	)
	(models_dir / "metadata.json").write_text(
		json.dumps({"target_column": "Class", "feature_columns": features.columns.tolist()}),
		encoding="utf-8",
	)
	(reports_dir / "threshold_config.json").write_text(
		json.dumps(
			{
				"default_threshold": 0.5,
				"selection_split": "validation",
				"operating_points": {model_path.name: {"objective": "f1", "threshold": TEST_THRESHOLD}},
			}
		),
		encoding="utf-8",
	)
	pd.DataFrame(
		[
			{
				"Model": model_path.stem,
				"Split": "validation",
				"threshold": threshold,
				"Precision": 0.5,
				"Recall": 0.5,
				"F1": 0.5,
				"False Positives": 1,
				"False Negatives": 1,
			}
			for threshold in (0.25, 0.5, 0.75)
		]
	).to_csv(reports_dir / "threshold_validation.csv", index=False)
	pd.DataFrame(
		[
			{
				"Model": "random_forest",
				"ImbalanceStrategy": "class_weight",
				"Precision": 0.9,
				"Recall": 0.8,
				"F1": 0.85,
				"PR-AUC": 0.8,
				"True Negatives": 100,
				"False Positives": 1,
				"False Negatives": 2,
				"True Positives": 8,
			}
		]
	).to_csv(reports_dir / "validation_comparison.csv", index=False)

	os.environ.update(
		{
			"DATABASE_URL": f"sqlite:///{(root / 'test.db').as_posix()}",
			"FRAUD_MODEL_PATH": str(model_path),
			"FRAUD_REPORTS_DIR": str(reports_dir),
			"FRAUD_METADATA_PATH": str(models_dir / "metadata.json"),
			"FRAUD_DATA_DIR": str(raw_dir),
			"FRAUD_BATCH_DIR": str(root / "batch_jobs"),
			"AUTH_REQUIRED": "false",
		}
	)


def pytest_configure(config: pytest.Config) -> None:
	_build_test_artifacts(_ARTIFACT_DIR)


def pytest_unconfigure(config: pytest.Config) -> None:
	try:
		from backend.database import engine

		engine.dispose()
	except Exception:
		pass
	shutil.rmtree(_ARTIFACT_DIR, ignore_errors=True)


@pytest.fixture
def small_dataset() -> pd.DataFrame:
	rows = []
	for index in range(60):
		rows.append(
			{
				"Time": float(index * 60),
				"Amount": float(index + 1),
				"category": "online" if index % 2 else "retail",
				"Class": 1 if index % 10 == 0 else 0,
			}
		)
	return pd.DataFrame(rows)


@pytest.fixture
def synthetic_transactions() -> pd.DataFrame:
	return _synthetic_transactions()
