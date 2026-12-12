from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.paths import PROJECT_ROOT, configured_model_path, configured_threshold_config_path
from src.predict import predict_transaction
from src.schemas import RAW_TRANSACTION_COLUMNS


TRANSACTION = {column: 0.0 for column in RAW_TRANSACTION_COLUMNS}

# Runs in a fresh process, because the API reads FRAUD_REPORTS_DIR when it starts.
WORKER = r"""
import json
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from backend.main import app
from src.schemas import RAW_TRANSACTION_COLUMNS

transaction = {column: 0.0 for column in RAW_TRANSACTION_COLUMNS}
with TestClient(app) as client:
    api_model = client.get("/model").json()["threshold"]
    api_predict = client.post("/predict", json=transaction).json()["threshold"]

streamlit = AppTest.from_file("app/app.py", default_timeout=120)
streamlit.run()
streamlit.radio[0].set_value("Enter values").run()
streamlit.button[0].click().run()
metrics = {metric.label: metric.value for metric in streamlit.metric}
print(json.dumps({
    "api_model": api_model,
    "api_predict": api_predict,
    "streamlit": float(metrics["Operating threshold"]),
    "streamlit_errors": [str(item.value) for item in streamlit.exception] + [str(item.value) for item in streamlit.error],
}))
"""


def _reports_copy(destination: Path, threshold: float) -> Path:
	shutil.copytree(os.environ["FRAUD_REPORTS_DIR"], destination)
	config_path = destination / "threshold_config.json"
	configuration = json.loads(config_path.read_text(encoding="utf-8"))
	model_name = Path(os.environ["FRAUD_MODEL_PATH"]).name
	configuration["operating_points"][model_name]["threshold"] = threshold
	config_path.write_text(json.dumps(configuration), encoding="utf-8")
	return destination


def test_helper_resolves_environment_paths(monkeypatch, tmp_path) -> None:
	monkeypatch.setenv("FRAUD_REPORTS_DIR", "custom_reports")
	assert configured_threshold_config_path() == PROJECT_ROOT / "custom_reports" / "threshold_config.json"
	monkeypatch.setenv("FRAUD_REPORTS_DIR", str(tmp_path))
	assert configured_threshold_config_path() == tmp_path / "threshold_config.json"
	monkeypatch.setenv("FRAUD_REPORTS_DIR", "")
	assert configured_threshold_config_path() == PROJECT_ROOT / "reports" / "threshold_config.json"
	monkeypatch.delenv("FRAUD_MODEL_PATH")
	assert configured_model_path() == PROJECT_ROOT / "models" / "random_forest__class_weight.joblib"


def test_predict_default_follows_fraud_reports_dir(monkeypatch, tmp_path) -> None:
	first = _reports_copy(tmp_path / "first", 0.31)
	second = _reports_copy(tmp_path / "second", 0.62)

	monkeypatch.setenv("FRAUD_REPORTS_DIR", str(first))
	assert predict_transaction(TRANSACTION)["threshold"] == 0.31
	monkeypatch.setenv("FRAUD_REPORTS_DIR", str(second))
	assert predict_transaction(TRANSACTION)["threshold"] == 0.62


@pytest.mark.parametrize("threshold", [0.31, 0.62])
def test_api_and_streamlit_use_the_same_threshold_file(tmp_path, threshold) -> None:
	reports = _reports_copy(tmp_path / "reports", threshold)
	environment = {
		**os.environ,
		"FRAUD_REPORTS_DIR": str(reports),
		"DATABASE_URL": f"sqlite:///{(tmp_path / 'paths.db').as_posix()}",
		"FRAUD_BATCH_DIR": str(tmp_path / "batch_jobs"),
	}
	completed = subprocess.run(
		[sys.executable, "-c", WORKER], cwd=PROJECT_ROOT, env=environment, capture_output=True, text=True, timeout=300
	)
	assert completed.returncode == 0, completed.stderr[-3000:]
	result = json.loads(completed.stdout.strip().splitlines()[-1])

	assert result["streamlit_errors"] == []
	assert result["api_model"] == result["api_predict"] == result["streamlit"] == threshold
