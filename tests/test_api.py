from fastapi.testclient import TestClient
from io import BytesIO

from backend.main import app
from src.schemas import RAW_TRANSACTION_COLUMNS


def test_api_health_and_metadata() -> None:
	with TestClient(app) as client:
		root = client.get("/")
		health = client.get("/health")
		metadata = client.get("/metadata")

	assert root.status_code == 200
	assert root.json()["docs"] == "/docs"
	assert health.status_code == 200
	assert health.json()["model_available"] is True
	assert metadata.status_code == 200
	assert metadata.json()["target_column"] == "Class"


def test_api_prediction_history_and_review() -> None:
	transaction = {column: 0.0 for column in RAW_TRANSACTION_COLUMNS}
	with TestClient(app) as client:
		response = client.post("/predict", json=transaction)
		assert response.status_code == 200, response.text
		prediction_id = response.json()["prediction_id"]

		history = client.get("/predictions")
		review = client.post(
			f"/predictions/{prediction_id}/review",
			json={"status": "UNDER_REVIEW", "notes": "Initial analyst review"},
		)

	assert history.status_code == 200
	assert any(item["prediction_id"] == prediction_id for item in history.json())
	assert review.status_code == 200
	assert review.json()["status"] == "UNDER_REVIEW"


def test_api_real_samples_and_threshold_analysis() -> None:
	with TestClient(app) as client:
		samples = client.get("/samples")
		thresholds = client.get("/threshold-analysis")

	assert samples.status_code in {200, 404}
	if samples.status_code == 200:
		assert samples.json()["legitimate"]["known_dataset_example"] is True
		assert samples.json()["fraud"]["source_label"] == "FRAUD"
		assert "Class" not in samples.json()["fraud"]
	assert thresholds.status_code == 200
	assert thresholds.json()["selection_split"] == "validation"
	assert thresholds.json()["active_threshold"] == 0.25
	assert thresholds.json()["rows"]


def test_api_csv_batch_prediction_rejects_target_column() -> None:
	valid = ",".join(RAW_TRANSACTION_COLUMNS) + "\n" + ",".join(["0"] * len(RAW_TRANSACTION_COLUMNS)) + "\n"
	with TestClient(app) as client:
		response = client.post(
			"/predict/batch/csv",
			files={"file": ("batch.csv", BytesIO(valid.encode()), "text/csv")},
		)
		with_class = client.post(
			"/predict/batch/csv",
			files={"file": ("labeled.csv", BytesIO(valid.replace("Amount", "Amount,Class").replace("\n0\n", "\n0,0\n").encode()), "text/csv")},
		)

	assert response.status_code == 200
	assert response.json()["count"] == 1
	assert with_class.status_code == 422


def test_api_background_batch_job_lifecycle() -> None:
	valid = ",".join(RAW_TRANSACTION_COLUMNS) + "\n" + ",".join(["0"] * len(RAW_TRANSACTION_COLUMNS)) + "\n"
	with TestClient(app) as client:
		created = client.post(
			"/predict/batch/jobs",
			files={"file": ("batch.csv", BytesIO(valid.encode()), "text/csv")},
		)
		job_id = created.json()["job_id"]
		status = client.get(f"/predict/batch/jobs/{job_id}")
		download = client.get(f"/predict/batch/jobs/{job_id}/download")

	assert created.status_code == 202
	assert status.status_code == 200
	assert status.json()["status"] == "completed"
	assert download.status_code == 200
	assert "transaction_id" in download.text

def test_api_model_name_and_metrics_come_from_configuration() -> None:
	with TestClient(app) as client:
		model = client.get("/model")
		metrics = client.get("/metrics")

	assert model.status_code == 200
	assert model.json()["model_name"] == "Random Forest"
	assert model.json()["threshold"] == 0.25
	assert metrics.status_code == 200
	assert metrics.json()["split"] == "validation"


def test_health_explains_a_missing_model_and_scoring_returns_503(monkeypatch, tmp_path) -> None:
	import backend.main as backend

	monkeypatch.setattr(backend, "MODEL_PATH", tmp_path / "random_forest__class_weight.joblib")
	transaction = {column: 0.0 for column in RAW_TRANSACTION_COLUMNS}
	with TestClient(app) as client:
		health = client.get("/health")
		prediction = client.post("/predict", json=transaction)
		model = client.get("/model")

	assert health.status_code == 200
	assert health.json()["model_available"] is False
	assert health.json()["status"] == "degraded"
	assert "scripts/bootstrap.py" in health.json()["message"]
	assert prediction.status_code == 503
	assert "scripts/bootstrap.py" in prediction.json()["detail"]
	# Endpoints that do not need the model file keep working.
	assert model.status_code == 200
