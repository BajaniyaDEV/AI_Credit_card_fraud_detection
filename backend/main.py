"""HTTP API for the approved fraud-detection model."""

from __future__ import annotations

import json
import os
import csv
import uuid
import hashlib
import hmac
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import select

from backend.database import (
	AuditEvent,
	FraudCase,
	ModelRegistryEntry,
	PredictionRecord,
	SessionLocal,
	initialize_database,
	save_prediction,
)
from backend.schemas import (
	BatchPredictionRequest,
	ExplanationResponse,
	LoginRequest,
	MetricsResponse,
	ModelResponse,
	PredictionResponse,
	ReviewRequest,
	ReviewResponse,
	TransactionRequest,
)
from src.explainability import explain_transaction
from src.data_loader import discover_csv
from src.features import engineer_features
from src.schemas import RAW_TRANSACTION_COLUMNS, validate_transaction_frame
from src.thresholding import load_configured_threshold
from src.predict import predict_transaction


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _project_path(variable: str, default: str) -> Path:
	"""Resolve a path from an environment variable, relative to the project root."""
	path = Path(os.getenv(variable, default))
	return path if path.is_absolute() else PROJECT_ROOT / path


MODEL_PATH = _project_path("FRAUD_MODEL_PATH", "models/random_forest__class_weight.joblib")
REPORTS_DIR = _project_path("FRAUD_REPORTS_DIR", "reports")
THRESHOLD_CONFIG_PATH = REPORTS_DIR / "threshold_config.json"
THRESHOLD_VALIDATION_PATH = REPORTS_DIR / "threshold_validation.csv"
# Dashboard metrics come from the validation split; the test split is reserved for
# the final model comparison.
METRICS_PATH = REPORTS_DIR / "validation_comparison.csv"
METADATA_PATH = _project_path("FRAUD_METADATA_PATH", "models/metadata.json")
SAMPLE_DATA_DIR = _project_path("FRAUD_DATA_DIR", "data/raw")
MODEL_VERSION = os.getenv("FRAUD_MODEL_VERSION", "v1")
BATCH_MAX_ROWS = int(os.getenv("BATCH_MAX_ROWS", "0"))
BATCH_JOB_DIR = _project_path("FRAUD_BATCH_DIR", "data/processed/batch_jobs")
MODEL_DISPLAY_NAMES = {
	"logistic_regression": "Logistic Regression",
	"decision_tree": "Decision Tree",
	"random_forest": "Random Forest",
	"xgboost": "XGBoost",
}
BATCH_JOBS: dict[str, dict[str, object]] = {}
AUTH_REQUIRED = os.getenv("AUTH_REQUIRED", "false").lower() == "true"
AUTH_SECRET = os.getenv("AUTH_SECRET", "local-development-secret")
USERS = {
	"analyst": ("analyst", os.getenv("ANALYST_PASSWORD", "analyst-local")),
	"admin": ("admin", os.getenv("ADMIN_PASSWORD", "admin-local")),
}


def _token(username: str, role: str) -> str:
	return hmac.new(AUTH_SECRET.encode(), f"{username}:{role}".encode(), hashlib.sha256).hexdigest()


def current_user(authorization: str | None = Header(default=None)) -> dict[str, str]:
	if not AUTH_REQUIRED and not authorization:
		return {"username": "local", "role": "admin"}
	if not authorization or not authorization.startswith("Bearer "):
		raise HTTPException(status_code=401, detail="Authentication required.")
	raw = authorization.removeprefix("Bearer ")
	for username, (role, password) in USERS.items():
		if hmac.compare_digest(raw, _token(username, role)):
			return {"username": username, "role": role}
	raise HTTPException(status_code=401, detail="Invalid authentication token.")


def require_admin(user: dict[str, str] = Depends(current_user)) -> dict[str, str]:
	if user["role"] != "admin":
		raise HTTPException(status_code=403, detail="Administrator role required.")
	return user


def _model_display_name() -> str:
	family = MODEL_PATH.stem.split("__")[0]
	return MODEL_DISPLAY_NAMES.get(family, family.replace("_", " ").title())


def _model_strategy() -> str:
	parts = MODEL_PATH.stem.split("__")
	return parts[1].replace("_", " ") if len(parts) > 1 else "configured"


def _risk_level(probability: float, threshold: float) -> str:
	"""Project-defined risk bands; these are not banking or regulatory categories."""
	medium_boundary = min(threshold, 0.5)
	if probability >= threshold:
		return "HIGH"
	if probability >= medium_boundary * 0.4:
		return "MEDIUM"
	return "LOW"

@asynccontextmanager
async def lifespan(_app: FastAPI):
	initialize_database()
	yield


app = FastAPI(
	title="Credit Card Fraud Detection API",
	version="1.0.0",
	description="Scores transactions with the approved fraud-detection model.",
	lifespan=lifespan,
)
allowed_origins = [
	origin.strip()
	for origin in os.getenv(
		"FRONTEND_ORIGINS", "http://localhost:3000,http://localhost:3001"
	).split(",")
	if origin.strip()
]
app.add_middleware(
	CORSMiddleware,
	allow_origins=allowed_origins,
	allow_credentials=True,
	allow_methods=["GET", "POST", "PATCH"],
	allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
	"""Provide a discoverable entry point for people opening the API URL."""
	return {
		"service": "Credit Card Fraud Detection API",
		"status": "running",
		"docs": "/docs",
		"health": "/health",
	}


@app.post("/auth/login")
def login(request: LoginRequest) -> dict[str, str]:
	"""Issue a short-lived-style signed local token for the configured demo user."""
	identity = USERS.get(request.username)
	if identity is None or not hmac.compare_digest(request.password, identity[1]):
		raise HTTPException(status_code=401, detail="Invalid username or password.")
	return {"access_token": _token(request.username, identity[0]), "token_type": "bearer", "role": identity[0]}


def _prediction_response(transaction: dict[str, float]) -> PredictionResponse:
	try:
		result = predict_transaction(transaction, MODEL_PATH, threshold_config_path=THRESHOLD_CONFIG_PATH)
	except (OSError, ValueError, KeyError, RuntimeError) as error:
		raise HTTPException(status_code=422, detail=str(error)) from error
	with SessionLocal() as session:
		record = save_prediction(session, transaction, result, MODEL_PATH.stem)
		session.add(AuditEvent(action="PREDICTION_CREATED", prediction_id=record.id))
		session.commit()
	risk_level = _risk_level(result["fraud_probability"], result["threshold"])
	return PredictionResponse(
		**result,
		model_name=MODEL_PATH.stem,
		model_version=MODEL_VERSION,
		prediction_id=record.id,
		transaction_id=f"txn_{record.id:06d}",
		risk_level=risk_level,
		timestamp=record.created_at,
	)


@app.get("/health")
def health() -> dict[str, str | bool]:
	"""Report whether the configured model is available."""
	return {
		"status": "ok" if MODEL_PATH.is_file() else "degraded",
		"model_available": MODEL_PATH.is_file(),
	}


@app.get("/metadata")
def metadata() -> dict:
	"""Return model and input metadata for frontend clients."""
	if not METADATA_PATH.is_file():
		raise HTTPException(status_code=404, detail="Model metadata is not available.")
	return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def _load_dataset_sample(target: int) -> dict[str, object]:
	"""Return one real labeled row without exposing the target as an input feature."""
	try:
		source = discover_csv(SAMPLE_DATA_DIR)
	except (FileNotFoundError, ValueError) as error:
		raise HTTPException(status_code=404, detail=f"Demo samples are unavailable: {error}") from error
	header = pd.read_csv(source, nrows=0)
	if "Class" not in header.columns:
		raise HTTPException(
			status_code=404,
			detail="Labeled demo samples are unavailable because the dataset has no Class column.",
		)
	for chunk in pd.read_csv(source, chunksize=50_000):
		matches = chunk.loc[chunk["Class"].astype(int) == target, list(RAW_TRANSACTION_COLUMNS)]
		if not matches.empty:
			row = matches.iloc[0]
			return {
				**{column: float(row[column]) for column in RAW_TRANSACTION_COLUMNS},
				"known_dataset_example": True,
				"source_label": "FRAUD" if target else "LEGITIMATE",
			}
	raise HTTPException(status_code=404, detail="Requested dataset sample is unavailable.")


@app.get("/samples")
def samples() -> dict[str, dict[str, object]]:
	"""Return real legitimate and fraud examples for safe demonstrations."""
	return {"legitimate": _load_dataset_sample(0), "fraud": _load_dataset_sample(1)}


@app.get("/threshold-analysis")
def threshold_analysis() -> dict[str, object]:
	"""Return validation-only threshold curves for what-if analysis."""
	if not THRESHOLD_VALIDATION_PATH.is_file():
		raise HTTPException(status_code=404, detail="Threshold analysis is not available.")
	rows = pd.read_csv(THRESHOLD_VALIDATION_PATH)
	active_rows = rows[(rows["Model"] == MODEL_PATH.stem) & (rows["Split"] == "validation")]
	columns = ["threshold", "Precision", "Recall", "F1", "False Positives", "False Negatives"]
	return {
		"model": MODEL_PATH.stem,
		"active_threshold": load_configured_threshold(MODEL_PATH, THRESHOLD_CONFIG_PATH),
		"selection_split": "validation",
		"rows": active_rows[columns].to_dict(orient="records"),
	}


@app.get("/model", response_model=ModelResponse)
def model_info() -> ModelResponse:
	"""Return the active model contract used by prediction requests."""
	return ModelResponse(
		model_name=_model_display_name(),
		model_version=MODEL_VERSION,
		strategy=_model_strategy(),
		threshold=load_configured_threshold(MODEL_PATH, THRESHOLD_CONFIG_PATH),
		supported_features=list(RAW_TRANSACTION_COLUMNS),
	)


@app.get("/models")
def model_registry(_user: dict[str, str] = Depends(current_user)) -> list[dict]:
	"""List registered artifacts and their approval state."""
	with SessionLocal() as session:
		entries = session.scalars(select(ModelRegistryEntry).order_by(ModelRegistryEntry.created_at.desc())).all()
	return [
		{
			"id": entry.id,
			"model_name": entry.model_name,
			"model_version": entry.model_version,
			"artifact_path": entry.artifact_path,
			"status": entry.status,
			"approved": entry.approved,
			"metrics": entry.metrics,
			"created_at": entry.created_at,
			"approved_at": entry.approved_at,
		}
		for entry in entries
	]


@app.post("/models/{model_id}/approve")
def approve_model(model_id: int, _user: dict[str, str] = Depends(require_admin)) -> dict[str, object]:
	"""Approve a registered model after an administrator review."""
	with SessionLocal() as session:
		entry = session.get(ModelRegistryEntry, model_id)
		if entry is None:
			raise HTTPException(status_code=404, detail="Registered model not found.")
		if not (PROJECT_ROOT / entry.artifact_path).is_file():
			raise HTTPException(status_code=422, detail="Model artifact is not available.")
		entry.approved = True
		entry.status = "APPROVED"
		entry.approved_at = datetime.now(UTC)
		session.add(AuditEvent(action="MODEL_APPROVED", details={"model_id": model_id}))
		session.commit()
	return {"model_id": model_id, "status": entry.status, "approved": entry.approved}


@app.get("/monitoring")
def monitoring(_user: dict[str, str] = Depends(current_user)) -> dict[str, object]:
	"""Return operational counts and a lightweight input-distribution drift signal."""
	with SessionLocal() as session:
		records = session.scalars(select(PredictionRecord).order_by(PredictionRecord.created_at.desc()).limit(1000)).all()
	fraud_count = sum(record.prediction == "FRAUD" for record in records)
	probabilities = [record.fraud_probability for record in records]
	mean_probability = sum(probabilities) / len(probabilities) if probabilities else 0.0
	return {
		"sample_size": len(records),
		"fraud_count": fraud_count,
		"fraud_rate": fraud_count / len(records) if records else 0.0,
		"mean_fraud_probability": mean_probability,
		"drift": {"status": "insufficient_data" if len(records) < 30 else "monitor", "baseline": "not_configured"},
		"generated_at": datetime.now(UTC),
	}


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
	"""Serve recorded validation metrics without recalculating or fabricating them."""
	if not METRICS_PATH.is_file():
		raise HTTPException(status_code=404, detail="Model metrics are not available.")
	rows = pd.read_csv(METRICS_PATH)
	comparison = rows.to_dict(orient="records")
	active_name = MODEL_PATH.stem.split("__")[0]
	active_strategy = _model_strategy().replace(" ", "_")
	active_rows = rows[(rows["Model"] == active_name) & (rows["ImbalanceStrategy"] == active_strategy)]
	if active_rows.empty:
		raise HTTPException(status_code=404, detail="Active model metrics are not available.")
	return MetricsResponse(
		active_model=active_rows.iloc[0].to_dict(), comparison=comparison, split="validation"
	)


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionRequest) -> PredictionResponse:
	"""Score one canonical transaction."""
	return _prediction_response(transaction.model_dump())


@app.post("/explain", response_model=ExplanationResponse)
def explain(transaction: TransactionRequest) -> ExplanationResponse:
	"""Return local SHAP attribution using the configured model and threshold."""
	threshold = load_configured_threshold(MODEL_PATH, THRESHOLD_CONFIG_PATH)
	try:
		result = explain_transaction(transaction.model_dump(), MODEL_PATH, threshold=threshold)
	except (OSError, ValueError, KeyError, RuntimeError) as error:
		raise HTTPException(status_code=422, detail=f"Explanation unavailable: {error}") from error
	return ExplanationResponse(**result)


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(request: BatchPredictionRequest) -> list[PredictionResponse]:
	"""Score a bounded batch of canonical transactions."""
	return [_prediction_response(transaction.model_dump()) for transaction in request.transactions]


@app.post("/predict/batch/csv")
def predict_batch_csv(file: UploadFile = File(...)) -> dict[str, object]:
	"""Validate and score a CSV containing up to 1,000 canonical transactions."""
	if not file.filename or not file.filename.lower().endswith(".csv"):
		raise HTTPException(status_code=415, detail="Upload a CSV file.")
	try:
		frame = pd.read_csv(file.file)
	except Exception as error:
		raise HTTPException(status_code=422, detail=f"Could not read CSV: {error}") from error
	if BATCH_MAX_ROWS > 0 and len(frame) > BATCH_MAX_ROWS:
		raise HTTPException(
			status_code=413,
			detail=f"Batch uploads are limited to {BATCH_MAX_ROWS:,} rows in this environment.",
		)
	try:
		validated = validate_transaction_frame(frame)
	except ValueError as error:
		raise HTTPException(status_code=422, detail=str(error)) from error
	results = [_prediction_response(row.to_dict()) for _, row in validated.iterrows()]
	return {"filename": file.filename, "count": len(results), "results": results}


def _run_batch_job(job_id: str, filename: str, frame: pd.DataFrame) -> None:
	"""Process a CSV in the background and stream compact results to disk."""
	job = BATCH_JOBS[job_id]
	output_path = BATCH_JOB_DIR / f"{job_id}.csv"
	try:
		BATCH_JOB_DIR.mkdir(parents=True, exist_ok=True)
		model = joblib.load(MODEL_PATH)
		threshold = load_configured_threshold(MODEL_PATH, THRESHOLD_CONFIG_PATH)
		features = engineer_features(frame)
		probabilities = model.predict_proba(features)[:, 1]
		with output_path.open("w", newline="", encoding="utf-8") as output_file:
			writer = csv.DictWriter(
				output_file,
				fieldnames=["transaction_id", "prediction", "fraud_probability", "risk_level", "threshold", "model", "timestamp"],
			)
			writer.writeheader()
			with SessionLocal() as session:
				for start in range(0, len(frame), 500):
					end = min(start + 500, len(frame))
					records = []
					for offset, (index, row) in enumerate(frame.iloc[start:end].iterrows()):
						probability = float(probabilities[start + offset])
						classification = "FRAUD" if probability >= threshold else "LEGITIMATE"
						records.append(
							PredictionRecord(
								transaction={column: float(row[column]) for column in RAW_TRANSACTION_COLUMNS},
								prediction=classification,
								fraud_probability=probability,
								threshold=threshold,
								model_name=MODEL_PATH.stem,
							)
						)
					session.add_all(records)
					session.commit()
					for record in records:
						writer.writerow(
							{
								"transaction_id": f"txn_{record.id:06d}",
								"prediction": record.prediction,
								"fraud_probability": record.fraud_probability,
								"risk_level": _risk_level(record.fraud_probability, threshold),
								"threshold": threshold,
								"model": MODEL_PATH.stem,
								"timestamp": record.created_at.isoformat(),
							}
						)
					job["processed"] = end
		job["status"] = "completed"
		job["download_url"] = f"/predict/batch/jobs/{job_id}/download"
	except Exception as error:
		job["status"] = "failed"
		job["error"] = str(error)


@app.post("/predict/batch/jobs", status_code=202)
def create_batch_job(background_tasks: BackgroundTasks, file: UploadFile = File(...)) -> dict[str, object]:
	"""Accept a CSV and return immediately with a background job identifier."""
	if not file.filename or not file.filename.lower().endswith(".csv"):
		raise HTTPException(status_code=415, detail="Upload a CSV file.")
	try:
		frame = pd.read_csv(file.file)
		validated = validate_transaction_frame(frame)
	except Exception as error:
		raise HTTPException(status_code=422, detail=f"Invalid batch CSV: {error}") from error
	if BATCH_MAX_ROWS > 0 and len(validated) > BATCH_MAX_ROWS:
		raise HTTPException(status_code=413, detail=f"Batch uploads are limited to {BATCH_MAX_ROWS:,} rows in this environment.")
	job_id = uuid.uuid4().hex[:12]
	BATCH_JOBS[job_id] = {"job_id": job_id, "filename": file.filename, "status": "queued", "total": len(validated), "processed": 0}
	background_tasks.add_task(_run_batch_job, job_id, file.filename, validated)
	return BATCH_JOBS[job_id]


@app.get("/predict/batch/jobs/{job_id}")
def batch_job_status(job_id: str) -> dict[str, object]:
	"""Return progress for an in-memory local batch job."""
	job = BATCH_JOBS.get(job_id)
	if job is None:
		raise HTTPException(status_code=404, detail="Batch job not found. It may have expired after a server restart.")
	return job


@app.get("/predict/batch/jobs/{job_id}/download")
def download_batch_job(job_id: str) -> FileResponse:
	"""Download completed background batch results."""
	job = BATCH_JOBS.get(job_id)
	path = BATCH_JOB_DIR / f"{job_id}.csv"
	if job is None:
		raise HTTPException(status_code=404, detail="Batch job not found.")
	if job.get("status") != "completed" or not path.is_file():
		raise HTTPException(status_code=409, detail="Batch job is not complete.")
	return FileResponse(path, media_type="text/csv", filename="fraudsignal-batch-results.csv")


@app.get("/predictions")
def prediction_history(limit: int = 50) -> list[dict]:
	"""Return recent predictions for the dashboard history view."""
	if not 1 <= limit <= 100:
		raise HTTPException(status_code=400, detail="limit must be between 1 and 100")
	with SessionLocal() as session:
		records = session.scalars(
			select(PredictionRecord).order_by(PredictionRecord.created_at.desc()).limit(limit)
		).all()
	return [
		{
			"prediction_id": record.id,
			"transaction": record.transaction,
			"prediction": record.prediction,
			"fraud_probability": record.fraud_probability,
			"threshold": record.threshold,
			"model_name": record.model_name,
			"created_at": record.created_at,
			"transaction_id": f"txn_{record.id:06d}",
			"model_version": MODEL_VERSION,
			"risk_level": _risk_level(record.fraud_probability, record.threshold),
		}
		for record in records
	]


@app.get("/signals")
def signals(limit: int = 100) -> list[dict]:
	"""Return prediction history for the review queue and dashboard."""
	return prediction_history(limit)


@app.get("/signals/{prediction_id}")
def signal_detail(prediction_id: int) -> dict:
	"""Return one prediction and its review state."""
	with SessionLocal() as session:
		record = session.get(PredictionRecord, prediction_id)
		if record is None:
			raise HTTPException(status_code=404, detail="Signal not found")
		case = session.scalar(select(FraudCase).where(FraudCase.prediction_id == prediction_id))
	return {
		"prediction_id": record.id,
		"transaction_id": f"txn_{record.id:06d}",
		"transaction": record.transaction,
		"prediction": record.prediction,
		"fraud_probability": record.fraud_probability,
		"threshold": record.threshold,
		"risk_level": _risk_level(record.fraud_probability, record.threshold),
		"model_name": record.model_name,
		"model_version": MODEL_VERSION,
		"created_at": record.created_at,
		"review_status": case.status if case else "NEW",
		"review_notes": case.notes if case else None,
	}


@app.patch("/signals/{prediction_id}", response_model=ReviewResponse)
@app.post("/predictions/{prediction_id}/review", response_model=ReviewResponse)
def review_prediction(prediction_id: int, request: ReviewRequest, user: dict[str, str] = Depends(current_user)) -> ReviewResponse:
	"""Create or update the analyst review state for a prediction."""
	with SessionLocal() as session:
		if session.get(PredictionRecord, prediction_id) is None:
			raise HTTPException(status_code=404, detail="Prediction not found")
		case = session.scalar(select(FraudCase).where(FraudCase.prediction_id == prediction_id))
		if case is None:
			case = FraudCase(prediction_id=prediction_id)
			session.add(case)
		case.status = request.status
		case.notes = request.notes
		session.add(AuditEvent(action="PREDICTION_REVIEWED", prediction_id=prediction_id, details={"username": user["username"], "role": user["role"]}))
		session.commit()
	return ReviewResponse(prediction_id=prediction_id, status=case.status, notes=case.notes)