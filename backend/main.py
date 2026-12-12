"""HTTP API for the approved fraud-detection model."""

from __future__ import annotations

import json
import os
import csv
import uuid
import hashlib
import hmac
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import select

from backend.database import (
	BATCH_COMPLETED,
	BATCH_FAILED,
	BATCH_PROCESSING,
	BATCH_QUEUED,
	AuditEvent,
	BatchJob,
	FraudCase,
	ModelRegistryEntry,
	PredictionRecord,
	QUEUE_IN,
	QUEUE_OVERFLOW,
	SessionLocal,
	fail_interrupted_batch_jobs,
	initialize_database,
	rebalance_review_queue,
	review_queue_alerts,
	review_queue_counts,
	save_prediction,
	utc_day,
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
from src.monitoring import compare_to_baseline
from src.paths import (
	PROJECT_ROOT,
	configured_data_dir,
	configured_model_path,
	configured_reports_dir,
	configured_threshold_config_path,
	project_path,
)
from src.schemas import RAW_TRANSACTION_COLUMNS, validate_transaction_frame
from src.thresholding import load_configured_threshold, load_daily_alert_capacity
from src.predict import load_model, predict_transaction


# Paths come from the shared helper in src/paths.py, so the API, the Streamlit app and
# src.predict read the same model and the same threshold_config.json.
MODEL_PATH = configured_model_path()
REPORTS_DIR = configured_reports_dir()
THRESHOLD_CONFIG_PATH = configured_threshold_config_path()
THRESHOLD_VALIDATION_PATH = REPORTS_DIR / "threshold_validation.csv"
# Dashboard metrics come from the validation split; the test split is reserved for
# the final model comparison.
METRICS_PATH = REPORTS_DIR / "validation_comparison.csv"
MONITORING_BASELINE_PATH = REPORTS_DIR / "monitoring_baseline.json"
METADATA_PATH = project_path("FRAUD_METADATA_PATH", "models/metadata.json")
SAMPLE_DATA_DIR = configured_data_dir()
MODEL_VERSION = os.getenv("FRAUD_MODEL_VERSION", "v1")
BATCH_MAX_ROWS = int(os.getenv("BATCH_MAX_ROWS", "0"))
BATCH_JOB_DIR = project_path("FRAUD_BATCH_DIR", "data/processed/batch_jobs")
MODEL_DISPLAY_NAMES = {
	"logistic_regression": "Logistic Regression",
	"decision_tree": "Decision Tree",
	"random_forest": "Random Forest",
	"xgboost": "XGBoost",
}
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


def _display_path(path: Path) -> str:
	try:
		return path.resolve().relative_to(PROJECT_ROOT).as_posix()
	except ValueError:
		return str(path)


def _missing_model_message() -> str:
	return (
		f"Model file {_display_path(MODEL_PATH)} was not found, so transactions cannot be scored. "
		"Model files are not stored in git. From the project root run "
		"`python scripts/bootstrap.py` (it extracts creditcard.csv.zip and trains the approved "
		"model on the training split only), then restart the API. With Docker Compose, keep the "
		"./models and ./data volumes from docker-compose.yml and run `docker compose up` again."
	)


def _require_model() -> None:
	"""Fail with 503 and instructions, instead of a stack trace, when the model is missing."""
	if not MODEL_PATH.is_file():
		raise HTTPException(status_code=503, detail=_missing_model_message())


def _daily_capacity() -> int:
	"""Alerts analysts can review per day, from the same threshold_config.json."""
	return load_daily_alert_capacity(THRESHOLD_CONFIG_PATH)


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
	# Jobs that were running when the previous API process stopped cannot resume.
	fail_interrupted_batch_jobs()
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
	_require_model()
	try:
		result = predict_transaction(transaction, MODEL_PATH, threshold_config_path=THRESHOLD_CONFIG_PATH)
	except (OSError, ValueError, KeyError, RuntimeError) as error:
		raise HTTPException(status_code=422, detail=str(error)) from error
	with SessionLocal() as session:
		record = save_prediction(session, transaction, result, MODEL_PATH.stem, daily_capacity=_daily_capacity())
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
		queue_status=record.queue_status,
	)


@app.get("/health")
def health() -> dict[str, str | bool]:
	"""Report whether the configured model is available, and how to fix it if not."""
	available = MODEL_PATH.is_file()
	response: dict[str, str | bool] = {
		"status": "ok" if available else "degraded",
		"model_available": available,
		"model_path": _display_path(MODEL_PATH),
		"threshold_config_available": THRESHOLD_CONFIG_PATH.is_file(),
	}
	if not available:
		response["message"] = _missing_model_message()
	return response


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


def _drift(records: list[PredictionRecord]) -> dict[str, object]:
	"""Compare the most recent predictions of the monitored model with the training baseline."""
	if not MONITORING_BASELINE_PATH.is_file():
		return {
			"status": "insufficient_data" if len(records) < 30 else "not_configured",
			"baseline": "not_configured",
			"message": "No drift baseline. Build it with `python -m src.build_monitoring_baseline`.",
		}
	baseline = json.loads(MONITORING_BASELINE_PATH.read_text(encoding="utf-8"))
	model_stem = baseline.get("model_stem") or Path(baseline.get("model", MODEL_PATH.name)).stem
	monitored = [record for record in records if record.model_name == model_stem]
	result = compare_to_baseline(
		baseline,
		[record.transaction or {} for record in monitored],
		[record.fraud_probability for record in monitored],
	)
	return {
		**result,
		"baseline": "configured",
		"baseline_file": _display_path(MONITORING_BASELINE_PATH),
		"baseline_split": baseline.get("split"),
		"baseline_created_at_utc": baseline.get("created_at_utc"),
		"model": model_stem,
	}


@app.get("/monitoring")
def monitoring(window: int = 1000, _user: dict[str, str] = Depends(current_user)) -> dict[str, object]:
	"""Operational counts plus drift (PSI) of the last ``window`` predictions vs the training baseline."""
	if not 1 <= window <= 10_000:
		raise HTTPException(status_code=400, detail="window must be between 1 and 10000")
	with SessionLocal() as session:
		records = session.scalars(
			select(PredictionRecord).order_by(PredictionRecord.created_at.desc(), PredictionRecord.id.desc()).limit(window)
		).all()
		review_queue_today = _queue_summary(session, _queue_day(None))
	fraud_count = sum(record.prediction == "FRAUD" for record in records)
	probabilities = [record.fraud_probability for record in records]
	mean_probability = sum(probabilities) / len(probabilities) if probabilities else 0.0
	return {
		"window": window,
		"sample_size": len(records),
		"fraud_count": fraud_count,
		"fraud_rate": fraud_count / len(records) if records else 0.0,
		"mean_fraud_probability": mean_probability,
		"drift": _drift(list(records)),
		"review_queue": {key: review_queue_today[key] for key in ("date", "capacity", "total_alerts", "in_queue", "overflow")},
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
	_require_model()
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
	_require_model()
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


def _stored_path(path: Path) -> str:
	"""Store paths inside the project relative to it, so a moved checkout still finds them."""
	try:
		return path.resolve().relative_to(PROJECT_ROOT).as_posix()
	except ValueError:
		return str(path.resolve())


def _resolve_stored_path(value: str) -> Path:
	path = Path(value)
	return path if path.is_absolute() else PROJECT_ROOT / path


def _job_payload(job: BatchJob) -> dict[str, object]:
	payload: dict[str, object] = {
		"job_id": job.id,
		"filename": job.filename,
		"status": job.status,
		"total": job.total_rows,
		"processed": job.processed_rows,
		"created_at": job.created_at,
		"started_at": job.started_at,
		"finished_at": job.finished_at,
	}
	if job.error:
		payload["error"] = job.error
	if job.status == BATCH_COMPLETED:
		payload["download_url"] = f"/predict/batch/jobs/{job.id}/download"
	return payload


def _update_job(job_id: str, **fields: object) -> None:
	with SessionLocal() as session:
		job = session.get(BatchJob, job_id)
		if job is None:
			return
		for name, value in fields.items():
			setattr(job, name, value)
		session.commit()


def _run_batch_job(job_id: str, filename: str, frame: pd.DataFrame) -> None:
	"""Process a CSV in the background; progress and the result path are kept in the database."""
	_update_job(job_id, status=BATCH_PROCESSING, started_at=datetime.now(UTC))
	output_path = BATCH_JOB_DIR / f"{job_id}.csv"
	partial_path = output_path.with_suffix(".csv.partial")
	try:
		BATCH_JOB_DIR.mkdir(parents=True, exist_ok=True)
		model = load_model(MODEL_PATH)
		threshold = load_configured_threshold(MODEL_PATH, THRESHOLD_CONFIG_PATH)
		capacity = _daily_capacity()
		features = engineer_features(frame)
		probabilities = model.predict_proba(features)[:, 1]
		with partial_path.open("w", newline="", encoding="utf-8") as output_file:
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
					for day in {utc_day(record.created_at) for record in records if record.prediction == "FRAUD"}:
						rebalance_review_queue(session, day, capacity)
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
					_update_job(job_id, processed_rows=end)
		# Only a finished file gets the final name, so a partial result is never downloadable.
		partial_path.replace(output_path)
		_update_job(
			job_id,
			status=BATCH_COMPLETED,
			finished_at=datetime.now(UTC),
			output_path=_stored_path(output_path),
		)
	except Exception as error:
		partial_path.unlink(missing_ok=True)
		_update_job(job_id, status=BATCH_FAILED, error=str(error), finished_at=datetime.now(UTC))


@app.post("/predict/batch/jobs", status_code=202)
def create_batch_job(background_tasks: BackgroundTasks, file: UploadFile = File(...)) -> dict[str, object]:
	"""Accept a CSV and return immediately with a background job identifier."""
	_require_model()
	if not file.filename or not file.filename.lower().endswith(".csv"):
		raise HTTPException(status_code=415, detail="Upload a CSV file.")
	try:
		frame = pd.read_csv(file.file)
		validated = validate_transaction_frame(frame)
	except Exception as error:
		raise HTTPException(status_code=422, detail=f"Invalid batch CSV: {error}") from error
	if BATCH_MAX_ROWS > 0 and len(validated) > BATCH_MAX_ROWS:
		raise HTTPException(status_code=413, detail=f"Batch uploads are limited to {BATCH_MAX_ROWS:,} rows in this environment.")
	job = BatchJob(id=uuid.uuid4().hex[:12], filename=file.filename, status=BATCH_QUEUED, total_rows=len(validated))
	with SessionLocal() as session:
		session.add(job)
		session.commit()
		payload = _job_payload(job)
	background_tasks.add_task(_run_batch_job, job.id, file.filename, validated)
	return payload


@app.get("/predict/batch/jobs/{job_id}")
def batch_job_status(job_id: str) -> dict[str, object]:
	"""Return a batch job's progress; jobs are stored in the database and survive restarts."""
	with SessionLocal() as session:
		job = session.get(BatchJob, job_id)
		if job is None:
			raise HTTPException(status_code=404, detail="Batch job not found.")
		return _job_payload(job)


@app.get("/predict/batch/jobs/{job_id}/download")
def download_batch_job(job_id: str) -> FileResponse:
	"""Download completed background batch results."""
	with SessionLocal() as session:
		job = session.get(BatchJob, job_id)
		if job is None:
			raise HTTPException(status_code=404, detail="Batch job not found.")
		status, stored_path = job.status, job.output_path
	if status != BATCH_COMPLETED or not stored_path:
		raise HTTPException(status_code=409, detail=f"Batch job is not complete (status: {status}).")
	path = _resolve_stored_path(stored_path)
	if not path.is_file():
		raise HTTPException(status_code=410, detail="The result file of this batch job no longer exists.")
	return FileResponse(path, media_type="text/csv", filename="fraudsignal-batch-results.csv")


def _signal_payload(record: PredictionRecord, case: FraudCase | None = None) -> dict:
	"""One stored prediction as returned by the history, detail and review-queue endpoints."""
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
		"queue_status": record.queue_status,
		# None when no analyst has acted yet; clients show NEW for alerts.
		"review_status": case.status if case else None,
	}


def _cases_by_prediction(session, prediction_ids: list[int]) -> dict[int, FraudCase]:
	if not prediction_ids:
		return {}
	cases = session.scalars(select(FraudCase).where(FraudCase.prediction_id.in_(prediction_ids))).all()
	return {case.prediction_id: case for case in cases}


@app.get("/predictions")
def prediction_history(limit: int = 50) -> list[dict]:
	"""Return recent predictions for the dashboard history view."""
	if not 1 <= limit <= 100:
		raise HTTPException(status_code=400, detail="limit must be between 1 and 100")
	with SessionLocal() as session:
		records = session.scalars(
			select(PredictionRecord).order_by(PredictionRecord.created_at.desc()).limit(limit)
		).all()
		cases = _cases_by_prediction(session, [record.id for record in records])
	return [_signal_payload(record, cases.get(record.id)) for record in records]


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
	payload = _signal_payload(record, case)
	payload["review_status"] = case.status if case else "NEW"
	payload["review_notes"] = case.notes if case else None
	return payload


def _queue_day(day: date | None) -> date:
	return day if day is not None else datetime.now(UTC).date()


def _queue_summary(session, day: date) -> dict[str, object]:
	capacity = _daily_capacity()
	# Re-apply the rule so the statuses follow the current capacity, including alerts
	# stored before the capacity existed or before it was changed. Idempotent.
	rebalance_review_queue(session, day, capacity)
	session.commit()
	counts = review_queue_counts(session, day)
	return {
		"date": day.isoformat(),
		"timezone": "UTC",
		"capacity": capacity,
		**counts,
		"used": counts["in_queue"],
		"remaining": max(0, capacity - counts["in_queue"]),
		"threshold": load_configured_threshold(MODEL_PATH, THRESHOLD_CONFIG_PATH),
		"policy": (
			"Every transaction with a score at or above the threshold is flagged. When a day has "
			"more alerts than the capacity, the highest scores stay IN_QUEUE for review and the "
			"rest go to OVERFLOW. The capacity never changes the threshold or the decision."
		),
	}


@app.get("/review-queue/summary")
def review_queue_summary(day: date | None = None) -> dict[str, object]:
	"""Daily review capacity and the day's in-queue / overflow counts (default: today, UTC)."""
	with SessionLocal() as session:
		return _queue_summary(session, _queue_day(day))


@app.get("/review-queue")
def review_queue(day: date | None = None) -> dict[str, object]:
	"""The day's FRAUD alerts, highest score first, split into in-queue and overflow."""
	queue_day = _queue_day(day)
	with SessionLocal() as session:
		summary = _queue_summary(session, queue_day)
		alerts = review_queue_alerts(session, queue_day)
		cases = _cases_by_prediction(session, [record.id for record in alerts])
	items = [
		{**_signal_payload(record, cases.get(record.id)), "queue_rank": rank}
		for rank, record in enumerate(alerts, start=1)
	]
	return {
		**summary,
		"in_queue_items": [item for item in items if item["queue_status"] == QUEUE_IN],
		"overflow_items": [item for item in items if item["queue_status"] == QUEUE_OVERFLOW],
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