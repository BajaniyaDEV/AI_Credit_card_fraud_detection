"""Database models and session helpers for prediction history."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from sqlalchemy import (
	JSON,
	Boolean,
	DateTime,
	Float,
	ForeignKey,
	Integer,
	String,
	Text,
	create_engine,
	func,
	inspect,
	select,
	text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_URL = f"sqlite:///{PROJECT_ROOT / 'data' / 'fraud.db'}"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
	pass


class PredictionRecord(Base):
	__tablename__ = "predictions"

	id: Mapped[int] = mapped_column(Integer, primary_key=True)
	transaction: Mapped[dict] = mapped_column(JSON)
	prediction: Mapped[str] = mapped_column(String(20))
	fraud_probability: Mapped[float] = mapped_column(Float)
	threshold: Mapped[float] = mapped_column(Float)
	model_name: Mapped[str] = mapped_column(String(150))
	created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
	# FRAUD alerts only: IN_QUEUE (within the day's review capacity) or OVERFLOW.
	queue_status: Mapped[str | None] = mapped_column(String(20), nullable=True, default=None)


QUEUE_IN = "IN_QUEUE"
QUEUE_OVERFLOW = "OVERFLOW"


class FraudCase(Base):
	__tablename__ = "fraud_cases"

	id: Mapped[int] = mapped_column(Integer, primary_key=True)
	prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), unique=True)
	status: Mapped[str] = mapped_column(String(30), default="NEW")
	notes: Mapped[str | None] = mapped_column(Text, nullable=True)
	updated_at: Mapped[datetime] = mapped_column(
		DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC)
	)


class AuditEvent(Base):
	__tablename__ = "audit_events"

	id: Mapped[int] = mapped_column(Integer, primary_key=True)
	action: Mapped[str] = mapped_column(String(80))
	prediction_id: Mapped[int | None] = mapped_column(nullable=True)
	details: Mapped[dict] = mapped_column(JSON, default=dict)
	created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


BATCH_QUEUED = "queued"
BATCH_PROCESSING = "processing"
BATCH_COMPLETED = "completed"
BATCH_FAILED = "failed"
INTERRUPTED_JOB_MESSAGE = (
	"The API restarted before this batch job finished, so it was stopped. Upload the CSV again."
)


class BatchJob(Base):
	"""Background CSV scoring job; kept in the database so it survives API restarts."""

	__tablename__ = "batch_jobs"

	id: Mapped[str] = mapped_column(String(32), primary_key=True)
	filename: Mapped[str] = mapped_column(String(255))
	status: Mapped[str] = mapped_column(String(20), default=BATCH_QUEUED)
	total_rows: Mapped[int] = mapped_column(Integer, default=0)
	processed_rows: Mapped[int] = mapped_column(Integer, default=0)
	output_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
	error: Mapped[str | None] = mapped_column(Text, nullable=True)
	created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
	started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
	finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


def fail_interrupted_batch_jobs() -> int:
	"""Mark jobs left queued or processing by a previous API process as failed.

	Call once at startup. Assumes one API process owns the database (the local default).
	"""
	with SessionLocal() as session:
		jobs = session.scalars(
			select(BatchJob).where(BatchJob.status.in_((BATCH_QUEUED, BATCH_PROCESSING)))
		).all()
		for job in jobs:
			job.status = BATCH_FAILED
			job.error = INTERRUPTED_JOB_MESSAGE
			job.finished_at = datetime.now(UTC)
		session.commit()
		return len(jobs)


class ModelRegistryEntry(Base):
	__tablename__ = "model_registry"

	id: Mapped[int] = mapped_column(Integer, primary_key=True)
	model_name: Mapped[str] = mapped_column(String(150), unique=True, index=True)
	model_version: Mapped[str] = mapped_column(String(50))
	artifact_path: Mapped[str] = mapped_column(String(500))
	status: Mapped[str] = mapped_column(String(30), default="PENDING")
	approved: Mapped[bool] = mapped_column(Boolean, default=False)
	metrics: Mapped[dict] = mapped_column(JSON, default=dict)
	created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))
	approved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


def initialize_database() -> None:
	"""Create the configured database tables when the service starts."""
	if DATABASE_URL.startswith("sqlite"):
		(PROJECT_ROOT / "data").mkdir(parents=True, exist_ok=True)
	Base.metadata.create_all(engine)
	_add_missing_columns()
	with SessionLocal() as session:
		if session.scalar(select(ModelRegistryEntry).where(ModelRegistryEntry.model_name == "random_forest__class_weight")) is None:
			session.add(ModelRegistryEntry(
				model_name="random_forest__class_weight",
				model_version=os.getenv("FRAUD_MODEL_VERSION", "v1"),
				artifact_path="models/random_forest__class_weight.joblib",
				status="APPROVED",
				approved=True,
			))
			session.commit()


def _add_missing_columns() -> None:
	"""Add columns introduced after a database was first created (create_all skips them)."""
	added_columns = {"predictions": {"queue_status": "VARCHAR(20)"}}
	inspector = inspect(engine)
	with engine.begin() as connection:
		for table, columns in added_columns.items():
			existing = {column["name"] for column in inspector.get_columns(table)}
			for name, column_type in columns.items():
				if name not in existing:
					connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {column_type}"))


def utc_day(moment: datetime) -> date:
	"""Calendar day (UTC) of a stored timestamp; naive values are already UTC."""
	if moment.tzinfo is not None:
		moment = moment.astimezone(UTC)
	return moment.date()


def _day_bounds(day: date) -> tuple[datetime, datetime]:
	start = datetime(day.year, day.month, day.day)
	return start, start + timedelta(days=1)


def _day_alerts(day: date):
	start, end = _day_bounds(day)
	return (
		select(PredictionRecord)
		.where(
			PredictionRecord.prediction == "FRAUD",
			PredictionRecord.created_at >= start,
			PredictionRecord.created_at < end,
		)
		# Highest score first; equal scores keep arrival order (earlier alert first).
		.order_by(PredictionRecord.fraud_probability.desc(), PredictionRecord.id.asc())
	)


def rebalance_review_queue(session: Session, day: date, capacity: int) -> None:
	"""Apply the daily review capacity to one calendar day (UTC).

	Every FRAUD prediction stays an alert. The ``capacity`` highest-scoring alerts of the
	day are IN_QUEUE and the rest are OVERFLOW, so a later alert with a higher score can
	move the day's lowest in-queue alert to overflow. Decisions and thresholds never change.
	"""
	if capacity < 1:
		raise ValueError("capacity must be at least 1")
	for rank, record in enumerate(session.scalars(_day_alerts(day)).all()):
		status = QUEUE_IN if rank < capacity else QUEUE_OVERFLOW
		if record.queue_status != status:
			record.queue_status = status


def review_queue_alerts(session: Session, day: date) -> list[PredictionRecord]:
	"""The day's FRAUD alerts, highest score first."""
	return list(session.scalars(_day_alerts(day)).all())


def review_queue_counts(session: Session, day: date) -> dict[str, int]:
	start, end = _day_bounds(day)
	rows = session.execute(
		select(PredictionRecord.queue_status, func.count())
		.where(
			PredictionRecord.prediction == "FRAUD",
			PredictionRecord.created_at >= start,
			PredictionRecord.created_at < end,
		)
		.group_by(PredictionRecord.queue_status)
	).all()
	counts = {status: count for status, count in rows}
	return {
		"total_alerts": sum(counts.values()),
		"in_queue": counts.get(QUEUE_IN, 0),
		"overflow": counts.get(QUEUE_OVERFLOW, 0),
	}


def save_prediction(
	session: Session,
	transaction: dict,
	result: dict,
	model_name: str,
	daily_capacity: int | None = None,
) -> PredictionRecord:
	"""Store one prediction; a FRAUD alert is placed IN_QUEUE or OVERFLOW for its day."""
	record = PredictionRecord(
		transaction=transaction,
		prediction=result["prediction"],
		fraud_probability=result["fraud_probability"],
		threshold=result["threshold"],
		model_name=model_name,
	)
	session.add(record)
	session.commit()
	if record.prediction == "FRAUD" and daily_capacity is not None:
		rebalance_review_queue(session, utc_day(record.created_at), daily_capacity)
		session.commit()
	session.refresh(record)
	return record