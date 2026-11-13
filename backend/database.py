"""Database models and session helpers for prediction history."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, select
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


def save_prediction(session: Session, transaction: dict, result: dict, model_name: str) -> PredictionRecord:
	record = PredictionRecord(
		transaction=transaction,
		prediction=result["prediction"],
		fraud_probability=result["fraud_probability"],
		threshold=result["threshold"],
		model_name=model_name,
	)
	session.add(record)
	session.commit()
	session.refresh(record)
	return record