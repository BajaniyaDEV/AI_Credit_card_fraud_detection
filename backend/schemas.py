"""API request and response models."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.schemas import RAW_TRANSACTION_COLUMNS


TransactionRequest = create_model(
	"TransactionRequest",
	**{
		column: (float, Field(description=f"Numeric value for {column}"))
		for column in RAW_TRANSACTION_COLUMNS
	},
)


class PredictionResponse(BaseModel):
	"""Stable prediction response returned to frontend clients."""

	model_config = ConfigDict(extra="forbid")

	prediction: str
	final_classification: str
	fraud_probability: float = Field(ge=0.0, le=1.0)
	threshold: float = Field(ge=0.0, le=1.0)
	risk_factors: list[str]
	model_name: str
	prediction_id: int | None = None
	transaction_id: str | None = None
	model_version: str = "v1"
	risk_level: str = "LOW"
	timestamp: datetime | None = None
	# FRAUD alerts only: IN_QUEUE (within today's review capacity) or OVERFLOW.
	queue_status: str | None = None


class ModelResponse(BaseModel):
	model_name: str
	model_version: str
	strategy: str
	threshold: float
	supported_features: list[str]
	active: bool = True


class ExplanationResponse(BaseModel):
	model: str
	model_type: str
	prediction: str
	fraud_probability: float
	threshold: float
	base_value: float
	positive_fraud_contributors: list[dict]
	negative_legitimate_contributors: list[dict]


class ReviewResponse(BaseModel):
	prediction_id: int
	status: str
	notes: str | None = None


class MetricsResponse(BaseModel):
	active_model: dict
	comparison: list[dict]
	split: str = "validation"


class BatchPredictionRequest(BaseModel):
	"""Bound batch size to protect the synchronous API endpoint."""

	transactions: list[TransactionRequest] = Field(min_length=1, max_length=1000)


class ReviewRequest(BaseModel):
	status: str = Field(pattern="^(NEW|REVIEWED|DISMISSED|UNDER_REVIEW|CONFIRMED_FRAUD|ESCALATED)$")
	notes: str | None = None


class LoginRequest(BaseModel):
	username: str = Field(min_length=1, max_length=80)
	password: str = Field(min_length=1, max_length=200)