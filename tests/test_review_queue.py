from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.database import (
	QUEUE_IN,
	QUEUE_OVERFLOW,
	Base,
	PredictionRecord,
	rebalance_review_queue,
	review_queue_counts,
)
from src.schemas import RAW_TRANSACTION_COLUMNS
from src.thresholding import DEFAULT_DAILY_ALERT_CAPACITY, load_configured_threshold, load_daily_alert_capacity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DAY = date(2026, 1, 5)


@pytest.fixture
def session():
	engine = create_engine("sqlite://")
	Base.metadata.create_all(engine)
	with Session(engine, expire_on_commit=False) as db:
		yield db
	engine.dispose()


def _alert(session: Session, score: float, prediction: str = "FRAUD", when: datetime | None = None) -> PredictionRecord:
	record = PredictionRecord(
		transaction={},
		prediction=prediction,
		fraud_probability=score,
		threshold=0.10,
		model_name="random_forest__class_weight",
		created_at=when or datetime(DAY.year, DAY.month, DAY.day, 12, 0),
	)
	session.add(record)
	session.commit()
	return record


def test_capacity_is_respected_and_highest_scores_stay_in_queue(session) -> None:
	records = [_alert(session, score) for score in (0.30, 0.90, 0.50, 0.95, 0.20, 0.60)]

	rebalance_review_queue(session, DAY, capacity=3)
	session.commit()

	in_queue = sorted(record.fraud_probability for record in records if record.queue_status == QUEUE_IN)
	overflow = sorted(record.fraud_probability for record in records if record.queue_status == QUEUE_OVERFLOW)
	assert in_queue == [0.60, 0.90, 0.95]
	assert overflow == [0.20, 0.30, 0.50]
	assert review_queue_counts(session, DAY) == {"total_alerts": 6, "in_queue": 3, "overflow": 3}


def test_a_later_higher_score_moves_the_lowest_in_queue_alert_to_overflow(session) -> None:
	first, second = _alert(session, 0.50), _alert(session, 0.40)
	rebalance_review_queue(session, DAY, capacity=2)
	assert (first.queue_status, second.queue_status) == (QUEUE_IN, QUEUE_IN)

	later = _alert(session, 0.90)
	rebalance_review_queue(session, DAY, capacity=2)

	assert (later.queue_status, first.queue_status, second.queue_status) == (QUEUE_IN, QUEUE_IN, QUEUE_OVERFLOW)


def test_no_overflow_under_capacity_and_ties_keep_arrival_order(session) -> None:
	earlier, later = _alert(session, 0.70), _alert(session, 0.70)

	rebalance_review_queue(session, DAY, capacity=5)
	assert {earlier.queue_status, later.queue_status} == {QUEUE_IN}

	rebalance_review_queue(session, DAY, capacity=1)
	assert (earlier.queue_status, later.queue_status) == (QUEUE_IN, QUEUE_OVERFLOW)


def test_only_fraud_alerts_of_the_same_day_count(session) -> None:
	legitimate = _alert(session, 0.05, prediction="LEGITIMATE")
	today = _alert(session, 0.40)
	other_day = _alert(session, 0.99, when=datetime(2026, 1, 6, 0, 30))

	rebalance_review_queue(session, DAY, capacity=1)

	assert legitimate.queue_status is None
	assert today.queue_status == QUEUE_IN  # the higher score on another day does not compete
	assert other_day.queue_status is None
	assert review_queue_counts(session, DAY)["total_alerts"] == 1


def test_api_places_alerts_in_queue_or_overflow_by_score(monkeypatch, synthetic_transactions) -> None:
	import backend.main as backend

	monkeypatch.setattr(backend, "_daily_capacity", lambda: 2)
	fraud_rows = synthetic_transactions[synthetic_transactions["Class"] == 1].head(8)
	with TestClient(backend.app) as client:
		responses = [
			client.post("/predict", json={column: float(row[column]) for column in RAW_TRANSACTION_COLUMNS}).json()
			for _, row in fraud_rows.iterrows()
		]
		queue = client.get("/review-queue").json()
		summary = client.get("/review-queue/summary").json()

	alerts = [response for response in responses if response["prediction"] == "FRAUD"]
	assert len(alerts) >= 3, "the synthetic fraud rows should produce several alerts"
	# The capacity never changes the decision or the threshold.
	assert all(response["threshold"] == 0.25 for response in responses)
	assert all(response["queue_status"] in {QUEUE_IN, QUEUE_OVERFLOW} for response in alerts)
	assert all(response["queue_status"] is None for response in responses if response["prediction"] != "FRAUD")

	assert summary["capacity"] == 2
	assert summary["in_queue"] == min(2, summary["total_alerts"])
	assert summary["overflow"] == summary["total_alerts"] - summary["in_queue"] >= 1
	assert summary["used"] == summary["in_queue"] and summary["remaining"] == 0
	in_queue_scores = [item["fraud_probability"] for item in queue["in_queue_items"]]
	overflow_scores = [item["fraud_probability"] for item in queue["overflow_items"]]
	assert in_queue_scores == sorted(in_queue_scores, reverse=True)
	assert overflow_scores == sorted(overflow_scores, reverse=True)
	assert min(in_queue_scores) >= max(overflow_scores)
	assert all(item["prediction"] == "FRAUD" for item in queue["overflow_items"])


def test_daily_capacity_loader_defaults_and_validates(tmp_path) -> None:
	config = tmp_path / "threshold_config.json"
	assert load_daily_alert_capacity(config) == DEFAULT_DAILY_ALERT_CAPACITY == 250

	config.write_text(json.dumps({"default_threshold": 0.5}), encoding="utf-8")
	assert load_daily_alert_capacity(config) == 250

	for invalid in (0, -5, 2.5, True, "250"):
		config.write_text(json.dumps({"daily_alert_capacity": invalid}), encoding="utf-8")
		with pytest.raises(ValueError, match="positive whole number"):
			load_daily_alert_capacity(config)


def test_committed_capacity_is_250_and_locked_threshold_is_unchanged() -> None:
	config_path = PROJECT_ROOT / "reports" / "threshold_config.json"
	lock = json.loads((PROJECT_ROOT / "reports" / "final_model_selection.json").read_text(encoding="utf-8"))

	assert load_daily_alert_capacity(config_path) == 250
	assert load_configured_threshold("models/random_forest__class_weight.joblib", config_path) == 0.10
	assert lock["model"] == "random_forest__class_weight.joblib" and lock["threshold"] == 0.10
