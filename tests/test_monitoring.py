from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.monitoring import (
	MIN_RECORDS,
	bin_shares,
	build_baseline,
	compare_to_baseline,
	population_stability_index,
	psi_status,
	quantile_edges,
)
from src.schemas import RAW_TRANSACTION_COLUMNS
from tests.conftest import _synthetic_transactions


def _frame(rows: int, seed: int, amount_scale: float = 1.0) -> pd.DataFrame:
	rng = np.random.default_rng(seed)
	return pd.DataFrame(
		{
			"Amount": rng.gamma(2.0, 40.0, size=rows) * amount_scale,
			"V14": rng.normal(size=rows),
			"V12": rng.normal(size=rows),
			"V10": rng.normal(size=rows),
			"V4": rng.normal(size=rows),
		}
	)


def _baseline() -> dict:
	frame = _frame(5000, seed=1)
	scores = np.random.default_rng(2).beta(0.3, 20, size=5000)
	return build_baseline(frame, scores, threshold=0.10)


def test_psi_is_zero_for_identical_shares_and_status_bands_match_the_spec() -> None:
	assert population_stability_index([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0)
	assert population_stability_index([0.5, 0.5], [0.9, 0.1]) > 0.25
	assert psi_status(0.0999) == "ok"
	assert psi_status(0.10) == "warn"
	assert psi_status(0.25) == "warn"
	assert psi_status(0.2501) == "alert"


def test_bins_use_training_quantiles_and_cover_every_value() -> None:
	values = np.arange(100, dtype=float)
	edges = quantile_edges(values, bins=4)

	assert edges == pytest.approx([24.75, 49.5, 74.25])
	shares = bin_shares([-1000, 10, 49.5, 1000], edges)
	assert sum(shares) == pytest.approx(1.0)
	assert shares == [0.5, 0.0, 0.25, 0.25]  # a value equal to an edge goes to the upper bin


def test_baseline_records_score_distribution_alert_rate_and_feature_summaries() -> None:
	baseline = _baseline()

	assert baseline["threshold"] == 0.10
	assert 0.10 in baseline["score"]["bin_edges"]
	assert 0.0 < baseline["score"]["expected_alert_rate"] < 1.0
	assert set(baseline["features"]) == {"Amount", "V14", "V12", "V10", "V4"}
	for summary in baseline["features"].values():
		assert {"mean", "std", "quantiles", "bin_edges", "bin_shares"} <= set(summary)
		assert sum(summary["bin_shares"]) == pytest.approx(1.0)


def test_compare_needs_30_records_and_flags_drift() -> None:
	baseline = _baseline()
	stable = _frame(2000, seed=3)
	stable_scores = np.random.default_rng(4).beta(0.3, 20, size=2000)
	drifted = _frame(2000, seed=5, amount_scale=10.0)

	too_few = compare_to_baseline(baseline, stable.head(MIN_RECORDS - 1).to_dict("records"), stable_scores[: MIN_RECORDS - 1].tolist())
	ok = compare_to_baseline(baseline, stable.to_dict("records"), stable_scores.tolist())
	alert = compare_to_baseline(baseline, drifted.to_dict("records"), stable_scores.tolist())

	assert too_few["status"] == "insufficient_data"
	assert ok["status"] == "ok"
	assert ok["score"]["psi"] < 0.1
	assert alert["status"] == "alert"
	assert alert["features"]["Amount"]["status"] == "alert"
	assert alert["features"]["V14"]["status"] == "ok"
	assert "Amount" in alert["message"]


def _rows(frame: pd.DataFrame) -> list[dict[str, float]]:
	return [{column: float(row[column]) for column in RAW_TRANSACTION_COLUMNS} for _, row in frame.iterrows()]


def test_api_monitoring_uses_the_baseline_and_detects_amount_drift() -> None:
	from backend.main import app

	normal = _synthetic_transactions(rows=200, seed=11).drop(columns=["Class"])
	drifted = normal.copy()
	drifted["Amount"] = drifted["Amount"] * 50
	with TestClient(app) as client:
		few = client.get("/monitoring", params={"window": 10}).json()
		assert client.post("/predict/batch", json={"transactions": _rows(normal)}).status_code == 200
		stable = client.get("/monitoring", params={"window": 200}).json()
		assert client.post("/predict/batch", json={"transactions": _rows(drifted)}).status_code == 200
		shifted = client.get("/monitoring", params={"window": 200}).json()
		invalid = client.get("/monitoring", params={"window": 0})

	assert few["drift"]["status"] == "insufficient_data"
	assert few["drift"]["baseline"] == "configured"
	assert stable["drift"]["sample_size"] == 200
	assert stable["drift"]["features"]["Amount"]["status"] != "alert"
	assert shifted["drift"]["status"] == "alert"
	assert shifted["drift"]["features"]["Amount"]["status"] == "alert"
	assert shifted["drift"]["features"]["Amount"]["psi"] > stable["drift"]["features"]["Amount"]["psi"]
	assert {"capacity", "in_queue", "overflow"} <= set(shifted["review_queue"])
	assert invalid.status_code == 400


def test_api_monitoring_without_baseline_says_how_to_build_it(monkeypatch, tmp_path) -> None:
	import backend.main as backend

	monkeypatch.setattr(backend, "MONITORING_BASELINE_PATH", tmp_path / "monitoring_baseline.json")
	with TestClient(backend.app) as client:
		drift = client.get("/monitoring").json()["drift"]

	assert drift["baseline"] == "not_configured"
	assert "src.build_monitoring_baseline" in drift["message"]
