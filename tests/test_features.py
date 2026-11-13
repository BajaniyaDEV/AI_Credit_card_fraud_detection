from __future__ import annotations

import pandas as pd

from src.features import engineer_features


def test_engineer_features_preserves_rows_and_adds_safe_features() -> None:
	data = pd.DataFrame(
		{
			"Amount": [10.0, None],
			"customer_id": ["a", "a"],
			"transaction_time": ["2026-01-01 01:00:00", "2026-01-01 02:00:00"],
			"merchant_category": ["retail", None],
		}
	)

	transformed = engineer_features(data)

	assert transformed.shape[0] == data.shape[0]
	assert {"amount_log", "customer_average_amount", "transaction_hour"}.issubset(
		transformed.columns
	)
	assert transformed["transaction_hour"].tolist() == [1, 2]
	assert transformed["merchant_category"].tolist() == ["retail", "unknown"]


def test_numeric_time_is_treated_as_elapsed_seconds_not_clock_time() -> None:
	# Time in the credit-card data is seconds since the first transaction.
	data = pd.DataFrame({"Time": [0.0, 3_599.0, 3_600.0, 90_000.0, 172_792.0], "Amount": [1.0] * 5})

	transformed = engineer_features(data)

	assert transformed["hours_since_start_mod24"].tolist() == [0, 0, 1, 1, 23]
	# No calendar features may be invented from elapsed seconds.
	assert "transaction_hour" not in transformed
	assert "transaction_day_of_week" not in transformed


def test_numeric_time_feature_varies_across_the_dataset() -> None:
	data = pd.DataFrame({"Time": [hour * 3_600.0 for hour in range(48)], "Amount": [5.0] * 48})

	transformed = engineer_features(data)

	assert transformed["hours_since_start_mod24"].nunique() == 24
