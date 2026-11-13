"""Feature engineering helpers for transaction-level fraud data."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


SECONDS_PER_HOUR = 3600


def _find_column(data: pd.DataFrame, names: tuple[str, ...]) -> str | None:
	normalized = {str(column).lower().replace(" ", "_"): column for column in data.columns}
	for name in names:
		if name in normalized:
			return normalized[name]
	return None


def _is_elapsed_seconds(values: pd.Series) -> bool:
	"""Return True when a time column holds plain numbers (elapsed seconds), not timestamps."""
	if pd.api.types.is_numeric_dtype(values):
		return True
	numeric = pd.to_numeric(values, errors="coerce")
	return bool(numeric.notna().all())


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
	"""Add safe, schema-adaptive transaction features without removing source columns.

	Time handling depends on what the time column actually contains:

	* Numeric values (the credit-card dataset's ``Time``) are seconds elapsed since the
	  first transaction in the dataset. They are not clock time, so no hour-of-day or
	  day-of-week feature can be derived. The only derived feature is
	  ``hours_since_start_mod24``: whole hours since the first transaction, wrapped
	  into 24-hour windows. It is NOT the real hour of the day.
	* Real timestamps (strings or datetimes) produce ``transaction_hour`` and
	  ``transaction_day_of_week`` because those are genuine calendar values.
	"""
	features = data.copy()
	amount_column = _find_column(features, ("amount", "transaction_amount", "amt"))
	customer_column = _find_column(
		features, ("customer_id", "customer", "card_id", "cc_num", "account_id")
	)
	time_column = _find_column(
		features, ("transaction_time", "timestamp", "datetime", "date", "time")
	)

	if amount_column:
		amount = pd.to_numeric(features[amount_column], errors="coerce")
		features["amount_log"] = np.log1p(amount.clip(lower=0))
		if customer_column:
			grouped = features.groupby(customer_column, dropna=False)[amount_column]
			features["customer_average_amount"] = grouped.transform("mean")
			features["amount_deviation"] = amount - features["customer_average_amount"]
			features["customer_transaction_frequency"] = grouped.transform("count")

	if time_column:
		raw_time = features[time_column]
		if _is_elapsed_seconds(raw_time):
			elapsed_seconds = pd.to_numeric(raw_time, errors="coerce")
			features["hours_since_start_mod24"] = (elapsed_seconds // SECONDS_PER_HOUR) % 24
		else:
			parsed_time = pd.to_datetime(raw_time, errors="coerce")
			if parsed_time.notna().any():
				features["transaction_hour"] = parsed_time.dt.hour
				features["transaction_day_of_week"] = parsed_time.dt.dayofweek
				if customer_column:
					ordered = features.assign(_parsed_time=parsed_time).sort_values(
						[customer_column, "_parsed_time"]
					)
					intervals = (
						ordered.groupby(customer_column)["_parsed_time"].diff().dt.total_seconds()
					)
					features["previous_transaction_interval"] = intervals.reindex(features.index)

	object_columns = [
		column
		for column in features.columns
		if pd.api.types.is_object_dtype(features[column])
		or pd.api.types.is_string_dtype(features[column])
	]
	for column in object_columns:
		if re.search(r"category|merchant|location|type", str(column), re.IGNORECASE):
			features[column] = features[column].fillna("unknown").astype(str)
	return features
