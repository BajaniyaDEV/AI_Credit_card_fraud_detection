"""Input validation shared by the dashboard and prediction API."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd


RAW_TRANSACTION_COLUMNS = ("Time", *(f"V{index}" for index in range(1, 29)), "Amount")


class TransactionValidationError(ValueError):
	"""Raised when a transaction does not match the trained model contract."""


def validate_transaction_frame(data: pd.DataFrame) -> pd.DataFrame:
	"""Validate and return a copy containing one or more model-ready input rows."""
	if data.empty:
		raise TransactionValidationError("The transaction data contains no rows.")

	missing_columns = [column for column in RAW_TRANSACTION_COLUMNS if column not in data]
	if missing_columns:
		raise TransactionValidationError(
			"Missing required columns: " + ", ".join(missing_columns)
		)
	extra_columns = [column for column in data.columns if column not in RAW_TRANSACTION_COLUMNS]
	if extra_columns:
		raise TransactionValidationError(
			"Unexpected columns are not allowed: " + ", ".join(map(str, extra_columns))
		)

	validated = data.loc[:, RAW_TRANSACTION_COLUMNS].copy()
	for column in RAW_TRANSACTION_COLUMNS:
		validated[column] = pd.to_numeric(validated[column], errors="coerce")
	invalid_columns = [column for column in RAW_TRANSACTION_COLUMNS if validated[column].isna().any()]
	if invalid_columns:
		raise TransactionValidationError(
			"Required columns contain missing or non-numeric values: "
			+ ", ".join(invalid_columns)
		)
	return validated


def validate_transaction(
	transaction: Mapping[str, object], *, require_canonical: bool = False
) -> dict[str, object]:
	"""Validate one transaction while retaining compatibility with custom pipelines."""
	if require_canonical or all(column in transaction for column in RAW_TRANSACTION_COLUMNS):
		validated = validate_transaction_frame(pd.DataFrame([dict(transaction)]))
		return {column: float(validated.iloc[0][column]) for column in RAW_TRANSACTION_COLUMNS}
	if not transaction:
		raise TransactionValidationError("The transaction contains no fields.")
	return dict(transaction)