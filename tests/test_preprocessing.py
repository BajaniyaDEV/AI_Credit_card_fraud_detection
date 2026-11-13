from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing import build_preprocessor, prepare_data


def _with_duplicates(small_dataset: pd.DataFrame) -> pd.DataFrame:
	# Row 0 (fraud) appears three times, row 5 (legitimate) twice.
	extra = small_dataset.iloc[[0, 0, 5]].copy()
	return pd.concat([small_dataset, extra], ignore_index=True)


def test_remove_policy_drops_extra_copies_and_preserves_stratification(small_dataset) -> None:
	prepared = prepare_data(_with_duplicates(small_dataset), random_state=42, duplicate_policy="remove")

	assert prepared["duplicate_rows_removed"] == 3
	assert sum(split["rows"] for split in prepared["split_distributions"].values()) == len(small_dataset)
	for split in ("train", "validation", "test"):
		assert prepared["split_distributions"][split]["fraud"] > 0

	transformed = build_preprocessor(prepared["x_train"]).fit_transform(prepared["x_train"])
	assert transformed.shape[0] == len(prepared["x_train"])


def test_group_policy_keeps_duplicates_in_the_same_split(small_dataset) -> None:
	data = _with_duplicates(small_dataset)
	prepared = prepare_data(data, random_state=42, duplicate_policy="group")
	assignments = prepared["split_assignments"]

	assert prepared["duplicate_rows_removed"] == 0
	assert len(assignments) == len(data)
	assert sum(split["rows"] for split in prepared["split_distributions"].values()) == len(data)
	assert assignments.groupby("duplicate_group")["split"].nunique().max() == 1
	assert int(assignments["is_duplicate"].sum()) == 5
	summary = prepared["duplicate_summary"]
	assert summary["extra_copies"] == 3
	assert summary["fraud_extra_copies"] == 2
	assert summary["duplicate_groups"] == 2
	assert summary["label_conflict_groups"] == 0


def test_split_is_reproducible_and_indexed_by_source_row(small_dataset) -> None:
	first = prepare_data(small_dataset, random_state=11)
	second = prepare_data(small_dataset, random_state=11)

	pd.testing.assert_frame_equal(first["split_assignments"], second["split_assignments"])
	assert set(first["x_validation"].index).issubset(set(small_dataset.index))
	assert first["split_assignments"]["row_index"].tolist() == list(small_dataset.index)


def test_unknown_duplicate_policy_is_rejected(small_dataset) -> None:
	with pytest.raises(ValueError, match="duplicate_policy"):
		prepare_data(small_dataset, duplicate_policy="drop_everything")
