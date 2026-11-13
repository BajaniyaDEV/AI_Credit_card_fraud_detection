"""Leakage-safe preprocessing and split utilities for fraud detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler

try:
	from .data_loader import encode_target as resolve_target_encoding
	from .data_loader import infer_target_column as resolve_target_column
	from .data_loader import load_dataset
except ImportError:
	from data_loader import encode_target as resolve_target_encoding
	from data_loader import infer_target_column as resolve_target_column
	from data_loader import load_dataset


def load_data(path: str | Path) -> pd.DataFrame:
	"""Load a CSV dataset and fail with a useful message for unsupported files."""
	return load_dataset(path)


def infer_target_column(data: pd.DataFrame, target_column: str | None = None) -> str:
	"""Find the fraud label column using an explicit name or common conventions."""
	return resolve_target_column(data, target_column)


def encode_target(target: pd.Series) -> pd.Series:
	"""Convert common binary fraud labels to integers where zero means legitimate."""
	return resolve_target_encoding(target)


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
	"""Build a preprocessing transformer for mixed numeric and categorical data."""
	numeric_columns = features.select_dtypes(include="number").columns.tolist()
	categorical_columns = features.select_dtypes(exclude="number").columns.tolist()

	numeric_pipeline = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			("scaler", StandardScaler()),
		]
	)
	categorical_pipeline = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="most_frequent")),
			("onehot", OneHotEncoder(handle_unknown="ignore")),
		]
	)
	return ColumnTransformer(
		transformers=[
			("numeric", numeric_pipeline, numeric_columns),
			("categorical", categorical_pipeline, categorical_columns),
		],
		remainder="drop",
	)


def recommend_imbalance_strategy(target: pd.Series) -> dict[str, Any]:
	"""Recommend a conservative baseline; resampling remains an experiment."""
	counts = target.value_counts().sort_index()
	minority = int(counts.min())
	majority = int(counts.max())
	ratio = majority / minority if minority else float("inf")
	return {
		"counts": {str(label): int(count) for label, count in counts.items()},
		"imbalance_ratio": ratio,
		"recommendation": "class_weight",
		"reason": "Weighted learning preserves all observations; compare samplers only inside training folds.",
	}


def build_sampling_pipeline(
	estimator: Any,
	preprocessor: ColumnTransformer,
	strategy: str = "class_weight",
	random_state: int = 42,
) -> ImbPipeline:
	"""Build an optional training pipeline; samplers run after train-only preprocessing."""
	steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]
	if strategy == "random_under_sampler":
		steps.append(("sampler", RandomUnderSampler(random_state=random_state)))
	elif strategy == "smote":
		steps.append(("sampler", SMOTE(random_state=random_state)))
	elif strategy != "class_weight":
		raise ValueError("strategy must be class_weight, random_under_sampler, or smote")
	steps.append(("model", estimator))
	return ImbPipeline(steps=steps)


DUPLICATE_POLICIES = ("group", "remove", "keep")
SPLIT_FRACTIONS = {"train": 0.6, "validation": 0.2, "test": 0.2}


def find_duplicate_groups(features: pd.DataFrame) -> pd.Series:
	"""Give every row a group id; rows with identical feature values share an id.

	Ids follow the order in which each distinct row first appears, so they are
	deterministic for a given input file.
	"""
	return features.groupby(list(features.columns), sort=False, dropna=False).ngroup()


def summarize_duplicates(group_ids: pd.Series, target: pd.Series) -> dict[str, Any]:
	"""Count exact duplicates and check whether identical rows ever disagree on the label."""
	group_sizes = group_ids.map(group_ids.value_counts())
	in_duplicate_group = group_sizes > 1
	extra_copy = group_ids.duplicated(keep="first")
	labels_per_group = target.groupby(group_ids).nunique()
	return {
		"extra_copies": int(extra_copy.sum()),
		"fraud_extra_copies": int(target[extra_copy].sum()),
		"duplicate_groups": int(group_ids[in_duplicate_group].nunique()),
		"rows_in_duplicate_groups": int(in_duplicate_group.sum()),
		"fraud_rows_in_duplicate_groups": int(target[in_duplicate_group].sum()),
		"largest_group_size": int(group_sizes.max()) if len(group_sizes) else 0,
		"label_conflict_groups": int((labels_per_group > 1).sum()),
	}


def prepare_data(
	data: pd.DataFrame,
	target_column: str | None = None,
	test_size: float = SPLIT_FRACTIONS["test"],
	random_state: int = 42,
	validation_size: float = SPLIT_FRACTIONS["validation"],
	duplicate_policy: str = "group",
) -> dict[str, Any]:
	"""Create reproducible stratified train/validation/test splits.

	``duplicate_policy`` controls exact duplicate rows (identical in every feature):

	* ``group`` (default): keep every row, flag duplicates, and split by duplicate
	  group so identical rows always land in the same split. This keeps genuinely
	  repeated transactions while preventing a copy in training from leaking into
	  validation or test.
	* ``remove``: keep the first copy of each identical row and drop the rest.
	* ``keep``: keep every row and split row by row (copies can cross splits). This is
	  only used to measure leakage in the duplicate sensitivity analysis.

	Transformers are built from the training partition but are not fitted here.
	Returned frames keep the original 0-based row position from the source CSV as
	their index so the split can be saved and audited.
	"""
	if duplicate_policy not in DUPLICATE_POLICIES:
		raise ValueError(f"duplicate_policy must be one of: {', '.join(DUPLICATE_POLICIES)}")
	target_name = infer_target_column(data, target_column)
	clean_data = data.dropna(subset=[target_name]).copy()
	target = encode_target(clean_data.pop(target_name))
	features = clean_data

	group_ids = find_duplicate_groups(features)
	duplicate_summary = summarize_duplicates(group_ids, target)
	is_duplicate = group_ids.map(group_ids.value_counts()) > 1
	assignments = pd.DataFrame(
		{
			"row_index": features.index,
			"split": "removed_duplicate",
			"duplicate_group": group_ids.to_numpy(),
			"is_duplicate": is_duplicate.to_numpy(),
			target_name: target.to_numpy(),
		},
		index=features.index,
	)
	removed = pd.Series(False, index=features.index)
	if duplicate_policy == "remove":
		removed = group_ids.duplicated(keep="first")
		features, target, group_ids = features[~removed], target[~removed], group_ids[~removed]
	split_groups = (
		pd.Series(range(len(features)), index=features.index)
		if duplicate_policy == "keep"
		else group_ids
	)

	# Stratify on groups: a group is fraud when any of its rows is fraud (no group has
	# mixed labels in the credit-card data, which summarize_duplicates verifies).
	group_labels = target.groupby(split_groups).max()
	holdout_size = validation_size + test_size
	train_groups, holdout_groups = train_test_split(
		group_labels.index.to_numpy(),
		test_size=holdout_size,
		random_state=random_state,
		stratify=group_labels.to_numpy(),
	)
	validation_groups, test_groups = train_test_split(
		holdout_groups,
		test_size=test_size / holdout_size,
		random_state=random_state,
		stratify=group_labels.loc[holdout_groups].to_numpy(),
	)
	split = pd.Series("train", index=features.index, dtype=object)
	split[split_groups.isin(validation_groups)] = "validation"
	split[split_groups.isin(test_groups)] = "test"

	partitions = {
		name: (features[split == name], target[split == name])
		for name in ("train", "validation", "test")
	}
	assignments.loc[split.index, "split"] = split
	x_train, y_train = partitions["train"]
	x_validation, y_validation = partitions["validation"]
	x_test, y_test = partitions["test"]
	return {
		"target_column": target_name,
		"feature_columns": features.columns.tolist(),
		"preprocessor": build_preprocessor(x_train),
		"duplicate_policy": duplicate_policy,
		"duplicate_summary": duplicate_summary,
		"duplicate_rows_removed": int(removed.sum()),
		"split_assignments": assignments.reset_index(drop=True),
		"split_fractions": {
			"train": 1 - holdout_size,
			"validation": validation_size,
			"test": test_size,
		},
		"x_train": x_train,
		"x_validation": x_validation,
		"x_test": x_test,
		"y_train": y_train,
		"y_validation": y_validation,
		"y_test": y_test,
		"imbalance": recommend_imbalance_strategy(y_train),
		"split_distributions": {
			"train": _class_distribution(y_train),
			"validation": _class_distribution(y_validation),
			"test": _class_distribution(y_test),
		},
	}


def describe_preprocessing(preprocessor: ColumnTransformer) -> dict[str, Any]:
	"""Return the fitted preprocessing settings as JSON-friendly values."""
	description: dict[str, Any] = {}
	for name, pipeline, columns in preprocessor.transformers_:
		if name == "remainder":
			continue
		description[name] = {
			"columns": [str(column) for column in columns],
			"steps": {
				step_name: {
					"class": type(step).__name__,
					"params": {key: _jsonable(value) for key, value in step.get_params().items()},
				}
				for step_name, step in pipeline.steps
			},
		}
	description["remainder"] = preprocessor.remainder
	return description


def _jsonable(value: Any) -> Any:
	if value is None or isinstance(value, (bool, int, float, str)):
		return value
	return str(value)


def _class_distribution(target: pd.Series) -> dict[str, Any]:
	"""Return counts and fraud rate for one split."""
	counts = target.value_counts().reindex([0, 1], fill_value=0)
	return {
		"rows": int(len(target)),
		"non_fraud": int(counts[0]),
		"fraud": int(counts[1]),
		"fraud_rate": float(target.mean()),
	}


def save_preprocessing_artifact(prepared: dict[str, Any], output_path: str | Path) -> None:
	"""Persist the train-fitted preprocessor and schema metadata for inference."""
	artifact = {
		"preprocessor": prepared["preprocessor"].fit(prepared["x_train"]),
		"target_column": prepared["target_column"],
		"feature_columns": prepared["feature_columns"],
		"imbalance": prepared["imbalance"],
	}
	destination = Path(output_path)
	destination.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(artifact, destination)
