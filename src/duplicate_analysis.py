"""Duplicate-row sensitivity analysis for the logistic regression baseline.

Exact duplicate rows may be data-entry errors or genuinely repeated transactions;
the anonymised data cannot tell us which. This script measures how much the choice
matters by training the same baseline under three policies and scoring each on its
own validation split:

* ``group``  - keep every row, split by duplicate group (the project default)
* ``remove`` - keep one copy of each identical row
* ``keep``   - keep every row and split row by row (copies can cross splits)

For each policy it also counts validation rows that have an identical copy in the
training split, which is the leakage that duplicates can cause. The test split is
never scored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression

try:
	from .data_loader import discover_csv, load_dataset
	from .modeling import RESULT_COLUMNS, evaluate_estimator, prepare_model_splits
	from .preprocessing import DUPLICATE_POLICIES, build_preprocessor, build_sampling_pipeline
	from .reproducibility import append_run_history, display_path, file_sha256
except ImportError:
	from data_loader import discover_csv, load_dataset
	from modeling import RESULT_COLUMNS, evaluate_estimator, prepare_model_splits
	from preprocessing import DUPLICATE_POLICIES, build_preprocessor, build_sampling_pipeline
	from reproducibility import append_run_history, display_path, file_sha256


def leaked_validation_rows(assignments: pd.DataFrame) -> dict[str, int]:
	"""Count validation rows whose identical copy sits in the training split."""
	kept = assignments[assignments["split"] != "removed_duplicate"]
	train_groups = set(kept.loc[kept["split"] == "train", "duplicate_group"])
	validation = kept[kept["split"] == "validation"]
	leaked = validation["duplicate_group"].isin(train_groups)
	target_column = assignments.columns[-1]
	return {
		"validation_rows_with_copy_in_train": int(leaked.sum()),
		"validation_fraud_rows_with_copy_in_train": int(validation.loc[leaked, target_column].sum()),
	}


def run_duplicate_analysis(
	data_path: str | Path | None = None,
	reports_dir: str | Path = "reports",
	random_state: int = 42,
	policies: tuple[str, ...] = DUPLICATE_POLICIES,
) -> dict[str, Any]:
	source = Path(data_path) if data_path else discover_csv()
	data = load_dataset(source)
	rows: list[dict[str, Any]] = []
	summary: dict[str, Any] | None = None
	for policy in policies:
		prepared = prepare_model_splits(data, random_state=random_state, duplicate_policy=policy)
		summary = summary or prepared["duplicate_summary"]
		pipeline = build_sampling_pipeline(
			LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
			build_preprocessor(prepared["x_train"]),
			"class_weight",
			random_state,
		)
		pipeline.fit(prepared["x_train"], prepared["y_train"])
		metrics = evaluate_estimator(pipeline, prepared["x_validation"], prepared["y_validation"])
		distributions = prepared["split_distributions"]
		rows.append(
			{
				"DuplicatePolicy": policy,
				"RowsRemoved": prepared["duplicate_rows_removed"],
				"TrainRows": distributions["train"]["rows"],
				"TrainFraud": distributions["train"]["fraud"],
				"ValidationRows": distributions["validation"]["rows"],
				"ValidationFraud": distributions["validation"]["fraud"],
				**leaked_validation_rows(prepared["split_assignments"]),
				**{key: metrics[key] for key in RESULT_COLUMNS[2:]},
			}
		)
	reports_path = Path(reports_dir)
	reports_path.mkdir(parents=True, exist_ok=True)
	frame = pd.DataFrame(rows)
	frame.to_csv(reports_path / "duplicate_analysis.csv", index=False)
	result = {
		"source": display_path(source),
		"source_sha256": file_sha256(source),
		"random_state": random_state,
		"model": "logistic_regression__class_weight (threshold 0.5)",
		"split_scored": "validation",
		"duplicate_summary": summary,
		"policies": rows,
	}
	(reports_path / "duplicate_analysis.json").write_text(
		json.dumps(result, indent=2), encoding="utf-8"
	)
	append_run_history(reports_path, {"command": "duplicate_analysis", **result})
	return result


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--data")
	parser.add_argument("--reports-dir", default="reports")
	parser.add_argument("--random-state", type=int, default=42)
	args = parser.parse_args()
	result = run_duplicate_analysis(args.data, args.reports_dir, args.random_state)
	print(json.dumps(result, indent=2))


if __name__ == "__main__":
	main()
