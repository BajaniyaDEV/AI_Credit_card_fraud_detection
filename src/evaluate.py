"""Re-evaluate saved fraud models with imbalance-aware metrics.

Scores the VALIDATION split by default. Scoring the held-out TEST split requires
``--split test --final-evaluation`` so it cannot happen by accident.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib

try:
	from .data_loader import discover_csv, load_dataset
	from .modeling import evaluate_estimator, prepare_model_splits
	from .reproducibility import load_experiment_config, verify_split
except ImportError:
	from data_loader import discover_csv, load_dataset
	from modeling import evaluate_estimator, prepare_model_splits
	from reproducibility import load_experiment_config, verify_split


SPLITS = ("validation", "test")


def check_split_allowed(split: str, final_evaluation: bool) -> None:
	"""Refuse to touch the test split unless the final evaluation was requested."""
	if split not in SPLITS:
		raise ValueError(f"split must be one of: {', '.join(SPLITS)}")
	if split == "test" and not final_evaluation:
		raise ValueError(
			"The test split is reserved for the final model comparison. "
			"Pass final_evaluation=True (--final-evaluation) to use it."
		)


def evaluate_saved_models(
	data_path: str | Path | None = None,
	models_dir: str | Path = "models",
	target_column: str | None = None,
	split: str = "validation",
	final_evaluation: bool = False,
	reports_dir: str | Path = "reports",
) -> list[dict[str, Any]]:
	"""Evaluate every saved model artifact on one split using the recorded split settings."""
	check_split_allowed(split, final_evaluation)
	source = Path(data_path) if data_path else discover_csv()
	data = load_dataset(source)
	experiment = load_experiment_config(reports_dir)
	prepared = prepare_model_splits(
		data,
		target_column=target_column,
		random_state=int(experiment.get("random_state", 42)),
		duplicate_policy=experiment.get("duplicates", {}).get("policy", "group"),
	)
	verify_split(prepared, experiment)
	rows = []
	for model_path in sorted(Path(models_dir).glob("*.joblib")):
		if model_path.name == "preprocessing.joblib":
			continue
		model = joblib.load(model_path)
		metrics = evaluate_estimator(model, prepared[f"x_{split}"], prepared[f"y_{split}"])
		model_name, _, strategy = model_path.stem.partition("__")
		rows.append({"Model": model_name, "ImbalanceStrategy": strategy, "Split": split, **metrics})
	return rows


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--data", help="Path to the input CSV; defaults to data/raw/creditcard.csv")
	parser.add_argument("--models", default="models")
	parser.add_argument("--reports-dir", default="reports")
	parser.add_argument("--target")
	parser.add_argument("--split", choices=SPLITS, default="validation")
	parser.add_argument("--final-evaluation", action="store_true")
	args = parser.parse_args()
	rows = evaluate_saved_models(
		args.data, args.models, args.target, args.split, args.final_evaluation, args.reports_dir
	)
	print(json.dumps(rows, indent=2))


if __name__ == "__main__":
	main()
