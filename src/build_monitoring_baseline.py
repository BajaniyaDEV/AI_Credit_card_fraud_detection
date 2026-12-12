"""Build ``reports/monitoring_baseline.json`` for the drift monitor (TRAINING split only).

``python -m src.build_monitoring_baseline``

The baseline holds the locked random forest's score distribution on the training split,
the expected alert rate at the locked threshold, and the mean / std / quantiles / bin
shares of ``Amount``, ``V14``, ``V12``, ``V10`` and ``V4``. The API's ``/monitoring``
compares recent predictions with it (population stability index).

The training scores are in-sample. As a reference only (it is not part of the baseline),
the file also records the PSI of the validation split against the baseline, which shows
the level an unseen but undrifted sample reaches. The test split is never scored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

try:
	from .data_loader import discover_csv, load_dataset
	from .modeling import prepare_model_splits
	from .monitoring import build_baseline, compare_to_baseline
	from .reproducibility import (
		append_run_history,
		display_path,
		file_sha256,
		git_state,
		load_experiment_config,
		verify_split,
	)
	from .schemas import RAW_TRANSACTION_COLUMNS
	from .thresholding import load_configured_threshold, load_selection_lock
except ImportError:
	from data_loader import discover_csv, load_dataset
	from modeling import prepare_model_splits
	from monitoring import build_baseline, compare_to_baseline
	from reproducibility import (
		append_run_history,
		display_path,
		file_sha256,
		git_state,
		load_experiment_config,
		verify_split,
	)
	from schemas import RAW_TRANSACTION_COLUMNS
	from thresholding import load_configured_threshold, load_selection_lock


BASELINE_FILE = "monitoring_baseline.json"


def build_monitoring_baseline(
	data_path: str | Path | None = None,
	models_dir: str | Path = "models",
	reports_dir: str | Path = "reports",
	output_path: str | Path | None = None,
) -> dict[str, Any]:
	reports_path = Path(reports_dir)
	source = Path(data_path) if data_path else discover_csv()
	data = load_dataset(source)
	experiment = load_experiment_config(reports_path)
	random_state = int(experiment.get("random_state", 42))
	prepared = prepare_model_splits(
		data,
		random_state=random_state,
		duplicate_policy=experiment.get("duplicates", {}).get("policy", "group"),
	)
	verify_split(prepared, experiment)

	lock = load_selection_lock(reports_path) or {}
	model_name = lock.get("model", "random_forest__class_weight.joblib")
	model_path = Path(models_dir) / model_name
	threshold = load_configured_threshold(model_path, reports_path / "threshold_config.json")
	model = joblib.load(model_path)
	model_sha = file_sha256(model_path)
	train_scores = model.predict_proba(prepared["x_train"])[:, 1]

	baseline = {
		"command": "python -m src.build_monitoring_baseline",
		"created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
		"split": "train",
		"model": model_name,
		"model_stem": Path(model_name).stem,
		"model_sha256": model_sha,
		"model_matches_locked_sha256": lock.get("model_sha256") == model_sha if lock else None,
		"source": display_path(source),
		"source_sha256": file_sha256(source),
		"split_fingerprint": experiment.get("split", {}).get("fingerprint"),
		"fraud_rows": int(prepared["y_train"].sum()),
		**build_baseline(prepared["x_train"], train_scores, threshold),
		"score_note": "In-sample scores of the locked model on the training split.",
		"test_split_scored": False,
	}

	# Reference only: what an unseen, undrifted sample (validation) looks like against it.
	validation = prepared["x_validation"]
	reference = compare_to_baseline(
		baseline,
		validation[list(RAW_TRANSACTION_COLUMNS)].to_dict(orient="records"),
		model.predict_proba(validation)[:, 1].tolist(),
	)
	baseline["reference_check_on_validation"] = {
		"note": "Not used to build the baseline. Shows the PSI of unseen, undrifted data.",
		"rows": int(len(validation)),
		"status": reference["status"],
		"score_psi": reference["score"]["psi"],
		"observed_alert_rate": reference["score"]["observed_alert_rate"],
		"feature_psi": {name: entry["psi"] for name, entry in reference["features"].items()},
	}
	baseline["git"] = git_state()

	destination = Path(output_path) if output_path else reports_path / BASELINE_FILE
	destination.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
	append_run_history(
		reports_path,
		{
			"command": "build_monitoring_baseline",
			"test_set_evaluated": False,
			"split": "train",
			"model": model_name,
			"threshold": threshold,
			"expected_alert_rate": baseline["score"]["expected_alert_rate"],
			"output": display_path(destination),
		},
	)
	return baseline


def main(argv: list[str] | None = None) -> None:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--data")
	parser.add_argument("--models", default="models")
	parser.add_argument("--reports", default="reports")
	parser.add_argument("--output", help="Defaults to <reports>/monitoring_baseline.json")
	args = parser.parse_args(argv)
	baseline = build_monitoring_baseline(args.data, args.models, args.reports, args.output)
	reference = baseline["reference_check_on_validation"]
	print(
		f"Baseline from {baseline['rows']:,} training rows; expected alert rate at "
		f"{baseline['threshold']:.2f}: {baseline['score']['expected_alert_rate']:.4%}. "
		f"Validation reference: status {reference['status']}, score PSI {reference['score_psi']:.4f}."
	)


if __name__ == "__main__":
	main()
