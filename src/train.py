"""Train and compare leakage-safe fraud detection experiments.

By default every model is scored on the VALIDATION split only. The test split is
created (so it is never trained on) but no model is scored on it until
``--final-evaluation`` is passed at the end of the project.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

try:
	from .data_loader import discover_csv, load_dataset
	from .modeling import (
		RESULT_COLUMNS,
		evaluate_estimator,
		prepare_model_splits,
		save_confusion_matrix,
		save_curve_plots,
		save_metric_comparison,
	)
	from .preprocessing import (
		DUPLICATE_POLICIES,
		build_preprocessor,
		build_sampling_pipeline,
		describe_preprocessing,
	)
	from .reproducibility import (
		append_run_history,
		display_path,
		environment_info,
		file_sha256,
		git_state,
		save_split_assignments,
		split_fingerprint,
		split_summary_frame,
	)
except ImportError:
	from data_loader import discover_csv, load_dataset
	from modeling import (
		RESULT_COLUMNS,
		evaluate_estimator,
		prepare_model_splits,
		save_confusion_matrix,
		save_curve_plots,
		save_metric_comparison,
	)
	from preprocessing import (
		DUPLICATE_POLICIES,
		build_preprocessor,
		build_sampling_pipeline,
		describe_preprocessing,
	)
	from reproducibility import (
		append_run_history,
		display_path,
		environment_info,
		file_sha256,
		git_state,
		save_split_assignments,
		split_fingerprint,
		split_summary_frame,
	)


STRATEGIES = ("class_weight", "random_under_sampler", "smote")
MODEL_NAMES = ("logistic_regression", "decision_tree", "random_forest", "xgboost")
BASELINE_EXPERIMENT = "logistic_regression__class_weight"


def build_models(
	strategy: str = "class_weight",
	random_state: int = 42,
	training_target: pd.Series | None = None,
) -> dict[str, Any]:
	"""Return the required estimators configured for one imbalance strategy."""
	if strategy not in STRATEGIES:
		raise ValueError(f"strategy must be one of: {', '.join(STRATEGIES)}")
	weighted = strategy == "class_weight"
	class_weight = "balanced" if weighted else None
	models: dict[str, Any] = {
		"logistic_regression": LogisticRegression(
			max_iter=1000, class_weight=class_weight, random_state=random_state
		),
		"decision_tree": DecisionTreeClassifier(
			max_depth=12, class_weight=class_weight, random_state=random_state
		),
		"random_forest": RandomForestClassifier(
			n_estimators=100,
			class_weight="balanced_subsample" if weighted else None,
			n_jobs=-1,
			random_state=random_state,
		),
	}
	try:
		from xgboost import XGBClassifier

		positive_weight = 1.0
		if weighted and training_target is not None:
			counts = training_target.value_counts()
			positive_weight = float(counts.get(0, 0) / max(counts.get(1, 1), 1))
		models["xgboost"] = XGBClassifier(
			n_estimators=100,
			max_depth=6,
			learning_rate=0.08,
			eval_metric="logloss",
			tree_method="hist",
			scale_pos_weight=positive_weight,
			n_jobs=-1,
			random_state=random_state,
		)
	except ImportError:
		pass
	return models


def _hyperparameters(estimator: Any) -> dict[str, Any]:
	return {
		key: value if value is None or isinstance(value, (bool, int, float, str)) else str(value)
		for key, value in estimator.get_params().items()
	}


def _sampler_settings(strategy: str, random_state: int) -> dict[str, Any]:
	if strategy == "random_under_sampler":
		return {"class": "RandomUnderSampler", "sampling_strategy": "auto", "random_state": random_state}
	if strategy == "smote":
		return {"class": "SMOTE", "sampling_strategy": "auto", "k_neighbors": 5, "random_state": random_state}
	return {"class": None, "note": "no resampling; imbalance handled by class weights"}


def _write_json(path: Path, payload: Any) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def train_models(
	data_path: str | Path | None = None,
	target_column: str | None = None,
	output_dir: str | Path = "models",
	reports_dir: str | Path = "reports",
	strategies: tuple[str, ...] = STRATEGIES,
	random_state: int = 42,
	model_names: tuple[str, ...] = MODEL_NAMES,
	duplicate_policy: str = "group",
	final_evaluation: bool = False,
) -> dict[str, Any]:
	"""Train the selected experiments and save validation (and optionally test) reports."""
	if any(strategy not in STRATEGIES for strategy in strategies):
		raise ValueError(f"strategies must be selected from: {', '.join(STRATEGIES)}")
	source = Path(data_path) if data_path else discover_csv()
	data = load_dataset(source)
	prepared = prepare_model_splits(
		data,
		target_column=target_column,
		random_state=random_state,
		duplicate_policy=duplicate_policy,
	)
	models_path = Path(output_dir)
	reports_path = Path(reports_dir)
	validation_figures = reports_path / "figures" / "validation"
	test_figures = reports_path / "figures" / "final_test"
	models_path.mkdir(parents=True, exist_ok=True)
	validation_figures.mkdir(parents=True, exist_ok=True)

	fitted_preprocessor = build_preprocessor(prepared["x_train"]).fit(prepared["x_train"])
	preprocessing_config = {
		"feature_engineering": {
			"amount_log": "log1p(max(Amount, 0))",
			"hours_since_start_mod24": (
				"(Time // 3600) % 24. Time is seconds since the first transaction in the "
				"dataset, so this is the hour within each 24-hour window counted from the "
				"first transaction. It is NOT the real hour of the day."
			),
		},
		"input_columns": prepared["feature_columns"],
		"column_transformer": describe_preprocessing(fitted_preprocessor),
		"fitted_on": "training split only",
		"duplicate_policy": duplicate_policy,
		"split_fractions": prepared["split_fractions"],
		"stratified_by": prepared["target_column"],
		"random_state": random_state,
		"imbalance_samplers": {
			strategy: _sampler_settings(strategy, random_state) for strategy in strategies
		},
	}
	joblib.dump(
		{
			"preprocessor": fitted_preprocessor,
			"feature_columns": prepared["feature_columns"],
			"target_column": prepared["target_column"],
			"duplicate_policy": duplicate_policy,
			"random_state": random_state,
		},
		models_path / "preprocessing.joblib",
	)

	validation_results: list[dict[str, Any]] = []
	test_results: list[dict[str, Any]] = []
	validation_curves: list[dict[str, Any]] = []
	test_curves: list[dict[str, Any]] = []
	hyperparameters: dict[str, Any] = {}
	for strategy in strategies:
		strategy_models = build_models(strategy, random_state, prepared["y_train"])
		strategy_models = {
			name: model for name, model in strategy_models.items() if name in model_names
		}
		if strategy == "smote":
			# SMOTE is limited to the linear baseline: synthetic samples make tree
			# ensembles much more expensive without a matching benefit in this study.
			strategy_models = {
				name: model for name, model in strategy_models.items() if name == "logistic_regression"
			}
		for model_name, estimator in strategy_models.items():
			experiment_name = f"{model_name}__{strategy}"
			hyperparameters[experiment_name] = {
				"estimator": type(estimator).__name__,
				"params": _hyperparameters(estimator),
				"sampler": _sampler_settings(strategy, random_state),
			}
			pipeline = build_sampling_pipeline(
				estimator,
				build_preprocessor(prepared["x_train"]),
				strategy,
				random_state,
			)
			pipeline.fit(prepared["x_train"], prepared["y_train"])
			joblib.dump(pipeline, models_path / f"{experiment_name}.joblib")

			validation_metrics = evaluate_estimator(
				pipeline, prepared["x_validation"], prepared["y_validation"]
			)
			validation_results.append(
				{"Model": model_name, "ImbalanceStrategy": strategy, **validation_metrics}
			)
			save_confusion_matrix(
				validation_metrics,
				f"{experiment_name} (validation, threshold 0.5)",
				validation_figures / f"{experiment_name}_confusion_matrix.png",
			)
			validation_curves.append(
				{
					"label": experiment_name,
					"y_true": prepared["y_validation"],
					"probabilities": pipeline.predict_proba(prepared["x_validation"])[:, 1],
					**validation_metrics,
				}
			)

			if final_evaluation:
				test_figures.mkdir(parents=True, exist_ok=True)
				test_metrics = evaluate_estimator(pipeline, prepared["x_test"], prepared["y_test"])
				test_results.append(
					{"Model": model_name, "ImbalanceStrategy": strategy, **test_metrics}
				)
				save_confusion_matrix(
					test_metrics,
					f"{experiment_name} (final test, threshold 0.5)",
					test_figures / f"{experiment_name}_confusion_matrix.png",
				)
				test_curves.append(
					{
						"label": experiment_name,
						"y_true": prepared["y_test"],
						"probabilities": pipeline.predict_proba(prepared["x_test"])[:, 1],
						**test_metrics,
					}
				)

	validation_frame = pd.DataFrame(validation_results, columns=RESULT_COLUMNS)
	validation_frame.to_csv(reports_path / "validation_comparison.csv", index=False)
	save_curve_plots(validation_curves, validation_figures, "validation")
	save_metric_comparison(
		validation_frame, validation_figures / "model_metric_comparison.png", "validation"
	)
	if final_evaluation:
		test_frame = pd.DataFrame(test_results, columns=RESULT_COLUMNS)
		test_frame.to_csv(reports_path / "final_test_comparison.csv", index=False)
		save_curve_plots(test_curves, test_figures, "final test")
		save_metric_comparison(test_frame, test_figures / "model_metric_comparison.png", "final test")

	assignments_path = save_split_assignments(prepared["split_assignments"], reports_path)
	split_summary_frame(prepared["split_distributions"]).to_csv(
		reports_path / "split_summary.csv", index=False
	)
	_write_json(reports_path / "preprocessing_config.json", preprocessing_config)
	_write_json(reports_path / "model_hyperparameters.json", hyperparameters)

	baseline = next(
		(
			row
			for row in validation_results
			if f"{row['Model']}__{row['ImbalanceStrategy']}" == BASELINE_EXPERIMENT
		),
		None,
	)
	if baseline is not None:
		_write_json(
			reports_path / "baseline_logistic_regression.json",
			{
				"experiment": BASELINE_EXPERIMENT,
				"role": "first simple baseline",
				"split": "validation",
				"threshold": 0.5,
				"fraud_class_metrics": {
					key: baseline[key] for key in ("Precision", "Recall", "F1", "PR-AUC", "ROC-AUC")
				},
				"confusion_matrix": {
					"TP": baseline["True Positives"],
					"FP": baseline["False Positives"],
					"TN": baseline["True Negatives"],
					"FN": baseline["False Negatives"],
				},
				"hyperparameters": hyperparameters[BASELINE_EXPERIMENT],
			},
		)

	configuration = {
		"source": display_path(source),
		"source_sha256": file_sha256(source),
		"target_column": prepared["target_column"],
		"random_state": random_state,
		"split": {
			"method": (
				"stratified two-stage train_test_split on duplicate groups"
				if duplicate_policy != "keep"
				else "stratified two-stage train_test_split on rows"
			),
			"fractions": prepared["split_fractions"],
			"assignments_file": display_path(assignments_path),
			"fingerprint": split_fingerprint(prepared["split_assignments"]),
			"distributions": prepared["split_distributions"],
		},
		"duplicates": {
			"policy": duplicate_policy,
			"rows_removed": prepared["duplicate_rows_removed"],
			**prepared["duplicate_summary"],
		},
		"strategies": list(strategies),
		"models": sorted({row["Model"] for row in validation_results}),
		"preprocessing_config_file": display_path(reports_path / "preprocessing_config.json"),
		"hyperparameters_file": display_path(reports_path / "model_hyperparameters.json"),
		"evaluation": {
			"selection_split": "validation",
			"decision_threshold": 0.5,
			"test_set_evaluated": final_evaluation,
		},
		"validation_results": validation_results,
		"environment": environment_info(),
		"git": git_state(),
	}
	if final_evaluation:
		configuration["final_test_results"] = test_results
	_write_json(reports_path / "experiment_config.json", configuration)
	_write_json(
		models_path / "metadata.json",
		{
			"target_column": prepared["target_column"],
			"feature_columns": prepared["feature_columns"],
			"models": [f"{row['Model']}__{row['ImbalanceStrategy']}" for row in validation_results],
			"random_state": random_state,
			"duplicate_policy": duplicate_policy,
			"split_fingerprint": configuration["split"]["fingerprint"],
		},
	)
	append_run_history(
		reports_path,
		{
			"command": "train",
			"source_sha256": configuration["source_sha256"],
			"random_state": random_state,
			"duplicate_policy": duplicate_policy,
			"split_fingerprint": configuration["split"]["fingerprint"],
			"test_set_evaluated": final_evaluation,
			"git": configuration["git"],
			"validation_results": validation_results,
		},
	)
	return configuration


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--data", help="Path to the input CSV; defaults to data/raw/creditcard.csv")
	parser.add_argument("--target", help="Fraud label column name")
	parser.add_argument("--output-dir", default="models")
	parser.add_argument("--reports-dir", default="reports")
	parser.add_argument("--random-state", type=int, default=42)
	parser.add_argument(
		"--strategies",
		nargs="+",
		choices=STRATEGIES,
		default=list(STRATEGIES),
		help="Imbalance strategies to compare",
	)
	parser.add_argument(
		"--models",
		nargs="+",
		choices=MODEL_NAMES,
		default=list(MODEL_NAMES),
		help="Models to train (e.g. --models logistic_regression for the baseline only)",
	)
	parser.add_argument(
		"--duplicate-policy",
		choices=DUPLICATE_POLICIES,
		default="group",
		help="How exact duplicate rows are handled (default: keep them and split by group)",
	)
	parser.add_argument(
		"--final-evaluation",
		action="store_true",
		help="Also score every model on the held-out TEST split. Use only once, at the end.",
	)
	args = parser.parse_args()
	configuration = train_models(
		args.data,
		args.target,
		args.output_dir,
		args.reports_dir,
		tuple(args.strategies),
		args.random_state,
		tuple(args.models),
		args.duplicate_policy,
		args.final_evaluation,
	)
	print(json.dumps({key: configuration[key] for key in ("split", "duplicates", "evaluation")}, indent=2))


if __name__ == "__main__":
	main()
