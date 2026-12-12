"""Make a fresh clone runnable: extract the dataset and train the approved model if missing.

Each step is skipped when its output already exists:

1. **Dataset.** If ``data/raw/creditcard.csv`` is missing, extract it from
   ``creditcard.csv.zip`` and check its SHA-256 against ``reports/experiment_config.json``.
2. **Model.** If the approved model (``FRAUD_MODEL_PATH``, default
   ``models/random_forest__class_weight.joblib``) is missing, train it with the same code,
   seed, split and hyperparameters as ``python -m src.train``. Only the validation split
   is scored; the test split is never scored (``final_evaluation`` stays ``False``).

Training writes its reports to ``reports/tmp/bootstrap/`` (git-ignored) and only copies
missing model files into ``models/``, so the committed reports, ``models/metadata.json``
and any existing model file are never overwritten.

Usage (from the project root)::

    python scripts/bootstrap.py               # extract + train if needed
    python scripts/bootstrap.py --check       # report what is missing; exit 1 if anything is
    python scripts/bootstrap.py --all-models  # train all 9 experiments, not only the approved one
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import configured_data_dir, configured_model_path, configured_reports_dir  # noqa: E402
from src.reproducibility import file_sha256  # noqa: E402

DATASET_FILE = "creditcard.csv"
DEFAULT_ZIP_PATH = PROJECT_ROOT / "creditcard.csv.zip"
SCRATCH_DIR = PROJECT_ROOT / "reports" / "tmp" / "bootstrap"


class BootstrapError(RuntimeError):
	"""A step could not run; the message says what to do."""


def _log(message: str) -> None:
	print(f"[bootstrap] {message}", flush=True)


def _relative(path: Path) -> str:
	try:
		return path.resolve().relative_to(PROJECT_ROOT).as_posix()
	except ValueError:
		return str(path)


def expected_dataset_sha256(reports_dir: Path) -> str | None:
	"""SHA-256 of the dataset the committed results were produced from, if recorded."""
	path = reports_dir / "experiment_config.json"
	if not path.is_file():
		return None
	return json.loads(path.read_text(encoding="utf-8")).get("source_sha256")


def ensure_dataset(
	data_dir: Path,
	zip_path: Path = DEFAULT_ZIP_PATH,
	expected_sha256: str | None = None,
) -> Path:
	"""Return the labelled dataset, extracting it from the zip when it is missing."""
	target = data_dir / DATASET_FILE
	if target.is_file():
		_log(f"Dataset found: {_relative(target)}")
		if expected_sha256 and file_sha256(target) != expected_sha256:
			_log(
				"WARNING: the dataset differs from the file the committed results were produced "
				"from. Split verification in src.thresholding / src.feedback_checks will fail."
			)
		return target
	if not zip_path.is_file():
		raise BootstrapError(
			f"{_relative(target)} is missing and {_relative(zip_path)} was not found. Put the "
			"labelled creditcard.csv in data/raw/ or restore creditcard.csv.zip in the project root."
		)
	with zipfile.ZipFile(zip_path) as archive:
		if DATASET_FILE not in archive.namelist():
			raise BootstrapError(f"{_relative(zip_path)} does not contain {DATASET_FILE}.")
		data_dir.mkdir(parents=True, exist_ok=True)
		partial = target.with_suffix(".csv.partial")
		# Extract only the expected member, to an explicit path (no path traversal).
		with archive.open(DATASET_FILE) as source, partial.open("wb") as destination:
			shutil.copyfileobj(source, destination, length=1 << 20)
	if expected_sha256 and file_sha256(partial) != expected_sha256:
		partial.unlink(missing_ok=True)
		raise BootstrapError(
			f"The extracted {DATASET_FILE} does not match the SHA-256 recorded in "
			"reports/experiment_config.json; the zip may be damaged."
		)
	partial.replace(target)
	_log(f"Extracted {_relative(zip_path)} -> {_relative(target)}")
	return target


def parse_experiment_name(model_path: Path) -> tuple[str, str]:
	"""Split ``random_forest__class_weight.joblib`` into (model family, imbalance strategy)."""
	from src.train import MODEL_NAMES, STRATEGIES

	parts = model_path.stem.split("__")
	if len(parts) != 2 or parts[0] not in MODEL_NAMES or parts[1] not in STRATEGIES:
		raise BootstrapError(
			f"Cannot train {model_path.name}: expected <model>__<strategy>.joblib with model in "
			f"{MODEL_NAMES} and strategy in {STRATEGIES}."
		)
	return parts[0], parts[1]


def all_experiment_files() -> list[str]:
	"""File names ``src.train`` produces by default (SMOTE only for logistic regression)."""
	from src.train import MODEL_NAMES, STRATEGIES

	return [
		f"{model}__{strategy}.joblib"
		for strategy in STRATEGIES
		for model in MODEL_NAMES
		if strategy != "smote" or model == "logistic_regression"
	]


def ensure_model(
	model_path: Path,
	data_path: Path,
	reports_dir: Path,
	all_models: bool = False,
	scratch_dir: Path = SCRATCH_DIR,
	train: Callable[..., dict[str, Any]] | None = None,
) -> bool:
	"""Train the approved model (or, with ``all_models``, every missing experiment) if its
	file is missing. Return True when training ran."""
	missing_others = (
		[name for name in all_experiment_files() if not (model_path.parent / name).is_file()]
		if all_models
		else []
	)
	if model_path.is_file() and not missing_others:
		_log(f"Model found: {_relative(model_path)} (not retrained)")
		return False
	if train is None:
		from src.train import train_models as train

	from src.reproducibility import load_experiment_config

	experiment = load_experiment_config(reports_dir)
	random_state = int(experiment.get("random_state", 42))
	duplicate_policy = experiment.get("duplicates", {}).get("policy", "group")
	if all_models:
		from src.train import MODEL_NAMES, STRATEGIES

		model_names, strategies = MODEL_NAMES, STRATEGIES
	else:
		family, strategy = parse_experiment_name(model_path)
		model_names, strategies = (family,), (strategy,)

	scratch_models = scratch_dir / "models"
	scratch_reports = scratch_dir / "reports"
	_log(
		f"Model missing: training {', '.join(model_names)} ({', '.join(strategies)}) on the "
		f"training split, seed {random_state}, duplicate policy '{duplicate_policy}'. "
		"Only the validation split is scored. This takes a few minutes."
	)
	configuration = train(
		data_path,
		output_dir=scratch_models,
		reports_dir=scratch_reports,
		strategies=tuple(strategies),
		random_state=random_state,
		model_names=tuple(model_names),
		duplicate_policy=duplicate_policy,
		final_evaluation=False,
	)
	expected_fingerprint = experiment.get("split", {}).get("fingerprint")
	actual_fingerprint = configuration.get("split", {}).get("fingerprint")
	if expected_fingerprint and actual_fingerprint != expected_fingerprint:
		_log(
			"WARNING: the training split differs from the split recorded in "
			"reports/experiment_config.json (different data, seed or policy)."
		)
	elif expected_fingerprint:
		_log("Split matches reports/experiment_config.json.")

	model_path.parent.mkdir(parents=True, exist_ok=True)
	wanted = {model_path.name, *(all_experiment_files() if all_models else [])}
	for name in sorted(wanted):
		trained = scratch_models / name
		destination = model_path.parent / name
		if not trained.is_file() or destination.exists():
			continue  # never overwrite an existing (possibly locked) artifact
		shutil.copy2(trained, destination)
		_log(f"Saved {_relative(destination)}")
	if not model_path.is_file():
		raise BootstrapError(f"Training finished but {model_path.name} was not produced.")
	_report_lock_status(model_path, reports_dir)
	return True


def _report_lock_status(model_path: Path, reports_dir: Path) -> None:
	"""Say honestly whether the new file is the one the final selection was locked on."""
	lock_path = reports_dir / "final_model_selection.json"
	if not lock_path.is_file():
		return
	lock = json.loads(lock_path.read_text(encoding="utf-8"))
	if lock.get("model") != model_path.name:
		return
	if lock.get("model_sha256") == file_sha256(model_path):
		_log("The trained file is byte-identical to the locked model.")
		return
	_log(
		"NOTE: this freshly trained file is not byte-identical to the model locked in "
		"reports/final_model_selection.json (pickles differ across machines and package "
		"builds). The API works with it, but src.final_evaluation will refuse to run until "
		"the original locked model file is restored."
	)


def run(
	check_only: bool = False,
	all_models: bool = False,
	zip_path: Path = DEFAULT_ZIP_PATH,
) -> int:
	model_path = configured_model_path()
	data_dir = configured_data_dir()
	reports_dir = configured_reports_dir()
	if check_only:
		dataset_ok = (data_dir / DATASET_FILE).is_file()
		model_ok = model_path.is_file()
		_log(f"Dataset {_relative(data_dir / DATASET_FILE)}: {'present' if dataset_ok else 'MISSING'}")
		_log(f"Model {_relative(model_path)}: {'present' if model_ok else 'MISSING'}")
		return 0 if dataset_ok and model_ok else 1
	try:
		if model_path.is_file() and not all_models:
			# Nothing to train, but still extract the dataset for the demo samples.
			if (data_dir / DATASET_FILE).is_file() or zip_path.is_file():
				ensure_dataset(data_dir, zip_path, expected_dataset_sha256(reports_dir))
			_log(f"Model found: {_relative(model_path)} (not retrained). Ready.")
			return 0
		data_path = ensure_dataset(data_dir, zip_path, expected_dataset_sha256(reports_dir))
		ensure_model(model_path, data_path, reports_dir, all_models=all_models)
	except BootstrapError as error:
		_log(f"ERROR: {error}")
		return 1
	_log("Ready. Start the API with: python -m uvicorn backend.main:app --port 8000")
	return 0


def main(argv: list[str] | None = None) -> int:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--check", action="store_true", help="Only report whether the dataset and model exist.")
	parser.add_argument(
		"--all-models",
		action="store_true",
		help="Train every missing experiment (9 models), not only the approved one.",
	)
	parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP_PATH, help="Path to creditcard.csv.zip.")
	args = parser.parse_args(argv)
	return run(check_only=args.check, all_models=args.all_models, zip_path=args.zip)


if __name__ == "__main__":
	raise SystemExit(main())
