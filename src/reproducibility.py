"""Helpers that record everything needed to reproduce an experiment run."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKED_PACKAGES = (
	"numpy",
	"pandas",
	"scikit-learn",
	"imbalanced-learn",
	"xgboost",
	"shap",
	"joblib",
)
SPLIT_ASSIGNMENTS_FILE = "split_assignments.csv.gz"


def display_path(path: str | Path) -> str:
	"""Return a portable, project-relative POSIX path when possible."""
	resolved = Path(path).resolve()
	try:
		return resolved.relative_to(PROJECT_ROOT).as_posix()
	except ValueError:
		return resolved.as_posix()


def file_sha256(path: str | Path) -> str:
	"""Return the SHA-256 of a file so the exact input data can be verified later."""
	digest = hashlib.sha256()
	with Path(path).open("rb") as handle:
		for block in iter(lambda: handle.read(1 << 20), b""):
			digest.update(block)
	return digest.hexdigest()


def git_state() -> dict[str, Any]:
	"""Return the current commit and whether uncommitted changes existed during the run."""
	try:
		commit = subprocess.run(
			["git", "rev-parse", "HEAD"],
			cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
		).stdout.strip()
		dirty = bool(
			subprocess.run(
				["git", "status", "--porcelain", "--untracked-files=no"],
				cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
			).stdout.strip()
		)
		return {"commit": commit, "uncommitted_changes": dirty}
	except (OSError, subprocess.CalledProcessError):
		return {"commit": None, "uncommitted_changes": None}


def environment_info() -> dict[str, Any]:
	"""Return interpreter, platform, and key package versions."""
	versions = {}
	for package in TRACKED_PACKAGES:
		try:
			versions[package] = metadata.version(package)
		except metadata.PackageNotFoundError:
			versions[package] = None
	return {
		"python": sys.version.split()[0],
		"platform": platform.platform(),
		"packages": versions,
	}


# The recorded fingerprints were computed on Windows, where ``DataFrame.to_csv()`` ends
# lines with ``os.linesep`` ("\r\n"). Pinning the terminator makes the hash identical on
# every platform (Windows, macOS, Linux, Docker, CI) and keeps the recorded values valid.
FINGERPRINT_LINE_TERMINATOR = "\r\n"


def split_fingerprint(assignments: pd.DataFrame) -> str:
	"""Hash the row-to-split mapping so later scripts can confirm they use the same split."""
	payload = (
		assignments[["row_index", "split"]]
		.to_csv(index=False, lineterminator=FINGERPRINT_LINE_TERMINATOR)
		.encode("utf-8")
	)
	return hashlib.sha256(payload).hexdigest()


def save_split_assignments(assignments: pd.DataFrame, reports_dir: str | Path) -> Path:
	"""Save one row per source-CSV row: its split, duplicate group, and duplicate flag."""
	path = Path(reports_dir) / SPLIT_ASSIGNMENTS_FILE
	path.parent.mkdir(parents=True, exist_ok=True)
	assignments.to_csv(path, index=False, compression="gzip")
	return path


def split_summary_frame(split_distributions: dict[str, dict[str, Any]]) -> pd.DataFrame:
	"""Return the per-split row and class counts as a table."""
	return pd.DataFrame(
		[
			{
				"Split": name,
				"Rows": values["rows"],
				"Non-fraud": values["non_fraud"],
				"Fraud": values["fraud"],
				"Fraud rate (%)": round(values["fraud_rate"] * 100, 4),
			}
			for name, values in split_distributions.items()
		]
	)


def append_run_history(reports_dir: str | Path, entry: dict[str, Any]) -> None:
	"""Append one JSON line per run to the machine-readable research log."""
	path = Path(reports_dir) / "run_history.jsonl"
	path.parent.mkdir(parents=True, exist_ok=True)
	record = {"timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"), **entry}
	with path.open("a", encoding="utf-8") as handle:
		handle.write(json.dumps(record, default=str) + "\n")


def load_experiment_config(reports_dir: str | Path = "reports") -> dict[str, Any]:
	"""Load the split settings written by the last training run, if any."""
	path = Path(reports_dir) / "experiment_config.json"
	if not path.is_file():
		return {}
	return json.loads(path.read_text(encoding="utf-8"))


def verify_split(prepared: dict[str, Any], configuration: dict[str, Any]) -> None:
	"""Fail loudly when a recreated split differs from the split the models were trained on."""
	expected = configuration.get("split", {}).get("fingerprint")
	if expected and split_fingerprint(prepared["split_assignments"]) != expected:
		raise RuntimeError(
			"The recreated train/validation/test split does not match the split recorded in "
			"experiment_config.json. Check the data file, random seed, and duplicate policy."
		)
