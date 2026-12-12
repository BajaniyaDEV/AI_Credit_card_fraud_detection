from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from src.reproducibility import split_fingerprint


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_split_fingerprint_does_not_depend_on_the_platform_line_ending(monkeypatch) -> None:
	assignments = pd.DataFrame({"row_index": [0, 1, 2], "split": ["train", "validation", "test"]})

	monkeypatch.setattr(os, "linesep", "\n")
	posix = split_fingerprint(assignments)
	monkeypatch.setattr(os, "linesep", "\r\n")
	windows = split_fingerprint(assignments)

	expected = hashlib.sha256(b"row_index,split\r\n0,train\r\n1,validation\r\n2,test\r\n").hexdigest()
	assert posix == windows == expected


def test_committed_split_matches_its_recorded_fingerprint() -> None:
	"""The committed split file reproduces the fingerprint recorded in experiment_config.json."""
	assignments = pd.read_csv(PROJECT_ROOT / "reports" / "split_assignments.csv.gz")
	recorded = json.loads((PROJECT_ROOT / "reports" / "experiment_config.json").read_text(encoding="utf-8"))

	assert split_fingerprint(assignments) == recorded["split"]["fingerprint"]
