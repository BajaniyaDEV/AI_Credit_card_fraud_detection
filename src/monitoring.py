"""Drift monitoring against a baseline built from the training split.

``build_baseline`` summarises the training split (score distribution of the locked model,
expected alert rate, and mean / std / quantiles / bin shares of a few inputs).
``compare_to_baseline`` compares recent predictions with it using the population
stability index (PSI):

* PSI < 0.10          -> ``ok``
* 0.10 <= PSI <= 0.25 -> ``warn``
* PSI > 0.25          -> ``alert``

Fewer than 30 records gives ``insufficient_data``. PSI from small samples is noisy: with
``n`` records and ``k`` bins, sampling noise alone gives a PSI of roughly ``(k - 1) / n``,
which is reported next to every value.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


MONITORED_FEATURES = ("Amount", "V14", "V12", "V10", "V4")
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
FEATURE_BINS = 10
# Fixed score bins; the operating threshold is always added as an edge.
SCORE_BIN_EDGES = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50)
PSI_WARN = 0.10
PSI_ALERT = 0.25
MIN_RECORDS = 30
SHARE_FLOOR = 1e-4  # keeps empty bins from making PSI infinite
STATUS_ORDER = ("ok", "warn", "alert")


def quantile_edges(values: Any, bins: int = FEATURE_BINS) -> list[float]:
	"""Interior bin edges at the training quantiles (duplicates removed)."""
	array = np.asarray(values, dtype=float)
	cut_points = np.quantile(array, np.linspace(0, 1, bins + 1)[1:-1])
	return [float(value) for value in np.unique(cut_points)]


def bin_shares(values: Any, edges: Sequence[float]) -> list[float]:
	"""Share of values in each bin: (-inf, e1), [e1, e2), ..., [ek, inf)."""
	array = np.asarray(values, dtype=float)
	if array.size == 0:
		raise ValueError("at least one value is required")
	counts = np.bincount(np.searchsorted(np.asarray(edges, dtype=float), array, side="right"), minlength=len(edges) + 1)
	return [float(value) for value in counts / array.size]


def population_stability_index(expected: Sequence[float], actual: Sequence[float], floor: float = SHARE_FLOOR) -> float:
	"""PSI = sum((actual - expected) * ln(actual / expected)) over bins."""
	expected_array = np.clip(np.asarray(expected, dtype=float), floor, None)
	actual_array = np.clip(np.asarray(actual, dtype=float), floor, None)
	if expected_array.shape != actual_array.shape:
		raise ValueError("expected and actual must have the same number of bins")
	return float(np.sum((actual_array - expected_array) * np.log(actual_array / expected_array)))


def psi_status(psi: float) -> str:
	if psi < PSI_WARN:
		return "ok"
	if psi <= PSI_ALERT:
		return "warn"
	return "alert"


def _worst(statuses: Iterable[str]) -> str:
	return max(statuses, key=STATUS_ORDER.index, default="ok")


def describe(values: Any) -> dict[str, Any]:
	array = np.asarray(values, dtype=float)
	return {
		"mean": float(array.mean()),
		"std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
		"min": float(array.min()),
		"max": float(array.max()),
		"quantiles": {f"p{round(q * 100):02d}": float(value) for q, value in zip(QUANTILES, np.quantile(array, QUANTILES))},
	}


def score_edges(threshold: float) -> list[float]:
	return sorted({*SCORE_BIN_EDGES, float(threshold)})


def build_baseline(
	features: pd.DataFrame,
	scores: Any,
	threshold: float,
	monitored: Sequence[str] = MONITORED_FEATURES,
) -> dict[str, Any]:
	"""Summarise the distributions the monitor compares against (use the TRAINING split)."""
	score_array = np.asarray(scores, dtype=float)
	edges = score_edges(threshold)
	baseline: dict[str, Any] = {
		"rows": int(len(score_array)),
		"threshold": float(threshold),
		"psi_thresholds": {"ok_below": PSI_WARN, "alert_above": PSI_ALERT},
		"min_records": MIN_RECORDS,
		"score": {
			**describe(score_array),
			"expected_alert_rate": float((score_array >= threshold).mean()),
			"bin_edges": edges,
			"bin_shares": bin_shares(score_array, edges),
		},
		"features": {},
	}
	for name in monitored:
		values = features[name].to_numpy(dtype=float)
		feature_edges = quantile_edges(values)
		baseline["features"][name] = {
			**describe(values),
			"bin_edges": feature_edges,
			"bin_shares": bin_shares(values, feature_edges),
		}
	return baseline


def _psi_entry(reference: Mapping[str, Any], values: np.ndarray) -> dict[str, Any]:
	actual = bin_shares(values, reference["bin_edges"])
	psi = population_stability_index(reference["bin_shares"], actual)
	occupied = sum(share > 0 for share in reference["bin_shares"])
	return {
		"psi": psi,
		"status": psi_status(psi),
		"baseline_mean": reference["mean"],
		"current_mean": float(values.mean()),
		"expected_psi_from_sampling_noise": max(occupied - 1, 1) / len(values),
	}


def compare_to_baseline(
	baseline: Mapping[str, Any],
	transactions: Sequence[Mapping[str, Any]],
	scores: Sequence[float],
) -> dict[str, Any]:
	"""Compare recent predictions with the baseline; status is the worst PSI status."""
	n = len(scores)
	thresholds = {
		"ok": f"PSI < {PSI_WARN}",
		"warn": f"{PSI_WARN} <= PSI <= {PSI_ALERT}",
		"alert": f"PSI > {PSI_ALERT}",
	}
	minimum = int(baseline.get("min_records", MIN_RECORDS))
	if n < minimum:
		return {
			"status": "insufficient_data",
			"sample_size": n,
			"min_records": minimum,
			"thresholds": thresholds,
			"message": f"Drift needs at least {minimum} stored predictions from the monitored model; {n} found.",
		}
	score_array = np.asarray(scores, dtype=float)
	score = _psi_entry(baseline["score"], score_array)
	score["expected_alert_rate"] = baseline["score"]["expected_alert_rate"]
	score["observed_alert_rate"] = float((score_array >= baseline["threshold"]).mean())
	features: dict[str, Any] = {}
	for name, reference in baseline["features"].items():
		values = [row.get(name) for row in transactions]
		clean = np.asarray([value for value in values if isinstance(value, (int, float)) and math.isfinite(value)], dtype=float)
		if clean.size < minimum:
			features[name] = {"status": "insufficient_data", "sample_size": int(clean.size)}
			continue
		features[name] = _psi_entry(reference, clean)
	statuses = [score["status"], *(entry["status"] for entry in features.values() if entry["status"] in STATUS_ORDER)]
	status = _worst(statuses)
	drifted = [name for name, entry in (("score", score), *features.items()) if entry.get("status") in ("warn", "alert")]
	return {
		"status": status,
		"sample_size": n,
		"min_records": minimum,
		"thresholds": thresholds,
		"score": score,
		"features": features,
		"message": (
			"No drift above the warning level." if status == "ok"
			else f"PSI at or above {PSI_WARN} for: {', '.join(drifted)}."
		),
	}
