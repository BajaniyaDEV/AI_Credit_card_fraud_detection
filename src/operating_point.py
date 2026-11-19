"""Shared operating goal, alert workload and uncertainty for fraud models.

Every model is judged against the SAME operating goal on the validation split:

* **Recall goal** (primary): catch at least ``recall_target`` of validation fraud cases
  with as few alerts as possible. The threshold is the highest score that still meets
  the goal, so each model is placed at its own cheapest point that satisfies it.
* **Alert budget** (secondary): flag at most ``alert_budget`` validation transactions
  and report how much fraud that catches.

Because the validation split holds only a few fraud cases (95), every recall and
precision figure carries wide uncertainty. This module reports Wilson score intervals
and a stratified bootstrap (fraud and legitimate rows resampled separately) that
re-selects each model's threshold inside every resample, so the interval also covers
the noise in choosing the threshold.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd


DEFAULT_RECALL_GOAL = 0.80
DEFAULT_ALERT_BUDGET = 100
DEFAULT_BOOTSTRAP_ROUNDS = 1000
SECONDS_PER_DAY = 86_400


def _as_arrays(y_true: Any, scores: Any) -> tuple[np.ndarray, np.ndarray]:
	truth = np.asarray(y_true, dtype=int).ravel()
	values = np.asarray(scores, dtype=float).ravel()
	if len(truth) != len(values):
		raise ValueError("y_true and scores must have the same length")
	if not np.isin(truth, (0, 1)).all():
		raise ValueError("y_true must contain only 0 and 1")
	if not np.isfinite(values).all():
		raise ValueError("scores must be finite")
	return truth, values


def required_true_positives(fraud_count: int, recall_target: float) -> int:
	"""Smallest number of caught fraud cases that reaches the recall target."""
	if not 0 < recall_target <= 1:
		raise ValueError("recall_target must be in (0, 1]")
	if fraud_count <= 0:
		raise ValueError("at least one fraud case is required")
	# Subtract a tiny epsilon so 0.8 * 95 = 76.000000001 does not round up to 77.
	return max(1, math.ceil(recall_target * fraud_count - 1e-9))


def threshold_for_recall(y_true: Any, scores: Any, recall_target: float) -> float:
	"""Highest threshold whose recall is at least ``recall_target`` (rule: score >= threshold).

	Using the highest such threshold gives the fewest alerts among all thresholds that
	meet the goal, because alerts can only grow as the threshold falls.
	"""
	truth, values = _as_arrays(y_true, scores)
	fraud_scores = np.sort(values[truth == 1])[::-1]
	needed = required_true_positives(len(fraud_scores), recall_target)
	return float(fraud_scores[needed - 1])


def threshold_for_alert_budget(scores: Any, alert_budget: int) -> float:
	"""Lowest threshold that raises no more than ``alert_budget`` alerts.

	Tied scores are kept together, so the alert count can be below the budget but never
	above it.
	"""
	if alert_budget < 1:
		raise ValueError("alert_budget must be at least 1")
	values = np.asarray(scores, dtype=float).ravel()
	distinct = np.unique(values)[::-1]  # highest first
	counts = np.searchsorted(np.sort(values), distinct, side="left")
	alerts_at = len(values) - counts  # alerts if threshold = that distinct score
	allowed = distinct[alerts_at <= alert_budget]
	if allowed.size == 0:
		return float(np.nextafter(distinct[0], np.inf))
	return float(allowed[-1])


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
	"""Wilson score interval for a binomial proportion (behaves well for small counts)."""
	if trials <= 0:
		return (float("nan"), float("nan"))
	if not 0 <= successes <= trials:
		raise ValueError("successes must be between 0 and trials")
	z = {0.90: 1.6448536, 0.95: 1.959964, 0.99: 2.5758293}.get(round(confidence, 2))
	if z is None:
		raise ValueError("confidence must be 0.90, 0.95 or 0.99")
	p = successes / trials
	denominator = 1 + z**2 / trials
	centre = (p + z**2 / (2 * trials)) / denominator
	half = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
	return (max(0.0, centre - half), min(1.0, centre + half))


def workload_metrics(
	y_true: Any,
	scores: Any,
	threshold: float,
	transactions_per_day: float | None = None,
) -> dict[str, Any]:
	"""Confusion counts plus alert-workload figures at one threshold."""
	truth, values = _as_arrays(y_true, scores)
	flagged = values >= threshold
	tp = int((flagged & (truth == 1)).sum())
	fp = int((flagged & (truth == 0)).sum())
	fn = int((~flagged & (truth == 1)).sum())
	tn = int((~flagged & (truth == 0)).sum())
	alerts = tp + fp
	fraud = tp + fn
	recall_low, recall_high = wilson_interval(tp, fraud)
	precision_low, precision_high = wilson_interval(tp, alerts) if alerts else (float("nan"),) * 2
	result = {
		"threshold": float(threshold),
		"Alerts": alerts,
		"True Positives": tp,
		"False Positives": fp,
		"False Negatives": fn,
		"True Negatives": tn,
		"Recall": tp / fraud if fraud else float("nan"),
		"Recall Wilson low": recall_low,
		"Recall Wilson high": recall_high,
		"Precision": tp / alerts if alerts else float("nan"),
		"Precision Wilson low": precision_low,
		"Precision Wilson high": precision_high,
		"False alarms per fraud caught": fp / tp if tp else float("nan"),
		"Alerts per 1,000 transactions": 1000 * alerts / len(truth),
	}
	if transactions_per_day:
		result["Alerts per day (full volume)"] = alerts / len(truth) * transactions_per_day
	return result


def _percentile_interval(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
	tail = (1 - confidence) / 2 * 100
	finite = values[np.isfinite(values)]
	if finite.size == 0:
		return (float("nan"), float("nan"))
	low, high = np.percentile(finite, [tail, 100 - tail])
	return (float(low), float(high))


def bootstrap_operating_points(
	y_true: Any,
	model_scores: Mapping[str, Any],
	fixed_thresholds: Mapping[str, float],
	recall_target: float = DEFAULT_RECALL_GOAL,
	rounds: int = DEFAULT_BOOTSTRAP_ROUNDS,
	random_state: int = 42,
	confidence: float = 0.95,
) -> dict[str, Any]:
	"""Stratified bootstrap of the validation split for every model at once.

	Each round resamples fraud rows and legitimate rows separately (so every resample
	keeps the same number of fraud cases) and uses the SAME resample for every model,
	which makes model-to-model comparisons paired.

	Two quantities are tracked per model:

	* at the fixed validation threshold: recall, precision and false alarms;
	* with the threshold re-chosen inside the resample to meet the recall goal:
	  false alarms at the goal, and how often the model is the cheapest (fewest false
	  alarms) of all models.
	"""
	truth = np.asarray(y_true, dtype=int).ravel()
	fraud_index = np.flatnonzero(truth == 1)
	legit_index = np.flatnonzero(truth == 0)
	needed = required_true_positives(len(fraud_index), recall_target)
	names = list(model_scores)
	scores = {name: np.asarray(model_scores[name], dtype=float).ravel() for name in names}
	for name, values in scores.items():
		if len(values) != len(truth):
			raise ValueError(f"scores for {name} do not match y_true")

	rng = np.random.default_rng(random_state)
	fixed = {name: {"recall": [], "precision": [], "fp": []} for name in names}
	goal_fp = {name: np.empty(rounds) for name in names}
	for round_index in range(rounds):
		fraud_sample = rng.choice(fraud_index, size=len(fraud_index), replace=True)
		legit_sample = rng.choice(legit_index, size=len(legit_index), replace=True)
		for name in names:
			fraud_scores = scores[name][fraud_sample]
			legit_scores = scores[name][legit_sample]
			threshold = fixed_thresholds[name]
			tp = int((fraud_scores >= threshold).sum())
			fp = int((legit_scores >= threshold).sum())
			fixed[name]["recall"].append(tp / len(fraud_scores))
			fixed[name]["precision"].append(tp / (tp + fp) if tp + fp else np.nan)
			fixed[name]["fp"].append(fp)
			goal_threshold = np.sort(fraud_scores)[::-1][needed - 1]
			goal_fp[name][round_index] = (legit_scores >= goal_threshold).sum()

	stacked = np.vstack([goal_fp[name] for name in names])
	winners = stacked.min(axis=0)
	# Ties share the win so the frequencies still add up to 1.
	is_best = stacked == winners
	win_share = (is_best / is_best.sum(axis=0)).sum(axis=1) / rounds

	summary: dict[str, Any] = {}
	for position, name in enumerate(names):
		recall = np.asarray(fixed[name]["recall"])
		precision = np.asarray(fixed[name]["precision"], dtype=float)
		false_alarms = np.asarray(fixed[name]["fp"], dtype=float)
		summary[name] = {
			"recall_ci": _percentile_interval(recall, confidence),
			"precision_ci": _percentile_interval(precision, confidence),
			"false_positives_ci": _percentile_interval(false_alarms, confidence),
			"false_positives_at_goal_median": float(np.median(goal_fp[name])),
			"false_positives_at_goal_quartiles": (
				float(np.percentile(goal_fp[name], 25)),
				float(np.percentile(goal_fp[name], 75)),
			),
			"false_positives_at_goal_ci": _percentile_interval(goal_fp[name], confidence),
			"share_of_rounds_goal_needs_over_1000_false_alarms": float((goal_fp[name] > 1000).mean()),
			"share_of_rounds_cheapest": float(win_share[position]),
		}
	return {
		"rounds": rounds,
		"confidence": confidence,
		"random_state": random_state,
		"stratified": True,
		"fraud_cases": int(len(fraud_index)),
		"recall_target": recall_target,
		"models": summary,
		"goal_false_positives": {name: goal_fp[name] for name in names},
	}


def paired_difference(
	reference: np.ndarray,
	other: np.ndarray,
	confidence: float = 0.95,
) -> dict[str, float]:
	"""Summarise ``other - reference`` across the same bootstrap rounds."""
	difference = np.asarray(other, dtype=float) - np.asarray(reference, dtype=float)
	low, high = _percentile_interval(difference, confidence)
	return {
		"median": float(np.median(difference)),
		"ci_low": low,
		"ci_high": high,
		"share_other_not_worse": float((difference <= 0).mean()),
	}


def _operating_note(row: Mapping[str, Any], total_rows: int, recall_target: float) -> str:
	"""Explain rows where tied scores make the goal unreachable or overshoot it."""
	if row["Alerts"] == total_rows:
		return "goal reachable only by flagging every transaction (too few distinct scores)"
	if row["Alerts"] == 0:
		return "no alerts possible within budget (top score shared by too many rows)"
	if str(row["Operating goal"]).startswith("recall") and row["Recall"] > recall_target + 0.02:
		return "tied scores push recall above the goal"
	return ""


def compare_models(
	y_true: Any,
	model_scores: Mapping[str, Any],
	recall_target: float = DEFAULT_RECALL_GOAL,
	alert_budget: int = DEFAULT_ALERT_BUDGET,
	transactions_per_day: float | None = None,
	rounds: int = DEFAULT_BOOTSTRAP_ROUNDS,
	random_state: int = 42,
) -> dict[str, Any]:
	"""Place every model at the shared operating goal and quantify the uncertainty."""
	truth, _ = _as_arrays(y_true, next(iter(model_scores.values())))
	rows: list[dict[str, Any]] = []
	goal_thresholds: dict[str, float] = {}
	for name, raw_scores in model_scores.items():
		_, values = _as_arrays(truth, raw_scores)
		goal_threshold = threshold_for_recall(truth, values, recall_target)
		goal_thresholds[name] = goal_threshold
		rows.append(
			{
				"Model": name,
				"Operating goal": f"recall >= {recall_target:.2f}, fewest alerts",
				**workload_metrics(truth, values, goal_threshold, transactions_per_day),
			}
		)
		budget_threshold = threshold_for_alert_budget(values, alert_budget)
		rows.append(
			{
				"Model": name,
				"Operating goal": f"at most {alert_budget} alerts",
				**workload_metrics(truth, values, budget_threshold, transactions_per_day),
			}
		)
		rows.append(
			{
				"Model": name,
				"Operating goal": "default threshold 0.5",
				**workload_metrics(truth, values, 0.5, transactions_per_day),
			}
		)
	table = pd.DataFrame(rows)

	bootstrap = bootstrap_operating_points(
		truth, model_scores, goal_thresholds, recall_target, rounds, random_state
	)
	goal_rows = table["Operating goal"].str.startswith("recall")
	for name, values in bootstrap["models"].items():
		mask = goal_rows & (table["Model"] == name)
		table.loc[mask, "Recall bootstrap low"] = values["recall_ci"][0]
		table.loc[mask, "Recall bootstrap high"] = values["recall_ci"][1]
		table.loc[mask, "Precision bootstrap low"] = values["precision_ci"][0]
		table.loc[mask, "Precision bootstrap high"] = values["precision_ci"][1]
		table.loc[mask, "False alarms bootstrap low"] = values["false_positives_ci"][0]
		table.loc[mask, "False alarms bootstrap high"] = values["false_positives_ci"][1]
		table.loc[mask, "False alarms at goal (re-selected) median"] = values["false_positives_at_goal_median"]
		table.loc[mask, "False alarms at goal (re-selected) Q1"] = values["false_positives_at_goal_quartiles"][0]
		table.loc[mask, "False alarms at goal (re-selected) Q3"] = values["false_positives_at_goal_quartiles"][1]
		table.loc[mask, "Share of rounds goal needs >1000 false alarms"] = values[
			"share_of_rounds_goal_needs_over_1000_false_alarms"
		]
		table.loc[mask, "Share of bootstrap rounds cheapest"] = values["share_of_rounds_cheapest"]
	table["Note"] = [_operating_note(row, len(truth), recall_target) for row in table.to_dict(orient="records")]

	ranked = (
		table[goal_rows]
		.sort_values(["False Positives", "Recall"], ascending=[True, False])
		.reset_index(drop=True)
	)
	best = str(ranked.loc[0, "Model"])
	runner_up = str(ranked.loc[1, "Model"]) if len(ranked) > 1 else None
	pairwise = {
		name: paired_difference(
			bootstrap["goal_false_positives"][best], bootstrap["goal_false_positives"][name]
		)
		for name in model_scores
		if name != best
	}
	return {
		"table": table,
		"goal_thresholds": goal_thresholds,
		"best_model": best,
		"runner_up": runner_up,
		"ranking": ranked["Model"].tolist(),
		"bootstrap": {key: value for key, value in bootstrap.items() if key != "goal_false_positives"},
		"pairwise_vs_best": pairwise,
	}
