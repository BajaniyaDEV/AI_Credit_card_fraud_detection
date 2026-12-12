# Research Log: Credit Card Fraud Detection

This is the written research log. Every run also appends a machine-readable entry to
`reports/run_history.jsonl`. That entry records the data hash, seed, duplicate policy, split
fingerprint, git commit and validation results.

Fixed settings for all entries below unless stated otherwise:

- Data: `data/raw/creditcard.csv`, extracted from `creditcard.csv.zip`.
  SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
  284,807 rows, 492 fraud.
- Random seed: 42 for the split, the models and the samplers.
- Split: 60 / 20 / 20, stratified on `Class`, two-stage `train_test_split`.
- Decision threshold for model comparison: 0.5. Tuned thresholds are a separate step.

---

## Before 2026-11-13: initial pipeline (superseded)

- Exact duplicates were removed before splitting (1,081 rows).
- Features included `transaction_hour` and `transaction_day_of_week` derived from `Time`.
- `src.train` scored every model on both the validation and the **test** split, and the
  threshold analysis also scored the test split.

These results are archived locally in `reports/archive/2026-11-13_before_fixes/` and are
**not reported**, for the reasons in the next entry.

## 2026-11-13: Audit and corrections

**Findings**

1. `Time` is seconds since the first transaction. Because it is numeric, `pd.to_datetime`
   parsed it as nanoseconds after 1970-01-01. As a result `transaction_hour` was 0 and
   `transaction_day_of_week` was 3 for every row. Both were constant and carried no
   information, and their names wrongly suggested clock time.
2. The copy of `data/raw/creditcard.csv` on disk had lost its `Class` column, so the pipeline
   could not be retrained. The labelled file was restored from `creditcard.csv.zip`, and the
   unlabelled copy was moved to `data/batch/`.
3. The test split had been used repeatedly during development.
4. Duplicate rows were removed without justification.

**Decisions**

- *Time:* derive only `hours_since_start_mod24 = (Time // 3600) % 24`. It is documented as
  the hour within each 24-hour window from the first transaction, **not** the hour of the
  day. No day-of-week feature can be derived.
- *Duplicates:* see the next entry.
- *Test split:* model selection and threshold selection use validation only. Scoring the
  test split now requires `--final-evaluation`, to be used once at the final comparison.
  The threshold values chosen earlier had already come from validation only. The
  test-set numbers from the earlier runs were looked at but not used for any decision.
- *Reproducibility:* every training run saves the split assignment of each row, the
  preprocessing settings, all hyperparameters, package versions and the git commit.

## 2026-11-13: Duplicate-row investigation

`python -m src.validate_dataset` and `python -m src.duplicate_analysis`

| Quantity | Value |
|---|---|
| Extra copies (rows identical to an earlier row) | 1,081 |
| Fraud among the extra copies | 19 |
| Groups of identical rows | 773 |
| Rows belonging to a duplicate group | 1,854 |
| Fraud rows belonging to a duplicate group | 32 |
| Largest group | 18 rows |
| Groups whose rows disagree on `Class` | 0 |

Identical rows share the same second, amount and all 28 PCA components. The anonymised data
cannot show whether they are recording errors or genuinely repeated transactions, such as a
retried payment.

**Decision:** keep all rows, flag them (`is_duplicate`, `duplicate_group` in
`reports/split_assignments.csv.gz`), and split by duplicate group so identical rows never
cross splits. The flag is not used as a model feature.

**Sensitivity check:** logistic regression baseline, validation split, threshold 0.5.

| Policy | Rows removed | Train fraud | Validation fraud | Validation rows with a copy in train | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| group (chosen) | 0 | 300 | 95 | 0 | 0.057 | 0.853 | 0.107 | 0.706 |
| remove | 1,081 | 284 | 94 | 0 | 0.054 | 0.851 | 0.102 | 0.702 |
| keep, row-level split | 0 | 295 | 98 | 297 (4 fraud) | 0.060 | 0.878 | 0.113 | 0.684 |

The choice between grouping and removal barely changes the baseline. A naive row-level split
would put 297 validation rows next to identical training rows. That is the leakage the
grouped split prevents.

## 2026-11-13: Split and baseline (current results)

`python -m src.train`, duplicate policy `group`

| Split | Rows | Non-fraud | Fraud | Fraud rate |
|---|---|---|---|---|
| Train | 170,901 | 170,601 | 300 | 0.176% |
| Validation | 56,955 | 56,860 | 95 | 0.167% |
| Test | 56,951 | 56,854 | 97 | 0.170% |

Split fingerprint (SHA-256 of row → split): stored in `reports/experiment_config.json`.

**Baseline: logistic regression.** The settings are `class_weight="balanced"`, `C=1.0`,
L2 regularisation (`l1_ratio=0`), `solver="lbfgs"` and `max_iter=1000`. Inputs are median-imputed and
standard-scaled, and the full settings are in `reports/model_hyperparameters.json`.

| Split | Precision | Recall | F1 | PR-AUC | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|
| Validation | 0.057 | 0.853 | 0.107 | 0.706 | 81 | 1,338 | 55,522 | 14 |

The baseline finds 81 of 95 validation frauds but flags 1,338 legitimate transactions.

**Other experiments, on validation at threshold 0.5:**

| Model | Imbalance strategy | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Logistic regression | class_weight | 0.057 | 0.853 | 0.107 | 0.706 |
| Logistic regression | random undersampling | 0.044 | 0.863 | 0.084 | 0.691 |
| Logistic regression | SMOTE | 0.055 | 0.853 | 0.103 | 0.705 |
| Decision tree | class_weight | 0.191 | 0.768 | 0.305 | 0.518 |
| Decision tree | random undersampling | 0.020 | 0.895 | 0.039 | 0.018 |
| Random forest | class_weight | 0.944 | 0.716 | 0.814 | 0.790 |
| Random forest | random undersampling | 0.080 | 0.842 | 0.147 | 0.688 |
| XGBoost | class_weight | 0.721 | 0.789 | 0.754 | 0.794 |
| XGBoost | random undersampling | 0.053 | 0.863 | 0.100 | 0.697 |

## 2026-11-13: Threshold selection (validation only)

`python -m src.thresholding`. The grid runs from 0.05 to 0.99 in steps of 0.01. The old
grid stopped at 0.95, and XGBoost's earlier choice sat at that edge, so the grid was
extended.

| Model | F1 threshold | Validation precision | Validation recall | Validation F1 |
|---|---|---|---|---|
| Random forest, class_weight | 0.23 | 0.925 | 0.779 | 0.846 |
| XGBoost, class_weight | 0.82 | 0.872 | 0.789 | 0.829 |

## 2026-11-19: Shared operating goal, alert workload and uncertainty (professor's feedback)

**Feedback:** at 0.5 the baseline catches 81 of 95 validation frauds but raises 1,338 false
alarms. We were asked to choose thresholds on validation that make the alert workload
practical, compare all trained models under the same operating goal, report the uncertainty
from only 95 validation frauds, and account for earlier test exposure in the final result.

**Changes:**
- `src/operating_point.py` (new): threshold for a recall goal (highest score that still meets
  it), threshold for an alert budget, workload metrics (alerts, false alarms per fraud caught,
  alerts per 1,000 transactions, alerts per day at full volume), Wilson intervals, and a
  stratified, paired bootstrap that can re-choose the threshold inside each resample.
- `src/thresholding.py`: now analyses **all 9 models**, not only two. The deployed threshold
  of each model is its recall ≥ 0.80 point (the F1 threshold is kept for reference). It no
  longer scores the test split. It writes `reports/final_model_selection.json` (the lock).
- `src/final_evaluation.py` (new): scores only the locked model and threshold on test, once,
  and records the result with intervals and the test-exposure disclosure.
- The app (API and Streamlit) now uses threshold 0.10 for the random forest instead of the
  F1 threshold 0.23.

**Result (validation, recall ≥ 0.80 = 76 of 95 caught):** random forest (class weights) at
0.10 needs 16 false alarms (95% bootstrap 8–25). XGBoost and undersampled logistic regression
need 45, the baseline 90 (versus 1,338 at 0.5). The class-weighted decision tree cannot reach
the goal without flagging everything.

**Uncertainty:** one fraud case is about 1 recall point. Recall 76/95 has a Wilson interval of
0.71–0.87. With the threshold re-chosen in each bootstrap resample, the cheapest model is the
random forest in 42% of resamples and XGBoost in 44%. The random forest's recall has a cliff
just above 0.80 (in 33% of resamples, keeping 80% would need more than 1,000 false alarms;
XGBoost 3%). Decision: keep the random forest by the rule fixed in advance, and report
XGBoost as the more robust alternative.

**Test set:** not scored. Selection locked on 2026-11-19 before any final test run.

## 2026-12-11: Feedback checks on the locked random forest (validation only)

`python -m src.feedback_checks` -> `reports/feedback_checks.json`. Locked model
`random_forest__class_weight.joblib` (SHA-256 matches the lock), threshold 0.10, seed 42,
2,000 bootstrap rounds. The test split was not scored. The original `feedback_checks.zip`
scripts were not in the repository, so the module was written from the list of checks.

**Expected results confirmed (all 10 match):** 0.10 -> 92 alerts, 76 TP, 16 FP;
0.08 -> 97 alerts, 76 TP, 21 FP; Day 1 at 0.10 -> 46 TP / 9 FP; Day 2 at 0.10 -> 30 TP / 7 FP.

| Check | Result |
|---|---|
| (a) Threshold table 0.04-0.15 | Alerts per day at full volume (142,410 transactions/day): 0.10 -> 230, 0.08 -> 242.5, 0.05 -> 297.5. Lowering 0.10 to 0.05 adds no fraud caught (76 TP) but 27 more false alarms. |
| (b) Bootstrap 0.10 vs 0.08 | P(recall >= 0.80) is 0.55 for both (0.08 never catches extra fraud). False alarms 16 (95% CI 8-24) vs 21 (12-30). P(alerts/day > 250) 0.09 vs 0.32. |
| (c) Per day | Day 1 (144,786 rows): 0.10 gives recall 0.81 but projects 273 alerts/day, above the 250 capacity; with the capacity, 5 of 55 validation alerts overflow (1 fraud). Day 2 (140,021 rows): recall 0.79 at 0.10, 187 alerts/day; reaching 80% that day needs threshold 0.04 (358 alerts/day). |
| (d) Time features | Retrained without `Time`: PR-AUC 0.803, but 36 FP at 80% recall (cliff). Without `Time` and `hours_since_start_mod24`: PR-AUC 0.796, 17 FP. Retraining with all features (noise control): 0.788, 16 FP. No evidence the time features drive the result. |
| (e) Train vs validation PR-AUC | Random forest 1.00 vs 0.79, XGBoost 1.00 vs 0.79, decision tree 0.73 vs 0.52, logistic regression 0.76 vs 0.71. Tree models fit the training split almost perfectly; validation is the honest measure. |
| (f) API / Streamlit / batch | 200 validation rows: identical probabilities and decisions (57 FRAUD) on all three paths. With the threshold changed to 0.5 in a temporary copy of `reports/`, all three followed it (42 FRAUD). The real `threshold_config.json` was not modified. Before the shared path helper (`src/paths.py`), Streamlit ignored `FRAUD_REPORTS_DIR` and kept 0.10. |

**Other changes in this entry:**

- `reports/threshold_config.json` gained one key, `daily_alert_capacity: 250` (review policy:
  flag every score >= 0.10, review the highest scores up to the capacity, the rest go to an
  overflow queue). The threshold and the lock are unchanged.
- `python -m src.build_monitoring_baseline` wrote `reports/monitoring_baseline.json` from the
  training split (expected alert rate at 0.10: 0.187%). Validation against it: score PSI 0.009,
  feature PSI <= 0.0004 (status ok).
- The split fingerprint hashed `DataFrame.to_csv()` with the platform line ending, so the
  fingerprint recorded on Windows never matched on macOS, Linux or Docker, although the split was
  identical row for row. `split_fingerprint` now always uses CRLF; every recorded value stays valid.
- Week 11 scripts (temporal check, repeated grouped cross-validation, cost analysis) were not
  found in the repository or `notebooks/`, so they are not part of this entry.

## Next steps

- Run `python -m src.final_evaluation --final-evaluation` once the team agrees no more model
  changes will be made, and report it with the disclosure in `docs/report_sections.md` §8.
- Use repeated stratified cross-validation on train+validation to confirm the random forest
  vs. XGBoost ranking with more than 95 fraud cases.
- Add cost-based threshold selection (cost of a missed fraud vs. cost of a review).
