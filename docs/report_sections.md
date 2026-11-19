# Report Sections: Professor's Feedback Items

Ready-to-use text and tables for the project report. All numbers come from files in the
repository (paths given), produced by the commands in "Reproducibility" below.

---

## 1. Code repository

Source code, configuration, results and the research log are available at:
**https://github.com/BajaniyaDEV/AI_Credit_card_fraud_detection**

The repository contains the training pipeline (`src/`), the API (`backend/`), the dashboard
(`frontend/`), automated tests (`tests/`), saved results (`reports/`) and the research log
(`docs/research_log.md`). The dataset is included as `creditcard.csv.zip`.

---

## 2. Train / validation / test split

The data was split once with a fixed seed (42) into 60% training, 20% validation and 20%
test. The split was stratified by the fraud label so each part has the same fraud rate.
Identical duplicate rows were kept together in one split (see Section 9).

| Split | Rows | Non-fraud | Fraud | Fraud rate |
|---|---|---|---|---|
| Training | 170,901 | 170,601 | 300 | 0.176% |
| Validation | 56,955 | 56,860 | 95 | 0.167% |
| Test | 56,951 | 56,854 | 97 | 0.170% |
| **Total** | **284,807** | **284,315** | **492** | **0.173%** |

*Source: `reports/split_summary.csv`. The split of every individual row is saved in
`reports/split_assignments.csv.gz`.*

---

## 3. Testing

The project has 36 automated tests (pytest). All 36 passed. The same tests run on every push
through GitHub Actions (`.github/workflows/ci.yml`), which also builds the web dashboard.
The tests build their own small model and temporary database, so they do not depend on local
files.

| Test file | Tests | What is checked | Result |
|---|---|---|---|
| `test_features.py` | 3 | Feature engineering; `Time` treated as elapsed seconds, never as clock time | 3 passed |
| `test_preprocessing.py` | 4 | Duplicate policies; identical rows stay in one split; split is reproducible | 4 passed |
| `test_training_interface.py` | 5 | Models built with the seed; training reports validation only; test split refused without the final-evaluation flag; reproducibility files saved; duplicate analysis | 5 passed |
| `test_thresholding.py` | 4 | Threshold boundaries, metric calculation, selection, configuration loading | 4 passed |
| `test_explainability.py` | 3 | SHAP explanations align with features and point in the right direction | 3 passed |
| `test_data_loader.py` | 2 | Dataset loading, target detection, clear errors for bad input | 2 passed |
| `test_model_artifacts.py` | 1 | Saved model can be reloaded and used | 1 passed |
| `test_prediction.py` | 1 | Prediction output format | 1 passed |
| `test_api.py` | 6 | API health, prediction, history, review, batch CSV, model and metrics endpoints | 6 passed |
| `test_operating_point.py` | 7 | Recall-goal and alert-budget thresholds, Wilson intervals, reproducible paired bootstrap, model ranking at the shared goal, final test run locked and limited to one run | 7 passed |
| **Total** | **36** | | **36 passed, 0 failed** |

*Source: `reports/test_results.xml` (JUnit format). Command: `python -m pytest -v`.*

---

## 4. Baseline model: logistic regression

The first, simple baseline is a logistic regression with class weighting
(`class_weight="balanced"`), which gives fraud cases more weight because they are rare.

- **Settings:** `C=1.0`, L2 regularisation (`l1_ratio=0`), `lbfgs` solver, `max_iter=1000`,
  `random_state=42`.
- **Inputs:** the 30 original columns plus `amount_log` and `hours_since_start_mod24`.
  Missing values are filled with the training median and inputs are standardised. Both steps
  are fitted on training data only.
- **Decision threshold:** 0.5.

---

## 5. Validation results (fraud class)

All results below are on the **validation split**. The test split has not been used to
evaluate or choose any model. It is kept for the final comparison of the selected models.

**Baseline, logistic regression:**

| Precision | Recall | F1-score | PR-AUC |
|---|---|---|---|
| 0.057 | 0.853 | 0.107 | 0.706 |

| | Predicted fraud | Predicted legitimate |
|---|---|---|
| **Actual fraud** | TP = 81 | FN = 14 |
| **Actual legitimate** | FP = 1,338 | TN = 55,522 |

The baseline detects 81 of the 95 fraud cases (recall 85%), but only 5.7% of its fraud
alerts are real (precision), giving about 17 false alarms per fraud caught. PR-AUC (0.706)
is the main summary measure because accuracy is misleading at a 0.17% fraud rate. The
other models are judged by how much they improve on this baseline.

**All models on validation (threshold 0.5), for comparison:**

| Model | Imbalance handling | Precision | Recall | F1 | PR-AUC | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression (baseline) | class weights | 0.057 | 0.853 | 0.107 | 0.706 | 81 | 1,338 | 55,522 | 14 |
| Logistic regression | undersampling | 0.044 | 0.863 | 0.084 | 0.691 | 82 | 1,766 | 55,094 | 13 |
| Logistic regression | SMOTE | 0.055 | 0.853 | 0.103 | 0.705 | 81 | 1,397 | 55,463 | 14 |
| Decision tree | class weights | 0.191 | 0.768 | 0.305 | 0.518 | 73 | 310 | 56,550 | 22 |
| Decision tree | undersampling | 0.020 | 0.895 | 0.039 | 0.018 | 85 | 4,212 | 52,648 | 10 |
| Random forest | class weights | 0.944 | 0.716 | 0.814 | 0.790 | 68 | 4 | 56,856 | 27 |
| Random forest | undersampling | 0.080 | 0.842 | 0.147 | 0.688 | 80 | 917 | 55,943 | 15 |
| XGBoost | class weights | 0.721 | 0.789 | 0.754 | 0.794 | 75 | 29 | 56,831 | 20 |
| XGBoost | undersampling | 0.053 | 0.863 | 0.100 | 0.697 | 82 | 1,471 | 55,389 | 13 |

*Source: `reports/validation_comparison.csv`, `reports/baseline_logistic_regression.json`.*

**Note on earlier work:** an earlier version of the pipeline also printed test-set scores
during development. Those results were discarded and are not reported. No model or threshold
was chosen using them. The pipeline now refuses to score the test split unless the final
evaluation is explicitly requested. Section 8 explains how this is handled for the final
test result.

---

## 6. Choosing a threshold: alert workload on validation

At threshold 0.5 the baseline catches 81 of 95 validation fraud cases but raises **1,419
alerts, of which 1,338 are false alarms**. At the dataset's full volume (about 142,400
transactions per day, since the data covers two days) that is about **3,550 alerts a day**,
which no review team could handle. The 0.5 threshold is arbitrary, so we chose thresholds on
the **validation split** with one goal that is the same for every model.

**Operating goal:** catch **at least 80% of validation fraud (76 of 95 cases) with as few
alerts as possible.** For each model the threshold is the highest score that still reaches
76 caught cases, which is that model's cheapest way to meet the goal. All 9 trained models
were compared, not only the two best.

| Model | Threshold | Alerts | Fraud caught | False alarms (95% CI) | Precision (95% CI) | False alarms per fraud caught | Alerts per day (full volume) |
|---|---|---|---|---|---|---|---|
| **Random forest, class weights (selected)** | 0.100 | **92** | 76 | **16** (8–25) | 0.83 (0.76–0.90) | 0.21 | **230** |
| XGBoost, class weights | 0.376 | 121 | 76 | 45 (32–59) | 0.63 (0.56–0.71) | 0.59 | 303 |
| Logistic regression, undersampling | 0.985 | 121 | 76 | 45 (32–58) | 0.63 (0.56–0.71) | 0.59 | 303 |
| Random forest, undersampling | 0.790 | 140 | 76 | 64 (49–80) | 0.54 (0.48–0.61) | 0.84 | 350 |
| Logistic regression, class weights (baseline) | 0.981 | 166 | 76 | 90 (72–109) | 0.46 (0.40–0.52) | 1.18 | 415 |
| Logistic regression, SMOTE | 0.981 | 215 | 76 | 139 (118–162) | 0.35 (0.31–0.40) | 1.83 | 538 |
| XGBoost, undersampling | 0.931 | 310 | 76 | 234 (207–263) | 0.25 (0.22–0.27) | 3.08 | 775 |
| Decision tree, undersampling | 1.000 | 4,297 | 85 | 4,212 | 0.02 | 49.6 | 10,744 |
| Decision tree, class weights | — | — | — | — | — | — | — |

*Intervals are 95% stratified bootstrap intervals at the stated threshold (Section 7). The
decision trees give only a few distinct scores. The class-weighted tree can reach 80% recall
only by flagging every transaction, and the undersampled tree's top score is shared by 4,297
rows. Neither has a usable operating point.*

**What this shows:**

- Moving the baseline from 0.5 to its goal threshold cuts false alarms from **1,338 to 90**
  (−93%), at the cost of catching 76 instead of 81 fraud cases.
- The selected random forest needs **16 false alarms** for the same 76 caught cases, about
  one false alarm per five frauds caught, or about 230 alerts a day at full volume.
- Its false-alarm interval (8–25) does not overlap any other model's, so at a fixed
  threshold its lead in workload is clear despite the small sample.

**Second view: a fixed alert budget.** If the team can review at most **100 validation alerts**
(about 250 a day at full volume), the models catch:

| Model | Alerts | Fraud caught (of 95) | Recall |
|---|---|---|---|
| Random forest, class weights | 97 | 76 | 0.80 |
| XGBoost, class weights | 100 | 75 | 0.79 |
| Logistic regression, SMOTE | 100 | 74 | 0.78 |
| Logistic regression, undersampling | 100 | 74 | 0.78 |
| Logistic regression, class weights | 100 | 73 | 0.77 |
| Random forest, undersampling | 96 | 71 | 0.75 |
| XGBoost, undersampling | 100 | 70 | 0.74 |
| Decision tree, class weights | 97 | 68 | 0.72 |
| Decision tree, undersampling | 0 | 0 | — (tied top scores) |

Under a fixed budget the top five models are within **three fraud cases** of each other. As
Section 7 shows, that is within the noise of a 95-case validation set.

*Source: `reports/operating_point_comparison.csv`; figures
`reports/figures/threshold/false_alarms_vs_recall.png` and
`false_alarms_at_recall_goal.png`. Produced by `python -m src.thresholding`.*

---

## 7. Uncertainty from only 95 validation fraud cases

With 95 fraud cases, **one case is worth 1.05 percentage points of recall**. Every recall and
precision figure above is therefore uncertain. We measured this in two ways.

1. **Wilson 95% intervals** (an analytical interval suited to small counts). Catching 76 of
   95 gives recall 0.80 with an interval of **0.71 to 0.87**. Catching 81 of 95 (the
   baseline at 0.5) gives 0.85 (0.77 to 0.91). These intervals overlap, so a difference of a
   few cases between models is not meaningful.
2. **Stratified bootstrap, 1,000 rounds.** Fraud rows and legitimate rows are resampled
   separately, so every resample keeps 95 fraud cases. The same resample is used for every
   model, so the comparisons are paired.
   - *At the fixed chosen threshold*, the random forest's recall ranges **0.72 to 0.87** and
     its false alarms **8 to 25**. Every model has nearly the same recall interval. The
     models differ in false alarms, not in recall.
   - *With the threshold re-chosen in each resample to keep recall at or above 0.80* (this
     adds the noise of choosing the threshold), the cheapest model is the **random forest in
     42% of resamples and XGBoost in 44%**. XGBoost needs no more false alarms than the
     random forest in 58% of resamples.

**Interpretation.** On the observed validation data the random forest is the cheapest model,
and at its fixed threshold its advantage in false alarms is clear. But the ranking between
the random forest and XGBoost is **not** stable. The random forest sits on a "cliff": it
gives the remaining fraud cases scores near zero, so in **33% of resamples** keeping recall
at 80% would cost more than 1,000 false alarms. XGBoost has that problem in only 3% of
resamples (see the curve in `false_alarms_vs_recall.png`). We keep the random forest because
it was chosen by the rule we set in advance. **XGBoost is a close and more robust
alternative** if the business needs recall of at least 80% to be guaranteed rather than
expected.

*Source: `reports/operating_point_uncertainty.json`, `reports/operating_point_comparison.csv`.*

---

## 8. Test-set exposure and the final test result

**Disclosure.** An earlier version of the pipeline printed test-set scores during
development. Those scores were discarded and were not used to choose any model or threshold.
Because the test set has been seen, it is not perfectly untouched, and the final test result
may be slightly optimistic.

**How we account for it:**

1. **Selection is locked before the test run.** `reports/final_model_selection.json` records
   the chosen model (random forest, class weights), its threshold (0.10), the rule used, the
   model file's SHA-256, the split fingerprint, the git commit and a timestamp. All of this
   was made from validation only.
2. **One test run, one model, one threshold.** `python -m src.final_evaluation
   --final-evaluation` scores only the locked model at the locked threshold. It refuses to
   run without the lock, refuses if the model file changed, and refuses to run a second time
   unless `--allow-rerun` is given (extra runs are counted in the result file). After the
   test run the selection cannot be changed without `--allow-relock`, which is recorded.
3. **Presented with intervals and the caveat.** The result file
   (`reports/final_test_result.json`) stores the test recall, precision, false alarms and
   alert workload, Wilson and bootstrap intervals (97 test fraud cases), the matching
   validation figures, and the disclosure text. It is reported in this form:

   > On the held-out test split (56,951 transactions, 97 fraud), the locked random forest at
   > threshold 0.10 caught X of 97 fraud cases (recall X%, 95% CI A–B) with Y false alarms.
   > The model and threshold were fixed on validation before this run. Test scores from an
   > earlier pipeline version had been viewed during development and were discarded, so this
   > estimate may be slightly optimistic.

---

## 9. Duplicate rows

**How many:** the dataset contains **1,081 rows that are exact copies** of an earlier row,
identical in every column. They form 773 groups of identical rows (1,854 rows in total;
groups have 2 to 18 rows). **19 of the 1,081 copies are fraud.** No group mixes fraud and
legitimate labels.

**Errors or real transactions?** We agree that identical rows are not necessarily errors.
The copies share the same second, the same amount and identical values for all 28
anonymised features. That is consistent with a recording duplicate, but also with a
genuinely repeated transaction such as a retried payment. Because the data is anonymised,
we cannot tell which, so we did not delete them.

**What we did: kept and flagged.**

1. **Kept** all 284,807 rows.
2. **Flagged** each row with `is_duplicate` and a `duplicate_group` id, saved in
   `reports/split_assignments.csv.gz`. The flag is not given to the models as a feature.
3. **Split by group:** all copies of a row go to the same split. The real risk with
   duplicates is leakage. If one copy is in training and its twin in validation, the model
   is tested on a row it has already seen, which inflates the score. Grouping prevents this
   while keeping repeated transactions.

**Check that the choice matters little:** we trained the baseline under three policies and
compared validation results.

| Policy | Rows removed | Validation rows with an identical copy in training | Validation PR-AUC |
|---|---|---|---|
| Keep, split by group (**used**) | 0 | 0 | 0.706 |
| Remove copies | 1,081 | 0 | 0.702 |
| Keep, split row by row | 0 | 297 (4 fraud) | 0.684 |

Keeping and removing give almost the same result. Splitting row by row without grouping
would leak 297 validation rows, which is why the grouped split is used.

*Source: `reports/duplicate_analysis.csv`.*

---

## 10. The `Time` feature

`Time` is the **number of seconds since the first transaction in the dataset**. It runs
from 0 to 172,792 seconds, about 48 hours. **It is not the real clock time.** The dataset
does not say when the first transaction happened, so the actual hour of the day and day of
the week are unknown.

We derived one feature from it, **`hours_since_start_mod24`** = (Time ÷ 3600, rounded down)
mod 24. This is the number of whole hours since the first transaction, counted within
24-hour windows (0-23). It is **not** the hour of the day. For example, a value of 0 means
"within the first hour of a 24-hour window from the start of the data", not midnight.

*Correction:* an earlier version created features called `transaction_hour` and
`transaction_day_of_week`. Besides being misleading names, a bug made them constant (0 and 3
for every row). Both were removed and the models were retrained.

---

## 11. Reproducibility

Everything needed to repeat the experiments is saved in the repository:

| Item | Where it is saved |
|---|---|
| Data version | `creditcard.csv.zip`; SHA-256 of the CSV recorded in `reports/experiment_config.json` |
| Split | Fixed seed 42, and the split of every row in `reports/split_assignments.csv.gz`, with a fingerprint that later scripts check |
| Preprocessing settings | `reports/preprocessing_config.json` (features, imputation, scaling, encoding, samplers, duplicate policy) |
| Model configuration | `reports/model_hyperparameters.json` (every hyperparameter of every model) |
| Results | `reports/validation_comparison.csv`, `reports/baseline_logistic_regression.json`, `reports/duplicate_analysis.csv`, `reports/threshold_config.json`, `reports/operating_point_comparison.csv`, `reports/operating_point_uncertainty.json`, figures in `reports/figures/` |
| Locked selection | `reports/final_model_selection.json` (model, threshold, rule, model hash, git commit), written before the test run |
| Software versions | `requirements-lock.txt`; versions and git commit also in `reports/experiment_config.json` |
| Research log | `docs/research_log.md` (written), `reports/run_history.jsonl` (one entry per run) |

To reproduce:

```
pip install -r requirements-lock.txt
Expand-Archive creditcard.csv.zip -DestinationPath data/raw
python -m src.train
python -m src.thresholding          # all 9 models, shared goal, bootstrap, writes the lock
python -m src.duplicate_analysis
python -m pytest -v
python -m src.final_evaluation --final-evaluation   # once, at the very end
```
