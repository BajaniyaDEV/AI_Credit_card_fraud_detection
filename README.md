# AI-Powered Credit Card Fraud Detection System

Academic capstone project for detecting fraudulent credit-card transactions with machine
learning. The system will compare interpretable and ensemble models while prioritizing
precision, recall, F1-score, ROC-AUC, PR-AUC, and confusion matrices over accuracy alone.

## Project Status

The academic ML pipeline and the first integrated FraudSignal application are implemented.
The system currently connects model artifacts, threshold-aware prediction, FastAPI, a Next.js
dashboard, local prediction persistence, signal history, review status updates, model metrics,
and local SHAP explanations.

The remaining work is production hardening and richer analyst workflow: authentication and
roles, a dedicated review-queue screen, frontend SHAP visualizations, batch scoring, model
registry and approval, monitoring, CI/CD, and cloud deployment. The current application is a
local academic demonstration and must not be presented as a live banking decision system.

## Quick start

Model files (`models/*.joblib`) and the extracted dataset are not stored in git. A fresh
clone needs the steps below once, in this order. Run every command from the project root.
`scripts/bootstrap.py` extracts the dataset if needed and trains the approved model only if
`models/random_forest__class_weight.joblib` is missing. It trains on the training split,
scores only the validation split, and never scores the test split.

**Linux / macOS (bash or zsh)**

```bash
# 1. Install (Python 3.11+). The lock file pins the versions the models were trained with.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -c requirements-lock.txt

# 2. Extract the labelled dataset (the bootstrap also does this if you skip it)
unzip -o creditcard.csv.zip creditcard.csv -d data/raw

# 3. Bootstrap: trains the approved model only if its file is missing (a few minutes)
python scripts/bootstrap.py

# 4. Run the API  ->  http://localhost:8000/docs  and  http://localhost:8000/health
python -m uvicorn backend.main:app --reload --port 8000

# 5a. Next.js dashboard, in a second terminal  ->  http://localhost:3000
cd frontend && npm ci && npm run dev

# 5b. or the Streamlit app, in a second terminal  ->  http://localhost:8501
python -m streamlit run app/app.py
```

**Windows (PowerShell)**

```powershell
# 1. Install
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -c requirements-lock.txt

# 2. Extract the labelled dataset (the bootstrap also does this if you skip it)
Expand-Archive creditcard.csv.zip -DestinationPath data/raw -Force

# 3. Bootstrap: trains the approved model only if its file is missing (a few minutes)
python scripts\bootstrap.py

# 4. Run the API  ->  http://localhost:8000/docs  and  http://localhost:8000/health
python -m uvicorn backend.main:app --reload --port 8000

# 5a. Next.js dashboard, in a second terminal  ->  http://localhost:3000
Set-Location frontend; npm.cmd ci; npm.cmd run dev

# 5b. or the Streamlit app, in a second terminal  ->  http://localhost:8501
python -m streamlit run app/app.py
```

`python scripts/bootstrap.py --check` only reports what is missing. `--all-models` trains
every missing experiment (all 9), which `python -m src.thresholding` needs.

If the model file is missing, the API still starts: `GET /health` returns
`"model_available": false` with a `message` saying how to fix it, and scoring endpoints
return HTTP 503 with the same instructions.

A freshly trained model gives the same validation results but is usually not
byte-identical to the model locked in `reports/final_model_selection.json`, because pickles
differ across machines and package builds. The bootstrap says so. The API works with
either file, but `src.final_evaluation` only runs with the original locked file.

**Docker Compose**

```bash
docker compose up --build
```

The `api` container mounts `./models`, `./data` and `creditcard.csv.zip` from the host.
On the first start it runs the bootstrap before `uvicorn`, which extracts the dataset and
trains the model into `./models` (a few minutes; follow it with `docker compose logs -f api`).
Later starts reuse the files and skip training. Model files already in `./models` are used
as they are and never retrained.

## Structure

```text
data/raw/          Labelled source dataset, extracted from creditcard.csv.zip (not committed)
data/batch/        Unlabelled CSVs for batch scoring (not committed)
data/processed/    Generated datasets (not committed)
docs/              Research log and report material
notebooks/         Reproducible analysis and experiment notebooks
src/               Reusable preprocessing, feature, training, and inference code
models/            Persisted model artifacts (not committed)
reports/           Metrics, split assignments, configs and figures (committed)
app/               Application entry points
tests/             Automated tests
```

## System workflow in simple words

The project has two connected workflows. The first workflow learns from old transactions
and saves trained models. The second workflow uses one of those saved models to check a
new transaction.

```mermaid
flowchart TD
	subgraph TRAIN[1. Teach the system]
		A[CSV transaction data<br/>data/raw/] --> B[Check the data<br/>src/validate_dataset.py]
		B --> C[Clean and prepare data<br/>src/prepare_dataset.py]
		C --> D[Split into train, validation, and test data]
		D --> E[Train several models<br/>src/train.py]
		E --> F[Compare model results<br/>precision, recall, F1, PR-AUC]
		F --> G[Save the best model files<br/>models/]
	end

	subgraph USE[2. Check a new transaction]
		H[New transaction<br/>CSV upload or form] --> I[Create the same features<br/>src/features.py]
		I --> J[Load a saved model<br/>src/predict.py]
		J --> K[Calculate fraud probability]
		K --> L[Apply the selected threshold<br/>src/thresholding.py]
		L --> M{Decision}
		M -->|High enough| N[FRAUD]
		M -->|Lower| O[LEGITIMATE]
	end

	G --> J
	P[Streamlit dashboard<br/>app/app.py] --> H
	M --> P
	G --> Q[Evaluate and explain results<br/>src/evaluate.py and src/explainability.py]
	Q --> R[Reports and charts<br/>reports/]
```

### Main components

- `data/`: the original transaction data and prepared datasets.
- `src/`: the system's working parts: loading data, cleaning it, creating features,
  training models, predicting, setting thresholds, evaluating, and explaining results.
- `models/`: saved model files. They let the app make predictions without training again.
- `reports/`: scores, comparisons, threshold results, and charts used to understand model
  quality.
- `app/`: the Streamlit dashboard where a user enters or uploads a transaction.
- `notebooks/`: step-by-step experiments for exploring the data and testing ideas.
- `tests/`: automated checks that help confirm each component behaves correctly.

### What happens during one prediction?

1. The dashboard receives one transaction from a form or CSV upload.
2. The transaction is changed into the same feature format used during training.
3. A saved model calculates the probability that the transaction is fraud.
4. A model-specific threshold turns that probability into `FRAUD` or `LEGITIMATE`.
5. The dashboard shows the result, probability, threshold, and simple risk factors.

## Integrated application

The current application is connected end to end for local development:

- `frontend/`: Next.js dashboard for submitting a canonical transaction and viewing the result.
- `backend/`: FastAPI service for health checks, metadata, predictions, history, and review states.
- `backend/database.py`: SQLAlchemy persistence. SQLite is the default local database; PostgreSQL
	is used by Docker Compose and is the recommended hosted database.
- `models/`: the approved model artifact used by the API. The API does not expose arbitrary model
	file selection to clients.

Run the backend from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
```

Run the frontend in a second terminal:

```powershell
Set-Location frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:3000`. The API documentation is available at
`http://localhost:8000/docs`.

### Batch CSV scoring

The Transactions view accepts a CSV with any number of rows in the local environment. The file
must contain exactly `Time`, `V1` through `V28`, and `Amount`; do not include `Class`, because
it is the target the model predicts. The dashboard creates a background job through
`POST /predict/batch/jobs`, polls `GET /predict/batch/jobs/{job_id}`, and downloads the result
from `GET /predict/batch/jobs/{job_id}/download` after completion. Set `BATCH_MAX_ROWS` when a
hosted environment needs an explicit request limit. Job metadata (id, status, row count,
progress, created/started/finished time, output path, error) is stored in the database
(`batch_jobs` table) and results are written to `data/processed/batch_jobs/`. Completed jobs
stay downloadable after an API restart. Jobs that were still running when the API stopped are
marked `failed` with a message at the next startup; upload the file again.

### Daily review capacity

`reports/threshold_config.json` sets `daily_alert_capacity` (250 alerts per day). Every
transaction with a score at or above the locked threshold (0.10) is still flagged as FRAUD.
When a calendar day (UTC) has more alerts than the capacity, the highest scores are
`IN_QUEUE` for analysts and the rest are `OVERFLOW`, so a later alert with a higher score can
move the day's lowest in-queue alert to overflow. The capacity never changes the threshold or
the decision. `GET /review-queue/summary` returns the capacity and today's in-queue and overflow
counts. `GET /review-queue` lists the day's alerts, highest score first (`?day=YYYY-MM-DD` for
another day). The dashboard's Review queue shows "X of 250 used today" and an Overflow section.

An unlabelled copy of the dataset for batch scoring belongs in `data/batch/` (for example
`data/batch/creditcard_unlabelled.csv`). Never remove `Class` from `data/raw/creditcard.csv`,
because training, threshold selection and the demo samples need the labels. Labeled demo samples
are unavailable when the active raw CSV has no `Class` column; the application reports that
honestly instead of fabricating labels.

To run the API and PostgreSQL together with containers:

```powershell
docker compose up --build
```

Authentication and role-based access are available when `AUTH_REQUIRED=true`. Use
`POST /auth/login` with a JSON body containing the configured `analyst` or `admin`
credentials and send the
returned bearer token to protected operational endpoints. Model artifacts are tracked in
`/models` and administrator approval is recorded through `/models/{id}/approve`; the
currently configured artifact is seeded as the local approved model. `/monitoring` reports
prediction volume, fraud rate, mean probability, today's review-queue counts and drift.
Drift compares the last `window` stored predictions (default 1,000, `?window=` to change)
with `reports/monitoring_baseline.json`. `python -m src.build_monitoring_baseline` builds that
file from the training split: the locked model's score distribution, the expected alert rate at
0.10, and the mean, std and quantiles of `Amount`, `V14`, `V12`, `V10` and `V4`. Each is
compared with the population stability index (PSI): below 0.10 is `ok`, 0.10 to 0.25 is `warn`,
above 0.25 is `alert`, and the overall status is the worst one. With fewer than 30 records the
status is `insufficient_data`. PSI from small samples is noisy, so every value comes with the
PSI that sampling noise alone would give. These are operational safeguards for the academic
demo, not a banking control.

GitHub Actions in `.github/workflows/ci.yml` runs the backend tests and frontend production
build on pushes and pull requests. Before cloud deployment, replace local credentials,
configure a managed database, add secret storage, TLS, token expiry/rotation and structured
logging.

### Dashboard smoke test

`frontend/e2e/dashboard.spec.ts` is a Playwright smoke test for the running dashboard. It scores
the fraud example, checks the SHAP explanation, the review queue ("X of 250 used today",
score order, Overflow section), the 10.0% threshold on Model health, and a batch CSV upload and
download. Start the API on port 8000 and the frontend on port 3000 first, then:

```bash
cd frontend
npm run test:e2e   # uses installed Google Chrome; PLAYWRIGHT_CHANNEL=chromium after `npx playwright install chromium`
```

The test scores real transactions, so point the API at a scratch database
(`DATABASE_URL=sqlite:///./data/smoke.db`) if you want to keep `data/fraud.db` clean.

## Setup

Create a Python 3.11+ virtual environment, activate it, and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the environment:

```powershell
python --version
python -m pip --version
python -c "import numpy, pandas, sklearn, imblearn, xgboost, shap, fastapi, streamlit; print('Environment OK')"
```

## Dataset

The labelled source data is versioned as `creditcard.csv.zip` (284,807 transactions, 31
columns, SHA-256 of the extracted CSV:
`76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`). Extract it once:

```powershell
Expand-Archive creditcard.csv.zip -DestinationPath data/raw
```

`data/raw/` must contain only the labelled `creditcard.csv`. Unlabelled files for batch
scoring belong in `data/batch/`, and dashboard exports in `data/exports/`.

The target is `Class`: 284,315 legitimate and 492 fraudulent transactions (0.173% fraud).

### What the `Time` column means

`Time` is the number of **seconds elapsed since the first transaction in the dataset**. The
data covers about 48 hours (maximum 172,792 s). It is **not clock time**: the dataset does not
say when the first transaction happened, so the real hour of the day and day of the week are
unknown.

The only time feature derived from it is `hours_since_start_mod24 = (Time // 3600) % 24`, the
hour within each 24-hour window counted from the first transaction. It must not be described
or interpreted as the hour of the day. Calendar features (`transaction_hour`,
`transaction_day_of_week`) are created only when a dataset contains real timestamps.

### Exact duplicate rows

The data contains **1,081 extra copies** of earlier rows: 773 groups of identical rows
(1,854 rows in total, group sizes 2-18). 19 of the extra copies are fraud, and no group has
conflicting labels. Identical rows share the same second, amount, and all 28 PCA components.

Because the anonymised data cannot show whether these are recording errors or genuinely
repeated transactions (for example a retried card payment), the project does **not** assume
they are errors:

- **Kept and flagged.** Every row is kept; `is_duplicate` and `duplicate_group` are saved in
  `reports/split_assignments.csv.gz`. The flag is not used as a model feature.
- **Split by group.** Identical rows always go to the same split, so a copy in training can
  never appear in validation or test (the leakage risk duplicates actually create).
- **Sensitivity check.** `python -m src.duplicate_analysis` trains the logistic regression
  baseline under three policies and scores each on validation:

| Policy | Rows removed | Validation rows with an identical copy in train | Validation PR-AUC |
|---|---|---|---|
| `group` (used) | 0 | 0 | 0.706 |
| `remove` | 1,081 | 0 | 0.702 |
| `keep`, row-level split | 0 | 297 (4 fraud) | 0.684 |

Results are in `reports/duplicate_analysis.csv`. Grouping and removal give almost the same
result; a naive row-level split leaks 297 rows into validation.

## Data split

A two-stage stratified split on duplicate groups (seed 42) gives 60% train, 20% validation and
20% test:

| Split | Rows | Non-fraud | Fraud | Fraud rate |
|---|---|---|---|---|
| Train | 170,901 | 170,601 | 300 | 0.176% |
| Validation | 56,955 | 56,860 | 95 | 0.167% |
| Test | 56,951 | 56,854 | 97 | 0.170% |

The exact assignment of every source row is saved in `reports/split_assignments.csv.gz`
(`row_index` is the 0-based data row in `creditcard.csv`). A SHA-256 fingerprint of that
mapping is stored in `reports/experiment_config.json`; threshold analysis and evaluation
recreate the split and stop with an error if it does not match.

### Test set policy

**Model selection uses the validation split only.** The test split is created so that it is
never trained on, but no model is scored on it until the final comparison.
`src.thresholding` compares all models under one operating goal (recall ≥ 0.80 with the
fewest alerts) and locks the chosen model and threshold in
`reports/final_model_selection.json`. The final test run scores only that locked choice,
once:

```powershell
.\.venv\Scripts\python.exe -m src.final_evaluation --final-evaluation   # the one final test run
```

It refuses to run without the lock, if the model file changed, or a second time (unless
`--allow-rerun`, which is recorded). Other test-scoring commands also need the flag:
`src.train --final-evaluation` and `src.evaluate --split test --final-evaluation`.

Earlier development runs printed test scores. They were discarded and not used for any
choice, and the final result is reported with that caveat (see `docs/report_sections.md` §8).

## Reproducing the results

```powershell
.\.venv\Scripts\python.exe -m src.validate_dataset        # schema, duplicates, class balance
.\.venv\Scripts\python.exe -m src.train                   # all models, validation metrics
.\.venv\Scripts\python.exe -m src.thresholding            # all models, shared goal, bootstrap, lock
.\.venv\Scripts\python.exe -m src.duplicate_analysis      # duplicate sensitivity check
.\.venv\Scripts\python.exe -m src.feedback_checks         # feedback checks -> reports/feedback_checks.json
.\.venv\Scripts\python.exe -m src.build_monitoring_baseline  # drift baseline (training split)
.\.venv\Scripts\python.exe -m pytest -v --junitxml=reports/test_results.xml
```

`src.feedback_checks` runs on the validation split only (about a minute): the random forest's
threshold table from 0.04 to 0.15, a 2,000-round bootstrap of 0.10 vs 0.08, a per-day check with
the daily capacity, a retrain without the time features, train vs validation PR-AUC, and an
API / Streamlit / batch agreement check against a temporary copy of `reports/`. It compares the
results with the expected counts and lists any difference. `--skip-sensitivity` and
`--skip-agreement` make it faster.

Train only the logistic regression baseline with
`python -m src.train --models logistic_regression --strategies class_weight`.

Every run saves:

| File | Contents |
|---|---|
| `reports/experiment_config.json` | data SHA-256, seed, split fractions and fingerprint, duplicate summary, validation results, package versions, git commit |
| `reports/split_assignments.csv.gz` | split, duplicate group and duplicate flag for every source row |
| `reports/split_summary.csv` | rows, fraud and non-fraud counts per split |
| `reports/preprocessing_config.json` | engineered features, imputer/scaler/encoder settings, sampler settings |
| `reports/model_hyperparameters.json` | full `get_params()` of every estimator |
| `reports/validation_comparison.csv` | validation metrics for every experiment at threshold 0.5 |
| `reports/baseline_logistic_regression.json` | the baseline's validation metrics and confusion matrix |
| `reports/run_history.jsonl` | one line appended per run (machine-readable research log) |
| `requirements-lock.txt` | exact package versions used |

The written research log is `docs/research_log.md`.

## Model training and comparison

Numeric values are median-imputed and scaled, and categorical values are mode-imputed and
one-hot encoded. All of these are fitted on the training split only. The comparison tests
`class_weight`, `random_under_sampler` and `smote`. Samplers run only inside the training
pipeline, so validation and test distributions are unchanged. SMOTE is applied only to the
logistic regression baseline, because synthetic training sets make tree ensembles much more
expensive.

The models are Logistic Regression (the first, simple baseline), Decision Tree, Random Forest
and XGBoost. They are compared on fraud-class precision, recall, F1, PR-AUC, ROC-AUC and
confusion-matrix counts. Accuracy is not used for selection.

**Baseline: logistic regression, `class_weight="balanced"`, validation split, threshold 0.5**

| Precision | Recall | F1 | PR-AUC | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|
| 0.057 | 0.853 | 0.107 | 0.706 | 81 | 1,338 | 55,522 | 14 |

The baseline catches most fraud but raises about 17 false alarms per detected fraud. That gap
is what the stronger models are compared against.

Figures are written to `reports/figures/validation/` (confusion matrices, ROC and
precision-recall curves, metric comparison).

## Model Explainability

SHAP shows how the fitted class-weighted Random Forest and XGBoost pipelines distribute
their predictions across the transformed model inputs (for example `numeric__V14`). Global
plots use a reproducible, class-balanced sample of 1,000 rows from the **validation** split,
so the test split stays untouched. Plots are saved under `reports/figures/shap/`.

```powershell
.\.venv\Scripts\python.exe -c "from src.explainability import generate_global_explanations; generate_global_explanations('models/random_forest__class_weight.joblib')"
```

SHAP values describe model attribution, not causes. They can be affected by correlated
features, preprocessing, sampling and model uncertainty.

## Classification Threshold

A threshold of 0.5 is not automatically right for rare-class fraud detection. At 0.5 the
logistic regression baseline raises 1,338 false alarms on validation. `src.thresholding`
compares **all 9 trained models on the validation split under one operating goal: catch at
least 80% of fraud with the fewest alerts.** It also reports recall under a fixed budget of
100 alerts, Wilson intervals and a stratified bootstrap, because validation has only 95
fraud cases.

| Model (validation, recall ≥ 0.80) | Threshold | Alerts | False alarms (95% CI) |
|---|---|---|---|
| Random forest, class weights (deployed) | 0.10 | 92 | 16 (8–25) |
| XGBoost, class weights | 0.38 | 121 | 45 (32–59) |
| Logistic regression baseline | 0.98 | 166 | 90 (72–109) |

Each model's goal threshold is saved in `reports/threshold_config.json`, which `src.predict`,
the API and the dashboards read. All of them find the file through one helper, `src/paths.py`
(`FRAUD_REPORTS_DIR`, default `reports`; the model comes from `FRAUD_MODEL_PATH`), so the API
and the Streamlit app always apply the same threshold. Full tables: `reports/operating_point_comparison.csv` and
`reports/operating_point_uncertainty.json`. The ranking of the random forest against XGBoost
is not stable under resampling (see `docs/report_sections.md` §7). Business-cost-based
threshold tuning remains future work.
