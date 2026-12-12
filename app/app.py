"""Streamlit dashboard for interactive fraud predictions."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import configured_model_path, configured_threshold_config_path
from src.predict import predict_transaction
from src.schemas import RAW_TRANSACTION_COLUMNS, TransactionValidationError, validate_transaction_frame
from src.thresholding import load_configured_threshold


st.set_page_config(page_title="Fraud Detection Dashboard", page_icon="🔎", layout="centered")
st.title("Credit Card Fraud Detection")
st.caption("Score one transaction with the trained model and inspect the decision signals.")

# Same model and threshold file as the API (FRAUD_MODEL_PATH / FRAUD_REPORTS_DIR, see src/paths.py).
APPROVED_MODEL = configured_model_path()
THRESHOLD_CONFIG = configured_threshold_config_path()
model_options = sorted(
	path for path in APPROVED_MODEL.parent.glob("*.joblib") if path.stem != "preprocessing"
)
if not model_options:
	st.warning("No trained model found. From the project root run: python scripts/bootstrap.py")
	st.stop()

model_path = st.selectbox(
	"Model",
	model_options,
	index=model_options.index(APPROVED_MODEL) if APPROVED_MODEL in model_options else 0,
	format_func=lambda path: f"{path.stem} (approved)" if path == APPROVED_MODEL else path.stem,
)
st.caption(
	f"Operating threshold {load_configured_threshold(model_path, THRESHOLD_CONFIG):.2f}, "
	f"read from {THRESHOLD_CONFIG} (the same file the API uses)."
)
input_mode = st.radio("Input", ["Upload CSV", "Enter values"], horizontal=True)

if input_mode == "Upload CSV":
	uploaded_file = st.file_uploader("Upload one transaction as CSV", type=["csv"])
	if uploaded_file is None:
		template = pd.DataFrame([{column: 0.0 for column in RAW_TRANSACTION_COLUMNS}])
		st.download_button(
			"Download CSV template",
			template.to_csv(index=False),
			"transaction_template.csv",
			"text/csv",
		)
		st.info("Upload a CSV with one or more rows containing Time, V1-V28, and Amount.")
		st.stop()
	transaction_frame = pd.read_csv(uploaded_file)
	try:
		validated_frame = validate_transaction_frame(transaction_frame)
	except TransactionValidationError as error:
		st.error(str(error))
		st.stop()
	transaction = validated_frame.iloc[0].to_dict()
	st.dataframe(validated_frame.head(1), use_container_width=True)
else:
	st.caption("The current model uses anonymized fields from the credit-card dataset.")
	transaction = {}
	for column_group in (RAW_TRANSACTION_COLUMNS[:15], RAW_TRANSACTION_COLUMNS[15:]):
		columns = st.columns(3)
		for index, column in enumerate(column_group):
			with columns[index % 3]:
				transaction[column] = st.number_input(column, value=0.0, key=column)

if st.button("Analyze transaction", type="primary"):
	try:
		result = predict_transaction(transaction, model_path, threshold_config_path=THRESHOLD_CONFIG)
		probability = result["fraud_probability"]
		st.metric("Fraud probability", f"{probability:.1%}")
		st.metric("Operating threshold", f"{result['threshold']:.2f}")
		if result["prediction"] == "FRAUD":
			st.error("HIGH RISK: FRAUD")
		else:
			st.success("LOWER RISK: LEGITIMATE")
		if result["risk_factors"]:
			st.subheader("Risk factors")
			for factor in result["risk_factors"]:
				st.write(f"- {factor}")
	except Exception as error:
		st.error(f"Could not score this transaction: {error}")
